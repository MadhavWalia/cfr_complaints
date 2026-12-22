"""Retiring and restoring runs on a real database (LDR-0045 step 3): a retired run leaves the
Cases list, the exports and the counts, comes back on restore, and every change is a new row."""

from __future__ import annotations

import pytest

from cfr_v2.console import cases, status
from cfr_v2.contracts import ReleaseManifest
from cfr_v2.evaluation import source
from cfr_v2.registry import pin_manifest
from cfr_v2.runtime import FINAL_STATE, submit
from cfr_v2.runtime.retire import apply

from .spike.conftest import make_request, run_id, wait_for_state

pytestmark = pytest.mark.db


def _listed(db, retired=None):
    page = cases.list_cases(db, release="cfr-v2-retire", filters=cases.CaseFilters(retired=retired))
    return {r.case_run_id: r.retired for r in page.rows}


def test_a_retired_run_is_hidden_everywhere_until_restored(running, store):
    ref = pin_manifest(ReleaseManifest.build(release_id="cfr-v2-retire"), store=store, db=running.db)
    for case in ("RT-1", "RT-2"):
        submit(make_request(case), release_manifest_ref=ref)
    one, two = run_id("RT-1"), run_id("RT-2")
    wait_for_state(running.settings.state_database_url, [one, two], FINAL_STATE, timeout=60)

    with running.db.transaction() as tx:
        assert apply(tx, "retire", [one], "test runs")["changed"] == [one]
    with running.db.transaction() as tx:
        assert apply(tx, "retire", [one], None) == {"changed": [], "already retired": [one]}
        assert tx.one("SELECT reason FROM case_run_retired WHERE case_run_id = %(r)s", {"r": one}) == ("test runs",)

    assert _listed(running.db) == {two: False}
    assert _listed(running.db, "show") == {one: True, two: False}
    assert _listed(running.db, "only") == {one: True}
    assert cases.matching_runs(running.db, release="cfr-v2-retire", filters=cases.CaseFilters()).ids == (two,)
    with running.db.transaction() as tx:
        latest = tx.column(
            source.LATEST_RUNS_SQL,
            {"release": "cfr-v2-retire", "task": "c02.pass1", "start": None, "end": None, "cases": None,
             "seed": None, "limit": None},
        )  # fmt: skip
        counts = dict(tx.all(status.STAGE_SQL, {"release": "cfr-v2-retire"}))
        pinned = [r for r in tx.all(cases.RELEASES_SQL) if r[0] == "cfr-v2-retire"]
    assert latest == [two] and counts == {FINAL_STATE: 1}
    assert pinned[0][3:] == (2, 1)  # two runs, one retired

    with running.db.transaction() as tx:
        assert apply(tx, "restore", [one, two], None) == {"changed": [one], "not retired": [two]}
    assert _listed(running.db) == {one: False, two: False}
    with running.db.transaction() as tx:
        rows = tx.all("SELECT retired FROM case_run_retirement WHERE case_run_id = %(r)s ORDER BY event_id", {"r": one})
    assert rows == [(True,), (False,)]  # both changes on record
    with pytest.raises(Exception, match="append-only"), running.db.transaction() as tx:
        tx.execute("UPDATE case_run_retirement SET reason = 'x'")  # a change is a new row, never an edit


def test_the_list_shows_each_cases_latest_run_unless_asked_and_older_ones_can_be_picked_out(running, store):
    """LDR-0063: a case re-run twice listed both runs, so selecting all and re-running doubled them."""
    from cfr_v2.state import CaseStateRepository

    ref = pin_manifest(ReleaseManifest.build(release_id="cfr-v2-runs"), store=store, db=running.db)
    for case in ("RN-1", "RN-2"):
        submit(make_request(case), release_manifest_ref=ref)
    first, other = run_id("RN-1"), run_id("RN-2")
    wait_for_state(running.settings.state_database_url, [first, other], FINAL_STATE, timeout=60)
    again = "00000000-0000-4000-8000-0000000000aa"
    with running.db.transaction() as tx:
        repo = CaseStateRepository(tx)
        assert repo.create_rerun(
            repo.case_run(first), case_run_id=again, release_manifest_ref=ref, rerun_from="c04.routing"
        )
        repo.record_state(again, "ADMITTED")

    def listed(copies=None, q="", retired=None):
        filters = cases.CaseFilters(copies=copies, q=q, retired=retired)
        page = {r.case_run_id for r in cases.list_cases(running.db, release="cfr-v2-runs", filters=filters).rows}
        assert page == set(cases.matching_runs(running.db, release="cfr-v2-runs", filters=filters).ids)
        return page

    assert listed() == {again, other}  # each case's latest
    assert listed("every") == {first, again, other}
    assert listed("older") == {first}
    assert listed(q=first) == {first}  # asked for by its id, it is shown
    with running.db.transaction() as tx:
        apply(tx, "retire", [again], "test")
    assert listed() == {first, other}  # retired, the newer run no longer hides the older one
    assert listed("older") == set()
    assert cases.CaseFilters.parse({"copies": "older"}).copies == "older"
    assert cases.CaseFilters.parse({"copies": "drop table"}).copies is None
    # an older copy, retired: found again to restore or purge it
    with running.db.transaction() as tx:
        apply(tx, "restore", [again], None)
        apply(tx, "retire", [first], "duplicate")
    assert listed() == {again, other} and listed(retired="only") == {first}
    assert listed(retired="show") == {first, again, other}
    # A newer run under another release hides the older one only when every release is shown
    later = pin_manifest(ReleaseManifest.build(release_id="cfr-v2-runs-later"), store=store, db=running.db)
    elsewhere = "00000000-0000-4000-8000-0000000000bb"
    with running.db.transaction() as tx:
        repo = CaseStateRepository(tx)
        assert repo.create_rerun(
            repo.case_run(other), case_run_id=elsewhere, release_manifest_ref=later, rerun_from="c04.routing"
        )
        repo.record_state(elsewhere, "ADMITTED")
    assert listed() == {again, other}  # under cfr-v2-runs, its newest is still its own
    every_release = cases.CaseFilters()
    shown = {r.case_run_id for r in cases.list_cases(running.db, release=None, filters=every_release).rows}
    assert {again, elsewhere} <= shown and not {first, other} & shown
