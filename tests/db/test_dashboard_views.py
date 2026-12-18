"""Grafana's view of the state database (LDR-0054): its login reads the dashboard views and nothing else,
and the views say which workers are lost and what each running case is doing."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest

from cfr_v2.contracts import Lane
from cfr_v2.runtime import workers
from cfr_v2.runtime.jobs import ClaimedJob
from cfr_v2.state import Database
from cfr_v2.state.dashboard_login import LoginError, ensure_login

from .conftest import admin_execute

pytestmark = pytest.mark.db
PASSWORD = "test-only-" + uuid.uuid4().hex


@pytest.fixture
def grafana(fresh_db, db):
    """A login made the way Grafana's is, connected to the test database; dropped afterwards."""
    role = f"cfr_grafana_test_{uuid.uuid4().hex[:8]}"
    reader = None
    try:  # roles belong to the server, not the test database: always dropped
        assert ensure_login(db, PASSWORD, role) is True
        assert ensure_login(db, PASSWORD, role) is False  # again: set again, nothing else
        parts = urlsplit(fresh_db[1])
        url = urlunsplit(parts._replace(netloc=f"{role}:{PASSWORD}@{parts.hostname}:{parts.port or 5432}"))
        reader = Database(url, max_connections=1)
        yield reader
    finally:
        if reader is not None:
            reader.close()
        admin_execute(f'DROP ROLE IF EXISTS "{role}"')


def _seed(db):
    with db.transaction() as tx:
        for worker, beat, seen in (("alive", 10, "now()"), ("gone", 10, "now() - interval '1 minute'")):
            tx.execute(
                "INSERT INTO worker (worker_id, state, lanes, batch_slots, realtime_slots, busy, heartbeat_sec,"
                f" last_seen_at) VALUES (%(w)s, 'RUNNING', 'batch', 50, 0, 1, %(b)s, {seen})",
                {"w": worker, "b": beat},
            )
        tx.execute("INSERT INTO \"case\" (case_id, source_system, source_case_id) VALUES ('c1', 'test', 'C-1')")
        tx.execute(
            "INSERT INTO case_run (case_run_id, case_id, ingestion_revision, release_manifest_ref, lane, request_ref)"
            " VALUES ('run-1', 'c1', 0, 'spike@0', 'batch', 'sha256:x')"
        )
        tx.execute("INSERT INTO case_run_event (case_run_id, state) VALUES ('run-1', 'ADMITTED'), ('run-1', 'ROUTING')")
        tx.execute(
            "INSERT INTO workflow_job (case_run_id, lane, status, attempts, max_attempts, lease_owner, lease_expires_at)"
            " VALUES ('run-1', 'batch', 'RUNNING', 1, 3, 'alive', now() + interval '30 seconds')"
        )
        workers.claimed(tx, "alive", [ClaimedJob("run-1", Lane.BATCH, 1, 3, queue_wait_sec=2.0)])


def test_grafanas_login_reads_the_views_and_nothing_else(db, grafana):
    _seed(db)
    with grafana.transaction() as tx:
        status = dict(tx.all("SELECT worker_id, status FROM dashboard.workers"))
        running = tx.all("SELECT case_run_id, worker_id, stage, attempt FROM dashboard.running")
        attempts = tx.scalar("SELECT count(*) FROM dashboard.attempts")
        queue = tx.all("SELECT lane, status, jobs FROM dashboard.queue")
    assert status == {"alive": "RUNNING", "gone": "LOST"}  # not seen for three heartbeats
    assert [tuple(r) for r in running] == [("run-1", "alive", "ROUTING", 1)]
    assert attempts == 1 and [tuple(r) for r in queue] == [("batch", "RUNNING", 1)]

    for sql in (
        "SELECT count(*) FROM case_run",  # the tables themselves
        "SELECT count(*) FROM case_run_event",
        "SELECT count(*) FROM worker",
        "SELECT count(*) FROM artifact",
    ):
        with pytest.raises(Exception, match="permission denied"), grafana.transaction() as tx:
            tx.scalar(sql)
    # Writing is refused by privilege: the read-only default is only a default, which a session may change.
    with pytest.raises(Exception, match="permission denied"), grafana.transaction() as tx:
        tx.execute("SET TRANSACTION READ WRITE")
        tx.execute("DELETE FROM dashboard.attempts")


def test_a_running_case_whose_worker_lost_it_is_not_shown_as_running(db, grafana):
    """Its lease went to another worker: the open attempt of the first isn't a case running now."""
    _seed(db)
    with db.transaction() as tx:
        tx.execute("UPDATE workflow_job SET lease_owner = 'gone'")
    with grafana.transaction() as tx:
        assert tx.all("SELECT case_run_id FROM dashboard.running") == []


def test_the_login_is_refused_a_weak_password_or_an_odd_name(db):
    with pytest.raises(LoginError, match="12 characters"):
        ensure_login(db, "short", "cfr_grafana_x")
    with pytest.raises(LoginError, match="not a role name"):
        ensure_login(db, PASSWORD, 'x"; DROP TABLE case_run; --')


def test_a_login_made_before_loses_other_access_or_is_refused(db):
    role = f"cfr_grafana_test_{uuid.uuid4().hex[:8]}"
    admin_execute(f"CREATE ROLE {role} LOGIN BYPASSRLS")
    try:
        with db.transaction() as tx:
            tx.execute(f"GRANT pg_read_all_data TO {role}")
        assert ensure_login(db, PASSWORD, role) is False
        with db.transaction() as tx:
            groups = tx.column(
                "SELECT g.rolname FROM pg_auth_members m JOIN pg_roles g ON g.oid = m.roleid"
                " JOIN pg_roles u ON u.oid = m.member WHERE u.rolname = %(r)s",
                {"r": role},
            )
            bypass = tx.scalar("SELECT rolbypassrls FROM pg_roles WHERE rolname = %(r)s", {"r": role})
        assert (groups, bypass) == (["cfr_dashboard"], False)
        with db.transaction() as tx:
            tx.execute(f"GRANT SELECT ON case_run TO {role}")
        with pytest.raises(LoginError, match="given access to 1 tables"):
            ensure_login(db, PASSWORD, role)
        with db.transaction() as tx:
            tx.execute(f"REVOKE SELECT ON case_run FROM {role}")
    finally:
        admin_execute(f'DROP ROLE IF EXISTS "{role}"')


def test_the_server_is_sent_a_verifier_never_the_password(db, monkeypatch):
    """Nothing the server could log holds the password: neither a statement nor a parameter."""
    from cfr_v2.state.db import Tx

    sent: list[str] = []
    for name in ("execute", "one"):
        real = getattr(Tx, name)

        def spy(self, sql, params=None, _real=real):
            sent.append(f"{sql} {params}")
            return _real(self, sql, params)

        monkeypatch.setattr(Tx, name, spy)
    role = f"cfr_grafana_test_{uuid.uuid4().hex[:8]}"
    try:
        ensure_login(db, PASSWORD, role)
    finally:
        admin_execute(f'DROP ROLE IF EXISTS "{role}"')
    assert sent and not [s for s in sent if PASSWORD in s]
    assert any("SCRAM-SHA-256$4096:" in s for s in sent)


PANELS = json.loads(
    (Path(__file__).parents[2] / "docker/observability/grafana/provisioning/dashboards/cfr-workers.json").read_text()
)["panels"]


def _as_grafana_sends_it(sql: str) -> str:
    """The macros the dashboard uses, expanded as Grafana's Postgres data source does, over the last day."""
    sql = re.sub(r"\$__timeFilter\((\w+)\)", r"\1 BETWEEN now() - interval '1 day' AND now()", sql)
    sql = re.sub(r"\$__timeGroupAlias\((\w+), '1h', 0\)", r'floor(extract(epoch from \1)/3600)*3600 AS "time"', sql)
    assert "$__" not in sql, sql
    return sql


def _every_panel(grafana) -> dict[str, list[dict]]:
    found = {}
    for panel in PANELS:
        if panel["type"] != "row":
            with grafana.transaction() as tx:
                found[panel["title"]] = tx.rows(_as_grafana_sends_it(panel["targets"][0]["rawSql"]))
    return found


def test_every_panel_of_the_workers_dashboard_runs_as_grafanas_login(db, grafana):
    _seed(db)
    with db.transaction() as tx:
        workers.finished(tx, ClaimedJob("run-1", Lane.BATCH, 1, 3), "FAILED", "ValueError")
        workers.claimed(tx, "alive", [ClaimedJob("run-1", Lane.BATCH, 2, 3, reclaimed=True)])
    found = _every_panel(grafana)
    assert found["Live workers"] == [{"workers": 1}] and found["Slots in use"] == [{"slots": "1 of 50"}]
    assert found["Lost workers, last 24h"] == [{"lost": 1}] and found["Queued cases"] == [{"queued": 0}]
    assert [(w["Worker"], w["Status"]) for w in found["Workers"]] == [("gone", "LOST"), ("alive", "RUNNING")]
    (case,) = found["Cases running now, longest in a stage first"]
    assert (case["Case run"], case["Stage"], case["Attempt"], case["Taken over"]) == ("run-1", "ROUTING", 2, "Yes")
    (hour,) = found["Cases finished each hour"]
    assert (hour["metric"], hour["cases"]) == ("FAILED", 1)
    (history,) = found["History per worker"]
    assert (history["Worker"], history["Succeeded"], history["Failed"]) == ("alive", 0, 1)
    assert [(e["Error"], e["Then"], e["Times"]) for e in found["Errors"]] == [("ValueError", "Failed", 1)]
    assert found["Time left at this pace"][0]["left_sec"] is not None


def test_when_the_only_worker_dies_the_dashboard_says_so(db, grafana):
    """Its cases stay RUNNING in the queue until another worker takes them: they're waiting, not running."""
    _seed(db)
    with db.transaction() as tx:
        tx.execute("DELETE FROM worker WHERE worker_id = 'alive'")
        tx.execute(
            "UPDATE worker SET started_at = now() - interval '6 minutes', last_seen_at = now() - interval '1 minute'"
        )
        tx.execute("UPDATE workflow_job SET lease_owner = 'gone'")
        tx.execute("UPDATE job_attempt SET worker_id = 'gone'")
    found = _every_panel(grafana)
    assert found["Live workers"] == [{"workers": 0}] and found["Queued cases"] == [{"queued": 1}]
    assert found["Cases running now, longest in a stage first"] == []
    assert found["Time left at this pace"] == [{"left_sec": -1}]  # shown as "No worker running"
    (worker,) = found["Workers"]
    assert worker["Status"] == "LOST" and round(worker["Up for"]) == 300  # until last seen, not until now
