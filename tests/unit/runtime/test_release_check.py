"""Release compatibility checks (LDR-0022): the default release matches the code; intake and a worker
refuse releases that don't."""

from __future__ import annotations

from pathlib import Path

import pytest

from cfr_v2.contracts import ProgramRef, ReleaseManifest, StorePin
from cfr_v2.intake.settings import IntakeSettings
from cfr_v2.registry import DEFAULT_REGISTRY_DIR, ManifestError, ReleaseRegistry
from cfr_v2.registry.evidence_services import load_services
from cfr_v2.runtime.release_check import (
    IncompatibleReleaseError,
    assess_queue,
    has_retrieval,
    over_cap,
    queue_problems,
    require_compatible,
    stage_mismatches,
    store_problems,
    unpinned_stores,
)

REGISTRY = ReleaseRegistry(Path(__file__).resolve().parents[3] / DEFAULT_REGISTRY_DIR)


def _planning_only() -> ReleaseManifest:
    """The current release, without retrieval or coverage: one this code runs and that ends at the plan. Phase J
    was such a release until plan-3."""
    current = REGISTRY.load(IntakeSettings().release_id)
    body = current.model_dump(exclude={"checksum", "release_id"}) | {"chc_snapshot": None}
    later = ("c07.retrieval", "c08.coverage")
    body["programs"] = tuple(p for p in current.programs if p.program_id not in later)
    return ReleaseManifest.build(release_id="cfr-v2-phase-j", **body)


def test_the_default_release_matches_the_stages_this_code_runs():
    """Change a stage's version, and this fails until a release pins the new one and becomes the
    default: otherwise every run admitted would be refused by the worker."""
    manifest = REGISTRY.load(IntakeSettings().release_id)
    assert stage_mismatches(manifest) == [], f"add a release pinning {[str(m) for m in stage_mismatches(manifest)]}"
    require_compatible(manifest)


def test_an_older_release_names_what_differs():
    manifest = REGISTRY.load("cfr-v2-phase-d")
    found = {m.stage: (m.code_version, m.release_version) for m in stage_mismatches(manifest)}
    assert found == {
        "c04.routing": ("route-2", "placeholder-0"),
        "c05.verification": ("verify-2", None),
        "c05.planning": ("plan-3", "placeholder-0"),
    }
    with pytest.raises(IncompatibleReleaseError, match="c04.routing: code runs route-2, release pins placeholder-0"):
        require_compatible(manifest)
    routing = next(m for m in stage_mismatches(REGISTRY.load("cfr-v2-phase-e")) if m.stage == "c04.routing")
    assert (routing.code_version, routing.release_version) == ("route-2", "route-1")  # before c04.keywords (LDR-0044)
    g = {m.stage: m.release_version for m in stage_mismatches(REGISTRY.load("cfr-v2-phase-g"))}
    assert g == {"c05.verification": None, "c05.planning": "placeholder-0"}  # before C05 (phase H)
    missing = {m.stage: m.release_version for m in stage_mismatches(REGISTRY.load("cfr-v2-phase-b"))}
    assert missing["c02.pass1"] is None  # phase B named one c02.understanding program


def _resolve(ref):
    if ref.startswith("cfr-v2-phase-j"):
        return _planning_only()
    if ref.startswith("cfr-v2-phase-"):
        return REGISTRY.load(ref.split("@")[0])
    raise ManifestError(f"manifest {ref!r} was never pinned")


def test_a_worker_sees_the_queue_by_release_and_what_it_cannot_run():
    rows = [
        ("cfr-v2-phase-j@1", "QUEUED", 3),
        ("cfr-v2-phase-d@2", "QUEUED", 8000),
        ("cfr-v2-phase-d@2", "RUNNING", 17),
        ("spike@0", "QUEUED", 1),
    ]
    releases = {r.manifest_ref: r for r in assess_queue(rows, _resolve)}
    assert releases["cfr-v2-phase-j@1"].compatible and releases["cfr-v2-phase-j@1"].queued == 3
    old = releases["cfr-v2-phase-d@2"]
    assert (old.queued, old.running, old.compatible) == (8000, 17, False)
    assert releases["spike@0"].unknown
    problems = queue_problems(list(releases.values()))
    assert len(problems) == 2
    assert any("8000 queued and 17 running under cfr-v2-phase-d@2" in p and "c04.routing" in p for p in problems)
    assert any("never pinned" in p for p in problems)


def test_a_worker_wont_run_work_whose_procedure_store_isnt_in_postgres():
    """LDR-0049: those runs would spend Pass 1, Pass 2 and C03's model calls, then fail at routing."""
    rows = [("cfr-v2-phase-j@1", "QUEUED", 3), ("cfr-v2-phase-j@2", "RUNNING", 1), ("cfr-v2-phase-d@3", "QUEUED", 5)]
    releases = assess_queue(rows, _resolve)
    checked: list[str] = []

    def missing(snapshot):
        checked.append(snapshot)
        raise RuntimeError(f"no store for {snapshot[:15]}: import its folder")

    problems = store_problems(releases, _resolve, missing)
    assert len(problems) == 2 and checked == [_planning_only().procedure_snapshot] * 2
    assert problems[0].startswith("3 queued and 0 running under cfr-v2-phase-j@1: no store for sha256:9fa877e")
    assert store_problems(releases, _resolve, lambda snapshot: None) == []  # every store there
    # an incompatible release is already reported, and its store isn't looked at


def test_nothing_queued_or_only_current_work_is_fine_up_to_the_cap():
    assert queue_problems(assess_queue([], _resolve)) == []
    current = assess_queue([("cfr-v2-phase-j@1", "QUEUED", 12)], _resolve)
    assert queue_problems(current) == [] and over_cap(current, None) is None
    assert over_cap(current, 12) is None
    assert over_cap(current, 10) == "12 jobs queued, more than --max-queued 10"


def test_intake_refuses_a_release_that_does_not_match_the_code(monkeypatch, capsys):
    from cfr_v2.intake import __main__ as intake

    monkeypatch.setenv("CFR_RELEASE_ID", "cfr-v2-phase-d")
    monkeypatch.setenv("CFR_REGISTRY_DIR", str(REGISTRY.directory))
    with pytest.raises(SystemExit) as exc:
        intake.main(["--synthetic", "1"])
    assert exc.value.code == 2
    assert "c04.routing: code runs route-2, release pins placeholder-0" in capsys.readouterr().err


def test_a_connected_document_store_without_a_pin_is_named():
    """C07 decision 4: checked for a release that runs retrieval."""
    directory = Path(__file__).resolve().parents[3] / DEFAULT_REGISTRY_DIR
    j = _planning_only()
    services = load_services(j.evidence_services, directory)
    assert unpinned_stores(j, services) == ["documents.chc is connected, but the release pins no chc_snapshot"]
    assert unpinned_stores(j.model_copy(update={"chc_snapshot": "sha256:" + "4" * 64}), services) == []
    copied = StorePin(name="chc_1", fingerprint="sha256:" + "4" * 64)
    assert unpinned_stores(j.model_copy(update={"chc_store": copied}), services) == [
        "documents.chc is connected, but is pinned by chc_store: C07 searches a chc_snapshot"
    ]
    assert unpinned_stores(j, load_services("evidence-services-1", directory)) == []  # chc not connected there
    renamed = tuple(
        s.model_copy(update={"service_id": "documents.other"}) if s.service_id == "documents.chc" else s
        for s in services.services
    )
    assert unpinned_stores(j, services.model_copy(update={"services": renamed})) == [
        "documents.other is connected, but no release pin names its store"
    ]


def _retrieving(version="retrieve-1", **pins) -> ReleaseManifest:
    """A release that ends at the plan, with retrieval added."""
    j = _planning_only()
    body = j.model_dump(exclude={"checksum", "release_id"}) | pins
    body["programs"] = (*j.programs, ProgramRef(program_id="c07.retrieval", version=version, module="m"))
    return ReleaseManifest.build(release_id="cfr-v2-retrieving", **body)


def test_coverage_is_checked_only_for_a_release_that_has_it():
    current = REGISTRY.load(IntakeSettings().release_id)
    old = tuple(
        p.model_copy(update={"version": "cover-0"}) if p.program_id == "c08.coverage" else p for p in current.programs
    )
    stale = ReleaseManifest.build(
        release_id="x", **current.model_dump(exclude={"checksum", "release_id"}) | {"programs": old}
    )
    with pytest.raises(IncompatibleReleaseError, match="code runs cover-1, release pins cover-0"):
        require_compatible(stale)


def test_retrieval_is_checked_only_for_a_release_that_has_it():
    snapshot = "sha256:" + "4" * 64
    assert not has_retrieval(_planning_only())  # pins no CHC store, and needs none
    ready = _retrieving(chc_snapshot=snapshot)
    assert has_retrieval(ready) and stage_mismatches(ready) == []
    require_compatible(ready)
    with pytest.raises(IncompatibleReleaseError, match="can't retrieve: documents.chc is connected"):
        require_compatible(_retrieving())
    with pytest.raises(IncompatibleReleaseError, match="code runs retrieve-1, release pins retrieve-0"):
        require_compatible(_retrieving(version="retrieve-0", chc_snapshot=snapshot))
    with pytest.raises(IncompatibleReleaseError, match="can't retrieve: it pins no evidence_services"):
        require_compatible(_retrieving(chc_snapshot=snapshot, evidence_services=None))


def test_a_worker_wont_retrieve_from_a_chc_store_that_isnt_complete():
    snapshot = "sha256:" + "4" * 64
    releases = assess_queue([("r@1", "QUEUED", 2)], lambda ref: _retrieving(chc_snapshot=snapshot))

    def unfinished(ref):
        raise RuntimeError(f"the store of {ref[:13]} isn't complete")

    problems = store_problems(releases, lambda ref: _retrieving(chc_snapshot=snapshot), lambda ref: None, unfinished)
    assert problems == ["2 queued and 0 running under r@1: the store of sha256:444444 isn't complete"]
    j = assess_queue([("j@1", "QUEUED", 2)], lambda ref: _planning_only())
    assert store_problems(j, lambda ref: _planning_only(), lambda ref: None, unfinished) == []


def test_a_worker_refuses_a_retrieving_release_admitted_without_its_pins(tmp_path):
    """Intake can be told to admit it anyway; its servicing searches would all fail."""
    resolve = lambda ref: _retrieving()
    releases = assess_queue([("r@1", "QUEUED", 2)], resolve)
    (problem,) = store_problems(releases, resolve, lambda ref: None, lambda ref: None)
    assert problem.startswith("2 queued and 0 running under r@1, which can't retrieve: documents.chc is connected")
    with pytest.raises(IncompatibleReleaseError, match="can't retrieve: .*evidence-services-3"):
        # the services are read from the caller's registry directory, and one without them is a refusal
        require_compatible(
            _retrieving(chc_snapshot="sha256:" + "4" * 64), load_services=lambda v: load_services(v, tmp_path)
        )


def test_routing_and_retrieval_share_the_workers_gateway_clients(monkeypatch):
    """One rate limiter and one 429 cooldown for the process (LDR-0013)."""
    from cfr_v2 import stores
    from cfr_v2.runtime import __main__ as worker

    monkeypatch.setattr(stores, "stores_url", lambda: "postgresql://nowhere/x")
    seen, clients = [], worker.gateway_clients()
    monkeypatch.setattr("cfr_v2.state.Database", lambda *a, **k: type("Db", (), {"close": lambda self: None})())
    monkeypatch.setattr("cfr_v2.routing.handler.store_opener", lambda a, url, e, c: seen.append((c, e)) or _Closes())
    monkeypatch.setattr("cfr_v2.retrieval.document_adapters", lambda a, db, url, e, c, s: seen.append((c, e)) or {})
    worker.stage_handlers(None, [], clients)
    worker.plan_retrieval(None, [], clients)
    assert seen == [clients, clients]


class _Closes:
    def close(self):
        pass
