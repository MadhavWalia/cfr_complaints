"""C05 planning (flow.md §4): the template plan, the controller, and both C05 stage handlers."""

from __future__ import annotations

import logging

import pytest

from cfr_v2.artifacts import InMemoryArtifactStore
from cfr_v2.contracts import (
    Classification,
    ExecutionPlan,
    PlanIssue,
    PlanningResult,
    PlanRevisionTrigger,
    ProgramRef,
    ReleaseManifest,
    RoutingResult,
    TaskKind,
    VerificationIssue,
    VerificationScope,
    VerificationSet,
)
from cfr_v2.llm import FakeModelClient, ModelLoop
from cfr_v2.llm.dspy_lm import gateway_lm
from cfr_v2.planning import (
    Budget,
    PinnedServices,
    PlanningSetupError,
    inject_mandatory,
    lookback_months,
    make_planning_handler,
    template_plan,
    validate,
)
from cfr_v2.runtime.stages import STAGES, PermanentStageError, StageInput
from cfr_v2.verification.handler import PinnedVerification, VerificationSetupError, make_verification_handler
from tests.unit.verification.test_verification import (
    CATALOG,
    CLAIM_SET,
    CONTEXT,
    DOCUMENT,
    PASSAGES,
    REGISTRY,
    ROUTING,
    _reply,
)

ROUTING_REF = "sha256:" + "b" * 64
VERIFICATION_REF = "sha256:" + "c" * 64
VERIFY = next(s for s in STAGES if s.logical_task_id == "c05.verification")
PLAN = next(s for s in STAGES if s.logical_task_id == "c05.planning")


@pytest.fixture
def loop():
    lp = ModelLoop()
    yield lp
    lp.close()


@pytest.fixture
def verification(loop) -> VerificationSet:
    from cfr_v2.verification import verify_case

    lm = gateway_lm(FakeModelClient(responder=_reply), "m")
    return loop.run(verify_case(CLAIM_SET, ROUTING, ROUTING_REF, CONTEXT, lm))


def _plan(verification, **kw) -> ExecutionPlan:
    return template_plan(CLAIM_SET, verification, VERIFICATION_REF, REGISTRY, run_id="run-1", **kw)


# --- the template ----------------------------------------------------------------------------


def test_the_template_plans_each_verified_claim_and_the_case(verification):
    plan = _plan(verification)
    nodes = {n.node_id: n for n in plan.nodes}
    assert list(nodes) == [
        "retrieve.c1.structured_data",
        "retrieve.c1.documents.cfr_procedures",
        "coverage.c1",
        "assess.c1",
        "critique.c1",
        "retrieve.c3.structured_data",
        "coverage.c3",
        "assess.c3",
        "critique.c3",
        "retrieve.case.historical_calls",
        "retrieve.case.structured_data",
        "coverage.case",  # the case-level branch: coverage, then one conduct check (LDR-0052 §6, LDR-0062)
        "conduct.case",
        "reconcile",
        "aggregate",
        "publication_check",
    ]
    assert not any(n.claim_id == "c2" for n in plan.nodes)  # UNMAPPED: no branch
    structured, procedures = nodes["retrieve.c1.structured_data"], nodes["retrieve.c1.documents.cfr_procedures"]
    assert structured.point_ids == ("v1", "v2") and not structured.runnable
    assert procedures.point_ids == ("v1",) and procedures.runnable
    assert procedures.request.points[0].search_query == "payment hold period"
    assert (structured.vertical_id, structured.capability_version) == ("HOLD", "1")
    assert plan.runnable_retrievals == 1
    assert (plan.routing_ref, plan.verification_ref, plan.evidence_services_version) == (
        ROUTING_REF,
        VERIFICATION_REF,
        "evidence-services-1",
    )
    order = plan.topological_order()
    assert order.index("conduct.case") < order.index("reconcile") < order.index("publication_check")
    assert nodes["conduct.case"].scope is VerificationScope.CASE and nodes["conduct.case"].claim_id is None
    assert nodes["conduct.case"].capability_id == "c09.case_conduct"
    assert {e.upstream for e in plan.edges if e.downstream == "coverage.case"} == {
        "retrieve.case.historical_calls",
        "retrieve.case.structured_data",
    }
    assert {e.upstream for e in plan.edges if e.downstream == "conduct.case"} == {"coverage.case"}
    assert (
        nodes["coverage.c1"].capability_id == "c08.coverage" and nodes["coverage.c1"].capability_version == "reserved"
    )


def test_c08_tasks_run_at_the_version_the_release_lists(verification):
    """LDR-0062: a release that lists C08 gets coverage tasks that run; the rest stay reserved."""
    capabilities = {"c08.coverage": "cover-1"}
    plan = _plan(verification, capabilities=capabilities)
    versions = {n.node_id: n.capability_version for n in plan.nodes if n.kind is not TaskKind.RETRIEVAL}
    assert {i for i, v in versions.items() if v == "cover-1"} == {"coverage.c1", "coverage.c3", "coverage.case"}
    assert versions["assess.c1"] == versions["conduct.case"] == "reserved"
    _checked, report = _check(plan, verification, capabilities=capabilities)
    assert report.valid
    _, report = _check(plan, verification)  # a plan made for another release's versions
    assert not report.valid


def test_a_coverage_task_put_back_gets_the_releases_version(verification):
    capabilities = {"c08.coverage": "cover-1"}
    plan = _plan(verification, capabilities=capabilities)
    cut = plan.model_copy(
        update={
            "nodes": tuple(n for n in plan.nodes if n.node_id != "coverage.c1"),
            "edges": tuple(e for e in plan.edges if "coverage.c1" not in (e.upstream, e.downstream)),
        }
    )
    checked, report = _check(ExecutionPlan.model_validate(cut.model_dump()), verification, capabilities=capabilities)
    assert report.valid and report.injected_node_ids == ("coverage.c1",)
    assert next(n for n in checked.nodes if n.node_id == "coverage.c1").capability_version == "cover-1"


def test_the_planner_reads_c08s_version_from_the_release():
    manifest = _manifest().model_copy(
        update={"programs": (ProgramRef(program_id="c08.coverage", version="cover-1", module="m"),)}
    )
    services = PinnedServices(lambda ref: manifest, lambda v: REGISTRY)
    assert services.capabilities("m@1") == {"c08.coverage": "cover-1"} and services.capabilities(None) == {}


def test_requests_carry_the_claim_context_and_the_lookback(verification):
    plan = _plan(verification, lookback_months=9)
    nodes = {n.node_id: n for n in plan.nodes}
    claim = nodes["retrieve.c1.structured_data"].request
    assert claim.request_id == "claim-c1-structured_data"
    assert (claim.statement, claim.account_refs, claim.lookback_months) == ("STATEMENT-c1", ("A1",), None)
    calls = nodes["retrieve.case.historical_calls"].request
    assert (calls.request_id, calls.statement, calls.account_refs, calls.lookback_months) == (
        "case-case-historical_calls",
        None,
        (),
        9,
    )
    assert calls.case_received_date is None  # the made-up claim set has none


def test_a_verified_claim_without_points_keeps_its_branch(verification):
    c3 = next(c for c in verification.claims if c.claim_id == "c3")
    bare = verification.model_copy(
        update={
            "claims": tuple(c.model_copy(update={"point_ids": ()}) if c is c3 else c for c in verification.claims),
            "points": tuple(p for p in verification.points if p.claim_id != "c3"),
        }
    )
    plan = _plan(VerificationSet.model_validate(bare.model_dump()))
    ids = [n.node_id for n in plan.nodes]
    assert "coverage.c3" in ids and not any(i.startswith("retrieve.c3.") for i in ids)
    assert validate(
        plan, claim_set_hash=CLAIM_SET.claim_set_hash, routing_ref=ROUTING_REF, verification=bare, registry=REGISTRY
    )[1].valid


def _shared(verification) -> VerificationSet:
    """c1's v1 shared with c3, as a merge across claims leaves it (LDR-0052 §5.4 C5)."""
    claims = tuple(
        c.model_copy(update={"point_ids": (*c.point_ids, "v1")}) if c.claim_id == "c3" else c
        for c in verification.claims
    )
    points = tuple(
        p.model_copy(update={"shared_with": ("c3",)}) if p.point_id == "v1" else p for p in verification.points
    )
    return VerificationSet.model_validate({**verification.model_dump(), "claims": claims, "points": points})


def test_a_shared_point_is_retrieved_once_and_feeds_each_claims_coverage(verification):
    shared = _shared(verification)
    plan = _plan(shared)
    serving = [n.node_id for n in plan.nodes if "v1" in n.point_ids]
    assert serving == ["retrieve.c1.structured_data", "retrieve.c1.documents.cfr_procedures"]  # not again for c3
    into_c3 = {e.upstream for e in plan.edges if e.downstream == "coverage.c3"}
    assert {"retrieve.c1.structured_data", "retrieve.c1.documents.cfr_procedures"} <= into_c3
    assert len(plan.edges) == len(set(plan.edges))
    assert _check(plan, shared)[1].valid


def test_a_shared_point_left_unwired_is_invalid(verification):
    shared = _shared(verification)
    plan = _plan(shared)
    cut = plan.model_copy(
        update={"edges": tuple(e for e in plan.edges if not (e.downstream == "coverage.c3" and ".c1." in e.upstream))}
    )
    report = _check(ExecutionPlan.model_validate(cut.model_dump()), shared)[1]
    assert not report.valid
    assert [(i.code, i.node_id) for i in report.issues] == [(PlanIssue.SHARED_POINT_UNWIRED, "coverage.c3")]


def test_a_verification_made_with_other_services_is_refused(verification):
    other = verification.model_copy(update={"evidence_services_version": "evidence-services-0"})
    report = _check(_plan(verification), other)[1]
    assert not report.valid
    assert [i.code for i in report.issues] == [PlanIssue.SERVICES_VERSION_MISMATCH]


def test_a_case_with_nothing_to_investigate_still_gets_its_closing_stages(verification):
    none = VerificationSet.model_validate(
        {**verification.model_dump(), "claims": [], "points": [], "case_level_items": [], "findings": []}
    )
    plan = _plan(none)
    assert [n.node_id for n in plan.nodes] == ["reconcile", "aggregate", "publication_check"]


# --- the controller --------------------------------------------------------------------------


def _check(plan, verification, **kw):
    return validate(
        plan,
        claim_set_hash=CLAIM_SET.claim_set_hash,
        routing_ref=ROUTING_REF,
        verification=verification,
        registry=REGISTRY,
        **kw,
    )


def test_the_template_plan_is_valid(verification):
    plan = _plan(verification)
    checked, report = _check(plan, verification)
    assert report.valid and report.issues == () and report.injected_node_ids == () and checked == plan


def _rebuilt(plan, *, drop=(), nodes=None, **fields):
    body = plan.model_dump(mode="json")
    body["nodes"] = [n for n in body["nodes"] if n["node_id"] not in drop] if nodes is None else nodes
    kept = {n["node_id"] for n in body["nodes"]}
    body["edges"] = [e for e in body["edges"] if e["upstream"] in kept and e["downstream"] in kept]
    body["runnable_retrievals"] = sum(1 for n in body["nodes"] if n["kind"] == "RETRIEVAL" and n["runnable"])
    return ExecutionPlan.model_validate({**body, **fields})


def test_missing_mandatory_stages_are_injected_and_wired(verification):
    plan = _rebuilt(_plan(verification), drop=("coverage.c1", "critique.c3", "reconcile", "publication_check"))
    checked, report = _check(plan, verification)
    assert report.valid
    assert sorted(report.injected_node_ids) == ["coverage.c1", "critique.c3", "publication_check", "reconcile"]
    edges = {(e.upstream, e.downstream) for e in checked.edges}
    assert {("retrieve.c1.structured_data", "coverage.c1"), ("coverage.c1", "assess.c1")} <= edges
    assert {("assess.c3", "critique.c3"), ("critique.c3", "reconcile"), ("critique.c1", "reconcile")} <= edges
    assert {("reconcile", "aggregate"), ("aggregate", "publication_check")} <= edges
    assert all(n.injected_by_controller for n in checked.nodes if n.node_id in report.injected_node_ids)
    assert inject_mandatory(_plan(verification))[1] == ()


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda p: _rebuilt(p, claim_set_hash="d" * 64), PlanIssue.STALE_CLAIM_SET),
        (lambda p: _rebuilt(p, routing_ref="sha256:" + "e" * 64), PlanIssue.STALE_ROUTING),
        (lambda p: _rebuilt(p, drop=("retrieve.case.historical_calls",)), PlanIssue.POINT_WITHOUT_TASK),
    ],
)
def test_broken_plans_are_invalid(verification, change, code):
    _, report = _check(change(_plan(verification)), verification)
    assert not report.valid and code.value in {i.code for i in report.issues}


def _with_node(plan, node_id, **update):
    body = plan.model_dump(mode="json")
    nodes = [({**n, **update} if n["node_id"] == node_id else n) for n in body["nodes"]]
    return _rebuilt(plan, nodes=nodes)


def test_node_level_issues_name_the_node(verification):
    plan = _plan(verification)
    cases = [
        (_with_node(plan, "coverage.c1", capability_version="2"), PlanIssue.UNKNOWN_CAPABILITY),
        (_with_node(plan, "coverage.c3", claim_id="c2"), PlanIssue.UNROUTED_CLAIM_PLANNED),
    ]
    for broken, code in cases:
        _, report = _check(broken, verification)
        assert [(i.code, i.node_id) for i in report.issues if i.code == code.value]
    # a retrieval whose runnable flag doesn't follow the registry
    body = plan.model_dump(mode="json")
    for n in body["nodes"]:
        if n["node_id"] == "retrieve.c1.structured_data":
            n["runnable"] = True
    _, report = _check(_rebuilt(plan, nodes=body["nodes"]), verification)
    assert [i.node_id for i in report.issues if i.code == "RUNNABLE_MISMATCH"] == ["retrieve.c1.structured_data"]
    # a retrieval serving a point that doesn't name its service
    for n in body["nodes"]:
        if n["node_id"] == "retrieve.c1.documents.cfr_procedures":
            n["point_ids"], n["request"]["points"] = ["v2"], [{**n["request"]["points"][0], "point_id": "v2"}]
    _, report = _check(_rebuilt(plan, nodes=body["nodes"]), verification)
    assert "TASK_WITHOUT_POINT" in {i.code for i in report.issues}


def test_budget_is_a_warning_and_off_without_limits(verification):
    plan = _plan(verification)

    def budget_warnings(report):
        return [w for w in report.warnings if w.code == PlanIssue.OVER_BUDGET]

    assert budget_warnings(_check(plan, verification)[1]) == []
    _, report = _check(plan, verification, budget=Budget(runnable_retrievals=0, model_calls=1), model_calls=3)
    assert report.valid and len(budget_warnings(report)) == 2
    assert budget_warnings(report)[0].message == "1 runnable retrievals, limit 0"


def test_points_no_running_service_can_answer_are_warned_of_per_branch(verification):
    """LDR-0052 §6: counts and ids only; CORE ones again on their own. The plan stays valid."""
    report = _check(_plan(verification), verification)[1]
    assert report.valid
    found = [(w.code, w.message, w.node_id) for w in report.warnings]
    assert found == [
        (PlanIssue.UNANSWERABLE_POINTS, "c1: no connected service can answer 1 of 2 points", "coverage.c1"),
        (PlanIssue.CORE_UNANSWERABLE, "c1: CORE points among them: v2", "coverage.c1"),
        (PlanIssue.UNANSWERABLE_POINTS, "c3: no connected service can answer 1 of 1 points", "coverage.c3"),
        (PlanIssue.CORE_UNANSWERABLE, "c3: CORE points among them: v3", "coverage.c3"),
        (PlanIssue.UNANSWERABLE_POINTS, "case: no connected service can answer 2 of 2 points", "conduct.case"),
        (PlanIssue.CORE_UNANSWERABLE, "case: CORE points among them: v4, v5", "conduct.case"),
    ]
    assert "STATEMENT" not in " ".join(w.message for w in report.warnings)


def test_a_missing_case_conduct_check_is_injected(verification):
    plan = _plan(verification)
    cut = plan.model_copy(
        update={
            "nodes": tuple(n for n in plan.nodes if n.node_id != "conduct.case"),
            "edges": tuple(e for e in plan.edges if "conduct.case" not in (e.upstream, e.downstream)),
        }
    )
    checked, report = _check(ExecutionPlan.model_validate(cut.model_dump()), verification)
    assert report.valid and report.injected_node_ids == ("conduct.case",)
    edges = {(e.upstream, e.downstream) for e in checked.edges}
    assert ("conduct.case", "reconcile") in edges and ("coverage.case", "conduct.case") in edges
    assert not any(n.node_id.startswith("critique.case") for n in checked.nodes)


def test_lookback_is_a_setting():
    assert lookback_months({}) == 6 and lookback_months({"CFR_HISTORICAL_CALLS_LOOKBACK_MONTHS": "3"}) == 3
    with pytest.raises(ValueError):
        lookback_months({"CFR_HISTORICAL_CALLS_LOOKBACK_MONTHS": "0"})


# --- the stage handlers ----------------------------------------------------------------------


def _put(store, data: bytes) -> str:
    return store.put(data, media_type="application/json", classification=Classification.INTERNAL).metadata.ref


def _manifest(**pins) -> ReleaseManifest:
    return ReleaseManifest.build(release_id="r", **pins)


def test_both_stages_run_from_the_upstream_refs(loop, caplog):
    store = InMemoryArtifactStore()
    verticals = _put(store, DOCUMENT.encode())
    claims = _put(store, CLAIM_SET.model_dump_json().encode())
    routing = _put(
        store, ROUTING.model_copy(update={"procedures_ref": "sha256:" + "f" * 64}).model_dump_json().encode()
    )
    manifest = _manifest(routing_verticals=verticals, evidence_services="evidence-services-1")
    asked = []

    def passages(ref):
        asked.append(ref)
        return PASSAGES

    resources = PinnedVerification(store, lambda ref: manifest, lambda v: REGISTRY, passages=passages)
    verify = make_verification_handler(store, gateway_lm(FakeModelClient(responder=_reply), "m"), resources, loop=loop)
    upstream = ("pass1", claims, "selection", routing)
    found = VerificationSet.model_validate_json(
        verify(StageInput("run-9", VERIFY, "req", upstream, "t", "m@1")).content
    )
    assert found.run_id == "run-9" and found.routing_ref == routing and found.verticals_sha256 == CATALOG.sha256
    assert asked == ["sha256:" + "f" * 64] and len(found.points) == 5

    plan_stage = make_planning_handler(store, PinnedServices(lambda ref: manifest, lambda v: REGISTRY), lookback=6)
    verified = _put(store, found.model_dump_json().encode())
    out = plan_stage(StageInput("run-9", PLAN, "req", (*upstream, verified), "t", "m@1"))
    result = PlanningResult.model_validate_json(out.content)
    assert result.report.valid and result.revision.trigger is PlanRevisionTrigger.INITIAL
    assert result.plan.verification_ref == verified and result.plan.run_id == "run-9"
    assert set(result.revision.added_node_ids) == {n.node_id for n in result.plan.nodes}

    # A stale input makes an invalid plan: the stage fails at once, logging codes only.
    other = _put(store, ROUTING.model_copy(update={"procedures_ref": "sha256:" + "0" * 64}).model_dump_json().encode())
    with caplog.at_level(logging.ERROR), pytest.raises(PermanentStageError, match="STALE_ROUTING"):
        plan_stage(StageInput("run-9", PLAN, "req", ("pass1", claims, "selection", other, verified), "t", "m@1"))
    assert "STATEMENT" not in caplog.text and "STALE_ROUTING" in caplog.text


def test_a_case_with_no_routed_claim_never_reads_the_verticals(loop):
    store = InMemoryArtifactStore()
    claims = _put(store, CLAIM_SET.model_dump_json().encode())
    unrouted = ROUTING.model_copy(
        update={"claims": tuple(c.model_copy(update={"outcome": "UNMAPPED", "candidates": ()}) for c in ROUTING.claims)}
    )
    routing = _put(store, RoutingResult.model_validate(unrouted.model_dump()).model_dump_json().encode())
    manifest = _manifest(evidence_services="evidence-services-1")  # no knowledge document pinned at all
    resources = PinnedVerification(store, lambda ref: manifest, lambda v: REGISTRY, passages=lambda ref: [])
    verify = make_verification_handler(store, gateway_lm(FakeModelClient(responder=_reply), "m"), resources, loop=loop)
    out = verify(StageInput("run-9", VERIFY, "req", ("pass1", claims, "selection", routing), "t", "m@1"))
    found = VerificationSet.model_validate_json(out.content)
    assert found.verticals_sha256 is None and {c.outcome.value for c in found.claims} == {"NO_VERTICAL"}
    assert {i.origin for i in found.case_level_items} == {"r1", "r2", "r3", "s1", "s2"}


def test_a_release_without_c05_pins_cannot_verify_or_plan():
    with pytest.raises(VerificationSetupError, match="evidence_services"):
        PinnedVerification(InMemoryArtifactStore(), lambda ref: _manifest(), lambda v: REGISTRY)("m@1", None)
    with pytest.raises(VerificationSetupError, match="no release manifest"):
        PinnedVerification(InMemoryArtifactStore(), lambda ref: _manifest(), lambda v: REGISTRY)(None, None)
    with pytest.raises(PlanningSetupError, match="evidence_services"):
        PinnedServices(lambda ref: _manifest(), lambda v: REGISTRY)("m@1")


def test_c05_runs_last_as_two_stages_under_planning():
    ids = [s.logical_task_id for s in STAGES]
    assert ids[-2:] == ["c05.verification", "c05.planning"] and {s.state for s in STAGES[-2:]} == {"PLANNING"}
    assert (VERIFY.program_version, PLAN.program_version) == ("verify-2", "plan-3")


def test_the_verification_stage_reads_the_baseline_pass_2_used(loop):
    """LDR-0052 §4.1: the claim's products come from the baseline Pass 2 used, so a case with one
    is shown more (another pack hash) than the same case without."""
    from tests.unit.verification.test_context import BASELINE

    store = InMemoryArtifactStore()
    verticals = _put(store, DOCUMENT.encode())
    routing = _put(
        store, ROUTING.model_copy(update={"procedures_ref": "sha256:" + "f" * 64}).model_dump_json().encode()
    )
    manifest = _manifest(routing_verticals=verticals, evidence_services="evidence-services-1")
    resources = PinnedVerification(store, lambda ref: manifest, lambda v: REGISTRY, passages=lambda ref: PASSAGES)
    verify = make_verification_handler(store, gateway_lm(FakeModelClient(responder=_reply), "m"), resources, loop=loop)

    def packs(claim_set) -> list[str]:
        claims = _put(store, claim_set.model_dump_json().encode())
        out = verify(StageInput("run-9", VERIFY, "req", ("pass1", claims, "selection", routing), "t", "m@1"))
        return [p.sha256 for p in VerificationSet.model_validate_json(out.content).context_packs]

    baseline = _put(store, BASELINE.model_dump_json().encode())
    without, with_baseline = packs(CLAIM_SET), packs(CLAIM_SET.model_copy(update={"baseline_profile_ref": baseline}))
    assert len(without) == len(with_baseline) == 3 and without != with_baseline


def test_an_unreadable_baseline_is_logged_and_verification_goes_on(loop, caplog):
    store = InMemoryArtifactStore()
    verticals = _put(store, DOCUMENT.encode())
    routing = _put(
        store, ROUTING.model_copy(update={"procedures_ref": "sha256:" + "f" * 64}).model_dump_json().encode()
    )
    gone = "sha256:" + "9" * 64
    claims = _put(store, CLAIM_SET.model_copy(update={"baseline_profile_ref": gone}).model_dump_json().encode())
    manifest = _manifest(routing_verticals=verticals, evidence_services="evidence-services-1")
    resources = PinnedVerification(store, lambda ref: manifest, lambda v: REGISTRY, passages=lambda ref: PASSAGES)
    verify = make_verification_handler(store, gateway_lm(FakeModelClient(responder=_reply), "m"), resources, loop=loop)
    with caplog.at_level(logging.WARNING):
        out = verify(StageInput("run-9", VERIFY, "req", ("pass1", claims, "selection", routing), "t", "m@1"))
    found = VerificationSet.model_validate_json(out.content)
    assert len(found.context_packs) == 3
    assert (found.findings[0].issue, found.findings[0].ref) == (VerificationIssue.BASELINE_UNREADABLE, gone)
    assert gone in caplog.text and "verifying without it" in caplog.text and "STATEMENT" not in caplog.text


def test_a_storage_error_on_the_baseline_is_raised_so_the_run_is_retried(loop):
    """Only a baseline that is gone or invalid is skipped: a passing outage must not leave a case
    verified for good with less than the others were."""

    class Outage(InMemoryArtifactStore):
        def get(self, ref, **kw):
            if ref == down:
                raise ConnectionError("storage is down")
            return super().get(ref, **kw)

    store, down = Outage(), "sha256:" + "9" * 64
    verticals = _put(store, DOCUMENT.encode())
    routing = _put(store, ROUTING.model_dump_json().encode())
    claims = _put(store, CLAIM_SET.model_copy(update={"baseline_profile_ref": down}).model_dump_json().encode())
    manifest = _manifest(routing_verticals=verticals, evidence_services="evidence-services-1")
    resources = PinnedVerification(store, lambda ref: manifest, lambda v: REGISTRY, passages=lambda ref: PASSAGES)
    verify = make_verification_handler(store, gateway_lm(FakeModelClient(responder=_reply), "m"), resources, loop=loop)
    with pytest.raises(ConnectionError):
        verify(StageInput("run-9", VERIFY, "req", ("pass1", claims, "selection", routing), "t", "m@1"))
