"""The minimal C06 (LDR-0053) on the real runner, Postgres and S3: a plan's retrieval nodes run in the
run's own job, each committed once, through failures, retries and a worker lost half-way."""

from __future__ import annotations

import threading

import pytest

from cfr_v2.console.cases import CaseFilters, list_cases, matching_runs, read_case
from cfr_v2.contracts import (
    AuthorizationContext,
    Classification,
    EvidenceIndex,
    EvidenceRequest,
    EvidenceResult,
    EvidenceResultStatus,
    ExecutionPlan,
    PlannerSource,
    PlanningResult,
    PlanRevision,
    PlanRevisionTrigger,
    PlanValidationReport,
    ProgramRef,
    ReleaseManifest,
    RequestPoint,
    TaskEdge,
    TaskKind,
    TaskNode,
    UnansweredPoint,
    VerificationScope,
    canonical_json,
    request_id_for,
)
from cfr_v2.llm.client import ModelConfigError, ModelRateLimitedError
from cfr_v2.registry import load_pinned, pin_manifest
from cfr_v2.results import ResultReader
from cfr_v2.retrieval import RetrievalFailedError, RetrievalSettings
from cfr_v2.runtime import FINAL_STATE, RETRIEVAL, STAGES, StageOutput, WorkflowFailedError, submit
from cfr_v2.runtime.plan_exec import Retrieval, _Executor
from cfr_v2.state import CaseStateRepository

from .spike.conftest import make_request, run_id

pytestmark = pytest.mark.db

H, REF = "a" * 64, "sha256:" + "b" * 64
READER = AuthorizationContext(principal="test", purpose="check")
SERVICES = ("documents.cfr_procedures", "documents.chc")


def _node(claim_id: str, service_id: str, runnable: bool = True) -> TaskNode:
    request = EvidenceRequest(
        request_id=request_id_for(VerificationScope.CLAIM, claim_id, service_id),
        service_id=service_id,
        scope=VerificationScope.CLAIM,
        claim_id=claim_id,
        points=(RequestPoint(point_id="v1", question="Was the hold released?"),),
        statement="STATEMENT",
    )
    return TaskNode(
        node_id=f"retrieve.{claim_id}.{service_id}",
        kind=TaskKind.RETRIEVAL,
        capability_id=service_id,
        capability_version="1",
        claim_id=claim_id,
        point_ids=("v1",),
        request=request,
        runnable=runnable,
    )


def _planning(claims=("c1", "c2"), records=False):
    """A ``c05.planning`` handler: two searches and a record service, connected if ``records``, per claim."""

    def handle(inp) -> StageOutput:
        nodes, edges = [], []
        for c in claims:
            retrievals = [_node(c, s) for s in SERVICES] + [_node(c, "structured_data", runnable=records)]
            coverage = TaskNode(
                node_id=f"coverage.{c}",
                kind=TaskKind.COVERAGE,
                capability_id="c08.coverage",
                capability_version="reserved",
                claim_id=c,
            )
            nodes += [*retrievals, coverage]
            edges += [TaskEdge(upstream=r.node_id, downstream=coverage.node_id) for r in retrievals]
        plan = ExecutionPlan(
            run_id=inp.case_run_id,
            revision=0,
            claim_set_hash=H,
            planner=PlannerSource.TEMPLATE,
            nodes=tuple(nodes),
            edges=tuple(edges),
            verification_ref=REF,
            routing_ref=REF,
            evidence_services_version="evidence-services-3",
            runnable_retrievals=(2 + records) * len(claims),
        )
        result = PlanningResult(
            plan=plan,
            revision=PlanRevision(run_id=inp.case_run_id, revision=0, trigger=PlanRevisionTrigger.INITIAL),
            report=PlanValidationReport(run_id=inp.case_run_id, revision=0, valid=True),
        )
        return StageOutput(canonical_json(result))

    return handle


class Service:
    """A document service that finds nothing, unless told to raise for a claim."""

    version, timeout_sec = "1", 10.0

    def __init__(self, service_id):
        self.service_id, self.asked, self.raises = service_id, [], {}

    async def retrieve(self, request, context):
        self.asked.append(request.claim_id)
        trouble = self.raises.get(request.claim_id)
        if trouble:
            raise trouble.pop(0)
        return EvidenceResult(
            request_id=request.request_id,
            service_id=self.service_id,
            service_version=self.version,
            status=EvidenceResultStatus.NOT_FOUND,
            unanswered_point_ids=request.point_ids,
            unanswered_reasons=self.reasons(request),
        )

    def reasons(self, request):
        return ()


def _start(running, store, *, retrieves=True, claims=("c1", "c2"), **settings):
    """The runner with a fixed plan and fake services; returns the pinned release and the services."""
    services = {s: Service(s) for s in SERVICES}
    running.handlers = {**running.handlers, "c05.planning": _planning(claims)}
    running.retrieval = Retrieval(
        lambda ref: load_pinned(ref, store=store, db=running.db, authorization=READER),
        services,
        RetrievalSettings(backoff_sec=0, **settings),
    )
    programs = [ProgramRef(program_id=s.logical_task_id, version=s.program_version, module="m") for s in STAGES]
    if retrieves:
        programs.append(ProgramRef(program_id=RETRIEVAL.logical_task_id, version=RETRIEVAL.program_version, module="m"))
    manifest = ReleaseManifest.build(
        release_id="cfr-v2-retrieval-test", programs=tuple(programs), procedure_snapshot=REF, chc_snapshot=REF
    )
    return pin_manifest(manifest, store=store, db=running.db), services


def _read(running, store, case):
    """The run's states, its commits by task, and the evidence index."""
    with running.db.transaction() as tx:
        repo = CaseStateRepository(tx)
        states = repo.state_history(run_id(case))
        commits = {c.logical_task_id: c for c in repo.committed_results(run_id(case))}
        attempts = {t: repo.task_attempts(run_id(case), t) for t in commits}
    done = commits.get(RETRIEVAL.logical_task_id)
    index = None
    if done is not None:
        content = store.get(done.output_artifact_refs[0], classification=Classification.INTERNAL, authorization=READER)
        index = EvidenceIndex.model_validate_json(content)
    return states, commits, attempts, index


def test_a_plans_retrievals_run_after_it_and_are_indexed(running, store):
    ref, services = _start(running, store)
    _, handle = submit(make_request("ok"), release_manifest_ref=ref)
    assert handle.get_result() == "EVIDENCE_READY"
    states, commits, attempts, index = _read(running, store, "ok")
    assert states[-3:] == [FINAL_STATE, "RETRIEVING", "EVIDENCE_READY"]
    assert {e.node_id: e.status.value for e in index.entries} == {
        f"retrieve.{c}.{s}": status
        for c in ("c1", "c2")
        for s, status in ((SERVICES[0], "NOT_FOUND"), (SERVICES[1], "NOT_FOUND"), ("structured_data", "NOT_AVAILABLE"))
    }
    assert [sorted(s.asked) for s in services.values()] == [["c1", "c2"]] * 2
    assert not index.needs_review and index.plan_ref == commits["c05.planning"].output_artifact_refs[0]
    assert not any(t.startswith("coverage") for t in commits)  # C08's nodes wait for C08
    case = read_case(running.db, run_id("ok"))
    shown = [s.task for s in case.stages]
    assert shown == [*(s.logical_task_id for s in STAGES), "c07.retrieval"]  # the case page: not its nodes
    reader = ResultReader(running.db, store, principal="test", purpose="check")
    evidence = reader.evidence(case, index.model_dump(mode="json"))
    assert {n: r["status"] for n, r in evidence.items()} == {  # nothing to read where nothing was asked
        f"retrieve.{c}.{s}": "NOT_FOUND" for c in ("c1", "c2") for s in SERVICES
    }
    assert all(a == ["COMMITTED"] for a in attempts.values())
    for entry in index.entries:  # each result is stored, and registered with its task
        assert commits[entry.node_id].output_artifact_refs == (entry.result_ref,)
        content = store.get(entry.result_ref, classification=Classification.INTERNAL, authorization=READER)
        assert EvidenceResult.model_validate_json(content).status is entry.status


class RecordService(Service):
    """A record service: no record for the first claim, and no way to look for the second."""

    def reasons(self, request):
        reason = "NOT_PROVEN" if request.claim_id == "c1" else "DATA_NOT_LOADED"
        return tuple(UnansweredPoint(point_id=p, reason=reason) for p in request.point_ids)


def test_the_index_lists_what_could_not_be_looked_for_and_leaves_review_to_c08(running, store):
    ref, _ = _start(running, store)
    running.handlers["c05.planning"] = _planning(records=True)
    running.retrieval.adapters["structured_data"] = RecordService("structured_data")
    _, handle = submit(make_request("not-loaded"), release_manifest_ref=ref)
    assert handle.get_result() == "EVIDENCE_READY"
    _, _, _, index = _read(running, store, "not-loaded")
    unsearched = {e.node_id: e.unsearched_point_ids for e in index.entries if e.unsearched_point_ids}
    assert unsearched == {"retrieve.c2.structured_data": ("v1",)}
    assert not index.needs_review


def test_a_release_without_retrieval_ends_at_the_plan(running, store):
    ref, services = _start(running, store, retrieves=False)
    _, handle = submit(make_request("plan-only"), release_manifest_ref=ref)
    assert handle.get_result() == FINAL_STATE
    states, commits, _, index = _read(running, store, "plan-only")
    assert states[-1] == FINAL_STATE and index is None and len(commits) == len(STAGES)
    assert not any(s.asked for s in services.values())


def test_a_failed_retrieval_is_recorded_and_the_others_go_on(running, store):
    ref, services = _start(running, store)
    services["documents.chc"].raises["c2"] = [RetrievalFailedError("REFUSED")]
    del running.retrieval.adapters["documents.cfr_procedures"]  # the plan says it can run; nothing can run it
    _, handle = submit(make_request("failed-node"), release_manifest_ref=ref)
    assert handle.get_result() == "EVIDENCE_READY"
    _, commits, _, index = _read(running, store, "failed-node")
    statuses = {e.node_id: e.status.value for e in index.entries}
    assert index.needs_review and statuses["retrieve.c1.documents.chc"] == "NOT_FOUND"
    assert statuses["retrieve.c2.documents.chc"] == statuses["retrieve.c1.documents.cfr_procedures"] == "FAILED"
    assert commits["retrieve.c2.documents.chc"].status == "FAILED_PERMANENT"
    with running.db.transaction() as tx:
        detail = tx.scalar(
            "SELECT detail FROM case_run_event WHERE case_run_id = %(r)s AND state = 'EVIDENCE_READY'",
            {"r": run_id("failed-node")},
        )
    assert detail == {"needs_review": True, "FAILED": 3, "NOT_AVAILABLE": 2, "NOT_FOUND": 1}

    # The Cases page's Evidence filter, and its "select all"
    running.retrieval.adapters["documents.cfr_procedures"] = Service("documents.cfr_procedures")
    _, fine = submit(make_request("fine"), release_manifest_ref=ref)
    fine.get_result()
    for choice, case in (("review", "failed-node"), ("clear", "fine")):
        filters = CaseFilters(evidence=choice)
        listed = [r.case_run_id for r in list_cases(running.db, filters=filters).rows]
        assert listed == [run_id(case)] == list(matching_runs(running.db, release=None, filters=filters).ids)


def test_a_retried_run_asks_again_only_for_what_it_has_not_committed(running, store):
    """Rate limited once: the run is re-queued. One node at a time, so the first two are committed."""
    ref, services = _start(running, store, claims=("c1", "c2", "c3"), node_concurrency=1)
    services["documents.chc"].raises["c2"] = [ModelRateLimitedError("429")]
    _, handle = submit(make_request("retried"), release_manifest_ref=ref)
    assert handle.get_result() == "EVIDENCE_READY"
    _, _, attempts, _ = _read(running, store, "retried")
    assert sorted(services["documents.chc"].asked) == ["c1", "c2", "c2", "c3"]  # only c2's again
    assert all(a == ["COMMITTED"] for a in attempts.values())


def test_an_answer_saved_but_not_committed_is_committed_without_asking_again(running, store, monkeypatch):
    """The worker is lost between the two."""
    ref, services = _start(running, store)
    commit, lost = _Executor._commit, []

    def lost_once(self, node, *args):
        if node.node_id == "retrieve.c1.documents.chc" and not lost:
            lost.append(node.node_id)
            raise ConnectionError("the worker is gone")
        return commit(self, node, *args)

    monkeypatch.setattr(_Executor, "_commit", lost_once)
    _, handle = submit(make_request("lost"), release_manifest_ref=ref)
    assert handle.get_result() == "EVIDENCE_READY"
    assert lost and services["documents.chc"].asked.count("c1") == 1
    _, _, attempts, index = _read(running, store, "lost")
    assert attempts["retrieve.c1.documents.chc"] == ["COMMITTED"] and len(index.entries) == 6


def test_a_misconfigured_model_fails_the_run_rather_than_every_cases_evidence(running, store):
    ref, services = _start(running, store)
    services["documents.chc"].raises["c1"] = [ModelConfigError("x")] * 9
    _, handle = submit(make_request("misconfigured"), release_manifest_ref=ref)
    with pytest.raises(WorkflowFailedError, match="ModelConfigError"):
        handle.get_result()
    states, _, _, index = _read(running, store, "misconfigured")
    assert states[-1] == "FAILED" and index is None


def test_no_more_than_the_set_number_run_at_once(running, store):
    import asyncio

    ref, services = _start(running, store, claims=tuple(f"c{i}" for i in range(1, 6)), node_concurrency=3)
    now, most, lock = [0], [0], threading.Lock()
    for service in services.values():
        answer = service.retrieve

        async def slow(request, context, answer=answer):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            await asyncio.sleep(0.15)
            with lock:
                now[0] -= 1
            return await answer(request, context)

        service.retrieve = slow
    _, handle = submit(make_request("many"), release_manifest_ref=ref)
    assert handle.get_result() == "EVIDENCE_READY" and most[0] == 3


def test_stopping_closes_the_stores_while_the_model_loop_still_runs(runtime_settings, store, caplog):
    """Their connections belong to that loop. One that fails to close doesn't keep the next open."""
    import asyncio
    import logging

    from cfr_v2.llm import model_loop
    from cfr_v2.runtime import start_runtime, stop_runtime

    start_runtime(runtime_settings, store, listen_lanes=())

    async def on_loop():
        return asyncio.get_running_loop()

    opened, closed = model_loop().run(on_loop()), []

    def fails():
        raise ConnectionError("SECRET")

    with caplog.at_level(logging.WARNING):
        stop_runtime(closing=[fails, lambda: closed.append(model_loop().run(on_loop()))])
    assert closed == [opened]
    assert "could not close" in caplog.text and "ConnectionError" in caplog.text and "SECRET" not in caplog.text
