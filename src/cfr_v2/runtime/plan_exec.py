"""The minimal C06 (LDR-0053): a planned run's retrieval nodes, in the run's own job.

After ``c05.planning`` commits, the same job reads the plan and answers its RETRIEVAL nodes, a few at
a time, each through its service's adapter (``cfr_v2.retrieval``). Then it commits an ``EvidenceIndex``
and the run is EVIDENCE_READY. For a release that lists C08 too, its coverage tasks follow
(``coverage_exec``) and the run ends COVERAGE_READY. C09 to C13's nodes are left as they are.

- Only a run whose release lists ``c07.retrieval`` gets here; any other ends at PLAN_READY.
- Each node is a task of its own: checkpointed once answered, then committed under its node id, its
  input (the request and the stores the release pins) and the plan's revision. A resumed run skips
  what is committed, and commits what was only checkpointed, without asking the service again.
- A node whose service isn't connected commits NOT_AVAILABLE without a call.
- A node that fails is committed as FAILED and the others go on (decision 6). What ``run_retrieval``
  raises instead (our database or storage, rate limits) ends the attempt, and the run is retried.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from typing import Any

from cfr_v2.contracts import (
    AuthorizationContext,
    Classification,
    EvidenceIndex,
    EvidenceIndexEntry,
    EvidenceResult,
    EvidenceResultStatus,
    ExecutionPlan,
    PlanningResult,
    ReleaseManifest,
    RevisedPlan,
    TaskKind,
    TaskNode,
    TaskResult,
    TaskStatus,
    canonical_hash,
    canonical_json,
)
from cfr_v2.coverage import Retrieved
from cfr_v2.llm import ModelError, ModelLoop, model_loop
from cfr_v2.retrieval import EvidenceAdapter, RetrievalContext, RetrievalSettings, run_retrieval
from cfr_v2.state import CaseStateRepository
from cfr_v2.telemetry import get_logger, set_attributes, span

from . import jobs, metrics
from .context import Runtime
from .coverage_exec import CoverageExecutor, CoverageFailedError, CoverageNotRunnableError, Coverer
from .outputs import described, register_described
from .stages import COVERAGE, RETRIEVAL

logger = get_logger(__name__)

_READER = AuthorizationContext(principal=RETRIEVAL.logical_task_id, purpose="plan, evidence results")
STORE_PINS = ("procedure_snapshot", "chc_snapshot")  # what a node's answer depends on besides its request


class PlanNotRunnableError(RuntimeError):
    """The committed plan can't be executed; no retry can help. Names codes only."""


@dataclass
class Retrieval:
    """What the worker needs to execute plans: one per process, shared by its jobs."""

    manifests: Callable[[str], ReleaseManifest]
    adapters: Mapping[str, EvidenceAdapter]  # by service id
    settings: RetrievalSettings
    loop: ModelLoop | None = None  # the process's own, unless a test brings one
    coverage: Coverer | None = None  # judges the evidence (C08) for a release that lists it

    def __post_init__(self) -> None:
        self._releases: dict[str, ReleaseManifest] = {}
        self._lock = threading.Lock()

    def release(self, manifest_ref: str | None) -> ReleaseManifest | None:
        """The run's release if it runs retrieval, else None: the run then ends at PLAN_READY."""
        if manifest_ref is None:
            return None
        with self._lock:
            manifest = self._releases.get(manifest_ref)
        if manifest is None:
            manifest = self.manifests(manifest_ref)
            with self._lock:
                self._releases[manifest_ref] = manifest
        return manifest if any(p.program_id == RETRIEVAL.logical_task_id for p in manifest.programs) else None


def execute_plan(rt: Runtime, run_id: str, plan_ref: str, manifest: ReleaseManifest) -> None:
    """Answer the plan's retrieval nodes and commit the index; then, if the release lists C08, judge the evidence.
    The last of them finishes the run and its job."""
    assert rt.retrieval is not None
    started = time.perf_counter()
    stored = rt.store.get(plan_ref, classification=Classification.INTERNAL, authorization=_READER)
    planned = PlanningResult.model_validate_json(stored)
    if not planned.report.valid:
        raise PlanNotRunnableError("the plan's report is not valid")
    covers = any(p.program_id == COVERAGE.logical_task_id for p in manifest.programs)
    if covers and rt.retrieval.coverage is None:
        raise CoverageNotRunnableError("the release lists coverage, and this worker can't judge evidence")
    with rt.db.transaction() as tx:
        repo = CaseStateRepository(tx)
        case_id = repo.case_run(run_id)["case_id"]
        committed = {
            (c.logical_task_id, c.input_hash, c.program_version, c.plan_revision): c.output_artifact_refs[0]
            for c in repo.committed_results(run_id)
            if c.output_artifact_refs
        }
        saved = jobs.checkpoints(tx, run_id)
    executor = _Executor(rt, run_id, plan_ref, planned.plan, manifest, committed, saved)
    index_ref = committed.get(executor.index_key)
    if index_ref is not None:  # a retry after the index was committed, which C08 failed after: read, never redone
        (rt.retrieval.loop or model_loop()).run(executor.run())
        _judge(rt, executor, case_id, index_ref, committed, saved)
        return
    with rt.db.transaction() as tx:
        CaseStateRepository(tx).record_state(run_id, RETRIEVAL.state)
    with span(
        "stage.c07.retrieval",
        stage=RETRIEVAL.logical_task_id,
        program_version=RETRIEVAL.program_version,
        case_run_id=run_id,
        retrievals=len(executor.nodes),
        runnable_retrievals=planned.plan.runnable_retrievals,
    ) as stage_span:
        try:
            index = (rt.retrieval.loop or model_loop()).run(executor.run())
            index_ref = executor.finish(index, last=not covers)
        except Exception:
            metrics.stage_outcomes.add(1, {"stage": RETRIEVAL.logical_task_id, "outcome": "failed"})
            raise
        set_attributes(stage_span, outcome="review" if index.needs_review else "committed")
    labels = {"stage": RETRIEVAL.logical_task_id, "outcome": "committed"}
    metrics.stage_outcomes.add(1, labels)
    metrics.stage_duration.record(time.perf_counter() - started, labels)
    if covers:
        _judge(rt, executor, case_id, index_ref, committed, saved)


def _judge(
    rt: Runtime,
    retrieval: _Executor,
    case_id: str,
    index_ref: str,
    committed: Mapping[tuple[str, str, str, int], str],
    saved: Mapping[str, Any],
) -> None:
    """C08: the plan's coverage tasks, the second search when its version has one, then the report, which
    finishes the run."""
    assert rt.retrieval is not None and rt.retrieval.coverage is not None
    started = time.perf_counter()

    async def search_again(revised: RevisedPlan, plan_ref: str) -> tuple[EvidenceIndex, list[tuple[Retrieved, str]]]:
        """The revision's added retrievals, run as any other, at its revision (LDR-0064)."""
        again = _Executor(
            rt,
            retrieval.run_id,
            plan_ref,
            revised.plan,
            retrieval.manifest,
            committed,
            saved,
            only=revised.revision.added_node_ids,
        )
        index = await again.run()
        return index, [(replace(r, second_search=True), ref) for r, ref in again.retrieved]

    executor = CoverageExecutor(
        rt,
        rt.retrieval.coverage,
        run_id=retrieval.run_id,
        case_id=case_id,
        plan=retrieval.plan,
        index_ref=index_ref,
        retrieved=retrieval.retrieved,
        committed=committed,
        saved=saved,
        concurrency=rt.retrieval.settings.node_concurrency,
        search_again=search_again,
    )
    with rt.db.transaction() as tx:
        CaseStateRepository(tx).record_state(retrieval.run_id, COVERAGE.state)
    with span(
        "stage.c08.coverage",
        stage=COVERAGE.logical_task_id,
        program_version=executor.version,
        case_run_id=retrieval.run_id,
    ) as stage_span:
        try:
            report = (rt.retrieval.loop or model_loop()).run(executor.run())
            executor.finish(report)
        except ModelError as exc:
            metrics.stage_outcomes.add(1, {"stage": COVERAGE.logical_task_id, "outcome": "failed"})
            if exc.task_status is TaskStatus.FAILED_PERMANENT:  # blamed on C08, not on the retrieval before it
                raise CoverageFailedError("the model can't judge evidence") from exc
            raise
        except Exception:
            metrics.stage_outcomes.add(1, {"stage": COVERAGE.logical_task_id, "outcome": "failed"})
            raise
        set_attributes(stage_span, outcome="review" if report.needs_review else "committed")
    labels = {"stage": COVERAGE.logical_task_id, "outcome": "committed"}
    metrics.stage_outcomes.add(1, labels)
    metrics.stage_duration.record(time.perf_counter() - started, labels)


class _Executor:
    """One run's plan. The model loop runs it; storage and database calls go to threads, as the loop is
    the whole process's."""

    def __init__(
        self,
        rt: Runtime,
        run_id: str,
        plan_ref: str,
        plan: ExecutionPlan,
        manifest: ReleaseManifest,
        committed: Mapping[tuple[str, str, str, int], str],
        saved: Mapping[str, Any],
        *,
        only: Collection[str] | None = None,  # these retrievals of the plan, not all: a revision's added ones
    ) -> None:
        self.rt, self.run_id, self.plan_ref, self.plan, self.manifest = rt, run_id, plan_ref, plan, manifest
        self.committed, self.saved = committed, saved
        self.context = RetrievalContext(run_id, manifest)
        self.pins = {pin: getattr(manifest, pin) for pin in STORE_PINS}
        by_id = {n.node_id: n for n in plan.nodes}
        order = plan.topological_order() or ()  # the contract refuses a plan with a cycle
        self.nodes = [by_id[i] for i in order if by_id[i].kind is TaskKind.RETRIEVAL and (only is None or i in only)]
        self._found: dict[str, tuple[Retrieved, str]] = {}  # each node and its result, for C08
        index_hash = canonical_hash({"plan_ref": plan_ref, "pins": self.pins})
        self.index_key = (RETRIEVAL.logical_task_id, index_hash, RETRIEVAL.program_version, plan.revision)

    async def run(self) -> EvidenceIndex:
        gate = asyncio.Semaphore(self.rt.retrieval.settings.node_concurrency)

        async def one(node: TaskNode) -> EvidenceIndexEntry:
            async with gate:
                return await self._node(node)

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(one(n)) for n in self.nodes]
        except* Exception as failed:  # noqa: BLE001 - raised as it is: the runner decides by its type
            first: BaseException = failed
            while isinstance(first, BaseExceptionGroup):
                first = first.exceptions[0]
            raise first from None
        return EvidenceIndex(
            run_id=self.run_id,
            plan_ref=self.plan_ref,
            plan_revision=self.plan.revision,
            entries=tuple(t.result() for t in tasks),
        )

    async def _node(self, node: TaskNode) -> EvidenceIndexEntry:
        if node.request is None:
            raise PlanNotRunnableError("a retrieval node has no request")
        input_hash = canonical_hash(
            {"request": node.request.model_dump(mode="json"), "service": node.capability_version, "pins": self.pins}
        )
        ref = self.committed.get((node.node_id, input_hash, RETRIEVAL.program_version, self.plan.revision))
        if ref is not None:
            return self._entry(node, ref, await asyncio.to_thread(self._load, ref))
        step = f"node:{node.node_id}@r{self.plan.revision}"
        stored = self.saved.get(step)
        result = None
        if stored is None:
            result = await self._answer(node)
            kept = await asyncio.to_thread(self._checkpoint, step, result)
            if kept["ref"] != canonical_ref(result):  # another worker answered it first: its answer stands
                result = None
            stored = kept
        if result is None:
            result = await asyncio.to_thread(self._load, stored["ref"])
        await asyncio.to_thread(self._commit, node, input_hash, stored, result)
        return self._entry(node, stored["ref"], result)

    async def _answer(self, node: TaskNode) -> EvidenceResult:
        def unanswered(status: EvidenceResultStatus, code: str | None = None) -> EvidenceResult:
            return EvidenceResult(
                request_id=node.request.request_id,
                service_id=node.capability_id,
                service_version=node.capability_version,
                status=status,
                unanswered_point_ids=node.request.point_ids,
                error_code=code,
            )

        if not node.runnable:
            return unanswered(EvidenceResultStatus.NOT_AVAILABLE)
        adapter = self.rt.retrieval.adapters.get(node.capability_id)
        if adapter is None or adapter.version != node.capability_version:
            logger.error(
                "retrieval: no adapter for %s at version %s, which the plan marks runnable",
                node.capability_id,
                node.capability_version,
            )
            return unanswered(EvidenceResultStatus.FAILED, "NO_ADAPTER")
        return await run_retrieval(adapter, node.request, self.context, self.rt.retrieval.settings)

    def _load(self, ref: str) -> EvidenceResult:
        content = self.rt.store.get(ref, classification=Classification.INTERNAL, authorization=_READER)
        return EvidenceResult.model_validate_json(content)

    def _put(self, content: bytes) -> dict[str, Any]:
        return described(
            self.rt.store.put(content, media_type="application/json", classification=Classification.INTERNAL)
        )

    def _checkpoint(self, step: str, result: EvidenceResult) -> dict[str, Any]:
        stored = self._put(canonical_json(result))
        with self.rt.db.transaction() as tx:
            return jobs.save_checkpoint(tx, self.run_id, step, stored)

    def _commit(self, node: TaskNode, input_hash: str, stored: dict[str, Any], result: EvidenceResult) -> None:
        failed = result.status is EvidenceResultStatus.FAILED
        with self.rt.db.transaction() as tx:
            repo = CaseStateRepository(tx)
            ref = register_described(repo, stored)
            repo.commit_task_result(
                case_run_id=self.run_id,
                logical_task_id=node.node_id,
                plan_revision=self.plan.revision,
                program_version=RETRIEVAL.program_version,
                input_hash=input_hash,
                result=TaskResult(
                    task_id=node.node_id,
                    status=TaskStatus.FAILED_PERMANENT if failed else TaskStatus.SUCCEEDED,
                    output_artifact_refs=(ref,),
                    error_code=result.error_code,
                ),
            )

    def _entry(self, node: TaskNode, ref: str, result: EvidenceResult) -> EvidenceIndexEntry:
        self._found[node.node_id] = (Retrieved(node, result), ref)
        return EvidenceIndexEntry(
            node_id=node.node_id,
            service_id=node.capability_id,
            claim_id=node.claim_id,
            status=result.status,
            result_ref=ref,
            blocked_point_ids=result.blocked_point_ids,
            unsearched_point_ids=result.unsearched_point_ids,
        )

    @property
    def retrieved(self) -> list[tuple[Retrieved, str]]:
        """In the plan's order, never the order they finished in: C08's input must be the same every time."""
        return [self._found[n.node_id] for n in self.nodes if n.node_id in self._found]

    def finish(self, index: EvidenceIndex, *, last: bool = True) -> str:
        """The index and the state it brings, in one transaction; ``last``: the job's end too. Its ref."""
        stored = self._put(canonical_json(index))
        statuses = [e.status.value for e in index.entries]
        detail = {"needs_review": index.needs_review} | {s: statuses.count(s) for s in sorted(set(statuses))}
        with self.rt.db.transaction() as tx:
            repo = CaseStateRepository(tx)
            ref = register_described(repo, stored)
            repo.commit_task_result(
                case_run_id=self.run_id,
                logical_task_id=RETRIEVAL.logical_task_id,
                plan_revision=self.plan.revision,
                program_version=RETRIEVAL.program_version,
                input_hash=self.index_key[1],
                result=TaskResult(
                    task_id=RETRIEVAL.logical_task_id, status=TaskStatus.SUCCEEDED, output_artifact_refs=(ref,)
                ),
            )
            repo.record_state(self.run_id, RETRIEVAL.done_state, detail)
            if last:
                jobs.finish(tx, self.run_id, status="SUCCEEDED")
        logger.info("retrieval: run %s: %s", self.run_id, ", ".join(f"{s} {statuses.count(s)}" for s in set(statuses)))
        return ref


def canonical_ref(result: EvidenceResult) -> str:
    return f"sha256:{canonical_hash(result)}"
