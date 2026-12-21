"""C08 in the worker (LDR-0062): after the plan's retrievals, its coverage tasks, then the run's report.

A coverage task judges the points its branch owns: a claim's, or the case-level check's. Like a retrieval it
is checkpointed once judged and committed under its node id, its input and the plan's revision, so a resumed
run never pays for it twice. The report then says how ready each claim is, and why a person must look, and
the run is COVERAGE_READY.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from cfr_v2.contracts import (
    AuthorizationContext,
    Classification,
    CoverageReport,
    CoverageResult,
    EvidenceRequest,
    ExecutionPlan,
    PointCoverage,
    Readiness,
    TaskKind,
    TaskNode,
    TaskResult,
    TaskStatus,
    VerificationPoint,
    VerificationSet,
    canonical_hash,
    canonical_json,
)
from cfr_v2.coverage import Retrieved, Subject, claims_coverage, review_flags
from cfr_v2.state import CaseStateRepository
from cfr_v2.telemetry import get_logger

from . import jobs
from .context import Runtime
from .outputs import described, register_described
from .stages import COVERAGE

logger = get_logger(__name__)

_READER = AuthorizationContext(principal=COVERAGE.logical_task_id, purpose="verification points, evidence results")


class Coverer(Protocol):
    version: str

    async def cover(
        self, points: Sequence[VerificationPoint], retrieved: Sequence[Retrieved], subject: Subject
    ) -> tuple[PointCoverage, ...]: ...


class CoverageFailedError(RuntimeError):
    """C08 failed in a way no retry can help: the run fails at coverage, for the cause it is raised from."""


class CoverageNotRunnableError(CoverageFailedError):
    """The plan's coverage can't run under this release. Names codes only."""


def coverage_nodes(plan: ExecutionPlan, version: str) -> list[TaskNode]:
    """The plan's coverage tasks. All must be at the version this worker runs: a plan made for another
    release would be judged by a program it was never meant for."""
    nodes = [n for n in plan.nodes if n.kind is TaskKind.COVERAGE]
    if any(n.capability_version != version for n in nodes):
        raise CoverageNotRunnableError(f"the plan's coverage tasks aren't at {version}")
    return nodes


class CoverageExecutor:
    """One run's coverage. Its ``run`` goes on the model loop; storage and the database on threads."""

    def __init__(
        self,
        rt: Runtime,
        coverer: Coverer,
        *,
        run_id: str,
        case_id: str,
        plan: ExecutionPlan,
        index_ref: str,
        retrieved: Sequence[tuple[Retrieved, str]],  # each with its result's ref
        committed: Mapping[tuple[str, str, str, int], str],
        saved: Mapping[str, Any],
        concurrency: int,
    ) -> None:
        self.rt, self.coverer, self.run_id, self.case_id = rt, coverer, run_id, case_id
        self.plan, self.index_ref = plan, index_ref
        self.retrieved = [r for r, _ in retrieved]
        self.refs = sorted(ref for _, ref in retrieved)  # what every coverage task reads
        self.committed, self.saved, self.concurrency = committed, saved, concurrency
        self.nodes = coverage_nodes(plan, coverer.version)

    async def run(self) -> CoverageReport:
        points = await asyncio.to_thread(self._points)
        gate = asyncio.Semaphore(self.concurrency)

        async def one(node: TaskNode) -> tuple[TaskNode, str, CoverageResult]:
            async with gate:
                return await self._node(node, [p for p in points.points if p.claim_id == node.claim_id])

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(one(n)) for n in self.nodes]
        except* Exception as failed:  # noqa: BLE001 - raised as it is: the runner decides by its type
            first: BaseException = failed
            while isinstance(first, BaseExceptionGroup):
                first = first.exceptions[0]
            raise first from None
        done = [t.result() for t in tasks]
        covered = {p.point_id: p for _, _, result in done for p in result.points}
        refs = {node.claim_id: ref for node, ref, result in done if result.points}
        claims = claims_coverage(points, covered, refs)
        return CoverageReport(
            run_id=self.run_id,
            index_ref=self.index_ref,
            plan_revision=self.plan.revision,
            claims=claims,
            review=review_flags(points, covered, claims),
        )

    def _points(self) -> VerificationSet:
        content = self.rt.store.get(
            self.plan.verification_ref, classification=Classification.INTERNAL, authorization=_READER
        )
        return VerificationSet.model_validate_json(content)

    async def _node(self, node: TaskNode, points: Sequence[VerificationPoint]) -> tuple[TaskNode, str, CoverageResult]:
        input_hash = canonical_hash(
            {
                "points": [p.model_dump(mode="json") for p in points],
                "evidence": self.refs,
                "version": node.capability_version,
            }
        )
        ref = self.committed.get((node.node_id, input_hash, COVERAGE.program_version, self.plan.revision))
        if ref is not None:
            return node, ref, await asyncio.to_thread(self._load, ref)
        step = f"node:{node.node_id}@r{self.plan.revision}"
        stored = self.saved.get(step)
        if stored is None:
            judged = await self.coverer.cover(points, self.retrieved, self._subject(node)) if points else ()
            result = CoverageResult(
                run_id=self.run_id,
                claim_id=node.claim_id,
                plan_revision=self.plan.revision,
                program_version=node.capability_version,
                points=judged,
            )
            stored = await asyncio.to_thread(self._checkpoint, step, result)
        result = await asyncio.to_thread(self._load, stored["ref"])  # another worker's, if it saved first
        await asyncio.to_thread(self._commit, node, input_hash, stored)
        return node, stored["ref"], result

    def _subject(self, node: TaskNode) -> Subject:
        """The claim as its own retrievals were asked about it: none of them carries anything else."""
        request: EvidenceRequest | None = next(
            (r.node.request for r in self.retrieved if r.node.request is not None and r.node.claim_id == node.claim_id),
            None,
        )
        return Subject(
            case_id=self.case_id,
            claim_id=node.claim_id,
            statement=request.statement if request else None,
            vertical=node.vertical_id,
            event_start=request.event_window_start if request else None,
            event_end=request.event_window_end if request else None,
        )

    def _load(self, ref: str) -> CoverageResult:
        content = self.rt.store.get(ref, classification=Classification.INTERNAL, authorization=_READER)
        return CoverageResult.model_validate_json(content)

    def _put(self, content: bytes) -> dict[str, Any]:
        return described(
            self.rt.store.put(content, media_type="application/json", classification=Classification.INTERNAL)
        )

    def _checkpoint(self, step: str, result: CoverageResult) -> dict[str, Any]:
        stored = self._put(canonical_json(result))
        with self.rt.db.transaction() as tx:
            return jobs.save_checkpoint(tx, self.run_id, step, stored)

    def _commit(self, node: TaskNode, input_hash: str, stored: dict[str, Any]) -> None:
        with self.rt.db.transaction() as tx:
            repo = CaseStateRepository(tx)
            ref = register_described(repo, stored)
            repo.commit_task_result(
                case_run_id=self.run_id,
                logical_task_id=node.node_id,
                plan_revision=self.plan.revision,
                program_version=COVERAGE.program_version,
                input_hash=input_hash,
                result=TaskResult(task_id=node.node_id, status=TaskStatus.SUCCEEDED, output_artifact_refs=(ref,)),
            )

    def finish(self, report: CoverageReport) -> None:
        """The report, the run's last state and the job's end, in one transaction."""
        stored = self._put(canonical_json(report))
        counts = {r.value: sum(c.readiness is r for c in report.claims) for r in Readiness}
        detail = {"needs_review": report.needs_review} | {k: v for k, v in counts.items() if v}
        with self.rt.db.transaction() as tx:
            repo = CaseStateRepository(tx)
            ref = register_described(repo, stored)
            repo.commit_task_result(
                case_run_id=self.run_id,
                logical_task_id=COVERAGE.logical_task_id,
                plan_revision=self.plan.revision,
                program_version=COVERAGE.program_version,
                input_hash=canonical_hash({"index_ref": self.index_ref, "version": self.coverer.version}),
                result=TaskResult(
                    task_id=COVERAGE.logical_task_id, status=TaskStatus.SUCCEEDED, output_artifact_refs=(ref,)
                ),
            )
            repo.record_state(self.run_id, COVERAGE.done_state, detail)
            jobs.finish(tx, self.run_id, status="SUCCEEDED")
        logger.info("coverage: run %s: %s", self.run_id, ", ".join(f"{k} {v}" for k, v in detail.items()))
