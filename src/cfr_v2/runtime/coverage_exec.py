"""C08 in the worker (LDR-0062, LDR-0064): after the plan's retrievals, its coverage tasks, the second search,
then the run's report.

A coverage task judges the points its branch owns: a claim's, or the case-level check's. Like a retrieval it
is checkpointed once judged and committed under its node id, its input and the plan's revision, so a resumed
run never pays for it twice. At ``cover-2`` up to three essential questions the guidance left open are then
searched again, as plan revision 1, and read again. The report then says how ready each claim is, and why a
person must look, and the run is COVERAGE_READY.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from typing import Any, Protocol

from cfr_v2.contracts import (
    AuthorizationContext,
    Classification,
    CoverageReport,
    CoverageResult,
    EvidenceIndex,
    EvidenceRequest,
    ExecutionPlan,
    PointCoverage,
    Readiness,
    RevisedPlan,
    TaskKind,
    TaskNode,
    TaskResult,
    TaskStatus,
    VerificationPoint,
    VerificationSet,
    canonical_hash,
    canonical_json,
)
from cfr_v2.coverage import Retrieved, Subject, claims_coverage, gather, review_flags
from cfr_v2.coverage.again import RANK, better, choose, new_sections, revise, searches_again
from cfr_v2.state import CaseStateRepository
from cfr_v2.telemetry import get_logger, set_attributes, span

from . import jobs
from .context import Runtime
from .outputs import described, register_described
from .stages import COVERAGE

logger = get_logger(__name__)

_READER = AuthorizationContext(principal=COVERAGE.logical_task_id, purpose="verification points, evidence results")
REVISION_TASK = "plan.revision"  # the revised plan's task: never a stage's name (``c08.``), as it isn't one

# Runs a revision's added retrievals (C07), and gives their index and results, each marked as the second search.
SearchAgain = Callable[[RevisedPlan, str], Awaitable[tuple[EvidenceIndex, list[tuple[Retrieved, str]]]]]


class Coverer(Protocol):
    versions: tuple[str, ...]  # the C08 versions it runs

    async def cover(
        self,
        points: Sequence[VerificationPoint],
        retrieved: Sequence[Retrieved],
        subject: Subject,
        shown: Sequence[VerificationPoint] = (),  # points whose sections are shown, not asked about
    ) -> tuple[PointCoverage, ...]: ...


class CoverageFailedError(RuntimeError):
    """C08 failed in a way no retry can help: the run fails at coverage, for the cause it is raised from."""


class CoverageNotRunnableError(CoverageFailedError):
    """The plan's coverage can't run under this release. Names codes only."""


def coverage_nodes(plan: ExecutionPlan, versions: Sequence[str]) -> tuple[list[TaskNode], str]:
    """The plan's coverage tasks, and their version. All must be at one version this worker runs: a plan made
    for another release would be judged by a program it was never meant for."""
    nodes = [n for n in plan.nodes if n.kind is TaskKind.COVERAGE]
    found = {n.capability_version for n in nodes}
    if len(found) > 1 or not found <= set(versions):
        raise CoverageNotRunnableError(f"the plan's coverage tasks aren't at one of {', '.join(versions)}")
    return nodes, next(iter(found), versions[-1])


async def _all[T](jobs_: Sequence[Coroutine[Any, Any, T]], concurrency: int) -> list[T]:
    """Run them at most ``concurrency`` at a time; the first failure is raised as it is: the runner decides by
    its type."""
    gate = asyncio.Semaphore(concurrency)

    async def one(job: Coroutine[Any, Any, T]) -> T:
        async with gate:
            return await job

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(j)) for j in jobs_]
    except* Exception as failed:  # noqa: BLE001
        first: BaseException = failed
        while isinstance(first, BaseExceptionGroup):
            first = first.exceptions[0]
        raise first from None
    return [t.result() for t in tasks]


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
        search_again: SearchAgain | None = None,  # needed at a version with the second search
    ) -> None:
        self.rt, self.coverer, self.run_id, self.case_id = rt, coverer, run_id, case_id
        self.plan, self.index_ref = plan, index_ref
        self.retrieved = [r for r, _ in retrieved]
        self.refs = sorted(ref for _, ref in retrieved)  # what every coverage task reads
        self.committed, self.saved, self.concurrency = committed, saved, concurrency
        self.nodes, self.version = coverage_nodes(plan, coverer.versions)
        self.search_again = search_again
        if searches_again(self.version) and search_again is None:
            raise CoverageNotRunnableError(f"C08 {self.version} searches again, and nothing here can search")
        self._index: dict[str, Any] | None = None  # the second search's index, stored, to register with the report

    async def run(self) -> CoverageReport:
        points = await asyncio.to_thread(self._points)
        done = await _all(
            [self._node(n, [p for p in points.points if p.claim_id == n.claim_id]) for n in self.nodes],
            self.concurrency,
        )
        revision, index_ref = self.plan.revision, self.index_ref
        if searches_again(self.version) and (
            chosen := choose(points, {p.point_id: p for _, _, r in done for p in r.points})
        ):
            done, revision = await self._again(points, done, chosen)
        covered = {p.point_id: p for _, _, result in done for p in result.points}
        refs = {node.claim_id: ref for node, ref, result in done if result.points}
        claims = claims_coverage(points, covered, refs)
        if self._index is not None:
            index_ref = self._index["ref"]
        return CoverageReport(
            run_id=self.run_id,
            index_ref=index_ref,
            plan_revision=revision,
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

        async def judge() -> CoverageResult:
            judged = await self.coverer.cover(points, self.retrieved, self._subject(node)) if points else ()
            return CoverageResult(
                run_id=self.run_id,
                claim_id=node.claim_id,
                plan_revision=self.plan.revision,
                program_version=node.capability_version,
                points=judged,
            )

        ref, result = await self._task(node, input_hash, self.plan.revision, judge)
        return node, ref, result

    async def _task(
        self, node: TaskNode, input_hash: str, revision: int, judge: Callable[[], Awaitable[CoverageResult]]
    ) -> tuple[str, CoverageResult]:
        """A coverage task: its committed result, else its checkpoint, else judged now; then committed."""
        ref = self.committed.get((node.node_id, input_hash, self.version, revision))
        if ref is not None:
            return ref, await asyncio.to_thread(self._load, ref)
        step = f"node:{node.node_id}@r{revision}"
        stored = self.saved.get(step)
        if stored is None:
            stored = await asyncio.to_thread(self._checkpoint, step, await judge())
        result = await asyncio.to_thread(self._load, stored["ref"])  # another worker's, if it saved first
        await asyncio.to_thread(self._commit, node, input_hash, stored, revision)
        return stored["ref"], result

    async def _again(
        self,
        points: VerificationSet,
        done: list[tuple[TaskNode, str, CoverageResult]],
        chosen: Sequence[PointCoverage],
    ) -> tuple[list[tuple[TaskNode, str, CoverageResult]], int]:
        """The second search (LDR-0064): the revision, its retrievals, then each claim's chosen points read
        again with the first sections and the new ones. Only the claims with a chosen point change."""
        assert self.search_again is not None
        with span("c08.again", stage=COVERAGE.logical_task_id, case_run_id=self.run_id) as s:
            revised = revise(self.plan, chosen, self.retrieved)
            revision = revised.plan.revision
            plan_ref = await asyncio.to_thread(self._commit_revision, revised)
            added, found = await self.search_again(revised, plan_ref)
            again = [r for r, _ in found]
            first_index = await asyncio.to_thread(self._load_index, self.index_ref)
            index = EvidenceIndex(
                run_id=self.run_id,
                plan_ref=plan_ref,
                plan_revision=revision,
                entries=(*first_index.entries, *added.entries),
            )
            self._index = await asyncio.to_thread(self._put, canonical_json(index))
            evidence = sorted([*self.refs, *(ref for _, ref in found)])
            by_id = {p.point_id: p for p in points.points}
            owner = {p.point_id: i for i, (_, _, r) in enumerate(done) for p in r.points}
            wanted: dict[int, list[PointCoverage]] = {}
            for c in chosen:
                wanted.setdefault(owner[c.point_id], []).append(c)
            fresh = {c.point_id for c in chosen if new_sections(c.point_id, self.retrieved, again)}

            async def reread(i: int) -> tuple[int, str, CoverageResult]:
                node, first_ref, first = done[i]
                picked = [by_id[c.point_id] for c in wanted[i]]
                input_hash = canonical_hash(
                    {
                        "points": [p.model_dump(mode="json") for p in picked],
                        "evidence": evidence,
                        "first": first_ref,
                        "version": self.version,
                    }
                )

                async def judge() -> CoverageResult:
                    to_read = [p for p in picked if p.point_id in fresh]
                    # The claim's other points' sections too, as the first reading showed them: it stands only if
                    # it saw at least what the first did
                    asked = {p.point_id for p in to_read}
                    shown = [p for p in points.points if p.claim_id == node.claim_id and p.point_id not in asked]
                    everything = [*self.retrieved, *again]
                    read = await self.coverer.cover(to_read, everything, self._subject(node), shown) if to_read else ()
                    second = {c.point_id: c for c in read}
                    kept = {p.point_id: p for p in first.points}
                    for p in picked:
                        tried = gather([p], again)[0].sources
                        kept[p.point_id] = better(kept[p.point_id], second.get(p.point_id), tried)
                    return CoverageResult(
                        run_id=self.run_id,
                        claim_id=node.claim_id,
                        plan_revision=revision,
                        program_version=self.version,
                        points=tuple(kept[p.point_id] for p in first.points),
                    )

                ref, result = await self._task(node, input_hash, revision, judge)
                return i, ref, result

            redone = await _all([reread(i) for i in sorted(wanted)], self.concurrency)
            for i, ref, result in redone:
                done[i] = (done[i][0], ref, result)
            final = {p.point_id: p for _, _, r in done for p in r.points}
            moved = Counter(
                "improved" if RANK[final[c.point_id].outcome] > RANK[c.outcome] else "unchanged" for c in chosen
            )
            set_attributes(
                s,
                chosen=len(chosen),
                searches=len(revised.revision.added_node_ids),
                with_new_sections=len(fresh),
                improved=moved["improved"],
                unchanged=moved["unchanged"],
            )
        return done, revision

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

    def _load_index(self, ref: str) -> EvidenceIndex:
        content = self.rt.store.get(ref, classification=Classification.INTERNAL, authorization=_READER)
        return EvidenceIndex.model_validate_json(content)

    def _commit(self, node: TaskNode, input_hash: str, stored: dict[str, Any], revision: int) -> None:
        with self.rt.db.transaction() as tx:
            repo = CaseStateRepository(tx)
            ref = register_described(repo, stored)
            repo.commit_task_result(
                case_run_id=self.run_id,
                logical_task_id=node.node_id,
                plan_revision=revision,
                program_version=self.version,
                input_hash=input_hash,
                result=TaskResult(task_id=node.node_id, status=TaskStatus.SUCCEEDED, output_artifact_refs=(ref,)),
            )

    def _commit_revision(self, revised: RevisedPlan) -> str:
        """The revised plan, committed before its retrievals run, or found committed by an earlier attempt: the
        same first round makes the same revision. Its ref."""
        input_hash = canonical_hash({"plan": self.plan.revision, "revision": revised})
        ref = self.committed.get((REVISION_TASK, input_hash, self.version, revised.plan.revision))
        if ref is not None:
            return ref
        stored = self._put(canonical_json(revised))
        with self.rt.db.transaction() as tx:
            repo = CaseStateRepository(tx)
            ref = register_described(repo, stored)
            repo.commit_task_result(
                case_run_id=self.run_id,
                logical_task_id=REVISION_TASK,
                plan_revision=revised.plan.revision,
                program_version=self.version,
                input_hash=input_hash,
                result=TaskResult(task_id=REVISION_TASK, status=TaskStatus.SUCCEEDED, output_artifact_refs=(ref,)),
            )
        return ref

    def finish(self, report: CoverageReport) -> None:
        """The report, the run's last state and the job's end, in one transaction."""
        stored = self._put(canonical_json(report))
        counts = {r.value: sum(c.readiness is r for c in report.claims) for r in Readiness}
        detail = {"needs_review": report.needs_review} | {k: v for k, v in counts.items() if v}
        with self.rt.db.transaction() as tx:
            repo = CaseStateRepository(tx)
            ref = register_described(repo, stored)
            # The second search's index goes with the report: what the report was judged on, and readable as the run's
            also = (register_described(repo, self._index),) if self._index is not None else ()
            repo.commit_task_result(
                case_run_id=self.run_id,
                logical_task_id=COVERAGE.logical_task_id,
                plan_revision=report.plan_revision,
                program_version=self.version,
                input_hash=canonical_hash({"index_ref": self.index_ref, "version": self.version}),
                result=TaskResult(
                    task_id=COVERAGE.logical_task_id, status=TaskStatus.SUCCEEDED, output_artifact_refs=(ref, *also)
                ),
            )
            repo.record_state(self.run_id, COVERAGE.done_state, detail)
            jobs.finish(tx, self.run_id, status="SUCCEEDED")
        logger.info("coverage: run %s: %s", self.run_id, ", ".join(f"{k} {v}" for k, v in detail.items()))
