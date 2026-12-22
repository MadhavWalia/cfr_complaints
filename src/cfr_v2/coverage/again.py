"""The second search (LDR-0064): which essential questions are searched again, the plan revision that asks
for it, and which of the two outcomes stands. Code only: the reading itself is ``reading.cover``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from cfr_v2.contracts import (
    ExecutionPlan,
    PlanRevision,
    PlanRevisionTrigger,
    PointCoverage,
    PointOutcome,
    PointPriority,
    PointSource,
    RevisedPlan,
    SectionRef,
    TaskEdge,
    TaskKind,
    TaskNode,
    VerificationSet,
)
from cfr_v2.contracts.evidence import DOCUMENT_SERVICES

from .evidence import Retrieved

SECOND_SEARCHES_PER_CASE = 3  # LDR-0062 §5
AGAIN = ".again"  # the new retrieval's id: the first one's, and this
FIRST_VERSION = "cover-1"  # C08 without the second search: phase L's runs keep it
# What the worker runs, the current one last. Listed, not derived from COVER_VERSION: a new version (an optimized
# prompt, LDR-0065) is added here and in runtime.stages, so the runs pinned at the older ones still run.
VERSIONS = (FIRST_VERSION, "cover-2")

# The better outcome stands. UNAVAILABLE says nothing about the guidance, so it is the worst.
RANK = {PointOutcome.ANSWERED: 3, PointOutcome.PARTIAL: 2, PointOutcome.NOT_FOUND: 1, PointOutcome.UNAVAILABLE: 0}


def searches_again(version: str) -> bool:
    """Whether a run at this C08 version gets the second search."""
    if version not in VERSIONS:
        raise ValueError(f"C08 {version} isn't one this code runs")
    return version != FIRST_VERSION


def qualifies(point: PointCoverage) -> bool:
    """An essential guidance point that fell short, with a better search to try: step 5's trigger."""
    return (
        point.priority is PointPriority.CORE
        and point.outcome in (PointOutcome.NOT_FOUND, PointOutcome.PARTIAL)
        and point.follow_up is not None
        and all(s.is_guidance for s in point.sources)
        and not point.searched_again
    )


def choose(points: VerificationSet, covered: Mapping[str, PointCoverage]) -> tuple[PointCoverage, ...]:
    """At most three: NOT_FOUND before PARTIAL, then in claim order (the case-level check last), then in
    point order."""
    claims = {c.claim_id: i for i, c in enumerate(points.claims)}
    order = {p.point_id: (claims.get(p.claim_id, len(claims)), i) for i, p in enumerate(points.points)}
    found = [covered[p.point_id] for p in points.points if p.point_id in covered and qualifies(covered[p.point_id])]
    found.sort(key=lambda c: (c.outcome is PointOutcome.PARTIAL, order[c.point_id]))
    return tuple(found[:SECOND_SEARCHES_PER_CASE])


def revise(plan: ExecutionPlan, chosen: Sequence[PointCoverage], retrieved: Iterable[Retrieved]) -> RevisedPlan:
    """The next revision: one new retrieval per document store first asked about a chosen point, with only the
    chosen points, each with its follow-up in place of its search. Its results go where the first one's went."""
    follow = {c.point_id: c.follow_up for c in chosen}
    added: list[TaskNode] = []
    edges: list[TaskEdge] = []
    for r in retrieved:
        node, request = r.node, r.node.request
        if not (node.kind is TaskKind.RETRIEVAL and node.runnable and request is not None):
            continue
        if not node.capability_id.startswith(DOCUMENT_SERVICES):
            continue
        asked = [p for p in request.points if p.point_id in follow]
        if not asked:
            continue
        again = f"{node.node_id}{AGAIN}"
        points = tuple(p.model_copy(update={"search": follow[p.point_id]}) for p in asked)
        added.append(
            TaskNode.model_validate(
                node.model_dump()
                | {
                    "node_id": again,
                    "point_ids": tuple(p.point_id for p in points),
                    "request": request.model_dump() | {"points": [p.model_dump() for p in points]},
                }
            )
        )
        edges += [TaskEdge(upstream=again, downstream=e.downstream) for e in plan.edges if e.upstream == node.node_id]
    if not added:
        raise ValueError("no document store was asked about the chosen points")
    revised = ExecutionPlan.model_validate(
        plan.model_dump()
        | {
            "revision": plan.revision + 1,
            "nodes": [n.model_dump() for n in (*plan.nodes, *added)],
            "edges": [e.model_dump() for e in (*plan.edges, *edges)],
            "runnable_retrievals": plan.runnable_retrievals + len(added),
        }
    )
    return RevisedPlan(
        plan=revised,
        revision=PlanRevision(
            run_id=plan.run_id,
            revision=revised.revision,
            previous_revision=plan.revision,
            trigger=PlanRevisionTrigger.MORE_EVIDENCE_REQUESTED,
            added_node_ids=tuple(n.node_id for n in added),
        ),
    )


def new_sections(point_id: str, first: Iterable[Retrieved], again: Iterable[Retrieved]) -> bool:
    """Whether the second search found a section for the point that the first didn't."""

    def sections(found: Iterable[Retrieved]) -> set[SectionRef]:
        return {SectionRef.of(p) for r in found for p in r.result.passages if p.point_id == point_id}

    return bool(sections(again) - sections(first))


def better(first: PointCoverage, second: PointCoverage | None, tried: Sequence[PointSource]) -> PointCoverage:
    """Which outcome stands. ``second``: the reading of the first sections and the new ones together, or None
    when nothing new came back. ``tried``: the second search's sources, kept either way, so it shows it was
    tried.

    The second reading saw everything the first did, so it stands unless it is worse. It stands also when the
    first search gave no section at all: "nothing came back" is no longer true."""
    if second is not None:
        first_read = any(s.is_guidance and s.reason is None for s in first.sources)
        if RANK[second.outcome] >= RANK[first.outcome] or not first_read:
            return second
    return PointCoverage.model_validate(first.model_dump() | {"sources": [*first.sources, *tried]})


__all__ = [
    "AGAIN",
    "FIRST_VERSION",
    "SECOND_SEARCHES_PER_CASE",
    "VERSIONS",
    "better",
    "choose",
    "new_sections",
    "qualifies",
    "revise",
    "searches_again",
]
