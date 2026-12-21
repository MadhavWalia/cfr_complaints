"""What was found for each point, put together from the retrievals that were asked about it."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from cfr_v2.contracts import (
    EvidenceFact,
    EvidencePassage,
    EvidenceResult,
    FactRef,
    PointSource,
    TaskNode,
    VerificationPoint,
)


@dataclass(frozen=True)
class Retrieved:
    """A retrieval node of the plan, and its result."""

    node: TaskNode
    result: EvidenceResult
    second_search: bool = False


@dataclass(frozen=True)
class FoundFact:
    node_id: str
    fact: EvidenceFact

    @property
    def ref(self) -> FactRef:
        return FactRef(node_id=self.node_id, fact_id=self.fact.fact_id)


@dataclass(frozen=True)
class PointEvidence:
    point: VerificationPoint
    sources: tuple[PointSource, ...]  # every retrieval asked, also those that gave nothing
    facts: tuple[FoundFact, ...]
    passages: tuple[EvidencePassage, ...]


def gather(points: Iterable[VerificationPoint], retrieved: Sequence[Retrieved]) -> tuple[PointEvidence, ...]:
    """Each point's evidence. A point nobody was asked about is a fault in the plan, never "nothing found"."""
    gathered = []
    for point in points:
        asked = [r for r in retrieved if r.node.request and point.point_id in r.node.request.point_ids]
        if not asked:
            raise ValueError(f"no retrieval was asked about {point.point_id}")
        sources = tuple(
            PointSource(
                node_id=r.node.node_id,
                service_id=r.result.service_id,
                reason=r.result.why_unanswered(point.point_id),
                second_search=r.second_search,
            )
            for r in asked
        )
        facts = tuple(
            FoundFact(r.node.node_id, f) for r in asked for f in r.result.facts if f.point_id == point.point_id
        )
        passages = tuple(p for r in asked for p in r.result.passages if p.point_id == point.point_id)
        gathered.append(PointEvidence(point, sources, facts, passages))
    return tuple(gathered)
