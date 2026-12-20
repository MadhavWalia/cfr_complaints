"""How ready each claim is, from its points' outcomes, and why a person has to look at the case."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from cfr_v2.contracts import (
    COVERAGE_CAUSES,
    ClaimCoverage,
    ClaimVerificationOutcome,
    OpenPoint,
    PointCoverage,
    PointPriority,
    Readiness,
    ReviewCause,
    ReviewFlag,
    VerificationSet,
)


def claims_coverage(
    points: VerificationSet, covered: Mapping[str, PointCoverage], results: Mapping[str | None, str]
) -> tuple[ClaimCoverage, ...]:
    """Every claim's readiness, and the case-level check's if it has points. ``results``: where each one's
    ``CoverageResult`` is. A point shared by claims counts for each."""
    claims = []
    for claim in points.claims:
        if claim.outcome is ClaimVerificationOutcome.VERIFIED:
            claims.append(_coverage(claim.claim_id, points, covered, results))
        else:
            claims.append(ClaimCoverage(claim_id=claim.claim_id, readiness=Readiness.NOT_ASSESSED))
    if points.points_for(None):
        claims.append(_coverage(None, points, covered, results))
    return tuple(claims)


def _coverage(
    claim_id: str | None,
    points: VerificationSet,
    covered: Mapping[str, PointCoverage],
    results: Mapping[str | None, str],
) -> ClaimCoverage:
    core = [covered[p.point_id] for p in points.points_for(claim_id) if p.priority is PointPriority.CORE]
    still_open = tuple(
        OpenPoint(point_id=c.point_id, outcome=c.outcome, reason=c.reason, missing=c.missing) for c in core if c.is_open
    )
    return ClaimCoverage(
        claim_id=claim_id,
        readiness=Readiness.READY if core and not still_open else Readiness.LIMITED,
        core_point_ids=tuple(c.point_id for c in core),
        open_points=still_open,
        result_ref=results.get(claim_id),
    )


def review_flags(
    points: VerificationSet, covered: Mapping[str, PointCoverage], claims: Iterable[ClaimCoverage]
) -> tuple[ReviewFlag, ...]:
    """A failure is flagged also where another source gave the answer, or the point isn't essential: what
    failed might have said otherwise."""
    flags = []
    for claim in claims:
        if claim.readiness is Readiness.NOT_ASSESSED:
            flags.append(ReviewFlag(cause=ReviewCause.NOT_ASSESSED, claim_id=claim.claim_id))
            continue
        if claim.readiness is Readiness.LIMITED:
            ids = tuple(p.point_id for p in claim.open_points)
            flags.append(ReviewFlag(cause=ReviewCause.LIMITED, claim_id=claim.claim_id, point_ids=ids))
        own = [covered[p.point_id] for p in points.points_for(claim.claim_id)]
        for reason, cause in COVERAGE_CAUSES.items():
            ids = tuple(c.point_id for c in own if reason in (c.reason, *(s.reason for s in c.sources)))
            if ids:
                flags.append(ReviewFlag(cause=cause, claim_id=claim.claim_id, point_ids=ids))
    return tuple(flags)
