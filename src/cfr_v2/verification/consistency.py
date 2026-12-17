"""How much two runs of the same cases agree (LDR-0052 §8): the trial's ``--repeat``.

Points are matched across the runs by what they check: their claim, origins, check and answer kind,
never by their wording. Keys are counted as a multiset: a run with three points on one key and a run
with one agree on one of three. Over all the cases together:

- **points**: of every point key either run wrote, the share both wrote (Jaccard);
- **services**: of the matched points, the share naming the same services;
- **count change**: per claim (and the case-level check), how much the number of points moved,
  relative to its mean, averaged;
- **keywords**: of matched points that both search, the mean Jaccard of their low-level keywords;
- **items missing their check**: linked requests and statements flagged in either run
  (``NOT_COVERED`` or ``REQUIRED_CHECK_MISSING``).

verify-1 sets have no check kinds, so their points match on claim and origins alone. Counts and ids
only: nothing here holds a question or a query.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from cfr_v2.contracts import VerificationIssue, VerificationPoint, VerificationSet

# LDR-0052 §8, proposed: a repeat run passes when it meets them all.
TARGETS = {"points": 0.85, "services": 0.90, "count_change": 0.15, "keywords": 0.6}
UNCHECKED = (VerificationIssue.NOT_COVERED, VerificationIssue.REQUIRED_CHECK_MISSING)

Key = tuple[str | None, frozenset[str], str | None, str | None]


def point_key(p: VerificationPoint) -> Key:
    return (p.claim_id, frozenset(p.origins), p.check_kind, p.answer_kind)


def _jaccard(one: set, other: set) -> float | None:
    union = one | other
    return len(one & other) / len(union) if union else None


@dataclass(frozen=True)
class Agreement:
    cases: int
    points: float | None
    services: float | None
    count_change: float | None
    keywords: float | None
    items_missing_check: int

    def lines(self) -> list[str]:
        def shown(value: float | None, target: float, most: bool = False) -> str:
            if value is None:
                return "n/a"
            met = value <= target if most else value >= target
            return f"{value:.2f} ({'≤' if most else '≥'} {target:.2f}: {'met' if met else 'NOT met'})"

        return [
            f"repeat runs of {self.cases} cases:",
            f"  point agreement {shown(self.points, TARGETS['points'])}",
            f"  services agreement {shown(self.services, TARGETS['services'])}",
            f"  points per claim change {shown(self.count_change, TARGETS['count_change'], most=True)}",
            f"  keyword agreement {shown(self.keywords, TARGETS['keywords'])}",
            f"  items missing their check in either run: {self.items_missing_check}",
        ]


def _by_key(points: Sequence[VerificationPoint]) -> dict[Key, list[VerificationPoint]]:
    """Points by key, in their order: several points can share one, and each counts."""
    found: dict[Key, list[VerificationPoint]] = {}
    for p in points:
        found.setdefault(point_key(p), []).append(p)
    return found


def _best_pairs(
    mine: Sequence[VerificationPoint], theirs: Sequence[VerificationPoint]
) -> list[tuple[VerificationPoint, VerificationPoint]]:
    """The points of one key paired across the runs, closest first (the same services, then the most
    shared keywords), so the order a run wrote them in doesn't count as a difference."""

    def closeness(a: VerificationPoint, b: VerificationPoint) -> tuple[bool, float]:
        words = [set(p.search.low_level_keywords) if p.search else set() for p in (a, b)]
        return set(a.services) == set(b.services), _jaccard(*words) or 0.0

    ranked = sorted(
        ((i, j) for i in range(len(mine)) for j in range(len(theirs))),
        key=lambda ij: closeness(mine[ij[0]], theirs[ij[1]]),
        reverse=True,
    )
    pairs, used_mine, used_theirs = [], set(), set()
    for i, j in ranked:
        if i not in used_mine and j not in used_theirs:
            used_mine.add(i)
            used_theirs.add(j)
            pairs.append((mine[i], theirs[j]))
    return pairs


def compare(pairs: Sequence[tuple[VerificationSet, VerificationSet]]) -> Agreement:
    """Pooled over the cases: each pair is one case's two runs."""
    both = either = same_services = matched = 0
    keyword_scores: list[float] = []
    changes: list[float] = []
    missing = 0
    for first, second in pairs:
        one, other = _by_key(first.points), _by_key(second.points)
        for key in one.keys() | other.keys():  # a multiset: two points with one key count twice
            mine, theirs = one.get(key, []), other.get(key, [])
            both += min(len(mine), len(theirs))
            either += max(len(mine), len(theirs))
        for a, b in (pair for key in one.keys() & other.keys() for pair in _best_pairs(one[key], other[key])):
            matched += 1
            same_services += set(a.services) == set(b.services)
            if a.search and b.search:
                score = _jaccard(set(a.search.low_level_keywords), set(b.search.low_level_keywords))
                if score is not None:
                    keyword_scores.append(score)
        for claim_id in {c.claim_id for c in first.claims if c.vertical_id} | {None}:
            n1, n2 = len(first.points_for(claim_id)), len(second.points_for(claim_id))
            if n1 or n2:
                changes.append(abs(n1 - n2) / ((n1 + n2) / 2))
        flagged = {(f.claim_id, f.ref) for s in (first, second) for f in s.findings if f.issue in UNCHECKED and f.ref}
        missing += len(flagged)
    return Agreement(
        cases=len(pairs),
        points=both / either if either else None,
        services=same_services / matched if matched else None,
        count_change=sum(changes) / len(changes) if changes else None,
        keywords=sum(keyword_scores) / len(keyword_scores) if keyword_scores else None,
        items_missing_check=missing,
    )
