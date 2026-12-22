"""How C08 judged a release's cases, in counts only: safe to share, as nothing in it is a case's.

What a trial needs before anything else is built on C08: how often the guidance answered, how often
an answer couldn't be shown, why points stay open, and what the second search (step 5) does or would do.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from cfr_v2.contracts import CoverageReport, CoverageResult, PointCoverage, PointOutcome, PointPriority

from .again import SECOND_SEARCHES_PER_CASE, qualifies


def kind_of(point: PointCoverage) -> str:
    """Guidance, records, or both, by the services asked."""
    guidance = {s.is_guidance for s in point.sources}
    return "both" if len(guidance) == 2 else "guidance" if True in guidance else "records"


@dataclass
class Tally:
    runs: int = 0
    readiness: Counter[str] = field(default_factory=Counter)
    case_level: Counter[str] = field(default_factory=Counter)
    review: Counter[str] = field(default_factory=Counter)
    outcomes: Counter[tuple[str, str, str]] = field(default_factory=Counter)  # kind, priority, outcome
    reasons: Counter[str] = field(default_factory=Counter)  # of open essential points
    timing: Counter[str] = field(default_factory=Counter)
    quotes: int = 0
    answers_with_quotes: int = 0
    conditions: int = 0
    disagree: int = 0
    follow_ups: int = 0
    second_searches: int = 0
    searched_again: Counter[str] = field(default_factory=Counter)  # the outcomes of points step 5 searched again
    over_limit: int = 0  # cases where more than the limit would qualify


def tally(cases: Iterable[tuple[CoverageReport, Sequence[CoverageResult]]]) -> Tally:
    t = Tally()
    for report, results in cases:
        t.runs += 1
        for claim in report.claims:
            (t.case_level if claim.claim_id is None else t.readiness)[claim.readiness.value] += 1
        t.review.update(f.cause.value for f in report.review)
        searches = 0
        for point in (p for r in results for p in r.points):
            t.outcomes[kind_of(point), point.priority.value, point.outcome.value] += 1
            if point.priority is PointPriority.CORE and point.is_open:
                t.reasons[str(point.reason.value if point.reason else f"{point.outcome.value}, read")] += 1
            if point.quotes:
                t.answers_with_quotes += 1
                t.quotes += len(point.quotes)
                t.timing.update(q.timing.value for q in point.quotes)
            t.conditions += bool(point.applies_when)
            t.disagree += point.sources_disagree
            t.follow_ups += point.follow_up is not None
            searches += qualifies(point)
            if point.searched_again:
                t.searched_again[point.outcome.value] += 1
        t.second_searches += min(searches, SECOND_SEARCHES_PER_CASE)
        t.over_limit += searches > SECOND_SEARCHES_PER_CASE
    return t


def lines(t: Tally) -> list[str]:
    """The summary as text: counts and fixed labels, never an id or a word of a case."""

    def share(n: int, of: int) -> str:
        return f"{n:,} ({n / of:.0%})" if of else f"{n:,}"

    out = [f"cases: {t.runs:,}"]
    claims = sum(t.readiness.values())
    out.append("claims: " + ", ".join(f"{k} {share(v, claims)}" for k, v in sorted(t.readiness.items())))
    if t.case_level:
        out.append("case-level checks: " + ", ".join(f"{k} {v:,}" for k, v in sorted(t.case_level.items())))
    out.append("flagged for a person, by cause: " + ", ".join(f"{k} {v:,}" for k, v in t.review.most_common()))
    out.append("")
    out.append("points, by what answers them and whether essential:")
    for kind in ("guidance", "records", "both"):
        for priority in (PointPriority.CORE.value, PointPriority.SUPPORTING.value):
            found = {o: n for (k, p, o), n in t.outcomes.items() if (k, p) == (kind, priority)}
            total = sum(found.values())
            if total:
                shown = ", ".join(f"{o} {share(found.get(o, 0), total)}" for o in PointOutcome if found.get(o))
                out.append(f"  {kind}, {priority}: {total:,}: {shown}")
    out.append("")
    out.append("why essential points stay open: " + ", ".join(f"{k} {v:,}" for k, v in t.reasons.most_common()))
    out.append(
        f"guidance answers with a quote: {t.answers_with_quotes:,}, {t.quotes:,} quotes;"
        f" timing {', '.join(f'{k} {v:,}' for k, v in sorted(t.timing.items())) or 'none'}"
    )
    out.append(
        f"with conditions: {t.conditions:,}; sources that disagree: {t.disagree:,}; better searches suggested: {t.follow_ups:,}"
    )
    per_case = f" ({t.second_searches / t.runs:.1f} a case)" if t.runs else ""
    out.append(
        f"qualify for a second search, not yet searched again: {t.second_searches:,}{per_case};"
        f" {t.over_limit:,} cases have more than {SECOND_SEARCHES_PER_CASE} that qualify"
    )
    if t.searched_again:
        searched = sum(t.searched_again.values())
        out.append(
            f"searched again: {searched:,} points, now "
            + ", ".join(f"{o} {share(t.searched_again[o], searched)}" for o in PointOutcome if t.searched_again[o])
        )
    return out
