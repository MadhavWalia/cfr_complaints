"""How C08 judged a release's cases, in counts only: safe to share, as nothing in it is a case's.

What a trial needs before anything else is built on C08: how often the guidance answered, how often
an answer couldn't be shown, why points stay open, and what the second search (step 5) does or would do.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from cfr_v2.contracts import CoverageReport, CoverageResult, PointCoverage, PointOutcome, PointPriority

from .again import SECOND_SEARCHES_PER_CASE, qualifies, searches_again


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
    searched_again: Counter[str] = field(default_factory=Counter)  # the outcomes of points step 5 searched again
    # Runs whose C08 searches again (LDR-0064): the points it searched again, and those that qualified too but the
    # case's limit left out, with the cases that searched and those the limit left a point out of
    cases_searched: int = 0
    left_out: int = 0
    cases_left_out: int = 0
    not_searchable: int = 0  # chosen, within the limit, but no document store could be searched again for them
    unknown_version: int = 0  # runs at a C08 version this code doesn't run: counted nowhere below
    # Runs whose C08 doesn't (phase L): what would qualify, and how much of it the limit would leave out
    would_qualify: int = 0
    would_leave_out: int = 0
    over_limit: int = 0


def tally(cases: Iterable[tuple[CoverageReport, Sequence[CoverageResult]]]) -> Tally:
    t = Tally()
    for report, results in cases:
        t.runs += 1
        for claim in report.claims:
            (t.case_level if claim.claim_id is None else t.readiness)[claim.readiness.value] += 1
        t.review.update(f.cause.value for f in report.review)
        searches, again = 0, Counter()  # what qualifies still, and the outcomes of the points searched again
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
                again[point.outcome.value] += 1
        second = _searches_again(results)
        if second is None:
            t.unknown_version += 1
        elif second:
            t.searched_again.update(again)  # a run at an unknown version is counted apart, its searches too
            searched = sum(again.values())
            t.cases_searched += searched > 0
            # ``choose`` takes the first qualifying points up to the limit, those searched among them; a point it
            # chose that still qualifies had no document store to search again
            left_out = max(searched + searches - SECOND_SEARCHES_PER_CASE, 0)
            t.left_out += left_out
            t.cases_left_out += left_out > 0
            t.not_searchable += searches - left_out
        else:
            t.would_qualify += searches
            t.would_leave_out += max(searches - SECOND_SEARCHES_PER_CASE, 0)
            t.over_limit += searches > SECOND_SEARCHES_PER_CASE
    return t


def _searches_again(results: Sequence[CoverageResult]) -> bool | None:
    """Whether the run's C08 version has the second search, by the version its results were judged with; None
    for a version this code doesn't run, which could be either."""
    found = False
    for r in results:
        try:
            found |= searches_again(r.program_version)
        except ValueError:
            return None
    return found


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
    limit = f"the limit of {SECOND_SEARCHES_PER_CASE} a case"
    searched = sum(t.searched_again.values())
    if searched or t.left_out or t.not_searchable:
        out.append(
            f"second searches: {searched:,} points in {t.cases_searched:,} cases;"
            f" {limit} left out {t.left_out:,} more that qualified, in {t.cases_left_out:,} cases"
            + (f"; {t.not_searchable:,} chosen had no document store to search again" if t.not_searchable else "")
        )
    if searched:
        out.append(
            f"searched again: {searched:,} points, now "
            + ", ".join(f"{o} {share(t.searched_again[o], searched)}" for o in PointOutcome if t.searched_again[o])
        )
    if t.would_qualify:
        out.append(
            f"in runs without the second search, would qualify for one: {t.would_qualify:,} points;"
            f" {limit} would leave out {t.would_leave_out:,}, in {t.over_limit:,} cases"
        )
    if t.unknown_version:
        out.append(
            f"runs at a C08 version this code doesn't run, so not counted for second searches: {t.unknown_version:,}"
        )
    return out
