"""The outcome of a point, as far as code can tell: records, and guidance searches that found nothing.

What sections say is for the reading call. Where a rule must choose, it chooses "can't tell": a false
answer misleads every stage after this one.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal, InvalidOperation
from itertools import combinations

from cfr_v2.contracts import (
    CheckKind,
    CoverageReason,
    EvidenceFact,
    PointCoverage,
    PointOutcome,
    PointPriority,
    Searched,
    UnansweredReason,
    Value,
)
from cfr_v2.contracts.coverage import SEARCHED

from .evidence import FoundFact, PointEvidence

R = UnansweredReason
# When several services gave no answer, the reason to show: first what may work another time, then what a
# service that looked can say, then why one couldn't look. A service we don't have says the least.
REASON_ORDER = (
    R.FAILED, R.BLOCKED, R.DATA_NOT_LOADED, R.TRUNCATED,
    R.AMBIGUOUS, R.NOT_PROVEN, R.NOT_KEPT, R.NO_HISTORY, R.OUTSIDE_WINDOW,
    R.NO_KEY, R.NO_DATES, R.NO_CHECK, R.NO_THEME, R.NOT_APPROVED,
    R.NOT_CONNECTED, R.NOTHING_FOUND,
)  # fmt: skip


def needs_reading(evidence: PointEvidence, due_on: date | None = None) -> bool:
    """Sections came back, and the records don't settle the point by themselves."""
    records = judge_records(evidence, due_on)
    return bool(evidence.passages) and (records is None or records.is_open)


def judge_unread(evidence: PointEvidence, due_on: date | None = None) -> PointCoverage:
    """The outcome of a point with nothing to read."""
    if needs_reading(evidence, due_on):
        raise ValueError(f"{evidence.point.point_id} has sections to read")
    if (records := judge_records(evidence, due_on)) is not None:
        return records
    why = unsearched(evidence)
    if why is None:
        return _covered(evidence, PointOutcome.NOT_FOUND, reason=R.NOTHING_FOUND)
    return _covered(evidence, PointOutcome.UNAVAILABLE, reason=why)


def unsearched(evidence: PointEvidence) -> UnansweredReason | None:
    """Why "nothing there answers it" can't be said, or None if everything we have was searched."""
    # A second search that failed doesn't undo what the first one showed
    first = [s for s in evidence.sources if not s.second_search]
    looked = any(s.is_guidance and s.reason in (None, R.NOTHING_FOUND) for s in first)
    holding = {s.reason for s in first if not (looked and s.is_guidance and s.reason in SEARCHED)}
    return min((r for r in holding if r not in (None, R.NOTHING_FOUND)), key=REASON_ORDER.index, default=None)


def judge_records(evidence: PointEvidence, due_on: date | None = None) -> PointCoverage | None:
    """What the point's facts make of it, or None if it has none. ``due_on``: the day a promise was due."""
    if not evidence.facts:
        return None
    by_node: dict[str, list[EvidenceFact]] = defaultdict(list)
    for found in evidence.facts:
        by_node[found.node_id].append(found.fact)
    # One service with the whole answer is enough; its neighbours' facts are kept beside it
    cut_short = [next((f.incomplete for f in facts if f.incomplete), None) for facts in by_node.values()]
    reason: UnansweredReason | CoverageReason | None = None if None in cut_short else cut_short[0]
    absences = _absences(evidence.facts)
    if evidence.point.check_kind is CheckKind.KEPT:
        reason = _undecided(evidence.facts, absences, due_on) or reason
    return _covered(
        evidence,
        PointOutcome.ANSWERED if reason is None else PointOutcome.PARTIAL,
        reason=reason,
        facts=tuple(f.ref for f in evidence.facts),
        # As far as the best search for each missing thing goes, and no further than the least searched of them
        searched_through=min((max(s.end for s in searches) for searches in absences.values()), default=None),
        sources_disagree=disagree(evidence.facts),
    )


Thing = tuple[str, str | None]  # a fact's name and account: what it is about


def _absences(facts: Sequence[FoundFact]) -> dict[Thing, list[Searched]]:
    """Every search, of any service, that showed a thing to be missing."""
    absent: dict[Thing, list[Searched]] = defaultdict(list)
    for fact in (f.fact for f in facts):
        if fact.absent and fact.searched:
            absent[fact.name, fact.account_ref].append(fact.searched)
    return absent


def _undecided(
    facts: Sequence[FoundFact], absences: Mapping[Thing, Sequence[Searched]], due_on: date | None
) -> CoverageReason | None:
    """Why a promise with something missing can't be called broken yet, or None if it can be judged. All services
    count together: one thing done doesn't answer for another that is missing."""
    found = {(f.fact.name, f.fact.account_ref) for f in facts if not f.fact.absent}
    for thing, searches in absences.items():
        if thing in found:
            continue  # done, by another source: they disagree, and that is marked
        if due_on is None:
            return CoverageReason.NO_DUE_DATE
        if not any(s.holds(due_on) for s in searches):
            later = all(s.start > due_on for s in searches)
            return CoverageReason.SEARCHED_LATER if later else CoverageReason.NOT_DUE_YET
    return None


def disagree(facts: Sequence[FoundFact]) -> bool:
    """Two sources that can't both be right about the same thing. Only what can be compared is: a source's
    single fact of that name for that account. Two different events aren't a contradiction."""
    named: dict[Thing, dict[tuple[str, str], list[EvidenceFact]]] = defaultdict(lambda: defaultdict(list))
    for found in facts:
        if found.fact.listed_in is None:
            named[found.fact.name, found.fact.account_ref][found.node_id, found.fact.source].append(found.fact)
    return any(
        _contradict(a, b)
        for sources in named.values()
        for a, b in combinations([s[0] for s in sources.values() if len(s) == 1], 2)
    )


def _contradict(a: EvidenceFact, b: EvidenceFact) -> bool:
    if a.absent or b.absent:
        absent, found = (a, b) if a.absent else (b, a)
        return not found.absent and _inside(found, absent.searched)
    if a.incomplete or b.incomplete:
        return False  # "at least this many" can't be compared with a number
    if a.summary or b.summary:
        # Counts are of the same events only over the same days
        windows = [(f.searched.start, f.searched.end) if f.summary and f.searched else None for f in (a, b)]
        return None not in windows and windows[0] == windows[1] and not _same(a.value, b.value)
    zone = next((f.searched for f in (a, b) if f.occurred_on and f.searched), a.searched or b.searched)
    days = {_day(a, zone), _day(b, zone)}
    return (len(days) == 1 or None in days) and not _same(a.value, b.value)


def _inside(found: EvidenceFact, searched: Searched | None) -> bool:
    """Did it happen on a day the other source searched? Without a day, it may have."""
    if searched is None:
        return False
    if found.summary:
        return searched.holds(found.summary.first_on) or searched.holds(found.summary.last_on)
    day = _day(found, searched)
    return day is None or searched.holds(day)


def _day(fact: EvidenceFact, zone: Searched | None) -> date | None:
    """The fact's day, by the calendar of the source it is compared with."""
    if fact.occurred_at is not None:
        return zone.day_of(fact.occurred_at) if zone else fact.occurred_at.date()
    return fact.occurred_on or fact.recorded_on


def _same(a: Value | None, b: Value | None) -> bool:
    if a and b and a.unit == b.unit and a.unit is not None:
        try:
            return Decimal(str(a.value)) == Decimal(str(b.value))  # 49.9 is 49.90
        except InvalidOperation:
            pass
    return a == b


def _covered(evidence: PointEvidence, outcome: PointOutcome, **kw) -> PointCoverage:
    return PointCoverage(
        point_id=evidence.point.point_id,
        priority=priority_of(evidence),
        outcome=outcome,
        sources=evidence.sources,
        **kw,
    )


def priority_of(evidence: PointEvidence) -> PointPriority:
    if evidence.point.priority is None:  # a verify-1 point
        raise ValueError(f"{evidence.point.point_id} doesn't say if it is essential: coverage needs verify-2 or later")
    return evidence.point.priority
