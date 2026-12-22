"""Why second searches answer so little (LDR-0064): for each point searched again, how its outcome moved, what the
search brought back, and how far the better search strayed from the first. Counts only: nothing of a case.

Three causes, each with its own fix: the second search finds nothing new (the follow-up search is at fault); it
finds new sections and the answer still isn't there (the guidance lacks it: a gap to report, not to search harder
for); or the answer is there and the reading misses it (the reading prompt is at fault). The counts here tell the
first from the other two; a person reading a sample of the review workbook tells those two apart.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from statistics import median

from cfr_v2.contracts import PointCoverage, SectionRef, UnansweredReason

from .again import RANK

FAILED = frozenset({UnansweredReason.FAILED, UnansweredReason.BLOCKED})
CLOSE = 0.7  # a follow-up sharing this share of words with the first search is nearly the same search


@dataclass(frozen=True)
class Searched:
    """One point searched again, as its stored results show it."""

    first: PointCoverage  # its first reading
    final: PointCoverage  # what stands
    query: str  # its first search
    follow_up: str  # the search it was searched again with
    sections_first: frozenset[SectionRef]  # the sections the first search found for it
    sections_again: frozenset[SectionRef]  # and the second

    @property
    def brought(self) -> str:
        tried = [s for s in self.final.sources if s.second_search]
        if tried and all(s.reason in FAILED for s in tried):
            return "the search failed"
        if not self.sections_again:
            return "no section"
        if self.sections_again <= self.sections_first:
            return "only sections found before"
        return "new sections"

    @property
    def improved(self) -> bool:
        return RANK[self.final.outcome] > RANK[self.first.outcome]

    @property
    def first_stood(self) -> bool:
        """The second reading was worse, so the first stands (``again.better``): all but the sources are the first's."""
        return self.final.model_dump(exclude={"sources"}) == self.first.model_dump(exclude={"sources"})


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) >= 4}


def similarity(one: str, other: str) -> float:
    """The share of content words two searches have in common."""
    a, b = _words(one), _words(other)
    return len(a & b) / len(a | b) if a and b else 0.0  # a search with no word to compare shares nothing


@dataclass
class Tally:
    points: int = 0
    cases: int = 0
    moves: Counter[tuple[str, str]] = field(default_factory=Counter)  # first outcome, final outcome
    brought: Counter[str] = field(default_factory=Counter)
    new_not_improved: int = 0  # new sections came back and the outcome didn't improve
    first_stood: int = 0  # of those, the second reading was worse, so the first stands
    same_missing: int = 0  # of the others, the second reading names the same thing missing
    no_search: int = 0  # a first search or a follow-up the results don't show: not compared
    likeness: list[float] = field(default_factory=list)  # follow-up against the first search
    close: Counter[str] = field(default_factory=Counter)  # what nearly-the-same searches brought


def tally(cases: Iterable[list[Searched]]) -> Tally:
    t = Tally()
    for searched in cases:
        t.cases += bool(searched)
        for s in searched:
            t.points += 1
            t.moves[s.first.outcome.value, s.final.outcome.value] += 1
            brought = s.brought
            t.brought[brought] += 1
            if brought == "new sections" and not s.improved:
                t.new_not_improved += 1
                if s.first_stood:
                    t.first_stood += 1
                else:
                    t.same_missing += bool(s.final.missing) and s.final.missing == s.first.missing
            if not s.query.strip() or not s.follow_up.strip():
                t.no_search += 1
                continue
            likeness = similarity(s.query, s.follow_up)
            t.likeness.append(likeness)
            if likeness >= CLOSE:
                t.close[brought] += 1
    return t


def lines(t: Tally) -> list[str]:
    """The diagnosis as text: counts and fixed labels, never an id or a word of a case."""

    def share(n: int, of: int) -> str:
        return f"{n:,} ({n / of:.0%})" if of else f"{n:,}"

    if not t.points:
        return ["no point was searched again"]
    out = [f"points searched again: {t.points:,}, in {t.cases:,} cases"]
    out.append(
        "outcome, first → now: " + ", ".join(f"{a} → {b} {share(n, t.points)}" for (a, b), n in t.moves.most_common())
    )
    out.append(
        "what the second search brought: " + ", ".join(f"{k} {share(n, t.points)}" for k, n in t.brought.most_common())
    )
    new = t.brought["new sections"]
    if new:
        out.append(
            f"new sections that didn't improve the outcome: {share(t.new_not_improved, new)} of {new:,};"
            f" a worse second reading, so the first stands, in {t.first_stood:,};"
            f" the second reading names the same thing missing in {t.same_missing:,}"
        )
    close, compared = sum(t.close.values()), len(t.likeness)
    if compared:
        out.append(
            f"the better search against the first: words in common, median {median(t.likeness):.0%};"
            f" nearly the same search (≥{CLOSE:.0%}) {share(close, compared)}"
            + (": " + ", ".join(f"{k} {n:,}" for k, n in t.close.most_common()) if close else "")
        )
    if t.no_search:
        out.append(f"searches the results don't show, so not compared: {t.no_search:,}")
    return out


__all__ = ["CLOSE", "Searched", "Tally", "lines", "similarity", "tally"]
