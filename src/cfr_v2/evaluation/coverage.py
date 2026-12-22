"""Coverage (C08): did C08 judge each guidance question right? (LDR-0062 §10)

**Workbook** (sheet ``points``): one row per question answered by guidance, with what would settle it, the
sections the searches found, and what C08 made of them: its outcome, the words it quoted, the conditions,
what it says is missing and the better search it suggests. For the reviewer, **Is C08 right?** (required) and,
when it isn't, **The right outcome**. Questions only records could answer have no row: nothing was read.

**C08 right** is the headline. **Wrongly answered**, C08 saying ANSWERED when the reviewer doesn't, counts most:
a false answer misleads every stage after it. **Wrongly missing** is the other way round.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from cfr_v2.results import cited, excerpt

from .report import Rate, Report, Table, mix, share
from .selection import ordered_claims
from .source import Reader, Results, Run
from .stage import CASE_NO, NOTES, REF, ExportContext, ref, stamp
from .verification import CASE_LEVEL, check_words
from .workbook import YN, Column, Problem, Read, Review, Row, Sheet

POINTS = "points"
RIGHT, SHOULD = "Is C08 right? (Y/N)", "The right outcome"
OUTCOMES = ("ANSWERED", "PARTIAL", "NOT_FOUND")  # what a reviewer can say guidance does; UNAVAILABLE is C08's alone
SECTION_CHARS = 1500  # of a section, for judging it: enough for a rule and its exceptions


def coverage_rows(
    run: Run,
    pass2: Mapping[str, Any],
    verification: Mapping[str, Any],
    index: Mapping[str, Any],
    evidence: Mapping[str, Any],
    coverage: Sequence[Mapping[str, Any]],
    stamped: str = "",
) -> Iterable[Row]:
    """A case's rows: its guidance questions, claim by claim. ``coverage`` holds its coverage results."""
    names = {c.get("claim_id"): f"C{i}: {c.get('statement', '')}" for i, c in enumerate(ordered_claims(pass2), 1)}
    verticals = {c.get("claim_id"): c.get("vertical_id") or "" for c in verification.get("claims") or ()}
    points = {p.get("point_id"): p for p in verification.get("points") or () if isinstance(p, Mapping)}
    # Each point's sections, once each: the first search's come first in the index, so a section both searches
    # found counts as the first's
    found: dict[str, dict[tuple[Any, ...], tuple[Mapping[str, Any], str]]] = {}
    sections: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for entry in index.get("entries") or ():
        result = evidence.get(entry.get("node_id"))
        for passage in (result or {}).get("passages") or () if isinstance(result, Mapping) else ():
            found.setdefault(passage.get("point_id"), {}).setdefault(_key(passage), (passage, entry.get("node_id")))
            sections.setdefault(_key(passage), passage)
    for result in coverage:
        claim_id = result.get("claim_id")
        for covered in sorted(result.get("points") or (), key=lambda p: int((p.get("point_id") or "v0")[1:] or 0)):
            if not any((s.get("service_id") or "").startswith("documents.") for s in covered.get("sources") or ()):
                continue  # only records could answer it: nothing was read
            point_id = covered.get("point_id")
            point = points.get(point_id) or {}
            again = {s.get("node_id") for s in covered.get("sources") or () if s.get("second_search")}
            read = sorted(
                (found.get(point_id) or {}).values(),
                key=lambda f: (f[1] in again, f[0].get("service_id") or "", f[0].get("rank") or 0),
            )
            yield Row(
                POINTS,
                (
                    run.case_no,
                    names.get(claim_id, claim_id or CASE_LEVEL),
                    verticals.get(claim_id, ""),
                    point_id,
                    check_words(point),
                    covered.get("priority") or "",
                    point.get("question") or "",
                    point.get("expected_evidence") or "",
                    "\n\n".join(
                        f"{n}. {cited(p)} [{p.get('service_id', '')}{' · second search' if node in again else ''}]\n"
                        f"{excerpt(p.get('text', ''), SECTION_CHARS)}"
                        for n, (p, node) in enumerate(read, start=1)
                    ),
                    _said(covered),
                    "\n\n".join(_quoted(q, sections) for q in covered.get("quotes") or ()),
                    "\n".join(covered.get("applies_when") or ()),
                    covered.get("missing") or "",
                    ((covered.get("follow_up") or {}).get("query")) or "",
                    ref(run, f"{claim_id or 'case'}/{point_id}"),
                ),
                stamped,
            )


def _key(passage: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(passage.get(k) for k in ("service_id", "source_sha256", "section_index", "part"))


def _said(covered: Mapping[str, Any]) -> str:
    outcome, reason = covered.get("outcome") or "", covered.get("reason")
    extra = [reason] if reason else []
    if covered.get("sources_disagree"):
        extra.append("sources disagree")
    if any(s.get("second_search") for s in covered.get("sources") or ()):
        extra.append("searched again")
    return f"{outcome} ({', '.join(extra)})" if extra else outcome


def _quoted(quote: Mapping[str, Any], sections: Mapping[tuple[Any, ...], Mapping[str, Any]]) -> str:
    where = sections.get(_key(quote.get("section") or {}))
    timing = quote.get("timing")
    note = " · revised after the event" if timing == "NEWER_THAN_EVENT" else ""
    return f"“{quote.get('text', '')}”\n— {cited(where) if where else 'a section searched'}{note}"


class Coverage:
    key = "coverage"
    title = "Coverage (C08)"
    task = "c08.coverage"
    tasks = ("c02.pass2", "c05.verification", "c07.retrieval", "c08.coverage")
    headline = "C08 right"

    def sheets(self, choices: Mapping[str, tuple[str, ...]] | None = None) -> tuple[Sheet, ...]:
        return (
            Sheet(
                POINTS,
                (
                    CASE_NO,
                    Column("Claim", 40, wrap=True, note="C1, C2, … as Pass 2 numbers them, or Case-level check"),
                    Column("Vertical", 18, note="The vertical reviewing the claim; empty for the case-level check"),
                    Column("Point", 7, note="v1, v2, … through the case, as under Verification"),
                    Column("Check", 14, note="What the point checks and what answers it, e.g. RIGHT (rule)"),
                    Column("Priority", 11, note="CORE: the claim can't be decided without it"),
                    Column("Question", 45, wrap=True),
                    Column("Would settle it", 35, wrap=True, note="What would settle the point, as C05 put it"),
                    Column(
                        "Sections found",
                        90,
                        wrap=True,
                        note="Every section the searches found for this point, best first, the second search's last: where "
                        f"it is from, then its first {SECTION_CHARS:,} characters. C08 read these, and those found for the "
                        "claim's other points",
                    ),
                    Column(
                        "C08 says",
                        16,
                        wrap=True,
                        note="ANSWERED, PARTIAL, NOT_FOUND (nothing there answers it) or UNAVAILABLE (couldn't find out), "
                        "with the reason",
                    ),
                    Column("Quotes", 60, wrap=True, note="The words C08 quoted, each checked to be in its section"),
                    Column("Applies when", 25, wrap=True, note="Conditions the quoted guidance sets"),
                    Column("Missing", 35, wrap=True, note="What C08 says the sections don't answer"),
                    Column("Better search", 35, wrap=True, note="The search C08 suggests for what is missing"),
                    Column(
                        RIGHT,
                        12,
                        review=True,
                        choices=YN,
                        note="For the reviewer: do the sections answer the question as C08 says? N if C08 calls "
                        "something an answer that isn't one, or misses one that is there",
                    ),
                    Column(
                        SHOULD,
                        14,
                        review=True,
                        optional=True,
                        choices=OUTCOMES,
                        note="For the reviewer, when C08 is wrong: what the sections really do",
                    ),
                    NOTES,
                    REF,
                ),
                key=("Ref",),
            ),
        )

    def choices(self, ctx: ExportContext, rows_seen: Iterable[Row]) -> Mapping[str, tuple[str, ...]]:
        return {}

    def rows(self, run: Run, results: Results, reader: Reader) -> Iterable[Row]:
        pass2, verification, index, report = (results.get(t) for t in self.tasks)
        if not all(isinstance(r, Mapping) for r in (pass2, verification, index, report)):
            return
        stamped = stamp(run, results, self.task)
        index, evidence = reader.judged_on(results)
        yield from coverage_rows(run, pass2, verification, index, evidence, reader.coverage(results), stamped)

    def score(self, review: Review) -> Report:
        rows = review.rows[POINTS]
        for r in rows:
            why = _unusable(r)
            if why:
                review.problems.append(Problem(POINTS, r.line, why))
        reviewed = [r for r in rows if r[RIGHT] is not None]
        report = Report(self.key, self.headline, share(r[RIGHT] for r in reviewed))
        report.counts = {"questions": len(rows), "reviewed": len(reviewed), "not reviewed": len(rows) - len(reviewed)}

        answered = [r for r in reviewed if _outcome(r) == "ANSWERED"]
        short = [r for r in reviewed if _outcome(r) != "ANSWERED"]  # UNAVAILABLE too: what failed may not have mattered
        quality = Table("Judgements", ("Measure", "Value"))
        quality.add("C08 right", share(r[RIGHT] for r in reviewed))
        quality.add("Wrongly answered: C08 says ANSWERED, the reviewer doesn't", _wrong(answered))
        quality.add("Wrongly missing: the reviewer says ANSWERED, C08 doesn't", _missed(short))
        quality.note = (
            "Over the reviewed questions. Wrongly answered matters most: a false answer misleads every stage after it."
        )
        report.tables.append(quality)

        agree = Table("C08 says, and what is right", ("C08 says", *OUTCOMES, "Reviewed"), sortable=True)
        for outcome in (*OUTCOMES, "UNAVAILABLE"):
            group = [r for r in reviewed if _outcome(r) == outcome]
            if group:
                agree.add(outcome, *(sum(1 for r in group if _right(r) == o) for o in OUTCOMES), len(group))
        agree.note = (
            "Each row: C08's outcome; each column: the outcome the reviewer gives (C08's own where it is right)."
        )
        report.tables.append(agree)
        for title, column in (("By priority", "Priority"), ("By check", "Check"), ("By vertical", "Vertical")):
            report.tables.append(_by(title, column, reviewed))
        report.tables.append(mix((_outcome(r) for r in rows), "What C08 said (no review needed)", "C08 says"))

        wrong = Table("Where C08 was wrong", ("Case no", "Point", "C08 says", "The right outcome", "Notes"))
        for r in reviewed:
            if r[RIGHT] == "N":
                wrong.add(r["Case no"], r["Point"], r["C08 says"], r[SHOULD], r["Notes"])
        report.texts.append(wrong)
        return report


def _outcome(row: Read) -> str:
    return (row["C08 says"] or "").split(" ", 1)[0]


def _right(row: Read) -> str | None:
    return _outcome(row) if row[RIGHT] == "Y" else row[SHOULD]


def _wrong(answered: Sequence[Read]) -> Rate:
    return Rate(sum(1 for r in answered if r[RIGHT] == "N"), len(answered))


def _missed(short: Sequence[Read]) -> Rate:
    return Rate(sum(1 for r in short if r[RIGHT] == "N" and r[SHOULD] == "ANSWERED"), len(short))


def _unusable(row: Read) -> str | None:
    if row[RIGHT] == "N" and row[SHOULD] is None:
        return "C08 is marked wrong without the right outcome: it counts as wrong, but not in the table of outcomes"
    if row[RIGHT] == "N" and row[SHOULD] == _outcome(row):
        return "the right outcome given is C08's own: is C08 right after all?"
    if row[RIGHT] == "Y" and row[SHOULD] not in (None, _outcome(row)):
        return "C08 is marked right, with another outcome given: only 'right' is counted"
    return None


def _by(title: str, column: str, reviewed: Sequence[Read]) -> Table:
    unset = CASE_LEVEL if column == "Vertical" else "Not given"
    table = Table(title, (column, "Questions", "C08 right"), sortable=True)
    for value in sorted({r[column] or unset for r in reviewed}):
        group = [r for r in reviewed if (r[column] or unset) == value]
        table.add(value, len(group), share(r[RIGHT] for r in group))
    return table
