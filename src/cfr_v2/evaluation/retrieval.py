"""Retrieval (C07): did the searches find what each verification point needs? (c07-retrieval decision 6)

**Workbook** (sheet ``points``): one row per verification point and document store it was searched in:
the claim, what was asked (question, query, keywords, expected evidence), what came back (``5 found``,
``Nothing found``, ``Blocked``, ``Failed: CODE``) and the passages, best first, each with where it is from
and the start of its text. For the reviewer, Relevant hits? and Settles the point? (required), Missed a
document? and Notes (optional). Points whose only services aren't connected have no row: nothing ran.

**Relevant hits** judges the search: is what it found about the question? **Settles the point?** judges
whether the evidence is there: a relevant passage can still leave the question open. Both are over the
rows where something was found. A row where nothing was found is judged by Missed a document? alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from cfr_v2.console.cases import cited, excerpt

from .report import Rate, Report, Table, mix, share, strict
from .selection import ordered_claims
from .source import Reader, Results, Run
from .stage import CASE_NO, NOTES, REF, ExportContext, ref, stamp
from .verification import CASE_LEVEL, check_words, keyword_lines
from .workbook import YPN, Column, Problem, Read, Review, Row, Sheet

POINTS = "points"
RELEVANT, SETTLES, MISSED = "Relevant hits? (Y/Partly/N)", "Settles the point? (Y/Partly/N)", "Missed a document?"
NOTHING, BLOCKED, FAILED = "Nothing found", "Blocked", "Failed"


def outcome(point_id: str, result: Mapping[str, Any], found: int) -> str:
    if found:
        return f"{found} found"
    if point_id in (result.get("blocked_point_ids") or ()):
        return BLOCKED
    if result.get("status") == "FAILED":
        return f"{FAILED}: {result.get('error_code') or 'unknown'}"
    return NOTHING


def retrieval_rows(
    run: Run,
    pass2: Mapping[str, Any],
    verification: Mapping[str, Any],
    index: Mapping[str, Any],
    evidence: Mapping[str, Any],
    stamped: str = "",
) -> Iterable[Row]:
    """A case's rows: its document searches in the plan's order, a row per point. ``evidence`` holds the
    retrievals' results by node; one that couldn't be read has none."""
    names = {c.get("claim_id"): f"C{i}: {c.get('statement', '')}" for i, c in enumerate(ordered_claims(pass2), 1)}
    verticals = {c.get("claim_id"): c.get("vertical_id") or "" for c in verification.get("claims") or ()}
    points = {p.get("point_id"): p for p in verification.get("points") or () if isinstance(p, Mapping)}
    for entry in index.get("entries") or ():
        result = evidence.get(entry.get("node_id"))
        service = entry.get("service_id") or ""
        if not service.startswith("documents.") or not isinstance(result, Mapping):
            continue
        by_point: dict[str, list[Mapping[str, Any]]] = {p: [] for p in result.get("unanswered_point_ids") or ()}
        for passage in result.get("passages") or ():
            by_point.setdefault(passage.get("point_id"), []).append(passage)
        for point_id, passages in sorted(by_point.items(), key=lambda kv: int((kv[0] or "v0")[1:] or 0)):
            point = points.get(point_id) or {}
            search = point.get("search") or {}
            claim_id = entry.get("claim_id")
            also = [names.get(c, c).split(":", 1)[0] for c in point.get("shared_with") or ()]
            ranked = sorted(passages, key=lambda p: p.get("rank") or 0)
            yield Row(
                POINTS,
                (
                    run.case_no,
                    names.get(claim_id, claim_id or CASE_LEVEL),
                    verticals.get(claim_id, ""),
                    f"{point_id}\nalso {', '.join(also)}" if also else point_id,
                    service,
                    check_words(point),
                    point.get("priority") or "",
                    point.get("question") or "",
                    point.get("expected_evidence") or "",
                    search.get("query") or point.get("search_query") or "",
                    keyword_lines(search),
                    outcome(point_id, result, len(passages)),
                    "\n\n".join(
                        f"{n}. {cited(p)}\n{excerpt(p.get('text', ''))}" for n, p in enumerate(ranked, start=1)
                    ),
                    ref(run, f"{entry.get('node_id')}/{point_id}"),
                ),
                stamped,
            )


class Retrieval:
    key = "retrieval"
    title = "Retrieval (C07)"
    task = "c07.retrieval"
    tasks = ("c02.pass2", "c05.verification", "c07.retrieval")
    headline = "Relevant hits"

    def sheets(self, choices: Mapping[str, tuple[str, ...]] | None = None) -> tuple[Sheet, ...]:
        return (
            Sheet(
                POINTS,
                (
                    CASE_NO,
                    Column("Claim", 45, wrap=True, note="C1, C2, … as Pass 2 numbers them, or Case-level check"),
                    Column("Vertical", 20, note="The vertical reviewing the claim; empty for the case-level check"),
                    Column("Point", 7, wrap=True, note="v1, v2, … through the case, as under Verification"),
                    Column("Store", 26, note="The document store searched for this point"),
                    Column("Check", 14, note="What the point checks and what answers it, e.g. RIGHT (rule)"),
                    Column("Priority", 11, note="CORE: the claim can't be decided without it"),
                    Column("Question", 50, wrap=True),
                    Column("Expected evidence", 40, wrap=True, note="What would settle the point, as C05 put it"),
                    Column("Search query", 40, wrap=True),
                    Column("Keywords", 30, wrap=True, note="The search's specific terms, then its topics"),
                    Column(
                        "Result",
                        16,
                        note="How many passages came back; Nothing found; Blocked by the gateway; or Failed, with its code",
                    ),
                    Column(
                        "Passages",
                        90,
                        wrap=True,
                        note="What was found, best first: where it is from, then the start of its text. "
                        "The case's page has a link to each article",
                    ),
                    Column(
                        RELEVANT,
                        14,
                        review=True,
                        choices=YPN,
                        note="For the reviewer: is what was found about the question? Empty when nothing was found",
                    ),
                    Column(
                        SETTLES,
                        14,
                        review=True,
                        choices=YPN,
                        note="For the reviewer: is the expected evidence there, so that the question could be answered?",
                    ),
                    Column(
                        MISSED,
                        40,
                        wrap=True,
                        review=True,
                        optional=True,
                        note="For the reviewer, optional: a document that should have been found, by name",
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
        pass2, verification, index = (results.get(t) for t in self.tasks)
        if not all(isinstance(r, Mapping) for r in (pass2, verification, index)):
            return
        stamped = stamp(run, results, self.task)
        yield from retrieval_rows(run, pass2, verification, index, reader.evidence(results), stamped)

    def score(self, review: Review) -> Report:
        rows = review.rows[POINTS]
        found = [r for r in rows if _found(r)]
        for r in rows:
            why = _unusable(r)
            if why:
                review.problems.append(Problem(POINTS, r.line, why))
        reviewed = [r for r in found if r[RELEVANT] is not None]
        report = Report(self.key, self.headline, share(r[RELEVANT] for r in reviewed))
        report.counts = {
            "searches": len(rows),
            "searches that found something": len(found),
            "searches reviewed": len(reviewed),
            "searches not reviewed": len(found) - len(reviewed),
        }

        quality = Table("Searches", ("Measure", "Value"))
        quality.add("Relevant hits", share(r[RELEVANT] for r in reviewed))
        quality.add("Relevant hits, strict", strict(r[RELEVANT] for r in reviewed))
        quality.add("Settles the point", share(r[SETTLES] for r in found))
        quality.add("Settles the point, strict", strict(r[SETTLES] for r in found))
        relevant = [r for r in reviewed if r[RELEVANT] == "Y"]
        quality.add("Relevant, but leaves the point open", strict((r[SETTLES] for r in relevant), yes="N"))
        quality.add("Searches with a missed document named, total", sum(1 for r in rows if r[MISSED]))
        quality.note = (
            "Partly counts as half (strict: only Y). Each rate is over the searches that found something and have "
            "that answer. Missed documents are a count: a row left empty may be fine, or not reviewed."
        )
        answered = [r for r in found if r[RELEVANT] is not None or r[SETTLES] is not None]
        report.tables.append(quality)

        for title, column in (
            ("By store", "Store"),
            ("By check", "Check"),
            ("By priority", "Priority"),
            ("By vertical", "Vertical"),
        ):
            report.tables.append(_by(title, column, answered))

        report.tables.append(
            mix((_outcome(r) for r in rows), "What the searches returned (no review needed)", "Result")
        )
        empty = Table(
            "Searches that found nothing (no review needed)", ("Store", "Searches", "Found nothing"), sortable=True
        )
        for store in sorted({r["Store"] or "" for r in rows}):
            group = [r for r in rows if r["Store"] == store]
            empty.add(store, len(group), Rate(sum(1 for r in group if r["Result"] == NOTHING), len(group)))
        report.tables.append(empty)

        off = Table("Searches whose hits weren't relevant", ("Case no", "Point", "Store", "Search query", "Notes"))
        for r in reviewed:
            if r[RELEVANT] == "N":
                off.add(r["Case no"], r["Point"], r["Store"], r["Search query"], r["Notes"])
        missed = Table("Documents missed", ("Case no", "Point", "Store", "Search query", "Missed"))
        for r in rows:
            if r[MISSED]:
                missed.add(r["Case no"], r["Point"], r["Store"], r["Search query"], r[MISSED])
        report.texts += [off, missed]
        return report


def _unusable(row: Read) -> str | None:
    """Why an answer isn't counted, or is counted without its pair."""
    given = [h for h in (RELEVANT, SETTLES) if row[h] is not None]
    if not _found(row):
        return "nothing was found, so there are no hits to judge: the answer isn't counted" if given else None
    if len(given) == 1:
        missing = SETTLES if given == [RELEVANT] else RELEVANT
        return f"{missing.split(' (')[0]} has no answer: only the other one is counted"
    return None


def _found(row: Read) -> bool:
    return (row["Result"] or "")[:1].isdigit()  # "5 found", not "Nothing found"


def _outcome(row: Read) -> str:
    return "Found something" if _found(row) else (row["Result"] or "").split(":", 1)[0]


def _by(title: str, column: str, reviewed: Sequence[Read]) -> Table:
    unset = CASE_LEVEL if column == "Vertical" else "Not given"  # only the case-level check has no vertical
    table = Table(title, (column, "Searches", "Relevant hits", "Settles the point"), sortable=True)
    for value in sorted({r[column] or unset for r in reviewed}):
        group = [r for r in reviewed if (r[column] or unset) == value]
        table.add(value, len(group), share(r[RELEVANT] for r in group), share(r[SETTLES] for r in group))
    return table
