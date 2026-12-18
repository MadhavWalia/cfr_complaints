"""Verification (C05): are the verification points useful, and complete? (verification-stage.md)

**Workbook.** Sheet ``points``, one row per verification point: the claim (C1, C2, … as Pass 2 and
Selection number them, or "Case-level check"), its vertical, the question, the proposition, the items
it comes from, the services (unconnected ones marked), the search query and the procedure sections it
relies on; for the reviewer, Useful? and Services right? (required), Missing service, Neutral?, Query
good? and Notes (optional). Sheet ``claims``, one row per routed claim and one for the case-level
check: the linked items, the points, what no point covers and the corrections; for the reviewer,
Points complete? and Missed checks (required), What's missing and Duplicates? (optional). Claims no
vertical reviews get no row: routing's review judges them, and their items are in the case-level row.

**Recall** is estimated as in Pass 2: useful points ÷ (useful points + missed checks).

**verify-2** (LDR-0052) adds result columns (Check, Priority, Expected evidence, Keywords: empty for a
verify-1 set, and optional, so a workbook exported before them still reads), makes Neutral? and Query
good? part of every review, and scores by check, answer kind and priority.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from typing import Any

from .report import Rate, Report, Table, mix, share, spread, strict
from .selection import ordered_claims
from .source import Reader, Results, Run
from .stage import CASE_NO, NOTES, REF, ExportContext, lines, ref, stamp
from .workbook import YN, YPN, Column, Read, Review, Row, Sheet

POINTS, CLAIMS = "points", "claims"
CASE_LEVEL = "Case-level check"
NOT_CONNECTED = " (not connected)"
KINDS = {"a": "allegation", "r": "request", "s": "statement"}
REASONS = {"UNLINKED": "linked to no claim", "FROM_UNROUTED_CLAIM": "from a claim no vertical reviews"}
CORRECTIONS = {
    "UNKNOWN_SERVICE": "An unknown service was removed",
    "UNKNOWN_ORIGIN": "An unknown origin was removed",
    "UNKNOWN_SECTION": "An unknown section was removed",
    "MISSING_QUERY": "A document search without a query was removed",
    "NOT_COVERED": "A linked request or statement no point covers",
    "CLAIM_FAILED": "A claim's call failed",
    # verify-2 (LDR-0052): the review's changes, then the clean-up's
    "REVIEW_EDITED": "The review rewrote a draft point",
    "REVIEW_SPLIT": "The review split a draft point in two",
    "REVIEW_MERGED": "The review merged a draft point into an earlier one",
    "REVIEW_DROPPED": "The review dropped a draft point",
    "REVIEW_ADDED": "The review added a missing check",
    "REVIEW_OP_INVALID": "A review change that couldn't apply was ignored",
    "SERVICE_CANT_ANSWER": "A service that can't give the point's kind of answer was removed",
    "SECTION_DROPPED": "A section no procedure search would use was removed",
    "MERGED": "A duplicate point was merged into an earlier one",
    "CAPPED": "An allegation point over the claim's limit was dropped",
    "QUERY_TRIMMED": "A search query or keyword list was cut to its limit",
    "PROBE_EMPTY": "The guidance probe found nothing",
    "INCOMPLETE_POINT": "A point without what settles it was dropped",
    "ANSWER_KIND_FIXED": "A point's answer kind was corrected to fit its check",
    "REQUIRED_CHECK_MISSING": "A linked item lacks its own check",
    "BASELINE_UNREADABLE": "Verified without the accounts' products: the baseline couldn't be read",
}
REVIEW_REASONS = {
    "DUPLICATE": "duplicate",
    "PRESUPPOSES": "assumed the answer",
    "MIXED_KINDS": "mixed facts and rules",
    "NOT_ANSWERABLE": "nothing could answer it",
    "WRONG_SERVICE": "wrong service",
    "VAGUE_QUERY": "vague query",
    "OUT_OF_SCOPE": "outside the claim",
    "MISSING_CHECK": "missing check",
}
CHECK_NAMES = {"FACT": "fact", "RULE": "rule"}
_FROM = re.compile(r"^([ars])\d+ \(")


@cache
def _registry(version: str) -> Any:
    """The services registry a verification set was written against; ``None`` when unreadable."""
    try:
        from cfr_v2.registry.evidence_services import load_services

        return load_services(version)
    except Exception:  # noqa: BLE001 - only the "(not connected)" marks depend on it
        return None


def service_ids(ctx: ExportContext) -> list[str]:
    """The services of the registry the release pins, else of the newest registry version."""
    try:
        from cfr_v2.registry import ReleaseRegistry
        from cfr_v2.registry.evidence_services import load_services, versions

        manifest = ReleaseRegistry(ctx.registry).load(ctx.release)
        version = manifest.evidence_services or versions(ctx.registry)[-1]
        return [s.service_id for s in load_services(version, ctx.registry).services]
    except Exception:  # noqa: BLE001 - the dropdown falls back to the services in the rows
        return []


def _service(service_id: str, registry: Any) -> str:
    if registry is not None and not registry.available(service_id) and registry.get(service_id) is not None:
        return service_id + NOT_CONNECTED
    return service_id


def _section(citation: Mapping[str, Any]) -> str:
    name = re.sub(r"\.pdf$", "", citation.get("file_name", ""), flags=re.IGNORECASE)
    start, end = citation.get("page_start"), citation.get("page_end")
    pages = f"p. {start}" if start == end else f"pp. {start}–{end}"
    return f"{name}: {citation.get('section_title', '')}, {pages}"


class Verification:
    key = "verification"
    title = "Verification (C05)"
    task = "c05.verification"
    tasks = ("c02.pass2", "c04.routing", "c05.verification")
    headline = "Useful points"

    def sheets(self, choices: Mapping[str, tuple[str, ...]] | None = None) -> tuple[Sheet, ...]:
        services = (choices or {}).get("services", ())
        return (
            Sheet(
                POINTS,
                (
                    CASE_NO,
                    Column("Claim", 50, wrap=True, note="C1, C2, … as Pass 2 numbers them, or Case-level check"),
                    Column("Vertical", 22, note="The vertical reviewing the claim; empty for the case-level check"),
                    Column(
                        "Point",
                        7,
                        wrap=True,
                        note="v1, v2, … through the case; 'also C2' when it serves other claims too",
                    ),
                    Column("Question", 60, wrap=True),
                    Column("Proposition", 45, wrap=True, note="What someone said happened, to test; often empty"),
                    Column(
                        "From",
                        50,
                        wrap=True,
                        note="The allegations, requests and agent statements the point comes from, one per line",
                    ),
                    Column(
                        "Services",
                        30,
                        wrap=True,
                        note="Where the evidence would be found, one per line; (not connected) when it can't run yet",
                    ),
                    Column("Search query", 35, wrap=True, note="What to search a document store for; empty otherwise"),
                    Column(
                        "Sections",
                        50,
                        wrap=True,
                        note="The procedure sections the point relies on, one per line (from those routing saw)",
                    ),
                    Column(
                        "Check",
                        14,
                        optional=True,
                        note="What the point checks and what answers it, e.g. DONE (fact) or RIGHT (rule); empty before verify-2",
                    ),
                    Column("Priority", 11, optional=True, note="CORE: the claim can't be decided without it"),
                    Column(
                        "Expected evidence",
                        45,
                        wrap=True,
                        optional=True,
                        note="What would settle the point, in a sentence",
                    ),
                    Column(
                        "Keywords",
                        35,
                        wrap=True,
                        optional=True,
                        note="The search's specific terms, then its topics, one list per line",
                    ),
                    Column(
                        "Useful? (Y/Partly/N)",
                        14,
                        review=True,
                        choices=YPN,
                        note="For the reviewer: would an investigator check this, for this claim?",
                    ),
                    Column(
                        "Services right? (Y/Partly/N)",
                        16,
                        review=True,
                        choices=YPN,
                        note="For the reviewer: are these the right places to look?",
                    ),
                    Column(
                        "Missing service",
                        24,
                        review=True,
                        choices=services,
                        choices_seen="" if services else "Services",
                        optional=True,
                        note="For the reviewer, optional: a service that should have been named",
                    ),
                    Column(
                        "Neutral? (Y/N)",
                        12,
                        review=True,
                        choices=YN,
                        optional=True,
                        note="For the reviewer: does the question avoid assuming the answer?",
                    ),
                    Column(
                        "Query good? (Y/Partly/N)",
                        14,
                        review=True,
                        choices=YPN,
                        optional=True,
                        note="For the reviewer: only when there is a search query; is it specific to the case?",
                    ),
                    NOTES,
                    REF,
                ),
                key=("Ref",),
            ),
            Sheet(
                CLAIMS,
                (
                    CASE_NO,
                    Column("Claim", 50, wrap=True),
                    Column("Vertical", 22),
                    Column(
                        "Linked items",
                        60,
                        wrap=True,
                        note="The claim's requests and agent statements; for the case-level check, its items and why each is there",
                    ),
                    Column("Points", 8, note="How many points the claim has"),
                    Column("Questions", 60, wrap=True, note="The points' questions, one per line"),
                    Column("Not covered", 30, wrap=True, note="Linked items no point comes from"),
                    Column("Corrections", 40, wrap=True, note="What the code checks removed or recorded"),
                    Column(
                        "Points complete? (Y/N)",
                        14,
                        review=True,
                        choices=YN,
                        note="For the reviewer: would an investigator need nothing more?",
                    ),
                    Column(
                        "Missed checks",
                        10,
                        review=True,
                        number=True,
                        note="For the reviewer: how many checks are missing (0 when none)",
                    ),
                    Column(
                        "What's missing",
                        50,
                        wrap=True,
                        review=True,
                        optional=True,
                        note="For the reviewer, optional: the missing checks, in a sentence",
                    ),
                    Column(
                        "Duplicates? (Y/N)",
                        12,
                        review=True,
                        choices=YN,
                        optional=True,
                        note="For the reviewer, optional: do two points ask the same thing?",
                    ),
                    REF,
                ),
                key=("Ref",),
            ),
        )

    def choices(self, ctx: ExportContext, rows_seen: Iterable[Row]) -> Mapping[str, tuple[str, ...]]:
        found = service_ids(ctx)
        return {"services": tuple(found)} if found else {}

    def rows(self, run: Run, results: Results, reader: Reader) -> Iterable[Row]:
        verification = results.get(self.task)
        pass2 = results.get("c02.pass2")
        if not isinstance(verification, Mapping) or not isinstance(pass2, Mapping):
            return
        yield from verification_rows(run, pass2, verification, stamp(run, results, self.task))

    def score(self, review: Review) -> Report:
        return score(self, review.rows[POINTS], review.rows[CLAIMS])


def verification_rows(run: Run, pass2: Mapping[str, Any], verification: Mapping[str, Any], stamped: str = ""):
    """A case's rows: its points, then its claims. Shared by the export and the trial."""
    registry = _registry(verification.get("evidence_services_version", ""))
    texts: dict[str, tuple[str, str]] = {}
    for a in pass2.get("allegations") or ():
        texts[a.get("allegation_id")] = ("allegation", a.get("text", ""))
    for r in pass2.get("requests") or ():
        texts[r.get("request_id")] = ("request", r.get("text", ""))
    for s in pass2.get("agent_statements") or ():
        texts[s.get("statement_id")] = ("statement", s.get("text", ""))

    def item(origin: str) -> str:
        kind, text = texts.get(origin, ("", ""))
        return f"{origin} ({kind}): {text}" if kind else origin

    names = {c.get("claim_id"): f"C{i}: {c.get('statement', '')}" for i, c in enumerate(ordered_claims(pass2), 1)}
    entries = {c.get("claim_id"): c for c in verification.get("claims") or ()}
    points = [p for p in verification.get("points") or () if isinstance(p, Mapping)]
    findings = [f for f in verification.get("findings") or () if isinstance(f, Mapping)]
    order = [c for c in names if entries.get(c, {}).get("outcome") == "VERIFIED"]
    items = [i for i in verification.get("case_level_items") or () if isinstance(i, Mapping)]

    def point_rows(claim_id: str | None, label: str, vertical: str, shown: Sequence[Mapping[str, Any]]):
        for p in points:
            if p.get("claim_id") != claim_id:
                continue
            cited = []
            for s in p.get("sections") or ():
                index = int(s[1:]) - 1
                cited.append(_section(shown[index]) if 0 <= index < len(shown) else s)
            also = [names.get(c, c).split(":", 1)[0] for c in p.get("shared_with") or ()]
            search = p.get("search") or {}
            yield Row(
                POINTS,
                (
                    run.case_no,
                    label,
                    vertical,
                    f"{p.get('point_id', '')}\nalso {', '.join(also)}" if also else p.get("point_id", ""),
                    p.get("question", ""),
                    p.get("proposition") or "",
                    lines(item(o) for o in p.get("origins") or ()),
                    lines(_service(s, registry) for s in p.get("services") or ()),
                    p.get("search_query") or (p.get("search") or {}).get("query") or "",
                    lines(cited),
                    check_words(p),
                    p.get("priority") or "",
                    p.get("expected_evidence") or "",
                    keyword_lines(search),
                    ref(run, p.get("point_id", "")),
                ),
                stamped,
            )

    for claim_id in order:
        entry = entries[claim_id]
        yield from point_rows(
            claim_id, names[claim_id], entry.get("vertical_id") or "", entry.get("sections_shown") or ()
        )
    yield from point_rows(None, CASE_LEVEL, "", ())

    linked = linked_items(pass2)
    for claim_id in order:
        yield claim_row(
            run,
            claim_id,
            names[claim_id],
            entries[claim_id].get("vertical_id") or "",
            [item(o) for o in linked.get(claim_id, ())],
            points,
            findings,
            stamped,
        )
    case_points = [p for p in points if p.get("claim_id") is None]
    if items or case_points:
        described = [f"{item(i.get('origin', ''))} [{REASONS.get(i.get('reason', ''), '')}]" for i in items]
        yield claim_row(run, None, CASE_LEVEL, "", described, points, findings, stamped)


def linked_items(pass2: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Each claim's linked requests, then statements (as ``cfr_v2.verification.Links``, on the JSON)."""
    owner = {a: c.get("claim_id") for c in pass2.get("claims") or () for a in c.get("allegation_ids") or ()}
    request_claims = {
        r.get("request_id"): {owner[a] for a in r.get("allegation_ids") or () if a in owner}
        for r in pass2.get("requests") or ()
    }
    found: dict[str, list[str]] = {}
    for request_id, claims in request_claims.items():
        for c in claims:
            found.setdefault(c, []).append(request_id)
    for s in pass2.get("agent_statements") or ():
        claims = {owner[a] for a in s.get("allegation_ids") or () if a in owner}
        claims |= {c for r in s.get("request_ids") or () for c in request_claims.get(r, ())}
        for c in claims:
            found.setdefault(c, []).append(s.get("statement_id"))
    return {c: tuple(v) for c, v in found.items()}


def claim_row(
    run: Run,
    claim_id: str | None,
    label: str,
    vertical: str,
    linked: Sequence[str],
    points: Sequence[Mapping[str, Any]],
    findings: Sequence[Mapping[str, Any]],
    stamped: str,
) -> Row:
    own = [p for p in points if p.get("claim_id") == claim_id or claim_id in (p.get("shared_with") or ())]
    mine = [f for f in findings if f.get("claim_id") == claim_id]
    return Row(
        CLAIMS,
        (
            run.case_no,
            label,
            vertical,
            lines(linked),
            len(own),
            lines(f"{p.get('point_id', '')}: {p.get('question', '')}" for p in own),
            lines(f.get("ref") for f in mine if f.get("issue") == "NOT_COVERED"),
            lines(_correction(f) for f in mine if f.get("issue") != "NOT_COVERED"),
            ref(run, claim_id or "case"),
        ),
        stamped,
    )


def keyword_lines(search: Mapping[str, Any]) -> str:
    """A search's specific terms, then its topics, a line each."""
    return lines(", ".join(k) for k in (search.get("low_level_keywords"), search.get("high_level_keywords")) if k)


def check_words(point: Mapping[str, Any]) -> str:
    """What a point checks and what answers it: "DONE (fact)". Empty before verify-2."""
    kind, answer = point.get("check_kind"), point.get("answer_kind")
    return f"{kind} ({CHECK_NAMES.get(answer, answer)})" if kind else ""


def _correction(finding: Mapping[str, Any]) -> str:
    """A finding in words: what changed, then its ref and the review's reason when it has them."""
    issue = finding.get("issue", "")
    said = [x for x in (finding.get("ref"), REVIEW_REASONS.get(finding.get("reason") or "")) if x]
    return CORRECTIONS.get(issue, issue) + (f" ({', '.join(said)})" if said else "")


# --- scoring ------------------------------------------------------------------------------------


def _kinds(origins: str | None) -> set[str]:
    found = {KINDS[m.group(1)] for line in (origins or "").splitlines() if (m := _FROM.match(line))}
    return found or {"none"}


def _services(cell: str | None) -> list[str]:
    return [line.removesuffix(NOT_CONNECTED).strip() for line in (cell or "").splitlines() if line.strip()]


def _vertical(row: Read) -> str:
    return CASE_LEVEL if row["Claim"] == CASE_LEVEL else row["Vertical"] or "?"


def _stats(table: Table, name: str, counts: Sequence[int]) -> None:
    mean, mid, p90 = spread([float(c) for c in counts])
    table.add(name, len(counts), mean, mid, p90, max(counts) if counts else None)


def score(stage: Verification, points: list[Read], claims: list[Read]) -> Report:  # noqa: C901
    reviewed = [r for r in points if r["Useful? (Y/Partly/N)"] is not None]
    useful = share(r["Useful? (Y/Partly/N)"] for r in reviewed)
    report = Report(stage.key, stage.headline, useful)
    claim_rows = [c for c in claims if c["Claim"] != CASE_LEVEL]
    report.counts = {
        "points": len(points),
        "points reviewed": len(reviewed),
        "points not reviewed": len(points) - len(reviewed),
        "claims": len(claim_rows),
        "case-level checks": len(claims) - len(claim_rows),
        "claims with missed checks given": sum(1 for c in claims if c["Missed checks"] is not None),
    }

    quality = Table("Points", ("Measure", "Value"))
    quality.add("Useful", useful)
    quality.add("Useful, strict", strict(r["Useful? (Y/Partly/N)"] for r in reviewed))
    quality.add("Services right", share(r["Services right? (Y/Partly/N)"] for r in reviewed))
    quality.add("Services right, strict", strict(r["Services right? (Y/Partly/N)"] for r in reviewed))
    quality.add("Neutral", strict(r["Neutral? (Y/N)"] for r in reviewed))
    quality.add("Query good", share(r["Query good? (Y/Partly/N)"] for r in reviewed if r["Search query"]))
    quality.add("Not useful (noise)", strict((r["Useful? (Y/Partly/N)"] for r in reviewed), yes="N"))
    quality.note = "Partly counts as half (strict: only Y). Query good counts only points with a query."
    report.tables.append(quality)

    # Completeness: over the claim rows whose Missed checks was given, from their reviewed points.
    by_claim: dict[tuple[str, str], list[Read]] = {}
    for r in reviewed:
        by_claim.setdefault((r["Case no"] or "", r["Claim"] or ""), []).append(r)
    found = missed = 0.0
    for c in claims:
        if c["Missed checks"] is None:
            continue
        found += share(r["Useful? (Y/Partly/N)"] for r in by_claim.get((c["Case no"] or "", c["Claim"] or ""), [])).hits
        missed += int(c["Missed checks"])
    complete = Table("Completeness", ("Measure", "Value"))
    complete.add("Points complete", strict(c["Points complete? (Y/N)"] for c in claims))
    complete.add("Estimated recall", Rate(found, found + missed) if found + missed else Rate(0, 0))
    complete.add("Missed checks, total", int(missed))
    complete.add("Claims with duplicates", strict(c["Duplicates? (Y/N)"] for c in claims))
    complete.note = "Recall is estimated: useful points ÷ (useful points + missed checks), over the rows whose Missed checks was given. Rows include the case-level checks."
    report.tables.append(complete)

    verticals = Table("By vertical", ("Vertical", "Points", "Useful", "Services right"), sortable=True)
    for v in sorted({_vertical(r) for r in reviewed}):
        group = [r for r in reviewed if _vertical(r) == v]
        verticals.add(
            v,
            len(group),
            share(r["Useful? (Y/Partly/N)"] for r in group),
            share(r["Services right? (Y/Partly/N)"] for r in group),
        )
    report.tables.append(verticals)

    origins = Table("By where the point came from", ("From", "Points", "Useful"))
    for kind in ("allegation", "request", "statement", "none"):
        group = [r for r in reviewed if kind in _kinds(r["From"])]
        origins.add(kind, len(group), share(r["Useful? (Y/Partly/N)"] for r in group))
    origins.note = "A point from several kinds of item counts under each."
    report.tables.append(origins)

    # verify-2 (LDR-0052): by what the point checks, and how much it matters. Empty for verify-1 sets.
    checks = Table("By check", ("Check", "Points", "Useful", "Services right", "Neutral"), sortable=True)
    for check in sorted({r["Check"] for r in reviewed if r["Check"]}):
        group = [r for r in reviewed if r["Check"] == check]
        checks.add(
            check,
            len(group),
            share(r["Useful? (Y/Partly/N)"] for r in group),
            share(r["Services right? (Y/Partly/N)"] for r in group),
            strict(r["Neutral? (Y/N)"] for r in group),
        )
    if checks.rows:
        checks.note = "Check: what the point checks (DONE, KEPT, RIGHT, …) and whether a fact or a rule answers it."
        report.tables.append(checks)
    priorities = Table("By priority", ("Priority", "Points", "Useful"))
    for priority in ("CORE", "SUPPORTING"):
        group = [r for r in reviewed if r["Priority"] == priority]
        if group:
            priorities.add(priority, len(group), share(r["Useful? (Y/Partly/N)"] for r in group))
    if priorities.rows:
        report.tables.append(priorities)

    services = Table("Services", ("Service", "Points naming it", "Services right", "Added as missing"), sortable=True)
    named = sorted(
        {s for r in points for s in _services(r["Services"])}
        | {r["Missing service"] for r in reviewed if r["Missing service"]}
    )
    for s in named:
        group = [r for r in reviewed if s in _services(r["Services"])]
        services.add(
            s,
            sum(1 for r in points if s in _services(r["Services"])),
            share(r["Services right? (Y/Partly/N)"] for r in group),
            sum(1 for r in reviewed if r["Missing service"] == s),
        )
    services.note = "Added as missing: how often a reviewer named it as a service the point should have used."
    report.tables.append(services)

    # From the export: no review needed.
    sizes = Table(
        "Points per claim (no review needed)", ("Group", "Claims", "Mean", "Median", "90th percentile", "Max")
    )
    _stats(sizes, "All claims", [int(c["Points"] or 0) for c in claim_rows])
    for v in sorted({c["Vertical"] or "?" for c in claim_rows}):
        _stats(sizes, v, [int(c["Points"] or 0) for c in claim_rows if (c["Vertical"] or "?") == v])
    _stats(sizes, CASE_LEVEL, [int(c["Points"] or 0) for c in claims if c["Claim"] == CASE_LEVEL])
    report.tables.append(sizes)

    report.tables.append(
        mix((s for r in points for s in _services(r["Services"])), "Services named (no review needed)", "Service")
    )
    auto = Table("From the export (no review needed)", ("Measure", "Value"))
    unconnected = [
        r
        for r in points
        if _services(r["Services"])
        and all(line.endswith(NOT_CONNECTED) for line in (r["Services"] or "").splitlines() if line.strip())
    ]
    auto.add("Points naming only services not connected yet", Rate(len(unconnected), len(points)))
    uncovered = [c for c in claims if c["Not covered"]]
    auto.add("Linked items no point covers", sum(len((c["Not covered"] or "").splitlines()) for c in claims))
    auto.add("Rows with an item no point covers", Rate(len(uncovered), len(claims)))
    report.tables.append(auto)

    corrections = Table("Corrections (no review needed)", ("Correction", "Count", "Per 100 claims"))
    tally: dict[str, int] = {}
    for c in claims:
        for line in (c["Corrections"] or "").splitlines():
            name = line.split(" (", 1)[0]
            tally[name] = tally.get(name, 0) + 1
    for name, count in sorted(tally.items(), key=lambda kv: -kv[1]):
        corrections.add(name, count, round(100 * count / len(claim_rows), 1) if claim_rows else None)
    report.tables.append(corrections)

    noise = Table("Points marked not useful", ("Case no", "Claim", "Point", "Question", "Notes"))
    for r in reviewed:
        if r["Useful? (Y/Partly/N)"] == "N":
            noise.add(r["Case no"], r["Claim"], r["Point"], r["Question"], r["Notes"])
    report.texts.append(noise)
    gaps = Table("What's missing", ("Case no", "Claim", "Missed checks", "What's missing"))
    for c in claims:
        if c["What's missing"]:
            gaps.add(c["Case no"], c["Claim"], c["Missed checks"], c["What's missing"])
    report.texts.append(gaps)
    return report
