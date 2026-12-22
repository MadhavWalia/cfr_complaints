"""The deterministic half of verification: the model's points, checked and numbered (contracts.md §3).

Corrections never fail the stage; each is a ``VerificationFinding`` (ids, never text):

- an unknown service is removed (UNKNOWN_SERVICE); a point left with none is dropped;
- a document search named without a query is removed (MISSING_QUERY); a query with no document
  search is cleared;
- unknown origins and sections are removed (UNKNOWN_ORIGIN, UNKNOWN_SECTION);
- a point with no question is dropped;
- a linked request or statement that no kept point comes from is recorded (NOT_COVERED);
- verify-2 (LDR-0052): a point missing what settles it, or any origin, is dropped (INCOMPLETE_POINT); an answer kind
  its check can't take is set to the one it can, when there is one (ANSWER_KIND_FIXED), else the
  point is dropped; a search is cut to its limits (QUERY_TRIMMED).

``apply_review`` first applies the review's operations to the draft (LDR-0052 §5.4 C1); one that
can't apply is ignored (REVIEW_OP_INVALID), and every other change is a REVIEW_* finding with its
reason.

Point ids run v1, v2… through the case: claims in claim-set order, then the case-level check.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from cfr_v2.contracts import (
    ANSWER_KINDS,
    AnswerKind,
    CaseLevelItem,
    CheckKind,
    ClaimRoutingOutcome,
    ClaimSetRevision,
    ClaimVerification,
    ClaimVerificationOutcome,
    ContextPackRef,
    EvidenceServiceRegistry,
    PointPriority,
    ProcedureCitation,
    ReviewReason,
    RoutingResult,
    ServiceKind,
    VerificationFinding,
    VerificationIssue,
    VerificationPoint,
    VerificationScope,
    VerificationSet,
)
from cfr_v2.contracts.verification import (
    HIGH_LEVEL_KEYWORDS_MAX,
    LOW_LEVEL_KEYWORDS_MAX,
    QUERY_MAX_WORDS,
)


@dataclass
class Checked:
    """One call's points after the checks, without ids yet."""

    points: list[dict[str, Any]] = field(default_factory=list)
    findings: list[VerificationFinding] = field(default_factory=list)


def _text(value: Any) -> str | None:
    found = (value or "").strip() if isinstance(value, str) else None
    return found or None


def _get(point: Any, name: str) -> Any:
    return point.get(name) if isinstance(point, dict) else getattr(point, name, None)


_SETTLED = ("check_kind", "answer_kind", "expected_evidence", "priority")
PROCEDURES = "documents.cfr_procedures"  # the only service the routed sections are from


def _settled(raw: Any, note) -> dict[str, Any] | None:
    """What settles a verify-2 point, checked; ``{}`` for a verify-1 point; None to drop it."""
    given = {name: _get(raw, name) for name in _SETTLED}
    if all(v is None for v in given.values()):
        return {}
    try:
        check, answer = CheckKind(given["check_kind"]), AnswerKind(given["answer_kind"])
        priority = PointPriority(given["priority"])
    except ValueError:
        note(VerificationIssue.INCOMPLETE_POINT, None)
        return None
    evidence = _text(given["expected_evidence"])
    if evidence is None:
        note(VerificationIssue.INCOMPLETE_POINT, None)
        return None
    allowed = ANSWER_KINDS[check]
    if answer not in allowed:
        if len(allowed) != 1:
            note(VerificationIssue.INCOMPLETE_POINT, None)
            return None
        (answer,) = allowed
        note(VerificationIssue.ANSWER_KIND_FIXED, None)
    return {"check_kind": check, "answer_kind": answer, "expected_evidence": evidence, "priority": priority}


# --- the review's operations (C1) -------------------------------------------------------------

_REVIEW_FINDING = {
    "EDIT": VerificationIssue.REVIEW_EDITED,
    "SPLIT": VerificationIssue.REVIEW_SPLIT,
    "MERGE": VerificationIssue.REVIEW_MERGED,
    "DROP": VerificationIssue.REVIEW_DROPPED,
    "ADD": VerificationIssue.REVIEW_ADDED,
}


def _reason(reason: Any) -> ReviewReason | None:
    try:
        return ReviewReason(reason) if reason is not None else None
    except ValueError:
        return None


def draft_shown(draft: Sequence[Any]) -> tuple[tuple[str, ...], str]:
    """A draft as its review is shown it: the ids d1, d2… and the points with them, as JSON."""
    ids = draft_ids(draft)
    shown = [{"id": i, **_json_ready(p)} for i, p in zip(ids, draft, strict=True)]
    return ids, json.dumps(shown, ensure_ascii=False)


def _json_ready(point: Any) -> dict[str, Any]:
    if isinstance(point, dict):
        return point
    dump = getattr(point, "model_dump", None)
    return dump(mode="json") if callable(dump) else dict(vars(point))


def draft_ids(draft: Sequence[Any]) -> tuple[str, ...]:
    return tuple(f"d{i}" for i in range(1, len(draft) + 1))


def _as_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    dump = getattr(raw, "model_dump", None)
    return dict(dump()) if callable(dump) else dict(vars(raw))


def apply_review(  # noqa: C901
    draft: Sequence[Any], operations: Sequence[Any]
) -> tuple[list[dict[str, Any]], list[VerificationFinding]]:
    """The draft after the review: replacements in the draft's order, additions at the end.

    One operation per draft point; a draft point with none is kept. An operation that can't apply
    (an unknown or repeated draft id, EDIT without one point, SPLIT without two or more, MERGE into
    itself or into a later point, ADD with a draft id or no point) is ignored, and so is a MERGE
    into a point the review drops: the merged point is kept. A merged point's origins, services,
    sections and CORE priority join the point its merges end at, and its search when that has none.
    """
    ids = draft_ids(draft)
    findings: list[VerificationFinding | None] = []  # a merge's place is filled once drops are known
    result: dict[str, list[dict[str, Any]]] = {i: [_as_dict(p)] for i, p in zip(ids, draft, strict=True)}
    merges: list[tuple[str, str, Any, int]] = []  # merged, into, reason, its finding's place
    added: list[dict[str, Any]] = []
    seen: set[str] = set()

    def note(issue: VerificationIssue, ref: str | None, reason: Any = None) -> None:
        findings.append(VerificationFinding(issue=issue, ref=ref, reason=_reason(reason)))

    for op in operations or ():
        action, draft_id = _get(op, "action"), _get(op, "draft_id")
        points = [_as_dict(p) for p in _get(op, "points") or ()]
        reason = _get(op, "reason")
        if action == "ADD":
            if draft_id is not None or not points:
                note(VerificationIssue.REVIEW_OP_INVALID, draft_id)
                continue
            added += points
            note(VerificationIssue.REVIEW_ADDED, None, reason)
            continue
        if draft_id not in result or draft_id in seen:
            note(VerificationIssue.REVIEW_OP_INVALID, draft_id if isinstance(draft_id, str) else None)
            continue
        seen.add(draft_id)
        if action == "KEEP":
            continue
        if action == "EDIT" and len(points) == 1 or action == "SPLIT" and len(points) >= 2:
            result[draft_id] = points
        elif action == "DROP":
            result[draft_id] = []
        elif action == "MERGE" and _get(op, "into") in result and ids.index(_get(op, "into")) < ids.index(draft_id):
            merges.append((draft_id, _get(op, "into"), reason, len(findings)))
            findings.append(None)  # decided below, once every drop is known
            continue
        else:
            note(VerificationIssue.REVIEW_OP_INVALID, draft_id)
            continue
        note(_REVIEW_FINDING[action], draft_id, reason)
    # Earlier points first: a merge always joins an earlier point, so its target is settled by then.
    joined: dict[str, str] = {}  # a merged point -> the point its merges end at
    for merged, into, reason, place in sorted(merges, key=lambda m: ids.index(m[0])):
        target = joined.get(into, into)
        if not result[target]:  # dropped by the review: the merge can't apply, the point stays
            findings[place] = VerificationFinding(issue=VerificationIssue.REVIEW_OP_INVALID, ref=merged)
            continue
        joined[merged] = target
        into_point = result[target][0]
        for p in result[merged]:  # as consolidate joins duplicates: nothing the point needed is lost
            for name in ("origins", "services", "sections"):
                into_point[name] = list(dict.fromkeys([*(into_point.get(name) or ()), *(p.get(name) or ())]))
            if into_point.get("search") is None:
                into_point["search"] = p.get("search")
            if p.get("priority") == PointPriority.CORE:
                into_point["priority"] = PointPriority.CORE.value
        result[merged] = []
        findings[place] = VerificationFinding(issue=VerificationIssue.REVIEW_MERGED, ref=merged, reason=_reason(reason))
    return [p for i in ids for p in result[i]] + added, [f for f in findings if f is not None]


def search_of(raw: Any) -> tuple[dict[str, Any] | None, bool]:
    """A point's search, from verify-2's ``search`` or verify-1's ``search_query``, cut to its limits
    (LDR-0052 §5.4 C8): the query to ``QUERY_MAX_WORDS`` words, each keyword list to its length,
    blanks and repeats dropped. The second value says whether anything was cut."""
    spec = _get(raw, "search")
    query = _text(_get(spec, "query")) if spec is not None else _text(_get(raw, "search_query"))
    if query is None:
        return None, False
    words = query.split()
    trimmed = len(words) > QUERY_MAX_WORDS
    found: dict[str, Any] = {"query": " ".join(words[:QUERY_MAX_WORDS]) if trimmed else query}
    for name, most in (
        ("low_level_keywords", LOW_LEVEL_KEYWORDS_MAX),
        ("high_level_keywords", HIGH_LEVEL_KEYWORDS_MAX),
    ):
        given = _get(spec, name) if spec is not None else None
        kept = list(dict.fromkeys(k.strip() for k in given or () if isinstance(k, str) and k.strip()))
        if len(kept) > most:
            trimmed, kept = True, kept[:most]
        if kept:
            found[name] = tuple(kept)
    return found, trimmed


def check_points(  # noqa: C901
    answer: Sequence[Any],
    registry: EvidenceServiceRegistry,
    *,
    origin_ids: Sequence[str],
    section_ids: Sequence[str] = (),
    must_cover: Sequence[str] = (),
    required: Mapping[str, CheckKind] | None = None,
) -> Checked:
    """One call's points, checked. ``required``: the check each linked item must have (rule C7)."""
    checked = Checked()

    def note(issue: VerificationIssue, ref: str | None) -> None:
        checked.findings.append(VerificationFinding(issue=issue, ref=ref))

    allowed_origins, allowed_sections = set(origin_ids), set(section_ids)
    for raw in answer or ():
        question = _text(_get(raw, "question"))
        if question is None:
            continue
        settled = _settled(raw, note)
        if settled is None:
            continue
        search, trimmed = search_of(raw)
        query = search["query"] if search else None
        services = []
        for service_id in dict.fromkeys(_get(raw, "services") or ()):
            service = registry.get(service_id)
            if service is None:
                note(VerificationIssue.UNKNOWN_SERVICE, str(service_id))
            elif service.kind is ServiceKind.DOCUMENT_SEARCH and query is None:
                note(VerificationIssue.MISSING_QUERY, service_id)
            elif settled and not service.can_answer(settled["answer_kind"]):  # C3
                note(VerificationIssue.SERVICE_CANT_ANSWER, service_id)
            else:
                services.append(service_id)
        if not services:
            continue
        if not any(registry.get(s).kind is ServiceKind.DOCUMENT_SEARCH for s in services):
            search = None
        elif trimmed:
            note(VerificationIssue.QUERY_TRIMMED, None)
        origins = []
        for origin in dict.fromkeys(_get(raw, "origins") or ()):
            if origin in allowed_origins:
                origins.append(origin)
            else:
                note(VerificationIssue.UNKNOWN_ORIGIN, str(origin))
        if settled and not origins:  # nothing says what it checks, so nothing could be covered by it
            note(VerificationIssue.INCOMPLETE_POINT, None)
            continue
        sections = []
        searches_procedures = PROCEDURES in services
        for section in dict.fromkeys(_get(raw, "sections") or ()):
            if section not in allowed_sections:
                note(VerificationIssue.UNKNOWN_SECTION, str(section))
            elif not searches_procedures:  # C4: no procedure search would use it
                note(VerificationIssue.SECTION_DROPPED, str(section))
            else:
                sections.append(section)
        checked.points.append(
            {
                "question": question,
                "proposition": _text(_get(raw, "proposition")),
                "origins": tuple(origins),
                "services": tuple(services),
                "search": search,
                "sections": tuple(sections),
                **settled,
            }
        )
    covered = {o for p in checked.points for o in p["origins"]}
    for item in must_cover:
        if item not in covered:
            note(VerificationIssue.NOT_COVERED, item)
            continue
        wanted = (required or {}).get(item)
        kinds = {p.get("check_kind") for p in checked.points if item in p["origins"]}
        if wanted is not None and None not in kinds and wanted not in kinds:  # C7 (verify-2 points only)
            note(VerificationIssue.REQUIRED_CHECK_MISSING, item)
    return checked


@dataclass(frozen=True)
class ClaimOutcome:
    """A routed claim's checked answer, with what its call was shown."""

    claim_id: str
    vertical_id: str
    sections_shown: tuple[ProcedureCitation, ...]
    checked: Checked


# --- across the case: duplicates (C5) and the cap (C6) -------------------------------------------

ALLEGATION_CAP = 6  # allegation points per claim (LDR-0052 §5.4 C6, decided 2026-12-15)
SIMILAR_QUESTIONS = 0.8  # token Jaccard at which two allegation points ask the same thing
_WORDS = re.compile(r"\w+")


@dataclass
class Kept:
    """A point that survives consolidation: the claim it belongs to (None: the case) and the other
    claims it serves after a merge across claims."""

    claim_id: str | None
    point: dict[str, Any]
    shared_with: list[str] = field(default_factory=list)


def _from_items_only(point: Mapping[str, Any]) -> bool:
    """True when every origin is a request or an agent statement (r1, s1), none an allegation (a1)."""
    origins = point.get("origins") or ()
    return bool(origins) and not any(o.startswith("a") for o in origins)


def _from_allegations_only(point: Mapping[str, Any]) -> bool:
    """True when every origin is an allegation: only such points are capped, so no request or
    statement loses its point to the cap."""
    origins = point.get("origins") or ()
    return bool(origins) and all(o.startswith("a") for o in origins)


def _similar(one: str, other: str) -> bool:
    a, b = set(_WORDS.findall(one.lower())), set(_WORDS.findall(other.lower()))
    return bool(a | b) and len(a & b) / len(a | b) >= SIMILAR_QUESTIONS


def _thing(claim_id: str | None, point: Mapping[str, Any]) -> tuple:
    """What a claim's point checks: its origins, check and answer kind."""
    return claim_id, frozenset(point.get("origins") or ()), point.get("check_kind"), point.get("answer_kind")


def _same(
    one: Kept,
    other_claim: str | None,
    point: Mapping[str, Any],
    contexts: Mapping[str | None, Any],
    written: Mapping[tuple, int],
) -> bool:
    """C5: the same thing to check: the same origins, check and answer kind, and either the same
    question in other words, or (only from another claim's call) the one check each claim wrote on the
    same request or statement. A claim that wrote several on it asked different things, so then the
    questions are compared. verify-1 points are never merged."""
    if (one.claim_id is None) != (other_claim is None) or point.get("check_kind") is None:
        return False
    kinds = ("check_kind", "answer_kind")
    if any(one.point.get(k) != point.get(k) for k in kinds):
        return False
    if set(one.point.get("origins") or ()) != set(point.get("origins") or ()):
        return False
    if one.claim_id != other_claim and contexts.get(one.claim_id) != contexts.get(other_claim):
        return False  # a shared point is retrieved once, in its owner's context: it must be the other's too
    each_wrote_one = written[_thing(one.claim_id, point)] == 1 and written[_thing(other_claim, point)] == 1
    if _from_items_only(point) and one.claim_id != other_claim and each_wrote_one:
        return True
    return _similar(one.point["question"], point["question"])


def consolidate(
    calls: Sequence[tuple[str | None, Checked]],
    contexts: Mapping[str | None, Any] | None = None,
) -> tuple[list[Kept], list[tuple[Kept, str | None]], list[str]]:
    """The case's points after C5 and C6, in call order: the kept points, each merge (the point it
    joined, and the claim the duplicate came from), and the claims whose points were capped (one
    entry per point dropped).

    C5: a duplicate joins the earlier point. From the same claim, its services and sections join too;
    from another claim, that claim joins ``shared_with`` (sections stay the earlier claim's, as they
    number its own sections); a CORE duplicate makes the point CORE. Across claims only when
    ``contexts`` gives both claims the same retrieval context (accounts and event window): a shared
    point is retrieved once, in its owner's context. C6: a claim's own points from
    allegations alone beyond ``ALLEGATION_CAP`` are dropped, CORE before SUPPORTING and then in order;
    a point with any request or statement among its origins, a verify-1 point or a shared point is
    never dropped, so the cap can't uncover a linked item.
    """
    kept: list[Kept] = []
    merged: list[tuple[Kept, str | None]] = []
    written = Counter(_thing(claim_id, p) for claim_id, checked in calls for p in checked.points)
    for claim_id, checked in calls:
        for point in checked.points:
            into = next((k for k in kept if _same(k, claim_id, point, contexts or {}, written)), None)
            if into is None:
                kept.append(Kept(claim_id, dict(point)))
                continue
            merged.append((into, claim_id))
            target = into.point
            if point.get("priority") is PointPriority.CORE:  # the stronger priority wins
                target["priority"] = PointPriority.CORE
            target["services"] = tuple(dict.fromkeys([*target["services"], *point["services"]]))
            if target.get("search") is None:
                target["search"] = point.get("search")
            if claim_id == into.claim_id:
                target["sections"] = tuple(dict.fromkeys([*target.get("sections", ()), *point.get("sections", ())]))
            elif claim_id not in into.shared_with:
                into.shared_with.append(claim_id)
    capped: list[str] = []
    dropped: set[int] = set()
    for claim_id, _ in calls:
        if claim_id is None:
            continue
        own = [
            (i, k)
            for i, k in enumerate(kept)
            if k.claim_id == claim_id
            and not k.shared_with
            and k.point.get("priority") is not None
            and _from_allegations_only(k.point)
        ]
        ranked = sorted(own, key=lambda ik: (ik[1].point["priority"] is not PointPriority.CORE, ik[0]))
        for i, _ in ranked[ALLEGATION_CAP:]:
            dropped.add(i)
            capped.append(claim_id)
    gone = {id(kept[i]) for i in dropped}
    # A duplicate merged into a point the cap dropped goes with it: CAPPED says so, not MERGED.
    merged = [(into, claim_id) for into, claim_id in merged if id(into) not in gone]
    return [k for i, k in enumerate(kept) if i not in dropped], merged, capped


def build_set(
    claim_set: ClaimSetRevision,
    routing: RoutingResult,
    routing_ref: str,
    *,
    claims: Sequence[ClaimOutcome],
    case_items: Sequence[CaseLevelItem],
    case_checked: Checked | None,
    registry: EvidenceServiceRegistry,
    verticals_sha256: str | None,
    program_version: str,
    run_id: str | None = None,
    context_packs: Sequence[ContextPackRef] = (),
) -> VerificationSet:
    by_claim = {c.claim_id: c for c in claims}
    routed_as = {r.claim_id: r.outcome for r in routing.claims}
    calls: list[tuple[str | None, Checked]] = []
    for claim in claim_set.claims:
        outcome = routed_as.get(claim.claim_id)
        if outcome is None:
            raise ValueError(f"routing has no decision for {claim.claim_id}")
        if outcome is ClaimRoutingOutcome.ROUTED:
            calls.append((claim.claim_id, by_claim[claim.claim_id].checked))
    if case_checked is not None:
        calls.append((None, case_checked))

    contexts = {
        c.claim_id: (c.account_refs, c.event_window_start, c.event_window_end, c.time_quality) for c in claim_set.claims
    }  # what a claim's retrievals are scoped by (EvidenceRequest)
    kept, merged, capped = consolidate(calls, contexts)
    points: list[VerificationPoint] = []
    for k in kept:
        scope = VerificationScope.CLAIM if k.claim_id else VerificationScope.CASE
        points.append(
            VerificationPoint(
                point_id=f"v{len(points) + 1}",
                scope=scope,
                claim_id=k.claim_id,
                shared_with=tuple(k.shared_with),
                **k.point,
            )
        )
    ids = {id(k): p.point_id for k, p in zip(kept, points, strict=True)}
    findings = [f.model_copy(update={"claim_id": claim_id}) for claim_id, checked in calls for f in checked.findings]
    findings += [
        VerificationFinding(issue=VerificationIssue.MERGED, ref=ids[id(into)], claim_id=claim_id)
        for into, claim_id in merged
    ]
    findings += [VerificationFinding(issue=VerificationIssue.CAPPED, claim_id=claim_id) for claim_id in capped]

    entries: list[ClaimVerification] = []
    for claim in claim_set.claims:
        outcome = routed_as[claim.claim_id]
        if outcome is ClaimRoutingOutcome.ROUTED:
            done = by_claim[claim.claim_id]
            entries.append(
                ClaimVerification(
                    claim_id=claim.claim_id,
                    outcome=ClaimVerificationOutcome.VERIFIED,
                    vertical_id=done.vertical_id,
                    routing_outcome=outcome,
                    point_ids=tuple(p.point_id for p in points if claim.claim_id in p.claim_ids),
                    sections_shown=done.sections_shown,
                )
            )
        else:
            entries.append(
                ClaimVerification(
                    claim_id=claim.claim_id, outcome=ClaimVerificationOutcome.NO_VERTICAL, routing_outcome=outcome
                )
            )
    return VerificationSet(
        case_id=claim_set.case_id,
        run_id=run_id or claim_set.run_id,  # a re-run's claim set is the source run's
        claim_set_hash=claim_set.claim_set_hash,
        routing_ref=routing_ref,
        program_version=program_version,
        evidence_services_version=registry.version,
        verticals_sha256=verticals_sha256,
        claims=tuple(entries),
        case_level_items=tuple(case_items),
        points=tuple(points),
        findings=tuple(findings),
        context_packs=tuple(context_packs),
    )
