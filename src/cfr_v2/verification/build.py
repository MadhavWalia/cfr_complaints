"""The deterministic half of verification: the model's points, checked and numbered (contracts.md §3).

Corrections never fail the stage; each is a ``VerificationFinding`` (ids, never text):

- an unknown service is removed (UNKNOWN_SERVICE); a point left with none is dropped;
- a document search named without a query is removed (MISSING_QUERY); a query with no document
  search is cleared;
- unknown origins and sections are removed (UNKNOWN_ORIGIN, UNKNOWN_SECTION);
- a point with no question is dropped;
- a linked request or statement that no kept point comes from is recorded (NOT_COVERED);
- verify-2 (LDR-0052): a point missing what settles it is dropped (INCOMPLETE_POINT); an answer kind
  its check can't take is set to the one it can, when there is one (ANSWER_KIND_FIXED), else the
  point is dropped; a search is cut to its limits (QUERY_TRIMMED).

``apply_review`` first applies the review's operations to the draft (LDR-0052 §5.4 C1); one that
can't apply is ignored (REVIEW_OP_INVALID), and every other change is a REVIEW_* finding with its
reason.

Point ids run v1, v2… through the case: claims in claim-set order, then the case-level check.
"""

from __future__ import annotations

from collections.abc import Sequence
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


def draft_ids(draft: Sequence[Any]) -> tuple[str, ...]:
    return tuple(f"d{i}" for i in range(1, len(draft) + 1))


def _as_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    dump = getattr(raw, "model_dump", None)
    return dict(dump()) if callable(dump) else dict(vars(raw))


def apply_review(
    draft: Sequence[Any], operations: Sequence[Any]
) -> tuple[list[dict[str, Any]], list[VerificationFinding]]:
    """The draft after the review: replacements in the draft's order, additions at the end.

    One operation per draft point; a draft point with none is kept. An operation that can't apply
    (an unknown or repeated draft id, EDIT without one point, SPLIT without two or more, MERGE into
    itself or into a later point, ADD with a draft id or no point) is ignored, and so is a MERGE
    into a point the review drops: the merged point is kept. A merged point's origins join the point
    its merges end at.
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
        origins = [o for p in result[merged] for o in p.get("origins") or ()]
        result[target][0]["origins"] = list(dict.fromkeys([*(result[target][0].get("origins") or ()), *origins]))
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


def check_points(
    answer: Sequence[Any],
    registry: EvidenceServiceRegistry,
    *,
    origin_ids: Sequence[str],
    section_ids: Sequence[str] = (),
    must_cover: Sequence[str] = (),
) -> Checked:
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
        sections = []
        for section in dict.fromkeys(_get(raw, "sections") or ()):
            if section in allowed_sections:
                sections.append(section)
            else:
                note(VerificationIssue.UNKNOWN_SECTION, str(section))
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
    return checked


@dataclass(frozen=True)
class ClaimOutcome:
    """A routed claim's checked answer, with what its call was shown."""

    claim_id: str
    vertical_id: str
    sections_shown: tuple[ProcedureCitation, ...]
    checked: Checked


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
    points: list[VerificationPoint] = []
    findings: list[VerificationFinding] = []
    entries: list[ClaimVerification] = []

    def add(checked: Checked, scope: VerificationScope, claim_id: str | None) -> tuple[str, ...]:
        ids = []
        for p in checked.points:
            point_id = f"v{len(points) + 1}"
            points.append(VerificationPoint(point_id=point_id, scope=scope, claim_id=claim_id, **p))
            ids.append(point_id)
        findings.extend(f.model_copy(update={"claim_id": claim_id}) for f in checked.findings)
        return tuple(ids)

    for claim in claim_set.claims:
        outcome = routed_as.get(claim.claim_id)
        if outcome is None:
            raise ValueError(f"routing has no decision for {claim.claim_id}")
        if outcome is ClaimRoutingOutcome.ROUTED:
            done = by_claim[claim.claim_id]
            entries.append(
                ClaimVerification(
                    claim_id=claim.claim_id,
                    outcome=ClaimVerificationOutcome.VERIFIED,
                    vertical_id=done.vertical_id,
                    routing_outcome=outcome,
                    point_ids=add(done.checked, VerificationScope.CLAIM, claim.claim_id),
                    sections_shown=done.sections_shown,
                )
            )
        else:
            entries.append(
                ClaimVerification(
                    claim_id=claim.claim_id, outcome=ClaimVerificationOutcome.NO_VERTICAL, routing_outcome=outcome
                )
            )
    if case_checked is not None:
        add(case_checked, VerificationScope.CASE, None)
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
