"""C05 ``c05.verification`` output: what to check for each claim, and where the evidence should come from.

LDR-0046 moved verification points here from C02 Pass 2. A routed claim gets points written
against its vertical and the procedure sections routing saw. Requests and agent statements
linked to no claim, or only to claims with no vertical, go to one case-level conduct and
commitments check. See lld/components/c05-planner/contracts.md §3.

``verify-2`` (LDR-0052) adds what settles each point (``check_kind``, ``answer_kind``,
``expected_evidence``, ``priority``), a search spec in place of the bare query, and points shared by
claims. Sets written by ``verify-1`` still load: their points have none of the four, and their
``search_query`` becomes a ``search`` with no keywords.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from ._base import SHA256_PATTERN, Contract
from .artifacts import ArtifactRef
from .registry import SERVICE_ID_PATTERN, AnswerKind, EvidenceServiceRegistry, ServiceKind
from .routing import ClaimRoutingOutcome, ProcedureCitation
from .understanding import SOURCE_ORIGIN_PATTERN

POINT_ID_PATTERN = r"^v[1-9][0-9]*$"
POINT_ORIGIN_PATTERN = r"^[ars][1-9][0-9]*$"  # an allegation (a1), a request (r1) or an agent statement (s1)
SECTION_ID_PATTERN = r"^p[1-9][0-9]*$"  # a section shown to the model, numbered in the order shown


class VerificationScope(StrEnum):
    CLAIM = "CLAIM"  # part of a vertical's review of one claim
    CASE = "CASE"  # the case-level conduct and commitments check


class CheckKind(StrEnum):
    """What a point checks, by what it comes from (LDR-0052 §4.3)."""

    HAPPENED = "HAPPENED"  # an allegation: what the records show happened
    EXPECTED = "EXPECTED"  # an allegation: what should have happened
    DONE = "DONE"  # a request, or an agent's ACTION: was it done
    DUE = "DUE"  # a request: should it have been done
    TRUE = "TRUE"  # an agent's FACT: is it true
    KEPT = "KEPT"  # an agent's COMMITMENT: was it kept, and in time
    RIGHT = "RIGHT"  # an agent's ADVICE: was it right by guidance


# The answer kinds each check can take: a FACT statement can be about the account or about a policy.
ANSWER_KINDS: dict[CheckKind, frozenset[AnswerKind]] = {
    CheckKind.HAPPENED: frozenset({AnswerKind.FACT}),
    CheckKind.EXPECTED: frozenset({AnswerKind.RULE}),
    CheckKind.DONE: frozenset({AnswerKind.FACT}),
    CheckKind.DUE: frozenset({AnswerKind.RULE}),
    CheckKind.TRUE: frozenset({AnswerKind.FACT, AnswerKind.RULE}),
    CheckKind.KEPT: frozenset({AnswerKind.FACT}),
    CheckKind.RIGHT: frozenset({AnswerKind.RULE}),
}


class PointPriority(StrEnum):
    CORE = "CORE"  # the claim can't be decided without it
    SUPPORTING = "SUPPORTING"


QUERY_MAX_WORDS = 30
LOW_LEVEL_KEYWORDS_MAX = 6
HIGH_LEVEL_KEYWORDS_MAX = 3


class SearchSpec(Contract):
    """A document search (LDR-0052 §5.3): one question carrying the case's facts, with the keywords
    LightRAG's graph search takes ready-made (LDR-0044). C07 maps it onto a store's search request."""

    query: str = Field(min_length=1)
    low_level_keywords: tuple[str, ...] = Field(default=(), max_length=LOW_LEVEL_KEYWORDS_MAX)
    high_level_keywords: tuple[str, ...] = Field(default=(), max_length=HIGH_LEVEL_KEYWORDS_MAX)

    @model_validator(mode="after")
    def _clean(self) -> SearchSpec:
        if not self.query.strip():
            raise ValueError("an empty search query is no query")
        for keywords in (self.low_level_keywords, self.high_level_keywords):
            if any(not k.strip() for k in keywords) or len(keywords) != len(set(keywords)):
                raise ValueError("keywords are non-empty and listed once")
        return self


def legacy_search(data: Any) -> Any:
    """A ``verify-1`` point or request point: its ``search_query`` becomes a ``search``."""
    if isinstance(data, dict) and "search_query" in data:
        data = dict(data)
        query = data.pop("search_query")
        if query is not None and data.get("search") is None:
            data["search"] = {"query": query}
    return data


class VerificationPoint(Contract):
    """One thing to check, and which services should answer it. Neutral: never assumes the answer.

    Any one service answering covers the point; answers that disagree go to reconciliation.
    """

    point_id: str = Field(pattern=POINT_ID_PATTERN)
    scope: VerificationScope
    claim_id: str | None = None
    question: str = Field(min_length=1)
    proposition: str | None = None  # what someone said happened, to test against the evidence
    origins: tuple[str, ...] = ()
    services: tuple[str, ...] = Field(min_length=1)
    search: SearchSpec | None = None  # for DOCUMENT_SEARCH services
    sections: tuple[str, ...] = ()
    # verify-2 (LDR-0052): all four, or none (a verify-1 point).
    check_kind: CheckKind | None = None
    answer_kind: AnswerKind | None = None
    expected_evidence: str | None = None  # what would settle it
    priority: PointPriority | None = None
    shared_with: tuple[str, ...] = ()  # other claims this point serves, after a merge across claims

    @model_validator(mode="before")
    @classmethod
    def _legacy(cls, data: Any) -> Any:
        return legacy_search(data)

    @property
    def search_query(self) -> str | None:
        return self.search.query if self.search else None

    @property
    def claim_ids(self) -> tuple[str, ...]:
        """Every claim the point serves: its own, then those it is shared with."""
        return (self.claim_id, *self.shared_with) if self.claim_id else ()

    @model_validator(mode="after")
    def _shape(self) -> VerificationPoint:
        if (self.scope is VerificationScope.CLAIM) != (self.claim_id is not None):
            raise ValueError("a CLAIM point names its claim; a CASE point names none")
        if self.scope is VerificationScope.CASE and self.sections:
            raise ValueError("the case-level check is shown no procedure sections")
        if self.shared_with and self.scope is VerificationScope.CASE:
            raise ValueError("only a CLAIM point is shared with other claims")
        if self.claim_id in self.shared_with or len(self.shared_with) != len(set(self.shared_with)):
            raise ValueError("a point is shared with other claims, each once")
        settled = (self.check_kind, self.answer_kind, self.expected_evidence, self.priority)
        if any(v is not None for v in settled) and any(v is None for v in settled):
            raise ValueError(f"{self.point_id}: check_kind, answer_kind, expected_evidence and priority go together")
        if self.check_kind is not None and self.answer_kind not in ANSWER_KINDS[self.check_kind]:
            raise ValueError(f"{self.point_id}: a {self.check_kind} check can't take a {self.answer_kind} answer")
        if self.expected_evidence is not None and not self.expected_evidence.strip():
            raise ValueError(f"{self.point_id}: expected_evidence is empty")
        for values, pattern, label in (
            (self.services, SERVICE_ID_PATTERN, "service"),
            (self.origins, POINT_ORIGIN_PATTERN, "origin"),
            (self.sections, SECTION_ID_PATTERN, "section"),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate {label} on {self.point_id}")
            _match_all(values, pattern, label)
        return self


class ClaimVerificationOutcome(StrEnum):
    VERIFIED = "VERIFIED"  # routed: points written
    NO_VERTICAL = "NO_VERTICAL"  # UNMAPPED or NO_ELIGIBLE_VERTICAL: no points; items moved to the case level


class ClaimVerification(Contract):
    claim_id: str = Field(min_length=1)
    outcome: ClaimVerificationOutcome
    vertical_id: str | None = None
    routing_outcome: ClaimRoutingOutcome
    point_ids: tuple[str, ...] = ()
    sections_shown: tuple[ProcedureCitation, ...] = ()  # routing's sections_seen, shown as p1, p2…

    @model_validator(mode="after")
    def _outcome_payload(self) -> ClaimVerification:
        routed = self.routing_outcome is ClaimRoutingOutcome.ROUTED
        if (self.outcome is ClaimVerificationOutcome.VERIFIED) != routed:
            raise ValueError("a claim is VERIFIED exactly when routing ROUTED it")
        if routed and self.vertical_id is None:
            raise ValueError("a VERIFIED claim names its vertical")
        if not routed and (self.vertical_id or self.point_ids or self.sections_shown):
            raise ValueError("a NO_VERTICAL claim has no vertical, points or sections")
        return self


class CaseLevelReason(StrEnum):
    UNLINKED = "UNLINKED"  # linked to no claim
    FROM_UNROUTED_CLAIM = "FROM_UNROUTED_CLAIM"  # linked only to claims with no vertical


class CaseLevelItem(Contract):
    origin: str = Field(pattern=SOURCE_ORIGIN_PATTERN)  # r1 or s1
    reason: CaseLevelReason
    claim_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _claims_match_reason(self) -> CaseLevelItem:
        if (self.reason is CaseLevelReason.FROM_UNROUTED_CLAIM) != bool(self.claim_ids):
            raise ValueError("only an item from unrouted claims names its claims")
        return self


class VerificationIssue(StrEnum):
    UNKNOWN_SERVICE = "UNKNOWN_SERVICE"  # not in the pinned registry: removed; a point left with none is dropped
    UNKNOWN_ORIGIN = "UNKNOWN_ORIGIN"  # not an allegation, request or statement of this claim or case: removed
    UNKNOWN_SECTION = "UNKNOWN_SECTION"  # not one of the sections shown: removed
    MISSING_QUERY = "MISSING_QUERY"  # a DOCUMENT_SEARCH service without a query: that service removed
    NOT_COVERED = "NOT_COVERED"  # a request or statement no point covers (Pass 2's rule, moved here)
    CLAIM_FAILED = "CLAIM_FAILED"  # a claim's call failed after retries; the stage fails
    # verify-2 (LDR-0052 §4.4, §5.4): the review's operations, then the clean-up's rules
    REVIEW_EDITED = "REVIEW_EDITED"
    REVIEW_SPLIT = "REVIEW_SPLIT"
    REVIEW_MERGED = "REVIEW_MERGED"
    REVIEW_DROPPED = "REVIEW_DROPPED"
    REVIEW_ADDED = "REVIEW_ADDED"
    REVIEW_OP_INVALID = "REVIEW_OP_INVALID"  # an operation code could not apply: ignored
    SERVICE_CANT_ANSWER = "SERVICE_CANT_ANSWER"  # a service without the point's answer kind: removed
    SECTION_DROPPED = "SECTION_DROPPED"  # a section on a point no procedure search answers: removed
    MERGED = "MERGED"  # a duplicate merged into an earlier point (shared when across claims)
    CAPPED = "CAPPED"  # an allegation point over the per-claim cap: dropped
    QUERY_TRIMMED = "QUERY_TRIMMED"  # a query or keyword list over its limit: cut
    PROBE_EMPTY = "PROBE_EMPTY"  # the guidance probe found nothing, or couldn't run
    INCOMPLETE_POINT = "INCOMPLETE_POINT"  # a verify-2 point missing what settles it: dropped
    ANSWER_KIND_FIXED = "ANSWER_KIND_FIXED"  # an answer kind its check can't take, set to the one it can
    BASELINE_UNREADABLE = (
        "BASELINE_UNREADABLE"  # verified without the accounts' products: the baseline is gone or invalid
    )
    REQUIRED_CHECK_MISSING = "REQUIRED_CHECK_MISSING"  # a linked item's points lack its required check


# The check each linked item must have (LDR-0052 §4.3): a request's DONE; an agent statement's by its type.
REQUIRED_CHECK: dict[str, CheckKind] = {
    "request": CheckKind.DONE,
    "FACT": CheckKind.TRUE,
    "ACTION": CheckKind.DONE,
    "COMMITMENT": CheckKind.KEPT,
    "ADVICE": CheckKind.RIGHT,
}


class ReviewReason(StrEnum):
    """Why the review changed a draft point (LDR-0052 §4.4)."""

    DUPLICATE = "DUPLICATE"
    PRESUPPOSES = "PRESUPPOSES"
    MIXED_KINDS = "MIXED_KINDS"
    NOT_ANSWERABLE = "NOT_ANSWERABLE"
    WRONG_SERVICE = "WRONG_SERVICE"
    VAGUE_QUERY = "VAGUE_QUERY"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    MISSING_CHECK = "MISSING_CHECK"


class VerificationFinding(Contract):
    """A deterministic correction. Carries ids, never text."""

    issue: VerificationIssue
    ref: str | None = None  # a point, claim, origin, section or service id
    claim_id: str | None = None  # the claim whose call it came from; None for the case-level call
    reason: ReviewReason | None = None  # the review's reason, for a REVIEW_* finding


class ContextPackRef(Contract):
    """The hash of what one call was shown (LDR-0052 §4.1): a claim's call, or the case's (None)."""

    claim_id: str | None = None
    sha256: str = Field(pattern=SHA256_PATTERN)


class VerificationSet(Contract):
    case_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    claim_set_hash: str = Field(pattern=SHA256_PATTERN)
    routing_ref: ArtifactRef
    program_id: str = "c05.verification"
    program_version: str = Field(min_length=1)
    evidence_services_version: str = Field(min_length=1)
    verticals_sha256: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )  # None: no claim was routed, so none read
    claims: tuple[ClaimVerification, ...]
    case_level_items: tuple[CaseLevelItem, ...] = ()
    points: tuple[VerificationPoint, ...] = ()
    findings: tuple[VerificationFinding, ...] = ()
    context_packs: tuple[ContextPackRef, ...] = ()  # verify-2: one per call

    @model_validator(mode="after")
    def _consistent(self) -> VerificationSet:
        claim_ids = [c.claim_id for c in self.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("one ClaimVerification per claim")
        point_ids = [p.point_id for p in self.points]
        if len(point_ids) != len(set(point_ids)):
            raise ValueError("point ids must be unique in the case")
        origins = [i.origin for i in self.case_level_items]
        if len(origins) != len(set(origins)):
            raise ValueError("a case-level item is listed once")

        verified = {c.claim_id: c for c in self.claims if c.outcome is ClaimVerificationOutcome.VERIFIED}
        for p in self.points:
            if p.scope is VerificationScope.CLAIM and p.claim_id not in verified:
                raise ValueError(f"{p.point_id}: its claim is not a VERIFIED claim of this set")
            if any(c not in verified for c in p.shared_with):
                raise ValueError(f"{p.point_id}: shared with a claim that is not VERIFIED")
        for claim_id, c in verified.items():
            own = sorted(p.point_id for p in self.points if claim_id in p.claim_ids)
            if sorted(c.point_ids) != own:
                raise ValueError(f"{claim_id}: point_ids do not match its points")
            shown = len(c.sections_shown)
            for p in self.points:
                if p.claim_id == claim_id and any(int(s[1:]) > shown for s in p.sections):
                    raise ValueError(f"{p.point_id}: cites a section its claim was not shown")
        if any(p.scope is VerificationScope.CASE for p in self.points) and not self.case_level_items:
            raise ValueError("case-level points need case-level items")
        return self

    def covers(self, claim_ids: set[str] | frozenset[str]) -> bool:
        """True when this set has exactly one entry for each claim of the claim set."""
        return {c.claim_id for c in self.claims} == set(claim_ids)

    def points_for(self, claim_id: str | None) -> tuple[VerificationPoint, ...]:
        """A claim's points (shared ones included), or the case-level points for ``None``."""
        if claim_id is None:
            return tuple(p for p in self.points if p.claim_id is None)
        return tuple(p for p in self.points if claim_id in p.claim_ids)


def service_problems(points: tuple[VerificationPoint, ...], registry: EvidenceServiceRegistry) -> list[str]:
    """Checks that need the pinned registry: every service is known, a search is given exactly
    when a DOCUMENT_SEARCH service is named, and each service can give the point's answer kind."""
    problems: list[str] = []
    for p in points:
        kinds = []
        for service_id in p.services:
            service = registry.get(service_id)
            if service is None:
                problems.append(f"{p.point_id}: unknown service {service_id}")
                continue
            kinds.append(service.kind)
            if p.answer_kind is not None and not service.can_answer(p.answer_kind):
                problems.append(f"{p.point_id}: {service_id} gives no {p.answer_kind} answers")
        searches = ServiceKind.DOCUMENT_SEARCH in kinds
        if searches and p.search is None:
            problems.append(f"{p.point_id}: a document search without a query")
        if not searches and p.search is not None:
            problems.append(f"{p.point_id}: a query without a document search")
    return problems


def _match_all(values: tuple[str, ...], pattern: str, label: str) -> None:
    compiled = re.compile(pattern)
    bad = [v for v in values if not compiled.match(v)]
    if bad:
        raise ValueError(f"not a {label} id: {bad}")
