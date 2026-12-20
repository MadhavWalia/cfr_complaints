"""Evidence requests (C05 writes them) and results (C07 returns them): one contract for every service.

ADR-05 and LDR-0047: C07 is one adapter per service behind these contracts. A request carries
the claim, the points the service should answer and the shared context; accounts appear only
as A1, A2… refs, resolved inside the service. See lld/components/c05-planner/contracts.md §4.
A record service's facts, and its reasons for having none, are in ``facts`` (LDR-0060).
"""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from ._base import SHA256_PATTERN, Contract
from .artifacts import ArtifactRef
from .baseline import ACCOUNT_REF_PATTERN
from .facts import DERIVED_REASONS, LOOKED, EvidenceFact, UnansweredPoint, UnansweredReason, check_facts
from .registry import SERVICE_ID_PATTERN, AnswerKind
from .understanding import TimeQuality
from .verification import POINT_ID_PATTERN, CheckKind, SearchSpec, VerificationScope, legacy_search

DOCUMENT_SERVICES = "documents."  # what the ids of the document searches start with
CASE_SUBJECT = "case"  # the request id's subject for the case-level check


def request_id_for(scope: VerificationScope, claim_id: str | None, service_id: str) -> str:
    """Stable across plan revisions: ``claim-c1-structured_data``, ``case-case-historical_calls``."""
    subject = claim_id if scope is VerificationScope.CLAIM else CASE_SUBJECT
    return f"{scope.value.lower()}-{subject}-{service_id}"


class RequestPoint(Contract):
    point_id: str = Field(pattern=POINT_ID_PATTERN)
    question: str = Field(min_length=1)
    proposition: str | None = None
    search: SearchSpec | None = None  # DOCUMENT_SEARCH only
    # verify-2 (LDR-0052): what settles the point, for the service and for C08
    check_kind: CheckKind | None = None
    answer_kind: AnswerKind | None = None
    expected_evidence: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _legacy(cls, data: Any) -> Any:
        return legacy_search(data)

    @property
    def search_query(self) -> str | None:
        return self.search.query if self.search else None


class EvidenceRequest(Contract):
    """What one service gets for one claim (or the case-level check). One per (scope, claim, service)."""

    request_id: str = Field(min_length=1)
    service_id: str = Field(pattern=SERVICE_ID_PATTERN)
    scope: VerificationScope
    claim_id: str | None = None
    points: tuple[RequestPoint, ...] = Field(min_length=1)
    # Shared context, the same for every service (LDR-0047 decision 1).
    statement: str | None = None  # the claim's neutral statement; CLAIM scope only
    event_window_start: date | None = None
    event_window_end: date | None = None
    time_quality: TimeQuality = TimeQuality.UNKNOWN
    case_received_date: date | None = None  # None when the case's received date is unknown
    account_refs: tuple[str, ...] = ()
    # Service-specific.
    lookback_months: int | None = Field(default=None, ge=1)  # HISTORICAL_CALLS: from settings

    @model_validator(mode="after")
    def _shape(self) -> EvidenceRequest:
        claim_scope = self.scope is VerificationScope.CLAIM
        if claim_scope != (self.claim_id is not None):
            raise ValueError("a CLAIM request names its claim; a CASE request names none")
        if claim_scope and self.statement is None:
            raise ValueError("a CLAIM request carries the claim's statement")
        if not claim_scope and (
            self.statement or self.event_window_start or self.event_window_end or self.account_refs
        ):
            raise ValueError("a CASE request carries no claim context")
        if self.request_id != request_id_for(self.scope, self.claim_id, self.service_id):
            raise ValueError(f"request id {self.request_id!r} does not match its scope, claim and service")
        ids = [p.point_id for p in self.points]
        if len(ids) != len(set(ids)):
            raise ValueError("a point is listed once per request")
        if self.event_window_start and self.event_window_end and self.event_window_start > self.event_window_end:
            raise ValueError("event window ends before it starts")
        if len(self.account_refs) != len(set(self.account_refs)):
            raise ValueError("account refs must be unique")
        if any(not re.match(ACCOUNT_REF_PATTERN, a) for a in self.account_refs):
            raise ValueError("accounts appear only as A1, A2… refs")
        return self

    @property
    def point_ids(self) -> tuple[str, ...]:
        return tuple(p.point_id for p in self.points)


class EvidencePassage(Contract):
    """One section a document search found for a point, with what it takes to cite it (C07 decision 1).

    Found, not judged: whether it settles the point is coverage's call (C08).
    """

    point_id: str = Field(pattern=POINT_ID_PATTERN)
    service_id: str = Field(pattern=SERVICE_ID_PATTERN)  # the store: documents.chc, documents.cfr_procedures
    snapshot: ArtifactRef  # the snapshot searched, as the release pins it
    document: str = Field(min_length=1)  # the procedure's or the article's title
    source_sha256: str = Field(pattern=SHA256_PATTERN)
    section_index: int = Field(ge=0)
    section: str
    part: int = Field(ge=1)
    url: str | None = None  # an article's
    page_start: int | None = Field(default=None, ge=1)  # a procedure's
    page_end: int | None = Field(default=None, ge=1)
    revised_on: date | None = None  # the procedure's latest revision or review; articles give none
    text: str  # redacted when the snapshot was made
    rank: int = Field(ge=1)  # 1 is the best of its point's; LightRAG gives no score

    @model_validator(mode="after")
    def _pages(self) -> EvidencePassage:
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("a passage gives both its first and last page, or neither")
        if self.page_start is not None and self.page_end < self.page_start:
            raise ValueError("a passage's pages end before they start")
        return self


class EvidenceResultStatus(StrEnum):
    ANSWERED = "ANSWERED"  # something was found for every point; C08 judges whether it settles them
    PARTIAL = "PARTIAL"  # some points unanswered
    NOT_FOUND = "NOT_FOUND"  # the service was asked and has nothing; `why_unanswered` says if it could look
    NOT_AVAILABLE = "NOT_AVAILABLE"  # the service isn't connected
    FAILED = "FAILED"  # e.g. a Griffin repository failed: "cannot tell", never "no"


class EvidenceResult(Contract):
    request_id: str = Field(min_length=1)
    service_id: str = Field(pattern=SERVICE_ID_PATTERN)
    service_version: str = Field(min_length=1)
    status: EvidenceResultStatus
    facts: tuple[EvidenceFact, ...] = ()  # a record service's
    passages: tuple[EvidencePassage, ...] = ()  # a document search's; a result has one or the other
    unanswered_point_ids: tuple[str, ...] = ()
    # Of the unanswered: the gateway blocked their search, so nothing found means "cannot tell".
    blocked_point_ids: tuple[str, ...] = ()
    # Why each of the unanswered is. A record service must say: having no record and not being able to look
    # are different answers. A document search need not: it looked, or was blocked.
    unanswered_reasons: tuple[UnansweredPoint, ...] = ()
    # The stored records a record service worked its facts out from, for audit. RESTRICTED: never shown.
    records_ref: ArtifactRef | None = None
    error_code: str | None = None  # FAILED only: a code, never a message

    @property
    def answered_point_ids(self) -> frozenset[str]:
        return frozenset(x.point_id for x in (*self.facts, *self.passages))

    def why_unanswered(self, point_id: str) -> UnansweredReason | None:
        """Why the point has no answer, or None if it has one. Every service's result can say, also one
        stored before reasons were kept."""
        if point_id in self.answered_point_ids:
            return None
        if self.status is EvidenceResultStatus.NOT_AVAILABLE:
            return UnansweredReason.NOT_CONNECTED
        if point_id in self.blocked_point_ids:
            return UnansweredReason.BLOCKED
        if self.status is EvidenceResultStatus.FAILED:
            return UnansweredReason.FAILED
        if point_id not in self.unanswered_point_ids:
            raise ValueError(f"{point_id} was not asked")
        stated = {u.point_id: u.reason for u in self.unanswered_reasons}
        return stated.get(point_id, UnansweredReason.NOTHING_FOUND)

    @property
    def unsearched_point_ids(self) -> tuple[str, ...]:
        """Of the points with a stated reason, those the service couldn't look for."""
        return tuple(u.point_id for u in self.unanswered_reasons if u.reason not in LOOKED)

    @model_validator(mode="after")
    def _reasons(self) -> EvidenceResult:
        if self.status in (EvidenceResultStatus.FAILED, EvidenceResultStatus.NOT_AVAILABLE):
            if self.unanswered_reasons:
                raise ValueError(f"{self.status} is the reason for all its points")
            return self
        if not self.unanswered_reasons and self.service_id.startswith(DOCUMENT_SERVICES):
            return self  # a search that isn't blocked did look
        if sorted(u.point_id for u in self.unanswered_reasons) != sorted(
            set(self.unanswered_point_ids) - set(self.blocked_point_ids)
        ):
            raise ValueError("every unanswered point has one reason, but for the blocked ones")
        reasons = {u.reason for u in self.unanswered_reasons}
        if reasons & DERIVED_REASONS:
            raise ValueError("a blocked, failed or unconnected service is told by the result itself")
        if UnansweredReason.NOTHING_FOUND in reasons and not self.service_id.startswith(DOCUMENT_SERVICES):
            raise ValueError("a record service shows an absence, or says it is NOT_PROVEN")
        return self

    @model_validator(mode="after")
    def _facts(self) -> EvidenceResult:
        check_facts(self.facts)
        return self

    @model_validator(mode="after")
    def _status_payload(self) -> EvidenceResult:
        found, unanswered = self.answered_point_ids, set(self.unanswered_point_ids)
        if self.facts and self.passages:
            raise ValueError("a result carries facts or passages, never both")
        if self.status is EvidenceResultStatus.ANSWERED and (unanswered or not found):
            raise ValueError("ANSWERED has something for every point and leaves none unanswered")
        if self.status is EvidenceResultStatus.PARTIAL and not (found and unanswered):
            raise ValueError("PARTIAL has some answered and some unanswered points")
        if self.status not in (EvidenceResultStatus.ANSWERED, EvidenceResultStatus.PARTIAL) and found:
            raise ValueError(f"{self.status} carries no facts or passages")
        if self.status is EvidenceResultStatus.NOT_FOUND and not unanswered:
            raise ValueError("NOT_FOUND names the points it found nothing for")
        if found & unanswered:
            raise ValueError("a point with facts or passages is not unanswered")
        for ids, what in ((self.unanswered_point_ids, "an unanswered"), (self.blocked_point_ids, "a blocked")):
            if len(ids) != len(set(ids)):
                raise ValueError(f"{what} point is listed once")
        if not set(self.blocked_point_ids) <= unanswered:
            raise ValueError("a blocked point is one of the unanswered")
        if self.status is EvidenceResultStatus.NOT_FOUND and set(self.blocked_point_ids) == unanswered:
            raise ValueError("every search was blocked: that is FAILED, not NOT_FOUND")
        if (self.status is EvidenceResultStatus.FAILED) != (self.error_code is not None):
            raise ValueError("a FAILED result, and only that, has an error code")
        if any(p.service_id != self.service_id for p in self.passages):
            raise ValueError("a result's passages come from its own service")
        ranks = [(p.point_id, p.rank) for p in self.passages]
        if len(ranks) != len(set(ranks)):
            raise ValueError("a point's passages each have their own rank")
        return self

    def fits(self, request: EvidenceRequest) -> bool:
        """True when this result answers ``request``: it mentions only its points and, unless the
        service gave nothing at all (FAILED, NOT_AVAILABLE), every one of them. A fact about an account
        the request didn't name says so."""
        mentioned = self.answered_point_ids | set(self.unanswered_point_ids)
        asked = set(request.point_ids)
        silent = self.status in (EvidenceResultStatus.FAILED, EvidenceResultStatus.NOT_AVAILABLE)
        return (
            self.request_id == request.request_id
            and self.service_id == request.service_id
            and (mentioned <= asked if silent else mentioned == asked)
            and all(
                f.outside_request == (bool(request.account_refs) and f.account_ref not in request.account_refs)
                for f in self.facts
                if f.account_ref is not None
            )
        )


class EvidenceIndexEntry(Contract):
    """One retrieval node's outcome, and where its ``EvidenceResult`` is."""

    node_id: str = Field(min_length=1)
    service_id: str = Field(pattern=SERVICE_ID_PATTERN)
    claim_id: str | None = None  # None: the case-level check
    status: EvidenceResultStatus
    result_ref: ArtifactRef
    blocked_point_ids: tuple[str, ...] = ()  # the result's: what it found nothing for may still exist
    unsearched_point_ids: tuple[str, ...] = ()  # the result's: C08 decides what they mean for the case


class EvidenceIndex(Contract):
    """Every retrieval node of a plan revision and its result (LDR-0053 decision 7): what C08 reads."""

    run_id: str = Field(min_length=1)
    plan_ref: ArtifactRef
    plan_revision: int = Field(ge=0)
    entries: tuple[EvidenceIndexEntry, ...] = ()

    @model_validator(mode="after")
    def _one_entry_per_node(self) -> EvidenceIndex:
        ids = [e.node_id for e in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("a node has one entry")
        return self

    @property
    def needs_review(self) -> bool:
        """A retrieval failed or a search was blocked, so the case can't be decided on the evidence
        alone (LDR-0053 decision 6)."""
        return any(e.status is EvidenceResultStatus.FAILED or e.blocked_point_ids for e in self.entries)
