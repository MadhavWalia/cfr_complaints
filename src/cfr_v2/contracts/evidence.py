"""Evidence requests (C05 writes them) and results (C07 returns them): one contract for every service.

ADR-05 and LDR-0047: C07 is one adapter per service behind these contracts. A request carries
the claim, the points the service should answer and the shared context; accounts appear only
as A1, A2… refs, resolved inside the service. See lld/components/c05-planner/contracts.md §4.
"""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import AwareDatetime, Field, JsonValue, model_validator

from ._base import Contract
from .baseline import ACCOUNT_REF_PATTERN
from .registry import SERVICE_ID_PATTERN, AnswerKind
from .understanding import TemporalQuality, TimeQuality
from .verification import POINT_ID_PATTERN, CheckKind, SearchSpec, VerificationScope, legacy_search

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


class EvidenceFact(Contract):
    """One fact a service found. No identifiers: accounts as A1, documents as D1."""

    point_id: str = Field(pattern=POINT_ID_PATTERN)
    name: str = Field(min_length=1)  # "charge_reversed", "letter_delivery_status"
    value: JsonValue
    source: str = Field(min_length=1)  # a table, store or repository name, or a label
    observed_at: AwareDatetime
    temporal_quality: TemporalQuality


class EvidenceResultStatus(StrEnum):
    ANSWERED = "ANSWERED"
    PARTIAL = "PARTIAL"  # some points unanswered
    NOT_AVAILABLE = "NOT_AVAILABLE"  # the service isn't connected
    FAILED = "FAILED"  # e.g. a Griffin repository failed: "cannot tell", never "no"


class EvidenceResult(Contract):
    request_id: str = Field(min_length=1)
    service_id: str = Field(pattern=SERVICE_ID_PATTERN)
    service_version: str = Field(min_length=1)
    status: EvidenceResultStatus
    facts: tuple[EvidenceFact, ...] = ()
    unanswered_point_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _status_payload(self) -> EvidenceResult:
        if self.status in (EvidenceResultStatus.NOT_AVAILABLE, EvidenceResultStatus.FAILED) and self.facts:
            raise ValueError(f"{self.status} carries no facts")
        if self.status is EvidenceResultStatus.ANSWERED and self.unanswered_point_ids:
            raise ValueError("ANSWERED leaves no point unanswered")
        if self.status is EvidenceResultStatus.PARTIAL and not (self.facts and self.unanswered_point_ids):
            raise ValueError("PARTIAL has some facts and some unanswered points")
        if {f.point_id for f in self.facts} & set(self.unanswered_point_ids):
            raise ValueError("a point with facts is not unanswered")
        return self

    def fits(self, request: EvidenceRequest) -> bool:
        """True when this result answers ``request`` and mentions only its points."""
        mentioned = {f.point_id for f in self.facts} | set(self.unanswered_point_ids)
        return (
            self.request_id == request.request_id
            and self.service_id == request.service_id
            and mentioned <= set(request.point_ids)
        )
