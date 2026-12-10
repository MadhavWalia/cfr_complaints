"""C05 ``c05.verification`` output: what to check for each claim, and where the evidence should come from.

LDR-0046 moved verification points here from C02 Pass 2. A routed claim gets points written
against its vertical and the procedure sections routing saw. Requests and agent statements
linked to no claim, or only to claims with no vertical, go to one case-level conduct and
commitments check. See lld/components/c05-planner/contracts.md §3.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import Field, model_validator

from ._base import SHA256_PATTERN, Contract
from .artifacts import ArtifactRef
from .registry import SERVICE_ID_PATTERN, EvidenceServiceRegistry, ServiceKind
from .routing import ClaimRoutingOutcome, ProcedureCitation
from .understanding import SOURCE_ORIGIN_PATTERN

POINT_ID_PATTERN = r"^v[1-9][0-9]*$"
POINT_ORIGIN_PATTERN = r"^[ars][1-9][0-9]*$"  # an allegation (a1), a request (r1) or an agent statement (s1)
SECTION_ID_PATTERN = r"^p[1-9][0-9]*$"  # a section shown to the model, numbered in the order shown


class VerificationScope(StrEnum):
    CLAIM = "CLAIM"  # part of a vertical's review of one claim
    CASE = "CASE"  # the case-level conduct and commitments check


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
    search_query: str | None = None  # for DOCUMENT_SEARCH services
    sections: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _shape(self) -> VerificationPoint:
        if (self.scope is VerificationScope.CLAIM) != (self.claim_id is not None):
            raise ValueError("a CLAIM point names its claim; a CASE point names none")
        if self.scope is VerificationScope.CASE and self.sections:
            raise ValueError("the case-level check is shown no procedure sections")
        for values, pattern, label in (
            (self.services, SERVICE_ID_PATTERN, "service"),
            (self.origins, POINT_ORIGIN_PATTERN, "origin"),
            (self.sections, SECTION_ID_PATTERN, "section"),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate {label} on {self.point_id}")
            _match_all(values, pattern, label)
        if self.search_query is not None and not self.search_query.strip():
            raise ValueError("an empty search query is no query")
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


class VerificationFinding(Contract):
    """A deterministic correction. Carries ids, never text."""

    issue: VerificationIssue
    ref: str | None = None  # a point, claim, origin, section or service id
    claim_id: str | None = None  # the claim whose call it came from; None for the case-level call


class VerificationSet(Contract):
    case_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    claim_set_hash: str = Field(pattern=SHA256_PATTERN)
    routing_ref: ArtifactRef
    program_id: str = "c05.verification"
    program_version: str = Field(min_length=1)
    evidence_services_version: str = Field(min_length=1)
    verticals_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)  # None: no claim was routed, so none read
    claims: tuple[ClaimVerification, ...]
    case_level_items: tuple[CaseLevelItem, ...] = ()
    points: tuple[VerificationPoint, ...] = ()
    findings: tuple[VerificationFinding, ...] = ()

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
        for claim_id, c in verified.items():
            own = sorted(p.point_id for p in self.points if p.claim_id == claim_id)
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
        """A claim's points, or the case-level points for ``None``."""
        return tuple(p for p in self.points if p.claim_id == claim_id)


def service_problems(points: tuple[VerificationPoint, ...], registry: EvidenceServiceRegistry) -> list[str]:
    """Checks that need the pinned registry: every service is known, and a query is given
    exactly when a DOCUMENT_SEARCH service is named."""
    problems: list[str] = []
    for p in points:
        kinds = []
        for service_id in p.services:
            service = registry.get(service_id)
            if service is None:
                problems.append(f"{p.point_id}: unknown service {service_id}")
            else:
                kinds.append(service.kind)
        searches = ServiceKind.DOCUMENT_SEARCH in kinds
        if searches and p.search_query is None:
            problems.append(f"{p.point_id}: a document search without a query")
        if not searches and p.search_query is not None:
            problems.append(f"{p.point_id}: a query without a document search")
    return problems


def _match_all(values: tuple[str, ...], pattern: str, label: str) -> None:
    compiled = re.compile(pattern)
    bad = [v for v in values if not compiled.match(v)]
    if bad:
        raise ValueError(f"not a {label} id: {bad}")
