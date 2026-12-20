"""C08 output: for each verification point, whether we have an answer and where it is (LDR-0062).

Never whether American Express made an error: that is C09's. Records are judged by rules in code,
guidance by a model whose quotes code has checked. A claim with an essential point open goes on as
LIMITED, and says which points. See lld/components/c08-coverage/README.md.
"""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum

from pydantic import Field, model_validator

from ._base import SHA256_PATTERN, Contract
from .artifacts import ArtifactRef
from .evidence import DOCUMENT_SERVICES, EvidencePassage
from .facts import FACT_ID_PATTERN, PARTIAL_DATA, UnansweredReason
from .registry import SERVICE_ID_PATTERN
from .verification import POINT_ID_PATTERN, PointPriority, SearchSpec

QUOTES_MAX = 3  # for one point


class PointOutcome(StrEnum):
    ANSWERED = "ANSWERED"  # a proven absence answers too
    PARTIAL = "PARTIAL"
    NOT_FOUND = "NOT_FOUND"  # guidance only: we searched it and nothing there answers. Never "it was wrong"
    UNAVAILABLE = "UNAVAILABLE"  # we couldn't find out, and the reason says why. Never "it didn't happen"


class CoverageReason(StrEnum):
    """Why an answer falls short, where the evidence itself can't say (the rest are ``UnansweredReason``)."""

    NOT_VERIFIED = "NOT_VERIFIED"  # the model gave an answer, and no quote that is really in the section
    NO_DUE_DATE = "NO_DUE_DATE"  # no record that a promise was kept, and no date it was due by
    NOT_DUE_YET = "NOT_DUE_YET"  # it was due after the last day searched
    SEARCHED_LATER = "SEARCHED_LATER"  # the days searched begin after it was due


NOT_DECIDABLE = frozenset({CoverageReason.NO_DUE_DATE, CoverageReason.NOT_DUE_YET, CoverageReason.SEARCHED_LATER})


# What a guidance store may say for "nothing there answers" to hold: it was searched, or we don't have it yet.
SEARCHED = frozenset({None, UnansweredReason.NOTHING_FOUND, UnansweredReason.NOT_CONNECTED})
REASONS: dict[PointOutcome, frozenset[UnansweredReason | CoverageReason | None]] = {
    PointOutcome.ANSWERED: frozenset({None}),
    PointOutcome.PARTIAL: PARTIAL_DATA | NOT_DECIDABLE | {None},  # None: guidance, which says what is missing
    PointOutcome.NOT_FOUND: frozenset({None, UnansweredReason.NOTHING_FOUND}),  # None: sections were read
    PointOutcome.UNAVAILABLE: frozenset({*UnansweredReason, CoverageReason.NOT_VERIFIED})
    - {UnansweredReason.NOTHING_FOUND},
}


def _check_reason(outcome: PointOutcome, reason: UnansweredReason | CoverageReason | None, missing: str | None) -> None:
    if reason not in REASONS[outcome]:
        raise ValueError(f"{outcome} can't have the reason {reason}")
    if outcome is PointOutcome.PARTIAL and (reason is None) != (missing is not None):
        raise ValueError("a partial answer says what is missing: guidance in words, records by a reason")
    if outcome is PointOutcome.ANSWERED and missing is not None:
        raise ValueError("nothing is missing from a full answer")
    if missing is not None and not missing.strip():
        raise ValueError("what is missing is never empty")


class GuidanceTiming(StrEnum):
    """The guidance's effective date against the event's. We search the latest, so it may be newer (HD-31)."""

    IN_FORCE = "IN_FORCE"
    NEWER_THAN_EVENT = "NEWER_THAN_EVENT"  # a warning: the rule may have been different then
    UNKNOWN = "UNKNOWN"  # the document, or the claim, gives no date


class FactRef(Contract):
    node_id: str = Field(min_length=1)  # the retrieval whose result has the fact: its ids are only its own
    fact_id: str = Field(pattern=FACT_ID_PATTERN)


class SectionRef(Contract):
    """One section as it was searched. The same section found twice has the same reference."""

    service_id: str = Field(pattern=SERVICE_ID_PATTERN)
    source_sha256: str = Field(pattern=SHA256_PATTERN)
    section_index: int = Field(ge=0)
    part: int = Field(ge=1)

    @classmethod
    def of(cls, passage: EvidencePassage) -> SectionRef:
        return cls(
            service_id=passage.service_id,
            source_sha256=passage.source_sha256,
            section_index=passage.section_index,
            part=passage.part,
        )


class Quote(Contract):
    """Words of a section that answer a point. Code found them there before this was made."""

    section: SectionRef
    text: str
    timing: GuidanceTiming = GuidanceTiming.UNKNOWN

    @model_validator(mode="after")
    def _says_something(self) -> Quote:
        if not self.text.strip():
            raise ValueError("a blank quote shows nothing")
        return self


class PointSource(Contract):
    """What one retrieval gave for the point: something, or the reason it gave nothing."""

    node_id: str = Field(min_length=1)
    service_id: str = Field(pattern=SERVICE_ID_PATTERN)
    reason: UnansweredReason | None = None
    second_search: bool = False  # the follow-up for what the first search didn't answer

    @property
    def is_guidance(self) -> bool:
        return self.service_id.startswith(DOCUMENT_SERVICES)


class PointCoverage(Contract):
    """One point's outcome, over everything that was asked about it."""

    point_id: str = Field(pattern=POINT_ID_PATTERN)
    priority: PointPriority
    outcome: PointOutcome
    reason: UnansweredReason | CoverageReason | None = None
    sources: tuple[PointSource, ...] = Field(min_length=1)
    facts: tuple[FactRef, ...] = ()
    searched_through: date | None = None  # an absence holds up to this day, and no later
    quotes: tuple[Quote, ...] = Field(default=(), max_length=QUOTES_MAX)
    applies_when: tuple[str, ...] = ()  # conditions the guidance sets: a product, a market, an amount
    missing: str | None = Field(default=None, min_length=1)  # what the guidance doesn't answer
    sources_disagree: bool = False  # two facts, or two sections, that can't both hold: C11 settles it
    follow_up: SearchSpec | None = None  # a better search for what is missing, as the model suggests it

    @property
    def is_open(self) -> bool:
        return self.outcome is not PointOutcome.ANSWERED

    @property
    def searched_again(self) -> bool:
        return any(s.second_search for s in self.sources)

    @model_validator(mode="after")
    def _evidence_fits_outcome(self) -> PointCoverage:
        has_evidence = bool(self.facts or self.quotes)
        if has_evidence != (self.outcome in (PointOutcome.ANSWERED, PointOutcome.PARTIAL)):
            raise ValueError("an answer, whole or partial, cites a fact or a quote; nothing else does")
        if has_evidence and all(s.reason is not None for s in self.sources):
            raise ValueError("an answer comes from a source that gave something")
        return self

    @model_validator(mode="after")
    def _outcome_fits_sources(self) -> PointCoverage:
        _check_reason(self.outcome, self.reason, self.missing)
        given = {s.reason for s in self.sources}
        sections_read = any(s.is_guidance and s.reason is None for s in self.sources)
        if self.outcome is PointOutcome.PARTIAL and self.reason is not None and not self.facts:
            raise ValueError("only a fact is partial for such a reason")
        if self.outcome is PointOutcome.NOT_FOUND:
            if not all(s.is_guidance for s in self.sources):
                raise ValueError("a record that isn't shown is UNAVAILABLE: only guidance is NOT_FOUND")
            first = {s.reason for s in self.sources if not s.second_search}  # a failed second search changes nothing
            if not first <= SEARCHED or first == {UnansweredReason.NOT_CONNECTED}:
                raise ValueError("a guidance store that wasn't fully searched may have the answer: UNAVAILABLE")
            if (self.reason is None) != sections_read:
                raise ValueError("NOTHING_FOUND says no section came back; without it, sections were read")
        if self.outcome is PointOutcome.UNAVAILABLE and self.reason not in given:
            # Sections came back, but no quote held up, or the content filter stopped their reading
            about_reading = self.reason in (CoverageReason.NOT_VERIFIED, UnansweredReason.BLOCKED)
            if not (about_reading and sections_read):
                raise ValueError("the reason is one that a source gave, or about reading the sections")
        return self

    @model_validator(mode="after")
    def _parts_belong(self) -> PointCoverage:
        nodes = [s.node_id for s in self.sources]
        if len(nodes) != len(set(nodes)):
            raise ValueError("a retrieval is listed once")
        gave = {s.node_id: s for s in self.sources if s.reason is None}
        if any(f.node_id not in gave or gave[f.node_id].is_guidance for f in self.facts):
            raise ValueError("a fact comes from a record service that gave something")
        read = {s.service_id for s in gave.values() if s.is_guidance}
        if any(q.section.service_id not in read for q in self.quotes):
            raise ValueError("a quote comes from a guidance store that gave something")
        for cited in (self.facts, self.quotes):
            if len(cited) != len(set(cited)):
                raise ValueError("a fact or a quote is cited once")
        if self.searched_through is not None and not self.facts:
            raise ValueError("only an absence, which is a fact, has a last day searched")
        if self.applies_when and not self.quotes:
            raise ValueError("conditions come from guidance that is quoted")
        if any(not c.strip() for c in self.applies_when):
            raise ValueError("a condition is never empty")
        if self.follow_up is not None and (
            self.outcome not in (PointOutcome.PARTIAL, PointOutcome.NOT_FOUND)
            or not any(s.is_guidance for s in self.sources)
        ):
            raise ValueError("a second search is for guidance that fell short")
        return self


class CoverageResult(Contract):
    """One claim's own points, or (``claim_id`` None) the case-level ones. A point shared with other claims
    is judged once, with the claim that owns it."""

    run_id: str = Field(min_length=1)
    claim_id: str | None = None
    plan_revision: int = Field(ge=0)  # 1 once second searches were read
    program_version: str = Field(min_length=1)
    points: tuple[PointCoverage, ...] = ()

    @model_validator(mode="after")
    def _points_once(self) -> CoverageResult:
        ids = [p.point_id for p in self.points]
        if len(ids) != len(set(ids)):
            raise ValueError("a point has one outcome")
        if self.plan_revision == 0 and any(p.searched_again for p in self.points):
            raise ValueError("a second search belongs to a later plan revision")
        return self


class Readiness(StrEnum):
    READY = "READY"  # every essential (CORE) point is answered
    LIMITED = "LIMITED"  # some aren't, or none was asked: C09 says "can't tell" on those
    NOT_ASSESSED = "NOT_ASSESSED"  # the claim has no vertical


class OpenPoint(Contract):
    """An essential point without a full answer, for the person who takes the case."""

    point_id: str = Field(pattern=POINT_ID_PATTERN)
    outcome: PointOutcome
    reason: UnansweredReason | CoverageReason | None = None
    missing: str | None = None  # as the point's

    @model_validator(mode="after")
    def _is_open(self) -> OpenPoint:
        if self.outcome is PointOutcome.ANSWERED:
            raise ValueError("an answered point isn't open")
        _check_reason(self.outcome, self.reason, self.missing)
        return self


class ClaimCoverage(Contract):
    """How ready a claim is, over every point that serves it, shared ones included. ``claim_id`` None: the
    case-level check."""

    claim_id: str | None = None
    readiness: Readiness
    core_point_ids: tuple[str, ...] = ()
    open_points: tuple[OpenPoint, ...] = ()
    result_ref: ArtifactRef | None = None  # its CoverageResult; None when it has no points of its own

    @model_validator(mode="after")
    def _readiness_follows(self) -> ClaimCoverage:
        core, open_ids = self.core_point_ids, [p.point_id for p in self.open_points]
        if len(core) != len(set(core)) or len(open_ids) != len(set(open_ids)):
            raise ValueError("a point is listed once")
        if not set(open_ids) <= set(core):
            raise ValueError("only essential points are listed as open")
        if self.readiness is Readiness.NOT_ASSESSED:
            if self.claim_id is None or core or self.result_ref:
                raise ValueError("only a claim is NOT_ASSESSED, and it has no points")
        elif (self.readiness is Readiness.READY) != (bool(core) and not open_ids):
            raise ValueError("READY has essential points, all answered; anything less is LIMITED")
        return self


class ReviewCause(StrEnum):
    """Why a person has to look at the case."""

    LIMITED = "LIMITED"
    NOT_ASSESSED = "NOT_ASSESSED"
    RETRIEVAL_FAILED = "RETRIEVAL_FAILED"
    SEARCH_BLOCKED = "SEARCH_BLOCKED"
    NOT_VERIFIED = "NOT_VERIFIED"


# The causes an open point's own reason gives, besides its claim being LIMITED.
COVERAGE_CAUSES: dict[UnansweredReason | CoverageReason, ReviewCause] = {
    UnansweredReason.FAILED: ReviewCause.RETRIEVAL_FAILED,
    UnansweredReason.BLOCKED: ReviewCause.SEARCH_BLOCKED,
    CoverageReason.NOT_VERIFIED: ReviewCause.NOT_VERIFIED,
}


class ReviewFlag(Contract):
    cause: ReviewCause
    claim_id: str | None = None  # None: the case-level check
    point_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _points(self) -> ReviewFlag:
        if len(self.point_ids) != len(set(self.point_ids)):
            raise ValueError("a point is listed once")
        if any(not re.match(POINT_ID_PATTERN, p) for p in self.point_ids):
            raise ValueError("a flag names points by their ids")
        if self.cause is ReviewCause.NOT_ASSESSED and self.point_ids:
            raise ValueError("a claim that wasn't assessed has no points")
        if self.cause in COVERAGE_CAUSES.values() and not self.point_ids:
            raise ValueError("such a flag names its points")
        return self


class CoverageReport(Contract):
    """The run's coverage: what C09 starts from."""

    run_id: str = Field(min_length=1)
    index_ref: ArtifactRef  # the EvidenceIndex it was judged on
    plan_revision: int = Field(ge=0)
    claims: tuple[ClaimCoverage, ...] = ()
    review: tuple[ReviewFlag, ...] = ()

    @property
    def needs_review(self) -> bool:
        return bool(self.review)

    @model_validator(mode="after")
    def _consistent(self) -> CoverageReport:
        ids = [c.claim_id for c in self.claims]
        if len(ids) != len(set(ids)):
            raise ValueError("a claim is listed once")
        flags = [(f.cause, f.claim_id) for f in self.review]
        if len(flags) != len(set(flags)):
            raise ValueError("a cause is given once per claim")
        if any(f.claim_id not in ids for f in self.review):
            raise ValueError("a flag is about a claim of this report")
        flagged = {(f.cause, f.claim_id): f.point_ids for f in self.review}
        for c in self.claims:
            limited, unassessed = (
                flagged.get((cause, c.claim_id)) for cause in (ReviewCause.LIMITED, ReviewCause.NOT_ASSESSED)
            )
            if (unassessed is not None) != (c.readiness is Readiness.NOT_ASSESSED):
                raise ValueError("a claim is flagged NOT_ASSESSED exactly when it is")
            if (limited is not None) != (c.readiness is Readiness.LIMITED):
                raise ValueError("a claim is flagged LIMITED exactly when it is")
            if limited is not None and set(limited) != {p.point_id for p in c.open_points}:
                raise ValueError("a LIMITED flag names the claim's open points")
            for p in c.open_points:
                if (cause := COVERAGE_CAUSES.get(p.reason)) and p.point_id not in flagged.get((cause, c.claim_id), ()):
                    raise ValueError(f"an open point that is {p.reason} is flagged {cause}")
        return self
