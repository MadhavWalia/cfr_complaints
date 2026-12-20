"""What a record service says about a verification point: a fact, or why there is none (LDR-0060).

One set of rules for every service that looks up records: the Structured Data Agent, Correspondence,
Historical Calls. C08 judges claims on these, so "it isn't recorded" must be shown, never assumed. What a
contract can check is checked here; the rest is each service's, from what its sources' owners confirm.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime
from enum import StrEnum
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, Field, StrictBool, StrictInt, StrictStr, model_validator

from ._base import Contract
from .baseline import ACCOUNT_REF_PATTERN
from .understanding import TemporalQuality
from .verification import POINT_ID_PATTERN

FACT_ID_PATTERN = r"^f[1-9][0-9]*$"
CHECK_ID_PATTERN = r"^[a-z][a-z0-9_]*$"
EVENTS_MAX = 20  # listed for one point; a summary gives the count of them all
_CURRENCY = re.compile(r"[A-Z]{3}")
_AMOUNT = re.compile(r"-?\d+(\.\d+)?")


class UnansweredReason(StrEnum):
    """Why a point has no answer. None of them means "it didn't happen": only an absent fact can."""

    NOTHING_FOUND = "NOTHING_FOUND"  # a document search looked, and found nothing
    NOT_PROVEN = "NOT_PROVEN"  # no record matched, but the source can't show there was none
    NOT_KEPT = "NOT_KEPT"  # the source doesn't keep that kind of record
    # It couldn't be asked.
    NO_KEY = "NO_KEY"  # the case has no key for that data, such as a card number
    NO_THEME = "NO_THEME"  # no data the service has would settle the point
    NO_CHECK = "NO_CHECK"  # it has the data, but no check for such a question
    NO_DATES = "NO_DATES"  # the question needs a date the claim doesn't give
    NOT_APPROVED = "NOT_APPROVED"  # the data may not be used for this
    # The source can't see that far back.
    NO_HISTORY = "NO_HISTORY"
    OUTSIDE_WINDOW = "OUTSIDE_WINDOW"
    # It was asked, but not all the data was there.
    DATA_NOT_LOADED = "DATA_NOT_LOADED"
    TRUNCATED = "TRUNCATED"  # more records than the limit
    AMBIGUOUS = "AMBIGUOUS"  # several records fit, and nothing tells them apart
    # Read off a result's status and its blocked points; a service never states them.
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    NOT_CONNECTED = "NOT_CONNECTED"


DERIVED_REASONS = frozenset({UnansweredReason.BLOCKED, UnansweredReason.FAILED, UnansweredReason.NOT_CONNECTED})
LOOKED = frozenset({UnansweredReason.NOTHING_FOUND, UnansweredReason.NOT_PROVEN})
PARTIAL_DATA = frozenset({UnansweredReason.DATA_NOT_LOADED, UnansweredReason.TRUNCATED})
# The reasons that say a source or a check is missing: they name the kind of record it would need (LDR-0061).
MISSING_SOURCE = frozenset({UnansweredReason.NO_THEME, UnansweredReason.NOT_KEPT, UnansweredReason.NO_CHECK})


class RecordKind(StrEnum):
    """Kinds of record a point can need. Grown as ``OTHER`` entries are sorted (LDR-0061)."""

    AUTHORIZATIONS = "AUTHORIZATIONS"
    TRANSACTIONS = "TRANSACTIONS"
    PAYMENTS = "PAYMENTS"
    RETURNED_PAYMENTS = "RETURNED_PAYMENTS"
    PAYMENT_HOLDS = "PAYMENT_HOLDS"
    DISPUTES = "DISPUTES"
    LIMIT_HISTORY = "LIMIT_HISTORY"
    ACCOUNT_STATUS_HISTORY = "ACCOUNT_STATUS_HISTORY"
    APPLICATIONS = "APPLICATIONS"
    CREDIT_DECISIONS = "CREDIT_DECISIONS"
    LINE_INCREASE_OFFERS = "LINE_INCREASE_OFFERS"
    RELIEF_PROGRAM = "RELIEF_PROGRAM"
    RISK_CASE_EVENTS = "RISK_CASE_EVENTS"
    FRAUD_CASES = "FRAUD_CASES"
    IDENTITY_CHECKS = "IDENTITY_CHECKS"  # one-time codes, instant card numbers
    BUREAU_REPORTING = "BUREAU_REPORTING"  # what was reported to a bureau, and corrected
    REWARDS_AND_BENEFITS = "REWARDS_AND_BENEFITS"
    LETTERS_AND_EMAILS = "LETTERS_AND_EMAILS"
    TEXTS_AND_APP_MESSAGES = "TEXTS_AND_APP_MESSAGES"
    MESSAGE_DELIVERY = "MESSAGE_DELIVERY"  # whether what was sent arrived
    DOCUMENTS_RECEIVED = "DOCUMENTS_RECEIVED"
    PORTAL_AND_APP_ACTIVITY = "PORTAL_AND_APP_ACTIVITY"  # logins, uploads and their errors
    CUSTOMER_CALLS = "CUSTOMER_CALLS"
    AGENT_ACTIONS = "AGENT_ACTIONS"  # what an agent did in a servicing system
    OTHER = "OTHER"


class NeededRecord(Contract):
    """The kind of record that would have settled a point. Never about a customer: no names or numbers."""

    kind: RecordKind
    description: str | None = Field(default=None, min_length=1, max_length=80, pattern=r"^[^\d@]*$")  # OTHER only

    @model_validator(mode="after")
    def _described(self) -> NeededRecord:
        if (self.kind is RecordKind.OTHER) != (self.description is not None and bool(self.description.strip())):
            raise ValueError("OTHER, and only that, says what kind of record it is")
        return self


class UnansweredPoint(Contract):
    point_id: str = Field(pattern=POINT_ID_PATTERN)
    reason: UnansweredReason
    needed: NeededRecord | None = None

    @model_validator(mode="after")
    def _names_what_is_missing(self) -> UnansweredPoint:
        if (self.reason in MISSING_SOURCE) != (self.needed is not None):
            raise ValueError("a missing source or check, and only that, names the kind of record needed")
        return self


class SearchCondition(StrEnum):
    """What a source must be known to do before "nothing matched" means "there was none" (LDR-0060 §2)."""

    KEEPS_EVERY_EVENT = "KEEPS_EVERY_EVENT"  # every event of the kind is recorded there
    KEEPS_HISTORY = "KEEPS_HISTORY"  # for the whole window: nothing purged, or still in an older system
    KEY_IS_RELIABLE = "KEY_IS_RELIABLE"  # its records can be found by the key used
    KEY_WORKS = "KEY_WORKS"  # it holds something for this key, or holding nothing is normal there
    FILTERS_MATCH = "FILTERS_MATCH"  # what was filtered on is written as the source writes it


class Searched(Contract):
    """Where a record service looked. ``end`` is never after the last day whose data was complete, so a
    promise due later is not yet broken."""

    start: date
    end: date
    complete_through: date  # the last day whose data was all there
    time_zone: str  # the source's, as "America/Phoenix": every day here is one of its days
    records_seen: int = Field(ge=0)  # the key's records in the window, before the check's own filters
    confirmed: tuple[SearchCondition, ...] = ()  # what is known of the source and this search; the rest is not

    @model_validator(mode="after")
    def _ordered(self) -> Searched:
        if self.end < self.start:
            raise ValueError("a search ends before it starts")
        if self.end > self.complete_through:
            raise ValueError("a search ends on the last complete day at the latest")
        if len(self.confirmed) != len(set(self.confirmed)):
            raise ValueError("a condition is confirmed once")
        try:
            ZoneInfo(self.time_zone)
        except (KeyError, ValueError, OSError):
            raise ValueError("a search names its source's time zone") from None
        return self

    @property
    def can_prove_absence(self) -> bool:
        return set(self.confirmed) == set(SearchCondition)

    def day_of(self, moment: datetime) -> date:
        return moment.astimezone(ZoneInfo(self.time_zone)).date()

    def holds(self, day: date) -> bool:
        return self.start <= day <= self.end


class Value(Contract):
    """A value as the source has it, exactly: no floats, and an amount of money as decimal text with its
    currency (``"49.90"``, ``USD``)."""

    value: StrictStr | StrictInt | StrictBool
    unit: str | None = Field(default=None, min_length=1)  # a currency, "days"

    @model_validator(mode="after")
    def _exact(self) -> Value:
        if isinstance(self.value, str) and not self.value.strip():
            raise ValueError("a value is never empty: a blank that means something is written out, as NOT_SET")
        money = self.unit is not None and _CURRENCY.fullmatch(self.unit)
        if money and not (isinstance(self.value, str) and _AMOUNT.fullmatch(self.value)):
            raise ValueError("an amount of money is decimal text")
        return self


class ComparedValue(Value):
    """One side of a fact that compares records, such as an approved amount and the one applied."""

    source: str = Field(min_length=1)  # as a fact's
    as_of: date | None = None


class EventSummary(Contract):
    """Every event a check matched; the fact's value is their number. The listed ones are facts of their own."""

    listed: int = Field(ge=0, le=EVENTS_MAX)
    first_on: date
    last_on: date
    total: Value | None = None

    @model_validator(mode="after")
    def _ordered(self) -> EventSummary:
        if self.last_on < self.first_on:
            raise ValueError("the last event is before the first")
        return self


class EvidenceFact(Contract):
    """One fact a service found, or (``absent``) showed to be missing. No identifiers: accounts as A1,
    documents as D1.

    The name says exactly what the record proves: a letter that was created may not have been sent. "No" is
    never a value: ``False``, or a count of 0, would say something didn't happen without showing it.
    """

    fact_id: str = Field(pattern=FACT_ID_PATTERN)  # within its result: what later stages cite
    point_id: str = Field(pattern=POINT_ID_PATTERN)
    name: str = Field(min_length=1)  # "charge_reversed", "letter_created"
    value: Value | None = None  # None when absent, and only then
    source: str = Field(min_length=1)  # a data theme or repository, or a label: never a table's name
    observed_at: AwareDatetime  # when it was read
    temporal_quality: TemporalQuality
    account_ref: str | None = Field(default=None, pattern=ACCOUNT_REF_PATTERN)
    outside_request: bool = False  # about another account of the same customer, which the request didn't name
    check: str | None = Field(default=None, pattern=CHECK_ID_PATTERN)  # how it was worked out
    occurred_at: AwareDatetime | None = None  # when it happened,
    occurred_on: date | None = None  # or the day, when the source has no time
    recorded_on: date | None = None  # when it was recorded; alone when the source doesn't say when it happened
    searched: Searched | None = None
    compared: tuple[ComparedValue, ...] = ()
    summary: EventSummary | None = None
    listed_in: str | None = Field(default=None, pattern=FACT_ID_PATTERN)  # the summary this event belongs to
    absent: bool = False
    incomplete: UnansweredReason | None = None  # not all the data was seen: a count is "at least"

    @property
    def is_event(self) -> bool:
        return self.occurred_at is not None or self.occurred_on is not None

    @model_validator(mode="after")
    def _consistent(self) -> EvidenceFact:
        if self.absent != (self.value is None):
            raise ValueError("a fact has a value, unless it is an absence")
        if self.value and self.value.value in (False, 0) and self.value.unit is None:  # 0 == False
            raise ValueError("no, or none, is an absence: show it, or write the source's own value out")
        if self.occurred_at is not None and self.occurred_on is not None:
            raise ValueError("a fact happened at a time or on a day, not both")
        if self.outside_request and self.account_ref is None:
            raise ValueError("a fact outside the request names its account")
        if len(self.compared) == 1:
            raise ValueError("a comparison has at least two values")
        if self.incomplete is not None:
            if self.incomplete not in PARTIAL_DATA:
                raise ValueError("a fact is incomplete because data wasn't loaded or was cut off")
            if self.absent or self.compared:
                raise ValueError("an absence or a comparison needs all the data")
        return self

    @model_validator(mode="after")
    def _absence_is_shown(self) -> EvidenceFact:
        if not self.absent:
            return self
        if self.is_event or self.recorded_on or self.compared or self.summary or self.listed_in:
            raise ValueError("an absence has no time, comparison or events")
        if self.searched is None or not self.searched.can_prove_absence:
            raise ValueError("an absence needs every condition of its search confirmed")
        if self.temporal_quality is not TemporalQuality.HISTORICAL_VERIFIED:
            raise ValueError("only a source that keeps history can show an absence")
        return self

    @model_validator(mode="after")
    def _summary_counts(self) -> EvidenceFact:
        if self.summary is None:
            return self
        count = self.value.value if self.value else None
        if type(count) is not int or count < max(1, self.summary.listed):
            raise ValueError("a summary's value is the number of events, the listed ones included")
        if self.is_event or self.listed_in:
            raise ValueError("a summary isn't an event itself")
        return self

    @model_validator(mode="after")
    def _within_what_was_searched(self) -> EvidenceFact:
        if self.searched is None:
            return self
        if self.searched.complete_through >= self.searched.day_of(self.observed_at):
            raise ValueError("a day is complete only once it is over")
        days = [self.occurred_on] if self.occurred_on else []
        if self.occurred_at:
            days.append(self.searched.day_of(self.occurred_at))
        if self.summary:
            days += [self.summary.first_on, self.summary.last_on]
        if any(not self.searched.holds(d) for d in days):
            raise ValueError("an event is inside the dates searched")
        seen = self.searched.records_seen
        if (self.is_event and seen == 0) or (self.summary and self.value and self.value.value > seen):
            raise ValueError("a search can't find more records than it saw")
        return self


def _belongs(event: EvidenceFact, summary: EvidenceFact | None) -> None:
    if summary is None or summary.summary is None or not event.is_event:
        raise ValueError("a listed event belongs to a summary")
    if (event.point_id, event.account_ref, event.source) != (summary.point_id, summary.account_ref, summary.source):
        raise ValueError("a listed event is about what its summary is about")
    day = event.occurred_on
    if event.occurred_at:
        zone = summary.searched or event.searched
        day = zone.day_of(event.occurred_at) if zone else None  # without one, its day isn't known
    if day and not summary.summary.first_on <= day <= summary.summary.last_on:
        raise ValueError("a listed event is between its summary's first and last")


def check_facts(facts: tuple[EvidenceFact, ...]) -> None:
    """What a result's facts must be together; raises ``ValueError``."""
    by_id = {f.fact_id: f for f in facts}
    if len(by_id) != len(facts):
        raise ValueError("a result's facts each have their own id")
    listed: Counter[str] = Counter()
    events: Counter[str] = Counter()
    for f in facts:
        if f.listed_in is not None:
            _belongs(f, by_id.get(f.listed_in))
            listed[f.listed_in] += 1
        if f.summary is None:
            events[f.point_id] += 1
    if any(f.summary and f.summary.listed != listed[f.fact_id] for f in facts):
        raise ValueError("a summary says how many of its events are listed")
    if any(n > EVENTS_MAX for n in events.values()):
        raise ValueError(f"a point has at most {EVENTS_MAX} facts besides its summaries")
    same = [(f.point_id, f.name, f.account_ref, f.source) for f in facts if f.absent]
    if set(same) & {(f.point_id, f.name, f.account_ref, f.source) for f in facts if not f.absent}:
        raise ValueError("the same fact can't be both found and absent")
