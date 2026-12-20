"""The wrapper around every adapter: retries, time limit, failures as results, and what it lets through."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime

import pytest

from cfr_v2.contracts import (
    EvidenceFact,
    EvidenceResult,
    EvidenceResultStatus,
    RequestPoint,
    SearchCondition,
    Searched,
    TemporalQuality,
    UnansweredPoint,
    UnansweredReason,
    Value,
)
from cfr_v2.llm import ModelBlockedError
from cfr_v2.llm.client import ModelConfigError, ModelRateLimitedError
from cfr_v2.retrieval import RetrievalFailedError, RetrievalSettings, ServiceUnavailableError, run_retrieval
from tests.unit.retrieval.contract import AdapterContract, Case, context, request_for, run

REQUEST = request_for(
    "structured_data", tuple(RequestPoint(point_id=p, question="Was the hold released?") for p in ("v1", "v2"))
)


class Records:
    """A made-up record service: one call per request, facts back. What the Structured Data Agent and
    Correspondence will look like to C07."""

    service_id, version, timeout_sec = "structured_data", "1", 5.0

    def __init__(self, known=("v1",), raises=()):
        self.known, self.raises, self.calls = known, list(raises), 0

    async def retrieve(self, request, context):
        self.calls += 1
        if self.raises:
            raise self.raises.pop(0)
        facts = tuple(
            EvidenceFact(
                fact_id=f"f{p[1:]}",
                point_id=p,
                name="hold_released",
                value=Value(value=True),
                source="label",
                observed_at=datetime(2026, 12, 1, tzinfo=UTC),
                temporal_quality=TemporalQuality.HISTORICAL_VERIFIED,
            )
            for p in request.point_ids
            if p in self.known
        )
        missing = tuple(p for p in request.point_ids if p not in self.known)
        status = "ANSWERED" if not missing else "PARTIAL" if facts else "NOT_FOUND"
        return EvidenceResult(
            request_id=request.request_id,
            service_id=self.service_id,
            service_version=self.version,
            status=EvidenceResultStatus(status),
            facts=facts,
            unanswered_point_ids=missing,
            unanswered_reasons=tuple(UnansweredPoint(point_id=p, reason=UnansweredReason.NOT_PROVEN) for p in missing),
        )


class TestARecordServiceKeepsTheContract(AdapterContract):
    def answers(self):
        return Case(Records(), REQUEST)

    def finds_nothing(self):
        return Case(Records(known=()), REQUEST)

    def cannot_answer(self):
        return Case(Records(raises=[RetrievalFailedError("NO_SUCH_ACCOUNT")]), REQUEST)


class Answers(Records):
    """Answers as told: the facts and reasons given, whatever was asked."""

    def __init__(self, facts=(), reasons=()):
        super().__init__()
        self.facts, self.reasons = facts, reasons

    async def retrieve(self, request, context):
        return EvidenceResult(
            request_id=request.request_id,
            service_id=self.service_id,
            service_version=self.version,
            status="PARTIAL" if self.facts else "NOT_FOUND",
            facts=self.facts,
            unanswered_point_ids=tuple(r.point_id for r in self.reasons),
            unanswered_reasons=self.reasons,
        )


def test_a_record_service_shows_an_absence_a_partial_count_or_a_reason():
    """The three answers C08 must tell apart (LDR-0060), through the wrapper every service goes through."""
    first, second = REQUEST.point_ids
    seen = {
        "source": "label",
        "observed_at": datetime(2026, 12, 1, tzinfo=UTC),
        "temporal_quality": "HISTORICAL_VERIFIED",
    }
    searched = Searched(
        start=date(2026, 6, 1),
        end=date(2026, 6, 30),
        complete_through=date(2026, 11, 29),
        time_zone="America/Phoenix",
        records_seen=37,
        confirmed=tuple(SearchCondition),
    )
    absent = EvidenceFact(fact_id="f1", point_id=first, name="reversed", absent=True, searched=searched, **seen)
    partial = EvidenceFact(
        fact_id="f1", point_id=first, name="attempts", value=Value(value=500), incomplete="TRUNCATED", **seen
    )
    not_loaded = (UnansweredPoint(point_id=second, reason="DATA_NOT_LOADED"),)
    for fact in (absent, partial):
        result = run(Answers((fact,), not_loaded), REQUEST)
        assert result.facts == (fact,) and result.unsearched_point_ids == (second,)
    both = tuple(UnansweredPoint(point_id=p, reason="NOT_PROVEN") for p in REQUEST.point_ids)
    assert run(Answers(reasons=both), REQUEST).unsearched_point_ids == ()


def test_a_finding_that_breaks_the_rules_fails_its_service_only_and_is_asked_for_once(caplog):
    class Wrong(Records):
        async def retrieve(self, request, context):
            self.calls += 1
            Value(value="SECRET 49,90", unit="USD")

    adapter = Wrong()
    result = run(adapter, REQUEST)
    assert (result.status, result.error_code, adapter.calls) == (EvidenceResultStatus.FAILED, "RESULT_INVALID", 1)
    assert "invalid Value" in caplog.text and "SECRET" not in caplog.text


def test_a_fact_on_an_account_nobody_asked_about_fails_the_result_unless_it_says_so():
    first, second = REQUEST.point_ids
    reason = (UnansweredPoint(point_id=second, reason="NO_HISTORY"),)
    for outside, code in ((True, None), (False, "RESULT_MISMATCH")):
        fact = EvidenceFact(
            fact_id="f1",
            point_id=first,
            name="hold_placed",
            value=Value(value=True),
            source="label",
            observed_at=datetime(2026, 12, 1, tzinfo=UTC),
            temporal_quality="HISTORICAL_VERIFIED",
            account_ref="A2",
            outside_request=outside,
        )
        assert run(Answers((fact,), reason), REQUEST).error_code == code


def test_an_outage_is_retried_then_recorded_so_the_case_goes_on():
    passing = Records(raises=[ServiceUnavailableError(), ServiceUnavailableError()])
    assert run(passing, REQUEST).status is EvidenceResultStatus.PARTIAL and passing.calls == 3
    down = Records(raises=[ServiceUnavailableError("GRIFFIN_DOWN")] * 9)
    result = run(down, REQUEST)
    assert (result.status, result.error_code, down.calls) == (EvidenceResultStatus.FAILED, "GRIFFIN_DOWN", 3)


def test_the_wait_doubles_between_tries():
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    down = Records(raises=[ServiceUnavailableError()] * 9)
    asyncio.run(run_retrieval(down, REQUEST, context(), RetrievalSettings(attempts=4), sleep=sleep))
    assert waits == [2.0, 4.0, 8.0]


def test_a_service_that_never_answers_is_stopped():
    class Stuck(Records):
        timeout_sec = 0.01

        async def retrieve(self, request, context):
            self.calls += 1
            await asyncio.sleep(60)

    stuck = Stuck()
    result = run(stuck, REQUEST, attempts=2)
    assert (result.error_code, stuck.calls) == ("TIMEOUT", 2)


def test_a_failure_no_retry_can_help_is_recorded_at_once():
    for error, code in ((RetrievalFailedError("REFUSED"), "REFUSED"), (ModelBlockedError("text"), "MODEL_BLOCKED")):
        adapter = Records(raises=[error])
        result = run(adapter, REQUEST)
        assert (result.error_code, adapter.calls) == (code, 1) and "text" not in result.model_dump_json()


@pytest.mark.parametrize(
    "error", [ModelRateLimitedError("x"), ModelConfigError("x"), ConnectionError("x"), KeyError("x")]
)
def test_our_own_trouble_is_raised_not_recorded_as_missing_evidence(error):
    adapter = Records(raises=[error])
    with pytest.raises(type(error)):
        run(adapter, REQUEST)
    assert adapter.calls == 1


def test_a_result_that_loses_a_point_or_answers_another_request_is_failed():
    class Loses(Records):
        async def retrieve(self, request, context):
            return (await super().retrieve(request, context)).model_copy(update=self.change)

    for change in ({"unanswered_point_ids": ()}, {"request_id": "claim-c9-structured_data"}, {"service_version": "2"}):
        adapter = Loses()
        adapter.change = change
        result = run(adapter, REQUEST)
        assert result.error_code == "RESULT_MISMATCH" and result.fits(REQUEST)
    with pytest.raises(ValueError, match="was given to"):
        run(Records(), request_for("correspondence", REQUEST.points))


def test_each_retrieval_is_traced_and_counted_without_any_text(spans, metric_points):
    def counted():
        points = metric_points().get("cfr.retrieval.points", [])
        return {a["outcome"]: v for a, v in points if a["service"] == "structured_data"}

    before = counted()
    run(Records(raises=[ServiceUnavailableError()]), REQUEST)
    (span,) = [s for s in spans.get_finished_spans() if s.name == "c07.retrieve"]
    seen = dict(span.attributes)
    assert {k: seen[f"cfr.{k}"] for k in ("service", "points", "found", "unanswered", "outcome", "attempt")} == {
        "service": "structured_data",
        "points": 2,
        "found": 1,
        "unanswered": 1,
        "outcome": "PARTIAL",
        "attempt": 2,
    }
    assert "hold" not in str(seen)
    assert {k: v - before.get(k, 0) for k, v in counted().items()} == {"found": 1, "unanswered": 1}


def test_settings_come_from_the_environment():
    assert RetrievalSettings.from_env({}) == RetrievalSettings(attempts=3, limit=5, max_per_document=2)
    given = RetrievalSettings.from_env({"CFR_RETRIEVAL_ATTEMPTS": "0", "CFR_RETRIEVAL_LIMIT": "8"})
    assert (given.attempts, given.limit) == (1, 8)


def test_a_timeout_of_our_own_database_is_not_the_services():
    """Its driver raises the same TimeoutError: only the wrapper's own limit counts as the service's."""
    adapter = Records(raises=[TimeoutError()])
    with pytest.raises(TimeoutError):
        run(adapter, REQUEST)
    assert adapter.calls == 1
