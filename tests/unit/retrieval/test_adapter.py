"""The wrapper around every adapter: retries, time limit, failures as results, and what it lets through."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from cfr_v2.contracts import (
    EvidenceFact,
    EvidenceResult,
    EvidenceResultStatus,
    RequestPoint,
    TemporalQuality,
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
                point_id=p,
                name="hold_released",
                value=True,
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
        )


class TestARecordServiceKeepsTheContract(AdapterContract):
    def answers(self):
        return Case(Records(), REQUEST)

    def finds_nothing(self):
        return Case(Records(known=()), REQUEST)

    def cannot_answer(self):
        return Case(Records(raises=[RetrievalFailedError("NO_SUCH_ACCOUNT")]), REQUEST)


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
