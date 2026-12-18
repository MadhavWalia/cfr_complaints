"""What one case run may spend on the model (LDR-0056): counted before a call is sent, wherever it is made."""

from __future__ import annotations

import asyncio
import logging
import threading

import dspy
import pytest

from cfr_v2.contracts import ExecutionBudget, TaskStatus
from cfr_v2.llm import BudgetExhaustedError, BudgetTracker, FakeModelClient, ModelLoop, ModelUsage, case_budget
from cfr_v2.llm.budget import current_budget
from cfr_v2.llm.dspy_lm import ProgramCall, gateway_lm, run_program

CALL = ProgramCall("test.program", "v1", "case", "task", redacted=True)


def _tracker(limit: int | None = None, **kwargs) -> BudgetTracker:
    return BudgetTracker(ExecutionBudget(max_model_calls=limit), **kwargs)


@pytest.fixture
def loop():
    made = ModelLoop("test-loop")
    yield made
    made.close()


@pytest.fixture
def client():
    return FakeModelClient(responder=lambda r: {"answer": "x"} if r.output_schema else {"text": "x"})


async def _ask(client, times: int = 1) -> None:
    lm = gateway_lm(client, "m")
    program = dspy.Predict("question -> answer")
    await asyncio.gather(*(run_program(program, lm=lm, call=CALL, question=str(i)) for i in range(times)))


def test_calls_made_on_the_model_loop_count_for_the_case_that_made_them(loop, client):
    """Cases run on threads and share one loop, as in the worker."""
    made, together = {}, threading.Barrier(2)

    def case(name: str, calls: int) -> None:
        with case_budget(_tracker()) as budget:
            together.wait(5)
            loop.run(_ask(client, calls))
        made[name] = budget.model_calls

    threads = [threading.Thread(target=case, args=a) for a in (("one", 3), ("two", 5))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert made == {"one": 3, "two": 5} and current_budget() is None


def test_the_call_past_the_limit_is_not_sent_and_fails_the_case_for_good(loop, client):
    with case_budget(_tracker(2)):
        loop.run(_ask(client, 2))
        with pytest.raises(BudgetExhaustedError, match="model call limit 2 reached") as caught:
            loop.run(_ask(client))
    assert caught.value.task_status is TaskStatus.FAILED_PERMANENT  # a retry would spend it again
    assert len(client.requests) == 2


def test_a_call_outside_a_case_has_no_limit(loop, client):
    loop.run(_ask(client, 3))
    assert len(client.requests) == 3


def test_lightrags_own_calls_are_not_the_cases(loop, client):
    """Its call workers keep the context of the case that started them, so they would all count there."""
    from cfr_v2.procedures.lightrag_engine import GatewayLlm

    with case_budget(_tracker(1)) as budget:
        assert [loop.run(GatewayLlm(client)("a prompt")) for _ in range(3)] == ["x"] * 3
    assert budget.model_calls == 0


def test_it_warns_once_naming_the_run(caplog):
    tracker = _tracker(5, name="case run r-1", warn_at=2)
    with caplog.at_level(logging.WARNING):
        for _ in range(4):
            tracker.reserve_call()
    assert [r.getMessage() for r in caplog.records] == ["llm: case run r-1 has made 2 model calls (limit 5)"]


def test_tokens_over_the_budget_stop_the_case_too():
    tracker = BudgetTracker(ExecutionBudget(max_input_tokens=5))
    tracker.record(ModelUsage(input_tokens=5, output_tokens=9))
    with pytest.raises(BudgetExhaustedError, match="input token budget exceeded"):
        tracker.record(ModelUsage(input_tokens=1, output_tokens=0))
