"""The limits on model calls, on the real runner (LDR-0056)."""

from __future__ import annotations

import time
from dataclasses import replace

import dspy
import pytest

from cfr_v2.contracts import Lane
from cfr_v2.llm import FakeModelClient, model_loop
from cfr_v2.llm.dspy_lm import ProgramCall, gateway_lm, run_program
from cfr_v2.runtime import (
    FINAL_STATE,
    STAGES,
    StageOutput,
    WorkflowFailedError,
    default_handlers,
    start_runtime,
    stop_runtime,
    submit,
)
from cfr_v2.runtime.limits import WorkLimit

from .spike.conftest import make_request, run_id

pytestmark = pytest.mark.db

CALL = ProgramCall("test.program", "v1", "case", "task", redacted=True)


def _handlers(client: FakeModelClient, calls: dict[str, int]):
    """Placeholders, but the first stage asks the model as many times as ``calls`` says for the run."""
    lm = gateway_lm(client, "m")

    def first(inp):
        async def ask():
            for i in range(calls.get(inp.case_run_id, 1)):
                await run_program(dspy.Predict("question -> answer"), lm=lm, call=CALL, question=str(i))

        model_loop().run(ask())
        return StageOutput(b"{}")

    return default_handlers() | {STAGES[0].logical_task_id: first}


def test_a_case_over_its_budget_fails_once_and_the_others_go_on(runtime_settings, store, spans):
    client = FakeModelClient(responder=lambda r: {"answer": "x"} if r.output_schema else {"text": "x"})
    handlers = _handlers(client, {run_id("loops"): 50, run_id("normal"): 4})
    start_runtime(replace(runtime_settings, case_max_model_calls=5), store, handlers=handlers)
    try:
        looping, normal = (submit(make_request(c), release_manifest_ref="limits@0")[1] for c in ("loops", "normal"))
        assert normal.get_result(timeout=30) == FINAL_STATE
        with pytest.raises(WorkflowFailedError, match="BudgetExhaustedError"):
            looping.get_result(timeout=30)
    finally:
        stop_runtime(workflow_completion_timeout_sec=5)
    assert len(client.requests) == 5 + 4  # stopped at its limit, and not tried again
    attempts = [s.attributes for s in spans.get_finished_spans() if s.name == "case_run.attempt"]
    assert sorted((a["cfr.case_run_id"], a["cfr.model_calls"]) for a in attempts) == sorted(
        [(run_id("loops"), 5), (run_id("normal"), 4)]
    )


def test_a_worker_takes_no_more_cases_than_its_limit_across_lanes(runtime_settings, store):
    limit = WorkLimit(max_cases=3)
    start_runtime(runtime_settings, store, listen_lanes=())  # submit-only, like intake
    try:
        for i in range(6):
            lane = Lane.BATCH if i % 2 else Lane.REALTIME
            submit(make_request(f"many-{i}", lane=lane), release_manifest_ref="limits@0")
    finally:
        stop_runtime()
    rt = start_runtime(runtime_settings, store, limit=limit)
    try:
        for _ in range(100):
            if limit.reached() and rt.runner.idle():
                break
            time.sleep(0.1)
        with rt.db.transaction() as tx:
            counts = dict(tx.all("SELECT status, count(*) FROM workflow_job GROUP BY 1"))
    finally:
        stop_runtime(workflow_completion_timeout_sec=5)
    assert counts == {"SUCCEEDED": 3, "QUEUED": 3}
