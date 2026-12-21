"""``case_intake_workflow``: run, or resume, one case run (LDR-0011).

Durability comes from what is already committed, not from replaying history:

- each stage's committed ``task_execution`` row is its checkpoint; a resumed run
  skips any stage whose result exists for the same input hash;
- a produce step's output (model call + S3 upload) is saved in
  ``step_checkpoint`` before its commit, so a crash in between does not repeat it;
- a stage's result, its next coarse state and, for the last stage, the job's
  completion commit in one transaction.

A run whose release has retrieval (C07) goes on from its plan: ``plan_exec`` runs the plan's retrieval
nodes in the same job and completes it (LDR-0053).

Stage handlers stay plain functions with no knowledge of the runner.

Each attempt is a ``case_run.attempt`` span parented on the trace context stored
with the job at admission, so retries and reclaims share one trace (LDR-0012).
"""

from __future__ import annotations

import time
from typing import Any

from cfr_v2.contracts import Classification, ExecutionBudget, TaskResult, TaskStatus, canonical_hash
from cfr_v2.llm import BudgetTracker, ModelError, case_budget
from cfr_v2.state import CaseStateRepository
from cfr_v2.telemetry import (
    add_event,
    context_from_traceparent,
    current_trace_id,
    get_logger,
    mark_error,
    set_attributes,
    span,
)

from . import jobs, metrics, workers
from .context import Runtime
from .coverage_exec import CoverageFailedError
from .outputs import described, register_described
from .plan_exec import PlanNotRunnableError, execute_plan
from .stages import COVERAGE, FINAL_STATE, RETRIEVAL, STAGES, PermanentStageError, Stage, StageInput

logger = get_logger(__name__)

WORKFLOW_NAME = "case_intake_workflow"
PLAN_REVISION = 0  # the stages'; a plan's nodes commit under the plan's own revision


class StageFailedError(RuntimeError):
    """A stage's produce step failed on every attempt; the run fails permanently."""


def stage_input_hash(request_ref: str, logical_task_id: str, upstream: tuple[str, ...]) -> str:
    return canonical_hash({"request_ref": request_ref, "task": logical_task_id, "upstream": list(upstream)})


def run_job(rt: Runtime, job: jobs.ClaimedJob) -> str:
    """Execute a claimed job and settle it: SUCCEEDED, FAILED, or requeued (RETRY)."""
    lane = job.lane.value
    metrics.claims.add(1, {"lane": lane, "outcome": "reclaimed" if job.reclaimed else "claimed"})
    metrics.claim_wait.record(job.queue_wait_sec, {"lane": lane})
    with span(
        "case_run.attempt",
        context=context_from_traceparent(job.trace_context),
        workflow=WORKFLOW_NAME,
        case_run_id=job.case_run_id,
        lane=lane,
        attempt=job.attempt,
        max_attempts=job.max_attempts,
        executor=rt.settings.executor_id,
        reclaimed=job.reclaimed,
        queue_wait_sec=round(job.queue_wait_sec, 3),
    ) as attempt_span:
        budget = BudgetTracker(
            ExecutionBudget(max_model_calls=rt.settings.case_max_model_calls or None),
            name=f"case run {job.case_run_id}",
            warn_at=rt.settings.case_warn_model_calls or None,
        )
        with case_budget(budget):
            outcome, error_type = _settle(rt, job, attempt_span)
        set_attributes(attempt_span, outcome=outcome, model_calls=budget.model_calls)
    if outcome != "RETRY":  # a retry is recorded before its job is requeued
        _record_attempt(rt, job, outcome, error_type)
    if outcome == "RETRY":
        metrics.job_retries.add(1, {"lane": lane})
    else:
        metrics.job_finished.add(1, {"lane": lane, "outcome": outcome.lower()})
    return outcome


def _record_attempt(rt: Runtime, job: jobs.ClaimedJob, outcome: str, error_type: str | None) -> None:
    """How this attempt ended, for the workers dashboard (LDR-0054); best-effort."""
    try:
        with rt.db.transaction() as tx:
            workers.finished(tx, job, outcome, error_type)
    except Exception as exc:  # noqa: BLE001 - bookkeeping never changes how a job ends
        logger.warning("workflow: attempt of %s not recorded (%s)", job.case_run_id, type(exc).__name__)


def _settle(rt: Runtime, job: jobs.ClaimedJob, attempt_span: object) -> tuple[str, str | None]:
    """The outcome, and the error's class name or code when there was one."""
    run_id = job.case_run_id
    if job.attempt > job.max_attempts:
        _fail(rt, run_id, "MAX_ATTEMPTS_EXCEEDED")
        set_attributes(attempt_span, error_type="MAX_ATTEMPTS_EXCEEDED")
        return "FAILED", "MAX_ATTEMPTS_EXCEEDED"
    try:
        _execute(rt, run_id)
        return "SUCCEEDED", None
    except StageFailedError as exc:
        cause = type(exc.__cause__).__name__ if exc.__cause__ else "StageFailedError"
        logger.warning("workflow: %s failed permanently in %s (%s)", run_id, exc, cause)
        mark_error(attempt_span, exc.__cause__ or exc)
        set_attributes(attempt_span, error_type=cause)
        _fail(rt, run_id, cause)
        return "FAILED", cause
    except Exception as exc:  # infrastructure (DB, S3); the whole run is retried
        error = type(exc).__name__
        mark_error(attempt_span, exc)
        set_attributes(attempt_span, error_type=error)
        if job.attempt >= job.max_attempts:
            logger.exception("workflow: %s failed after %d attempts", run_id, job.attempt)
            _fail(rt, run_id, error)
            return "FAILED", error
        delay = rt.settings.retry_backoff_sec * 2 ** (job.attempt - 1)
        delay = max(delay, getattr(exc, "retry_after_sec", None) or 0.0)  # e.g. a gateway cooldown
        logger.warning("workflow: %s attempt %d failed (%s); retrying in %.1fs", run_id, job.attempt, error, delay)
        # Before requeueing: once queued, another claim would take this attempt for a lost one.
        _record_attempt(rt, job, "RETRY", error)
        with rt.db.transaction() as tx:
            jobs.retry_later(tx, run_id, owner=rt.settings.executor_id, delay_sec=delay, error=error)
        return "RETRY", error


def _execute(rt: Runtime, run_id: str) -> None:
    with rt.db.transaction() as tx:
        repo = CaseStateRepository(tx)
        run = repo.case_run(run_id)
        if run is None:
            raise LookupError(f"case run {run_id} not found")
        committed = {
            (c.logical_task_id, c.input_hash, c.program_version, c.plan_revision): c
            for c in repo.committed_results(run_id)
        }
        saved = jobs.checkpoints(tx, run_id)
        repo.record_state(run_id, STAGES[0].state)

    release = rt.retrieval.release(run["release_manifest_ref"]) if rt.retrieval is not None else None
    request_ref = run["request_ref"]
    upstream: list[str] = []
    finished = skipped = False
    for i, stage in enumerate(STAGES):
        last = i == len(STAGES) - 1
        input_hash = stage_input_hash(request_ref, stage.logical_task_id, tuple(upstream))
        done = committed.get((stage.logical_task_id, input_hash, stage.program_version, PLAN_REVISION))
        if done is not None:
            upstream.append(done.output_artifact_refs[0])
            metrics.stage_outcomes.add(1, {"stage": stage.logical_task_id, "outcome": "skipped"})
            skipped = True
            continue

        if skipped:  # a re-run starts at this stage: the ones before it were copied, so never entered
            with rt.db.transaction() as tx:
                CaseStateRepository(tx).record_state(run_id, stage.state)
            skipped = False
        started = time.perf_counter()
        with span(
            f"stage.{stage.logical_task_id}",
            stage=stage.logical_task_id,
            program_version=stage.program_version,
            case_run_id=run_id,
        ) as stage_span:
            try:
                step = f"{stage.logical_task_id}.produce"
                stored = saved.get(step)
                set_attributes(stage_span, checkpoint_reused=stored is not None)
                if stored is None:
                    stored = _produce(rt, run_id, stage, request_ref, tuple(upstream), run["release_manifest_ref"])
                    with rt.db.transaction() as tx:
                        stored = jobs.save_checkpoint(tx, run_id, step, stored)

                next_state = FINAL_STATE if last else STAGES[i + 1].state
                with span("commit", stage=stage.logical_task_id), rt.db.transaction() as tx:
                    outcome = _commit(CaseStateRepository(tx), run_id, stage, input_hash, stored, next_state)
                    if last and release is None:
                        jobs.finish(tx, run_id, status="SUCCEEDED")
            except Exception:
                metrics.stage_outcomes.add(1, {"stage": stage.logical_task_id, "outcome": "failed"})
                raise
            outcome = outcome.lower()
            set_attributes(stage_span, outcome=outcome)
        metrics.stage_outcomes.add(1, {"stage": stage.logical_task_id, "outcome": outcome})
        metrics.stage_duration.record(
            time.perf_counter() - started, {"stage": stage.logical_task_id, "outcome": outcome}
        )
        finished = finished or last
        upstream.append(stored["ref"])

    if release is not None:
        try:
            execute_plan(rt, run_id, upstream[-1], release)
        except PlanNotRunnableError as exc:
            raise StageFailedError(RETRIEVAL.logical_task_id) from exc
        except CoverageFailedError as exc:  # the model's own error, when it is the cause
            raise StageFailedError(COVERAGE.logical_task_id) from (exc.__cause__ or exc)
        except ModelError as exc:  # raised only when the model itself can't be used, or for a later retry
            if exc.task_status is TaskStatus.FAILED_PERMANENT:
                raise StageFailedError(RETRIEVAL.logical_task_id) from exc
            raise
    elif not finished:  # every stage was already committed (resumed after the final commit)
        with rt.db.transaction() as tx:
            CaseStateRepository(tx).record_state(run_id, FINAL_STATE)
            jobs.finish(tx, run_id, status="SUCCEEDED")


def _produce(
    rt: Runtime, run_id: str, stage: Stage, request_ref: str, upstream: tuple[str, ...], manifest_ref: str | None
) -> dict[str, Any]:
    settings = rt.settings
    with span("produce", stage=stage.logical_task_id) as produce_span:
        for attempt in range(1, settings.step_max_attempts + 1):
            try:
                output = rt.handlers[stage.logical_task_id](
                    StageInput(
                        run_id,
                        stage,
                        request_ref,
                        upstream,
                        trace_id=current_trace_id(),
                        release_manifest_ref=manifest_ref,
                    )
                )
                stored = rt.store.put(
                    output.content, media_type=output.media_type, classification=Classification.INTERNAL
                )
            except ModelError as exc:
                # The gateway client already retried. A permanent error fails the run now; a
                # retryable one (rate limit, timeout) retries the whole run later, after a delay.
                add_event(produce_span, "gave_up", attempt=attempt, error_type=type(exc).__name__)
                if exc.task_status is TaskStatus.FAILED_PERMANENT:
                    raise StageFailedError(stage.logical_task_id) from exc
                raise
            except PermanentStageError as exc:  # a retry gives the same answer: fail now
                add_event(produce_span, "gave_up", attempt=attempt, error_type=type(exc).__name__)
                raise StageFailedError(stage.logical_task_id) from exc
            except Exception as exc:  # handler or upload; retried, then the run fails
                error = type(exc).__name__
                add_event(
                    produce_span,
                    "retry" if attempt < settings.step_max_attempts else "gave_up",
                    attempt=attempt,
                    error_type=error,
                )
                if attempt == settings.step_max_attempts:
                    raise StageFailedError(stage.logical_task_id) from exc
                metrics.produce_retries.add(1, {"stage": stage.logical_task_id})
                logger.warning("workflow: %s %s attempt %d failed (%s)", run_id, stage.logical_task_id, attempt, error)
                time.sleep(settings.step_backoff_sec * 2 ** (attempt - 1))
                continue
            set_attributes(produce_span, attempt=attempt)
            return described(stored)
    raise AssertionError("unreachable")


def _commit(
    repo: CaseStateRepository, run_id: str, stage: Stage, input_hash: str, stored: dict[str, Any], next_state: str
) -> str:
    ref = register_described(repo, stored)
    commit = repo.commit_task_result(
        case_run_id=run_id,
        logical_task_id=stage.logical_task_id,
        plan_revision=PLAN_REVISION,
        program_version=stage.program_version,
        input_hash=input_hash,
        result=TaskResult(task_id=stage.logical_task_id, status=TaskStatus.SUCCEEDED, output_artifact_refs=(ref,)),
    )
    repo.record_state(run_id, next_state)
    return commit.outcome.value


def _fail(rt: Runtime, run_id: str, error: str) -> None:
    with rt.db.transaction() as tx:
        CaseStateRepository(tx).record_state(run_id, "FAILED", {"error": error})
        jobs.finish(tx, run_id, status="FAILED", error=error)
