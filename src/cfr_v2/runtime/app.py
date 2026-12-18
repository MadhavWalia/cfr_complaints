"""Runtime lifecycle and case submission (P6, LDR-0011)."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from cfr_v2.artifacts import ArtifactStore, StoredArtifact, register
from cfr_v2.contracts import AdmissionKey, AdmissionRecord, AdmissionStatus, Classification, IngestionRequest, Lane
from cfr_v2.llm import close_model_loop
from cfr_v2.state import CaseStateRepository, Database, require_current_schema
from cfr_v2.telemetry import current_traceparent, get_logger, link_to_current, set_attributes, span

from . import context, jobs, metrics
from .limits import WorkLimit
from .plan_exec import Retrieval
from .runner import Runner
from .settings import RuntimeSettings
from .stages import FINAL_STATE, StageHandler, default_handlers

logger = get_logger(__name__)


class WorkflowFailedError(RuntimeError):
    """The case run ended FAILED; the message is the recorded error type."""


@dataclass(frozen=True)
class RunHandle:
    """Observe one case run's job from any process."""

    case_run_id: str
    db: Database

    def get_workflow_id(self) -> str:
        return self.case_run_id

    def status(self) -> str | None:
        with self.db.transaction() as tx:
            found = jobs.job_status(tx, self.case_run_id)
        return None if found is None else found[0]

    def get_result(self, *, timeout: float = 120.0, poll_sec: float = 0.05) -> str:
        """Block until the run finishes; the state it ended in (one of ``FINISHED_STATES``) or
        ``WorkflowFailedError``."""
        deadline = time.monotonic() + timeout
        while True:
            with self.db.transaction() as tx:
                found = jobs.job_status(tx, self.case_run_id)
                state = CaseStateRepository(tx).current_state(self.case_run_id)
            if found is not None and found[0] == "SUCCEEDED":
                return state or FINAL_STATE
            if found is not None and found[0] == "FAILED":
                raise WorkflowFailedError(found[1] or "FAILED")
            if time.monotonic() > deadline:
                raise TimeoutError(f"case run {self.case_run_id} not finished after {timeout}s")
            time.sleep(poll_sec)


def start_runtime(
    settings: RuntimeSettings,
    store: ArtifactStore,
    *,
    handlers: Mapping[str, StageHandler] | None = None,
    listen_lanes: Sequence[Lane] | None = None,
    retrieval: Retrieval | None = None,
    limit: WorkLimit | None = None,
) -> context.Runtime:
    """Open the database pool and start this process's lane workers.

    ``listen_lanes`` limits which lanes this process executes; ``()`` makes a
    submit-only process (e.g. an intake service). ``None`` serves every lane.
    ``retrieval`` runs the plans of releases that have it (LDR-0053); without it every run ends at PLAN_READY.
    ``limit`` stops it taking new jobs once reached (LDR-0056); the worker command always gives one or is told not to.
    Jobs left by dead processes are picked up automatically once their leases expire.
    Raises ``SchemaOutOfDateError`` if the database is missing migrations.
    """
    lanes = list(Lane) if listen_lanes is None else list(listen_lanes)
    slots = sum(
        {Lane.BATCH: settings.batch_queue_concurrency, Lane.REALTIME: settings.realtime_queue_concurrency}[lane]
        for lane in lanes
    )
    s3_pool = getattr(getattr(store, "settings", None), "max_pool_connections", None)
    if s3_pool is not None and s3_pool < slots:
        logger.warning(
            "S3 connection pool (%d) is smaller than workflow slots (%d); workflows will queue on S3", s3_pool, slots
        )
    db = Database(
        settings.state_database_url,
        max_connections=slots + settings.db_pool_headroom,
        recycle_sec=settings.db_pool_recycle_sec,
    )
    try:
        require_current_schema(db)  # fail at startup, not on every case
    except Exception:
        db.close()
        raise
    runtime = context.Runtime(
        settings=settings, db=db, store=store, handlers=handlers or default_handlers(), retrieval=retrieval, limit=limit
    )
    context.install(runtime)
    runtime.runner = Runner(runtime, lanes)
    runtime.runner.start()
    if lanes:
        metrics.register_queue_depth()
    logger.info(
        "runtime started executor=%s lanes=%s driver=%s",
        settings.executor_id,
        ",".join(lane.value for lane in lanes) or "none",
        db.driver.name,
    )
    return runtime


def stop_runtime(*, workflow_completion_timeout_sec: float = 0, closing: Sequence[Callable[[], None]] = ()) -> None:
    """Stop the lanes (waiting up to the timeout for running jobs) and close the pool.

    Jobs still running are handed back so another process can take them at once. ``closing``: what the
    stages opened, closed once the lanes have stopped and while the model loop still runs, as the
    stores' connections belong to it. One that fails doesn't keep the rest open.
    """
    rt = context.current()
    if rt.runner is not None:
        rt.runner.stop(workflow_completion_timeout_sec)
    for close in closing:
        try:
            close()
        except Exception as exc:  # noqa: BLE001 - stopping goes on; the error type is logged
            logger.warning("runtime: could not close %s: %s", close, type(exc).__name__)
    close_model_loop()
    rt.db.close()
    context.install(None)


def submit(
    request: IngestionRequest,
    *,
    release_manifest_ref: str,
    artifacts: Sequence[StoredArtifact] = (),
    admitted_detail: dict | None = None,
) -> tuple[AdmissionRecord, RunHandle | None]:
    """Admit a request and queue its run on the request's lane, in one transaction.

    ``artifacts`` (already uploaded, e.g. by C01) are registered in the same
    transaction, so a committed admission never references unregistered content.
    Safe to repeat: a duplicate admission finds the existing job and queues nothing.

    Each case run gets its own trace (LDR-0012): a ``case_run.admit`` root span,
    linked to the caller's span (e.g. the intake batch), whose context is stored on
    the job so every process that runs the job continues the same trace.
    """
    rt = context.current()
    with span(
        "case_run.admit",
        new_trace=True,
        links=link_to_current(),
        case_no=request.key.source_case_id,
        source_system=request.key.source_system,
        lane=request.lane.value,
        manifest_ref=release_manifest_ref,
    ) as admit_span:
        stored = rt.store.put(
            request.model_dump_json().encode(), media_type="application/json", classification=Classification.RESTRICTED
        )
        with rt.db.transaction() as tx:
            repo = CaseStateRepository(tx)
            for artifact in (*artifacts, stored):
                register(repo, artifact)
            record = repo.admit(
                request,
                request_ref=stored.metadata.ref,
                release_manifest_ref=release_manifest_ref,
                admitted_detail=admitted_detail,
            )
            set_attributes(admit_span, case_run_id=record.case_run_id, admission_status=record.status.value)
            if record.status is AdmissionStatus.REJECTED or record.case_run_id is None:
                return record, None
            jobs.enqueue(
                tx,
                record.case_run_id,
                request.lane,
                max_attempts=rt.settings.max_job_attempts,
                trace_context=current_traceparent(),
            )
    if rt.runner is not None:
        rt.runner.wake(request.lane)
    return record, RunHandle(record.case_run_id, rt.db)


def reject(key: AdmissionKey, *, reason: str, request_hash: str) -> AdmissionRecord:
    """Record a rejected admission; no run is created and nothing is queued."""
    with context.current().db.transaction() as tx:
        return CaseStateRepository(tx).reject(key, reason=reason, request_hash=request_hash)
