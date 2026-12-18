"""What the workers dashboard reads (migration 0010, LDR-0054): each worker process, and each claim of
a job, with which worker made it and how it ended.

Bookkeeping only, written best-effort: a write that fails is logged and the worker goes on running
cases; it never changes what a case does. Ids, times, counts and error class names only.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterable, Sequence
from functools import cache
from pathlib import Path

from cfr_v2.state import Tx
from cfr_v2.telemetry import get_logger

from .jobs import ClaimedJob
from .settings import RuntimeSettings

logger = get_logger(__name__)

OUTCOMES = ("SUCCEEDED", "FAILED", "RETRY")  # how run_job ends an attempt; RELEASED and LOST are set here
_ERROR_TYPE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,99}")
_REPO = Path(__file__).resolve().parents[3]


@cache
def code_version() -> str | None:
    """``CFR_CODE_VERSION``, else the checkout's commit (12 characters, ``+`` when files changed)."""
    if given := os.environ.get("CFR_CODE_VERSION"):
        return given[:40]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=_REPO, capture_output=True, text=True, timeout=3, check=True
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "src"],
            cwd=_REPO,
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit}+" if changed else commit or None


def register(tx: Tx, settings: RuntimeSettings, lanes: Sequence[str], *, state: str = "RUNNING", busy: int = 0) -> None:
    """The worker's row, as it starts: a worker id used before (``CFR_EXECUTOR_ID``) starts afresh. Also
    a heartbeat's, when the row is missing because the first write failed."""
    tx.execute(
        "INSERT INTO worker (worker_id, state, lanes, batch_slots, realtime_slots, busy, heartbeat_sec, code_version)"
        " VALUES (%(id)s, %(state)s, %(lanes)s, %(batch)s, %(realtime)s, %(busy)s, %(beat)s, %(version)s)"
        " ON CONFLICT (worker_id) DO UPDATE SET state = EXCLUDED.state, lanes = EXCLUDED.lanes,"
        "  batch_slots = EXCLUDED.batch_slots, realtime_slots = EXCLUDED.realtime_slots, busy = EXCLUDED.busy,"
        "  heartbeat_sec = EXCLUDED.heartbeat_sec, code_version = EXCLUDED.code_version, started_at = now(),"
        "  last_seen_at = now(), stopped_at = NULL",
        {
            "id": settings.executor_id,
            "state": state,
            "busy": busy,
            "lanes": ",".join(lanes),
            "batch": settings.batch_queue_concurrency if "batch" in lanes else 0,
            "realtime": settings.realtime_queue_concurrency if "realtime" in lanes else 0,
            "beat": settings.heartbeat_sec,
            "version": code_version(),
        },
    )


def beat(tx: Tx, worker_id: str, busy: int) -> bool:
    """False when the worker has no row to update."""
    return bool(
        tx.execute(
            "UPDATE worker SET last_seen_at = now(), busy = %(busy)s WHERE worker_id = %(id)s AND state <> 'STOPPED'",
            {"id": worker_id, "busy": busy},
        )
    )


def stopping(tx: Tx, worker_id: str) -> None:
    tx.execute("UPDATE worker SET state = 'STOPPING', last_seen_at = now() WHERE worker_id = %(id)s", {"id": worker_id})


def stopped(tx: Tx, worker_id: str) -> None:
    tx.execute(
        "UPDATE worker SET state = 'STOPPED', busy = 0, last_seen_at = now(), stopped_at = now()"
        " WHERE worker_id = %(id)s",
        {"id": worker_id},
    )


def claimed(tx: Tx, worker_id: str, found: Iterable[ClaimedJob]) -> None:
    """An attempt per job claimed (the runner writes them in the claim's transaction). An earlier attempt still open was its
    worker's, lost: the job could be claimed again only because that worker stopped renewing it."""
    found = list(found)
    if not found:
        return
    ids = [j.case_run_id for j in found]
    tx.execute(
        "UPDATE job_attempt SET outcome = 'LOST', finished_at = now() WHERE case_run_id = ANY(%(ids)s) AND outcome IS NULL",
        {"ids": ids},
    )
    for job in found:
        tx.execute(
            "INSERT INTO job_attempt (case_run_id, attempt, worker_id, lane, reclaimed, queue_wait_sec)"
            " VALUES (%(run)s, %(attempt)s, %(worker)s, %(lane)s, %(reclaimed)s, %(wait)s)"
            " ON CONFLICT (case_run_id, attempt) DO NOTHING",
            {
                "run": job.case_run_id,
                "attempt": job.attempt,
                "worker": worker_id,
                "lane": job.lane.value,
                "reclaimed": job.reclaimed,
                "wait": round(job.queue_wait_sec, 3),
            },
        )


def finished(tx: Tx, job: ClaimedJob, outcome: str, error_type: str | None = None) -> None:
    """How the attempt ended. ``error_type`` is an error's class name or code; anything else is dropped."""
    if outcome not in OUTCOMES:
        raise ValueError(f"not an attempt outcome: {outcome}")
    error = error_type if error_type and _ERROR_TYPE.fullmatch(error_type) else None
    tx.execute(
        "UPDATE job_attempt SET outcome = %(outcome)s, error_type = %(error)s, finished_at = now()"
        " WHERE case_run_id = %(run)s AND attempt = %(attempt)s AND outcome IS NULL",
        {"run": job.case_run_id, "attempt": job.attempt, "outcome": outcome, "error": error},
    )


def released(tx: Tx, worker_id: str, case_run_ids: Sequence[str]) -> None:
    """Jobs handed back at shutdown: their open attempts end RELEASED."""
    if case_run_ids:
        tx.execute(
            "UPDATE job_attempt SET outcome = 'RELEASED', finished_at = now()"
            " WHERE case_run_id = ANY(%(ids)s) AND worker_id = %(worker)s AND outcome IS NULL",
            {"ids": list(case_run_ids), "worker": worker_id},
        )
