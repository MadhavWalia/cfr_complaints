"""The workers' bookkeeping on a real database (LDR-0054): a row per worker kept current while it runs,
idle or not, and an attempt per claim saying which worker made it and how it ended."""

from __future__ import annotations

import threading
import time

import pytest

from cfr_v2.contracts import Lane
from cfr_v2.runtime import (
    FINAL_STATE,
    StageInput,
    StageOutput,
    WorkflowFailedError,
    start_runtime,
    stop_runtime,
    submit,
    workers,
)
from cfr_v2.runtime.jobs import ClaimedJob
from cfr_v2.runtime.stages import placeholder_handler

from .spike.conftest import make_request, run_id

pytestmark = pytest.mark.db


def _worker(db, worker_id="test-executor"):
    with db.transaction() as tx:
        return tx.one(
            "SELECT state, lanes, batch_slots, realtime_slots, busy, heartbeat_sec, last_seen_at, stopped_at"
            " FROM worker WHERE worker_id = %(w)s",
            {"w": worker_id},
        )


def _attempts(db, run, *, settled=0, timeout=10.0):
    """The run's attempts, oldest first, once at least ``settled`` have an outcome."""
    deadline = time.monotonic() + timeout
    while True:
        with db.transaction() as tx:
            rows = tx.all(
                "SELECT attempt, worker_id, lane, reclaimed, outcome, error_type, finished_at IS NOT NULL"
                " FROM job_attempt WHERE case_run_id = %(r)s ORDER BY attempt",
                {"r": run},
            )
        if sum(1 for r in rows if r[4]) >= settled or time.monotonic() > deadline:
            return [tuple(r) for r in rows]
        time.sleep(0.05)


def test_a_worker_is_recorded_as_it_starts_beats_while_idle_and_stops(runtime_settings, store):
    rt = start_runtime(runtime_settings, store, listen_lanes=[Lane.BATCH])
    try:
        state, lanes, batch, realtime, busy, beat, first_seen, stopped_at = _worker(rt.db)
        assert (state, lanes, batch, realtime, busy, beat, stopped_at) == ("RUNNING", "batch", 50, 0, 0, 1.0, None)
        time.sleep(2.5)  # two heartbeats with nothing to run
        assert _worker(rt.db)[6] > first_seen
    finally:
        db_url = rt.settings.state_database_url
        stop_runtime()
    from cfr_v2.state import Database

    db = Database(db_url, max_connections=1)
    try:
        state, *_, busy, _, _, stopped_at = _worker(db)
        assert (state, busy) == ("STOPPED", 0) and stopped_at is not None
    finally:
        db.close()


def test_a_submit_only_process_is_no_worker(runtime_settings, store):
    rt = start_runtime(runtime_settings, store, listen_lanes=())
    try:
        assert _worker(rt.db) is None
    finally:
        stop_runtime()


def test_each_claim_is_an_attempt_that_says_how_it_ended(running):
    from cfr_v2.llm import ModelRateLimitedError

    calls = []

    def rate_limited_once(inp: StageInput) -> StageOutput:
        calls.append(inp.case_run_id)
        if len(calls) == 1:
            raise ModelRateLimitedError("c02.pass1: rate_limited", retry_after_sec=0.1)
        return placeholder_handler(inp)

    running.handlers = {**running.handlers, "c02.pass1": rate_limited_once}
    _, handle = submit(make_request("attempt-1"), release_manifest_ref="spike@0")
    assert handle.get_result() == FINAL_STATE
    assert _attempts(running.db, run_id("attempt-1"), settled=2) == [
        (1, "test-executor", "batch", False, "RETRY", "ModelRateLimitedError", True),
        (2, "test-executor", "batch", False, "SUCCEEDED", None, True),
    ]


def test_a_failed_run_records_the_error_class_only(running):
    def broken(inp: StageInput) -> StageOutput:
        raise ValueError("the text of an error, which is never stored")

    running.handlers = {**running.handlers, "c03.primary_selection": broken}
    _, handle = submit(make_request("attempt-fail"), release_manifest_ref="spike@0")
    with pytest.raises(WorkflowFailedError):
        handle.get_result()
    [(attempt, _, _, _, outcome, error, _)] = _attempts(running.db, run_id("attempt-fail"), settled=1)
    assert (attempt, outcome, error) == (1, "FAILED", "ValueError")


def test_a_job_handed_back_at_shutdown_ends_released(runtime_settings, store):
    started, release = threading.Event(), threading.Event()

    def slow(inp: StageInput) -> StageOutput:
        started.set()
        release.wait(10)
        return placeholder_handler(inp)

    rt = start_runtime(runtime_settings, store)
    rt.handlers = {**rt.handlers, "c02.pass1": slow}
    try:
        submit(make_request("attempt-released"), release_manifest_ref="spike@0")
        assert started.wait(10)
        with rt.db.transaction() as tx:
            assert tx.scalar("SELECT busy FROM worker") in (0, 1)  # a beat may not have run yet
    finally:
        db_url = rt.settings.state_database_url
        stop_runtime(workflow_completion_timeout_sec=0.2)
        release.set()
    from cfr_v2.state import Database

    db = Database(db_url, max_connections=1)
    try:
        [row] = _attempts(db, run_id("attempt-released"), settled=1)
        assert row[4] == "RELEASED"
    finally:
        db.close()


def _case_run(db, rid):
    with db.transaction() as tx:
        tx.execute("INSERT INTO \"case\" (case_id, source_system, source_case_id) VALUES (%(c)s, 'test', %(c)s)",
                   {"c": f"case-{rid}"})  # fmt: skip
        tx.execute(
            "INSERT INTO case_run (case_run_id, case_id, ingestion_revision, release_manifest_ref, lane, request_ref)"
            " VALUES (%(r)s, %(c)s, 0, 'spike@0', 'batch', 'sha256:x')",
            {"r": rid, "c": f"case-{rid}"},
        )


def test_an_attempt_left_open_is_lost_when_the_job_is_claimed_again(db):
    """Its worker died: it stopped renewing the lease, so another worker could claim the job."""
    _case_run(db, "run-lost")
    with db.transaction() as tx:
        workers.claimed(tx, "gone", [ClaimedJob("run-lost", Lane.BATCH, 1, 3, queue_wait_sec=0.25)])
    with db.transaction() as tx:
        workers.claimed(tx, "taker", [ClaimedJob("run-lost", Lane.BATCH, 2, 3, reclaimed=True)])
        workers.finished(tx, ClaimedJob("run-lost", Lane.BATCH, 2, 3), "SUCCEEDED")
    assert _attempts(db, "run-lost") == [
        (1, "gone", "batch", False, "LOST", None, True),
        (2, "taker", "batch", True, "SUCCEEDED", None, True),
    ]


def test_only_an_error_class_name_is_kept(db):
    _case_run(db, "run-error")
    job = ClaimedJob("run-error", Lane.BATCH, 1, 3)
    with db.transaction() as tx:
        workers.claimed(tx, "w", [job])
        workers.finished(tx, job, "FAILED", "customer said: my card 1234")
    assert _attempts(db, "run-error")[0][4:6] == ("FAILED", None)
    with pytest.raises(ValueError, match="not an attempt outcome"), db.transaction() as tx:
        workers.finished(tx, job, "LOST")


def test_a_bookkeeping_write_that_fails_never_stops_a_case(running, monkeypatch):
    def broken(*args):
        raise RuntimeError("no worker table")

    def bad_sql(tx, *args):  # fails inside the claim's transaction: only its savepoint is undone
        tx.execute("INSERT INTO job_attempt (case_run_id) VALUES ('no such run')")

    monkeypatch.setattr(workers, "claimed", bad_sql)
    monkeypatch.setattr(workers, "finished", broken)
    monkeypatch.setattr(workers, "beat", broken)
    _, handle = submit(make_request("bookkeeping-down"), release_manifest_ref="spike@0")
    assert handle.get_result() == FINAL_STATE


def test_a_worker_whose_first_write_failed_is_recorded_by_its_heartbeat(running):
    with running.db.transaction() as tx:
        tx.execute("DELETE FROM worker")
    deadline = time.monotonic() + 5
    while _worker(running.db) is None and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _worker(running.db)[:4] == ("RUNNING", "batch,realtime", 50, 10)


def test_a_draining_worker_keeps_its_heartbeat_and_its_leases(runtime_settings, store):
    """Stopping waits for running jobs: meanwhile the worker shows STOPPING and stays fresh, and its jobs'
    leases are renewed, so no other worker takes a job that is still running."""
    started = threading.Event()

    def slow(inp: StageInput) -> StageOutput:
        started.set()
        time.sleep(runtime_settings.lease_sec * 2)  # longer than a lease
        return placeholder_handler(inp)

    rt = start_runtime(runtime_settings, store)
    rt.handlers = {**rt.handlers, "c02.pass1": slow}
    submit(make_request("draining"), release_manifest_ref="spike@0")
    assert started.wait(10)
    url, seen = rt.settings.state_database_url, []

    def watch():
        from cfr_v2.state import Database

        db = Database(url, max_connections=1)
        try:
            for _ in range(int(runtime_settings.lease_sec * 2 / 0.5)):
                time.sleep(0.5)
                seen.append(_worker(db)[0::6][:2])  # state and last seen
        finally:
            db.close()

    watcher = threading.Thread(target=watch)
    watcher.start()
    stop_runtime(workflow_completion_timeout_sec=30)
    watcher.join()
    states = {state for state, _ in seen}
    assert "STOPPING" in states
    stopping = [at for state, at in seen if state == "STOPPING"]
    assert len(set(stopping)) > 1  # the heartbeat went on while it drained
    from cfr_v2.state import Database

    db = Database(url, max_connections=1)
    try:
        with db.transaction() as tx:
            job = tx.one(
                "SELECT status, attempts FROM workflow_job WHERE case_run_id = %(r)s", {"r": run_id("draining")}
            )
        assert tuple(job) == ("SUCCEEDED", 1)  # never reclaimed
        assert [r[4] for r in _attempts(db, run_id("draining"))] == ["SUCCEEDED"]
    finally:
        db.close()
