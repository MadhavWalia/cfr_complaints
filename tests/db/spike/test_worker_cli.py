"""``python -m cfr_v2.runtime``: a worker process runs jobs queued by another
process and drains cleanly on SIGTERM."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import uuid

import pytest

from cfr_v2.intake.settings import IntakeSettings
from cfr_v2.registry import ReleaseRegistry, pin_manifest
from cfr_v2.runtime import start_runtime, stop_runtime, submit
from cfr_v2.runtime.__main__ import main
from cfr_v2.state import Database

from .conftest import REPO_ROOT, make_request, run_id, wait_for_state

pytestmark = pytest.mark.db


@pytest.fixture
def stores_url(admin_available):
    """A stores database where the default release's procedure and CHC stores read as complete: the worker
    checks them before starting (LDR-0049, C07). The case has no claims, so neither store is searched."""
    from cfr_v2.stores import StoreKind, StoreRecord, StoreRecords, StoreState, setup, snapshot_store_name

    from ..conftest import _url_for, admin_execute

    name = f"cfr_stores_test_{uuid.uuid4().hex[:8]}"
    url = _url_for(name)
    setup(url)
    release = ReleaseRegistry(REPO_ROOT / "registry").load(IntakeSettings().release_id)
    db = Database(url, max_connections=1)
    try:
        for kind, snapshot in (
            (StoreKind.PROCEDURES, release.procedure_snapshot),
            (StoreKind.CHC, release.chc_snapshot),
        ):
            StoreRecords(db).create(
                StoreRecord(
                    name=snapshot_store_name(kind, snapshot),
                    kind=kind,
                    holds=snapshot,
                    embedding_model="text-embedding-3-large",
                    embedding_dimensions=3072,
                    lightrag_version="1.5.7",
                    state=StoreState.COMPLETE,
                )
            )
    finally:
        db.close()
    yield url
    admin_execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_worker_cli_runs_queued_jobs_and_stops_on_sigterm(runtime_settings, s3_settings, store, stores_url):
    rt = start_runtime(runtime_settings, store, listen_lanes=())  # submit-only, like intake
    try:
        # The real worker runs C02, whose Pass 2 reads the run's pinned manifest; pin one as intake does.
        # It must match the code's stages, or the worker won't start (LDR-0022). The case has no
        # transcript, so it has no claims and routing never opens its store.
        manifest = ReleaseRegistry(REPO_ROOT / "registry").load(IntakeSettings().release_id)
        submit(make_request("cli-1"), release_manifest_ref=pin_manifest(manifest, store=store, db=rt.db))
    finally:
        stop_runtime()

    proc = _worker(runtime_settings, s3_settings, stores_url=stores_url)
    try:
        wait_for_state(runtime_settings.state_database_url, [run_id("cli-1")], "EVIDENCE_READY", timeout=60)
    finally:
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0, out.decode()
    db = Database(runtime_settings.state_database_url, max_connections=1)
    try:
        with db.transaction() as tx:  # stopped on SIGTERM, and its claim recorded (LDR-0054)
            assert tx.all("SELECT state, busy, lanes FROM worker") == [("STOPPED", 0, "batch")]
            assert tx.all("SELECT outcome FROM job_attempt") == [("SUCCEEDED",)]
    finally:
        db.close()


def test_worker_cli_stops_by_itself_at_its_limit(runtime_settings, s3_settings, store, stores_url):
    rt = start_runtime(runtime_settings, store, listen_lanes=())
    try:
        manifest = ReleaseRegistry(REPO_ROOT / "registry").load(IntakeSettings().release_id)
        pinned = pin_manifest(manifest, store=store, db=rt.db)
        for case in ("limit-1", "limit-2", "limit-3"):
            submit(make_request(case), release_manifest_ref=pinned)
    finally:
        stop_runtime()

    proc = _worker(runtime_settings, s3_settings, stores_url=stores_url, limit=["--max-cases", "2"])
    out, _ = proc.communicate(timeout=90)  # no signal sent
    assert proc.returncode == 0 and b"limit reached" in out, out.decode()
    db = Database(runtime_settings.state_database_url, max_connections=1)
    try:
        with db.transaction() as tx:
            counts = dict(tx.all("SELECT status, count(*) FROM workflow_job GROUP BY 1"))
    finally:
        db.close()
    assert counts == {"SUCCEEDED": 2, "QUEUED": 1}


@pytest.mark.parametrize("args", [[], ["--max-queued", "5"], ["--no-limit", "--max-cases", "5"], ["--max-cases", "0"]])
def test_worker_cli_needs_a_limit_or_a_deliberate_none(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2 and "--max-cases" in capsys.readouterr().err


def test_worker_cli_refuses_to_start_on_runs_of_an_older_release(runtime_settings, s3_settings, store):
    """Queued runs pinned to a release whose stage versions differ from the code's are never run:
    on 2026-11-10 thousands went through C02 and C03, then failed at routing (LDR-0022)."""
    rt = start_runtime(runtime_settings, store, listen_lanes=())
    try:
        manifest = ReleaseRegistry(REPO_ROOT / "registry").load("cfr-v2-phase-d")
        submit(make_request("cli-old"), release_manifest_ref=pin_manifest(manifest, store=store, db=rt.db))
    finally:
        stop_runtime()

    proc = _worker(runtime_settings, s3_settings)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 2, out.decode()
    text = out.decode()
    # Only digit-free parts: with ee-logging's redaction on, digits in a log line may be masked
    # ("cfr-v***-phase-d", "c***.routing"), so the full release id and task id can't be matched.
    for part in ("-phase-d", ".routing", "doesn't match this code", "not starting"):
        assert part in text, text
    db = Database(runtime_settings.state_database_url, max_connections=1)
    try:
        with db.transaction() as tx:
            status = tx.scalar("SELECT status FROM workflow_job WHERE case_run_id = %(r)s", {"r": run_id("cli-old")})
    finally:
        db.close()
    assert status == "QUEUED"  # untouched


def _worker(
    runtime_settings, s3_settings, *, stores_url: str | None = None, limit: list[str] | None = None
) -> subprocess.Popen:
    env = os.environ | {
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "CFR_STATE_DATABASE_URL": runtime_settings.state_database_url,
        "CFR_QUEUE_POLLING_INTERVAL_SEC": "0.1",
        "S3_ENDPOINT": s3_settings.endpoint_url,
        "REGION_NAME": "us-east-1",
        "S3_ACCESSKEY": s3_settings.credentials.access_key,
        "S3_SECRET": s3_settings.credentials.secret_key,
        "CFR_ARTIFACT_BUCKET": s3_settings.bucket,
        "CFR_RESTRICTED_ARTIFACT_BUCKET": s3_settings.restricted_bucket,
    }
    if stores_url:
        env["CFR_STORES_DATABASE_URL"] = stores_url
    env.pop("CFR_OTLP_ENDPOINT", None)
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "cfr_v2.runtime",
            "--lanes",
            "batch",
            "--drain-timeout",
            "5",
            *(limit or ["--no-limit"]),
        ],
        env=env,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


@pytest.mark.parametrize("lanes", ["bogus", ","])
def test_worker_cli_rejects_bad_lanes(lanes):
    with pytest.raises(SystemExit) as exc:
        main(["--lanes", lanes])
    assert exc.value.code == 2
