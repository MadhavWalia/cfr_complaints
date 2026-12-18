"""The command catalogue (LDR-0023 step 3): form values become the terminal's exact arguments, bad
values come back named, and every area's forms render and run."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from cfr_v2.console import commands
from cfr_v2.console.app import AREAS, create_app
from cfr_v2.console.commands import BY_ID, CATALOGUE, Context, FormError
from cfr_v2.console.jobs import Job, JobStatus
from cfr_v2.console.settings import ConsoleSettings

REPO = Path(__file__).resolve().parents[3]


def _args(command_id: str, form: dict, ctx: Context, folder: Path) -> list[str]:
    command = BY_ID[command_id]
    argv = command.argv(command.parse(form, ctx), folder)
    assert argv[:3] == [sys.executable, "-m", command.module]
    return argv[3:]


def _store(name, holds, state="complete", kind="procedures", documents=2):
    from cfr_v2.stores import StoreKind, StoreRecord, StoreState

    record = StoreRecord(
        name=name,
        kind=StoreKind(kind),
        holds=holds,
        embedding_model="text-embedding-3-large",
        embedding_dimensions=3072,
        lightrag_version="1.5.7",
        state=StoreState(state),
        lineage={"copied_from": "cfr_procedures_built"} if state == "appending" else {},
    )
    return SimpleNamespace(record=record, documents=documents, failed=0, chunks=documents * 10)


@pytest.fixture(autouse=True)
def stores(monkeypatch):
    """The stores in Postgres, as the forms see them (store_records reads the stores database)."""
    found = [
        _store("cfr_procedures_built", "sha256:built"),
        _store("chc_1", "help-center articles, copied", kind="chc"),
    ]
    monkeypatch.setattr(commands, "store_records", lambda ctx: found)
    return found


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "config" / "verticals").mkdir(parents=True)
    (tmp_path / commands.VERTICALS_DOCUMENT).write_text("verticals")
    (tmp_path / "registry" / "releases").mkdir(parents=True)
    (tmp_path / "registry" / "releases" / "cfr-v2-phase-d.yaml").write_text("")
    snap = Job(
        "20261112-110000-bbbb",
        "procedures.snapshot",
        "Snapshot",
        ("x",),
        JobStatus.DONE,
        "2026-11-12T11:00:00+00:00",
        summary="sha256:new",
    )
    done = {"procedures.snapshot": [snap]}
    return Context(
        root=tmp_path,
        env={},
        done_jobs=lambda command: done.get(command, []),
        outputs=lambda job_id: tmp_path / "jobs" / job_id / "outputs",
    )


def test_the_catalogue_is_well_formed():
    areas = {path[1:] for path, _ in AREAS}
    assert len(BY_ID) == len(CATALOGUE)
    # commands that moved keep their ids, so earlier jobs still open and run again (LDR-0049)
    moved = {"stores": {"stores", "procedures", "chc"}, "releases": {"procedures"}}
    for command in CATALOGUE:
        assert command.id.split(".")[0] in moved.get(command.area, {command.area}) and command.area in areas
        assert command.effect.endswith(".") and command.action
        assert len({f.name for f in command.fields}) == len(command.fields)


def test_intake_commands(ctx, tmp_path):
    out = str(tmp_path / "outputs" / "missing.txt")
    assert _args("intake.window", {"start_date": "2026-09-01", "end_date": "2026-09-07"}, ctx, tmp_path) == [
        "--start-date", "2026-09-01", "--end-date", "2026-09-07",
    ]  # fmt: skip
    with pytest.raises(FormError, match="To: on or after From"):
        BY_ID["intake.window"].parse({"start_date": "2026-09-07", "end_date": "2026-09-01"}, ctx)
    sheet = tmp_path / "inputs" / "cases.xlsx"
    values = BY_ID["intake.case_list"].parse({"cases": SimpleNamespace(filename="cases.xlsx"), "sheet": "Q3"}, ctx)
    values["cases"] = sheet  # saved by the console before the arguments are built
    assert BY_ID["intake.case_list"].argv(values, tmp_path)[3:] == [
        "--case-nos-from", str(sheet), "--column", "case_no", "--sheet", "Q3", "--missing-out", out,
    ]  # fmt: skip
    with pytest.raises(FormError, match="Spreadsheet: choose a file"):
        BY_ID["intake.case_list"].parse({"cases": SimpleNamespace(filename="")}, ctx)
    assert _args("intake.synthetic", {"count": "3", "seed": "9"}, ctx, tmp_path) == ["--synthetic", "3", "--seed", "9"]
    assert BY_ID["intake.synthetic"].describe({"count": 3, "seed": 9}) == "Intake · 3 synthetic cases, seed 9"
    with pytest.raises(FormError, match="Cases: at least 1. Seed: a whole number"):
        BY_ID["intake.synthetic"].parse({"count": "0", "seed": "x"}, ctx)
    assert _args("intake.sql", {"by_case_no": "on"}, ctx, tmp_path) == ["--print-sql", "--case-nos-from", "cases.xlsx"]
    assert _args("intake.sql", {}, ctx, tmp_path) == ["--print-sql"]


def test_procedures_commands_take_paths_and_the_store_commands_read_postgres(ctx, tmp_path, stores):
    pdfs = str(tmp_path / "pdfs")
    assert _args("procedures.inspect", {"folder": "pdfs"}, ctx, tmp_path) == [
        "inspect", pdfs, "--out", str(tmp_path / "outputs" / "inspect.json"),
    ]  # fmt: skip
    with pytest.raises(FormError, match="PDF folder: no folder at nowhere"):
        BY_ID["procedures.inspect"].parse({"folder": "nowhere"}, ctx)
    assert _args("procedures.snapshot", {"folder": pdfs, "previous": "sha256:old"}, ctx, tmp_path) == [
        "snapshot", pdfs, "--previous", "sha256:old",
    ]  # fmt: skip
    # a build defaults to the newest snapshot made here; it starts a store, or resumes one building
    assert _args("stores.build", {}, ctx, tmp_path) == ["build", "sha256:new", "--concurrency", "16"]
    with pytest.raises(FormError, match="its store, cfr_procedures_built, is complete. A build makes a new one only"):
        BY_ID["stores.build"].parse({"snapshot": "sha256:built"}, ctx)
    stores.append(_store("cfr_procedures_new", "sha256:new", state="building"))
    assert _args("stores.build", {"snapshot": "sha256:new"}, ctx, tmp_path)[1] == "sha256:new"  # resumes
    with pytest.raises(FormError, match="Snapshot: a ref such as sha256"):
        BY_ID["stores.build"].parse({"snapshot": "../etc"}, ctx)
    # a search needs the snapshot's store complete
    search = {"query": "fee after cancel", "snapshot": "sha256:built", "text": "on"}
    assert _args("stores.search", search, ctx, tmp_path) == [
        "search", "sha256:built", "fee after cancel", "--limit", "8", "--text",
    ]  # fmt: skip
    with pytest.raises(FormError, match="cfr_procedures_new, is building: finish it first"):
        BY_ID["stores.search"].parse(search | {"snapshot": "sha256:new"}, ctx)
    with pytest.raises(FormError, match="it has no store. Build it, or append it to an earlier one, first"):
        BY_ID["stores.search"].parse(search | {"snapshot": "sha256:" + "e" * 64}, ctx)
    # an append plans first, from a complete earlier store to a later snapshot
    later = "sha256:" + "f" * 64
    append = {"from_ref": "sha256:built", "snapshot": later, "plan": "on"}
    assert _args("stores.append", append, ctx, tmp_path) == [
        "append", later, "--from", "sha256:built", "--plan", "--concurrency", "16",
    ]  # fmt: skip
    with pytest.raises(FormError, match="Later snapshot: that's the earlier one"):
        BY_ID["stores.append"].parse(append | {"snapshot": "sha256:built"}, ctx)
    with pytest.raises(FormError, match="Earlier snapshot: its store isn't complete"):
        BY_ID["stores.append"].parse(append | {"from_ref": "sha256:new"}, ctx)
    with pytest.raises(FormError, match="wasn't started from this earlier store"):
        BY_ID["stores.append"].parse(append | {"snapshot": "sha256:new"}, ctx)  # cfr_procedures_new is a build


def test_the_chc_tab_has_the_procedures_steps_for_articles(ctx, tmp_path, stores):
    """LDR-0050: inspect, extraction trial, snapshot, add, then build, append, search and delete, all on
    the CHC tab, over CHC snapshots and their cfr_chc_ stores only."""
    tab = [c.id for c in commands.for_area("stores") if c.group == "chc"]
    assert tab == [
        "chc.inspect", "chc.extract", "chc.snapshot", "chc.add",
        "stores.build_chc", "stores.append_chc", "stores.search_chc", "stores.delete_chc",
    ]  # fmt: skip
    (tmp_path / "articles").mkdir()
    articles = str(tmp_path / "articles")
    assert _args("chc.inspect", {"folder": "articles"}, ctx, tmp_path) == [
        "inspect", articles, "--out", str(tmp_path / "outputs" / "inspect.json"),
    ]  # fmt: skip
    assert _args("chc.extract", {"folder": "articles"}, ctx, tmp_path) == [
        "extract", articles, "--out", str(tmp_path / "outputs" / "extract"),
    ]  # fmt: skip
    with pytest.raises(FormError, match="Article folder: no folder at nowhere"):
        BY_ID["chc.snapshot"].parse({"folder": "nowhere"}, ctx)
    assert _args("chc.snapshot", {"folder": articles, "previous": "sha256:chcold"}, ctx, tmp_path) == [
        "snapshot", articles, "--previous", "sha256:chcold",
    ]  # fmt: skip
    values = BY_ID["chc.add"].parse(
        {"files": [SimpleNamespace(filename="late.json")], "previous": "sha256:chcold", "leave_out": "u1\nu2"}, ctx
    )
    values["files"] = [tmp_path / "inputs" / "late.json"]  # saved by the console before the arguments are built
    assert BY_ID["chc.add"].argv(values, tmp_path)[3:] == [
        "add", "sha256:chcold", str(tmp_path / "inputs" / "late.json"),
        "--leave-out", "u1", "--leave-out", "u2", "--delete-after",
    ]  # fmt: skip

    # the store commands see CHC stores only: a procedure snapshot's store is no CHC store
    with pytest.raises(FormError, match="it has no store"):
        BY_ID["stores.search_chc"].parse({"query": "late fee", "snapshot": "sha256:built"}, ctx)
    stores.append(_store("cfr_chc_built", "sha256:chcbuilt", kind="chc"))
    assert _args("stores.search_chc", {"query": "late fee", "snapshot": "sha256:chcbuilt"}, ctx, tmp_path) == [
        "search", "sha256:chcbuilt", "late fee", "--limit", "8",
    ]  # fmt: skip
    assert BY_ID["stores.search_chc"].module == "cfr_v2.chc"
    with pytest.raises(FormError, match="its store, cfr_chc_built, is complete. A build makes a new one only"):
        BY_ID["stores.build_chc"].parse({"snapshot": "sha256:chcbuilt"}, ctx)
    later = "sha256:" + "c" * 64
    assert _args("stores.append_chc", {"from_ref": "sha256:chcbuilt", "snapshot": later}, ctx, tmp_path) == [
        "append", later, "--from", "sha256:chcbuilt", "--concurrency", "16",
    ]  # fmt: skip
    with pytest.raises(FormError, match="Earlier snapshot: its store isn't complete"):
        BY_ID["stores.append_chc"].parse({"from_ref": "sha256:built", "snapshot": later}, ctx)
    choices = dict(BY_ID["stores.build_chc"].fields[0].choices(ctx))
    assert list(choices) == ["sha256:chcbuilt"]  # chc_1 holds a label, not a snapshot; no procedure snapshots

    # a finished build goes on to a release that pins it, for C07
    argv = ("python", "-m", "cfr_v2.stores", "build", later, "--concurrency", "16")
    build = Job("20261217-130000-aaaa", "stores.build_chc", "Build", argv, JobStatus.DONE, "2026-12-17T13:00:00+00:00")
    links = dict(BY_ID["stores.build_chc"].next_links(build))
    assert links["Make a release with this snapshot"] == f"/releases?chc_snapshot=sha256%3A{'c' * 64}#new-release"


def test_only_stores_no_release_pins_can_be_deleted(ctx, tmp_path):
    assert "stores.import" not in BY_ID  # folder stores are gone (LDR-0049 step 7)
    (tmp_path / "registry" / "releases" / "cfr-v2-phase-x.yaml").write_text(
        (REPO / "registry" / "releases" / "cfr-v2-phase-i.yaml").read_text().replace("cfr-v2-phase-i", "cfr-v2-phase-x")
    )
    chc = dict(BY_ID["stores.delete_chc"].fields[0].choices(ctx))
    procedures = dict(BY_ID["stores.delete_procedures"].fields[0].choices(ctx))
    assert list(chc) == ["chc_1"] and list(procedures) == ["cfr_procedures_built"]  # phase x pins another snapshot
    with pytest.raises(FormError, match="Tick “Delete chc_1 for good”"):
        BY_ID["stores.delete_chc"].parse({"store": "chc_1"}, ctx)
    assert _args("stores.delete_chc", {"store": "chc_1", "confirm": "on"}, ctx, tmp_path) == [
        "delete",
        "chc_1",
        "--yes",
    ]


def test_the_snapshot_starts_as_the_current_releases():
    ctx = Context(REPO, {"CFR_RELEASE_ID": "cfr-v2-phase-e"}, lambda command: [], lambda job_id: REPO)
    pinned = commands.ReleaseRegistry(REPO / "registry").load("cfr-v2-phase-e").procedure_snapshot
    assert pinned and BY_ID["stores.search"].fields[1].initial(ctx) == pinned
    assert BY_ID["stores.build"].fields[0].initial(ctx) == pinned  # no snapshot made here yet
    assert commands._release_snapshot(Context(REPO, {"CFR_RELEASE_ID": "nope"}, ctx.done_jobs, ctx.outputs)) is None


def test_routing_commands(ctx, tmp_path):
    assert _args("routing.publish", {}, ctx, tmp_path) == [
        "publish-verticals", str(tmp_path / commands.VERTICALS_DOCUMENT),
    ]  # fmt: skip
    assert "routing.backfill" not in BY_ID  # retired: re-run from Routing on Cases instead (LDR-0045)


def test_evaluation_review_and_system_commands(ctx, tmp_path):
    out = tmp_path / "outputs"
    today = date.today().isoformat()
    release = {"release": "cfr-v2-phase-d"}
    assert _args("evaluation.routing_export", release, ctx, tmp_path) == [
        "export", "routing", "--release", "cfr-v2-phase-d", "--out", str(out / f"routing_review_cfr-v2-phase-d_{today}.xlsx"),
    ]  # fmt: skip
    sample = _args(
        "evaluation.pass1_export",
        release | {"which": "sample", "sample": "50", "seed": "7", "admitted_from": "2026-11-01"},
        ctx,
        tmp_path,
    )
    assert sample[:9] == [
        "export",
        "pass1",
        "--release",
        "cfr-v2-phase-d",
        "--admitted-from",
        "2026-11-01",
        "--sample",
        "50",
        "--seed",
    ]
    listed = " ".join(f"GC-{i}" for i in range(12))
    chosen = _args(
        "evaluation.selection_export", release | {"which": "chosen", "case_nos": listed, "sample": "50"}, ctx, tmp_path
    )
    assert (
        chosen[4:8] == ["--case-no", "GC-0", "--case-no", "GC-1"] and "--sample" not in chosen
    )  # only the mode's fields
    assert "--case-no" not in _args(
        "evaluation.intake_export", release | {"case_nos": listed}, ctx, tmp_path
    )  # mode: all
    with pytest.raises(FormError, match="Case numbers: 2 given; between 10 and 500"):
        BY_ID["evaluation.pass2_export"].parse(release | {"which": "chosen", "case_nos": "A B"}, ctx)
    with pytest.raises(FormError, match="Chosen cases: type the case numbers or choose a file, not both"):
        BY_ID["evaluation.pass2_export"].parse(release | {"which": "chosen"}, ctx)
    with pytest.raises(FormError, match="How many: at least 10"):
        BY_ID["evaluation.pass2_export"].parse(release | {"which": "sample", "sample": "5"}, ctx)
    with pytest.raises(FormError, match="Admitted to: on or after Admitted from"):
        BY_ID["evaluation.pass2_export"].parse(
            release | {"admitted_from": "2026-11-02", "admitted_to": "2026-11-01"}, ctx
        )
    with pytest.raises(FormError, match="Reviewed workbook: choose a file"):
        BY_ID["evaluation.routing_score"].parse({}, ctx)
    book = SimpleNamespace(filename="r.xlsx")
    assert _args("evaluation.routing_score", {"workbook": book}, ctx, tmp_path)[:2] == ["score", "routing"]
    assert BY_ID["evaluation.routing_score"].page == "/evaluation/routing"
    assert _args("system.worker", {"max_queued": "25"}, ctx, tmp_path) == [
        "--lanes", "batch,realtime", "--max-cases", "10", "--max-queued", "25", "--drain-timeout", "30",
    ]  # fmt: skip
    assert _args("system.worker", {"max_cases": "3", "max_calls": "90"}, ctx, tmp_path)[2:6] == [
        "--max-cases", "3", "--max-calls", "90",
    ]  # fmt: skip
    assert BY_ID["system.worker"].long_running
    assert _args("system.smoke", {"check": "embeddings-load"}, ctx, tmp_path) == ["--embeddings-load"]
    assert _args("system.migrate", {}, ctx, tmp_path) == []
    assert _args("system.tests", {}, ctx, tmp_path) == ["-q", "tests/unit", "tests/telemetry"]


def test_summaries_read_what_the_command_printed(tmp_path):
    (tmp_path / "outputs" / "c02_trial").mkdir(parents=True)
    (tmp_path / "log.txt").write_text(
        "[1/2] a.pdf\n\nsnapshot: sha256:abc\n========= 581 passed, 59 skipped in 31.20s =========\n"
    )
    assert BY_ID["procedures.snapshot"].summarize(tmp_path, 0) == "sha256:abc"
    assert BY_ID["system.tests"].summarize(tmp_path, 0) == "581 passed, 59 skipped in 31.20s"
    (tmp_path / "log.txt").write_text(
        "1,204 cases exported, 3,310 rows, to r.xlsx\nCorrect vertical 87.4% (n = 412, 84.0%–90.4%)\n"
    )
    assert BY_ID["evaluation.routing_export"].summarize(tmp_path, 0) == "1,204 cases exported, 3,310 rows"
    assert BY_ID["evaluation.routing_score"].summarize(tmp_path, 0) == "Correct vertical 87.4% (n = 412, 84.0%–90.4%)"


def _wait(runner, job_id: str, timeout: float = 30.0) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = runner.get(job_id)
        if job.finished:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} still running")


@pytest.fixture
def console(tmp_path):
    env = dict(os.environ) | {
        "CFR_RELEASE_ID": "cfr-v2-phase-e",
        "CFR_STATE_DATABASE_URL": "postgresql://x@127.0.0.1:1/x",
    }
    app = create_app(ConsoleSettings(repo_root=REPO, workspace=tmp_path, env=env))
    return app, TestClient(app, base_url="http://127.0.0.1:8765")


def test_every_area_renders_its_forms(console):
    _, client = console
    for path, _ in AREAS:
        assert client.get(path).status_code == 200, path
    system = client.get("/system").text
    assert "Queue" in system and "Start the Worker" in system and "Can't read the state database" in system
    for tab in ("intake", "pass1", "pass2", "selection", "routing", "verification", "planning"):
        assert client.get(f"/evaluation/{tab}").status_code == 200, tab
    assert client.get("/evaluation/nope").status_code == 404
    assert 'id="procedures.sources_export"' in client.get("/releases").text  # Pass 2's workbook, on Releases
    procedures = client.get("/procedures", follow_redirects=False)  # LDR-0049: Procedures became Stores
    assert procedures.status_code == 301 and procedures.headers["location"] == "/stores/procedures"
    for tab, commands_shown in (
        (
            "procedures",
            ("procedures.snapshot", "stores.build", "stores.append", "stores.delete_procedures"),
        ),
        ("chc", ("stores.delete_chc",)),
        ("amex_policies", ()),
    ):
        text = client.get(f"/stores/{tab}").text
        assert all(f'id="{c}"' in text for c in commands_shown), tab
    assert client.get("/stores/nope").status_code == 404


def test_offline_commands_run_for_real_and_their_files_download(console):
    """Commands that need no database or gateway: an evidence-source export and the registry check;
    and a review export sent back with what to fix."""
    app, client = console
    csrf = app.state.csrf

    def run(command_id: str, data: dict, files=None) -> Job:
        response = client.post(
            f"/commands/{command_id}", data={"csrf": csrf, **data}, files=files, follow_redirects=False
        )
        assert response.status_code == 303, response.text
        return _wait(app.state.runner, response.headers["location"].rsplit("/", 1)[-1])

    export = run("procedures.sources_export", {"version": "evidence-sources-1"})
    assert export.status is JobStatus.DONE
    assert [name for name, _ in app.state.runner.files(export.id, "outputs")] == ["evidence-sources-1.xlsx"]
    assert run("procedures.sources_check", {}).status is JobStatus.DONE

    bad = client.post(
        "/commands/evaluation.routing_export", data={"csrf": csrf, "release": "cfr-v2-phase-e", "which": "chosen"}
    )
    assert bad.status_code == 422 and "Chosen cases: type the case numbers or choose a file" in bad.text
    assert 'aria-current="page">Routing</a>' in bad.text  # sent back to its own tab

    # a job's files are deleted with it
    assert client.post(f"/jobs/{export.id}/delete", data={"csrf": csrf}, follow_redirects=False).status_code == 303
    assert client.get(f"/jobs/{export.id}").status_code == 404
    assert client.post(f"/jobs/{export.id}/delete").status_code == 403  # no token


def test_snapshots_are_offered_with_where_they_were_seen_and_their_store(ctx, tmp_path):
    (tmp_path / "registry" / "releases" / "cfr-v2-phase-x.yaml").write_text("procedure_snapshot: sha256:built\n")
    choices = dict(commands.known_snapshots(ctx))
    assert list(choices) == ["sha256:new", "sha256:built"]
    assert "taken" in choices["sha256:new"] and choices["sha256:new"].endswith("no store")
    assert "pinned by cfr-v2-phase-x" in choices["sha256:built"] and choices["sha256:built"].endswith("store complete")
    # "Another ref…" reads the typed one; a ref must look like one
    form = {"snapshot": commands.OTHER, "snapshot_other": "sha256:new"}
    assert BY_ID["stores.build"].parse(form, ctx)["snapshot"] == "sha256:new"
    with pytest.raises(FormError, match="Snapshot: a ref such as sha256"):
        BY_ID["stores.build"].parse({"snapshot": "latest"}, ctx)


def test_a_finished_job_links_to_what_usually_follows(ctx):
    snapshot = Job("20261112-121420-9af6", "procedures.snapshot", "Snapshot", ("x",), JobStatus.DONE,
                   "2026-11-12T12:14:20+00:00", summary="sha256:" + "b" * 64)  # fmt: skip
    (label, href), (preview, _) = BY_ID["procedures.snapshot"].next_links(snapshot)
    assert (label, preview) == ("Build its store", "Plan appending it to a store")
    assert href == f"/stores/procedures?fill=stores.build&from={snapshot.id}&snapshot=sha256%3A{'b' * 64}#stores.build"
    argv = ("python", "-m", "cfr_v2.stores", "build", "sha256:" + "b" * 64, "--concurrency", "16")
    build = Job("20261112-130000-aaaa", "stores.build", "Build", argv, JobStatus.DONE, "2026-11-12T13:00:00+00:00")
    links = dict(BY_ID["stores.build"].next_links(build))
    assert links["Make a release with this snapshot"] == f"/releases?snapshot=sha256%3A{'b' * 64}#new-release"
    assert BY_ID["stores.build"].next_links(replace(build, status=JobStatus.FAILED)) == []  # only when done
    plan = Job("20261112-150000-dddd", "stores.append", "Append · plan", ("--plan",), JobStatus.DONE,
               "2026-11-12T15:00:00+00:00", form={"snapshot": "sha256:x", "from_ref": "sha256:y", "plan": "on"})  # fmt: skip
    [(label, href)] = BY_ID["stores.append"].next_links(plan)
    assert label == "Append them" and href.startswith("/stores/procedures?fill=stores.append") and "plan=" not in href
    preview = Job("20261112-140000-cccc", "cases.rerun", "Re-run · preview", ("--count-only",), JobStatus.DONE,
                  "2026-11-12T14:00:00+00:00", form={"stage": "c04.routing", "count_only": "on"})  # fmt: skip
    [(label, href)] = BY_ID["cases.rerun"].next_links(preview)
    assert label == "Re-run them" and href.startswith("/cases?fill=cases.rerun") and "count_only=#" in href
    assert [l for l, _ in BY_ID["cases.rerun"].next_links(replace(preview, argv=("--stage",)))] == ["Start a worker"]


def test_every_command_says_what_it_does_and_counts_calls_where_it_can(ctx, tmp_path):
    for command in CATALOGUE:
        assert all(tag in commands.TAGS for tag in command.tags), command.id
        if "calls gpt-5" not in command.tags:
            assert "calls the models" not in command.effect, command.id
    assert set(BY_ID["stores.build"].tags) == {"calls gpt-5", "long-running"}
    assert BY_ID["stores.build"].estimate(ctx) is None  # no snapshot log to count sections from
    log = tmp_path / "jobs" / "20261112-110000-bbbb" / "log.txt"
    log.parent.mkdir(parents=True)
    log.write_text("35 distinct files\ncurrent: 2,016 pages; 1,844 sections; 3,508,141 characters\n")
    build = BY_ID["stores.build"].estimate(ctx)
    assert build.calls == 5532 and build.render().startswith("About 5,532 gpt-5 calls for the newest snapshot: 1,844")


def test_number_fields_are_steppers_and_uploads_are_split_buttons(console):
    from cfr_v2.console.commands import Field

    assert Field("n", "N", "int", minimum=1, maximum=500).stepper
    assert Field("n", "N", "int", minimum=1).stepper  # unbounded: minus stops at the minimum only
    assert Field("x", "X", "float").stepper
    assert not Field("t", "T").stepper
    _, client = console
    page = client.get("/evaluation/routing").text
    assert "data-stepper" in page and 'step="10"' in page and "Between 10 and 500." in page
    assert 'aria-label="Increase How many"' in page
    assert "data-upload" in page and "Choose File</button>" in page and "Remove File" in page
    assert "Accepts .xlsx." in page
    assert 'step="any"' in client.get("/system").text  # a float with no step of its own


def test_dropdowns_are_single_select_panels(console):
    _, client = console
    page = client.get("/evaluation/routing").text
    assert "<select" not in page
    assert '<details class="ms single">' in page and 'role="radiogroup"' in page
    assert 'type="radio"' in page


def test_date_fields_are_text_with_the_calendar_button(console):
    _, client = console
    page = client.get("/intake").text
    assert 'type="date"' not in page  # the browser's picker is replaced by the console's calendar
    assert 'pattern="\\d{4}-\\d{2}-\\d{2}"' in page and "(YYYY-MM-DD)" in page
    assert 'data-datepicker data-label="a date for From" aria-label="Choose a date for From"' in page
    assert '<script type="module" src="' in page and "/static/datepicker.js?v=" in page
