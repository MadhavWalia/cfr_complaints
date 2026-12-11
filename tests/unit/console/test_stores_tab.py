"""The Stores area (LDR-0049): a tab per kind of store, its stores in Postgres and its commands; adding
procedure documents. The stores database is stood in for: the reads are store_view.read's."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cfr_v2.console import store_view
from cfr_v2.console.app import create_app
from cfr_v2.console.commands import BY_ID, Context
from cfr_v2.console.jobs import Job, JobStatus
from cfr_v2.console.settings import ConsoleSettings
from cfr_v2.stores import StoreKind, StoreRecord, StoreState

A = "sha256:" + "a" * 64


def _job(command, summary=None):
    return Job(
        "20261125-110000-aaaa", command, "A job", ("x",), JobStatus.DONE, "2026-11-25T11:00:00+00:00", summary=summary
    )


def _summary(name, holds, kind, state=StoreState.COMPLETE, **counts):
    from datetime import UTC, datetime

    record = StoreRecord(
        name=name,
        kind=kind,
        holds=holds,
        embedding_model="text-embedding-3-large",
        embedding_dimensions=3072,
        lightrag_version="1.5.7",
        state=state,
        fingerprint="sha256:" + "c" * 64,
        updated_at=datetime(2026, 12, 11, 9, tzinfo=UTC),
    )
    return SimpleNamespace(record=record, documents=counts.get("documents", 58), failed=counts.get("failed", 0),
                           chunks=counts.get("chunks", 1382))  # fmt: skip


@pytest.fixture
def root(tmp_path):
    (tmp_path / "registry" / "releases").mkdir(parents=True)
    (tmp_path / "registry" / "releases" / "cfr-v2-x.yaml").write_text(
        f"release_id: cfr-v2-x\nprocedure_snapshot: '{A}'\n"
    )
    return tmp_path


@pytest.fixture
def client(root, tmp_path_factory):
    env = dict(os.environ) | {"CFR_STATE_DATABASE_URL": "postgresql://x@127.0.0.1:1/x", "CFR_RELEASE_ID": "cfr-v2-x"}
    app = create_app(ConsoleSettings(repo_root=root, workspace=tmp_path_factory.mktemp("ws"), env=env))
    return app, TestClient(app, base_url="http://127.0.0.1:8765")


def test_each_tab_lists_its_stores_with_what_pins_them(client, monkeypatch):
    _, browser = client
    found = {
        "procedures": [
            _summary("cfr_procedures_aaaaaaaaaaaa", A, StoreKind.PROCEDURES),
            _summary(
                "cfr_procedures_bbbbbbbbbbbb",
                "sha256:" + "b" * 64,
                StoreKind.PROCEDURES,
                state=StoreState.APPENDING,
                failed=2,
            ),
        ],
        "chc": [_summary("chc_1", "AILN GraphRAG store chc", StoreKind.CHC, documents=8207, chunks=12758)],
    }
    monkeypatch.setattr(store_view, "read", lambda env, kind: (found.get(kind, []), None))
    page = browser.get("/stores/procedures").text
    assert 'aria-current="page">Procedures</a>' in page and 'href="/stores/chc"' in page
    assert '<span class="mono">cfr_procedures_aaaaaaaaaaaa</span>' in page and "cfr-v2-x" in page  # pinned by
    assert '<span class="badge caution">Appending</span>' in page and "2 not processed" in page
    assert "cccccccccccc…" in page and "text-embedding-3-large" in page and "3,072 dimensions" in page
    assert "1,382 chunks" in page
    assert 'id="procedures.snapshot"' in page and 'id="stores.build"' in page  # the PDF steps, then the store's
    chc = browser.get("/stores/chc").text
    assert '<span class="mono">chc_1</span>' in chc and "8,207" in chc and 'id="stores.delete_chc"' in chc
    assert 'id="stores.build"' not in chc
    amex = browser.get("/stores/amex_policies").text
    assert "No stores" in amex and "business team" in amex


def test_a_tab_says_when_the_stores_database_cant_be_read(client, monkeypatch):
    _, browser = client
    monkeypatch.setattr(store_view, "read", lambda env, kind: ([], "can't read the stores database (OperationalError)"))
    page = browser.get("/stores/chc").text
    assert "The stores can't be listed" in page and "OperationalError" in page


def test_adding_documents_deletes_the_uploads_and_leaves_out_by_line(root):
    values = {"pdfs": [Path("inputs/New Procedure.pdf")], "previous": A, "leave_out": ("Other Procedure.pdf",)}
    argv = BY_ID["procedures.add"].args(values, root)
    assert argv[:3] == ["snapshot", "--add-to", A] and "inputs/New Procedure.pdf" in argv
    assert argv[argv.index("--leave-out") + 1] == "Other Procedure.pdf"
    assert "--undated" in argv and "--delete-after" in argv
    field = next(f for f in BY_ID["procedures.add"].fields if f.name == "leave_out")
    ctx = Context(root=root, env={}, done_jobs=lambda command: [])
    assert field.parse("Other Procedure.pdf\n Example, Aug'26.pdf \n", ctx) == (
        "Other Procedure.pdf",
        "Example, Aug'26.pdf",
    )


def test_uploaded_pdfs_go_to_the_snapshot_command(client, tmp_path_factory, monkeypatch):
    app, browser = client
    started = {}

    def start(command_id, title, argv, **kwargs):
        folder = tmp_path_factory.mktemp("job")
        (folder / "inputs").mkdir()
        started["argv"] = list(argv(folder))
        return _job(command_id)

    monkeypatch.setattr(app.state.runner, "start", start)
    page = browser.get("/stores/procedures").text
    csrf = page.split('name="csrf" value="')[1].split('"')[0]
    response = browser.post(
        "/commands/procedures.add",
        data={"csrf": csrf, "previous": A, "leave_out": "Old Procedure.pdf"},
        files=[
            ("pdfs", ("One Procedure.pdf", BytesIO(b"%PDF-1.4 one"), "application/pdf")),
            ("pdfs", ("Two Procedure.pdf", BytesIO(b"%PDF-1.4 two"), "application/pdf")),
        ],
        follow_redirects=False,
    )
    assert response.status_code == 303
    argv = started["argv"]
    assert [Path(a).name for a in argv if a.endswith(".pdf") and "/" in a] == ["One Procedure.pdf", "Two Procedure.pdf"]
    assert argv[argv.index("--leave-out") + 1] == "Old Procedure.pdf"
