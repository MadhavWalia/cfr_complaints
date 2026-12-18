"""The stores database (LDR-0049): setup, store records, and LightRAG on its Postgres storages.

Needs the docker-compose Postgres with pgvector (``pgvector/pgvector:0.8.0-pg16``).
"""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
import uuid

import numpy as np
import pytest

from cfr_v2.state import Database
from cfr_v2.stores import (
    STORAGES,
    StoreExistsError,
    StoreKind,
    StoreNotFoundError,
    StoreRecord,
    StoreRecords,
    StoreState,
    setup,
)
from cfr_v2.stores import settings as store_settings
from tests.unit.procedures.conftest import fresh_lightrag_state  # noqa: F401 - an autouse fixture

from .conftest import _url_for, admin_execute


@pytest.fixture
def stores_db(admin_available):
    """A new, empty stores database, set up; dropped afterwards."""
    name = f"cfr_stores_test_{uuid.uuid4().hex[:8]}"
    url = _url_for(name)
    report = setup(url)  # creates it
    assert report.database_created and report.vector_version
    yield url
    admin_execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_setup_creates_the_database_and_can_run_again(stores_db):
    again = setup(stores_db)
    assert not again.database_created and again.vector_version


def _record(name: str = "cfr_procedures_9fa877e80000", **more) -> StoreRecord:
    fields = {
        "name": name,
        "kind": StoreKind.PROCEDURES,
        "holds": "sha256:9fa877e8" + "0" * 56,
        "embedding_model": "text-embedding-3-large",
        "embedding_dimensions": 3072,
        "lightrag_version": "1.5.7",
        "state": StoreState.IMPORTING,
        "chunking": {"chunk_token_size": 2048, "shape": "a document per procedure, a chunk per section"},
        "lineage": {"imported_from": "lightrag_store_9fa877e80000"},
    }
    return StoreRecord(**(fields | more))


def test_store_records(stores_db):
    db = Database(stores_db, max_connections=2)
    try:
        records = StoreRecords(db)
        made = records.create(_record())
        assert made.state is StoreState.IMPORTING and not made.complete and made.created_at
        assert made.lineage == {"imported_from": "lightrag_store_9fa877e80000"}
        with pytest.raises(StoreExistsError):
            records.create(_record())
        done = records.set_state(made.name, StoreState.COMPLETE, fingerprint="sha256:abc")
        assert done.complete and done.fingerprint == "sha256:abc"
        assert records.set_state(made.name, StoreState.APPENDING).fingerprint == "sha256:abc"  # kept
        records.create(_record("chc_1", kind=StoreKind.CHC, holds="chc v1", state=StoreState.COPYING))
        assert [r.name for r in records.list()] == ["chc_1", "cfr_procedures_9fa877e80000"]  # by kind, then name
        assert records.delete("chc_1") and records.find("chc_1") is None
        with pytest.raises(StoreNotFoundError, match="no store named 'nope'"):
            records.get("nope")
        with pytest.raises(ValueError, match="not a store name"):
            records.create(_record("Bad-Name"))
    finally:
        db.close()


async def _fake_embed(texts, **_):
    vectors = []
    for text in texts:
        raw = np.frombuffer(hashlib.sha256(text.encode()).digest() * 96, dtype=np.uint8)[:3072].astype(np.float32)
        vectors.append(raw / np.linalg.norm(raw))
    return np.array(vectors)


async def _no_entities(*_, **__):
    return ""


@pytest.fixture
def lightrag_on(stores_db, monkeypatch):
    """This test's stores database for LightRAG, undone afterwards: LightRAG keeps one client per
    process, set up from the environment on first use."""
    pytest.importorskip("lightrag")
    pytest.importorskip("asyncpg")
    from lightrag.kg.postgres_impl import ClientManager

    for key, value in store_settings.lightrag_environment(stores_db).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(store_settings, "_exported", stores_db)
    monkeypatch.setattr(ClientManager, "_instances", {"db": None, "ref_count": 0, "vector_signature": None})
    return stores_db


def test_lightrag_stores_a_workspace_in_the_stores_database(lightrag_on):
    """LightRAG on its Postgres storages, 3072-dimension vectors (half-precision HNSW), a workspace
    per store, and the plain vector table names a store copied from AILN GraphRAG uses."""
    from lightrag import LightRAG, QueryParam
    from lightrag.utils import EmbeddingFunc

    stores_db = lightrag_on

    async def run() -> list[str]:
        rag = LightRAG(
            working_dir=tempfile.mkdtemp(),
            workspace="cfr_procedures_test",
            **STORAGES,
            llm_model_func=_no_entities,
            embedding_func=EmbeddingFunc(embedding_dim=3072, max_token_size=8192, func=_fake_embed),
            enable_llm_cache=False,
            chunk_token_size=2048,
            chunk_overlap_token_size=0,
        )
        await rag.initialize_storages()
        try:
            text = "Procedure: Fees\nSection: Late fees\n\nA late fee is charged after the due date."
            await rag.ainsert([text], ids=["p-0123456789abcdef"], file_paths=["Fees"])
            found = await rag.aquery_data("late fee", QueryParam(mode="naive", chunk_top_k=5, enable_rerank=False))
            return [c["content"] for c in (found.get("data") or {}).get("chunks", [])]
        finally:
            await rag.finalize_storages()

    assert asyncio.run(run()) == ["Procedure: Fees\nSection: Late fees\n\nA late fee is charged after the due date."]
    db = Database(stores_db, max_connections=1)
    try:
        with db.transaction() as tx:
            tables = set(tx.column("SELECT tablename FROM pg_tables WHERE schemaname = 'public'"))
            index = tx.scalar(
                "SELECT indexdef FROM pg_indexes WHERE tablename = 'lightrag_vdb_chunks' AND indexdef ILIKE '%hnsw%'"
            )
            workspaces = tx.column("SELECT DISTINCT workspace FROM lightrag_doc_status")
    finally:
        db.close()
    assert {"lightrag_vdb_chunks", "lightrag_doc_status", "lightrag_doc_chunks"} <= tables  # plain names
    assert index and "halfvec" in index.lower()
    assert workspaces == ["cfr_procedures_test"]


def test_a_store_of_a_document_per_procedure_finds_sections(lightrag_on):
    """A procedure store as LDR-0049 shapes it: a document per procedure, each section one chunk
    (inserted split on a separator only), searched through procedure.search; hits name sections."""
    from cfr_v2.contracts import ProcedureSearchRequest
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.procedures.search import procedure_id
    from cfr_v2.procedures.store_search import LightRagProcedureSearch
    from cfr_v2.stores.engine import GatewayLlm, open_store_rag
    from cfr_v2.stores.sections import SECTION_SEPARATOR
    from tests.unit.procedures.test_lightrag import REF, _extraction, _passages

    passages, embedder = _passages(), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    record = _record(
        "cfr_procedures_000000000000", embedding_model=embedder.model_id, embedding_dimensions=embedder.dimensions
    )
    by_procedure: dict[str, list] = {}
    for p in passages:
        by_procedure.setdefault(p.document.source_sha256, []).append(p)

    async def run():
        llm = GatewayLlm(client)
        async with open_store_rag(record, lightrag_on, embedder, llm, concurrency=2) as rag:
            for sha, sections in by_procedure.items():
                await rag.ainsert(
                    SECTION_SEPARATOR.join(p.text for p in sections),
                    split_by_character=SECTION_SEPARATOR,
                    split_by_character_only=True,
                    ids=procedure_id(sha),
                    file_paths=sections[0].document.name,
                )
        async with open_store_rag(record, lightrag_on, embedder, llm, query_only=True) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            found = await search.search(ProcedureSearchRequest(query="late fees waived", redacted=True))
            return found, dict(search.matcher.counts)

    found, counts = asyncio.run(run())
    late = next(h for h in found.hits if h.section_title == "Late fees")  # fake vectors: no meaningful order
    assert (late.file_name, late.page_start, late.page_end) == ("Collections.pdf", 3, 4)
    assert {h.section_title for h in found.hits} == {"Late fees", "Plans", "Declines"}
    assert set(counts) == {"exact"}  # every chunk is a whole section

    db = Database(lightrag_on, max_connections=1)
    try:
        with db.transaction() as tx:
            documents = tx.column("SELECT id FROM lightrag_doc_status WHERE workspace = %(w)s", {"w": record.name})
            chunks = tx.scalar("SELECT count(*) FROM lightrag_doc_chunks WHERE workspace = %(w)s", {"w": record.name})
    finally:
        db.close()
    assert sorted(documents) == sorted(procedure_id(sha) for sha in by_procedure)  # a document per procedure
    assert chunks == len(passages)  # a chunk per section


def test_a_store_embedded_with_another_model_is_refused(stores_db):
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.stores.engine import GatewayLlm, StoreMismatchError, open_store_rag

    async def run():
        async with open_store_rag(_record(), stores_db, FakeEmbeddingClient(), GatewayLlm(FakeModelClient())):
            pass

    with pytest.raises(StoreMismatchError, match="embedded with text-embedding-3-large \\(3072\\), not fake-embedding"):
        asyncio.run(run())


def test_a_store_is_copied_as_it_is_from_ailn(lightrag_on):
    """The chc copy (LDR-0049 decision 4): every LightRAG table's rows of AILN's workspace, under
    cfr's name, then fingerprinted. AILN's database is stood in for by this one: its store record in
    ``ailn.store`` and a LightRAG store in workspace ``chc``."""
    from cfr_v2.contracts import ProcedureSearchRequest
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.procedures.search import procedure_id
    from cfr_v2.procedures.store_search import LightRagProcedureSearch
    from cfr_v2.stores.copy import CopyRefusedError, copy_from_ailn
    from cfr_v2.stores.engine import GatewayLlm, open_store_rag
    from cfr_v2.stores.sections import SECTION_SEPARATOR
    from tests.unit.procedures.test_lightrag import REF, _extraction, _passages

    passages, embedder = _passages(), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    source = _record("chc", kind=StoreKind.CHC, holds="AILN", embedding_model=embedder.model_id,
                     embedding_dimensions=embedder.dimensions)  # fmt: skip

    async def build_source():
        async with open_store_rag(source, lightrag_on, embedder, GatewayLlm(client), concurrency=2) as rag:
            for p in passages:
                await rag.ainsert(
                    p.text,
                    split_by_character=SECTION_SEPARATOR,
                    split_by_character_only=True,
                    ids=procedure_id(p.document.source_sha256) + f"-{p.section.index}",
                    file_paths=p.document.name,
                )

    asyncio.run(build_source())
    admin = Database(lightrag_on, max_connections=1)
    try:
        with admin.transaction() as tx:
            tx.execute("CREATE SCHEMA ailn")
            tx.execute(
                "CREATE TABLE ailn.store (name text, embedding_model text, embedding_dimensions int,"
                " lightrag_version text)"
            )
            tx.execute(
                "INSERT INTO ailn.store VALUES ('chc', %(m)s, %(d)s, '1.5.8')",
                {"m": embedder.model_id, "d": embedder.dimensions},
            )
    finally:
        admin.close()

    db = Database(lightrag_on, max_connections=3)
    try:
        report = asyncio.run(
            copy_from_ailn(
                "chc",
                "chc_1",
                source_dsn=lightrag_on,
                db=db,
                url=lightrag_on,
                embedder=embedder,
                client=client,
            )
        )
        assert {"lightrag_doc_status", "lightrag_doc_chunks", "lightrag_vdb_chunks", "lightrag_graph_nodes"} <= set(
            report.rows
        )
        with db.transaction() as tx:

            def rows(table: str, workspace: str) -> int:
                return tx.scalar(f"SELECT count(*) FROM {table} WHERE workspace = %(w)s", {"w": workspace})

            for table, copied_rows in report.rows.items():
                assert rows(table, "chc_1") == rows(table, "chc") == copied_rows, table
        record = StoreRecords(db).get("chc_1")
        assert record.complete and record.kind is StoreKind.CHC and record.fingerprint == report.fingerprint
        assert record.lineage["copied_from"] == "ailn:chc" and "***" in record.lineage["source"]

        async def search(store):
            llm = GatewayLlm(client)
            async with open_store_rag(store, lightrag_on, embedder, llm, query_only=True) as rag:
                found = await LightRagProcedureSearch(rag, REF, passages, llm).search(
                    ProcedureSearchRequest(query="late fees waived", redacted=True)
                )
            return [(h.section_title, h.rank) for h in found.hits]

        from_copy = asyncio.run(search(record))
        assert from_copy and from_copy == asyncio.run(search(source))  # the copy searches as the source
        with pytest.raises(CopyRefusedError, match="already exists"):
            asyncio.run(
                copy_from_ailn(
                    "chc", "chc_1", source_dsn=lightrag_on, db=db, url=lightrag_on, embedder=embedder, client=client
                )
            )
        with pytest.raises(CopyRefusedError, match="AILN has no store named 'nope'"):
            asyncio.run(
                copy_from_ailn(
                    "nope", "chc_2", source_dsn=lightrag_on, db=db, url=lightrag_on, embedder=embedder, client=client
                )
            )
    finally:
        db.close()


# --- routing over a store in Postgres (LDR-0049 step 4) -----------------------------------------


def _built(lightrag_on, artifacts, snapshot, embedder, client):
    """A snapshot's store, built in Postgres: the store the worker opens."""
    from cfr_v2.procedures import corpus_passages
    from cfr_v2.stores.build import build_store

    db = Database(lightrag_on, max_connections=2)
    try:
        report = asyncio.run(
            build_store(
                snapshot,
                corpus_passages(artifacts, snapshot),
                db=db,
                url=lightrag_on,
                embedder=embedder,
                client=client,
            )
        )
    finally:
        db.close()
    assert report.state is StoreState.COMPLETE
    return report.store


def test_two_cases_routed_over_a_snapshots_store_in_postgres(lightrag_on):
    """The worker's routing (PinnedRouting over store_opener): the store opened once on the model
    loop, both cases routed with sections, per case one keyword call, two router calls and one
    embedding call (LDR-0044), then closed."""
    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient, ModelLoop
    from cfr_v2.routing.handler import PinnedRouting, store_opener
    from tests.unit.procedures.test_search import _corpus, _snapshot
    from tests.unit.routing.test_handler import _handle, _manifest, _put, _responder, _verticals
    from tests.unit.selection.test_selector import _claim_set

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    client = FakeModelClient(responder=_responder)
    snapshot = _snapshot(artifacts, _corpus())
    _built(lightrag_on, artifacts, snapshot, embedder, client)

    loop = ModelLoop()
    open_search = store_opener(artifacts, lightrag_on, embedder, client)
    manifest = _manifest(artifacts, routing_verticals=_verticals(artifacts), procedure_snapshot=snapshot)
    pinned = PinnedRouting(artifacts, lambda _: manifest, open_search, loop=loop)
    ref = _put(artifacts, _claim_set().model_dump_json().encode())
    built, embedded = len(client.requests), len(embedder.calls)
    try:
        results = [_handle(artifacts, ref, client, pinned, loop) for _ in range(2)]
    finally:
        pinned.close()
        open_search.close()
        loop.close()
    for result in results:
        assert result.procedures_ref == snapshot and len(result.claims) == 2
        assert all(c.sections_seen for c in result.claims)  # sections found in Postgres for each claim
    programs = [r.program_id for r in client.requests[built:]]
    assert programs.count("c04.keywords") == 2 and programs.count("c04.route") == 4 and len(programs) == 6
    assert len(embedder.calls) - embedded == 2


def test_routing_refuses_a_store_that_isnt_the_snapshots_as_it_is(lightrag_on):
    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient, ModelLoop
    from cfr_v2.routing.handler import PinnedRouting, RoutingSetupError, store_opener
    from tests.unit.procedures.test_search import _corpus, _snapshot
    from tests.unit.routing.test_handler import MANIFEST_REF, _manifest, _responder, _verticals

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    client = FakeModelClient(responder=_responder)
    snapshot = _snapshot(artifacts, _corpus())
    loop = ModelLoop()
    open_search = store_opener(artifacts, lightrag_on, embedder, client)
    manifest = _manifest(artifacts, routing_verticals=_verticals(artifacts), procedure_snapshot=snapshot)

    def route():
        pinned = PinnedRouting(artifacts, lambda _: manifest, open_search, loop=loop)
        try:
            pinned(MANIFEST_REF)
        finally:
            pinned.close()

    db = Database(lightrag_on, max_connections=2)
    try:
        with pytest.raises(RoutingSetupError, match="no store cfr_procedures_.*: build it"):
            route()
        name = _built(lightrag_on, artifacts, snapshot, embedder, client)
        records = StoreRecords(db)
        records.set_state(name, StoreState.APPENDING)
        with pytest.raises(RoutingSetupError, match=f"store {name} is appending, not complete"):
            route()
        records.set_state(name, StoreState.COMPLETE)
        with db.transaction() as tx:  # a document the snapshot doesn't have
            tx.execute(
                "INSERT INTO lightrag_doc_status (workspace, id, status) VALUES (%(w)s, 'p-ffffffffffffffff', 'processed')",
                {"w": name},
            )
        with pytest.raises(RoutingSetupError, match="0 of its procedures are missing and 1 documents aren't"):
            route()
        with db.transaction() as tx:
            tx.execute(
                "DELETE FROM lightrag_doc_status WHERE workspace = %(w)s AND id = 'p-ffffffffffffffff'", {"w": name}
            )
            tx.execute("UPDATE cfr.store SET holds = 'sha256:' || repeat('d', 64) WHERE name = %(w)s", {"w": name})
        with pytest.raises(RoutingSetupError, match="holds sha256:d+, not"):
            route()
    finally:
        db.close()
        open_search.close()
        loop.close()


def test_procedures_search_reads_the_snapshots_store_in_postgres(lightrag_on, monkeypatch, capsys):
    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.procedures import __main__ as cli
    from tests.unit.procedures.test_lightrag import _extraction
    from tests.unit.procedures.test_search import _corpus, _snapshot

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    ref = _snapshot(artifacts, _corpus())
    _built(lightrag_on, artifacts, ref, embedder, client)
    monkeypatch.setattr(cli, "_store", lambda: artifacts)
    monkeypatch.setattr(cli, "_embedder", lambda *_: embedder)
    monkeypatch.setattr(cli, "_chat_client", lambda: client)
    monkeypatch.setattr(cli, "_masker", lambda: type("M", (), {"mask": lambda self, text: text})())
    monkeypatch.setenv("CFR_STORES_DATABASE_URL", lightrag_on)

    assert cli.main(["search", ref, "late fees waived", "--limit", "1", "--text"]) == 0
    printed = capsys.readouterr().out
    assert "Collections.pdf / Late fees" in printed and "How late fees" in printed
    assert cli.main(["search", "sha256:" + "e" * 64, "late fees"]) == 2  # no store: refused, no model call
    assert "no store cfr_procedures_eeeeeeeeeeee" in capsys.readouterr().err
    monkeypatch.setenv("CFR_STORES_DATABASE_URL", "postgresql://nobody:x@127.0.0.1:1/cfr_stores?connect_timeout=2")
    assert cli.main(["search", ref, "late fees"]) == 2
    err = capsys.readouterr().err
    assert "can't read the stores database" in err and ":x@" not in err


# --- building and appending in Postgres (LDR-0049 step 5) -------------------------------------------


def test_a_snapshots_store_is_built_a_document_per_procedure_and_resumes(lightrag_on):
    import threading

    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.procedures import corpus_passages
    from cfr_v2.procedures.search import procedure_id
    from cfr_v2.stores.build import BuildRefusedError, build_store
    from cfr_v2.stores.opening import check_snapshot
    from tests.unit.procedures.test_lightrag import _extraction
    from tests.unit.procedures.test_search import _corpus, _snapshot

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    ref = _snapshot(artifacts, _corpus())
    passages = corpus_passages(artifacts, ref)
    db = Database(lightrag_on, max_connections=3)
    try:

        def build(stop=None):
            return asyncio.run(
                build_store(ref, passages, db=db, url=lightrag_on, embedder=embedder, client=client, stop=stop)
            )

        stopped = threading.Event()
        stopped.set()  # asked to stop: the batch in progress finishes, the store stays building
        first = build(stopped)
        assert first.state is StoreState.BUILDING and first.inserted.ended == "asked"
        done = build()  # run again: resumes
        assert done.state is StoreState.COMPLETE and done.inserted.complete
        assert (done.inserted.documents, done.inserted.processed) == (2, 2)  # two procedures
        record = StoreRecords(db).get(done.store)
        assert record.fingerprint and record.chunking["shape"] == "a document per procedure, a chunk per section"
        check = check_snapshot(db, record, passages)
        assert check.ok and check.documents == 2
        with db.transaction() as tx:
            chunks = tx.scalar("SELECT count(*) FROM lightrag_doc_chunks WHERE workspace = %(w)s", {"w": record.name})
            ids = set(tx.column("SELECT id FROM lightrag_doc_status WHERE workspace = %(w)s", {"w": record.name}))
        assert chunks == len(passages) == 3  # a chunk per section
        assert ids == {procedure_id(p.document.source_sha256) for p in passages}
        with pytest.raises(BuildRefusedError, match="exists \\(complete"):
            build()
    finally:
        db.close()


def test_a_later_snapshot_is_appended_to_a_copy_changing_only_the_difference(lightrag_on):
    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.contracts import ProcedureSearchRequest
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.procedures import corpus_passages
    from cfr_v2.procedures.store_search import open_procedure_search
    from cfr_v2.stores.build import append_store, build_store, plan_store_append
    from cfr_v2.stores.opening import check_snapshot
    from tests.unit.procedures.test_lightrag import _extraction
    from tests.unit.procedures.test_search import _corpus, _document, _snapshot

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    earlier = {**_corpus(), "Old": _document("Old", [("Fees", "The old fee rules for annual fees")])}
    later = {
        "Collections": _document(
            "Collections",
            [
                ("Payment plans", "Arrears payment plans for customers in hardship"),
                ("Late fees", "How late fees are refunded after a missed payment"),  # changed
            ],
        ),
        "Authorizations": _corpus()["Authorizations"],  # unchanged
        "Disputes": _document("Disputes", [("Chargebacks", "How a disputed charge is credited back")]),  # new
    }  # Old is gone
    a, b = _snapshot(artifacts, earlier), _snapshot(artifacts, later)
    db = Database(lightrag_on, max_connections=3)
    try:
        built = asyncio.run(
            build_store(a, corpus_passages(artifacts, a), db=db, url=lightrag_on, embedder=embedder, client=client)
        )
        assert built.state is StoreState.COMPLETE
        fingerprint = StoreRecords(db).get(built.store).fingerprint
        plan, source = plan_store_append(db, a, corpus_passages(artifacts, b))
        assert source.name == built.store and plan.counts() == {"new": 1, "gone": 1, "changed": 1, "unchanged": 1}

        calls_before = len(client.requests)
        report = asyncio.run(
            append_store(a, b, corpus_passages(artifacts, b), db=db, url=lightrag_on, embedder=embedder, client=client)
        )
        assert report.state is StoreState.COMPLETE and report.deleted == 2 and not report.delete_failed
        assert (
            report.copied["lightrag_doc_status"] == 3
            and report.plan.line() == "1 new · 1 gone · 1 changed · 1 unchanged"
        )
        sent = " ".join(m.content for r in client.requests[calls_before:] for m in r.messages)
        assert "card authorization" not in sent  # the unchanged procedure wasn't extracted again
        assert "disputed charge" in sent and "refunded" in sent

        records = StoreRecords(db)
        later_record = records.get(report.store)
        assert later_record.holds == b and later_record.lineage["appended"] == plan.counts()
        assert check_snapshot(db, later_record, corpus_passages(artifacts, b)).ok
        earlier_record = records.get(built.store)  # untouched: releases pinning it keep working
        assert earlier_record.fingerprint == fingerprint
        assert check_snapshot(db, earlier_record, corpus_passages(artifacts, a)).ok

        async def search():
            from contextlib import AsyncExitStack

            async with AsyncExitStack() as stack:
                found = await open_procedure_search(
                    b, stack, artifacts=artifacts, db=db, url=lightrag_on, embedder=embedder, client=client
                )
                hits = await found.search(ProcedureSearchRequest(query="disputed charge credited", redacted=True))
                return {h.section_title for h in hits.hits}

        assert "Chargebacks" in asyncio.run(search())
    finally:
        db.close()


def test_the_append_plan_from_the_command_line_writes_nothing(lightrag_on, monkeypatch, capsys):
    from cfr_v2.artifacts import InMemoryArtifactStore, S3Settings
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.procedures import corpus_passages
    from cfr_v2.stores.__main__ import main
    from cfr_v2.stores.build import build_store
    from tests.unit.procedures.test_lightrag import _extraction
    from tests.unit.procedures.test_search import _corpus, _document, _snapshot

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    a = _snapshot(artifacts, _corpus())
    b = _snapshot(artifacts, {**_corpus(), "Disputes": _document("Disputes", [("Chargebacks", "Credits")])})
    db = Database(lightrag_on, max_connections=2)
    try:
        asyncio.run(
            build_store(
                a,
                corpus_passages(artifacts, a),
                db=db,
                url=lightrag_on,
                embedder=embedder,
                client=FakeModelClient(responder=_extraction),
            )
        )
        monkeypatch.setenv("CFR_STORES_DATABASE_URL", lightrag_on)
        monkeypatch.setattr("cfr_v2.artifacts.S3ArtifactStore", lambda settings: artifacts)
        monkeypatch.setattr(S3Settings, "from_env", staticmethod(lambda: None))
        assert main(["append", b, "--from", a, "--plan"]) == 0
        assert "1 new · 0 gone · 0 changed · 2 unchanged" in capsys.readouterr().out
        assert StoreRecords(db).find("cfr_procedures_" + b.removeprefix("sha256:")[:12]) is None  # nothing written
        assert main(["append", b, "--from", "sha256:" + "e" * 64, "--plan"]) == 2
        assert "no store cfr_procedures_eeeeeeeeeeee" in capsys.readouterr().err
    finally:
        db.close()


# --- listing and deleting stores (LDR-0049 step 6) ----------------------------------------------


def test_stores_are_listed_with_counts_and_deleted_only_when_no_release_pins_them(lightrag_on):
    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.contracts import ReleaseManifest
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.procedures import corpus_passages
    from cfr_v2.stores.build import build_store
    from cfr_v2.stores.manage import StorePinnedError, delete_store, pinned_by, summaries
    from tests.unit.procedures.test_lightrag import _extraction
    from tests.unit.procedures.test_search import _corpus, _snapshot

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    ref = _snapshot(artifacts, _corpus())
    db = Database(lightrag_on, max_connections=2)
    try:
        built = asyncio.run(
            build_store(
                ref,
                corpus_passages(artifacts, ref),
                db=db,
                url=lightrag_on,
                embedder=embedder,
                client=FakeModelClient(responder=_extraction),
            )
        )
        (summary,) = summaries(db, StoreKind.PROCEDURES)
        assert (summary.record.name, summary.documents, summary.failed, summary.chunks) == (built.store, 2, 0, 3)
        assert summaries(db, StoreKind.CHC) == []
        pinning = ReleaseManifest.build(release_id="cfr-v2-test", procedure_snapshot=ref)
        other = ReleaseManifest.build(release_id="cfr-v2-other", procedure_snapshot="sha256:" + "d" * 64)
        assert pinned_by(summary.record, [pinning, other]) == ["cfr-v2-test"]
        with pytest.raises(StorePinnedError, match="pinned by cfr-v2-test"):
            delete_store(db, built.store, [pinning])
        rows = delete_store(db, built.store, [other])
        assert rows["lightrag_doc_status"] == 2 and rows["lightrag_doc_chunks"] == 3
        assert StoreRecords(db).find(built.store) is None
        with db.transaction() as tx:
            for table in rows:
                assert not tx.scalar(f"SELECT count(*) FROM {table} WHERE workspace = %(w)s", {"w": built.store})
    finally:
        db.close()


def test_a_copied_store_is_relabelled_but_a_procedure_store_isnt(stores_db):
    db = Database(stores_db, max_connections=1)
    try:
        records = StoreRecords(db)
        records.create(_record("chc_1", kind=StoreKind.CHC, holds="another system's store chc"))
        records.create(_record())
        assert records.set_holds("chc_1", "help-center articles, copied").holds == "help-center articles, copied"
        with pytest.raises(ValueError, match="holds a snapshot, which isn't relabelled"):
            records.set_holds("cfr_procedures_9fa877e80000", "anything")
    finally:
        db.close()


def test_relabel_delete_and_copy_from_the_command_line_each_send_a_span(
    stores_db, monkeypatch, tmp_path, spans, capsys, caplog
):
    """LDR-0051: a trace per relabel, delete and copy, with the store, its kind and the outcome; their logs too."""
    from cfr_v2.stores.__main__ import main

    db = Database(stores_db, max_connections=1)
    try:
        records = StoreRecords(db)
        records.create(_record("chc_1", kind=StoreKind.CHC, holds="another system's store chc"))
        records.create(_record())
    finally:
        db.close()
    monkeypatch.setenv("CFR_STORES_DATABASE_URL", stores_db)
    monkeypatch.chdir(tmp_path)  # no releases: nothing pinned
    caplog.set_level("INFO", logger="cfr_v2.stores")
    assert main(["relabel", "chc_1", "help-center articles, copied"]) == 0
    assert main(["relabel", "cfr_procedures_9fa877e80000", "anything"]) == 2
    assert main(["delete", "nowhere"]) == 2
    assert main(["delete", "chc_1"]) == 0
    assert main(["delete", "chc_1", "--yes"]) == 0
    assert main(["copy-ailn", "--workspace", "chc", "--as", "Not A Name"]) == 2  # refused before connecting
    capsys.readouterr()

    def outcomes(name):
        return [
            (s.attributes["cfr.store"], s.attributes.get("cfr.kind"), s.attributes["cfr.outcome"])
            for s in sorted(spans.get_finished_spans(), key=lambda s: s.start_time)
            if s.name == name and s.parent is None
        ]

    assert outcomes("stores.relabel") == [("chc_1", "chc", "ok"), ("cfr_procedures_9fa877e80000", None, "refused")]
    assert outcomes("stores.delete") == [
        ("nowhere", None, "not_found"),
        ("chc_1", "chc", "asked"),
        ("chc_1", "chc", "ok"),
    ]
    assert outcomes("stores.copy") == [("Not A Name", "chc", "refused")]
    assert "stores: chc_1 relabelled" in caplog.text and "stores: deleted chc_1" in caplog.text
    assert "anything" not in caplog.text  # a label isn't logged


def _chc_snapshot(artifacts, folder, articles):
    """A CHC snapshot (LDR-0050) of invented articles: {path: (title, url, [(section, text)])}."""
    import json

    from cfr_v2.chc.snapshot import FolderArticles, build_chc_snapshot
    from cfr_v2.redaction.fakes import RegexMasker

    for path, (title, url, sections) in articles.items():
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        blocks = [{"section_title": t, "blocks": [{"type": "text", "text": x}]} for t, x in sections]
        target.write_text(json.dumps({"title": title, "url": url, "sections": blocks}))
    for stale in {p.relative_to(folder).as_posix() for p in folder.rglob("*.json")} - set(articles):
        (folder / stale).unlink()
    return build_chc_snapshot(FolderArticles(folder), store=artifacts, masker=RegexMasker()).ref


LATE = ("Late fees", "https://help.example.com/late", [("When", "Waive a late fee once a year on request")])
ANNUAL = (
    "Annual fees",
    "https://help.example.com/annual",
    [("Retention", "Offer annual fee credits on retention calls")],
)
TRAVEL = ("Travel", "https://help.example.com/travel", [("Notices", "Travel notices are no longer needed for cards")])


def _store_spans(spans, name: str, store: str) -> list:
    return [
        s
        for s in spans.get_finished_spans()
        if s.name == name and s.attributes.get("cfr.kind") == "chc" and s.attributes.get("cfr.store") == store
    ]


def _one_span(spans, name: str, store: str):
    (found,) = _store_spans(spans, name, store)
    return found


def _assert_store_telemetry(spans, metric_points, store: str, programs: set, purposes: set) -> None:
    """LDR-0051: a trace per batch and per pass's recovery, labelled with the store's kind and name;
    its stage times and documents gauge too; model and embedding calls tagged by the kind."""
    batches = _store_spans(spans, "stores.build.batch", store)
    assert batches and all(b.parent is None for b in batches)  # each its own trace
    last = max(batches, key=lambda b: b.end_time).attributes
    assert (last["cfr.processed"], last["cfr.failed"], last["cfr.queued"], last["cfr.outcome"]) == (2, 0, 0, "ok")
    assert sum(b.attributes["cfr.documents"] for b in batches) == 2
    assert _store_spans(spans, "stores.build.recover", store)
    flushes = _store_spans(spans, "stores.build.flush", store)
    assert flushes and {f.context.trace_id for f in flushes} <= {b.context.trace_id for b in batches}
    points = metric_points()
    gauge = {a["status"]: v for a, v in points["cfr.stores.documents"] if a["store"] == store}
    assert gauge == {"processed": 2, "failed": 0, "queued": 0}
    stages = {a["stage"] for a, _ in points["cfr.stores.stage.duration"] if a["store"] == store}
    assert {"batch", "drain", "model_call", "embedding", "flush"} <= stages
    assert all(a["kind"] == "chc" for a, _ in points["cfr.stores.stage.duration"] if a["store"] == store)
    assert programs == {"stores.chc"} and purposes == {"stores.chc.index"}


def test_a_chc_snapshots_store_is_built_searched_appended_and_pinned_by_its_snapshot(
    lightrag_on, tmp_path, spans, metric_points
):
    """LDR-0050: cfr_chc_<hash12>, a document per article, a chunk per section; a hit names article,
    section and URL; a later snapshot appended to a copy; a release pinning chc_snapshot keeps it."""
    from contextlib import AsyncExitStack

    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.chc.search import article_id, chc_passages
    from cfr_v2.chc.store_search import open_chc_search
    from cfr_v2.contracts import ChcSearchRequest, ReleaseManifest
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.stores import chc_store_name
    from cfr_v2.stores.build import append_store, build_store, plan_store_append
    from cfr_v2.stores.manage import StorePinnedError, delete_store, pinned_by
    from cfr_v2.stores.opening import ProcedureStoreError, check_snapshot
    from tests.unit.procedures.test_lightrag import _extraction

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    programs, purposes = set(), set()

    def extraction(request):
        programs.add(request.program_id)
        return _extraction(request)

    embed = embedder.embed

    async def embedding(texts, *, purpose, redacted):
        purposes.add(purpose)
        return await embed(texts, purpose=purpose, redacted=redacted)

    embedder.embed = embedding
    client = FakeModelClient(responder=extraction)
    folder = tmp_path / "articles"
    earlier = _chc_snapshot(artifacts, folder, {"Fees/late.json": LATE, "Fees/annual.json": ANNUAL})
    changed = (LATE[0], LATE[1], [("When", "Waive a late fee twice a year on request")])
    later = _chc_snapshot(artifacts, folder, {"Fees/late.json": changed, "Cards/travel.json": TRAVEL})
    db = Database(lightrag_on, max_connections=3)
    try:
        common = {"db": db, "url": lightrag_on, "embedder": embedder, "client": client, "kind": StoreKind.CHC}
        built = asyncio.run(build_store(earlier, chc_passages(artifacts, earlier), **common))
        assert built.state is StoreState.COMPLETE and built.store == chc_store_name(earlier)
        record = StoreRecords(db).get(built.store)
        assert record.kind is StoreKind.CHC and record.holds == earlier
        assert record.chunking["shape"] == "a document per article, a chunk per section"
        with db.transaction() as tx:
            ids = set(tx.column("SELECT id FROM lightrag_doc_full WHERE workspace = %(w)s", {"w": built.store}))
        assert ids == {article_id(LATE[1]), article_id(ANNUAL[1])}
        _assert_store_telemetry(spans, metric_points, built.store, programs, purposes)

        async def search(ref, query):
            async with AsyncExitStack() as stack:
                found = await open_chc_search(
                    ref, stack, artifacts=artifacts, db=db, url=lightrag_on, embedder=embedder, client=client
                )
                return (await found.search(ChcSearchRequest(query=query, redacted=True))).hits

        hits = asyncio.run(search(earlier, "annual fee credits retention"))
        assert ("Annual fees", "Retention", ANNUAL[1]) in {(h.article_title, h.section_title, h.url) for h in hits}
        searched = _one_span(spans, "stores.search", built.store).attributes
        assert searched["cfr.outcome"] == "ok" and searched["cfr.hits"] == len(hits)
        assert purposes >= {"stores.chc.query"}

        plan, _ = plan_store_append(db, earlier, chc_passages(artifacts, later), StoreKind.CHC)
        assert plan.counts() == {"new": 1, "gone": 1, "changed": 1, "unchanged": 0}
        appended = asyncio.run(append_store(earlier, later, chc_passages(artifacts, later), **common))
        assert appended.state is StoreState.COMPLETE and appended.store == chc_store_name(later)
        assert check_snapshot(db, StoreRecords(db).get(appended.store), chc_passages(artifacts, later)).ok
        copy_span = _one_span(spans, "stores.append.copy", appended.store)
        assert copy_span.attributes["cfr.outcome"] == "ok" and copy_span.attributes["cfr.documents"] == 2
        deleted = _one_span(spans, "stores.append.delete", appended.store).attributes
        assert (deleted["cfr.deleted"], deleted["cfr.failed"], deleted["cfr.outcome"]) == (2, 0, "ok")  # gone, changed
        assert "Notices" in {h.section_title for h in asyncio.run(search(later, "travel notices cards"))}
        with pytest.raises(ProcedureStoreError, match="no store cfr_chc_"):
            asyncio.run(search("sha256:" + "0" * 64, "anything"))

        release = ReleaseManifest.build(release_id="r-chc", chc_snapshot=later)
        assert pinned_by(StoreRecords(db).get(appended.store), [release]) == ["r-chc"]
        assert pinned_by(record, [release]) == []
        with pytest.raises(StorePinnedError):
            delete_store(db, appended.store, [release])
    finally:
        db.close()


def test_a_chc_section_over_the_chunk_limit_is_cut_into_overlapping_windows_and_found(lightrag_on, tmp_path):
    """A section LightRAG counts over CHUNK_TOKENS (a dense code table, one line the snapshot can't
    cut) is cut into overlapping windows: its article is processed, not failed, and a hit in its last
    window goes back to the section."""
    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.chc.search import article_id, chc_passages
    from cfr_v2.chc.store_search import open_chc_search
    from cfr_v2.contracts import ChcSearchRequest
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.stores.build import build_store
    from cfr_v2.stores.sections import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS
    from tests.unit.procedures.test_lightrag import _extraction

    codes = " ".join(f"{chr(65 + i % 26)}{chr(65 + (i // 26) % 26)}{i % 10}" for i in range(1800))
    table = f"Merchant codes: {codes} route disputes to the chargeback desk."
    url = "https://help.example.com/codes"
    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    ref = _chc_snapshot(artifacts, tmp_path / "articles", {"Codes/merchant.json": ("Codes", url, [("Table", table)])})
    db = Database(lightrag_on, max_connections=3)
    try:
        common = {"db": db, "url": lightrag_on, "embedder": embedder, "client": client, "kind": StoreKind.CHC}
        built = asyncio.run(build_store(ref, chc_passages(artifacts, ref), **common))
        assert built.state is StoreState.COMPLETE
        assert StoreRecords(db).get(built.store).chunking["chunk_overlap_token_size"] == CHUNK_OVERLAP_TOKENS
        with db.transaction() as tx:
            windows = tx.all(
                "SELECT tokens FROM lightrag_doc_chunks WHERE workspace = %(w)s AND full_doc_id = %(d)s",
                {"w": built.store, "d": article_id(url)},
            )
        assert len(windows) >= 2 and max(t for (t,) in windows) == CHUNK_TOKENS

        async def search(query):
            from contextlib import AsyncExitStack

            async with AsyncExitStack() as stack:
                found = await open_chc_search(
                    ref, stack, artifacts=artifacts, db=db, url=lightrag_on, embedder=embedder, client=client
                )
                return (await found.search(ChcSearchRequest(query=query, redacted=True))).hits

        hits = asyncio.run(search("route disputes to the chargeback desk"))
        assert [(h.article_title, h.section_title) for h in hits] == [("Codes", "Table")]  # windows are one hit
    finally:
        db.close()


def test_the_chc_adapter_answers_a_request_from_the_pinned_snapshots_store(lightrag_on, tmp_path):
    """C07 end to end on Postgres: the release's chc_snapshot names the store, each point is searched,
    and its passages cite the article. A release pinning a snapshot with no store is told apart."""
    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.chc.search import chc_passages
    from cfr_v2.contracts import EvidenceResultStatus, RequestPoint, SearchSpec
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.retrieval import document_adapters, run_retrieval
    from cfr_v2.stores.build import build_store
    from tests.unit.procedures.test_lightrag import _extraction
    from tests.unit.retrieval.contract import context, request_for

    artifacts, embedder = InMemoryArtifactStore(max_bytes=10**8), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    ref = _chc_snapshot(artifacts, tmp_path / "articles", {"Fees/late.json": LATE, "Fees/annual.json": ANNUAL})
    search = SearchSpec(
        query="annual fee credits retention", low_level_keywords=("annual fee",), high_level_keywords=("fees",)
    )
    request = request_for("documents.chc", (RequestPoint(point_id="v1", question="q?", search=search),))
    db = Database(lightrag_on, max_connections=3)

    async def ask(adapters):
        try:
            found = await run_retrieval(adapters["documents.chc"], request, context(chc_snapshot=ref))
            absent = await run_retrieval(adapters["documents.chc"], request, context())
            return found, absent
        finally:
            for adapter in adapters.values():
                await adapter.close()

    try:
        common = {"db": db, "url": lightrag_on, "embedder": embedder, "client": client}
        asyncio.run(build_store(ref, chc_passages(artifacts, ref), kind=StoreKind.CHC, **common))
        found, absent = asyncio.run(ask(document_adapters(artifacts, **common)))
    finally:
        db.close()
    assert found.status is EvidenceResultStatus.ANSWERED
    cited = {(p.document, p.section, p.url, p.snapshot) for p in found.passages}
    assert ("Annual fees", "Retention", ANNUAL[1], ref) in cited
    assert (absent.status, absent.error_code) == (EvidenceResultStatus.FAILED, "STORE_UNAVAILABLE")


def test_articles_whose_urls_end_alike_all_go_in(lightrag_on, tmp_path, monkeypatch, caplog):
    """LightRAG takes a file path's last part for its name and refuses a second document with it, so
    /fees/overview and /travel/overview were one document: 24 of 8,200 articles never went in, and the
    store could never be complete (2026-12-17). A store left that way completes when built again."""
    from cfr_v2.artifacts import InMemoryArtifactStore
    from cfr_v2.chc.search import chc_passages
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.stores import build
    from cfr_v2.stores.build import build_store
    from tests.unit.procedures.test_lightrag import _extraction

    artifacts = InMemoryArtifactStore(max_bytes=10**8)
    ref = _chc_snapshot(
        artifacts,
        tmp_path / "articles",
        {
            f"{area}/overview.json": (
                f"{area} overview",
                f"https://help.example.com/{area.lower()}/overview",
                [("About", f"What an agent says about {area.lower()}")],
            )
            for area in ("Fees", "Travel", "Rewards")
        },
    )
    db = Database(lightrag_on, max_connections=3)
    try:
        common = {"db": db, "url": lightrag_on, "embedder": FakeEmbeddingClient(), "kind": StoreKind.CHC}
        client = FakeModelClient(responder=_extraction)
        with monkeypatch.context() as before:  # as it was built before: each article under its URL
            before.setattr(build, "file_names", lambda documents: {d.doc_id: d.name for d in documents})
            stuck = asyncio.run(build_store(ref, chc_passages(artifacts, ref), client=client, **common))
        assert (stuck.inserted.processed, stuck.inserted.refused, stuck.state) == (1, 2, StoreState.BUILDING)
        assert "refused 2 documents as duplicates" in caplog.text  # it was silent
        built = asyncio.run(build_store(ref, chc_passages(artifacts, ref), client=client, **common))
        assert (built.inserted.processed, built.inserted.refused, built.state) == (3, 0, StoreState.COMPLETE)
        with db.transaction() as tx:
            rows = tx.all(
                "SELECT status, count(*) FROM lightrag_doc_status WHERE workspace = %(w)s GROUP BY 1",
                {"w": built.store},
            )
        assert rows == [("processed", 3)]  # no duplicate records left behind either
    finally:
        db.close()
