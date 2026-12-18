"""LightRAG behind ``procedure.search`` (LDR-0019): the gateway adapter, building a store a procedure at a
time (the Postgres build's insert loop, LDR-0049), recovering, searching and logging, on a test store."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
from contextlib import asynccontextmanager

import pytest

from cfr_v2.contracts import (
    ExtractionQuality,
    ProcedureDocument,
    ProcedureSearchRequest,
    ProcedureSection,
)
from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient, ModelBlockedError, UnredactedPayloadError
from cfr_v2.procedures.lightrag_engine import GatewayLlm, LightRagProcedureSearch
from cfr_v2.procedures.search import Passage, passage_id

REF = "sha256:" + "0" * 64


def test_the_llm_adapter_sends_redacted_turns_and_survives_a_block():
    client = FakeModelClient(responder=lambda request: {"text": "ok"})
    llm = GatewayLlm(client)
    history = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "second"}]
    assert asyncio.run(llm("third", system_prompt="Extract", history_messages=history)) == "ok"
    request = client.requests[0]
    assert request.redacted and request.instructions == "Extract"
    assert [t.content for t in request.messages] == ["first", "second", "third"]
    assert (request.program_id, request.case_id) == ("stores.procedures", "stores-procedures")
    llm.label("chc", "cfr_chc_000000000000")
    asyncio.run(llm("fourth"))
    assert (client.requests[1].program_id, client.requests[1].case_id) == ("stores.chc", "stores-chc")

    def blocked(_):
        raise ModelBlockedError("blocked")

    llm = GatewayLlm(FakeModelClient(responder=blocked))
    assert asyncio.run(llm("text")) == ""
    assert (llm.calls, llm.blocked) == (1, 1)


def _passages() -> list[Passage]:
    def document(name, sections):
        return ProcedureDocument(
            file_name=f"{name}.pdf",
            source_sha256=hashlib.sha256(name.encode()).hexdigest(),
            name=name,
            procedure_key=name,
            extractor_version="e",
            redaction_version="r",
            quality=ExtractionQuality(pages=9, method="contents"),
            sections=tuple(
                ProcedureSection(index=i, title=t, page_start=i + 3, page_end=i + 4, text=x)
                for i, (t, x) in enumerate(sections)
            ),
        )

    documents = [
        document("Collections", [("Late fees", "Late fees are waived"), ("Plans", "Hardship payment plans")]),
        document("Auth", [("Declines", "Why a card was declined")]),
    ]
    return [Passage(d, s) for d in documents for s in d.sections]


def _extraction(request):
    prompt = request.messages[-1].content
    if "high_level_keywords" in request.instructions + prompt:
        return {"text": '{"high_level_keywords": ["fees"], "low_level_keywords": ["late fees"]}'}
    return {
        "text": "entity<|#|>Late Fees<|#|>concept<|#|>Fees for late payment\n"
        "entity<|#|>Collections<|#|>organization<|#|>A team\n"
        "relation<|#|>Collections<|#|>Late Fees<|#|>waive<|#|>Collections waives late fees\n<|COMPLETE|>"
    }


# --- a test store: LightRAG through the engine's own configuration, on its default storages ------


@asynccontextmanager
async def open_test_rag(workdir, embedder, llm, *, concurrency=2, query_only=False):
    """What ``open_store_rag`` opens, minus Postgres: LightRAG's default storages in ``workdir``, so
    these tests need no database (the stores' own tests are tests/db/test_stores.py)."""
    pytest.importorskip("lightrag")
    from cfr_v2.procedures.lightrag_engine import _opened

    async with _opened(workdir, embedder, llm, concurrency=concurrency, query_only=query_only, storage={}) as rag:
        yield rag


async def build_test_store(workdir, passages, embedder, client, *, concurrency=2, stop=None):
    """The Postgres build's insert loop over a test store: a document per procedure, a chunk per section."""
    from cfr_v2.stores.build import insert_procedures, procedure_documents

    documents, _ = procedure_documents(passages)
    llm = GatewayLlm(client)
    async with open_test_rag(workdir, embedder, llm, concurrency=concurrency) as rag:
        inserted = await insert_procedures(rag, documents, llm, stop)
    inserted.blocked_embeddings = llm.blocked_embeddings
    return inserted


def test_a_store_is_built_resumes_and_cites_sections(tmp_path):
    """The Postgres build's insert loop (a document per procedure, a chunk per section) on a test
    store: again, it makes no model call; a search names sections."""
    passages, embedder = _passages(), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)

    async def run():
        first = await build_test_store(tmp_path, passages, embedder, client)
        again = await build_test_store(tmp_path, passages, embedder, client)
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            found = await search.search(ProcedureSearchRequest(query="late fees waived", redacted=True))
            with pytest.raises(UnredactedPayloadError):
                await search.search(ProcedureSearchRequest(query="late fees", redacted=False))
        return first, again, found

    first, again, found = asyncio.run(run())
    assert (first.processed, len(first.failed)) == (2, 0) and first.model_calls >= 3  # two procedures
    assert (again.processed, len(again.failed), again.model_calls) == (2, 0, 0)
    late = next(h for h in found.hits if h.section_title == "Late fees")
    assert (late.file_name, late.page_start, late.page_end) == ("Collections.pdf", 3, 4)
    assert {h.section_title for h in found.hits} == {"Late fees", "Plans", "Declines"}


class Uncopyable(FakeModelClient):
    """Like the real gateway client: it holds locks and futures, which can't be deep-copied."""

    def __deepcopy__(self, memo):
        raise TypeError("cannot pickle '_asyncio.Future' object")


def test_lightrag_never_copies_the_model_client(tmp_path):
    client = Uncopyable(responder=_extraction)
    built = asyncio.run(build_test_store(tmp_path, _passages(), FakeEmbeddingClient(), client))
    assert (built.processed, len(built.failed)) == (2, 0)


def test_a_failed_procedure_is_retried_on_the_next_build(tmp_path):
    from cfr_v2.llm import ModelTimeoutError

    failing = {"on": True}

    def flaky(request):
        if failing["on"] and "Hardship" in request.messages[-1].content:
            raise ModelTimeoutError("gave up")
        return _extraction(request)

    client, embedder, passages = FakeModelClient(responder=flaky), FakeEmbeddingClient(), _passages()
    first = asyncio.run(build_test_store(tmp_path, passages, embedder, client))
    assert (first.processed, len(first.failed), first.complete) == (1, 1, False)  # Collections holds it
    failing["on"] = False
    second = asyncio.run(build_test_store(tmp_path, passages, embedder, client))
    assert (second.processed, len(second.failed), second.complete) == (2, 0, True)


class FlakyEmbeddings(FakeEmbeddingClient):
    """Fails its first calls, as a slow gateway does while LightRAG flushes its vectors."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    async def embed(self, texts, *, purpose, redacted):
        if self.failures > 0:
            self.failures -= 1
            raise TimeoutError("Embedding func: Worker execution timeout after 60s")
        return await super().embed(texts, purpose=purpose, redacted=redacted)


def test_a_build_stops_when_nothing_gets_through(tmp_path, monkeypatch, caplog):
    from cfr_v2.procedures import lightrag_engine
    from cfr_v2.stores import build

    monkeypatch.setattr(build, "PROCEDURE_BATCH", 1)
    monkeypatch.setattr(lightrag_engine, "STUCK_BATCHES", 2)
    client, passages = FakeModelClient(responder=_extraction), _passages()
    stuck = asyncio.run(build_test_store(tmp_path, passages, FlakyEmbeddings(failures=10**6), client))
    assert stuck.ended == "stuck" and stuck.processed == 0
    assert "stopping: 2 batches in a row added nothing" in caplog.text
    resumed = asyncio.run(build_test_store(tmp_path, passages, FakeEmbeddingClient(), client))
    assert (resumed.processed, len(resumed.failed), resumed.ended) == (2, 0, None)


def _copies(count):
    base = _passages()[0]
    return [
        dataclasses.replace(
            base, section=base.section.model_copy(update={"index": 100 + i, "text": f"{base.section.text} {i}"})
        )
        for i in range(count)
    ]


def test_a_halted_batch_leaves_nothing_behind(tmp_path):
    """A halt strands what was queued; the next pass finishes it rather than inserting it again."""
    client = FakeModelClient(responder=_extraction)
    built = asyncio.run(build_test_store(tmp_path, _copies(6), FlakyEmbeddings(failures=1), client, concurrency=1))
    assert (built.processed, len(built.failed), built.ended) == (1, 0, None)  # one procedure of six sections
    rows = json.loads((tmp_path / "kv_store_doc_status.json").read_text())
    assert len(rows) == 1 and {r["status"] for r in rows.values()} == {"processed"}


def test_identical_procedures_go_in_once():
    """LightRAG refuses a second document with the same content, so a repeat goes in once."""
    from cfr_v2.stores.build import procedure_documents

    passages = _passages()
    twin = [
        dataclasses.replace(p, document=p.document.model_copy(update={"source_sha256": "f" * 64}))
        for p in passages
        if p.document.name == "Collections"
    ]
    documents, repeated = procedure_documents([*passages, *twin])
    assert len(documents) == 2 and repeated == 1


class CountingModel(FakeModelClient):
    live = peak = 0

    async def complete(self, request):
        type(self).live += 1
        type(self).peak = max(type(self).peak, type(self).live)
        await asyncio.sleep(0.02)
        try:
            return await super().complete(request)
        finally:
            type(self).live -= 1


def test_concurrency_reaches_extraction(tmp_path):
    client = CountingModel(responder=_extraction)
    asyncio.run(build_test_store(tmp_path, _copies(8), FakeEmbeddingClient(), client, concurrency=8))
    assert CountingModel.peak > 3  # LightRAG's default


class BlockingEmbeddings(FakeEmbeddingClient):
    """The firewall refuses any text with ``word``, as it could an entity description."""

    def __init__(self, word):
        super().__init__()
        self.word = word

    async def embed(self, texts, *, purpose, redacted):
        if any(self.word in t for t in texts):
            raise ModelBlockedError("blocked")
        return await super().embed(texts, purpose=purpose, redacted=redacted)


def test_a_blocked_embedding_costs_one_vector_not_the_build(tmp_path):
    passages, client = _passages(), FakeModelClient(responder=_extraction)
    embedder = BlockingEmbeddings("Collections")

    async def run():
        built = await build_test_store(tmp_path, passages, embedder, client)
        embedder.word = "never sent"
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            return built, await search.search(ProcedureSearchRequest(query="late fees waived", redacted=True))

    built, found = asyncio.run(run())
    assert (built.processed, len(built.failed), built.ended) == (2, 0, None) and built.blocked_embeddings > 0
    assert found.hits  # a NaN vector would have broken the ranking


def test_a_blocked_search_finds_nothing_and_says_so(tmp_path, caplog):
    pytest.importorskip("lightrag")

    passages, client = _passages(), FakeModelClient(responder=_extraction)
    embedder = BlockingEmbeddings("fees")

    async def run():
        await build_test_store(tmp_path, passages, FakeEmbeddingClient(), client)
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            return await search.search(ProcedureSearchRequest(query="late fees waived", redacted=True))

    found = asyncio.run(run())
    assert found.blocked and found.hits == ()
    assert "the gateway blocked a search, so it found nothing" in caplog.text


def test_a_blocked_keyword_call_is_reported_too(tmp_path):
    pytest.importorskip("lightrag")

    passages, embedder = _passages(), FakeEmbeddingClient()

    def blocks_keywords(request):
        if "high_level_keywords" in request.instructions + request.messages[-1].content:
            raise ModelBlockedError("blocked")
        return _extraction(request)

    async def run():
        client = FakeModelClient(responder=blocks_keywords)
        await build_test_store(tmp_path, passages, embedder, client)
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            query = "late fees were charged after the customer had already agreed a plan"
            return await search.search(ProcedureSearchRequest(query=query, redacted=True))

    assert asyncio.run(run()).blocked


def test_lightrags_logs_keep_their_place_but_lose_any_quoted_text():
    pytest.importorskip("lightrag")
    from cfr_v2.procedures.lightrag_engine import NoTextInLightRagLogs

    def logged(message, *args):
        record = logging.LogRecord("lightrag", logging.ERROR, "operate.py", 4952, message, args, None)
        NoTextInLightRagLogs().filter(record)
        return record.getMessage()

    assert logged("JSON parsing error: %s; response: %r", "x", "the claim") == "message withheld (operate.py:4952)"
    assert logged("Merging stage failed in document 4/25: p-1") == "Merging stage failed in document 4/25: p-1"
    assert logged("[] Error embedding pending vector ops (upserts=27): x").startswith("[] Error embedding")
    traceback = (
        "Traceback (most recent call last):\n"
        '  File "pipeline.py", line 5900, in _extract\n'
        "    chunks = chunking_func(the customer's card)\n"
        "lightrag.exceptions.ChunkTokenLimitExceededError: Chunk token length 3930 exceeds chunk_token_size"
        " 2048. Preview: 'the customer's card'\n"
    )
    shown = "message withheld (operate.py:4952; lightrag.exceptions.ChunkTokenLimitExceededError)"
    assert logged(traceback) == shown  # the class, never the message or the code line quoting text
    assert logged("Traceback (most recent call last):\nthe customer's card") == "message withheld (operate.py:4952)"


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        ("Cancelled by internal error: NanoVectorDBStorage[entities]: x during merge", "halted"),
        ("procedures.lightrag: timeout after 4 tries", "timeout"),
        ("procedures.lightrag: blocked by the gateway", "blocked"),
        ("quotes the customer's words", "other"),
        (None, "other"),
    ],
)
def test_failure_reasons_are_fixed_words(error, reason):
    from cfr_v2.procedures.lightrag_engine import _reason

    assert _reason(error) == reason


def test_tracing_flushes_is_safe_without_the_private_method():
    from types import SimpleNamespace

    from cfr_v2.procedures.lightrag_engine import _trace_flushes

    _trace_flushes(SimpleNamespace(), GatewayLlm(FakeModelClient()))


def test_lightrag_outlasts_the_gateway_clients_own_retries():
    from cfr_v2.llm import GatewaySettings
    from cfr_v2.llm.embeddings import EmbeddingSettings
    from cfr_v2.procedures.lightrag_engine import EMBEDDING_TIMEOUT_SEC, LLM_TIMEOUT_SEC, build_embedding_settings

    assert EMBEDDING_TIMEOUT_SEC >= build_embedding_settings(EmbeddingSettings()).call_deadline_sec
    assert LLM_TIMEOUT_SEC >= GatewaySettings().call_deadline_sec


def test_a_build_embeds_fewer_at_once_and_waits_longer_unless_told_to_be_stricter():
    from cfr_v2.llm.embeddings import EmbeddingSettings
    from cfr_v2.procedures.lightrag_engine import build_embedding_settings

    default = build_embedding_settings(EmbeddingSettings())
    assert (default.max_concurrency, default.call_deadline_sec) == (3, 1800)
    set_by_hand = build_embedding_settings(EmbeddingSettings(max_concurrency=1, call_deadline_sec=3600))
    assert (set_by_hand.max_concurrency, set_by_hand.call_deadline_sec) == (1, 3600)


def test_closing_lightrag_stops_its_call_workers(tmp_path):
    """Left running, they fail at exit with "Task was destroyed but it is pending"."""

    async def run():
        await build_test_store(tmp_path, _passages(), FakeEmbeddingClient(), FakeModelClient(responder=_extraction))
        await asyncio.sleep(0)
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    assert asyncio.run(run()) == []


def test_stopping_workers_survives_a_shutdown_that_fails(caplog):
    from types import SimpleNamespace

    from cfr_v2.procedures.lightrag_engine import _stop_workers

    async def broken():
        raise RuntimeError("no")

    stopped = []

    async def fine():
        stopped.append(1)

    role = SimpleNamespace(shutdown=broken)
    rag = SimpleNamespace(
        role_llm_funcs={"extract": role, "query": role},
        llm_model_func=SimpleNamespace(shutdown=fine),
        embedding_func=SimpleNamespace(func=None),
    )
    asyncio.run(_stop_workers(rag))
    assert stopped == [1]
    assert caplog.text.count("could not stop LightRAG's call workers: RuntimeError") == 1


def test_passage_ids_are_stable_and_distinct():
    ids = [passage_id(p) for p in _passages()]
    assert len(set(ids)) == 3 and ids == [passage_id(p) for p in _passages()]


def test_importing_lightrag_leaves_logging_as_it_was():
    """nano-vectordb calls logging.basicConfig() on import, which printed every record twice in the
    worker. A fresh interpreter, as the import happens once per process."""
    pytest.importorskip("lightrag")
    import subprocess
    import sys

    code = (
        "import logging\n"
        "from cfr_v2.procedures.lightrag_engine import _import_lightrag\n"
        "_import_lightrag()\n"
        "root = logging.getLogger()\n"
        "print(len(root.handlers), root.level)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["0", str(logging.WARNING)]


def test_a_block_marks_only_its_own_search_among_searches_at_once(tmp_path):
    pytest.importorskip("lightrag")

    passages, embedder = _passages(), FakeEmbeddingClient()
    blocked_query = "the card was declined at the till although the account was open"

    def blocks_one_claims_keywords(request):
        prompt = request.instructions + request.messages[-1].content
        if "high_level_keywords" in prompt and blocked_query in prompt:
            raise ModelBlockedError("blocked")
        return _extraction(request)

    async def run():
        client = FakeModelClient(responder=blocks_one_claims_keywords)
        await build_test_store(tmp_path, passages, embedder, client)
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm, query_only=True) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            queries = [
                "late fees were charged after the customer had already agreed a plan",
                blocked_query,
                "a hardship payment plan was refused without a reason being given",
            ]
            return await asyncio.gather(
                *(search.search(ProcedureSearchRequest(query=q, redacted=True)) for q in queries)
            ), llm.blocked

    found, blocked_calls = asyncio.run(run())
    assert [f.blocked for f in found] == [False, True, False]
    assert blocked_calls == 1  # the process's count still sees it


@pytest.mark.parametrize("query_only", [True, False])
def test_searching_leaves_the_llm_cache_file_alone_only_when_opened_for_queries(tmp_path, query_only):
    pytest.importorskip("lightrag")

    passages, embedder = _passages(), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    cache = tmp_path / "kv_store_llm_response_cache.json"

    async def build():
        await build_test_store(tmp_path, passages, embedder, client)

    async def search():
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm, query_only=query_only) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            for query in ("late fees waived after a plan was agreed", "why was the card declined at the till"):
                await search.search(ProcedureSearchRequest(query=query, redacted=True))
            return llm.calls

    asyncio.run(build())
    before = cache.read_bytes()
    calls = asyncio.run(search())
    assert calls == 2  # a keyword call per search either way: nothing is read from the cache
    assert (cache.read_bytes() == before) is query_only  # opened for queries: never rewritten


def test_a_cases_searches_share_one_embedding_call_and_find_what_each_alone_finds(tmp_path):
    pytest.importorskip("lightrag")

    passages, embedder = _passages(), FakeEmbeddingClient()
    client = FakeModelClient(responder=_extraction)
    requests = [
        ProcedureSearchRequest(
            query="late fees were charged after a plan was agreed",
            redacted=True,
            low_level_keywords=("late fees", "payment plan"),
            high_level_keywords=("fees",),
        ),
        ProcedureSearchRequest(
            query="the card was declined at the till", redacted=True, low_level_keywords=("card declined",)
        ),
    ]

    async def run():
        await build_test_store(tmp_path, passages, embedder, client)
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm, query_only=True) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            calls, embeds = llm.calls, len(embedder.calls)
            together = await search.search_many(requests)
            shared = (llm.calls - calls, len(embedder.calls) - embeds, llm.query_vector_misses)
            alone = [await search.search(r) for r in requests]
        return together, shared, alone

    together, shared, alone = asyncio.run(run())
    assert shared == (0, 1, 0)  # no keyword call of LightRAG's own; one embedding call; nothing missed
    assert [r.hits for r in together] == [r.hits for r in alone] and together[0].hits


def test_a_query_whose_keywords_the_model_does_not_write_is_still_searched(tmp_path):
    """LightRAG gives up without searching when a long query gets no keywords, which would read as
    "nothing found" although the section is there."""
    passages, embedder = _passages(), FakeEmbeddingClient()

    def no_keywords(request):
        if "high_level_keywords" in request.instructions + request.messages[-1].content:
            return {"text": "{}"}
        return _extraction(request)

    async def run():
        client = FakeModelClient(responder=no_keywords)
        await build_test_store(tmp_path, passages, embedder, client)
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm, query_only=True) as rag:
            search = LightRagProcedureSearch(rag, REF, passages, llm)
            query = "late fees are waived when the customer has already agreed a payment plan"
            return await search.search(ProcedureSearchRequest(query=query, redacted=True))

    found = asyncio.run(run())
    assert not found.blocked and "Late fees" in {h.section_title for h in found.hits}
