"""Document search (C07): one adapter for the LightRAG stores, with made-up searches and a real one."""

from __future__ import annotations

import asyncio
import threading

import pytest

from cfr_v2.contracts import (
    ChcHit,
    ChcSearchRequest,
    ChcSearchResult,
    EvidenceResultStatus,
    ProcedureHit,
    ProcedureSearchRequest,
    ProcedureSearchResult,
    RequestPoint,
    SearchSpec,
)
from cfr_v2.retrieval import DocumentSearchAdapter, RetrievalFailedError, RetrievalSettings
from cfr_v2.retrieval.documents import CHC, PROCEDURES, article_citation, procedure_citation
from tests.unit.retrieval.contract import SNAPSHOT, AdapterContract, Case, context, request_for, run

H = "a" * 64


def _chc_hit(text, rank):
    return ChcHit(
        article_key="k",
        article_title="Pending charges",
        url="https://help.example.com/pending",
        source_sha256=H,
        section_index=2,
        section_title="Releases",
        part=1,
        text=text,
        rank=rank,
    )


def _procedure_hit(text, rank):
    return ProcedureHit(
        procedure_name="Authorizations",
        file_name="a.pdf",
        source_sha256=H,
        section_index=4,
        section_title="Holds",
        part=1,
        page_start=3,
        page_end=4,
        text=text,
        rank=rank,
    )


class Store:
    """A search over made-up texts: ``answers`` maps a query to its texts, or to "blocked"."""

    def __init__(self, answers, kind=CHC):
        self.answers, self.kind, self.asked, self.opened, self.closed = answers, kind, [], 0, 0

    async def search_many(self, requests):
        self.asked.append(requests)
        return [self._found(self.answers.get(r.query, ())) for r in requests]

    def _found(self, texts):
        blocked, texts = texts == "blocked", () if texts == "blocked" else texts
        hit = _chc_hit if self.kind == CHC else _procedure_hit
        hits = tuple(hit(t, rank) for t, rank in zip(texts, (1, 4, 9), strict=False))  # the engine's ranks skip
        if self.kind == CHC:
            return ChcSearchResult(chc_ref=SNAPSHOT, blocked=blocked, hits=hits)
        return ProcedureSearchResult(procedures_ref=SNAPSHOT, blocked=blocked, hits=hits)

    async def open(self, snapshot, stack):
        self.opened += 1
        await asyncio.sleep(0)

        async def close():
            self.closed += 1

        stack.push_async_callback(close)
        return self


def _adapter(store, **settings):
    if store.kind == CHC:
        kind = ("chc_snapshot", store.open, ChcSearchRequest, article_citation)
    else:
        kind = ("procedure_snapshot", store.open, ProcedureSearchRequest, procedure_citation)
    return DocumentSearchAdapter(store.kind, *kind, RetrievalSettings(**settings))


def _point(point_id, query, **keywords):
    return RequestPoint(point_id=point_id, question="q?", search=SearchSpec(query=query, **keywords))


POINTS = (
    _point("v1", "pending", low_level_keywords=("hold",), high_level_keywords=("holds",)),
    _point("v2", "browser"),
)


class TestDocumentSearchKeepsTheContract(AdapterContract):
    kind = CHC

    def answers(self):
        return Case(_adapter(Store({"pending": ("one", "two")}, self.kind)), request_for(self.kind, POINTS))

    def finds_nothing(self):
        return Case(_adapter(Store({}, self.kind)), request_for(self.kind, POINTS))

    def cannot_answer(self):
        blocked = Store({"pending": "blocked", "browser": "blocked"}, self.kind)
        return Case(_adapter(blocked), request_for(self.kind, POINTS))


class TestTheProcedureStoreKeepsTheContract(TestDocumentSearchKeepsTheContract):
    kind = PROCEDURES


def test_each_point_is_one_search_with_its_own_words_and_the_settings_limits():
    store = Store({"pending": ("one",)})
    run(_adapter(store), request_for(CHC, POINTS))
    (asked,) = store.asked  # together, so they share one embedding call
    assert [(r.query, r.low_level_keywords, r.high_level_keywords) for r in asked] == [
        ("pending", ("hold",), ("holds",)),
        ("browser", (), ()),
    ]
    assert {(r.limit, r.max_per_document, r.redacted) for r in asked} == {(5, 2, True)}


def test_passages_cite_their_section_and_are_ranked_from_one():
    result = run(_adapter(Store({"pending": ("one", "two")})), request_for(CHC, POINTS))
    assert [(p.point_id, p.text, p.rank) for p in result.passages] == [("v1", "one", 1), ("v1", "two", 2)]
    article = result.passages[0]
    assert (article.snapshot, article.document, article.section, article.url, article.page_start) == (
        SNAPSHOT,
        "Pending charges",
        "Releases",
        "https://help.example.com/pending",
        None,
    )
    found = run(_adapter(Store({"pending": ("one",)}, PROCEDURES)), request_for(PROCEDURES, POINTS))
    procedure = found.passages[0]
    assert (procedure.document, procedure.page_start, procedure.page_end, procedure.url) == (
        "Authorizations",
        3,
        4,
        None,
    )


def test_a_blocked_search_is_told_from_one_that_found_nothing():
    some = run(_adapter(Store({"pending": "blocked"})), request_for(CHC, POINTS))
    assert (some.status, some.unanswered_point_ids, some.blocked_point_ids) == (
        EvidenceResultStatus.NOT_FOUND,
        ("v1", "v2"),
        ("v1",),
    )
    every = run(_adapter(Store({"pending": "blocked", "browser": "blocked"})), request_for(CHC, POINTS))
    assert (every.status, every.error_code) == (EvidenceResultStatus.FAILED, "BLOCKED")


def test_a_release_without_the_pin_and_a_point_without_a_search_are_failed():
    adapter = _adapter(Store({}))
    assert run(adapter, request_for(CHC, POINTS), context(chc_snapshot=None)).error_code == "STORE_NOT_PINNED"
    bare = request_for(CHC, (RequestPoint(point_id="v1", question="q?"),))
    assert run(adapter, bare).error_code == "POINT_WITHOUT_SEARCH"  # nor a question long enough


def test_a_store_is_opened_once_for_requests_at_the_same_time_and_closed_once():
    store = Store({"pending": ("one",)})
    adapter = _adapter(store)

    async def both():
        request = request_for(CHC, POINTS)
        await asyncio.gather(*(adapter.retrieve(request, context()) for _ in range(3)))
        await adapter.close()

    asyncio.run(both())
    assert (store.opened, store.closed) == (1, 1)


def test_a_store_that_failed_to_open_is_tried_again_and_one_waiter_leaving_stops_nobody():
    store = Store({"pending": ("one",)})
    trouble = [RetrievalFailedError("STORE_UNAVAILABLE")]
    ready = []

    async def open_search(snapshot, stack):
        if trouble:
            raise trouble.pop()
        await ready[0].wait()
        return await store.open(snapshot, stack)

    adapter = _adapter(store)
    adapter._open_search = open_search
    request = request_for(CHC, POINTS)

    async def steps():
        ready.append(asyncio.Event())
        with pytest.raises(RetrievalFailedError):
            await adapter.retrieve(request, context())
        leaving, staying = (asyncio.create_task(adapter.retrieve(request, context())) for _ in range(2))
        await asyncio.sleep(0)
        leaving.cancel()
        await asyncio.sleep(0)
        ready[0].set()
        assert (await staying).answered_point_ids == {"v1"}
        assert leaving.cancelled()

    asyncio.run(steps())
    assert store.opened == 1


def test_opening_a_store_reads_its_snapshot_off_the_loop(monkeypatch):
    """8,200 articles read on the loop would hold up every model call of the process."""
    from contextlib import AsyncExitStack

    from cfr_v2.chc.store_search import open_chc_search
    from cfr_v2.procedures.store_search import open_procedure_search
    from cfr_v2.stores import opening as stores

    seen = []

    def read(*args):
        seen.append(threading.current_thread())
        raise stores.ProcedureStoreError("no store")

    monkeypatch.setattr(stores, "snapshot_store", read)

    async def opening():
        async with AsyncExitStack() as stack:
            for open_store in (open_chc_search, open_procedure_search):
                with pytest.raises(stores.ProcedureStoreError, match="no store"):
                    await open_store(SNAPSHOT, stack, artifacts=None, db=_Db(), url="", embedder=None, client=None)

    asyncio.run(opening())
    assert len(seen) == 2 and threading.main_thread() not in seen


class _Db:
    class driver:
        class Error(Exception):
            pass


def test_an_unreachable_stores_database_is_raised_and_a_wrong_store_is_failed(monkeypatch):
    from cfr_v2.retrieval import document_adapters
    from cfr_v2.stores import opening as stores

    trouble = {}

    def read(*args):
        raise trouble["error"]

    monkeypatch.setattr(stores, "snapshot_store", read)
    adapter = document_adapters(None, _Db(), "", None, None)[CHC]
    trouble["error"] = _Db.driver.Error("down")
    with pytest.raises(stores.StoresUnreachableError):
        run(adapter, request_for(CHC, POINTS))
    trouble["error"] = stores.ProcedureStoreError("not complete")
    assert run(adapter, request_for(CHC, POINTS)).error_code == "STORE_UNAVAILABLE"


def test_a_real_search_error_is_never_read_as_nothing_found(tmp_path):
    """LightRAG reports no results and an error differently; an embedding outage must not become
    NOT_FOUND. On a test store, through the engine itself."""
    pytest.importorskip("lightrag")
    from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
    from cfr_v2.llm.client import ModelRateLimitedError
    from cfr_v2.procedures.store_search import LightRagProcedureSearch
    from cfr_v2.stores.engine import GatewayLlm
    from tests.unit.procedures.test_lightrag import _extraction, _passages, build_test_store, open_test_rag

    passages, embedder, client = _passages(), FakeEmbeddingClient(), FakeModelClient(responder=_extraction)
    point = _point("v1", "late fees waived", low_level_keywords=("late fees",), high_level_keywords=("fees",))
    request = request_for(PROCEDURES, (point,))

    async def go():
        await build_test_store(tmp_path, passages, embedder, client)
        llm = GatewayLlm(client)
        async with open_test_rag(tmp_path, embedder, llm, query_only=True) as rag:

            async def open_search(snapshot, stack):
                return LightRagProcedureSearch(rag, snapshot, passages, llm)

            adapter = DocumentSearchAdapter(
                PROCEDURES, "procedure_snapshot", open_search, ProcedureSearchRequest, procedure_citation
            )
            found = await adapter.retrieve(request, context())

            async def down(*args, **kwargs):
                raise ModelRateLimitedError("429")

            embedder.embed = down
            with pytest.raises(ModelRateLimitedError):
                await adapter.retrieve(request, context())
            return found

    found = asyncio.run(go())
    assert found.status is EvidenceResultStatus.ANSWERED
    assert ("Collections", "Late fees") in {(p.document, p.section) for p in found.passages}


def test_a_query_too_short_to_search_gives_way_to_the_question():
    """LightRAG would refuse it, and the other points' searches with it."""
    store = Store({"pending": ("one",), "Was the hold released?": ("two",)})
    short = RequestPoint(point_id="v2", question="Was the hold released?", search=SearchSpec(query="NA"))
    result = run(_adapter(store), request_for(CHC, (POINTS[0], short)))
    assert result.status is EvidenceResultStatus.ANSWERED
    assert [r.query for r in store.asked[0]] == ["pending", "Was the hold released?"]


@pytest.mark.parametrize("failure", [None, "STORE_UNAVAILABLE"])
def test_an_opening_nobody_waits_for_is_kept_if_it_worked_and_forgotten_if_not(failure):
    store, request = Store({"pending": ("one",)}), request_for(CHC, POINTS)
    trouble = [RetrievalFailedError(failure)] if failure else []

    async def steps():
        gate = asyncio.Event()

        async def open_search(snapshot, stack):
            await gate.wait()
            if trouble:
                raise trouble.pop()
            return await store.open(snapshot, stack)

        adapter = _adapter(store)
        adapter._open_search = open_search
        waiting = asyncio.create_task(adapter.retrieve(request, context()))
        await asyncio.sleep(0)
        waiting.cancel()
        gate.set()
        for _ in range(9):  # the opening ends with nobody waiting for it
            await asyncio.sleep(0)
        assert (await adapter.retrieve(request, context())).answered_point_ids == {"v1"}

    asyncio.run(steps())
    assert store.opened == 1


def test_a_stuck_opening_is_given_up_so_the_next_request_starts_another(monkeypatch):
    from cfr_v2.retrieval import documents

    monkeypatch.setattr(documents, "OPEN_TIMEOUT_SEC", 0.01)
    store, request = Store({"pending": ("one",)}), request_for(CHC, POINTS)

    async def stuck(snapshot, stack):
        await asyncio.sleep(60)

    async def steps():
        adapter = _adapter(store)
        adapter._open_search = stuck
        with pytest.raises(TimeoutError):
            await adapter.retrieve(request, context())
        adapter._open_search = store.open
        assert (await adapter.retrieve(request, context())).answered_point_ids == {"v1"}

    asyncio.run(steps())
