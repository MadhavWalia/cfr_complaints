"""C07's document search: the LightRAG stores (procedures, CHC, later the policies), one adapter class.

A point is one search, with the query and keywords C05 wrote (``SearchSpec``); a request's searches
share one embedding call (``search_many``, LDR-0044). The top passages come back per point, found and
not judged (C07 decision 2). The stores differ only in how one is opened and in what a hit cites.

A store is opened once per snapshot and kept: opening reads every document of the snapshot, to check
that the store holds exactly that. Use an adapter from one event loop (``ModelLoop``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from typing import Any

from cfr_v2.contracts import (
    ChcHit,
    ChcSearchRequest,
    EvidencePassage,
    EvidenceRequest,
    EvidenceResult,
    EvidenceResultStatus,
    ProcedureHit,
    ProcedureSearchRequest,
    RequestPoint,
)
from cfr_v2.telemetry import get_logger

from .adapter import RetrievalContext, RetrievalFailedError, RetrievalSettings

logger = get_logger(__name__)

PROCEDURES, CHC = "documents.cfr_procedures", "documents.chc"
VERSION = "1"  # both services' version in the registry
# Above the gateway clients' own deadlines (a search is an embedding call and, without keywords, a
# model call, each retried for up to 10 and 20 minutes): they decide when to give up, not this.
TIMEOUT_SEC = 2400.0

OPEN_TIMEOUT_SEC = 900.0  # an opening stuck on a dead connection must not hold its snapshot for good
MIN_QUERY_CHARS = 3  # LightRAG refuses a shorter query, and with it the whole request

OpenSearch = Callable[[str, AsyncExitStack], Awaitable[Any]]  # (snapshot ref, what to close) -> a LightRagSearch


def procedure_citation(hit: ProcedureHit) -> dict[str, Any]:
    dates = [d for d in (hit.monthly_revision_date, hit.annual_review_date) if d]
    return {
        "document": hit.procedure_name,
        "page_start": hit.page_start,
        "page_end": hit.page_end,
        "revised_on": max(dates, default=None),
    }


def article_citation(hit: ChcHit) -> dict[str, Any]:
    return {"document": hit.article_title, "url": hit.url}


def _query(point: RequestPoint) -> str:
    """The point's query, or its question when the query is missing or too short to search with."""
    for text in (point.search.query if point.search else "", point.question):
        if len(text.strip()) >= MIN_QUERY_CHARS:
            return text
    raise RetrievalFailedError("POINT_WITHOUT_SEARCH")


class DocumentSearchAdapter:
    """``documents.*``: a request's points searched in the store of the snapshot the release pins."""

    timeout_sec = TIMEOUT_SEC

    def __init__(
        self,
        service_id: str,
        pin: str,  # the manifest field naming the snapshot
        open_search: OpenSearch,
        search_request: type[ProcedureSearchRequest | ChcSearchRequest],
        citation: Callable[[Any], dict[str, Any]],
        settings: RetrievalSettings | None = None,
        version: str = VERSION,
    ) -> None:
        self.service_id = service_id
        self.version = version
        self.pin = pin
        self._open_search = open_search
        self._search_request = search_request
        self._citation = citation
        self._settings = settings or RetrievalSettings()
        self._opening: dict[str, asyncio.Task[Any]] = {}
        self._stack = AsyncExitStack()

    async def retrieve(self, request: EvidenceRequest, context: RetrievalContext) -> EvidenceResult:
        snapshot = getattr(context.manifest, self.pin)
        if snapshot is None:
            raise RetrievalFailedError("STORE_NOT_PINNED")
        queries = [_query(p) for p in request.points]
        search = await self._search(snapshot)
        found = await search.search_many(
            [
                self._search_request(
                    query=query,
                    low_level_keywords=p.search.low_level_keywords if p.search else (),
                    high_level_keywords=p.search.high_level_keywords if p.search else (),
                    limit=self._settings.limit,
                    max_per_document=self._settings.max_per_document,
                    redacted=True,  # C05 writes queries from redacted text, without names or numbers
                )
                for p, query in zip(request.points, queries, strict=True)
            ]
        )
        return self._result(request, snapshot, found)

    def _result(self, request: EvidenceRequest, snapshot: str, found: Sequence[Any]) -> EvidenceResult:
        passages: list[EvidencePassage] = []
        unanswered: list[str] = []
        blocked: list[str] = []
        for point, result in zip(request.points, found, strict=True):
            if not result.hits:
                unanswered.append(point.point_id)
                if result.blocked:
                    blocked.append(point.point_id)
            passages += [
                EvidencePassage(
                    point_id=point.point_id,
                    service_id=self.service_id,
                    snapshot=snapshot,
                    source_sha256=hit.source_sha256,
                    section_index=hit.section_index,
                    section=hit.section_title,
                    part=hit.part,
                    text=hit.text,
                    rank=rank,  # 1, 2… among the kept; the engine's own rank skips what it left out
                    **self._citation(hit),
                )
                for rank, hit in enumerate(result.hits, start=1)
            ]
        if passages:
            status = EvidenceResultStatus.PARTIAL if unanswered else EvidenceResultStatus.ANSWERED
        elif len(blocked) == len(request.points):
            status = EvidenceResultStatus.FAILED
        else:
            status = EvidenceResultStatus.NOT_FOUND
        return EvidenceResult(
            request_id=request.request_id,
            service_id=self.service_id,
            service_version=self.version,
            status=status,
            passages=tuple(passages),
            unanswered_point_ids=tuple(unanswered),
            blocked_point_ids=tuple(blocked),
            error_code="BLOCKED" if status is EvidenceResultStatus.FAILED else None,
        )

    async def _search(self, snapshot: str) -> Any:
        """The snapshot's search, opened by the first request that needs it and kept. One that fails to
        open is forgotten as it fails, whoever is still waiting, so the next request tries again. A
        caller that gives up doesn't stop the others' opening."""
        opening = self._opening.get(snapshot)
        if opening is None:
            opening = self._opening[snapshot] = asyncio.create_task(self._open(snapshot))

            def forget_failed(task: asyncio.Task[Any]) -> None:
                if (task.cancelled() or task.exception() is not None) and self._opening.get(snapshot) is task:
                    del self._opening[snapshot]

            opening.add_done_callback(forget_failed)  # before any waiter's, so a retry never finds it
        return await asyncio.shield(opening)

    async def _open(self, snapshot: str) -> Any:
        stack = AsyncExitStack()
        try:
            async with asyncio.timeout(OPEN_TIMEOUT_SEC):
                search = await self._open_search(snapshot, stack)
        except BaseException:
            await stack.aclose()
            raise
        self._stack.push_async_callback(stack.aclose)
        logger.info("retrieval: the store of %s opened for %s", snapshot, self.service_id)
        return search

    async def close(self) -> None:
        opening, self._opening = list(self._opening.values()), {}
        for task in opening:
            task.cancel()
        await asyncio.gather(*opening, return_exceptions=True)
        stack, self._stack = self._stack, AsyncExitStack()
        await stack.aclose()


def document_adapters(
    artifacts: Any, db: Any, url: str, embedder: Any, client: Any, settings: RetrievalSettings | None = None
) -> dict[str, DocumentSearchAdapter]:
    """The connected document services' adapters, by service id. ``db`` is the stores database's pool,
    closed by the caller."""
    from cfr_v2.chc.store_search import open_chc_search
    from cfr_v2.procedures.store_search import open_procedure_search

    def opener(open_store: Any) -> OpenSearch:
        async def open_search(snapshot: str, stack: AsyncExitStack) -> Any:
            from cfr_v2.stores.engine import StoreMismatchError
            from cfr_v2.stores.opening import ProcedureStoreError, StoresUnreachableError

            try:
                return await open_store(
                    snapshot, stack, artifacts=artifacts, db=db, url=url, embedder=embedder, client=client
                )
            except StoresUnreachableError:
                raise  # our database: the run is retried
            except (ProcedureStoreError, StoreMismatchError) as exc:
                logger.error("retrieval: no store to search: %s", exc)  # names and counts; says what to do
                raise RetrievalFailedError("STORE_UNAVAILABLE") from exc

        return open_search

    return {
        PROCEDURES: DocumentSearchAdapter(
            PROCEDURES,
            "procedure_snapshot",
            opener(open_procedure_search),
            ProcedureSearchRequest,
            procedure_citation,
            settings,
        ),
        CHC: DocumentSearchAdapter(
            CHC, "chc_snapshot", opener(open_chc_search), ChcSearchRequest, article_citation, settings
        ),
    }
