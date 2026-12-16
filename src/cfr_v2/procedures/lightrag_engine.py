"""LightRAG behind ``procedure.search`` (LDR-0019), on a store in Postgres (LDR-0049).

Knowledge graph and vectors, in ``mix`` mode, over the redacted sections of a snapshot's current
procedures: a LightRAG document per procedure, a chunk per section (``cfr_v2.stores.build``). A hit
goes back to its section, pages and dates through ``SectionMatcher``, as LightRAG keeps none of them.

Every model call goes through our gateway clients (``GatewayLlm``, ``_embedding_func``).
``open_store_rag`` opens a store's workspace; building and appending are ``cfr_v2.stores.build``'s.
``lightrag-hku`` is an optional dependency, imported only here.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from cfr_v2.contracts import (
    ProcedureHit,
    ProcedureSearchRequest,
    ProcedureSearchResult,
)
from cfr_v2.llm import EmbeddingClient, ModelBlockedError, ModelClient, ModelRequest, UnredactedPayloadError
from cfr_v2.llm.client import ChatTurn
from cfr_v2.llm.embeddings import EmbeddingSettings, embed_allowing_blocks
from cfr_v2.stores import STORAGES, StoreRecord, export_lightrag_environment
from cfr_v2.telemetry import get_logger, record_stage, set_attributes, span

from .search import Passage
from .sections import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS, SectionMatcher

logger = get_logger(__name__)

PROGRAM_VERSION = "lightrag-1"
# Model and embedding calls are tagged by the store's kind (LDR-0051): ``stores.<kind>`` for model
# calls, ``stores.<kind>.index`` and ``stores.<kind>.query`` for embeddings.
EMBEDDING_TOKEN_LIMIT = 8192
LLM_TIMEOUT_SEC = 1200  # as the gateway client's deadline: it does the retrying
BUILD_EMBEDDING_CONCURRENCY = 3  # the gateway answered 429 hundreds of times at 5; embeddings were never the slow part
BUILD_EMBEDDING_DEADLINE_SEC = 1800.0  # a 429 storm outlasted 600 s and halted a batch; nobody waits on a build
EMBEDDING_TIMEOUT_SEC = int(
    BUILD_EMBEDDING_DEADLINE_SEC
)  # as the client's deadline. LightRAG's default kills a call at
# 60 s and halts the pipeline
EMBEDDING_BATCH = 64  # as the embedding client's. LightRAG's 10 means several calls for one flush
BUILD_PASSES = 3  # failed passages get this many tries in one build; their extraction is cached
STUCK_BATCHES = 3  # this many batches in a row adding nothing means something is down: stop spending
CHUNKS = 50  # chunks LightRAG returns per search, before the per-document cap and the limit
DEFAULT_INSTRUCTIONS = "Follow the instructions in the message."
# LightRAG errors known to carry only ids, counts and storage names. Others can quote a model's
# answer or an entity, so they keep their place in the code and lose their message.
SAFE_LIGHTRAG_ERRORS = (
    "Aborting pipeline batch",
    "Error embedding pending vector ops",
    "Failed to extract document",
    "Merging stage failed",
    "Pipeline halted",
)


class StoreMismatchError(RuntimeError):
    """A LightRAG store used with, or built from, a snapshot other than its own."""


# The last exception named in a traceback LightRAG logs as text: a class name, never its message.
_EXCEPTION_LINE = re.compile(r"((?:[A-Za-z_]\w*\.)*[A-Z]\w*(?:Error|Exception|Interrupt|Exit))(?::.*)?")


class NoTextInLightRagLogs(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if not message.lstrip("[] ").startswith(SAFE_LIGHTRAG_ERRORS):
            if error := _exception_class(message):
                record.msg, record.args = "message withheld (%s:%d; %s)", (record.filename, record.lineno, error)
            else:
                record.msg, record.args = "message withheld (%s:%d)", (record.filename, record.lineno)
        return True


def _exception_class(message: str) -> str | None:
    """The class of the last exception in a traceback logged as text, as ``traceback.format_exc()``
    ends with it: ``pkg.Class: message``."""
    if not message.startswith("Traceback (most recent call last)"):
        return None
    for line in reversed(message.splitlines()):
        if found := _EXCEPTION_LINE.fullmatch(line):
            return found.group(1)
    return None


def build_embedding_settings(settings: EmbeddingSettings) -> EmbeddingSettings:
    """Embeddings for a build: fewer at once, and a deadline long enough to sit out rate limiting.
    A lower concurrency or longer deadline set in the environment is kept."""
    return replace(
        settings,
        max_concurrency=min(settings.max_concurrency, BUILD_EMBEDDING_CONCURRENCY),
        call_deadline_sec=max(settings.call_deadline_sec, BUILD_EMBEDDING_DEADLINE_SEC),
    )


# One search's own count of gateway blocks (a one-item list, so the calls LightRAG runs in copies of
# the search's context add to it). The counters on ``GatewayLlm`` are the whole process's: searches
# run at once, so a change in them can't say whose call was blocked.
_SEARCH_BLOCKS: ContextVar[list[int] | None] = ContextVar("lightrag_search_blocks", default=None)


def _count_search_block() -> None:
    if (blocks := _SEARCH_BLOCKS.get()) is not None:
        blocks[0] += 1


# A case's query vectors, embedded together before its searches (``search_many``, LDR-0044): the
# query embedding function looks each text up here first. Per call, so cases never share vectors.
_QUERY_VECTORS: ContextVar[dict[str, np.ndarray] | None] = ContextVar("lightrag_query_vectors", default=None)


class GatewayLlm:
    """LightRAG's model function over our client. A blocked call gives an empty answer, so one
    firewall block costs that chunk's graph entries, not the build."""

    def __init__(self, client: ModelClient) -> None:
        self.client = client
        self.kind = "procedures"  # the store's, set when it is opened: its calls and metrics carry them
        self.store = "none"
        self.calls = 0
        self.blocked = 0
        self.blocked_embeddings = 0
        self.query_embedding_calls = 0  # gateway calls for query vectors
        self.query_vector_misses = 0  # query texts a case's lookup didn't hold: should stay 0
        self.reset_timings()

    def label(self, kind: str, store: str) -> None:
        self.kind, self.store = kind, store

    @property
    def program(self) -> str:
        return f"stores.{self.kind}"

    def stage(self, stage: str, seconds: float, outcome: str = "ok") -> None:
        record_stage(stage, seconds, outcome, kind=self.kind, store=self.store)

    def reset_timings(self) -> None:
        self.slowest_call = self.slowest_embedding = 0.0
        self.embedding_calls = 0

    async def __call__(
        self, prompt: str, system_prompt: str | None = None, history_messages: Sequence[dict] | None = None, **_: Any
    ) -> str:
        turns = [
            ChatTurn(role=m["role"], content=m["content"])
            for m in history_messages or ()
            if m.get("role") in ("user", "assistant")
        ]
        request = ModelRequest(
            program_id=self.program,
            program_version=PROGRAM_VERSION,
            case_id=f"stores-{self.kind}",
            task_id="lightrag",
            instructions=system_prompt or DEFAULT_INSTRUCTIONS,
            inputs={},
            redacted=True,
            messages=(*turns, ChatTurn(role="user", content=prompt)),
        )
        self.calls += 1
        started, outcome = time.monotonic(), "failed"
        try:
            response = await self.client.complete(request)
            outcome = "ok"
        except ModelBlockedError:
            outcome = "blocked"
            self.blocked += 1
            _count_search_block()
            logger.warning(
                "lightrag: the gateway blocked a model call (%d so far); it gives an empty answer", self.blocked
            )
            return ""
        finally:
            took = time.monotonic() - started
            self.slowest_call = max(self.slowest_call, took)
            self.stage("model_call", took, outcome)
        return str(response.output["text"])


def _embedding_func(embedder: EmbeddingClient, llm: GatewayLlm):
    """LightRAG can't tell which record failed a flush and keeps them all for the next one, so a
    single blocked text would halt every later flush. A blocked text stored while indexing gets a
    vector that matches nothing, and stays reachable through the graph. Not a zero vector: the
    store normalises it to NaN, which ranks first in every search."""
    from lightrag.utils import EmbeddingFunc

    unmatched = np.zeros(embedder.dimensions, dtype=np.float32)
    unmatched[0] = 1.0

    async def embed(texts: list[str], context: str | None = None, **_: Any) -> np.ndarray:
        if context == "query":
            known = _QUERY_VECTORS.get()
            if known is None:
                llm.query_embedding_calls += 1
                return np.asarray(await embedder.embed(texts, purpose=f"{llm.program}.query", redacted=True), dtype=np.float32)
            missing = list(dict.fromkeys(t for t in texts if t not in known))
            if missing:  # costs a call, never a wrong vector
                llm.query_vector_misses += len(missing)
                llm.query_embedding_calls += 1
                fresh = await embedder.embed(missing, purpose=f"{llm.program}.query", redacted=True)
                known = {**known, **{t: np.asarray(v, dtype=np.float32) for t, v in zip(missing, fresh, strict=True)}}
            return np.stack([known[t] for t in texts])
        started = time.monotonic()
        found = await embed_allowing_blocks(embedder, texts, purpose=f"{llm.program}.index", redacted=True)
        took = time.monotonic() - started
        llm.embedding_calls += 1
        llm.slowest_embedding = max(llm.slowest_embedding, took)
        llm.stage("embedding", took)
        blocked = sum(v is None for v in found)
        if blocked:
            llm.blocked_embeddings += blocked
            logger.warning(
                "lightrag: the gateway blocked %d of %d texts to embed (%d so far); vector search won't find them",
                blocked,
                len(texts),
                llm.blocked_embeddings,
            )
        return np.asarray([unmatched if v is None else v for v in found], dtype=np.float32)

    # "Asymmetric" is what makes LightRAG pass the context through, or a query looks like indexing.
    return EmbeddingFunc(
        embedding_dim=embedder.dimensions,
        max_token_size=EMBEDDING_TOKEN_LIMIT,
        func=embed,
        supports_asymmetric=True,
    )


def _trace_flushes(rag: Any, llm: GatewayLlm) -> None:
    """A span around LightRAG's save after each passage: its embeddings, the storage lock they are
    made under, and the file writes. The method is private, so a version without it only loses
    this span, and it never changes what the flush does."""
    flush = getattr(rag, "_insert_done", None)
    if flush is None:
        logger.warning("lightrag: no _insert_done in this version, so flushes won't be traced")
        return

    async def traced(*args: Any, **kwargs: Any) -> None:
        started, outcome = time.monotonic(), "failed"
        with span("stores.build.flush", kind=llm.kind, store=llm.store) as flush_span:
            try:
                await flush(*args, **kwargs)
                outcome = "ok"
            finally:
                set_attributes(flush_span, outcome=outcome)
                llm.stage("flush", time.monotonic() - started, outcome)

    rag._insert_done = traced


def _import_lightrag() -> Any:
    """LightRAG's class, imported without its side effect on logging. nano-vectordb, which LightRAG
    loads, calls ``logging.basicConfig(level=INFO)`` on import: on a root logger without handlers that
    adds one, and every record after it is printed a second time, outside our formatter and masker."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        import nano_vectordb  # noqa: F401 - imported here so its basicConfig runs inside this guard
        from lightrag import LightRAG
    finally:
        for handler in [h for h in root.handlers if h not in handlers]:
            root.removeHandler(handler)
        root.setLevel(level)
    return LightRAG


STORES_WORKDIR = Path("var/lightrag")  # LightRAG still wants a working directory; Postgres holds the store


@asynccontextmanager
async def open_store_rag(
    record: StoreRecord,
    url: str,
    embedder: EmbeddingClient,
    llm: GatewayLlm,
    *,
    concurrency: int = 16,
    query_only: bool = False,
    root: Path = STORES_WORKDIR,
) -> AsyncIterator[Any]:
    """A store in Postgres (LDR-0049): the workspace named after ``record`` in the stores database at
    ``url``, on LightRAG's Postgres storages. Refused when the store was embedded with another model
    or size than ``embedder``: its vectors and the queries' would not be comparable. Whether the store
    is complete and holds the right snapshot is the caller's check (it may be building it)."""
    if (record.embedding_model, record.embedding_dimensions) != (embedder.model_id, embedder.dimensions):
        raise StoreMismatchError(
            f"store {record.name} was embedded with {record.embedding_model} ({record.embedding_dimensions}), "
            f"not {embedder.model_id} ({embedder.dimensions})"
        )
    export_lightrag_environment(url)
    llm.label(str(record.kind), record.name)
    storage = {"workspace": record.name, **STORAGES}
    async with _opened(
        root / record.name, embedder, llm, concurrency=concurrency, query_only=query_only, storage=storage
    ) as rag:
        yield rag


@asynccontextmanager
async def _opened(
    workdir: Path,
    embedder: EmbeddingClient,
    llm: GatewayLlm,
    *,
    concurrency: int,
    query_only: bool,
    storage: Mapping[str, str],
) -> AsyncIterator[Any]:
    """LightRAG with cfr's models, embedding, chunking and caches, on ``storage`` (its workspace and
    storage classes: Postgres for every store; LightRAG's defaults only for tests).

    ``query_only``: for searching. LightRAG's query cache is then off: it would cache each query's
    keywords for queries that almost never repeat. The extraction cache, which builds, appends and
    deletes use, has its own switch and stays on."""
    LightRAG = _import_lightrag()

    # A plain function on purpose: LightRAG deep-copies its configuration on every extraction, which
    # would reach the gateway client's locks through an object. Functions are copied by reference.
    async def model_func(*args: Any, **kwargs: Any) -> str:
        return await llm(*args, **kwargs)

    workdir.mkdir(parents=True, exist_ok=True)
    rag = LightRAG(
        working_dir=str(workdir),
        **storage,
        llm_model_func=model_func,
        embedding_func=_embedding_func(embedder, llm),
        embedding_batch_num=EMBEDDING_BATCH,
        chunk_token_size=CHUNK_TOKENS,
        chunk_overlap_token_size=CHUNK_OVERLAP_TOKENS,
        llm_model_max_async=concurrency,
        max_parallel_insert=concurrency,  # procedures at once; their sections extract up to llm_model_max_async
        default_llm_timeout=LLM_TIMEOUT_SEC,
        default_embedding_timeout=EMBEDDING_TIMEOUT_SEC,
        enable_llm_cache=not query_only,
    )
    for name in ("lightrag", "nano-vectordb"):  # at INFO they print entity names and queries
        logging.getLogger(name).setLevel(logging.ERROR)
    for name in ("httpx", "httpx2"):  # a line per request would bury everything else
        logging.getLogger(name).setLevel(logging.WARNING)
    lightrag_logs = logging.getLogger("lightrag")
    if not any(isinstance(f, NoTextInLightRagLogs) for f in lightrag_logs.filters):
        lightrag_logs.addFilter(NoTextInLightRagLogs())
    await rag.initialize_storages()
    _trace_flushes(rag, llm)
    try:
        yield rag
    finally:
        try:
            await rag.finalize_storages()
        finally:
            await _stop_workers(rag)


async def _stop_workers(rag: Any) -> None:
    """LightRAG runs each model role (extract, keyword, query) and the embeddings through its own
    queue workers, and closing the storages leaves them running. Left to the end of the event loop,
    they fail one by one with "Task was destroyed but it is pending" and "no running event loop"."""
    roles = getattr(rag, "role_llm_funcs", None) or {}
    funcs = [*roles.values(), rag.llm_model_func, getattr(rag.embedding_func, "func", None)]
    seen: set[int] = set()
    for func in funcs:
        shutdown = getattr(func, "shutdown", None)
        if shutdown is None or id(func) in seen:
            continue
        seen.add(id(func))
        try:
            await shutdown()
        except Exception as exc:  # noqa: BLE001 - the build is saved by now; a worker that won't stop is only noise
            # LightRAG's shutdown errors name its queues, not documents: the message says which
            logger.warning("lightrag: could not stop LightRAG's call workers: %s: %.200s", type(exc).__name__, exc)


@dataclass
class _Progress:
    processed: int
    failed: dict[str, str]  # passage id -> reason
    queued: int


def _reason(error: str | None) -> str:
    """A fixed word, as LightRAG's stored message can quote text."""
    message = (error or "").lower()
    if "cancelled by internal error" in message:
        return "halted"
    if "block" in message:
        return "blocked"
    if "timeout" in message or "timed out" in message:
        return "timeout"
    return "other"


def _reasons(failed: Mapping[str, str]) -> str:
    return ", ".join(f"{reason} {count}" for reason, count in Counter(failed.values()).most_common())


def _sample(ids: Iterable[str], shown: int = 10) -> str:
    ordered = sorted(ids)
    more = f" and {len(ordered) - shown} more" if len(ordered) > shown else ""
    return ", ".join(ordered[:shown]) + more


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60}h {minutes % 60}m" if minutes >= 60 else f"{minutes}m"


async def _progress(rag: Any, ids: set[str]) -> _Progress:
    """Ours only: LightRAG also keeps a FAILED row for each duplicate insert, under its own id."""
    from lightrag.base import DocStatus

    rows = await rag.doc_status.get_docs_by_statuses(list(DocStatus))
    processed = queued = 0
    reasons: dict[str, str] = {}
    for doc_id, row in rows.items():
        if doc_id not in ids:
            continue
        if row.status == DocStatus.PROCESSED:
            processed += 1
        elif row.status == DocStatus.FAILED:
            reasons[doc_id] = _reason(row.error_msg)
        else:
            queued += 1
    return _Progress(processed, reasons, queued)


async def _clear_failed(rag: Any) -> int:
    """LightRAG never retries a failed document by itself, and a second insert is a duplicate."""
    from lightrag.base import DocStatus

    cleared = 0
    for doc_id in await rag.doc_status.get_docs_by_statuses([DocStatus.FAILED]):
        result = await rag.adelete_by_doc_id(doc_id)
        if result.status == "success":
            cleared += 1
        else:
            logger.warning("lightrag: could not clear failed passage %s: %s", doc_id, result.status)
    return cleared


def query_texts(request: ProcedureSearchRequest) -> list[str]:
    """What LightRAG embeds for a ``mix`` query with its keywords given: the query, then each list
    joined as it joins them (``", "``, ``kg_query``). A difference costs a call, not a result."""
    texts = [request.query]
    texts += [", ".join(k) for k in (request.low_level_keywords, request.high_level_keywords) if k]
    return texts


class LightRagSearch:
    """A ``mix`` search over a store, its chunks matched back to the snapshot's passages. Procedures
    and CHC (LDR-0050) differ only in their hits and result: ``_hit`` and ``_result``. A request needs
    ``query``, ``limit``, ``max_per_document``, ``redacted`` and the two keyword lists."""

    def __init__(self, rag: Any, passages: Sequence[Any], llm: GatewayLlm) -> None:
        self.rag = rag
        self.llm = llm
        self.matcher = SectionMatcher(passages)  # a hit back to its section (LDR-0049 decision 7)

    def _hit(self, passage: Any, rank: int) -> Any:
        raise NotImplementedError

    def _result(self, *, blocked: bool, hits: tuple[Any, ...]) -> Any:
        raise NotImplementedError

    async def search(self, request: Any) -> Any:
        """A span per search (LDR-0051), under the caller's: the store, its hits, whether a call was blocked."""
        started = time.monotonic()
        with span("stores.search", kind=self.llm.kind, store=self.llm.store) as search_span:
            result = await self._search(request)
            outcome = "blocked" if result.blocked else "ok"
            set_attributes(search_span, hits=len(result.hits), outcome=outcome)
        self.llm.stage("search", time.monotonic() - started, outcome)
        return result

    async def _search(self, request: Any) -> Any:
        from lightrag import QueryParam

        if not request.redacted:
            raise UnredactedPayloadError(f"{self.llm.program}: payload not marked redacted")
        param = QueryParam(
            mode="mix",
            chunk_top_k=CHUNKS,
            enable_rerank=False,
            hl_keywords=list(request.high_level_keywords),  # given: LightRAG writes none of its own
            ll_keywords=list(request.low_level_keywords),
        )
        blocks = [0]  # this search's own: others run at the same time on the same GatewayLlm
        token = _SEARCH_BLOCKS.set(blocks)
        try:
            answer = await self.rag.aquery_data(request.query, param)
            if not answer and not (param.hl_keywords or param.ll_keywords):
                # Given no keywords, and writing none, LightRAG doesn't search at all: an empty answer, not
                # its "no results". The query stands in as the keyword, as it does itself for a short one.
                param.ll_keywords = [request.query]
                answer = await self.rag.aquery_data(request.query, param)
            data = answer.get("data") or {}
        except ModelBlockedError:  # one blocked claim isn't a failed run; anything else is raised
            logger.warning("lightrag: the gateway blocked a search, so it found nothing")
            return self._result(blocked=True, hits=())
        finally:
            _SEARCH_BLOCKS.reset(token)
        seen: set[str] = set()
        per_document: Counter[str] = Counter()
        hits: list[Any] = []
        unmatched = 0
        for rank, chunk in enumerate(data.get("chunks", ()), start=1):
            passage = self.matcher.match(chunk)
            if passage is None:
                unmatched += 1
                continue
            if passage.key in seen:  # two chunks of one cut section are one hit
                continue
            seen.add(passage.key)
            if per_document[passage.document_id] >= request.max_per_document:
                continue
            per_document[passage.document_id] += 1
            hits.append(self._hit(passage, rank))
            if len(hits) == request.limit:
                break
        if unmatched:  # a store that doesn't hold the pinned snapshot's passages, or text that changed
            logger.warning("lightrag: %d chunks of a search matched no passage of the snapshot", unmatched)
        # A blocked keyword call raises nothing: LightRAG just finds less, or nothing
        return self._result(blocked=blocks[0] > 0, hits=tuple(hits))

    async def search_many(self, requests: Sequence[Any]) -> list[Any]:
        """A case's searches together (LDR-0044): every query text embedded in one call, then the
        searches at once, each looking its vectors up instead of calling. Give each request its
        keywords, or LightRAG writes them with a call per search. Results are in request order.

        A blocked embedding call leaves each search to embed for itself, as ``search`` does, so a
        block lands on the searches it concerns."""
        texts = list(dict.fromkeys(t for r in requests for t in query_texts(r)))
        known: dict[str, np.ndarray] | None = None
        if texts:
            try:
                vectors = await self.rag.embedding_func(texts, context="query")  # counted where it calls
                known = {t: np.asarray(v, dtype=np.float32) for t, v in zip(texts, vectors, strict=True)}
            except ModelBlockedError:
                logger.warning("lightrag: the gateway blocked a case's query embeddings; each search embeds its own")
        token = _QUERY_VECTORS.set(known)
        try:
            return list(await asyncio.gather(*(self.search(r) for r in requests)))
        finally:
            _QUERY_VECTORS.reset(token)


class LightRagProcedureSearch(LightRagSearch):
    def __init__(self, rag: Any, procedures_ref: str, passages: Sequence[Passage], llm: GatewayLlm) -> None:
        super().__init__(rag, passages, llm)
        self.procedures_ref = procedures_ref

    async def search(self, request: ProcedureSearchRequest) -> ProcedureSearchResult:
        return await super().search(request)

    def _hit(self, passage: Passage, rank: int) -> ProcedureHit:
        document, section = passage.document, passage.section
        return ProcedureHit(
            procedure_name=document.name,
            file_name=document.file_name,
            source_sha256=document.source_sha256,
            annual_review_date=document.annual_review_date,
            monthly_revision_date=document.monthly_revision_date,
            section_index=section.index,
            section_title=section.title,
            part=section.part,
            page_start=section.page_start,
            page_end=section.page_end,
            text=section.text,
            rank=rank,
        )

    def _result(self, *, blocked: bool, hits: tuple[ProcedureHit, ...]) -> ProcedureSearchResult:
        return ProcedureSearchResult(procedures_ref=self.procedures_ref, blocked=blocked, hits=hits)
