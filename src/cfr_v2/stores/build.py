"""Building a procedure snapshot's store in Postgres, and appending a later snapshot (LDR-0049 decision 8).

**A document per procedure, a chunk per section.** Each CURRENT procedure is one LightRAG document,
``p-<source sha256[:16]>``, named after the procedure; its content is its sections' passage texts
joined with ``SECTION_SEPARATOR``, and LightRAG splits on that separator only, so every section is
exactly one chunk and a hit names its section (``SectionMatcher``).

**Build** (``build_store``): a new store, ``cfr_procedures_<hash12>``, ``building`` until every
procedure is processed. Procedures go in a few at a time; failed ones are cleared and tried again,
up to ``BUILD_PASSES`` passes; three batches in a row adding nothing stop it ("stuck"); a stop asked
for ends it after the batch in progress. Running it again resumes: what is processed is skipped. A
store is ``complete`` only when every procedure is processed: one that failed would lose all its
sections, and routing's snapshot check would refuse the store.

**Append** (``append_store``): the later snapshot's store starts as a copy of the earlier one's,
made inside Postgres (``copy_workspace``: every LightRAG table's rows, vectors and extraction cache
included; no model call), then changes only the difference, procedure by procedure (LDR-0043's
groups): **unchanged** (same text, after LightRAG's cleaning) left alone; **gone** and **changed**
deleted first (LightRAG rebuilds what they shared from cached extractions); **new** and **changed**
inserted as a build does. The earlier store is never touched, so releases pinning it keep working.
Running it again resumes from where it stopped.

**CHC** (LDR-0050): a CHC snapshot's store, ``cfr_chc_<hash12>``, is built and appended the same way
(``kind=StoreKind.CHC``): a document per article, ``a-<16 hex>``, a chunk per section; articles are
small, so more go in at a time (``ARTICLE_BATCH``).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from cfr_v2.llm import EmbeddingClient, ModelClient
from cfr_v2.procedures.sections import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS, SECTION_SEPARATOR, cleaned
from cfr_v2.state import Database
from cfr_v2.telemetry import get_logger, record_documents, record_stage, set_attributes, span

from .records import StoreKind, StoreRecord, StoreRecords, StoreState, snapshot_store_name, store_fingerprint

logger = get_logger(__name__)

PROCEDURE_BATCH = 4  # procedures per insert: about a hundred sections, extracted together
ARTICLE_BATCH = 16  # articles per insert: a few sections each
DELETED = ("success", "not_found")  # a delete's outcomes that leave the document gone
CHUNKING = {
    "shape": "a document per procedure, a chunk per section",
    "chunk_token_size": CHUNK_TOKENS,
    "chunk_overlap_token_size": CHUNK_OVERLAP_TOKENS,
    "split": "at SECTION_SEPARATOR; a section over chunk_token_size in overlapping token windows",
}
CHUNKINGS = {
    StoreKind.PROCEDURES: CHUNKING,
    StoreKind.CHC: {**CHUNKING, "shape": "a document per article, a chunk per section"},
}
_TABLES = (
    "SELECT c.table_name FROM information_schema.columns c"
    " JOIN information_schema.tables t ON t.table_schema = c.table_schema AND t.table_name = c.table_name"
    " WHERE c.table_schema = 'public' AND c.table_name LIKE 'lightrag\\_%%' AND c.column_name = 'workspace'"
    " AND t.table_type = 'BASE TABLE' ORDER BY c.table_name"
)
_COLUMNS = (
    "SELECT column_name FROM information_schema.columns"
    " WHERE table_schema = 'public' AND table_name = %(t)s ORDER BY ordinal_position"
)


class BuildRefusedError(RuntimeError):
    """The build or append can't start; nothing was changed."""


# --- what goes in ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreDocument:
    doc_id: str  # p-<sha16> (a procedure) or a-<sha16> (an article)
    name: str
    text: str  # its sections' passage texts, joined with SECTION_SEPARATOR
    sections: int

    @property
    def digest(self) -> str:
        return text_digest(self.text)


def text_digest(text: str) -> str:
    """A document's text as LightRAG stores it, hashed: how an append tells unchanged from changed."""
    return hashlib.sha256(cleaned(text).encode("utf-8")).hexdigest()


ProcedureDocument = StoreDocument  # its name before CHC stores (LDR-0050)


def store_documents(passages: Sequence[Any]) -> tuple[list[StoreDocument], int]:
    """The snapshot's procedures (or articles) as documents, and how many repeat another's text
    (they go in once: LightRAG refuses a second document with the same content)."""
    groups: dict[str, list[Any]] = {}
    for passage in passages:
        groups.setdefault(passage.document_id, []).append(passage)
    documents, seen, repeated = [], set(), 0
    for doc_id, sections in groups.items():
        ordered = sorted(sections, key=lambda p: (p.section.index, p.section.part))
        if any(SECTION_SEPARATOR.strip() in p.text for p in ordered):
            raise BuildRefusedError(f"document {ordered[0].document_name} contains the section separator")
        document = StoreDocument(
            doc_id, ordered[0].document_name, SECTION_SEPARATOR.join(p.text for p in ordered), len(ordered)
        )
        if document.digest in seen:
            repeated += 1
            continue
        seen.add(document.digest)
        documents.append(document)
    return documents, repeated


procedure_documents = store_documents


# --- what a store holds -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Holdings:
    processed: dict[str, str]  # doc id -> digest of its stored text
    others: frozenset[str]  # ids with another status: failed, queued


def holdings(db: Database, name: str) -> Holdings:
    with db.transaction() as tx:
        rows = tx.all(
            "SELECT s.id, s.status, f.content FROM lightrag_doc_status s LEFT JOIN lightrag_doc_full f"
            " ON f.workspace = s.workspace AND f.id = s.id WHERE s.workspace = %(w)s",
            {"w": name},
        )
    processed = {doc_id: text_digest(content or "") for doc_id, status, content in rows if status == "processed"}
    return Holdings(processed, frozenset(doc_id for doc_id, status, _ in rows if status != "processed"))


@dataclass(frozen=True)
class AppendPlan:
    documents: tuple[StoreDocument, ...]  # the later snapshot's: what the store will hold
    unchanged: tuple[str, ...]
    new: tuple[str, ...]
    changed: tuple[str, ...]
    gone: tuple[str, ...]
    repeated: int

    @property
    def deletes(self) -> list[str]:
        return [*self.changed, *self.gone]  # changed first: they must go before they go in again

    def counts(self) -> dict[str, int]:
        return {k: len(getattr(self, k)) for k in ("new", "gone", "changed", "unchanged")}

    def line(self) -> str:
        c = self.counts()
        return f"{c['new']:,} new · {c['gone']:,} gone · {c['changed']:,} changed · {c['unchanged']:,} unchanged"


def plan_append(held: Holdings, documents: Sequence[StoreDocument], repeated: int = 0) -> AppendPlan:
    unchanged, new, changed = [], [], []
    for document in documents:
        stored = held.processed.get(document.doc_id)
        if stored is None:
            new.append(document.doc_id)
        elif stored == document.digest:
            unchanged.append(document.doc_id)
        else:
            changed.append(document.doc_id)
    ids = {d.doc_id for d in documents}
    gone = sorted((set(held.processed) | held.others) - ids)
    return AppendPlan(tuple(documents), tuple(unchanged), tuple(new), tuple(changed), tuple(gone), repeated)


# --- copying a store inside Postgres ----------------------------------------------------------------


def copy_workspace(db: Database, source: str, target: str) -> dict[str, int]:
    """Every LightRAG table's rows of ``source`` as ``target``'s, in one transaction; ``target``'s
    rows are deleted first (edges before the nodes they refer to), nodes copied before edges."""
    rows: dict[str, int] = {}
    with db.transaction() as tx:
        tables = sorted(tx.column(_TABLES), key=lambda t: (t == "lightrag_graph_edges", t))
        for table in reversed(tables):
            tx.execute(f'DELETE FROM "{table}" WHERE workspace = %(target)s', {"target": target})
        for table in tables:
            columns = [c for c in tx.column(_COLUMNS, {"t": table}) if c != "workspace"]
            names = ", ".join(f'"{c}"' for c in columns)
            rows[table] = tx.execute(
                f'INSERT INTO "{table}" (workspace, {names}) SELECT %(target)s, {names} FROM "{table}"'
                " WHERE workspace = %(source)s",
                {"source": source, "target": target},
            )
    return rows


# --- inserting --------------------------------------------------------------------------------------


@dataclass
class Inserted:
    documents: int
    processed: int
    failed: dict[str, str]  # doc id -> a fixed word (halted, blocked, timeout, other)
    model_calls: int
    blocked_calls: int
    ended: str | None = None  # "stuck" or "asked" when it stopped early
    refused: int = 0  # never taken in, and not failed either: LightRAG found them duplicates

    @property
    def complete(self) -> bool:
        return self.ended is None and not self.failed and self.processed == self.documents


def file_names(documents: Sequence[StoreDocument]) -> dict[str, str]:
    """Each document's name for LightRAG, by document id. It keeps only a path's last part and refuses
    a second document with the same one, so articles whose URLs end alike get their id in front."""
    from lightrag.utils_pipeline import normalize_document_file_path

    last_part = {d.doc_id: normalize_document_file_path(d.name) for d in documents}
    shared = {name for name, count in Counter(last_part.values()).items() if count > 1}
    return {
        d.doc_id: f"{d.doc_id} {last_part[d.doc_id]}" if last_part[d.doc_id] in shared else d.name for d in documents
    }


async def insert_procedures(
    rag: Any,
    documents: Sequence[StoreDocument],
    llm: Any,
    stop: threading.Event | None = None,
    batch: int | None = None,
) -> Inserted:
    """Insert what isn't processed yet, in passes: failed documents are cleared and tried again.
    ``batch``: documents per insert, ``PROCEDURE_BATCH`` unless given."""
    from cfr_v2.procedures.lightrag_engine import BUILD_PASSES, _progress

    ids = {d.doc_id for d in documents}
    ended = None
    for number in range(1, BUILD_PASSES + 1):
        ended = await _insert_pass(rag, documents, llm, number, stop, batch or PROCEDURE_BATCH)
        state = await _progress(rag, ids)
        if ended or not state.failed:
            break
    state = await _progress(rag, ids)
    refused = 0 if ended else len(documents) - state.processed - len(state.failed) - state.queued
    if refused:
        logger.error(
            "stores: LightRAG refused %d documents as duplicates of others; running again won't add them", refused
        )
    return Inserted(len(documents), state.processed, state.failed, llm.calls, llm.blocked, ended, refused)


async def _insert_pass(
    rag: Any, documents: Sequence[StoreDocument], llm: Any, number: int, stop: threading.Event | None, size: int
) -> str | None:
    from lightrag.base import DocStatus

    from cfr_v2.procedures.lightrag_engine import STUCK_BATCHES, _clear_failed, _progress

    ids, names = {d.doc_id for d in documents}, file_names(documents)
    labels = {"kind": llm.kind, "store": llm.store}
    # A trace per batch (LDR-0051): a whole build would be thousands of spans, unseen until it ended
    with span("stores.build.recover", new_trace=True, pass_no=number, **labels):
        started = time.monotonic()
        cleared = await _clear_failed(rag)  # LightRAG rebuilds what they touched in the graph: model calls
        if cleared:
            llm.stage("clear", time.monotonic() - started)
        started = time.monotonic()
        await rag.apipeline_process_enqueue_documents()  # what a halt left queued
        llm.stage("drain", time.monotonic() - started)
    known = await rag.doc_status.get_docs_by_statuses(list(DocStatus))
    waiting = [d for d in documents if d.doc_id not in known]
    state = await _progress(rag, ids)
    logger.info(
        "stores: pass %d: %d documents processed, %d to insert, %d failed",
        number,
        state.processed,
        len(waiting),
        len(state.failed),
    )
    stuck = 0
    for batch_no, start in enumerate(range(0, len(waiting), size), start=1):
        batch = waiting[start : start + size]
        started, before = time.monotonic(), state
        with span(
            "stores.build.batch", new_trace=True, pass_no=number, batch_no=batch_no, documents=len(batch), **labels
        ) as batch_span:
            await rag.ainsert(
                [d.text for d in batch],
                split_by_character=SECTION_SEPARATOR,
                split_by_character_only=False,  # a section over CHUNK_TOKENS is cut, not its document failed
                ids=[d.doc_id for d in batch],
                file_paths=[names[d.doc_id] for d in batch],
            )
            state = await _progress(rag, ids)
            set_attributes(
                batch_span,
                processed=state.processed,
                failed=len(state.failed),
                queued=state.queued,
                outcome="ok" if len(state.failed) <= len(before.failed) else "lost_documents",
            )
        llm.stage("batch", time.monotonic() - started)
        record_documents(processed=state.processed, failed=len(state.failed), queued=state.queued, **labels)
        logger.info(
            "stores: [%d/%d] documents processed, %d failed; batch took %.0fs; %d model calls so far, %d blocked",
            state.processed,
            len(documents),
            len(state.failed),
            time.monotonic() - started,
            llm.calls,
            llm.blocked,
        )
        if stop is not None and stop.is_set():
            logger.warning("stores: stopping as asked; run this again to resume")
            return "asked"
        stuck = 0 if state.processed > before.processed else stuck + 1
        if stuck == STUCK_BATCHES:
            logger.error(
                "stores: stopping: %d batches in a row added nothing; check the gateway, then run again", stuck
            )
            return "stuck"
    return None


# --- build and append ---------------------------------------------------------------------------------


async def _delete_documents(
    rag: Any, doc_ids: Sequence[str], report: StoreReport, stop: threading.Event | None
) -> bool:
    """The documents gone or changed since the earlier snapshot; True when stopped as asked."""
    for doc_id in doc_ids:
        result = await rag.adelete_by_doc_id(doc_id)
        if result.status in DELETED:
            report.deleted += 1
        else:
            report.delete_failed[doc_id] = str(result.status)  # a fixed word: success, fail, …
        if stop is not None and stop.is_set():
            return True
    return False


@dataclass
class StoreReport:
    store: str
    state: StoreState
    inserted: Inserted | None
    deleted: int = 0
    delete_failed: dict[str, str] = field(default_factory=dict)
    plan: AppendPlan | None = None
    copied: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0


def _new_record(
    name: str, ref: str, embedder: EmbeddingClient, state: StoreState, lineage: dict, kind: StoreKind
) -> StoreRecord:
    return StoreRecord(
        name=name,
        kind=kind,
        holds=ref,
        embedding_model=embedder.model_id,
        embedding_dimensions=embedder.dimensions,
        lightrag_version=importlib.metadata.version("lightrag-hku"),
        state=state,
        chunking=CHUNKINGS[kind],
        lineage=lineage,
    )


def _batch(kind: StoreKind) -> int | None:
    return ARTICLE_BATCH if kind is StoreKind.CHC else None


async def build_store(
    procedures_ref: str,
    passages: Sequence[Any],
    *,
    kind: StoreKind = StoreKind.PROCEDURES,
    db: Database,
    url: str,
    embedder: EmbeddingClient,
    client: ModelClient,
    concurrency: int = 16,
    stop: threading.Event | None = None,
) -> StoreReport:
    from cfr_v2.procedures.lightrag_engine import GatewayLlm, open_store_rag

    started = time.monotonic()
    records = StoreRecords(db)
    name = snapshot_store_name(kind, procedures_ref)
    record = records.find(name)
    if record is None:
        record = records.create(
            _new_record(name, procedures_ref, embedder, StoreState.BUILDING, {"made": "build"}, kind)
        )
    elif record.state is not StoreState.BUILDING or record.holds != procedures_ref:
        raise BuildRefusedError(f"store {name} exists ({record.state}, {record.holds}): it isn't this build to resume")
    documents, repeated = store_documents(passages)
    if repeated:
        logger.warning("stores: %d documents repeat another's text and go in once", repeated)
    llm = GatewayLlm(client)
    async with open_store_rag(record, url, embedder, llm, concurrency=concurrency) as rag:
        inserted = await insert_procedures(rag, documents, llm, stop, _batch(kind))
    state = StoreState.BUILDING
    if inserted.complete:
        state = records.set_state(name, StoreState.COMPLETE, fingerprint=store_fingerprint(db, name)).state
    return StoreReport(name, state, inserted, seconds=round(time.monotonic() - started, 1))


def plan_store_append(
    db: Database, from_ref: str, passages: Sequence[Any], kind: StoreKind = StoreKind.PROCEDURES
) -> tuple[AppendPlan, StoreRecord]:
    """What appending would change, against the earlier snapshot's store: nothing is written."""
    from .procedures import snapshot_store

    records = StoreRecords(db)
    source = snapshot_store(records, kind, from_ref)
    documents, repeated = store_documents(passages)
    return plan_append(holdings(db, source.name), documents, repeated), source


async def append_store(
    from_ref: str,
    to_ref: str,
    passages: Sequence[Any],
    *,
    kind: StoreKind = StoreKind.PROCEDURES,
    db: Database,
    url: str,
    embedder: EmbeddingClient,
    client: ModelClient,
    concurrency: int = 16,
    stop: threading.Event | None = None,
) -> StoreReport:
    """``passages``: the later snapshot's. Copies the earlier store, then changes the difference."""
    from cfr_v2.procedures.lightrag_engine import GatewayLlm, open_store_rag

    from .procedures import snapshot_store

    started = time.monotonic()
    records = StoreRecords(db)
    source = snapshot_store(records, kind, from_ref)
    name = snapshot_store_name(kind, to_ref)
    lineage = {"made": "append", "copied_from": source.name, "from": from_ref}
    record = records.find(name)
    copied: dict[str, int] = {}
    if record is None or (record.state is StoreState.COPYING and record.lineage.get("copied_from") == source.name):
        if record is None:
            record = records.create(_new_record(name, to_ref, embedder, StoreState.COPYING, lineage, kind))
        with span("stores.append.copy", new_trace=True, kind=str(kind), store=name) as copy_span:
            copy_started = time.monotonic()
            copied = copy_workspace(db, source.name, name)
            set_attributes(copy_span, documents=copied.get("lightrag_doc_status"), outcome="ok")
        record_stage("copy", time.monotonic() - copy_started, kind=str(kind), store=name)
        record = records.set_state(name, StoreState.APPENDING)
    elif not (record.state is StoreState.APPENDING and record.lineage.get("copied_from") == source.name):
        raise BuildRefusedError(f"store {name} exists ({record.state}): it isn't this append to resume")
    if (record.embedding_model, record.embedding_dimensions) != (source.embedding_model, source.embedding_dimensions):
        raise BuildRefusedError(f"store {name} and {source.name} were embedded with different models")

    documents, repeated = store_documents(passages)
    plan = plan_append(holdings(db, name), documents, repeated)
    logger.info("stores: appending %s to %s: %s", to_ref, name, plan.line())
    llm = GatewayLlm(client)
    report = StoreReport(name, StoreState.APPENDING, None, plan=plan, copied=copied)
    async with open_store_rag(record, url, embedder, llm, concurrency=concurrency) as rag:
        if plan.deletes:
            with span("stores.append.delete", new_trace=True, kind=str(kind), store=name) as delete_span:
                deletes_started = time.monotonic()
                asked = await _delete_documents(rag, plan.deletes, report, stop)
                set_attributes(
                    delete_span,
                    deleted=report.deleted,
                    failed=len(report.delete_failed),
                    outcome="asked" if asked else "ok" if not report.delete_failed else "failed",
                )
            llm.stage("delete", time.monotonic() - deletes_started)
            if asked:
                logger.warning("stores: stopping as asked, after %d deletes; run again to resume", report.deleted)
                report.seconds = round(time.monotonic() - started, 1)
                return report
        failed = set(report.delete_failed)
        waiting = [d for d in documents if d.doc_id not in failed]
        report.inserted = await insert_procedures(rag, waiting, llm, stop, _batch(kind))
    if report.inserted.complete and not report.delete_failed:
        records.set_lineage(name, {**lineage, "appended": plan.counts()})
        report.state = records.set_state(name, StoreState.COMPLETE, fingerprint=store_fingerprint(db, name)).state
    report.seconds = round(time.monotonic() - started, 1)
    return report
