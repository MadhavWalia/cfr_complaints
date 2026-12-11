"""Importing a procedure snapshot's folder store into Postgres (LDR-0049 decisions 4, 5 and 11).

``plan_import`` reads the folder and says what an import would do, writing nothing. ``run_import``:

1. reads the folder's ``cfr_store.json``: it must be ``complete``, and names the snapshot, hence the
   store (``cfr_procedures_<hash12>``);
2. refuses a store that exists, unless it is an unfinished import of the same folder (then the
   import continues: every write is an upsert);
3. bundles the folder's passages into a document per procedure, a chunk per section (``bundle.py``);
4. writes through the store's own LightRAG Postgres storages, in batches: documents, chunks, entity
   and relation tracking, the extraction cache, the graph, the vectors (the folder's own, served
   by text, so no gateway call when they are all there), and last the statuses, so a document
   reads ``processed`` only once everything behind it is in;
5. verifies: every document has its status, every listed chunk exists, the graph has every entity,
   every chunk an entity cites exists, **and every chunk is a section of the snapshot** (exactly, or
   part of one: LDR-0049 decision 7);
6. marks the store ``complete`` with its fingerprint, or leaves it ``importing`` with the problems.

Ported from AILN GraphRAG's import (``ailn_graphrag.lightrag_import.runner``, its LDR-0040) without
its catalog, runs table or renaming to AILN's names. No model call.
"""

from __future__ import annotations

import importlib.metadata
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cfr_v2.llm import EmbeddingClient, ModelClient
from cfr_v2.procedures.search import Passage
from cfr_v2.procedures.sections import Match, SectionMatcher
from cfr_v2.procedures.stores import COMPLETE, read_marker
from cfr_v2.state import Database
from cfr_v2.telemetry import get_logger, record_stage

from .bundle import bundle_passages, is_duplicate
from .folder import LightRagFolder, find_store, read_folder
from .records import StoreKind, StoreRecord, StoreRecords, StoreState, procedures_store_name, store_fingerprint

logger = get_logger(__name__)

BATCH = 500
VECTOR_BATCH = 256
KV_TARGETS = {
    "full_docs": "full_docs",
    "text_chunks": "text_chunks",
    "full_entities": "full_entities",
    "full_relations": "full_relations",
    "entity_chunks": "entity_chunks",
    "relation_chunks": "relation_chunks",
    "llm_response_cache": "llm_response_cache",
}
VECTOR_TARGETS = {"chunks": "chunks_vdb", "entities": "entities_vdb", "relationships": "relationships_vdb"}
PHASES = ("documents", "chunks", "tracking", "cache", "graph nodes", "graph edges", "vectors", "statuses", "verify")
CHUNKING = {
    "shape": "a document per procedure, a chunk per section",
    "chunk_token_size": 2048,
    "chunk_overlap_token_size": 0,
}


class ImportRefusedError(RuntimeError):
    pass


@dataclass(frozen=True)
class Progress:
    phase: str
    done: int
    total: int
    phase_index: int  # 1-based
    phases: int = len(PHASES)


ProgressCallback = Callable[[Progress], None]


@dataclass
class ImportPlan:
    folder: str
    store: str
    procedures_ref: str
    documents: int  # procedures, after bundling
    passages: int  # sections bundled into them
    counts: dict[str, int]
    vector_dimensions: int | None
    vectors_missing: int  # vector records without a vector in the folder: embedded through the gateway
    statuses: dict[str, int]  # passages per LightRAG status
    duplicates_dropped: int
    chunks_without_vectors: int
    resumes: bool
    fingerprint: str  # the folder's
    warnings: list[str] = field(default_factory=list)


@dataclass
class ImportReport:
    plan: ImportPlan
    status: str  # complete, or problems
    written: dict[str, int]
    vectors_reused: int
    vectors_embedded: int
    sections: dict[str, int]  # how the chunks matched the snapshot's sections
    problems: list[str]
    seconds: float


def read_procedure_folder(path: Path) -> tuple[LightRagFolder, dict[str, Any]]:
    """The folder bundled a document per procedure, and its ``cfr_store.json``."""
    root = find_store(path)
    marker = read_marker(root) or read_marker(Path(path))
    if not marker or not marker.get("procedures_ref"):
        raise ImportRefusedError(f"{path} has no cfr_store.json naming its snapshot: is it a cfr procedure store?")
    if marker.get("state", COMPLETE) != COMPLETE:
        raise ImportRefusedError(f"{path} is part-way through an append ({marker.get('state')}): finish it first")
    return bundle_passages(read_folder(root)), marker


def plan_import(source: LightRagFolder, marker: dict[str, Any], records: StoreRecords, dimensions: int) -> ImportPlan:
    """What an import of ``source`` would do. Refuses another vector size, or a store that exists and
    isn't an unfinished import of this folder."""
    ref = str(marker["procedures_ref"])
    name = procedures_store_name(ref)
    existing = records.find(name)
    resumes = False
    if existing is not None:
        same = existing.lineage.get("folder_fingerprint") == source.fingerprint
        if existing.state is StoreState.IMPORTING and same:
            resumes = True
        elif same and existing.complete:
            raise ImportRefusedError(f"store {name} already holds this import")
        else:
            raise ImportRefusedError(f"store {name} already exists ({existing.state}); it isn't this folder's import")
    if source.dimensions not in (None, dimensions):
        raise ImportRefusedError(
            f"the folder's vectors have {source.dimensions} dimensions; the stores use {dimensions}"
        )
    statuses: dict[str, int] = {}
    duplicates = 0
    for key, row in source.kv["doc_status"].items():
        if is_duplicate(key, row):
            duplicates += 1
            continue
        status = str(row.get("status") or "unknown")
        statuses[status] = statuses.get(status, 0) + 1
    with_vectors = {r.get("__id__") for r in source.vectors["chunks"].records}
    without = sum(1 for c in source.kv["text_chunks"] if c not in with_vectors)
    missing = sum(len(v.records) for v in source.vectors.values() if v.vectors is None)
    warnings = list(source.warnings)
    if without:
        warnings.append(f"{without:,} chunks have no vector in the folder; vector search won't find them")
    if missing:
        warnings.append(f"{missing:,} vector records have no vector in the folder; they are embedded (gateway calls)")
    unfinished = {s: n for s, n in statuses.items() if s != "processed"}
    if unfinished:
        warnings.append(f"not every passage was processed in the folder: {unfinished}")
    passages, documents = source.bundled or (0, 0)
    return ImportPlan(
        folder=str(source.path),
        store=name,
        procedures_ref=ref,
        documents=documents,
        passages=passages,
        counts=source.counts(),
        vector_dimensions=source.dimensions,
        vectors_missing=missing,
        statuses=statuses,
        duplicates_dropped=duplicates,
        chunks_without_vectors=without,
        resumes=resumes,
        fingerprint=source.fingerprint,
        warnings=warnings,
    )


async def run_import(
    source: LightRagFolder,
    marker: dict[str, Any],
    passages: Sequence[Passage],
    *,
    db: Database,
    url: str,
    embedder: EmbeddingClient,
    client: ModelClient,
    progress: ProgressCallback | None = None,
) -> ImportReport:
    """Import ``source`` (read with ``read_procedure_folder``) into its store. ``passages``: the
    snapshot's, for the section check."""
    from cfr_v2.procedures.lightrag_engine import GatewayLlm, known_index_vectors, open_store_rag

    started = time.monotonic()
    records = StoreRecords(db)
    plan = plan_import(source, marker, records, embedder.dimensions)
    record = (
        records.get(plan.store)
        if plan.resumes
        else records.create(
            StoreRecord(
                name=plan.store,
                kind=StoreKind.PROCEDURES,
                holds=plan.procedures_ref,
                embedding_model=embedder.model_id,
                embedding_dimensions=embedder.dimensions,
                lightrag_version=importlib.metadata.version("lightrag-hku"),
                state=StoreState.IMPORTING,
                chunking=CHUNKING,
                lineage={
                    "imported_from": Path(plan.folder).name,
                    "folder_fingerprint": plan.fingerprint,
                    "marker_embedding": marker.get("embedding"),
                },
            )
        )
    )
    tracker = _Tracker(progress)
    written: dict[str, int] = {}
    llm = GatewayLlm(client)  # never called: an import extracts nothing
    async with open_store_rag(record, url, embedder, llm) as rag:
        await _kv(rag, source, tracker, written)
        await _graph(rag, source, tracker, written)
        await _vectors(rag, source, tracker, written, known_index_vectors)
        await _statuses(rag, source, tracker, written)
        problems, sections = await _verify(rag, source, passages, tracker)
    if problems:
        status = "problems"
        logger.warning("stores: import of %s found %d problems; the store stays importing", plan.store, len(problems))
    else:
        records.set_state(plan.store, StoreState.COMPLETE, fingerprint=store_fingerprint(db, plan.store))
        status = "complete"
    logger.info(
        "stores: imported %d procedures (%d sections) into %s: %d vectors reused, %d embedded",
        plan.documents,
        plan.passages,
        plan.store,
        llm.index_vectors_reused,
        llm.index_vectors_embedded,
    )
    return ImportReport(
        plan,
        status,
        written,
        llm.index_vectors_reused,
        llm.index_vectors_embedded,
        sections,
        problems,
        round(time.monotonic() - started, 1),
    )


# --- phases -----------------------------------------------------------------------------------


async def _kv(rag: Any, source: LightRagFolder, tracker: _Tracker, written: dict[str, int]) -> None:
    order = [
        ("documents", ["full_docs"]),
        ("chunks", ["text_chunks"]),
        ("tracking", ["full_entities", "full_relations", "entity_chunks", "relation_chunks"]),
        ("cache", ["llm_response_cache"]),
    ]
    for phase, namespaces in order:
        records = [
            (ns, k, v)
            for ns in namespaces
            for k, v in source.kv[ns].items()
            if not (ns == "llm_response_cache" and not k.startswith("default:"))  # the extraction cache only
            and not k.startswith("dup-")
        ]
        tracker.phase(phase, len(records))
        started = time.monotonic()
        for start in range(0, len(records), BATCH):
            batch = records[start : start + BATCH]
            by_ns: dict[str, dict[str, Any]] = {}
            for ns, key, value in batch:
                by_ns.setdefault(ns, {})[key] = value
            for ns, data in by_ns.items():
                await getattr(rag, KV_TARGETS[ns]).upsert(data)
                written[ns] = written.get(ns, 0) + len(data)
            tracker.advance(len(batch))
        for ns in namespaces:
            await getattr(rag, KV_TARGETS[ns]).index_done_callback()
        record_stage(f"store_import_{phase}", time.monotonic() - started)


async def _graph(rag: Any, source: LightRagFolder, tracker: _Tracker, written: dict[str, int]) -> None:
    graph = rag.chunk_entity_relation_graph
    for phase, items, write in (
        ("graph nodes", source.nodes, graph.upsert_nodes_batch),
        ("graph edges", source.edges, graph.upsert_edges_batch),
    ):
        tracker.phase(phase, len(items))
        started = time.monotonic()
        for start in range(0, len(items), BATCH):
            batch = items[start : start + BATCH]
            await write(batch)
            tracker.advance(len(batch))
        record_stage(f"store_import_{phase.replace(' ', '_')}", time.monotonic() - started)
    await graph.index_done_callback()
    written["graph.nodes"], written["graph.edges"] = len(source.nodes), len(source.edges)


async def _vectors(rag: Any, source: LightRagFolder, tracker: _Tracker, written: dict[str, int], known) -> None:
    """Vector records through the store's own vector storages, which embed at their flush: with the
    folder's vectors served by text, nothing reaches the gateway."""
    tracker.phase("vectors", sum(len(v.records) for v in source.vectors.values()))
    started = time.monotonic()
    for ns, file in source.vectors.items():
        storage = getattr(rag, VECTOR_TARGETS[ns])
        lookup: dict[str, Any] = {}
        if file.vectors is not None:
            lookup = {r["content"]: file.vectors[i] for i, r in enumerate(file.records) if r.get("content") is not None}
        for start in range(0, len(file.records), VECTOR_BATCH):
            batch = file.records[start : start + VECTOR_BATCH]
            data = {}
            for record in batch:
                meta = {k: v for k, v in record.items() if not k.startswith("__") and k != "vector"}
                if ns == "chunks":
                    # Postgres keeps a chunk's tokens and order with its vector; nano-vectordb only
                    # its meta fields. LightRAG fills chunk vectors from the chunk records, so do we.
                    meta = {**meta, **(source.kv["text_chunks"].get(record["__id__"]) or {})}
                data[record["__id__"]] = meta
            with known(lookup):
                await storage.upsert(data)
                await storage.index_done_callback()  # embeds and writes this batch
            written[f"vdb.{ns}"] = written.get(f"vdb.{ns}", 0) + len(data)
            tracker.advance(len(batch))
    record_stage("store_import_vectors", time.monotonic() - started)


async def _statuses(rag: Any, source: LightRagFolder, tracker: _Tracker, written: dict[str, int]) -> None:
    rows = {k: v for k, v in source.kv["doc_status"].items() if not is_duplicate(k, v)}
    tracker.phase("statuses", len(rows))
    items = list(rows.items())
    for start in range(0, len(items), BATCH):
        batch = dict(items[start : start + BATCH])
        await rag.doc_status.upsert(batch)
        tracker.advance(len(batch))
    await rag.doc_status.index_done_callback()
    written["doc_status"] = len(rows)


async def _verify(
    rag: Any, source: LightRagFolder, passages: Sequence[Passage], tracker: _Tracker
) -> tuple[list[str], dict[str, int]]:
    tracker.phase("verify", 4)
    problems: list[str] = []
    ids = [k for k, v in source.kv["doc_status"].items() if not is_duplicate(k, v)]
    statuses = await _aligned(rag.doc_status, ids)
    if missing := sum(1 for s in statuses if s is None):
        problems.append(f"{missing} documents have no status")
    tracker.advance(1)
    listed = [c for s in statuses if s for c in (s.get("chunks_list") or [])]
    if missing := sum(1 for c in await _aligned(rag.text_chunks, listed) if c is None):
        problems.append(f"{missing} chunks listed by documents are missing")
    tracker.advance(1)
    labels = await rag.chunk_entity_relation_graph.get_all_labels()
    if len(labels) != len(source.nodes):
        problems.append(f"the graph has {len(labels)} entities, the folder {len(source.nodes)}")
    cited = sorted({c for _, attrs in source.nodes for c in str(attrs.get("source_id", "")).split("<SEP>") if c})
    if dangling := sum(1 for c in await _aligned(rag.text_chunks, cited) if c is None):
        problems.append(f"{dangling} chunks cited by entities are missing")
    tracker.advance(1)
    matcher = SectionMatcher(passages)
    for key, chunk in source.kv["text_chunks"].items():
        matcher.match({"chunk_id": key, "content": chunk.get("content"), "file_path": chunk.get("file_path")})
    sections = {str(m): n for m, n in matcher.counts.items()}
    reasons = {
        Match.NONE: "their procedure is in the snapshot but their text is in none of its sections",
        Match.UNKNOWN_PROCEDURE: "their procedure isn't in the snapshot",
        Match.EMPTY: "they have no text",
    }
    for how, why in reasons.items():
        if n := matcher.counts.get(how, 0):
            problems.append(f"{n} chunks are no section of the snapshot: {why}")
    tracker.advance(1)
    return problems, sections


async def _aligned(storage: Any, ids: list[str]) -> list[Any]:
    """``get_by_ids`` with one entry per id, ``None`` where missing: LightRAG's Postgres storages
    return an empty list when none of the ids exist."""
    if not ids:
        return []
    found = []
    for start in range(0, len(ids), BATCH):
        part = ids[start : start + BATCH]
        got = await storage.get_by_ids(part)
        found += list(got) if len(got) == len(part) else [await storage.get_by_id(i) for i in part]
    return found


class _Tracker:
    def __init__(self, callback: ProgressCallback | None) -> None:
        self.callback = callback
        self.current = Progress("starting", 0, 0, 0)

    def phase(self, name: str, total: int) -> None:
        self.current = Progress(name, 0, total, PHASES.index(name) + 1)
        self._emit()

    def advance(self, n: int) -> None:
        c = self.current
        self.current = Progress(c.phase, min(c.done + n, c.total), c.total, c.phase_index)
        self._emit()

    def _emit(self) -> None:
        if self.callback is not None:
            try:
                self.callback(self.current)
            except Exception:  # noqa: BLE001 - a progress display must never fail an import
                logger.warning("stores: the progress callback failed; continuing")
