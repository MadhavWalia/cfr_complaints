"""Copying a store's rows from AILN GraphRAG's Postgres (LDR-0049 decisions 4 and 9; M3).

chc exists only in AILN's database. It is copied once, as it is, into ``cfr_stores`` under a cfr
name (``chc_1``), then pinned by its fingerprint. Nothing at run time reads AILN.

1. AILN's record of the store (``ailn.store``) must name the embedding model and size cfr uses.
2. The target's record is created ``copying`` (or continued, when an earlier copy of the same
   workspace stopped), and LightRAG creates the target's tables (opening the store does).
3. Every LightRAG table (``public.lightrag_*`` with a ``workspace`` column) both databases have is
   copied with Postgres ``COPY``: the source's rows of the workspace, relabelled with the target's
   name, in the columns both tables have. A source column the target lacks is reported. The
   target's rows of that name are deleted first (edges before nodes, which they refer to), so a
   stopped copy is simply run again; nodes are copied before edges.
4. The store's fingerprint is taken and the record marked ``complete``.

The DSN is an argument, never a setting: a one-off (M3). Needs psycopg 3 (its ``COPY`` streams).
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from cfr_v2.llm import EmbeddingClient, ModelClient
from cfr_v2.state import Database
from cfr_v2.telemetry import get_logger

from .records import StoreKind, StoreRecord, StoreRecords, StoreState, check_name, store_fingerprint

logger = get_logger(__name__)

DEFAULT_AILN_DSN = "postgresql://ailn:ailn@localhost:5433/ailn_graphrag"  # AILN's local Postgres (its LDR-0030)
# What a copied store is shown to hold: the content, not the system it came from (LDR-0050 decision 9).
COPIED_LABEL = {StoreKind.CHC: "help-center articles, copied"}
_TABLES = (
    "SELECT c.table_name FROM information_schema.columns c"
    " JOIN information_schema.tables t ON t.table_schema = c.table_schema AND t.table_name = c.table_name"
    " WHERE c.table_schema = 'public' AND c.table_name LIKE 'lightrag\\_%' AND c.column_name = 'workspace'"
    " AND t.table_type = 'BASE TABLE' ORDER BY c.table_name"
)
_COLUMNS = (
    "SELECT column_name FROM information_schema.columns"
    " WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position"
)


class CopyRefusedError(RuntimeError):
    pass


@dataclass
class CopyReport:
    store: str
    source_workspace: str
    rows: dict[str, int]  # per table
    fingerprint: str
    dropped_columns: dict[str, list[str]] = field(default_factory=dict)  # source columns the target lacks
    seconds: float = 0.0


def mask(dsn: str) -> str:
    """The DSN with its password hidden: for the record's lineage and the log."""
    parts = urlsplit(dsn)
    if parts.password is None:
        return dsn
    host = f"{parts.username}:***@{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    return urlunsplit(parts._replace(netloc=host))


def _psycopg():
    try:
        import psycopg
    except ImportError as exc:  # psycopg2 has no streaming COPY between two connections
        raise CopyRefusedError("copying needs psycopg 3 (pip install 'psycopg[binary]')") from exc
    return psycopg


def ailn_store(source_dsn: str, workspace: str) -> dict[str, Any]:
    """AILN's record of the store: its embedding model and size, and how many documents it holds."""
    psycopg = _psycopg()
    with psycopg.connect(source_dsn) as conn:
        row = conn.execute(
            "SELECT embedding_model, embedding_dimensions, lightrag_version FROM ailn.store WHERE name = %s",
            (workspace,),
        ).fetchone()
        if row is None:
            raise CopyRefusedError(f"AILN has no store named {workspace!r}")
        documents = conn.execute(
            "SELECT count(*) FROM lightrag_doc_status WHERE workspace = %s AND status = 'processed'", (workspace,)
        ).fetchone()[0]
    return {
        "embedding_model": row[0],
        "embedding_dimensions": row[1],
        "lightrag_version": row[2],
        "documents": documents,
    }


async def copy_from_ailn(
    workspace: str,
    target: str,
    *,
    source_dsn: str,
    db: Database,
    url: str,
    embedder: EmbeddingClient,
    client: ModelClient,
    kind: StoreKind = StoreKind.CHC,
    progress: Callable[[str, int], None] | None = None,
) -> CopyReport:
    """Copy AILN's ``workspace`` into the store ``target`` in the stores database at ``url``."""
    import time

    from cfr_v2.procedures.lightrag_engine import GatewayLlm, open_store_rag

    started = time.monotonic()
    check_name(target)
    found = ailn_store(source_dsn, workspace)
    if (found["embedding_model"], found["embedding_dimensions"]) != (embedder.model_id, embedder.dimensions):
        raise CopyRefusedError(
            f"AILN's {workspace} was embedded with {found['embedding_model']} ({found['embedding_dimensions']}), "
            f"cfr embeds with {embedder.model_id} ({embedder.dimensions})"
        )
    records = StoreRecords(db)
    existing = records.find(target)
    lineage = {"copied_from": f"ailn:{workspace}", "source": mask(source_dsn)}
    if existing is None:
        record = records.create(
            StoreRecord(
                name=target,
                kind=kind,
                holds=COPIED_LABEL.get(kind, f"{kind} store, copied"),
                embedding_model=embedder.model_id,
                embedding_dimensions=embedder.dimensions,
                lightrag_version=importlib.metadata.version("lightrag-hku"),
                state=StoreState.COPYING,
                lineage=lineage,
            )
        )
    elif existing.state is StoreState.COPYING and existing.lineage.get("copied_from") == lineage["copied_from"]:
        record = existing  # an earlier copy stopped: copy again
    else:
        raise CopyRefusedError(f"store {target} already exists ({existing.state}); copy into a new name")

    async with open_store_rag(record, url, embedder, GatewayLlm(client)):
        pass  # LightRAG creates the target's tables
    rows, dropped = _copy_tables(source_dsn, url, workspace, target, progress)
    fingerprint = store_fingerprint(db, target)
    records.set_state(target, StoreState.COMPLETE, fingerprint=fingerprint)
    logger.info("stores: copied %s rows of AILN's %s into %s", sum(rows.values()), workspace, target)
    return CopyReport(target, workspace, rows, fingerprint, dropped, round(time.monotonic() - started, 1))


def _copy_tables(
    source_dsn: str, target_url: str, workspace: str, target: str, progress: Callable[[str, int], None] | None
) -> tuple[dict[str, int], dict[str, list[str]]]:
    psycopg = _psycopg()
    from psycopg import sql

    rows: dict[str, int] = {}
    dropped: dict[str, list[str]] = {}
    with psycopg.connect(source_dsn) as src, psycopg.connect(target_url) as dst:
        # Edges refer to nodes (a foreign key): delete edges first, copy nodes first.
        source_tables = sorted((r[0] for r in src.execute(_TABLES).fetchall()), key=_after_what_they_refer_to)
        target_tables = {r[0] for r in dst.execute(_TABLES).fetchall()}
        for table in reversed([t for t in source_tables if t in target_tables]):
            dst.execute(sql.SQL("DELETE FROM {} WHERE workspace = %s").format(sql.Identifier(table)), (target,))
        for table in source_tables:
            if table not in target_tables:
                dropped[table] = ["(the whole table: cfr's LightRAG has no such table)"]
                continue
            have = [r[0] for r in src.execute(_COLUMNS, (table,)).fetchall()]
            want = {r[0] for r in dst.execute(_COLUMNS, (table,)).fetchall()}
            columns = [c for c in have if c in want]
            if extra := [c for c in have if c not in want]:
                dropped[table] = extra
            selected = sql.SQL(", ").join(
                sql.SQL("{} AS workspace").format(sql.Literal(target)) if c == "workspace" else sql.Identifier(c)
                for c in columns
            )
            names = sql.SQL(", ").join(sql.Identifier(c) for c in columns)
            ident = sql.Identifier(table)
            out = sql.SQL("COPY (SELECT {} FROM {} WHERE workspace = {}) TO STDOUT").format(
                selected, ident, sql.Literal(workspace)
            )
            count = 0
            with src.cursor() as read, dst.cursor() as write:
                with (
                    read.copy(out) as copy_out,
                    write.copy(sql.SQL("COPY {} ({}) FROM STDIN").format(ident, names)) as copy_in,
                ):
                    for data in copy_out:
                        copy_in.write(data)
                count = dst.execute(
                    sql.SQL("SELECT count(*) FROM {} WHERE workspace = %s").format(ident), (target,)
                ).fetchone()[0]
            rows[table] = count
            if progress is not None:
                progress(table, count)
        dst.commit()
    return rows, dropped


def _after_what_they_refer_to(table: str) -> tuple[bool, str]:
    return (table == "lightrag_graph_edges", table)
