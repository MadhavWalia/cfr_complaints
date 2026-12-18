"""A procedure snapshot's store in Postgres, checked and opened for searching (LDR-0049 decision 10).

Routing (the worker, the router trial, ``procedures search``) finds a snapshot's store from its ref
alone, ``cfr_procedures_<hash12>``, and uses it only when:

- its record says ``complete`` and that it holds this snapshot;
- it was embedded with the model and size the searches embed with (``open_store_rag``);
- its documents are exactly the snapshot's CURRENT procedures, ``p-<source sha256[:16]>`` each:
  none missing, none extra (the snapshot check). A store someone appended to without a new
  snapshot, or one built from another snapshot, is refused before any search.

Every refusal names what to do: build the snapshot's store, or append it to an earlier one's.

A CHC snapshot's store (LDR-0050), ``cfr_chc_<hash12>``, is found and checked the same way
(``snapshot_store``, ``check_snapshot``, ``open_chc_search``): its documents are the snapshot's
articles, ``a-<16 hex>`` each.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from cfr_v2.state import Database

from .records import StoreKind, StoreRecord, StoreRecords, snapshot_store_name


class ProcedureStoreError(RuntimeError):
    """The snapshot's store is missing, unfinished, or doesn't hold the snapshot."""


class StoresUnreachableError(ProcedureStoreError):
    """The stores database itself can't be read: an outage, not a store that is wrong."""


@dataclass(frozen=True)
class SnapshotCheck:
    store: str
    documents: int
    missing: int  # current procedures the store doesn't hold
    extra: int  # documents the store holds that aren't current procedures of the snapshot

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra)


def snapshot_store(records: StoreRecords, kind: StoreKind, ref: str) -> StoreRecord:
    """The snapshot's store record, complete and holding the snapshot; ``ProcedureStoreError`` else."""
    name = snapshot_store_name(kind, ref)
    record = records.find(name)
    if record is None:
        raise ProcedureStoreError(
            f"no store {name} for snapshot {ref}: build it (python -m cfr_v2.stores build), or append it"
            " to an earlier snapshot's store (python -m cfr_v2.stores append)"
        )
    if record.kind is not kind:
        raise ProcedureStoreError(f"store {name} is a {record.kind} store, not {kind}")
    if not record.complete:
        raise ProcedureStoreError(f"store {name} is {record.state}, not complete: finish it first")
    if record.holds != ref:
        raise ProcedureStoreError(f"store {name} holds {record.holds}, not {ref}")
    return record


def procedure_store(records: StoreRecords, procedures_ref: str) -> StoreRecord:
    return snapshot_store(records, StoreKind.PROCEDURES, procedures_ref)


def check_snapshot(db: Database, record: StoreRecord, passages: Sequence[Any]) -> SnapshotCheck:
    """Whether the store's processed documents are exactly the snapshot's (its current procedures, or
    its articles), counts only: a failed or unfinished one counts as missing."""
    expected = {p.document_id for p in passages}
    with db.transaction() as tx:
        held = set(
            tx.column(
                "SELECT id FROM lightrag_doc_status WHERE workspace = %(w)s AND status = 'processed'",
                {"w": record.name},
            )
        )
    return SnapshotCheck(record.name, len(held), len(expected - held), len(held - expected))


async def open_procedure_search(
    procedures_ref: str,
    stack: AsyncExitStack,
    *,
    artifacts: Any,
    db: Database,
    url: str,
    embedder: Any,
    client: Any,
) -> Any:
    """``procedure.search`` over the snapshot's store, opened on ``stack`` after its checks."""
    from cfr_v2.procedures.lightrag_engine import GatewayLlm, LightRagProcedureSearch, open_store_rag
    from cfr_v2.procedures.search import corpus_passages

    def read() -> tuple[StoreRecord, Sequence[Any], SnapshotCheck]:  # off the loop every model call shares
        record = procedure_store(StoreRecords(db), procedures_ref)
        passages = corpus_passages(artifacts, procedures_ref)
        return record, passages, check_snapshot(db, record, passages)

    try:
        record, passages, check = await asyncio.to_thread(read)
    except db.driver.Error as exc:
        raise StoresUnreachableError(
            f"can't read the stores database ({type(exc).__name__}): is it running, and set up"
            " (python -m cfr_v2.stores setup)?"
        ) from None
    if not check.ok:
        raise ProcedureStoreError(
            f"store {record.name} doesn't hold snapshot {procedures_ref} as it is: {check.missing} of its procedures"
            f" are missing and {check.extra} documents aren't its procedures"
        )
    llm = GatewayLlm(client)
    rag = await stack.enter_async_context(open_store_rag(record, url, embedder, llm, query_only=True))
    return LightRagProcedureSearch(rag, procedures_ref, passages, llm)


async def open_chc_search(
    chc_ref: str,
    stack: AsyncExitStack,
    *,
    artifacts: Any,
    db: Database,
    url: str,
    embedder: Any,
    client: Any,
) -> Any:
    """A search of the CHC snapshot's store (LDR-0050), opened on ``stack`` after the same checks."""
    from cfr_v2.chc.search import LightRagChcSearch, chc_passages
    from cfr_v2.procedures.lightrag_engine import GatewayLlm, open_store_rag

    def read() -> tuple[StoreRecord, Sequence[Any], SnapshotCheck]:  # off the loop every model call shares
        record = snapshot_store(StoreRecords(db), StoreKind.CHC, chc_ref)
        passages = chc_passages(artifacts, chc_ref)
        return record, passages, check_snapshot(db, record, passages)

    try:
        record, passages, check = await asyncio.to_thread(read)
    except db.driver.Error as exc:
        raise StoresUnreachableError(
            f"can't read the stores database ({type(exc).__name__}): is it running, and set up"
            " (python -m cfr_v2.stores setup)?"
        ) from None
    if not check.ok:
        raise ProcedureStoreError(
            f"store {record.name} doesn't hold snapshot {chc_ref} as it is: {check.missing} of its articles"
            f" are missing and {check.extra} documents aren't its articles"
        )
    llm = GatewayLlm(client)
    rag = await stack.enter_async_context(open_store_rag(record, url, embedder, llm, query_only=True))
    return LightRagChcSearch(rag, chc_ref, passages, llm)
