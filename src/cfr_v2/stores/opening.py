"""A snapshot's store in Postgres, checked and opened for searching (LDR-0049 decision 10, LDR-0058).

A snapshot's store is found from the snapshot's ref alone, ``cfr_procedures_<hash12>`` or
``cfr_chc_<hash12>``, and used only when:

- its record says ``complete`` and that it holds this snapshot;
- it was embedded with the model and size the searches embed with (``open_store_rag``);
- its documents are exactly the snapshot's: its CURRENT procedures, ``p-<source sha256[:16]>`` each, or
  its articles, ``a-<16 hex>`` each; none missing, none extra (the snapshot check). A store someone
  appended to without a new snapshot, or one built from another snapshot, is refused before any search.

Every refusal names what to do: build the snapshot's store, or append it to an earlier one's.

Each kind of store opens its own search (``procedures.store_search``, ``chc.store_search``) through
``open_snapshot_search``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from cfr_v2.state import Database

from .records import StoreKind, StoreRecord, StoreRecords, snapshot_store_name


class ProcedureStoreError(RuntimeError):
    """The snapshot's store is missing, unfinished, or doesn't hold the snapshot. Of either kind: the name
    is from before CHC stores, and is recorded with failed runs, so it stays."""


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


_DOCUMENTS = {StoreKind.PROCEDURES: "procedures", StoreKind.CHC: "articles"}  # in an error's words


async def open_snapshot_search[T](
    kind: StoreKind,
    ref: str,
    stack: AsyncExitStack,
    *,
    read_passages: Callable[[Any, str], Sequence[Any]],
    search: Callable[[Any, str, Sequence[Any], Any], T],
    artifacts: Any,
    db: Database,
    url: str,
    embedder: Any,
    client: Any,
) -> T:
    """The search of a snapshot's store, opened on ``stack`` after its checks. ``read_passages(artifacts,
    ref)`` gives what the snapshot holds; ``search(rag, ref, passages, llm)`` makes the kind's own search."""
    from .engine import GatewayLlm, open_store_rag  # here: the console loads this module for its checks only

    def read() -> tuple[StoreRecord, Sequence[Any], SnapshotCheck]:  # off the loop every model call shares
        record = snapshot_store(StoreRecords(db), kind, ref)
        passages = read_passages(artifacts, ref)
        return record, passages, check_snapshot(db, record, passages)

    try:
        record, passages, check = await asyncio.to_thread(read)
    except db.driver.Error as exc:
        raise StoresUnreachableError(
            f"can't read the stores database ({type(exc).__name__}): is it running, and set up"
            " (python -m cfr_v2.stores setup)?"
        ) from None
    if not check.ok:
        held = _DOCUMENTS[kind]
        raise ProcedureStoreError(
            f"store {record.name} doesn't hold snapshot {ref} as it is: {check.missing} of its {held}"
            f" are missing and {check.extra} documents aren't its {held}"
        )
    llm = GatewayLlm(client)
    rag = await stack.enter_async_context(open_store_rag(record, url, embedder, llm, query_only=True))
    return search(rag, ref, passages, llm)
