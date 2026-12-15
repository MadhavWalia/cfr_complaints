"""Store records (LDR-0049): what each LightRAG store holds, and in what state.

A store is a LightRAG workspace in ``cfr_stores``; its record, in ``cfr.store`` in the same database,
says what it is: the kind, what it holds (a procedure snapshot's ref, or a
version for chc), its fingerprint, the embedding model and size it was made with, its chunking,
whether it is complete or part-way through a change, and where it came from.

Names: ``cfr_procedures_<first 12 characters of the snapshot's hash>`` for a procedure snapshot,
``chc_1``, ``chc_2`` … for chc. A name is also LightRAG's workspace, so it is lower-case letters,
digits and underscores.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from cfr_v2.state import Database, Tx

NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,62}")
PROCEDURES_PREFIX = "cfr_procedures_"
CHC_PREFIX = "cfr_chc_"
SNAPSHOT_PREFIXES = {"procedures": PROCEDURES_PREFIX, "chc": CHC_PREFIX}


class StoreKind(StrEnum):
    PROCEDURES = "procedures"  # a procedure snapshot: a document per procedure, a chunk per section
    CHC = "chc"  # help-center articles: a CHC snapshot's store (LDR-0050), or one copied as it was
    AMEX_POLICIES = "amex_policies"


class StoreState(StrEnum):
    IMPORTING = "importing"
    COPYING = "copying"
    BUILDING = "building"
    APPENDING = "appending"
    COMPLETE = "complete"


class StoreNotFoundError(LookupError):
    pass


class StoreExistsError(ValueError):
    pass


def check_name(name: str) -> str:
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"not a store name: {name!r} (lower-case letters, digits and _, starting with a letter)")
    return name


def snapshot_store_name(kind: str, ref: str) -> str:
    """A snapshot's store: ``cfr_procedures_`` or ``cfr_chc_`` (LDR-0050), then the first 12
    characters of the snapshot's hash."""
    digest = ref.removeprefix("sha256:")
    if not re.fullmatch(r"[0-9a-f]{12,}", digest):
        raise ValueError(f"not a snapshot ref: {ref!r}")
    return SNAPSHOT_PREFIXES[str(kind)] + digest[:12]


def procedures_store_name(procedures_ref: str) -> str:
    return snapshot_store_name("procedures", procedures_ref)


def chc_store_name(chc_ref: str) -> str:
    return snapshot_store_name("chc", chc_ref)


@dataclass(frozen=True)
class StoreRecord:
    name: str
    kind: StoreKind
    holds: str  # the snapshot's ref (a procedure or CHC snapshot's store), or a label (a copied store)
    embedding_model: str
    embedding_dimensions: int
    lightrag_version: str
    state: StoreState = StoreState.COMPLETE
    fingerprint: str | None = None
    chunking: dict[str, Any] = field(default_factory=dict)
    lineage: dict[str, Any] = field(default_factory=dict)  # copied from, imported from, appended to
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def complete(self) -> bool:
        return self.state is StoreState.COMPLETE


_COLUMNS = (
    "name, kind, holds, embedding_model, embedding_dimensions, lightrag_version, state, fingerprint, "
    "chunking, lineage, created_at, updated_at"
)


def _record(row: tuple) -> StoreRecord:
    (name, kind, holds, model, dims, version, state, fingerprint, chunking, lineage, created, updated) = row
    return StoreRecord(
        name=name,
        kind=StoreKind(kind),
        holds=holds,
        embedding_model=model,
        embedding_dimensions=dims,
        lightrag_version=version,
        state=StoreState(state),
        fingerprint=fingerprint,
        chunking=_json(chunking),
        lineage=_json(lineage),
        created_at=created,
        updated_at=updated,
    )


def _json(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value or {})


class StoreRecords:
    """The ``cfr.store`` table, on the stores database."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self, name: str) -> StoreRecord:
        found = self.find(name)
        if found is None:
            raise StoreNotFoundError(f"no store named {name!r}: run python -m cfr_v2.stores list")
        return found

    def find(self, name: str) -> StoreRecord | None:
        with self.db.transaction() as tx:
            row = tx.one(f"SELECT {_COLUMNS} FROM cfr.store WHERE name = %(name)s", {"name": name})
        return _record(row) if row else None

    def list(self) -> list[StoreRecord]:
        with self.db.transaction() as tx:
            return [_record(r) for r in tx.all(f"SELECT {_COLUMNS} FROM cfr.store ORDER BY kind, name")]

    def create(self, record: StoreRecord) -> StoreRecord:
        """A new record; ``StoreExistsError`` when the name is taken."""
        check_name(record.name)
        with self.db.transaction() as tx:
            row = tx.one(
                "INSERT INTO cfr.store (name, kind, holds, embedding_model, embedding_dimensions, lightrag_version,"
                " state, fingerprint, chunking, lineage)"
                " VALUES (%(name)s, %(kind)s, %(holds)s, %(model)s, %(dims)s, %(version)s, %(state)s, %(fingerprint)s,"
                " %(chunking)s::jsonb, %(lineage)s::jsonb)"
                f" ON CONFLICT (name) DO NOTHING RETURNING {_COLUMNS}",
                {
                    "name": record.name,
                    "kind": record.kind.value,
                    "holds": record.holds,
                    "model": record.embedding_model,
                    "dims": record.embedding_dimensions,
                    "version": record.lightrag_version,
                    "state": record.state.value,
                    "fingerprint": record.fingerprint,
                    "chunking": json.dumps(record.chunking),
                    "lineage": json.dumps(record.lineage),
                },
            )
        if row is None:
            raise StoreExistsError(f"a store named {record.name!r} already exists")
        return _record(row)

    def set_state(self, name: str, state: StoreState, *, fingerprint: str | None = None) -> StoreRecord:
        """A change of state; a fingerprint, when given, is recorded with it."""
        with self.db.transaction() as tx:
            row = tx.one(
                "UPDATE cfr.store SET state = %(state)s, fingerprint = COALESCE(%(fingerprint)s, fingerprint),"
                f" updated_at = now() WHERE name = %(name)s RETURNING {_COLUMNS}",
                {"name": name, "state": state.value, "fingerprint": fingerprint},
            )
        if row is None:
            raise StoreNotFoundError(f"no store named {name!r}")
        return _record(row)

    def set_holds(self, name: str, holds: str) -> StoreRecord:
        """What a store is shown to hold. Not for a procedure store: its ``holds`` is the snapshot it is
        checked against."""
        if self.get(name).kind is StoreKind.PROCEDURES:
            raise ValueError(f"store {name} holds a snapshot, which isn't relabelled")
        with self.db.transaction() as tx:
            row = tx.one(
                f"UPDATE cfr.store SET holds = %(holds)s, updated_at = now() WHERE name = %(name)s RETURNING {_COLUMNS}",
                {"name": name, "holds": holds},
            )
        return _record(row)

    def set_lineage(self, name: str, lineage: dict[str, Any]) -> StoreRecord:
        with self.db.transaction() as tx:
            row = tx.one(
                f"UPDATE cfr.store SET lineage = %(lineage)s::jsonb, updated_at = now() WHERE name = %(name)s"
                f" RETURNING {_COLUMNS}",
                {"name": name, "lineage": json.dumps(lineage)},
            )
        if row is None:
            raise StoreNotFoundError(f"no store named {name!r}")
        return _record(row)

    def delete(self, name: str, tx: Tx | None = None) -> bool:
        """The record only; the workspace's LightRAG rows are dropped by the caller."""
        if tx is not None:
            return tx.execute("DELETE FROM cfr.store WHERE name = %(name)s", {"name": name}) > 0
        with self.db.transaction() as own:
            return own.execute("DELETE FROM cfr.store WHERE name = %(name)s", {"name": name}) > 0


def store_fingerprint(db: Database, name: str) -> str:
    """What a store holds, as one hash: each document's id and a hash of its content, in id order,
    from LightRAG's documents table. Taken when a store is complete; a store whose documents change
    no longer matches it (LDR-0049 decision 9)."""
    with db.transaction() as tx:
        rows = tx.all(
            "SELECT id, md5(coalesce(content, '')) FROM lightrag_doc_full WHERE workspace = %(name)s ORDER BY id",
            {"name": name},
        )
    digest = hashlib.sha256()
    for doc_id, content_md5 in rows:
        digest.update(f"{doc_id}\t{content_md5}\n".encode())
    return f"sha256:{digest.hexdigest()}"
