"""What the stores hold, which releases pin them, and deleting one no release pins (LDR-0049 step 6).

- ``summaries``: every store's record with its counts (processed and failed documents, chunks), for
  the console's Stores tabs and ``python -m cfr_v2.stores list``.
- ``pinned_by``: the releases in the registry that use a store. A snapshot's store by the snapshot it
  holds (``procedure_snapshot``, ``chc_snapshot``), any other by name (``chc_store``,
  ``amex_policies_store``).
- ``delete_store``: a store's LightRAG rows (edges before the nodes they refer to) and its record, in
  one transaction; refused while a release pins it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from cfr_v2.contracts import ReleaseManifest
from cfr_v2.state import Database

from .records import StoreKind, StoreRecord, StoreRecords

_TABLES = (
    "SELECT c.table_name FROM information_schema.columns c"
    " JOIN information_schema.tables t ON t.table_schema = c.table_schema AND t.table_name = c.table_name"
    " WHERE c.table_schema = 'public' AND c.table_name LIKE 'lightrag\\_%%' AND c.column_name = 'workspace'"
    " AND t.table_type = 'BASE TABLE' ORDER BY c.table_name"
)


class StorePinnedError(RuntimeError):
    """A release pins the store, so it isn't deleted."""


@dataclass(frozen=True)
class StoreSummary:
    record: StoreRecord
    documents: int  # processed
    failed: int  # documents not processed (failed, queued)
    chunks: int


def summaries(db: Database, kind: StoreKind | None = None) -> list[StoreSummary]:
    records = [r for r in StoreRecords(db).list() if kind is None or r.kind is kind]
    if not records:
        return []
    with db.transaction() as tx:
        tables = set(tx.column(_TABLES))
        status = (
            dict.fromkeys(r.name for r in records)
            if "lightrag_doc_status" not in tables
            else {
                w: (p, o)
                for w, p, o in tx.all(
                    "SELECT workspace, count(*) FILTER (WHERE status = 'processed'),"
                    " count(*) FILTER (WHERE status <> 'processed') FROM lightrag_doc_status GROUP BY workspace"
                )
            }
        )
        chunks = (
            {}
            if "lightrag_doc_chunks" not in tables
            else dict(tx.all("SELECT workspace, count(*) FROM lightrag_doc_chunks GROUP BY workspace"))
        )
    found = []
    for r in records:
        processed, other = status.get(r.name) or (0, 0)
        found.append(StoreSummary(r, int(processed), int(other), int(chunks.get(r.name, 0))))
    return found


def pinned_by(record: StoreRecord, releases: Iterable[ReleaseManifest]) -> list[str]:
    """The releases that use the store."""
    found = []
    for manifest in releases:
        if record.kind is StoreKind.PROCEDURES:
            uses = manifest.procedure_snapshot == record.holds
        elif record.kind is StoreKind.CHC and manifest.chc_snapshot is not None:
            uses = manifest.chc_snapshot == record.holds
        else:
            pins = (manifest.chc_store, manifest.amex_policies_store)
            uses = any(pin is not None and pin.name == record.name for pin in pins)
        if uses:
            found.append(manifest.release_id)
    return found


def registry_releases(registry: Path) -> list[ReleaseManifest]:
    """Every release in the registry that loads; a broken file is left out (Releases says why)."""
    from cfr_v2.registry import ReleaseRegistry

    reg, found = ReleaseRegistry(registry), []
    for path in sorted((registry / "releases").glob("*.yaml")):
        try:
            found.append(reg.load(path.stem))
        except Exception:  # noqa: BLE001, S112 - Releases reports broken files; here they pin nothing
            continue
    return found


def delete_store(db: Database, name: str, releases: Iterable[ReleaseManifest]) -> dict[str, int]:
    """The store's LightRAG rows and its record; ``StorePinnedError`` while a release pins it."""
    record = StoreRecords(db).get(name)
    if pins := pinned_by(record, releases):
        raise StorePinnedError(f"store {name} is pinned by {', '.join(pins)}: it stays")
    rows: dict[str, int] = {}
    with db.transaction() as tx:
        tables = sorted(tx.column(_TABLES), key=lambda t: (t != "lightrag_graph_edges", t))  # edges first
        for table in tables:
            rows[table] = tx.execute(f'DELETE FROM "{table}" WHERE workspace = %(w)s', {"w": name})
        StoreRecords(db).delete(name, tx)
    return rows
