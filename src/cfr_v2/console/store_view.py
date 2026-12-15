"""The Stores area (LDR-0049): a tab per kind of store, each listing its stores in Postgres and holding
its commands. Reads the stores database only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Kind:
    key: str  # the tab's address, the command group and the store kind
    tab: str
    does: str  # one line under the tabs
    empty: str  # what to do when it has no store yet
    ready: bool = True  # False: its documents aren't here yet


KINDS = (
    Kind(
        "procedures",
        "Procedures",
        "The CFR operating procedures: PDFs to a snapshot, a snapshot to its store. Routing and C05's checks "
        "search the store of the snapshot their release pins.",
        "No procedure store yet: build one from a snapshot, or append a later snapshot to an earlier store.",
    ),
    Kind(
        "chc",
        "CHC",
        "Servicing guidance from the help-center articles: what an agent should tell or do for the customer. "
        "Article JSON to a snapshot, a snapshot to its store. C07 will search the store of the snapshot its "
        "release pins.",
        "No CHC store yet: take a snapshot of the article folder, then build its store.",
    ),
    Kind(
        "amex_policies",
        "AMEX Policies",
        "Amex compliance policies: what the rules require. Waiting on the business team's documents (LDR-0047).",
        "No store yet: it comes once the business team sends the policy documents.",
        ready=False,
    ),
)
BY_KEY = {k.key: k for k in KINDS}


def read(env: Mapping[str, str], kind: str) -> tuple[list[Any], str | None]:
    """The kind's stores and their counts, or why they can't be read."""
    from cfr_v2.state import Database
    from cfr_v2.stores import StoreKind, stores_url
    from cfr_v2.stores.manage import summaries

    try:
        db = Database(stores_url(env), max_connections=1)
    except Exception as exc:  # noqa: BLE001 - shown on the page, as a type only
        return [], f"can't open the stores database ({type(exc).__name__})"
    try:
        return summaries(db, StoreKind(kind)), None
    except Exception as exc:  # noqa: BLE001 - not running, or not set up
        return [], (
            f"can't read the stores database ({type(exc).__name__}): is it running, and set up "
            "(python -m cfr_v2.stores setup)?"
        )
    finally:
        db.close()


def row(summary: Any, pinned: Sequence[str]) -> dict[str, Any]:
    r = summary.record
    return {
        "name": r.name,
        "holds": r.holds,
        "holds_short": f"{r.holds.removeprefix('sha256:')[:12]}…" if r.holds.startswith("sha256:") else r.holds,
        "state": r.state.value,
        "documents": summary.documents,
        "failed": summary.failed,
        "chunks": summary.chunks,
        "fingerprint": (r.fingerprint or "").removeprefix("sha256:")[:12],
        "model": r.embedding_model,
        "dimensions": r.embedding_dimensions,
        "pinned_by": list(pinned),
    }
