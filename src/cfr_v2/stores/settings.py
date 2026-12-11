"""Where the LightRAG stores live, and the settings LightRAG's Postgres storages read (LDR-0049).

Every store is a LightRAG workspace in one database, ``cfr_stores`` (``CFR_STORES_DATABASE_URL``),
on LightRAG's own Postgres storages. LightRAG reads its connection from ``POSTGRES_*`` variables,
once per process (a shared client), so they are exported before the first store opens, and a
second database in the same process is refused.

Light on purpose: no LightRAG import, so the console can use it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from urllib.parse import unquote, urlsplit

STORES_URL_ENV = "CFR_STORES_DATABASE_URL"
DEFAULT_STORES_URL = "postgresql://cfr:cfr@localhost:5432/cfr_stores"
# LightRAG's Postgres classes, as AILN GraphRAG uses them. PGTableGraphStorage, not the deprecated
# PGGraphStorage (which needs Apache AGE).
STORAGES = {
    "kv_storage": "PGKVStorage",
    "vector_storage": "PGVectorStorage",
    "graph_storage": "PGTableGraphStorage",
    "doc_status_storage": "PGDocStatusStorage",
}

# Vector tables keep LightRAG's plain names (LIGHTRAG_VDB_CHUNKS …): cfr's embedding function sets no
# ``model_name``, as AILN GraphRAG's doesn't, so a store copied from AILN lands in the tables cfr reads.
# The model a store was embedded with is in its record instead, and checked when it opens.

_exported: str | None = None  # the database this process's LightRAG client points at


class StoresDatabaseError(RuntimeError):
    """This process's LightRAG already points at another stores database."""


def stores_url(env: Mapping[str, str] = os.environ) -> str:
    return env.get(STORES_URL_ENV) or DEFAULT_STORES_URL


def lightrag_environment(url: str) -> dict[str, str]:
    """The variables LightRAG's Postgres storages read, derived from the stores database's URL.

    ``HNSW_HALFVEC``: text-embedding-3-large's 3072 dimensions pass the 2000 that plain HNSW and
    IVFFLAT allow; half-precision HNSW takes up to 4000 (pgvector >= 0.7). ``search_path=public``
    keeps LightRAG's tables in ``public`` whatever the role is called (the store records have their
    own schema).
    """
    parts = urlsplit(url)
    database = parts.path.lstrip("/")
    if not database:
        raise ValueError(f"{STORES_URL_ENV} names no database")
    return {
        "POSTGRES_HOST": parts.hostname or "localhost",
        "POSTGRES_PORT": str(parts.port or 5432),
        "POSTGRES_USER": unquote(parts.username or ""),
        "POSTGRES_PASSWORD": unquote(parts.password or ""),
        "POSTGRES_DATABASE": database,
        "POSTGRES_VECTOR_INDEX_TYPE": "HNSW_HALFVEC",
        "POSTGRES_SERVER_SETTINGS": "search_path=public",
    }


def export_lightrag_environment(url: str, environ: MutableMapping[str, str] = os.environ) -> None:
    """Point this process's LightRAG at ``url``. Once per process: LightRAG keeps one client."""
    global _exported
    if _exported is not None and _exported != url:
        raise StoresDatabaseError("this process's LightRAG already uses another stores database")
    environ.update(lightrag_environment(url))
    _exported = url
