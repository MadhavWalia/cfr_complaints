"""Prepare the stores database (LDR-0049): the database itself, pgvector, and the store records.

An empty data volume gets the database and the extension from ``docker/postgres/init``; an existing
one (or the enterprise database, once a platform owner has created it) gets them here. Every step
can run again: what exists is left as it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from cfr_v2.state import autocommit_connection

# The store records, in their own schema: LightRAG keeps its tables in public.
SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS cfr;
CREATE TABLE IF NOT EXISTS cfr.store (
    name                 text PRIMARY KEY CHECK (name ~ '^[a-z][a-z0-9_]{0,62}$'),
    kind                 text NOT NULL CHECK (kind IN ('procedures', 'chc', 'amex_policies')),
    holds                text NOT NULL,
    embedding_model      text NOT NULL,
    embedding_dimensions integer NOT NULL CHECK (embedding_dimensions > 0),
    lightrag_version     text NOT NULL,
    state                text NOT NULL CHECK (state IN ('importing', 'copying', 'building', 'appending', 'complete')),
    fingerprint          text,
    chunking             jsonb NOT NULL DEFAULT '{}'::jsonb,
    lineage              jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at           timestamptz NOT NULL DEFAULT now(),
    updated_at           timestamptz NOT NULL DEFAULT now()
);
"""


@dataclass(frozen=True)
class SetupReport:
    database_created: bool
    vector_version: str


def _admin_url(url: str) -> str:
    """The same server, its ``postgres`` database: where ``CREATE DATABASE`` runs."""
    return urlunsplit(urlsplit(url)._replace(path="/postgres"))


def database_name(url: str) -> str:
    name = urlsplit(url).path.lstrip("/")
    if not name or not name.replace("_", "").isalnum():
        raise ValueError(f"not a database name: {name!r}")
    return name


def setup(url: str) -> SetupReport:
    """Create the database when it is missing, then pgvector and the store records."""
    name = database_name(url)
    created = False
    with autocommit_connection(_admin_url(url)) as admin:
        if not admin.scalar("SELECT 1 FROM pg_database WHERE datname = %(name)s", {"name": name}):
            admin.execute(f'CREATE DATABASE "{name}"')
            created = True
    with autocommit_connection(url) as tx:
        tx.execute("CREATE EXTENSION IF NOT EXISTS vector")
        tx.execute(SCHEMA_SQL)
        version = tx.scalar("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    return SetupReport(created, str(version))
