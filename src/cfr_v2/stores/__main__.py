"""The LightRAG stores (LDR-0049).

    python -m cfr_v2.stores setup     # the stores database, pgvector and the store records (safe to repeat)
    python -m cfr_v2.stores list      # every store: kind, what it holds, state, embedding model

Both use ``CFR_STORES_DATABASE_URL`` (default: the local Docker database ``cfr_stores``).
"""

from __future__ import annotations

import argparse
import sys

from cfr_v2.state import Database

from .records import StoreRecords
from .settings import stores_url
from .setup import setup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.stores", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="create the stores database, pgvector and the store records")
    sub.add_parser("list", help="list the stores")
    args = parser.parse_args(argv)
    url = stores_url()
    if args.command == "setup":
        report = setup(url)
        print(
            ("Created the stores database. " if report.database_created else "The stores database exists. ")
            + f"pgvector {report.vector_version}; store records ready."
        )
        return 0
    db = Database(url, max_connections=1)
    try:
        records = StoreRecords(db).list()
    finally:
        db.close()
    if not records:
        print("No stores yet.")
        return 0
    for r in records:
        print(f"{r.name}\t{r.kind}\t{r.state}\t{r.holds}\t{r.embedding_model} ({r.embedding_dimensions})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
