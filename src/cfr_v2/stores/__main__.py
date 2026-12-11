"""The LightRAG stores (LDR-0049).

    python -m cfr_v2.stores setup     # the stores database, pgvector and the store records (safe to repeat)
    python -m cfr_v2.stores list      # every store: kind, what it holds, state, embedding model
    python -m cfr_v2.stores import lightrag_store_9fa877e8xxxx [--plan]
                                      # a procedure snapshot's folder store into cfr_procedures_<hash12>
    python -m cfr_v2.stores copy-ailn --workspace chc --as chc_1 [--dsn postgresql://…]
                                      # a store copied once, as it is, from AILN GraphRAG's Postgres

All use ``CFR_STORES_DATABASE_URL`` (default: the local Docker database ``cfr_stores``). ``import``
reads the snapshot's passages from the artifact store (S3 settings) for its section check, and makes
no model call: the folder's own vectors are reused (only vectors the folder lacks are embedded).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cfr_v2.state import Database

from .records import StoreRecords
from .settings import stores_url
from .setup import setup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.stores", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="create the stores database, pgvector and the store records")
    sub.add_parser("list", help="list the stores")
    imp = sub.add_parser("import", help="import a procedure snapshot's folder store into Postgres")
    imp.add_argument("folder", type=Path, help="the lightrag_store_<hash12> folder")
    imp.add_argument("--plan", action="store_true", help="say what the import would do, and write nothing")
    cp = sub.add_parser("copy-ailn", help="copy a store once from AILN GraphRAG's Postgres (chc)")
    cp.add_argument("--workspace", required=True, help="the store's name in AILN, e.g. chc")
    cp.add_argument("--as", dest="target", required=True, help="its name here, e.g. chc_1")
    cp.add_argument("--dsn", default=None, help="AILN's database (default: its local Docker one, port 5433)")
    args = parser.parse_args(argv)
    url = stores_url()
    if args.command == "import":
        return run_import_command(args.folder, url, plan_only=args.plan)
    if args.command == "copy-ailn":
        return run_copy_command(args.workspace, args.target, args.dsn, url)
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


class _NoModelCalls:
    """An import extracts nothing: a model call would be a bug."""

    async def complete(self, request):
        raise RuntimeError("an import makes no model call")


class _LazyEmbedder:
    """The gateway's embedding client, created only if the folder lacks vectors: a normal import
    needs its model and size, never a call."""

    def __init__(self) -> None:
        from cfr_v2.llm import EmbeddingSettings

        self.settings = EmbeddingSettings.from_env()
        self.model_id, self.dimensions = self.settings.model_id, self.settings.dimensions
        self._client = None

    async def embed(self, texts, **kwargs):
        if self._client is None:
            from cfr_v2.llm import GatewayEmbeddingClient

            self._client = GatewayEmbeddingClient(self.settings)
        return await self._client.embed(texts, **kwargs)


def run_import_command(folder: Path, url: str, *, plan_only: bool) -> int:
    from cfr_v2.artifacts import S3ArtifactStore, S3Settings
    from cfr_v2.llm import model_loop
    from cfr_v2.procedures.search import corpus_passages

    from .importer import ImportRefusedError, Progress, plan_import, read_procedure_folder, run_import

    embedder = _LazyEmbedder()
    db = Database(url, max_connections=2)
    try:
        print(f"reading {folder} …", flush=True)
        try:
            source, marker = read_procedure_folder(folder)
            plan = plan_import(source, marker, StoreRecords(db), embedder.dimensions)
        except (ImportRefusedError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(
            f"{plan.store}: {plan.documents:,} procedures from {plan.passages:,} sections of {plan.procedures_ref}"
            f"{' (continuing an unfinished import)' if plan.resumes else ''}"
        )
        print(f"  {plan.counts}")
        for warning in plan.warnings:
            print(f"  warning: {warning}")
        if plan_only:
            return 0
        passages = corpus_passages(S3ArtifactStore(S3Settings.from_env()), plan.procedures_ref)

        def show(p: Progress) -> None:
            if p.done in (0, p.total):
                print(f"[{p.phase_index}/{p.phases}] {p.phase}: {p.done:,} of {p.total:,}", flush=True)

        try:
            report = model_loop().run(
                run_import(
                    source, marker, passages, db=db, url=url, embedder=embedder, client=_NoModelCalls(), progress=show
                )
            )
        except ImportRefusedError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(
            f"{report.status}: {report.plan.store} in {report.seconds}s; vectors {report.vectors_reused:,} reused,"
            f" {report.vectors_embedded:,} embedded; sections {report.sections}"
        )
        for problem in report.problems:
            print(f"  problem: {problem}")
        return 0 if report.status == "complete" else 1
    finally:
        db.close()


def run_copy_command(workspace: str, target: str, dsn: str | None, url: str) -> int:
    from cfr_v2.llm import model_loop

    from .copy import DEFAULT_AILN_DSN, CopyRefusedError, copy_from_ailn, mask

    source = dsn or DEFAULT_AILN_DSN
    print(f"copying AILN's {workspace} from {mask(source)} into {target} …", flush=True)
    db = Database(url, max_connections=2)
    try:
        report = model_loop().run(
            copy_from_ailn(
                workspace,
                target,
                source_dsn=source,
                db=db,
                url=url,
                embedder=_LazyEmbedder(),
                client=_NoModelCalls(),
                progress=lambda table, n: print(f"  {table}: {n:,} rows", flush=True),
            )
        )
    except (CopyRefusedError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        db.close()
    print(f"complete: {report.store} in {report.seconds}s, fingerprint {report.fingerprint}")
    for table, columns in report.dropped_columns.items():
        print(f"  not copied, {table}: {', '.join(columns)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
