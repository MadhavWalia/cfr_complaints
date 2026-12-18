"""The LightRAG stores (LDR-0049).

    python -m cfr_v2.stores setup     # the stores database, pgvector and the store records (safe to repeat)
    python -m cfr_v2.stores list      # every store: kind, state, what it holds, counts, model, pinned by
    python -m cfr_v2.stores delete <store> --yes
                                      # a store no release pins: its LightRAG rows and its record
    python -m cfr_v2.stores relabel <store> "help-center articles, copied"
                                      # what a copied store is shown to hold (not a snapshot's store)
    python -m cfr_v2.stores copy-ailn --workspace chc --as chc_1 [--dsn postgresql://…]
                                      # a store copied once, as it is, from AILN GraphRAG's Postgres
    python -m cfr_v2.stores build sha256:<snapshot> [--concurrency 16]
                                      # a snapshot's store, a document per procedure, or per article
                                      # for a CHC snapshot (model calls)
    python -m cfr_v2.stores append sha256:<later> --from sha256:<earlier> [--plan]
                                      # the later snapshot's store: a copy of the earlier one, changed
                                      # by the difference only (model calls for what changed)

Each sends its traces, metrics and logs as the service ``cfr-v2-stores`` (LDR-0051). All use
``CFR_STORES_DATABASE_URL`` (default: the local Docker database ``cfr_stores``). ``build``
and ``append`` read the snapshot's passages from the artifact store (S3 settings). ``copy-ailn`` makes
no model call.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cfr_v2.state import Database
from cfr_v2.telemetry import get_logger, set_attributes, span

from .records import StoreKind, StoreRecords
from .settings import stores_url
from .setup import setup

logger = get_logger("cfr_v2.stores.cli")  # not __name__: run as -m, that is "__main__", outside cfr_v2's logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.stores", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="create the stores database, pgvector and the store records")
    sub.add_parser("list", help="list the stores")
    rl = sub.add_parser("relabel", help="change what a copied store is shown to hold")
    rl.add_argument("store")
    rl.add_argument("holds")
    de = sub.add_parser("delete", help="delete a store no release pins")
    de.add_argument("store")
    de.add_argument("--yes", action="store_true", help="delete it; otherwise only say what it holds")
    cp = sub.add_parser("copy-ailn", help="copy a store once from AILN GraphRAG's Postgres (chc)")
    cp.add_argument("--workspace", required=True, help="the store's name in AILN, e.g. chc")
    cp.add_argument("--as", dest="target", required=True, help="its name here, e.g. chc_1")
    cp.add_argument("--dsn", default=None, help="AILN's database (default: its local Docker one, port 5433)")
    bd = sub.add_parser("build", help="build a snapshot's store (gpt-5 calls: hours for a full snapshot)")
    bd.add_argument("snapshot")
    bd.add_argument("--concurrency", type=int, default=16, help="model calls at once (default 16)")
    ap = sub.add_parser("append", help="the later snapshot's store from the earlier one's, changing the difference")
    ap.add_argument("snapshot", help="the later snapshot")
    ap.add_argument("--from", dest="from_ref", required=True, help="the earlier snapshot, whose store is complete")
    ap.add_argument("--plan", action="store_true", help="say what would change, and write nothing")
    ap.add_argument("--concurrency", type=int, default=16, help="model calls at once (default 16)")
    args = parser.parse_args(argv)
    from cfr_v2.llm import close_model_loop
    from cfr_v2.telemetry import init_telemetry, shutdown_telemetry

    init_telemetry(service_name="cfr-v2-stores")  # traces, metrics and logs to Grafana (LDR-0051)
    try:
        return run_command(args)
    finally:
        close_model_loop()
        shutdown_telemetry()


def run_command(args: argparse.Namespace) -> int:
    url = stores_url()
    if args.command in ("build", "append"):
        return run_build_command(args, url)
    if args.command == "copy-ailn":
        return run_copy_command(args.workspace, args.target, args.dsn, url)
    if args.command == "setup":
        report = setup(url)
        print(
            ("Created the stores database. " if report.database_created else "The stores database exists. ")
            + f"pgvector {report.vector_version}; store records ready."
        )
        return 0
    if args.command == "relabel":
        return run_relabel_command(args.store, args.holds, url)
    if args.command == "delete":
        return run_delete_command(args.store, url, yes=args.yes)
    from .manage import pinned_by, registry_releases, summaries

    db = Database(url, max_connections=1)
    try:
        found = summaries(db)
    finally:
        db.close()
    if not found:
        print("No stores yet.")
        return 0
    releases = registry_releases(Path("registry"))
    for s in found:
        r = s.record
        pins = ", ".join(pinned_by(r, releases)) or "no release"
        print(
            f"{r.name}\t{r.kind}\t{r.state}\t{r.holds}\t{s.documents:,} documents, {s.failed:,} not processed,"
            f" {s.chunks:,} chunks\t{r.embedding_model} ({r.embedding_dimensions})\tpinned by {pins}"
        )
    return 0


def run_relabel_command(name: str, holds: str, url: str) -> int:
    """A span per relabel (LDR-0051): the store, its kind and the outcome; never the label."""
    db = Database(url, max_connections=1)
    with span("stores.relabel", new_trace=True, store=name, outcome="failed") as relabel_span:
        try:
            record = StoreRecords(db).set_holds(name, holds)
        except (ValueError, LookupError) as exc:
            set_attributes(relabel_span, outcome="refused")
            logger.warning("stores: %s not relabelled: %s", name, type(exc).__name__)
            print(f"error: {exc}", file=sys.stderr)
            return 2
        finally:
            db.close()
        set_attributes(relabel_span, kind=str(record.kind), outcome="ok")
    logger.info("stores: %s relabelled", name)
    print(f"{record.name} now holds {record.holds}")
    return 0


def run_delete_command(name: str, url: str, *, yes: bool) -> int:
    """A span per delete (LDR-0051): the store, its kind, documents and rows deleted, and the outcome:
    ok, asked (no --yes: only said what it holds), pinned or not_found."""
    from .manage import StorePinnedError, delete_store, pinned_by, registry_releases, summaries
    from .records import StoreNotFoundError

    releases = registry_releases(Path("registry"))
    db = Database(url, max_connections=2)
    with span("stores.delete", new_trace=True, store=name, outcome="failed") as delete_span:
        try:
            found = next((s for s in summaries(db) if s.record.name == name), None)
            if found is None:
                set_attributes(delete_span, outcome="not_found")
                logger.warning("stores: no store %s to delete", name)
                print(f"error: no store named {name!r}", file=sys.stderr)
                return 2
            set_attributes(delete_span, kind=str(found.record.kind), documents=found.documents)
            if pins := pinned_by(found.record, releases):
                set_attributes(delete_span, outcome="pinned")
                logger.warning("stores: %s is pinned by %d releases: not deleted", name, len(pins))
                print(f"error: store {name} is pinned by {', '.join(pins)}: it stays", file=sys.stderr)
                return 2
            print(f"{name}: {found.documents:,} documents, {found.chunks:,} chunks ({found.record.state})")
            if not yes:
                set_attributes(delete_span, outcome="asked")
                print("nothing deleted: add --yes to delete it")
                return 0
            try:
                rows = delete_store(db, name, releases)
            except (StorePinnedError, StoreNotFoundError) as exc:
                set_attributes(delete_span, outcome="pinned" if isinstance(exc, StorePinnedError) else "not_found")
                logger.warning("stores: %s not deleted: %s", name, type(exc).__name__)
                print(f"error: {exc}", file=sys.stderr)
                return 2
        finally:
            db.close()
        set_attributes(delete_span, deleted=sum(rows.values()), outcome="ok")
    logger.info("stores: deleted %s (%d rows)", name, sum(rows.values()))
    print(f"deleted {name} ({sum(rows.values()):,} rows)")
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


def run_copy_command(workspace: str, target: str, dsn: str | None, url: str) -> int:
    from cfr_v2.llm import model_loop

    from .copy import DEFAULT_AILN_DSN, CopyRefusedError, copy_from_ailn, mask

    source = dsn or DEFAULT_AILN_DSN
    print(f"copying AILN's {workspace} from {mask(source)} into {target} …", flush=True)
    db = Database(url, max_connections=2)
    # A span per copy (LDR-0051): the store made, documents copied, outcome; never the source's address
    with span("stores.copy", new_trace=True, store=target, kind=str(StoreKind.CHC), outcome="failed") as copy_span:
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
            set_attributes(copy_span, outcome="refused")
            logger.warning("stores: %s not copied: %s", target, type(exc).__name__)
            print(f"error: {exc}", file=sys.stderr)
            return 2
        finally:
            db.close()
        set_attributes(copy_span, documents=report.rows.get("lightrag_doc_status"), outcome="ok")
    print(f"complete: {report.store} in {report.seconds}s, fingerprint {report.fingerprint}")
    for table, columns in report.dropped_columns.items():
        print(f"  not copied, {table}: {', '.join(columns)}")
    return 0


def snapshot_passages(artifacts, ref: str) -> tuple[StoreKind, list]:
    """A procedure or CHC snapshot's passages, told apart by the snapshot's ``kind`` (LDR-0050)."""
    import json

    from cfr_v2.contracts import AuthorizationContext, Classification

    reader = AuthorizationContext(principal="stores.build", purpose="load passages")
    raw = artifacts.get(ref, classification=Classification.INTERNAL, authorization=reader)
    if json.loads(raw).get("kind") == "chc":
        from cfr_v2.chc.search import chc_passages

        return StoreKind.CHC, chc_passages(artifacts, ref)
    from cfr_v2.procedures.search import corpus_passages

    return StoreKind.PROCEDURES, corpus_passages(artifacts, ref)


def run_build_command(args: argparse.Namespace, url: str) -> int:
    import signal
    import threading

    from cfr_v2.artifacts import S3ArtifactStore, S3Settings
    from cfr_v2.llm import EmbeddingSettings, GatewayEmbeddingClient, GatewayModelClient, model_loop
    from cfr_v2.procedures.lightrag_engine import build_embedding_settings

    from .build import BuildRefusedError, append_store, build_store, plan_store_append
    from .procedures import ProcedureStoreError

    artifacts = S3ArtifactStore(S3Settings.from_env())
    kind, passages = snapshot_passages(artifacts, args.snapshot)
    db = Database(url, max_connections=3)
    stop = threading.Event()

    def ask_to_stop(signum: int, _frame: object) -> None:
        """Stop (SIGTERM) or Ctrl+C: finish the batch in progress. A second one: now."""
        if stop.is_set():
            raise SystemExit(128 + signum)
        stop.set()
        print("stopping after the batch in progress; stop again to end now", flush=True)

    try:
        if args.command == "append" and args.plan:
            plan, source = plan_store_append(db, args.from_ref, passages, kind)
            print(f"from {source.name}: {plan.line()}")
            return 0
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, ask_to_stop)
        embedder = GatewayEmbeddingClient(build_embedding_settings(EmbeddingSettings.from_env()))
        common = {"db": db, "url": url, "embedder": embedder, "client": GatewayModelClient(), "stop": stop}
        if args.command == "build":
            run = build_store(args.snapshot, passages, kind=kind, concurrency=args.concurrency, **common)
        else:
            run = append_store(
                args.from_ref, args.snapshot, passages, kind=kind, concurrency=args.concurrency, **common
            )
        report = model_loop().run(run)
    except (BuildRefusedError, ProcedureStoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        db.close()
    inserted = report.inserted
    if report.plan is not None:
        print(
            f"{report.plan.line()}; {report.deleted} deleted"
            + (f", {len(report.delete_failed)} could not be" if report.delete_failed else "")
        )
    if inserted is not None:
        print(
            f"{inserted.processed} of {inserted.documents} {'articles' if kind is StoreKind.CHC else 'procedures'}"
            f" processed, {len(inserted.failed)} failed;"
            f" {inserted.model_calls} model calls, {inserted.blocked_calls} blocked"
            + (f"; {inserted.refused} refused as duplicates of others" if inserted.refused else "")
        )
    again = (
        "; running it again won't add them" if inserted is not None and inserted.refused else "; run again to resume"
    )
    print(f"{report.store}: {report.state} in {report.seconds}s" + ("" if report.state == "complete" else again))
    return 0 if report.state == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
