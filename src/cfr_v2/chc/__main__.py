"""Help-center articles for the CHC store (LDR-0050).

    python -m cfr_v2.chc inspect /path/to/articles [--out inspect.json]
    python -m cfr_v2.chc extract /path/to/articles --out extract_trial
    python -m cfr_v2.chc snapshot /path/to/articles [--previous <snapshot ref>]
    python -m cfr_v2.chc add <snapshot ref> a.json b.json [--leave-out <url or path> ...]
    python -m cfr_v2.chc show <snapshot ref>
    python -m cfr_v2.chc search <snapshot ref> "query" [--limit 8] [--text]

``inspect`` reads every article JSON under the folder (category subfolders included) and prints
numbers, category names and the names of files that aren't articles: nothing of their text, so it
can be shared. ``extract`` is a trial: it flattens and redacts every article, stores nothing, and
writes each one's redacted text to ``--out`` for reading. **Those files are article text: keep them
local.**

``snapshot`` stores each article (the original JSON RESTRICTED, its redacted form INTERNAL) and the
snapshot listing them, and prints its ref; with ``--previous``, unchanged files aren't redacted again.
``add`` makes a new snapshot of an earlier one's articles plus the files given (same URL: replaced).
Both need the artifact store and the state database, as procedure snapshots do. ``search`` tries a
query against the snapshot's store (``python -m cfr_v2.stores build``), as C07 does: one gpt-5 call
for keywords. **With --text it prints article text: keep it local.**
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .articles import NotAnArticleError, read_articles
from .inspect import ArticleReport, inspect_articles


def print_report(report: ArticleReport) -> None:
    print(f"{report.articles:,} articles; {report.sections:,} sections; {report.characters:,} characters")
    print(f"  without a URL (known by their path): {report.without_url:,}")
    print(
        f"  sections cut into parts (over {report.as_dict()['section_limit']:,} characters): {report.split_sections:,}"
    )
    print(f"  longest section: {report.longest_section:,} characters")
    for label, names in (
        ("without text (no section left)", report.without_text),
        ("repeating another article's URL", report.repeated_urls),
        ("not articles", report.not_articles),
    ):
        print(f"  {label}: {len(names):,}")
        for name in names[:20]:
            print(f"    {name}")
        if len(names) > 20:
            print(f"    … and {len(names) - 20:,} more")
    print("categories:")
    for category, count in report.categories.most_common():
        print(f"  {category}: {count:,}")


def _masker():
    from cfr_v2.redaction import EEUtilsMasker

    return EEUtilsMasker()


def run_extract(folder: Path, out: Path) -> int:
    from .redact import RedactionRejectedError, redact_article

    masker = _masker()
    out.mkdir(parents=True, exist_ok=True)
    written = failed = 0
    for item in read_articles(folder):
        if isinstance(item, NotAnArticleError):
            failed += 1
            print(f"not read: {item}", file=sys.stderr)
            continue
        try:
            redacted = redact_article(item, masker)
        except RedactionRejectedError as exc:
            failed += 1
            print(f"not redacted: {item.path}: {exc}", file=sys.stderr)  # a fixed reason, never text
            continue
        article = redacted.article
        lines = [f"# {article.title}", f"Source: {article.url or article.path}", ""]
        for section in article.sections:
            heading = section.title + (f" (part {section.part})" if section.part > 1 else "")
            lines += [f"## {heading}" if heading else "##", section.text, ""]
        target = out / (item.path.removesuffix(".json") + ".md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines), encoding="utf-8")
        written += 1
    print(f"{written:,} articles written to {out}, {failed:,} left out: keep them local")
    return 1 if failed else 0


def _store():
    from cfr_v2.artifacts import S3ArtifactStore, S3Settings

    return S3ArtifactStore(S3Settings.from_env())


def _register(stored: list) -> None:
    from cfr_v2.artifacts import register
    from cfr_v2.runtime import RuntimeSettings
    from cfr_v2.state import CaseStateRepository, Database

    db = Database(RuntimeSettings.from_env().state_database_url, max_connections=2)
    try:
        with db.transaction() as tx:
            repo = CaseStateRepository(tx)
            for item in stored:
                register(repo, item)
    finally:
        db.close()


def _progress(number: int, total: int, path: str) -> None:
    if number == total or number % 250 == 0:
        print(f"  {number:,}/{total:,}", file=sys.stderr)


def print_snapshot(result) -> None:
    snapshot = result.snapshot
    print(
        f"{len(snapshot.entries):,} articles ({result.reused:,} unchanged, not read again) · "
        f"{len(snapshot.failures):,} left out · {len(snapshot.repeated):,} repeating a URL"
    )
    for failure in snapshot.failures[:20]:
        print(f"  left out: {failure.path}: {failure.error}")
    for path in snapshot.repeated[:20]:
        print(f"  repeats an earlier article's URL: {path}")
    if added := result.added:
        print(
            f"added {len(added.added):,} · changed {len(added.changed):,} · "
            f"already in {len(added.already_in):,} · left out {len(added.left_out):,}"
        )
        for label, names in (("changed", added.changed), ("left out", added.left_out)):
            for name in names[:20]:
                print(f"  {label}: {name}")
    print(f"\nsnapshot: {result.ref}")


def run_snapshot(args: argparse.Namespace) -> int:
    from cfr_v2.stores.traced import TimedMasker, finished, snapshot_run
    from cfr_v2.telemetry import set_attributes

    from .snapshot import FolderArticles, GivenArticles, build_chc_snapshot, load_chc_snapshot

    store = _store()
    if args.command == "add":
        missing = [str(p) for p in args.files if not p.is_file()]
        if missing:
            print(f"error: no file at {', '.join(missing)}", file=sys.stderr)
            return 2
    masker = TimedMasker(_masker(), "chc")
    with snapshot_run("chc", masker, adding=args.command == "add") as run_span:
        try:
            if args.command == "add":
                source = GivenArticles({p.name: p.read_bytes() for p in args.files})
                base = load_chc_snapshot(store, args.snapshot)
                result = build_chc_snapshot(
                    source, store=store, masker=masker, base=base, leave_out=args.leave_out or (), progress=_progress
                )
            else:
                previous = load_chc_snapshot(store, args.previous) if args.previous else None
                result = build_chc_snapshot(
                    FolderArticles(args.folder), store=store, masker=masker, previous=previous, progress=_progress
                )
        except ValueError as exc:  # a name to leave out that matches nothing: checked before anything is read
            set_attributes(run_span, outcome="refused")
            print(f"error: {exc}", file=sys.stderr)
            return 2
        finished(run_span, result.ref, result.snapshot, result.reused)
    _register(result.stored)
    if getattr(args, "delete_after", False):
        for path in args.files:
            path.unlink(missing_ok=True)
    print_snapshot(result)
    return 0  # saved; articles left out (pages with no text) are listed above, not a failure


def run_show(args: argparse.Namespace) -> int:
    from collections import Counter

    from .snapshot import load_article, load_chc_snapshot

    store = _store()
    snapshot = load_chc_snapshot(store, args.snapshot)
    categories: Counter[str] = Counter()
    sections = 0
    for entry in snapshot.entries:
        article = load_article(store, entry.article_ref)
        categories[article.category or "(no category)"] += 1
        sections += len(article.sections)
    print(
        f"{snapshot.source}: {len(snapshot.entries):,} articles, {sections:,} sections, {len(snapshot.failures):,} left out"
    )
    for category, count in categories.most_common():
        print(f"  {category}: {count:,}")
    return 0


def print_hits(result, *, show_text: bool) -> None:
    if result.blocked:
        print("the gateway blocked part of the search, so it may have found less")
    print(f"{'#':>3}  article / section")
    for number, hit in enumerate(result.hits, start=1):
        part = f" (part {hit.part})" if hit.part > 1 else ""
        print(f"{number:>3}  {hit.article_title} / {hit.section_title}{part}")
        print(f"     {hit.url or hit.article_key}")
        if show_text:
            print(f"\n{hit.text}\n")


def run_search(args: argparse.Namespace) -> int:
    from contextlib import AsyncExitStack

    from cfr_v2.chc.store_search import open_chc_search
    from cfr_v2.contracts import ChcSearchRequest
    from cfr_v2.llm import GatewayEmbeddingClient, GatewayModelClient, model_loop
    from cfr_v2.state import Database
    from cfr_v2.stores import stores_url
    from cfr_v2.stores.opening import ProcedureStoreError

    request = ChcSearchRequest(query=_masker().mask(args.query), limit=args.limit, redacted=True)
    url = stores_url()
    db = Database(url, max_connections=2)

    async def search():
        async with AsyncExitStack() as stack:
            found = await open_chc_search(
                args.snapshot,
                stack,
                artifacts=_store(),
                db=db,
                url=url,
                embedder=GatewayEmbeddingClient(),
                client=GatewayModelClient(),
            )
            return await found.search(request)

    try:
        print_hits(model_loop().run(search()), show_text=args.text)
    except ProcedureStoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        db.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.chc", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("inspect", help="numbers-only report on a folder of articles")
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--out", type=Path, help="also write the report as JSON")
    cmd = sub.add_parser("extract", help="trial: flatten and redact, store nothing, write the text to read")
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--out", type=Path, required=True, help="where to write the redacted text (keep it local)")
    cmd = sub.add_parser("snapshot", help="store the folder's articles as a CHC snapshot")
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--previous", help="snapshot ref: unchanged files are not redacted again")
    cmd = sub.add_parser("add", help="a new snapshot of an earlier one's articles plus the files given")
    cmd.add_argument("snapshot", help="the snapshot to add to")
    cmd.add_argument("files", type=Path, nargs="+")
    cmd.add_argument("--leave-out", action="append", help="an article to leave out, by URL or path (repeatable)")
    cmd.add_argument("--delete-after", action="store_true", help="delete the files given when done")
    cmd = sub.add_parser("show", help="what a CHC snapshot holds, in numbers")
    cmd.add_argument("snapshot")
    cmd = sub.add_parser("search", help="try a query against a CHC snapshot's store")
    cmd.add_argument("snapshot")
    cmd.add_argument("query")
    cmd.add_argument("--limit", type=int, default=8)
    cmd.add_argument("--text", action="store_true", help="print the sections too (keep it local)")
    args = parser.parse_args(argv)
    if args.command in ("snapshot", "add", "search"):  # traces, metrics and logs to Grafana (LDR-0051)
        from cfr_v2.llm import close_model_loop
        from cfr_v2.telemetry import init_telemetry, shutdown_telemetry

        init_telemetry(service_name="cfr-v2-chc")
        try:
            return run_command(args)
        finally:
            close_model_loop()
            shutdown_telemetry()
    return run_command(args)


def run_command(args: argparse.Namespace) -> int:
    if args.command == "search":
        return run_search(args)
    if args.command == "add":
        return run_snapshot(args)
    if args.command == "show":
        return run_show(args)
    if not args.folder.is_dir():
        print(f"error: no folder at {args.folder}", file=sys.stderr)
        return 2
    if args.command == "extract":
        return run_extract(args.folder, args.out)
    if args.command == "snapshot":
        return run_snapshot(args)
    report = inspect_articles(read_articles(args.folder))
    if not report.articles and not report.not_articles:
        print(f"error: no article JSON files under {args.folder}", file=sys.stderr)
        return 1
    print_report(report)
    if args.out:
        args.out.write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
