"""Procedure documents (LDR-0019).

    python -m cfr_v2.procedures inspect /path/to/pdfs
    python -m cfr_v2.procedures inspect /path/to/pdfs --out inspect.json
    python -m cfr_v2.procedures extract /path/to/pdfs --out extract_trial
    python -m cfr_v2.procedures snapshot /path/to/pdfs [--previous sha256:...]
    python -m cfr_v2.procedures snapshot --confluence
    python -m cfr_v2.procedures snapshot --add-to sha256:<previous> new1.pdf new2.pdf [--leave-out KEY]
    python -m cfr_v2.procedures search sha256:<snapshot> "fee charged after the card was cancelled"

``inspect`` and the printed output of ``extract`` and ``snapshot`` carry file names, dates, counts
and flags only, never document text, so they can be shared. ``extract`` is a trial: it stores
nothing, and ``--out`` writes the redacted text for reading locally. **Those files are document
text: keep them local.** ``snapshot`` stores the originals and the redacted sections.
A snapshot's store is in Postgres (LDR-0049): ``python -m cfr_v2.stores build`` makes it, and
``append`` makes a later snapshot's from it. ``search`` tries queries against it, as the router does:
**it prints section titles, and passages with ``--text``, so keep its output local too.**

Adding documents (LDR-0043): ``snapshot --add-to`` makes a snapshot of the previous one's documents
plus the PDFs given, choosing each procedure's current version again; ``python -m cfr_v2.stores
append`` then gives it its store.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from cfr_v2.contracts import ProcedureDocument, ProcedureStatus
from cfr_v2.stores.sections import MAX_SECTION_CHARS

from .corpus import SnapshotResult, build_snapshot, load_snapshot
from .inspect import FRONT_LABELS, DocumentReport, inspect_pdf
from .sources import (
    ChosenPdfSource,
    ConfluenceSettings,
    ConfluenceSource,
    ManualPdfSource,
    ProcedureSource,
    ProcedureSourceError,
)

MAX_PDF_BYTES = 200 * 1024 * 1024  # procedure PDFs with images are larger than case artifacts


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def print_report(reports: list[DocumentReport]) -> None:
    header = (
        "pages",
        "chars/pg",
        "low-text",
        "tables",
        "real tbl",
        "images",
        "real img",
        "front",
        "toc items",
        "toc near",
        "toc any",
        "font hdg",
        "repeated",
    )
    print(f"{'document':<46}" + "".join(f"{h:>10}" for h in header))
    for r in reports:
        if r.status != "ok":
            print(f"{r.document[:45]:<46}  could not read: {r.status}")
            continue
        cells = (
            r.pages,
            r.chars_per_page,
            r.low_text_pages,
            r.tables,
            r.content_tables,
            r.images,
            r.content_images,
            f"{sum(r.front_fields.values())}/{len(FRONT_LABELS)}",
            r.contents_entries,
            _pct(r.contents_match),
            _pct(r.contents_anywhere_match),
            r.font_headings,
            r.repeated_lines,
        )
        print(f"{r.document[:45]:<46}" + "".join(f"{c:>10}" for c in cells))
    read = [r for r in reports if r.status == "ok"]
    unique = {r.sha256: r for r in read}
    pages = sum(r.pages for r in unique.values())
    print(f"\n{len(read)} of {len(reports)} files read; {len(unique)} distinct by content")
    print(f"distinct: {pages:,} pages; {sum(r.chars for r in unique.values()):,} characters")
    if pages:
        distinct = unique.values()
        low = sum(r.low_text_pages for r in distinct)
        print(f"low-text pages: {low} ({_pct(low / pages)})")
        print(f"tables: {sum(r.tables for r in distinct)}, real {sum(r.content_tables for r in distinct)}")
        print(
            f"images: {sum(r.images for r in distinct)}, real {sum(r.content_images for r in distinct)} "
            f"on {sum(r.pages_with_content_images for r in distinct)} pages"
        )
        for name in FRONT_LABELS:
            print(f"first pages have {name}: {sum(r.front_fields.get(name, False) for r in distinct)} of {len(unique)}")
        entries = sum(r.contents_entries for r in distinct)
        if entries:
            near = sum(r.contents_found for r in distinct) / entries
            anywhere = sum(r.contents_anywhere for r in distinct) / entries
            print(f"contents entries ({entries}): near their page {_pct(near)}; anywhere {_pct(anywhere)}")
    groups: dict[str, list[str]] = {}
    for r in read:
        groups.setdefault(r.sha256, []).append(r.document)
    copies = [names for names in groups.values() if len(names) > 1]
    if copies:
        print("\nidentical files:")
        for names in copies:
            print("  " + " = ".join(names))
    same_size: dict[tuple[int, int], set[str]] = {}
    for r in unique.values():
        same_size.setdefault((r.pages, r.chars), set()).add(r.document)
    lookalikes = [sorted(names) for names in same_size.values() if len(names) > 1]
    if lookalikes:
        print("\nsame size, different files (versions?):")
        for names in lookalikes:
            print("  " + " | ".join(names))


def _progress(number: int, total: int, document) -> None:
    print(f"[{number}/{total}] {document.name}", file=sys.stderr)


def _date(value) -> str:
    return value.isoformat() if value else "-"


def print_snapshot(result: SnapshotResult) -> None:
    header = (
        "status",
        "annual",
        "monthly",
        "file date",
        "pages",
        "method",
        "located",
        "sections",
        "largest",
        "over",
        "tables",
        "masked",
    )
    widths = (12, 12, 12, 12, 7, 10, 9, 10, 9, 6, 8, 8)
    print(f"{'document':<46}" + "".join(f"{h:>{w}}" for h, w in zip(header, widths, strict=True)))
    for entry in result.snapshot.entries:
        d = result.documents[entry.source_sha256]
        q = d.quality
        located = _pct(q.contents_located / q.contents_entries) if q.contents_entries else "-"
        cells = (
            entry.status.value[:10],
            _date(d.annual_review_date),
            _date(d.monthly_revision_date),
            _date(d.file_date),
            q.pages,
            q.method,
            located,
            len(d.sections),
            max((len(s.text) for s in d.sections), default=0),
            q.oversized_sections,
            q.tables,
            sum(s.pii_masked for s in d.sections),
        )
        print(f"{d.file_name[:45]:<46}" + "".join(f"{c:>{w}}" for c, w in zip(cells, widths, strict=True)))
    entries = result.snapshot.entries
    current = [result.documents[e.source_sha256] for e in entries if e.status == ProcedureStatus.CURRENT]
    sections = [s for d in current for s in d.sections]
    print(
        f"\n{len(entries)} distinct files, {len(current)} procedures; {result.reused} reused from the previous snapshot"
    )
    print(
        f"current: {sum(d.quality.pages for d in current):,} pages; {len(sections):,} sections; "
        f"{sum(len(s.text) for s in sections):,} characters"
    )
    print(f"sections over {MAX_SECTION_CHARS:,} characters: {sum(d.quality.oversized_sections for d in current)}")
    print(f"names taken from the file name: {sum(d.name_from_file for d in current)}")
    print(
        f"no monthly date: {sum(d.monthly_revision_date is None for d in current)}; "
        f"no annual date: {sum(d.annual_review_date is None for d in current)}"
    )
    print(f"PII masks: {sum(s.pii_masked for s in sections):,}")
    groups: dict[str, list] = {}
    for entry in entries:
        groups.setdefault(entry.procedure_key, []).append(entry)
    versions = [group for group in groups.values() if len(group) > 1]
    if versions:
        print("\nversions (first one is used):")
        for group in versions:
            ordered = sorted(group, key=lambda e: e.status != ProcedureStatus.CURRENT)
            print("  " + " > ".join(e.file_names[0] for e in ordered))
    review = [e for e in entries if e.flags]
    if review:
        print("\nplease check the version chosen:")
        for entry in review:
            print(f"  {entry.file_names[0]}: {', '.join(f.value for f in entry.flags)}")
    copies = [e.file_names for e in entries if len(e.file_names) > 1]
    if copies:
        print("\nidentical files:")
        for names in copies:
            print("  " + " = ".join(names))
    if result.snapshot.failures:
        print("\ncould not prepare (left out):")
        for failure in result.snapshot.failures:
            print(f"  {failure.file_name}: {failure.error}")


def _as_markdown(document: ProcedureDocument) -> str:
    parts = [f"# {document.name}\n"]
    for s in document.sections:
        part = f" (part {s.part})" if s.part > 1 else ""
        pages = f"page {s.page_start}" if s.page_start == s.page_end else f"pages {s.page_start}-{s.page_end}"
        parts.append(f"## {s.title}{part}\n\n_{pages}_\n\n{s.text}\n")
    return "\n".join(parts)


def write_review(result: SnapshotResult, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for document in result.documents.values():
        name = f"{Path(document.file_name).stem}.md"
        (folder / name).write_text(_as_markdown(document), encoding="utf-8")


def _source(args: argparse.Namespace) -> ProcedureSource:
    if args.confluence:
        return ConfluenceSource(ConfluenceSettings.from_env())
    if getattr(args, "add_to", None):
        return ChosenPdfSource(args.paths, dated=not args.undated)
    return ManualPdfSource(args.folder)


def _masker():
    from cfr_v2.redaction import EEUtilsMasker

    return EEUtilsMasker()


def run_extract(args: argparse.Namespace) -> int:
    from cfr_v2.artifacts import InMemoryArtifactStore

    store = InMemoryArtifactStore(max_bytes=MAX_PDF_BYTES)
    result = build_snapshot(_source(args), store=store, masker=_masker(), progress=_progress)
    print_snapshot(result)
    if args.out:
        write_review(result, args.out)
        print(f"\nredacted text written to {args.out}: keep it local")
    return 1 if result.snapshot.failures else 0


def run_snapshot(args: argparse.Namespace) -> int:
    from cfr_v2.stores.traced import TimedMasker, finished, snapshot_run
    from cfr_v2.telemetry import set_attributes

    store = _store()
    previous = load_snapshot(store, args.previous) if args.previous else None
    base = load_snapshot(store, args.add_to) if args.add_to else None
    masker = TimedMasker(_masker(), "procedures")
    with snapshot_run("procedures", masker, adding=base is not None) as run_span:
        try:
            result = build_snapshot(
                _source(args),
                store=store,
                masker=masker,
                previous=previous,
                progress=_progress,
                base=base,
                leave_out=args.leave_out or (),
            )
        except ValueError as exc:  # a name to leave out that matches nothing: checked before anything is read
            set_attributes(run_span, outcome="refused")
            print(f"error: {exc}", file=sys.stderr)
            return 2
        finished(run_span, result.ref, result.snapshot, result.reused)
    _register(result.stored)
    print_snapshot(result)
    if result.added is not None:
        print_added(result)
    print(f"\nsnapshot: {result.ref}")
    return 0  # saved; PDFs left out are listed above, not a failure


def print_added(result: SnapshotResult) -> None:
    added = result.added
    print(
        f"\nadded {len(added.added)} · new versions of {len(added.new_versions)} · "
        f"already in {len(added.already_in)} · left out {len(added.left_out)}"
    )
    for label, names in (
        ("new versions (the newer one is current; please check)", added.new_versions),
        ("already in the snapshot (nothing changed)", added.already_in),
        ("left out", added.left_out),
        ("version decided by the file's date or a tie (please check)", added.dated_by_file),
    ):
        if names:
            print(f"{label}:")
            for name in names:
                print(f"  {name}")


def _delete_given(paths: list[Path]) -> None:
    """The console's uploads: procedure content, kept nowhere but the snapshot's artifacts."""
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            print(f"warning: could not delete {path.name}: {type(exc).__name__}", file=sys.stderr)
    print(f"deleted the {len(paths)} given PDF file(s)")


def _store():
    from cfr_v2.artifacts import S3ArtifactStore, S3Settings

    return S3ArtifactStore(S3Settings.from_env(), max_bytes=MAX_PDF_BYTES)


def _embedder(settings=None):
    from cfr_v2.llm import GatewayEmbeddingClient

    return GatewayEmbeddingClient(settings)


def _register(stored: list) -> None:
    from cfr_v2.artifacts import register
    from cfr_v2.runtime import RuntimeSettings
    from cfr_v2.state import CaseStateRepository, Database

    db = Database(RuntimeSettings.from_env().state_database_url, max_connections=2)
    with db.transaction() as tx:
        repo = CaseStateRepository(tx)
        for item in stored:
            register(repo, item)


def print_hits(result, *, show_text: bool) -> None:
    if result.blocked:
        print("the gateway blocked part of the search, so it may have found less")
    print(f"{'#':>3} {'pages':>9}  document / section")
    for number, hit in enumerate(result.hits, start=1):
        pages = str(hit.page_start) if hit.page_start == hit.page_end else f"{hit.page_start}-{hit.page_end}"
        print(f"{number:>3} {pages:>9}  {hit.file_name} / {hit.section_title}")
        if show_text:
            print(f"\n{hit.text}\n")


def run_search(args: argparse.Namespace) -> int:
    from cfr_v2.contracts import ProcedureSearchRequest
    from cfr_v2.llm import model_loop
    from cfr_v2.procedures.store_search import open_procedure_search
    from cfr_v2.state import Database
    from cfr_v2.stores import stores_url
    from cfr_v2.stores.engine import StoreMismatchError
    from cfr_v2.stores.opening import ProcedureStoreError

    request = ProcedureSearchRequest(query=_masker().mask(args.query), limit=args.limit, redacted=True)
    url = stores_url()
    db = Database(url, max_connections=2)

    async def search():
        async with AsyncExitStack() as stack:
            found = await open_procedure_search(
                args.procedures, stack, artifacts=_store(), db=db, url=url, embedder=_embedder(), client=_chat_client()
            )
            return await found.search(request)

    try:
        print_hits(model_loop().run(search()), show_text=args.text)
    except (ProcedureStoreError, StoreMismatchError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        db.close()
    return 0


def _chat_client():
    from cfr_v2.llm import GatewayModelClient

    return GatewayModelClient()


IN_PLACE_WARNING = (
    "This changes the store the current release uses. While it runs, and until a release pins the new "
    "snapshot, routing can't search procedures. Stop the worker first: this refuses to start while case runs "
    "are queued or running. Afterwards the store holds the new snapshot only: going back means rebuilding the "
    "old one, unless --backup keeps a copy."
)
QUEUE_SQL = (
    "SELECT count(*) FILTER (WHERE status = 'QUEUED'), count(*) FILTER (WHERE status = 'RUNNING') FROM workflow_job"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.procedures", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("inspect", help="numbers-only report on a folder of PDFs")
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--out", type=Path, help="also write the report as JSON")
    for name, text in (("extract", "trial: store nothing"), ("snapshot", "store originals and redacted sections")):
        step = sub.add_parser(name, help=text)
        if name == "extract":
            step.add_argument("folder", type=Path, nargs="?")
        else:
            step.add_argument("paths", type=Path, nargs="*", help="a folder of PDFs; with --add-to, the PDFs to add")
        step.add_argument("--confluence", action="store_true", help="read from Confluence (not built yet)")
        if name == "extract":
            step.add_argument("--out", type=Path, help="write the redacted text here, for local reading")
        else:
            step.add_argument("--previous", help="snapshot ref: unchanged PDFs are not read again")
            step.add_argument("--add-to", help="snapshot ref: a snapshot of its documents plus the PDFs given")
            step.add_argument(
                "--leave-out",
                action="append",
                metavar="KEY",
                help="with --add-to: drop the previous document with this procedure key or file name (repeatable)",
            )
            step.add_argument(
                "--undated", action="store_true", help="the files' own dates mean nothing (uploads): use their names"
            )
            step.add_argument("--delete-after", action="store_true", help="delete the PDFs given when done")
    step = sub.add_parser("search", help="try a query against a snapshot's store")
    step.add_argument("procedures", help="the snapshot whose store to search")
    step.add_argument("query")
    step.add_argument("--limit", type=int, default=8)
    step.add_argument("--text", action="store_true", help="print the passages too")
    args = parser.parse_args(argv)
    if args.command in ("snapshot", "search"):  # traces, metrics and logs to Grafana (LDR-0051)
        from cfr_v2.llm import close_model_loop
        from cfr_v2.telemetry import init_telemetry, shutdown_telemetry

        init_telemetry(service_name="cfr-v2-procedures")
        try:
            return run_command(parser, args)
        finally:
            close_model_loop()
            shutdown_telemetry()
    return run_command(parser, args)


def run_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:  # noqa: C901
    if args.command == "search":
        return run_search(args)
    if args.command == "snapshot":
        if args.add_to:
            if not args.paths:
                parser.error("--add-to: give the PDFs to add")
        elif args.leave_out:
            parser.error("--leave-out needs --add-to")
        elif len(args.paths) > 1:
            parser.error("give one folder of PDFs (or --add-to and the PDFs to add)")
        elif not args.paths and not args.confluence:
            parser.error("give a folder of PDFs, or --confluence")
        args.folder = args.paths[0] if args.paths and not args.add_to else None
        try:
            return run_snapshot(args)
        except ProcedureSourceError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        finally:
            if args.delete_after and args.paths:
                _delete_given([p for p in args.paths if p.is_file()])
    if args.command == "extract":
        if not args.folder and not args.confluence:
            parser.error("give a folder of PDFs, or --confluence")
        try:
            return run_extract(args)
        except ProcedureSourceError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    paths = sorted(p for p in args.folder.iterdir() if p.suffix.lower() == ".pdf") if args.folder.is_dir() else []
    if not paths:
        print(f"error: no PDF files in {args.folder}", file=sys.stderr)
        return 1
    reports = []
    for i, path in enumerate(paths, start=1):
        print(f"[{i}/{len(paths)}] {path.name}", file=sys.stderr)
        reports.append(inspect_pdf(path))
    print_report(reports)
    if args.out:
        args.out.write_text(json.dumps([r.as_dict() for r in reports], indent=2) + "\n")
        print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
