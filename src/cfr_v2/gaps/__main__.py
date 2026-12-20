"""The systems Amex's own documents name (LDR-0061 step 1).

    python -m cfr_v2.gaps systems [--release <id>] [--out systems.xlsx]
    python -m cfr_v2.gaps systems --chc <snapshot ref> --procedures <snapshot ref>

Reads the procedure and CHC snapshots the release pins, from the artifact store, and writes a workbook of the
names they use as places to look, each with where it was found. No model, no database and no customer data.
It prints counts only. **The workbook quotes internal documents and names internal systems: keep it local.**

``--known`` is a CSV of systems we already have (columns name, aliases separated by ";", and status), by default
``config/structured_data/known-systems.csv``, which Git ignores.

``--not-systems`` is a CSV of terms that are no system (columns term, match and why), by default
``config/structured_data/not-systems.csv``. With match ``name`` it is the whole name; with ``word``, one word, and a
name goes when all its words are listed. Names are pruned after the search, to a sheet of their own.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from .names import Found, Known, NotSystem, Source, find, name_key, prune
from .workbook import split, write

KNOWN = Path("config/structured_data/known-systems.csv")
NOT_SYSTEMS = Path("config/structured_data/not-systems.csv")
OUT = Path("var/gaps/systems.xlsx")


def _read_csv(path: Path, first: str, others: set[str]) -> Iterator[tuple[int, dict[str, str]]]:
    """The rows that have a ``first``, with their line. Errors never quote the file."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle, strict=True)
        try:
            rows.fieldnames = [(c or "").strip().lower() for c in rows.fieldnames or ()]
            if first not in rows.fieldnames:
                raise ValueError(f"{path.name}: no '{first}' column")
            if odd := sorted(set(rows.fieldnames) - {first, *others, ""}):
                raise ValueError(f"{path.name}: columns are {first}, {', '.join(sorted(others))}, not {', '.join(odd)}")
            for r in rows:
                if None in r:
                    raise ValueError(
                        f"{path.name}, line {rows.line_num}: too many columns; put quotes round a value that has a comma"
                    )
                if any("\n" in (v or "") for v in r.values()):
                    raise ValueError(f"{path.name}, line {rows.line_num}: a value runs over lines; is a quote missing?")
                row = {c: (r.get(c) or "").strip() for c in (first, *others)}
                if row[first]:
                    yield rows.line_num, row
        except csv.Error:
            raise ValueError(f"{path.name}, line {rows.line_num}: a quote isn't closed, or is out of place") from None


def read_known(path: Path) -> list[Known]:
    known, taken = [], set()
    for line, row in _read_csv(path, "name", {"aliases", "status"}):
        aliases = tuple(a.strip() for a in row["aliases"].split(";") if a.strip())
        keys = {name_key(n) for n in (row["name"], *aliases)}
        if taken & keys:
            raise ValueError(f"{path.name}, line {line}: a name or alias is on an earlier line too")
        taken |= keys
        known.append(Known(row["name"], row["status"], aliases))
    return known


def read_not_systems(path: Path, known: Sequence[Known] = ()) -> list[NotSystem]:
    systems = {name_key(n) for k in known for n in (k.name, *k.aliases)}
    terms, taken = [], set()
    for line, row in _read_csv(path, "term", {"match", "why"}):
        where, match = f"{path.name}, line {line}", row["match"].lower()
        if match not in ("name", "word"):
            raise ValueError(f"{where}: match is 'name' (the whole name) or 'word'")
        if match == "word" and len(re.split(r"[ \-/]", row["term"])) > 1:
            raise ValueError(f"{where}: that is several words, so match has to be 'name'")
        if name_key(row["term"]) in systems:
            raise ValueError(f"{where}: the list of known systems has it too, so only one of them can be right")
        if name_key(row["term"]) in taken:
            raise ValueError(f"{where}: the term is on an earlier line too")
        taken.add(name_key(row["term"]))
        terms.append(NotSystem(row["term"], match == "name", row["why"]))
    return terms


def procedure_sources(store, ref: str) -> list[Source]:
    from cfr_v2.procedures import corpus_passages

    return [
        Source("procedures", p.document_id, p.document.name, p.section.title, _pages(p.section), p.section.text)
        for p in corpus_passages(store, ref)
    ]


def _pages(section) -> str:
    one = section.page_start == section.page_end
    return f"p. {section.page_start}" if one else f"pp. {section.page_start}–{section.page_end}"


def chc_sources(store, ref: str) -> list[Source]:
    from cfr_v2.chc.search import chc_passages

    return [
        Source("chc", p.document_id, p.article.title, p.section.title, p.article.url or p.article.path, p.section.text)
        for p in chc_passages(store, ref)
    ]


def print_found(found: Found, out: Path) -> None:
    """Counts, never a name: this may end up in a shared log."""
    main, once = split(found)
    documents = ", ".join(f"{n:,} {kind}" for kind, n in sorted(found.documents.items()))
    print(f"read {found.sources:,} sections of {documents or 'no documents'}")
    print(
        f"to check: {len(main):,} names, {sum(c.clear for c in main):,} clear; {sum(c.known is None for c in main):,} new to us"
    )
    print(f"possible, in one document only: {len(once):,} (on their own sheet)")
    print(f"left out: {len(found.left_out):,}, {sum(o.check for o in found.left_out):,} to check (on their own sheet)")
    if found.masked:
        print(f"possibly masked as a person's name: {found.masked:,} places")
    print(f"wrote {out}: keep it local")


def run_systems(args: argparse.Namespace) -> int:
    from cfr_v2.artifacts import S3ArtifactStore, S3Settings
    from cfr_v2.intake import IntakeSettings
    from cfr_v2.registry import ReleaseRegistry

    if args.out.exists() and not args.replace:
        raise ValueError(f"{args.out} is there already, perhaps with answers in it: give another --out, or --replace")
    refs = {"procedures": args.procedures, "chc": args.chc}
    about = []
    if not any(refs.values()):
        settings = IntakeSettings.from_env()
        manifest = ReleaseRegistry(settings.registry_dir).load(args.release or settings.release_id)
        refs = {"procedures": manifest.procedure_snapshot, "chc": manifest.chc_snapshot}
        about.append(("Release", manifest.release_id))
        for kind in [k for k, ref in refs.items() if ref is None]:
            print(f"note: {manifest.release_id} pins no {kind} snapshot, so none is read", file=sys.stderr)
    if not any(refs.values()):
        raise ValueError("there is no snapshot to read, so no workbook is written")
    about += [(f"Snapshot: {kind}", ref) for kind, ref in refs.items() if ref]
    known = []
    if args.known or KNOWN.is_file():
        known = read_known(args.known or KNOWN)
    else:
        print(f"note: no list of known systems at {KNOWN}, so every name is shown as new", file=sys.stderr)
    not_systems = []
    if args.not_systems or NOT_SYSTEMS.is_file():
        not_systems = read_not_systems(args.not_systems or NOT_SYSTEMS, known)
    else:
        print(f"note: no list of other terms at {NOT_SYSTEMS}, so expect more that are no system", file=sys.stderr)
    try:
        store = S3ArtifactStore(S3Settings.from_env())
    except KeyError as exc:
        raise ValueError(f"{exc.args[0]} isn't set: load .env first") from None
    sources: list[Source] = []
    for kind, read in (("procedures", procedure_sources), ("chc", chc_sources)):
        if refs[kind]:
            print(f"reading the {kind} snapshot…", file=sys.stderr)
            sources += read(store, refs[kind])
    found = prune(find(sources, known), not_systems)
    write(args.out, found, about)
    print_found(found, args.out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.gaps", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("systems", help="the systems the procedures and CHC articles name")
    cmd.add_argument("--release", help="the release whose snapshots to read (default: the current one)")
    cmd.add_argument("--procedures", help="a procedure snapshot to read instead of the release's")
    cmd.add_argument("--chc", help="a CHC snapshot to read instead of the release's")
    cmd.add_argument("--known", type=Path, help=f"CSV of systems we already know (default {KNOWN}, if there)")
    cmd.add_argument(
        "--not-systems", type=Path, help=f"CSV of terms that are no system (default {NOT_SYSTEMS}, if there)"
    )
    cmd.add_argument("--out", type=Path, default=OUT, help=f"the workbook (default {OUT})")
    cmd.add_argument("--replace", action="store_true", help="write over a workbook that is there already")
    args = parser.parse_args(argv)
    if args.release and (args.procedures or args.chc):
        parser.error("give a release, or snapshots")
    from botocore.exceptions import BotoCoreError, ClientError
    from pydantic import ValidationError

    from cfr_v2.artifacts import ArtifactError, ArtifactNotFoundError

    try:
        return run_systems(args)
    except ArtifactNotFoundError as exc:
        print(f"error: a snapshot, or a document of it, isn't in the artifact store: {exc}", file=sys.stderr)
        return 1
    except (ArtifactError, BotoCoreError, ClientError) as exc:
        print(f"error: can't read the artifact store ({type(exc).__name__}): is it running?", file=sys.stderr)
        return 1
    except ValidationError as exc:  # its text quotes the document
        print(f"error: that isn't a snapshot of the kind asked for ({exc.error_count()} problems)", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:  # a bad ref or list, a release that isn't there
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
