"""Help-center articles for the CHC store (LDR-0050).

    python -m cfr_v2.chc inspect /path/to/articles [--out inspect.json]
    python -m cfr_v2.chc extract /path/to/articles --out extract_trial

``inspect`` reads every article JSON under the folder (category subfolders included) and prints
numbers, category names and the names of files that aren't articles: nothing of their text, so it
can be shared. ``extract`` is a trial: it flattens and redacts every article, stores nothing, and
writes each one's redacted text to ``--out`` for reading. **Those files are article text: keep them
local.**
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
    from cfr_v2.intake.redaction import EEUtilsMasker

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.chc", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("inspect", help="numbers-only report on a folder of articles")
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--out", type=Path, help="also write the report as JSON")
    cmd = sub.add_parser("extract", help="trial: flatten and redact, store nothing, write the text to read")
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--out", type=Path, required=True, help="where to write the redacted text (keep it local)")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        print(f"error: no folder at {args.folder}", file=sys.stderr)
        return 2
    if args.command == "extract":
        return run_extract(args.folder, args.out)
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
