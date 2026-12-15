"""Reading help-center articles (LDR-0050): V1's article JSON, flattened and redacted.

An article is one JSON file, under a category folder: ``title``, ``url`` and ``sections``; a section
has a ``section_title``, an optional ``overview`` and ``blocks`` (text, tables, lists, numbered steps,
which can nest). The flattening is V1's (``src/chc_lightrag/ingest.py``): tables as ``• key: value``
or ``| a | b |`` rows, lists as ``- item``, a step as ``Step N:`` then its blocks. The sections
"Revision history" and "Related links" are skipped. A section longer than ``MAX_SECTION_CHARS`` is
cut at paragraph breaks into parts, as procedure sections are, so each part stays one chunk.

An article is known by its URL, or by its file's path under the folder when it has none (decision 6).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cfr_v2.procedures.extract import MAX_SECTION_CHARS

EXCLUDED_TITLES = frozenset({"revision history", "related links"})
READER_VERSION = "chc-articles-1"


class NotAnArticleError(ValueError):
    """The file isn't one of V1's article JSON files. The message names the file, never its text."""


@dataclass(frozen=True)
class ArticleSection:
    index: int  # in the article, after excluded and empty sections are left out
    title: str
    text: str
    part: int = 1  # a long section's parts, 1, 2, …


@dataclass(frozen=True)
class Article:
    path: str  # under the folder, with / separators
    url: str | None
    title: str
    category: str | None
    sections: tuple[ArticleSection, ...]
    source_sha256: str  # of the file's bytes

    @property
    def key(self) -> str:
        """How the article is known across snapshots: its URL, else its path."""
        return self.url or self.path

    @property
    def characters(self) -> int:
        return sum(len(s.text) for s in self.sections)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t ]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def flatten_blocks(blocks: Iterable[dict[str, Any]]) -> str:
    """V1's flattening of a section's blocks to text."""
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        kind = block.get("type", "")
        if kind == "text":
            if text := str(block.get("text", "")).strip():
                parts.append(text)
        elif kind == "table":
            for row in block.get("rows", []):
                cells = [str(c) for c in row]
                parts.append(f"  • {cells[0]}: {cells[1]}" if len(cells) == 2 else "  | " + " | ".join(cells))
        elif kind == "list":
            for item in block.get("items", []):
                parts.append(f"  - {item.get('text', '') if isinstance(item, dict) else item}")
        if "step" in block:
            parts.append(f"\n{block['step']}:")
            if nested := flatten_blocks(block.get("blocks", [])):
                parts.append(nested)
        elif "blocks" in block and kind == "":
            if nested := flatten_blocks(block["blocks"]):
                parts.append(nested)
    return "\n".join(parts)


def _parts(text: str) -> list[str]:
    """``text`` in parts of at most ``MAX_SECTION_CHARS``, cut between lines (flattened blocks are
    lines); a line longer than that stays whole, as it can't be cut without breaking a sentence."""
    if len(text) <= MAX_SECTION_CHARS:
        return [text]
    parts, current = [], ""
    for line in text.split("\n"):
        joined = f"{current}\n{line}" if current else line
        if current and len(joined) > MAX_SECTION_CHARS:
            parts.append(current.strip())
            current = line
        else:
            current = joined
    if current.strip():
        parts.append(current.strip())
    return parts


def sections_of(data: dict[str, Any]) -> tuple[ArticleSection, ...]:
    found: list[ArticleSection] = []
    index = 0
    for section in data.get("sections") or []:
        if not isinstance(section, dict):
            continue
        title = str(section.get("section_title") or "").strip()
        if title.lower() in EXCLUDED_TITLES:
            continue
        pieces = [str(section.get("overview") or "").strip(), flatten_blocks(section.get("blocks") or [])]
        text = clean_text("\n\n".join(p for p in pieces if p))
        if not text:
            continue
        for part, piece in enumerate(_parts(text), start=1):
            found.append(ArticleSection(index, title, piece, part))
        index += 1
    return tuple(found)


def parse_article(raw: bytes, relative: str) -> Article:
    """An article from its file's bytes; ``relative`` is its path under the folder (an upload: its
    file name). Its folder is its category when the article names none."""
    name = relative.rsplit("/", 1)[-1]
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise NotAnArticleError(f"{name}: not JSON") from None
    if not isinstance(data, dict) or not str(data.get("title") or "").strip():
        raise NotAnArticleError(f"{name}: no title, so not an article")
    folder = relative.rsplit("/", 1)[0] if "/" in relative else None
    return Article(
        path=relative,
        url=str(data.get("url") or "").strip() or None,
        title=str(data["title"]).strip(),
        category=str(data.get("category") or "").strip() or folder,
        sections=sections_of(data),
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )


def read_article(path: Path, root: Path) -> Article:
    return parse_article(path.read_bytes(), path.relative_to(root).as_posix())


def article_files(folder: Path) -> list[Path]:
    """Every ``*.json`` under ``folder``, category subfolders included, in a stable order."""
    return sorted(p for p in folder.rglob("*.json") if p.is_file())


def read_articles(folder: Path) -> Iterator[Article | NotAnArticleError]:
    """Each file read, or why it isn't an article: one bad file never stops the rest."""
    for path in article_files(folder):
        try:
            yield read_article(path, folder)
        except NotAnArticleError as exc:
            yield exc
        except OSError as exc:
            yield NotAnArticleError(f"{path.name}: can't be read ({type(exc).__name__})")
