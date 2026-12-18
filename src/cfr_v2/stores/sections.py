"""From a search hit back to its procedure section (LDR-0049 decision 7).

A procedure store in Postgres holds a document per procedure (id ``p-<source sha256[:16]>``) and a
chunk per section, whose text is the section's passage text (``Passage.text``). LightRAG keeps no
section, pages or dates, so a hit is matched to the pinned snapshot's passages:

1. **By passage id**: a store built a section per document (the folders, until they go) has the
   passage id as the chunk's ``file_path``.
2. **By exact text**: the chunk's text is a passage's text.
3. **By containment**: a section LightRAG cut in two (a single block too long for one chunk, in an
   imported store) gives chunks that are parts of a passage. The procedure comes from the chunk id
   (``p-<sha16>-chunk-NNN``) or, failing that, from ``file_path`` (the procedure's name); the
   passage of that procedure containing the chunk's text is the hit. LightRAG cuts by tokens, and a
   cut inside a multi-byte character (a curly quote, a dash) leaves a replacement character (U+FFFD)
   at the edge of each piece, so those are ignored at a piece's ends.

A chunk that matches none of these is dropped by the caller and counted. No model call; no LightRAG
import, so tests need neither.

CHC passages (LDR-0050) are matched the same way: anything with ``text``, ``key`` (its passage id),
``document_id`` (``p-…`` or ``a-…`` and 16 hex) and ``document_name`` (its document's ``file_path``).

LightRAG cleans text before storing it (``sanitize_text_for_encoding``: trimmed, HTML entities
unescaped, surrogates and control characters other than tab and newlines removed), so both sides are
cleaned the same way before they are compared. A build joins a procedure's sections with
``SECTION_SEPARATOR`` and has LightRAG split on it only, so each section is one chunk; it is
printable because LightRAG's cleaning would remove a control character.
"""

from __future__ import annotations

import hashlib
import html
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

_CHUNK_OF = re.compile(r"([a-z]-[0-9a-f]{16})-chunk-\d+")
SECTION_SEPARATOR = "\n\n<<cfr:section>>\n\n"
MAX_SECTION_CHARS = 6000  # about 1,500 tokens: one passage. Longer sections are cut when they are read
CHUNK_TOKENS = 2048  # above almost every passage, so a passage stays one chunk
# A passage over CHUNK_TOKENS (dense tables tokenize at under 3 characters a token) is cut by LightRAG
# into windows of CHUNK_TOKENS that share this many tokens, so no sentence is lost at a cut. Passages
# under the limit are not touched by it. Search matches each window back to its passage.
CHUNK_OVERLAP_TOKENS = 200
# As LightRAG 1.5's sanitize_text_for_encoding (utils.py): surrogates and non-characters, then control
# characters other than \t, \n and \r.
_SURROGATES = re.compile(r"[\uD800-\uDFFF\uFFFE\uFFFF]")
_CONTROL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")


class Match(StrEnum):
    PASSAGE_ID = "passage_id"
    EXACT = "exact"
    CONTAINED = "contained"
    NONE = "none"  # its procedure is in the snapshot, its text in none of the procedure's sections
    UNKNOWN_PROCEDURE = "unknown_procedure"  # neither its chunk id nor its name is a procedure of the snapshot
    EMPTY = "empty"


CUT = "\ufffd"  # what decoding half a multi-byte character gives


def cleaned(text: str) -> str:
    """Text as LightRAG stores it."""
    text = html.unescape(text.strip())
    return _CONTROL.sub("", _SURROGATES.sub("", text)).strip()


class Passage(Protocol):
    @property
    def text(self) -> str: ...
    @property
    def key(self) -> str: ...
    @property
    def document_id(self) -> str: ...
    @property
    def document_name(self) -> str: ...


def _digest(text: str) -> str:
    return hashlib.sha256(cleaned(text).encode("utf-8")).hexdigest()


@dataclass
class SectionMatcher:
    """The pinned snapshot's passages, indexed for matching chunks. ``counts`` tallies how each
    chunk was matched, for telemetry (counts only)."""

    passages: Iterable[Passage]
    counts: dict[Match, int] = field(default_factory=lambda: defaultdict(int))

    def __post_init__(self) -> None:
        passages = list(self.passages)
        self._by_id = {p.key: p for p in passages}
        self._by_text = {_digest(p.text): p for p in passages}
        self._by_procedure: dict[str, list[tuple[Passage, str]]] = defaultdict(list)
        self._by_name: dict[str, list[tuple[Passage, str]]] = defaultdict(list)
        for p in passages:
            text = cleaned(p.text)
            self._by_procedure[p.document_id].append((p, text))
            self._by_name[p.document_name].append((p, text))

    def match(self, chunk: Mapping[str, Any]) -> Passage | None:
        found, how = self._match(chunk)
        self.counts[how] += 1
        return found

    def _match(self, chunk: Mapping[str, Any]) -> tuple[Passage | None, Match]:
        file_path = str(chunk.get("file_path") or "")
        if file_path in self._by_id:
            return self._by_id[file_path], Match.PASSAGE_ID
        content = cleaned(str(chunk.get("content") or ""))
        if not content:
            return None, Match.EMPTY
        exact = self._by_text.get(_digest(content))
        if exact is not None:
            return exact, Match.EXACT
        of = _CHUNK_OF.fullmatch(str(chunk.get("chunk_id") or ""))
        candidates = self._by_procedure.get(of.group(1), []) if of else []
        if not candidates:
            candidates = self._by_name.get(file_path, [])
        if not candidates:
            return None, Match.UNKNOWN_PROCEDURE
        piece = content.strip(CUT).strip() or content
        for passage, text in candidates:
            if piece in text:
                return passage, Match.CONTAINED
        return None, Match.NONE
