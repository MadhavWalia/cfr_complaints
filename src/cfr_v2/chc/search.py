"""What a CHC snapshot's store holds (LDR-0050): the snapshot's passages. ``store_search`` searches them.

An article is one document in the store, ``a-<first 16 hex of sha256(its key)>``, stored with its
key (the URL, else its path) as ``file_path``; each section (or part of one) is one chunk, whose
text is the passage's text.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from cfr_v2.contracts import ChcArticle, ChcSection

from .snapshot import load_article, load_chc_snapshot

READERS = 8  # articles read at once; the storage client keeps 10 connections


def article_id(key: str) -> str:
    """``a-<first 16 hex of sha256(key)>``: an article's document id in its store."""
    return f"a-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}"


@dataclass(frozen=True)
class ChcPassage:
    article: ChcArticle
    section: ChcSection

    @property
    def text(self) -> str:
        return f"Article: {self.article.title}\nSection: {self.section.title}\n\n{self.section.text}"

    @property
    def key(self) -> str:
        return f"{self.document_id}-{self.section.index:04d}-{self.section.part}"

    @property
    def document_id(self) -> str:
        return article_id(self.article.key)

    @property
    def document_name(self) -> str:
        return self.article.key


def article_passages(articles: Sequence[ChcArticle]) -> list[ChcPassage]:
    return [ChcPassage(article, section) for article in articles for section in article.sections]


def chc_passages(store, ref: str) -> list[ChcPassage]:
    """The passages of every article in a CHC snapshot."""
    snapshot = load_chc_snapshot(store, ref)
    with ThreadPoolExecutor(READERS) as readers:  # thousands of small reads, each mostly waiting
        articles = list(readers.map(lambda e: load_article(store, e.article_ref), snapshot.entries))
    return article_passages(articles)
