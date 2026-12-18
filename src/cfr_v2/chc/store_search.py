"""Searching a CHC snapshot's store (LDR-0050): a hit names its article, section and URL."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AsyncExitStack
from typing import Any

from cfr_v2.contracts import ChcHit, ChcSearchRequest, ChcSearchResult
from cfr_v2.stores import StoreKind
from cfr_v2.stores.engine import LightRagSearch
from cfr_v2.stores.opening import open_snapshot_search

from .search import ChcPassage, chc_passages


class LightRagChcSearch(LightRagSearch):
    def __init__(self, rag: Any, chc_ref: str, passages: Sequence[ChcPassage], llm: Any) -> None:
        super().__init__(rag, passages, llm)
        self.chc_ref = chc_ref

    async def search(self, request: ChcSearchRequest) -> ChcSearchResult:
        return await super().search(request)

    def _hit(self, passage: ChcPassage, rank: int) -> ChcHit:
        return chc_hit(passage, rank)

    def _result(self, *, blocked: bool, hits: tuple[ChcHit, ...]) -> ChcSearchResult:
        return ChcSearchResult(chc_ref=self.chc_ref, blocked=blocked, hits=hits)


def chc_hit(passage: ChcPassage, rank: int) -> ChcHit:
    article, section = passage.article, passage.section
    return ChcHit(
        article_key=article.key,
        article_title=article.title,
        url=article.url,
        category=article.category,
        source_sha256=article.source_sha256,
        section_index=section.index,
        section_title=section.title,
        part=section.part,
        text=section.text,
        rank=rank,
    )


async def open_chc_search(chc_ref: str, stack: AsyncExitStack, **store: Any) -> LightRagChcSearch:
    """A search of the CHC snapshot's store, opened on ``stack`` after the same checks. ``store`` is what
    ``open_snapshot_search`` needs: ``artifacts``, ``db``, ``url``, ``embedder`` and ``client``."""
    return await open_snapshot_search(
        StoreKind.CHC, chc_ref, stack, read_passages=chc_passages, search=LightRagChcSearch, **store
    )
