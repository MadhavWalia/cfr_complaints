"""``procedure.search`` over a snapshot's store (LDR-0049): what a hit says about its procedure."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AsyncExitStack
from typing import Any

from cfr_v2.contracts import ProcedureHit, ProcedureSearchRequest, ProcedureSearchResult
from cfr_v2.stores import StoreKind
from cfr_v2.stores.engine import GatewayLlm, LightRagSearch
from cfr_v2.stores.opening import open_snapshot_search

from .search import Passage, corpus_passages


class LightRagProcedureSearch(LightRagSearch):
    def __init__(self, rag: Any, procedures_ref: str, passages: Sequence[Passage], llm: GatewayLlm) -> None:
        super().__init__(rag, passages, llm)
        self.procedures_ref = procedures_ref

    async def search(self, request: ProcedureSearchRequest) -> ProcedureSearchResult:
        return await super().search(request)

    def _hit(self, passage: Passage, rank: int) -> ProcedureHit:
        document, section = passage.document, passage.section
        return ProcedureHit(
            procedure_name=document.name,
            file_name=document.file_name,
            source_sha256=document.source_sha256,
            annual_review_date=document.annual_review_date,
            monthly_revision_date=document.monthly_revision_date,
            section_index=section.index,
            section_title=section.title,
            part=section.part,
            page_start=section.page_start,
            page_end=section.page_end,
            text=section.text,
            rank=rank,
        )

    def _result(self, *, blocked: bool, hits: tuple[ProcedureHit, ...]) -> ProcedureSearchResult:
        return ProcedureSearchResult(procedures_ref=self.procedures_ref, blocked=blocked, hits=hits)


async def open_procedure_search(procedures_ref: str, stack: AsyncExitStack, **store: Any) -> LightRagProcedureSearch:
    """``procedure.search`` over the snapshot's store, opened on ``stack`` after its checks. ``store`` is what
    ``open_snapshot_search`` needs: ``artifacts``, ``db``, ``url``, ``embedder`` and ``client``."""
    return await open_snapshot_search(
        StoreKind.PROCEDURES,
        procedures_ref,
        stack,
        read_passages=corpus_passages,
        search=LightRagProcedureSearch,
        **store,
    )
