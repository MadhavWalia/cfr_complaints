"""From a search hit to its procedure section (LDR-0049 decision 7): by passage id, exact text, or
containment within the chunk's procedure."""

from __future__ import annotations

import hashlib

from cfr_v2.contracts import ExtractionQuality, ProcedureDocument, ProcedureSection
from cfr_v2.procedures.search import Passage, passage_id, procedure_id
from cfr_v2.procedures.sections import Match, SectionMatcher


def _document(name: str, sections: list[tuple[str, str]]) -> ProcedureDocument:
    return ProcedureDocument(
        file_name=f"{name}.pdf",
        source_sha256=hashlib.sha256(name.encode()).hexdigest(),
        name=name,
        procedure_key=name,
        extractor_version="e",
        redaction_version="r",
        quality=ExtractionQuality(pages=9, method="contents"),
        sections=tuple(
            ProcedureSection(index=i, title=t, page_start=i + 3, page_end=i + 4, text=x)
            for i, (t, x) in enumerate(sections)
        ),
    )


FEES = _document("Fees", [("Late fees", "A late fee is charged after the due date."), ("Waivers", "WAIVER " * 40)])
AUTH = _document("Auth", [("Declines", "Why a card was declined.")])
PASSAGES = [Passage(d, s) for d in (FEES, AUTH) for s in d.sections]
LATE, WAIVER, DECLINES = PASSAGES


def test_a_folder_stores_passage_id_names_its_section():
    matcher = SectionMatcher(PASSAGES)
    assert matcher.match({"file_path": passage_id(DECLINES), "content": "anything"}) is DECLINES
    assert matcher.counts[Match.PASSAGE_ID] == 1


def test_a_chunk_that_is_a_whole_section_matches_its_text_exactly():
    matcher = SectionMatcher(PASSAGES)
    chunk = {
        "file_path": "Fees",
        "chunk_id": f"{procedure_id(FEES.source_sha256)}-chunk-000",
        "content": f"  {LATE.text}\n",
    }
    assert matcher.match(chunk) is LATE
    assert matcher.counts[Match.EXACT] == 1


def test_part_of_a_cut_section_is_found_inside_its_own_procedure():
    matcher = SectionMatcher(PASSAGES)
    half = WAIVER.text[len(WAIVER.text) // 2 :]
    by_chunk_id = {"file_path": "renamed", "chunk_id": f"{procedure_id(FEES.source_sha256)}-chunk-001", "content": half}
    assert matcher.match(by_chunk_id) is WAIVER
    by_name = {"file_path": "Fees", "chunk_id": "chunk-a1b2", "content": half}  # no procedure in the id
    assert matcher.match(by_name) is WAIVER
    assert matcher.counts[Match.CONTAINED] == 2


def test_containment_never_crosses_procedures_and_unknown_text_matches_nothing():
    matcher = SectionMatcher(PASSAGES)
    other = {
        "file_path": "Auth",
        "chunk_id": f"{procedure_id(AUTH.source_sha256)}-chunk-000",
        "content": "WAIVER WAIVER",
    }
    assert matcher.match(other) is None
    assert matcher.match({"file_path": "Fees", "content": "text from another snapshot"}) is None
    assert matcher.match({"file_path": "Fees", "content": "   "}) is None
    assert matcher.counts[Match.NONE] == 3


def test_both_sides_are_cleaned_as_lightrag_cleans_what_it_stores():
    """LightRAG trims, unescapes HTML entities and drops control characters before storing a chunk."""
    odd = _document("Odd", [("Bell", "Ring\x07 the bell &amp; wait.\x0c")])
    (passage,) = [Passage(odd, s) for s in odd.sections]
    matcher = SectionMatcher([passage])
    stored = "Procedure: Odd\nSection: Bell\n\nRing the bell & wait."
    assert matcher.match({"file_path": "Odd", "content": stored}) is passage
    assert matcher.counts[Match.EXACT] == 1
