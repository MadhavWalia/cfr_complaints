"""CHC passages and search (LDR-0050): the procedures' matcher and search, naming article, section and
URL. Every article here is invented."""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from cfr_v2.artifacts import InMemoryArtifactStore
from cfr_v2.chc.search import ChcPassage, article_id, article_passages, chc_passages
from cfr_v2.chc.snapshot import FolderArticles, build_chc_snapshot
from cfr_v2.chc.store_search import LightRagChcSearch
from cfr_v2.contracts import ChcArticle, ChcSearchRequest, ChcSection
from cfr_v2.llm import FakeModelClient
from cfr_v2.redaction.fakes import RegexMasker
from cfr_v2.stores.engine import GatewayLlm
from cfr_v2.stores.sections import Match, SectionMatcher

pytest.importorskip("lightrag")


def _article(key, title, *sections, url=True):
    return ChcArticle(
        key=key,
        url=key if url else None,
        path=f"Fees/{title}.json",
        title=title,
        category="Fees",
        source_sha256=hashlib.sha256(key.encode()).hexdigest(),
        reader_version="chc-articles-1",
        redaction_version="test",
        sections=tuple(ChcSection(index=i, title=t, part=p, text=x) for i, (t, p, x) in enumerate(sections)),
    )


LATE = _article(
    "https://help.example.com/late", "Late fees", ("When", 1, "Waive once a year."), ("How", 1, "Open the fee screen.")
)
ANNUAL = _article("Cards/annual.json", "Annual fees", ("When", 1, "Waive on retention calls."), url=False)
PASSAGES = article_passages([LATE, ANNUAL])


def test_a_passage_names_its_article_and_section_and_its_ids_are_stable():
    first = PASSAGES[0]
    assert first.text == "Article: Late fees\nSection: When\n\nWaive once a year."
    assert (
        first.document_id == article_id(LATE.key)
        and first.document_id.startswith("a-")
        and len(first.document_id) == 18
    )
    assert first.document_name == LATE.key and PASSAGES[2].document_name == "Cards/annual.json"
    assert len({p.key for p in PASSAGES}) == 3 and first.key == f"{first.document_id}-0000-1"


def test_chunks_match_back_to_sections_by_text_or_inside_their_article():
    matcher = SectionMatcher(PASSAGES)
    assert matcher.match({"content": PASSAGES[1].text, "file_path": LATE.key}) is PASSAGES[1]
    cut = {"content": "Open the fee", "chunk_id": f"{article_id(LATE.key)}-chunk-001", "file_path": "x"}
    assert matcher.match(cut) is PASSAGES[1]
    by_name = {"content": "retention calls", "chunk_id": "other", "file_path": "Cards/annual.json"}
    assert matcher.match(by_name) is PASSAGES[2]
    assert matcher.match({"content": "elsewhere", "file_path": "nowhere"}) is None
    assert dict(matcher.counts) == {Match.EXACT: 1, Match.CONTAINED: 2, Match.UNKNOWN_PROCEDURE: 1}


def test_a_snapshots_passages_are_its_articles_sections(tmp_path):
    folder = tmp_path / "articles" / "Fees"
    folder.mkdir(parents=True)
    (folder / "late.json").write_text(json.dumps({"title": "Late fees", "url": "https://help.example.com/late",
        "sections": [{"section_title": "When", "blocks": [{"type": "text", "text": "Waive once a year."}]}]}))  # fmt: skip
    store = InMemoryArtifactStore()
    result = build_chc_snapshot(FolderArticles(tmp_path / "articles"), store=store, masker=RegexMasker())
    passages = chc_passages(store, result.ref)
    assert [p.text for p in passages] == ["Article: Late fees\nSection: When\n\nWaive once a year."]
    assert isinstance(passages[0], ChcPassage) and passages[0].document_name == "https://help.example.com/late"


class FakeRag:
    def __init__(self, chunks):
        self.chunks = chunks

    async def aquery_data(self, query, param):
        return {"data": {"chunks": self.chunks}}


def test_a_search_cites_article_section_and_url_at_most_so_many_per_article(spans):
    chunks = [
        {"content": PASSAGES[0].text, "file_path": LATE.key},
        {"content": "Waive once", "chunk_id": f"{article_id(LATE.key)}-chunk-000"},  # the same section, cut
        {"content": "unmatched", "file_path": "nowhere"},
        {"content": PASSAGES[1].text, "file_path": LATE.key},
        {"content": PASSAGES[2].text, "file_path": ANNUAL.key},
    ]
    llm = GatewayLlm(FakeModelClient(responder=lambda _: "{}"))
    search = LightRagChcSearch(FakeRag(chunks), "sha256:" + "a" * 64, PASSAGES, llm)
    found = asyncio.run(search.search(ChcSearchRequest(query="late fee", redacted=True, max_per_document=1)))
    assert found.chc_ref == "sha256:" + "a" * 64 and not found.blocked
    assert [(h.article_title, h.section_title, h.url, h.rank) for h in found.hits] == [
        ("Late fees", "When", LATE.key, 1),
        ("Annual fees", "When", None, 5),
    ]
    assert found.hits[0].text == "Waive once a year." and found.hits[1].article_key == "Cards/annual.json"
    (searched,) = [dict(s.attributes) for s in spans.get_finished_spans() if s.name == "stores.search"]
    assert searched == {"cfr.kind": "procedures", "cfr.store": "none", "cfr.hits": 2, "cfr.outcome": "ok"}  # unopened
    with pytest.raises(Exception, match="redacted"):
        asyncio.run(search.search(ChcSearchRequest(query="late fee", redacted=False)))
