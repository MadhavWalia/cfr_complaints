"""Reading a cfr folder store and bundling it a document per procedure (LDR-0049): no database."""

from __future__ import annotations

import asyncio
import json

import pytest

from cfr_v2.llm import FakeEmbeddingClient, FakeModelClient
from cfr_v2.procedures.search import passage_id, procedure_id
from cfr_v2.procedures.sections import SECTION_SEPARATOR, Match, SectionMatcher
from cfr_v2.stores.bundle import NotAPassageStoreError, bundle_passages
from cfr_v2.stores.folder import read_folder
from cfr_v2.stores.importer import ImportRefusedError, read_procedure_folder
from tests.unit.procedures.test_lightrag import REF, _extraction, _passages


@pytest.fixture
def folder_store(tmp_path):
    """A real folder store, built by cfr's build with fake models: three sections of two procedures."""
    pytest.importorskip("lightrag")
    from cfr_v2.procedures.lightrag_engine import build_lightrag

    built = asyncio.run(
        build_lightrag(
            tmp_path,
            _passages(),
            FakeEmbeddingClient(),
            FakeModelClient(responder=_extraction),
            concurrency=2,
            procedures_ref=REF,
        )
    )
    assert (built.processed, built.failed) == (3, 0)
    return tmp_path


def test_a_folder_store_is_bundled_a_document_per_procedure_a_chunk_per_section(folder_store):
    passages = _passages()
    source, marker = read_procedure_folder(folder_store)
    assert marker["procedures_ref"] == REF
    assert source.bundled == (3, 2)  # three sections, two procedures
    by_procedure = {procedure_id(p.document.source_sha256): p.document.name for p in passages}
    assert set(source.kv["doc_status"]) == set(by_procedure)
    for doc_id, name in by_procedure.items():
        status = source.kv["doc_status"][doc_id]
        assert status["file_path"] == name and status["status"] == "processed"
        assert all(c.startswith(f"{doc_id}-chunk-") for c in status["chunks_list"])
        assert source.kv["full_docs"][doc_id]["file_path"] == name
    collections = source.kv["full_docs"][procedure_id(passages[0].document.source_sha256)]["content"]
    assert collections.split(SECTION_SEPARATOR) == [passages[0].text, passages[1].text]  # sections, in order

    # every chunk is one section, and the graph and vectors cite the new ids and names only
    matcher = SectionMatcher(passages)
    for key, chunk in source.kv["text_chunks"].items():
        assert matcher.match({"chunk_id": key, "content": chunk["content"], "file_path": chunk["file_path"]})
    assert dict(matcher.counts) == {Match.EXACT: 3}
    old_ids = {passage_id(p) for p in passages}
    cited = json.dumps([source.nodes, source.edges, [v.records for v in source.vectors.values()]])
    assert not any(old in cited for old in old_ids)
    assert {r["__id__"] for r in source.vectors["chunks"].records} == set(source.kv["text_chunks"])


def test_only_a_completed_cfr_passage_store_is_imported(folder_store, tmp_path_factory):
    marker_file = folder_store / "cfr_store.json"
    marker = json.loads(marker_file.read_text())
    marker_file.write_text(json.dumps({**marker, "state": "appending"}))
    with pytest.raises(ImportRefusedError, match="part-way through an append"):
        read_procedure_folder(folder_store)
    marker_file.unlink()
    with pytest.raises(ImportRefusedError, match="no cfr_store.json"):
        read_procedure_folder(folder_store)

    source = read_folder(folder_store)
    first = next(iter(source.kv["doc_status"]))
    source.kv["doc_status"]["doc-not-a-passage"] = source.kv["doc_status"].pop(first)
    with pytest.raises(NotAPassageStoreError):
        bundle_passages(source)
