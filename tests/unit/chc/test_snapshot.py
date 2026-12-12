"""CHC snapshots (LDR-0050): stored as procedure snapshots are, keyed by URL, reused, added to. Every
article here is invented."""

from __future__ import annotations

import json

import pytest

from cfr_v2.artifacts import InMemoryArtifactStore
from cfr_v2.chc import __main__ as cli
from cfr_v2.chc.snapshot import FolderArticles, GivenArticles, build_chc_snapshot, load_article, load_chc_snapshot
from cfr_v2.contracts import Classification
from cfr_v2.intake.fakes import RegexMasker
from cfr_v2.intake.redaction import PII_TOKEN


def article(title, url, *texts):
    return {"title": title, "url": url, "sections": [
        {"section_title": f"Part {n}", "blocks": [{"type": "text", "text": t}]} for n, t in enumerate(texts, 1)
    ]}  # fmt: skip


def raw(data):
    return json.dumps(data).encode()


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "articles"
    for path, data in {
        "Fees/late.json": article("Late fees", "https://help.example.com/late", "Waive once a year."),
        "Fees/annual.json": article("Annual fees", "https://help.example.com/annual", "Mail help@example.com."),
        "Cards/copy.json": article("Late fees again", "https://help.example.com/late", "A copy."),
        "Cards/blank.json": {"title": "Nothing", "url": "https://help.example.com/blank", "sections": []},
        "Cards/broken.json": "{",
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(data if isinstance(data, str) else json.dumps(data))
    return root


class CountingMasker(RegexMasker):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def mask(self, text):
        self.calls += 1
        return super().mask(text)


def test_a_folder_becomes_a_snapshot_of_redacted_articles_keyed_by_url(folder):
    store = InMemoryArtifactStore()
    result = build_chc_snapshot(FolderArticles(folder), store=store, masker=RegexMasker())
    snapshot = load_chc_snapshot(store, result.ref)
    assert snapshot == result.snapshot and snapshot.kind == "chc" and snapshot.source == "folder:articles"
    assert [e.key for e in snapshot.entries] == ["https://help.example.com/annual", "https://help.example.com/late"]
    assert snapshot.repeated == ("Fees/late.json",)  # Cards/copy.json came first, in path order
    assert {(f.path, f.error) for f in snapshot.failures} == {
        ("Cards/blank.json", "NO_TEXT"),
        ("Cards/broken.json", "NOT_AN_ARTICLE"),
    }
    annual = load_article(store, snapshot.entries[0].article_ref)
    assert (
        annual.category == "Fees"
        and annual.sections[0].text == f"Mail {PII_TOKEN}."
        and annual.sections[0].pii_masked == 1
    )
    digest = snapshot.entries[0].source_ref.removeprefix("sha256:")
    assert (Classification.INTERNAL, digest) not in store.objects  # the original is RESTRICTED only
    assert b"help@example.com" in store.objects[(Classification.RESTRICTED, digest)]
    again = build_chc_snapshot(FolderArticles(folder), store=InMemoryArtifactStore(), masker=RegexMasker())
    assert again.ref == result.ref  # no timestamp: the same folder gives the same ref


def test_unchanged_files_arent_redacted_again_but_a_new_masker_reads_them_all(folder):
    store = InMemoryArtifactStore()
    first = build_chc_snapshot(FolderArticles(folder), store=store, masker=RegexMasker())
    (folder / "Fees" / "late.json").unlink()
    (folder / "Fees" / "new.json").write_text(json.dumps(article("New", "https://help.example.com/new", "Fresh.")))
    masker = CountingMasker()
    second = build_chc_snapshot(FolderArticles(folder), store=store, masker=masker, previous=first.snapshot)
    assert second.reused == 2 and masker.calls == 3  # only New: its title, its section's title and text
    assert [e.key for e in second.snapshot.entries] == [
        "https://help.example.com/annual", "https://help.example.com/late", "https://help.example.com/new",
    ]  # fmt: skip

    class Newer(CountingMasker):
        version = "regex-fake-2"

    newer = Newer()
    assert build_chc_snapshot(FolderArticles(folder), store=store, masker=newer, previous=first.snapshot).reused == 0
    assert newer.calls > 3


def test_adding_files_replaces_by_url_keeps_the_rest_and_leaves_out_by_url_or_path(folder):
    store = InMemoryArtifactStore()
    base = build_chc_snapshot(FolderArticles(folder), store=store, masker=RegexMasker())
    given = GivenArticles({
        "late.json": raw(article("Late fees", "https://help.example.com/late", "Waive twice a year.")),
        "extra.json": raw(article("Extra", "https://help.example.com/extra", "More.")),
        "annual.json": (folder / "Fees" / "annual.json").read_bytes(),
    })  # fmt: skip
    result = build_chc_snapshot(given, store=store, masker=RegexMasker(), base=base.snapshot)
    added = result.added
    assert (added.added, added.changed, added.already_in) == (
        ["https://help.example.com/extra"], ["https://help.example.com/late"], ["annual.json"],
    )  # fmt: skip
    assert result.snapshot.source == "folder:articles+added" and result.reused == 1
    late = load_article(store, next(e for e in result.snapshot.entries if e.key.endswith("/late")).article_ref)
    assert late.sections[0].text == "Waive twice a year." and late.path == "late.json"
    dropped = build_chc_snapshot(GivenArticles({}), store=store, masker=RegexMasker(), base=result.snapshot,
                                 leave_out=["extra.json", "https://help.example.com/annual"])  # fmt: skip
    assert [e.key for e in dropped.snapshot.entries] == ["https://help.example.com/late"]
    with pytest.raises(ValueError, match="nothing in the snapshot to leave out as: nowhere"):
        build_chc_snapshot(
            GivenArticles({}), store=store, masker=RegexMasker(), base=base.snapshot, leave_out=["nowhere"]
        )


def test_snapshot_add_and_show_on_the_command_line(folder, tmp_path, monkeypatch, capsys, spans):
    store = InMemoryArtifactStore()
    registered = []
    monkeypatch.setattr(cli, "_store", lambda: store)
    monkeypatch.setattr(cli, "_masker", lambda: RegexMasker())
    monkeypatch.setattr(cli, "_register", registered.extend)
    assert cli.main(["snapshot", str(folder)]) == 0  # saved, with two files left out
    printed = capsys.readouterr().out
    ref = printed.rsplit("snapshot: ", 1)[1].strip()
    assert "2 articles" in printed and "left out: Cards/blank.json: NO_TEXT" in printed and len(registered) == 5
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps(article("Extra", "https://help.example.com/extra", "More.")))
    assert cli.main(["add", ref, str(extra), "--leave-out", "Fees/annual.json"]) == 0
    printed = capsys.readouterr().out
    assert "added 1 · changed 0 · already in 0 · left out 1" in printed
    assert cli.main(["show", printed.rsplit("snapshot: ", 1)[1].strip()]) == 0
    assert "2 articles, 2 sections, 0 left out" in capsys.readouterr().out
    assert cli.main(["add", ref, str(tmp_path / "missing.json")]) == 2
    assert cli.main(["add", ref, str(extra), "--leave-out", "nowhere"]) == 2
    # LDR-0051: a trace per run, its counts and its redaction calls; nothing nested under it
    runs = {s.name: [] for s in spans.get_finished_spans()}
    for s in spans.get_finished_spans():
        runs[s.name].append(dict(s.attributes))
    (taken,) = runs["stores.snapshot"]
    assert taken == {
        "cfr.kind": "chc",
        "cfr.outcome": "ok",
        "cfr.snapshot": ref,
        "cfr.documents": 2,
        "cfr.reused": 0,
        "cfr.failed": 2,
        "cfr.redaction_calls": 6,  # two articles: title, a section's title and its text
    }
    added, refused = runs["stores.snapshot.add"]  # the missing file is refused before a run starts
    assert (added["cfr.outcome"], added["cfr.documents"], refused["cfr.outcome"]) == ("ok", 2, "refused")
    assert all(s.parent is None for s in spans.get_finished_spans() if s.name.startswith("stores.snapshot"))
