"""``python -m cfr_v2.gaps systems``: reads stored snapshots, writes the workbook, prints counts only."""

from __future__ import annotations

from pathlib import Path

import pytest
from openpyxl import load_workbook

from cfr_v2.artifacts import InMemoryArtifactStore
from cfr_v2.contracts import Classification, canonical_json
from cfr_v2.contracts.chc import ChcArticle, ChcSection, ChcSnapshot, ChcSnapshotEntry
from cfr_v2.contracts.procedures import (
    ExtractionQuality,
    ProcedureDocument,
    ProcedureSection,
    ProcedureSnapshot,
    ProcedureSnapshotEntry,
)
from cfr_v2.gaps.__main__ import main, read_known, read_not_systems
from cfr_v2.gaps.names import Known

H, REF = "a" * 64, "sha256:" + "b" * 64


def _put(store, contract) -> str:
    stored = store.put(canonical_json(contract), media_type="application/json", classification=Classification.INTERNAL)
    return stored.metadata.ref


def _procedure(name: str, text: str, sha: str) -> ProcedureDocument:
    return ProcedureDocument(
        file_name=f"{name}.pdf",
        source_sha256=sha * 64,
        name=name,
        procedure_key=name.lower(),
        extractor_version="x",
        redaction_version="r",
        quality=ExtractionQuality(pages=3, method="font"),
        sections=(ProcedureSection(index=0, title="Steps", page_start=2, page_end=3, text=text),),
    )


@pytest.fixture
def snapshots(monkeypatch, tmp_path):
    store = InMemoryArtifactStore()
    monkeypatch.setattr("cfr_v2.artifacts.S3ArtifactStore", lambda *_: store)
    monkeypatch.setattr("cfr_v2.artifacts.S3Settings.from_env", classmethod(lambda cls, *_: None))
    monkeypatch.chdir(tmp_path)
    entries = []
    for name, text, sha, status in (
        ("Holds", "Log in to Zephyr. Search for the hold in PAYLENS.", "1", "CURRENT"),
        ("Old Holds", "Log in to OLDONE.", "2", "SUPERSEDED"),
    ):
        ref = _put(store, _procedure(name, text, sha))
        entries.append(
            ProcedureSnapshotEntry(
                file_names=(f"{name}.pdf",), source_sha256=sha * 64, source_ref=REF, document_ref=ref, procedure_key=name, status=status
            )
        )  # fmt: skip
    procedures = _put(store, ProcedureSnapshot(source="folder", entries=tuple(entries)))
    article = ChcArticle(
        key="https://help.example.com/a",
        url="https://help.example.com/a",
        path="a.json",
        title="Payments",
        source_sha256=H,
        reader_version="r",
        redaction_version="r",
        sections=(ChcSection(index=0, title="=Where to look", text="Check the payment in Zephyr."),),
    )
    entry = ChcSnapshotEntry(
        key=article.key, path="a.json", source_sha256=H, source_ref=REF, article_ref=_put(store, article)
    )
    return procedures, _put(store, ChcSnapshot(source="folder", entries=(entry,)))


def _rows(path, sheet):
    rows = list(load_workbook(path)[sheet].iter_rows(values_only=True))
    return [dict(zip(rows[0], r, strict=True)) for r in rows[1:]]


def test_both_snapshots_are_read_and_only_counts_are_printed(snapshots, tmp_path, capsys):
    procedures, chc = snapshots
    (tmp_path / "known.csv").write_text("name,aliases,status\nZephyr,ZPH;Zeph,connected\n")
    out = tmp_path / "new" / "systems.xlsx"
    assert main(["systems", "--procedures", procedures, "--chc", chc, "--known", "known.csv", "--out", str(out)]) == 0
    (row,) = _rows(out, "systems")
    assert (row["Name"], row["Known already?"], row["How sure"]) == ("Zephyr", "connected", "Clear")
    assert (row["In procedures"], row["In CHC"], row["Mentions"]) == (1, 1, 2)
    assert row["Example 1"] == "Holds · Steps · pp. 2–3\nLog in to Zephyr"
    assert row["Example 2"].startswith("Payments · =Where to look · https://help.example.com/a")
    assert row["Is it a system? (Y/N)"] is None
    assert [r["Name"] for r in _rows(out, "seen once")] == ["PAYLENS"]  # kept, apart
    printed = "".join(capsys.readouterr())
    assert "1 chc, 1 procedures" in printed  # the superseded version isn't read
    assert not any(name in printed for name in ("Zephyr", "PAYLENS", "OLDONE", "Holds"))


def test_the_release_says_which_snapshots_to_read(snapshots, tmp_path, capsys):
    procedures, _ = snapshots
    (tmp_path / "registry/releases").mkdir(parents=True)
    (tmp_path / "registry/releases/r1.yaml").write_text(f"release_id: r1\nprocedure_snapshot: {procedures}\n")
    assert main(["systems", "--release", "r1"]) == 0
    printed = capsys.readouterr()
    assert "r1 pins no chc snapshot" in printed.err and "every name is shown as new" in printed.err
    read_me = dict(load_workbook(tmp_path / "var/gaps/systems.xlsx")["read me"].iter_rows(values_only=True))
    assert read_me["Release"] == "r1" and read_me["Snapshot: procedures"] == procedures


def test_mistakes_are_said_plainly(snapshots, tmp_path, capsys):
    assert main(["systems", "--release", "nope"]) == 1
    (tmp_path / "bad.csv").write_text("system\nZephyr\n")
    assert main(["systems", "--procedures", snapshots[0], "--known", "bad.csv"]) == 1
    assert main(["systems", "--chc", snapshots[0]]) == 1  # a procedure snapshot isn't a CHC one
    assert main(["systems", "--procedures", "sha256:" + "0" * 64]) == 1
    (tmp_path / "odd.csv").write_text("name,alias\nZephyr,Z\n")
    assert main(["systems", "--procedures", snapshots[0], "--known", "odd.csv"]) == 1
    err = capsys.readouterr().err
    assert (
        "not alias" in err
        and "isn't a snapshot of the kind" in err
        and "Holds" not in err
        and err.count("error: ") == 5
        and "no 'name' column" in err
        and "Traceback" not in err
    )
    with pytest.raises(SystemExit):
        main(["systems", "--release", "r", "--chc", REF])


def test_a_checked_workbook_is_never_written_over_unasked(snapshots, tmp_path, capsys):
    out = tmp_path / "s.xlsx"
    out.write_text("answers")
    command = ["systems", "--procedures", snapshots[0], "--out", str(out)]
    assert main(command) == 1 and out.read_text() == "answers"
    assert "--replace" in capsys.readouterr().err
    assert main([*command, "--replace"]) == 0 and _rows(out, "systems")


@pytest.mark.parametrize("trouble", ["down", "unset"])
def test_a_store_that_cant_be_read_is_one_line(trouble, snapshots, monkeypatch, capsys):
    from botocore.exceptions import EndpointConnectionError

    def down(*_, **__):
        raise EndpointConnectionError(endpoint_url="http://internal-host:9000")

    if trouble == "down":
        monkeypatch.setattr("cfr_v2.procedures.corpus_passages", down)
    else:
        monkeypatch.setattr("cfr_v2.artifacts.S3Settings.from_env", classmethod(lambda cls, *_: {}["S3_ACCESSKEY"]))
    assert main(["systems", "--procedures", snapshots[0]]) == 1
    err = capsys.readouterr().err
    assert ("EndpointConnectionError" if trouble == "down" else "S3_ACCESSKEY isn't set") in err
    assert "internal-host" not in err


def test_a_failed_save_leaves_the_old_workbook(tmp_path, monkeypatch):
    from openpyxl import Workbook

    from cfr_v2.gaps.names import find
    from cfr_v2.gaps.workbook import write

    def full_disk(_, path):
        Path(path).write_text("half")
        raise OSError("No space left")

    out = tmp_path / "s.xlsx"
    out.write_text("answers")
    monkeypatch.setattr(Workbook, "save", full_disk)
    with pytest.raises(OSError):
        write(out, find([]), [])
    assert out.read_text() == "answers" and list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("row", ["Zephyr,ZPH,Zeph,connected", "ORBIT,,ruled out", "Zephyr,Orbit,connected"])
def test_a_known_list_that_would_be_misread_is_refused(row, tmp_path):
    path = tmp_path / "known.csv"
    path.write_text(f"name,aliases,status\nOrbit,,connected\n{row}\n")
    with pytest.raises(ValueError, match="line 3") as refused:
        read_known(path)
    assert "Zephyr" not in str(refused.value)


def test_listed_terms_go_to_their_own_sheet(snapshots, tmp_path, capsys):
    (tmp_path / "not.csv").write_text("term,match,why\nZephyr,name,a wind\n")
    out = tmp_path / "s.xlsx"
    assert main(["systems", "--procedures", snapshots[0], "--not-systems", "not.csv", "--out", str(out)]) == 0
    assert "Zephyr" not in [r["Name"] for s in ("systems", "seen once") for r in _rows(out, s)]
    (row,) = [r for r in _rows(out, "left out") if r["Name"] == "Zephyr"]
    assert (row["Why it was left out"], row["Check this"]) == ("a wind", "Check this") and row["Example 1"]
    printed = "".join(capsys.readouterr())
    assert "left out: 1, 1 to check" in printed and "Zephyr" not in printed


@pytest.mark.parametrize(
    ("row", "said"),
    [
        ("Vault,,x", "match is"),
        ("Letter Vault,word,x", "several words"),
        ("ORBIT,word,x", "known systems"),
        ("cm,word,again", "earlier line"),
    ],
)
def test_a_list_of_other_terms_that_cant_be_right_is_refused(row, said, tmp_path):
    path = tmp_path / "not.csv"
    path.write_text(f"term,match,why\nCM,word,people\n{row}\n")
    with pytest.raises(ValueError, match="line 3") as refused:
        read_not_systems(path, [Known("Orbit")])
    assert said in str(refused.value) and "Vault" not in str(refused.value) and "ORBIT" not in str(refused.value)


def test_a_missing_quote_never_swallows_the_rest(tmp_path):
    path = tmp_path / "known.csv"
    for rows in ('Orbit,,"connected\nZephyr,,known\n', 'Orbit,,"connected\nZephyr,,"known"\n', 'Orbit,,"a\nb"\n'):
        path.write_text(f"name,aliases,status\n{rows}")
        with pytest.raises(ValueError, match="quote"):
            read_known(path)


def test_nothing_to_read_never_replaces_a_workbook(snapshots, tmp_path, capsys):
    (tmp_path / "registry/releases").mkdir(parents=True)
    (tmp_path / "registry/releases/r1.yaml").write_text("release_id: r1\n")
    out = tmp_path / "s.xlsx"
    out.write_text("answers")
    assert main(["systems", "--release", "r1", "--replace", "--out", str(out)]) == 1
    assert out.read_text() == "answers" and "no snapshot to read" in capsys.readouterr().err


def test_the_known_list_skips_blank_rows(tmp_path):
    path = tmp_path / "k.csv"
    path.write_text(" Name, aliases,status\nA1,,\n,,x\nB2, b ; ,ruled out\n", encoding="utf-8-sig")
    assert [(k.name, k.aliases, k.status) for k in read_known(path)] == [("A1", (), ""), ("B2", ("b",), "ruled out")]
