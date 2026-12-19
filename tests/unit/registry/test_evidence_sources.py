"""Evidence source taxonomy: registry YAML, lint, and the business workbook (proposals, changes)."""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

import pytest
import yaml
from openpyxl import load_workbook

from cfr_v2.contracts import EvidenceSourceTaxonomy
from cfr_v2.registry.evidence_sources import (
    DEFAULT_VERSION,
    EvidenceSourceError,
    import_workbook,
    lint,
    load_taxonomy,
    main,
    path_for,
    requests_path_for,
    to_workbook,
)

REPO_REGISTRY = Path(__file__).resolve().parents[3] / "registry"


@pytest.fixture
def registry(tmp_path):
    shutil.copytree(REPO_REGISTRY / "evidence_sources", tmp_path / "registry" / "evidence_sources")
    return tmp_path / "registry"


@pytest.fixture
def book(registry, tmp_path):
    path = tmp_path / "sources.xlsx"
    to_workbook(load_taxonomy(DEFAULT_VERSION, registry), path, registry)
    return path


def _append(book: Path, sheet: str, values: list) -> None:
    wb = load_workbook(book)
    wb[sheet].append(values)
    wb.save(book)


def test_every_version_in_the_repo_loads_and_passes_lint():
    assert main(["--registry", str(REPO_REGISTRY), "check"]) == 0
    taxonomy = load_taxonomy(DEFAULT_VERSION, REPO_REGISTRY)
    assert lint(taxonomy) == []
    assert {"transactions", "procedure", "other"} <= {t.id for t in taxonomy.active()}


def test_importing_a_workbook_never_changes_the_source_types(registry, book):
    before = path_for(DEFAULT_VERSION, registry).read_bytes()
    report = import_workbook(book, registry)
    assert (report.new_proposals, report.new_changes) == (0, 0)
    assert path_for(DEFAULT_VERSION, registry).read_bytes() == before


def test_a_workbook_that_still_lists_tables_is_refused(registry, book):
    """One exported before LDR-0059: its edits would be lost without a word."""
    wb = load_workbook(book)
    wb.create_sheet("backends")
    wb.save(book)
    with pytest.raises(EvidenceSourceError, match="older version"):
        import_workbook(book, registry)


@pytest.mark.parametrize("sheet", ["proposals", "changes"])
def test_a_row_that_names_an_internal_table_is_refused_without_repeating_it(registry, book, sheet):
    table = "axp" + "-example.sample.SECRET"
    row = {
        "proposals": ["new source type", "", f"Use {table}", "", "AB", "", ""],
        "changes": [dt.date(2026, 11, 3), "AB", f"Moved to {table}", ""],
    }[sheet]
    _append(book, sheet, row)
    with pytest.raises(EvidenceSourceError, match=f"{sheet} row 2") as refused:
        import_workbook(book, registry)
    assert "SECRET" not in str(refused.value)
    assert not requests_path_for(DEFAULT_VERSION, registry).exists()


def test_a_version_that_names_where_evidence_lives_is_refused(registry):
    path = path_for(DEFAULT_VERSION, registry)
    body = yaml.safe_load(path.read_text())
    body["source_types"][0]["backends"] = [{"system": "x", "status": "none"}]
    path.write_text(yaml.safe_dump(body))
    with pytest.raises(EvidenceSourceError, match="backends"):
        load_taxonomy(DEFAULT_VERSION, registry)


def test_edit_to_the_locked_source_types_sheet_is_refused(registry, book):
    wb = load_workbook(book)
    wb["source_types"].protection.sheet = False  # someone unlocks it
    wb["source_types"]["B2"] = "Changed wording"
    wb.save(book)
    with pytest.raises(EvidenceSourceError, match="proposals sheet"):
        import_workbook(book, registry)


def test_proposals_and_changes_are_logged_once_and_shown_on_export(registry, book, tmp_path):
    _append(
        book,
        "proposals",
        ["new source type", "", "Investigators check credit bureau reports", "", "AB", dt.date(2026, 11, 3), ""],
    )
    _append(book, "changes", [dt.date(2026, 11, 3), "AB", "Added fees owner", "Owner confirmed"])
    report = import_workbook(book, registry)
    assert (report.new_proposals, report.new_changes) == (1, 1)
    assert import_workbook(book, registry).new_proposals == 0  # importing again adds nothing

    log = yaml.safe_load(requests_path_for(DEFAULT_VERSION, registry).read_text())
    assert log["proposals"][0]["status"] == "open" and log["proposals"][0]["date"] == "2026-11-03"
    again = tmp_path / "again.xlsx"
    to_workbook(load_taxonomy(DEFAULT_VERSION, registry), again, registry)
    rows = list(load_workbook(again)["proposals"].iter_rows(min_row=2, values_only=True))
    assert rows[0][2] == "Investigators check credit bureau reports" and rows[0][6] == "open"


def test_proposal_needs_a_kind_and_text(registry, book):
    _append(book, "proposals", ["rename", "", "x", "", "AB", "", ""])
    with pytest.raises(EvidenceSourceError, match="kind"):
        import_workbook(book, registry)


def test_workbook_guards_against_entry_errors(book):
    wb = load_workbook(book)
    assert wb["source_types"].protection.sheet
    formulas = {v.formula1 for v in wb["proposals"].data_validations.dataValidation}
    assert any(f.startswith("=source_types!") for f in formulas)  # source_type is a dropdown of real ids
    assert any("retire" in f for f in formulas)


def test_lint_catches_unclear_text():
    taxonomy = EvidenceSourceTaxonomy.model_validate(
        {
            "version": "v",
            "source_types": [
                {"id": "a", "description": "short", "examples": ["was it charged?"]},
                {
                    "id": "b",
                    "description": "A long enough description here.",
                    "examples": ["Was it charged?", "no question mark"],
                },
                {"id": "c", "description": "A long enough description here."},
            ],
        }
    )
    problems = "\n".join(lint(taxonomy))
    assert "a: description" in problems
    assert "b: example also used by a" in problems
    assert "b: example should be a question" in problems
    assert "c: give 1-3 examples" in problems


def test_deprecation_needs_an_active_replacement():
    body = {
        "version": "v",
        "source_types": [
            {
                "id": "old",
                "description": "d",
                "deprecated": True,
                "replaced_by": "new",
            },
        ],
    }
    with pytest.raises(ValueError):
        EvidenceSourceTaxonomy.model_validate(body)
    body["source_types"].append({"id": "new", "description": "d"})
    assert [t.id for t in EvidenceSourceTaxonomy.model_validate(body).active()] == ["new"]
