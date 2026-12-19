"""The repository is public: internal table names stay out of it (LDR-0059).

This knows the shape of a fully qualified name, not the names themselves. A bare table name gets past it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cfr_v2.registry.evidence_sources import INTERNAL_TABLE

ROOT = Path(__file__).resolve().parents[2]
# Ours: our own tables, and the made-up intake queries.
SQL = {"src/cfr_v2/state/migrations", "docker/postgres/init", "tests/unit/intake/sql"}


def _files() -> list[Path]:
    """Every file Git has or would add."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [p for p in sorted({ROOT / name for name in listed.stdout.split("\0") if name}) if p.is_file()]


def test_no_internal_table_is_named():
    # Where, never what: these logs are public too.
    named = [
        f"{path.relative_to(ROOT)}:{number}"
        for path in _files()
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
        if INTERNAL_TABLE.search(line)
    ]
    assert named == []


def test_queries_on_the_warehouse_are_kept_elsewhere():
    assert {str(p.parent.relative_to(ROOT)) for p in _files() if p.suffix == ".sql"} == SQL


@pytest.mark.parametrize("text", ["axp" + "-project.x", "project." + "dw.table", "`project`." + "dw.table"])
def test_the_pattern_finds_a_qualified_name(text):
    assert INTERNAL_TABLE.search(text)
