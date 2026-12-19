"""The intake queries are kept outside the repository (LDR-0059): these tests read made-up ones."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from cfr_v2.intake import IntakeSettings, source

MADE_UP = Path(__file__).parent / "sql"
PRIVATE = Path(__file__).resolve().parents[3] / IntakeSettings.from_env().sql_dir  # where intake reads them
PRIVATE_SHA256 = dict(source.SQL_SHA256)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").strip().encode()).hexdigest()


@pytest.fixture(autouse=True)
def made_up_sql(monkeypatch) -> Path:
    monkeypatch.setattr(source, "DEFAULT_SQL_DIR", MADE_UP)
    monkeypatch.setattr(source, "SQL_SHA256", {name: sha256(MADE_UP / name) for name in PRIVATE_SHA256})
    return MADE_UP


@pytest.fixture(params=["made up", "private"])
def either_sql(request, made_up_sql, monkeypatch) -> Path:
    """The made-up queries, then the real ones on a machine that has them: as they are, so that an edit
    is tested before it is pinned."""
    if request.param == "made up":
        return made_up_sql
    _use_private(monkeypatch, {name: sha256(PRIVATE / name) for name in _private_files()})
    return PRIVATE


@pytest.fixture
def private_sql(made_up_sql, monkeypatch) -> Path:
    """The real queries with the pins intake checks them against."""
    _private_files()
    _use_private(monkeypatch, PRIVATE_SHA256)
    return PRIVATE


def _private_files() -> list[str]:
    if not PRIVATE.is_dir():
        pytest.skip("the real intake queries aren't on this machine")
    return list(PRIVATE_SHA256)


def _use_private(monkeypatch, pins: dict[str, str]) -> None:
    monkeypatch.setattr(source, "DEFAULT_SQL_DIR", PRIVATE)
    monkeypatch.setattr(source, "SQL_SHA256", pins)
