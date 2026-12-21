"""Every port (a ``Protocol`` in the source) has a contract its implementations are tested against, or a
reason not to. The stand-ins that tests write for themselves at least take the calls the real one takes."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from cfr_v2.evaluation.source import Reader
from cfr_v2.procedures.store_search import LightRagProcedureSearch
from tests.unit.evaluation.fakes import FakeReader

ROOT = Path(__file__).resolve().parents[2]

CONTRACTS = {
    "ArtifactStore": "tests/contracts/artifact_store.py",
    "CaseSource": "tests/contracts/intake.py",
    "EmbeddingClient": "tests/contracts/model_clients.py",
    "EvidenceAdapter": "tests/unit/retrieval/contract.py",
    "Masker": "tests/contracts/masker.py",
    "ModelClient": "tests/contracts/model_clients.py",
}
WITHOUT = {
    "Coverer": "one implementation, which the worker's tests run with a fake model",
    "GoldSpec": "one per prompt, each tested itself; nothing stands in for one",
    "Passage": "a shape of data, not behaviour",
    "ProcedureSearch": "one implementation; the tests' stand-ins are checked below",
    "ProcedureSource": "no stand-in: tests read real files",
    "Stage": "one per pipeline stage, each tested itself; nothing stands in for one",
    "StoredRun": "a shape of data, not behaviour",
}


def ports() -> set[str]:
    return {
        node.name
        for path in (ROOT / "src").rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef) and any("Protocol" in ast.dump(base) for base in node.bases)
    }


def test_every_port_has_a_contract_or_a_reason():
    assert ports() == CONTRACTS.keys() | WITHOUT.keys()
    for port, module in CONTRACTS.items():
        assert f"class {port.removeprefix('Evidence')}Contract" in (ROOT / module).read_text(encoding="utf-8"), port


def _calls(cls: type) -> dict[str, list[str]]:
    return {
        name: [p for p in inspect.signature(member).parameters if p != "self"]
        for name, member in inspect.getmembers(cls, inspect.isfunction)
        if not name.startswith("_")
    }


def _stand_ins() -> list[tuple[type, type]]:
    from tests.unit.routing import test_keywords, test_router

    return [
        (FakeReader, Reader),
        (test_router.Search, LightRagProcedureSearch),
        (test_keywords.Search, LightRagProcedureSearch),
    ]


@pytest.mark.parametrize(("fake", "real"), _stand_ins(), ids=lambda c: f"{c.__module__.split('.')[-1]}.{c.__name__}")
def test_a_stand_in_takes_the_calls_the_real_one_takes(fake, real):
    ours, theirs = _calls(fake), _calls(real)
    assert ours and {name: theirs.get(name) for name in ours} == ours
