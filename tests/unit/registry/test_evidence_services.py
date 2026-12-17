"""Evidence services registry: the YAML, its loader, and the release pin."""

from __future__ import annotations

from pathlib import Path

import pytest

from cfr_v2.contracts import AnswerKind, ServiceKind, ServiceStatus
from cfr_v2.registry.evidence_services import EvidenceServiceError, load_services, main, path_for, versions
from cfr_v2.registry.manifests import DEFAULT_REGISTRY_DIR, ManifestError, ReleaseRegistry

REPO_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_DIR = REPO_ROOT / DEFAULT_REGISTRY_DIR


def test_version_1_lists_the_six_services_and_only_cfr_procedures_is_connected():
    registry = load_services("evidence-services-1", REGISTRY_DIR)
    assert [s.service_id for s in registry.services] == [
        "structured_data",
        "documents.cfr_procedures",
        "documents.chc",
        "documents.amex_policies",
        "historical_calls",
        "correspondence",
    ]
    assert [s.service_id for s in registry.services if s.status is ServiceStatus.AVAILABLE] == [
        "documents.cfr_procedures"
    ]
    assert {s.kind for s in registry.services} == set(ServiceKind)
    assert all(s.examples for s in registry.services)


def test_version_3_adds_the_catalogue_and_keeps_version_2s_services():
    """LDR-0052 §4.6: every service says which answers it gives, what it holds and what it doesn't."""
    two, three = load_services("evidence-services-2", REGISTRY_DIR), load_services("evidence-services-3", REGISTRY_DIR)
    unchanged = ("service_id", "version", "kind", "status", "description", "examples")
    assert [s.model_dump(include=set(unchanged)) for s in three.services] == [
        s.model_dump(include=set(unchanged)) for s in two.services
    ]
    assert all(s.answers and s.holds and s.does_not_hold for s in three.services)
    by_kind = {s.service_id: set(s.answers) for s in three.services}
    assert {i for i, a in by_kind.items() if a == {AnswerKind.RULE}} == {
        "documents.cfr_procedures",
        "documents.chc",
        "documents.amex_policies",
    }
    assert {i for i, a in by_kind.items() if a == {AnswerKind.FACT}} == {
        "structured_data",
        "historical_calls",
        "correspondence",
    }
    assert not any(s.answers for s in two.services)  # earlier versions: any answer kind


def test_unknown_version_and_mismatched_name_are_errors(tmp_path):
    with pytest.raises(EvidenceServiceError, match="no evidence services"):
        load_services("evidence-services-9", tmp_path)
    path = path_for("evidence-services-2", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(path_for("evidence-services-1", REGISTRY_DIR).read_text())
    with pytest.raises(EvidenceServiceError, match="does not match"):
        load_services("evidence-services-2", tmp_path)
    assert versions(tmp_path) == ["evidence-services-2"]


def test_check_command(monkeypatch, capsys):
    monkeypatch.chdir(REPO_ROOT)
    assert main(["check"]) == 0
    assert "evidence-services-1: 6 services" in capsys.readouterr().out
    assert main([]) == 2


def test_a_release_naming_an_unknown_registry_is_rejected(tmp_path):
    (tmp_path / "releases").mkdir()
    (tmp_path / "releases" / "r1.yaml").write_text("release_id: r1\nevidence_services: evidence-services-9\n")
    with pytest.raises(ManifestError, match="evidence-services-9"):
        ReleaseRegistry(tmp_path).load("r1")
