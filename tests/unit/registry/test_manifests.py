from __future__ import annotations

from pathlib import Path

import pytest

from cfr_v2.contracts import ProgramRef, ReleaseManifest, StorePin
from cfr_v2.registry import (
    DEFAULT_REGISTRY_DIR,
    ManifestError,
    ReleaseRegistry,
    load_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BODY = """release_id: r1
programs:
  - {program_id: p1, version: "1", module: m:f}
skills: []
capabilities: []
"""


def _write(tmp_path: Path, text: str, name: str = "r1") -> Path:
    path = tmp_path / "releases" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_packaged_release_loads():
    manifest = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR).load("cfr-v2-phase-b")
    assert {p.program_id for p in manifest.programs} == {
        "c02.understanding",
        "c03.primary_selection",
        "c04.routing",
        "c05.planning",
    }


def test_build_from_plain_dicts_matches_build_from_models():
    a = ReleaseManifest.build(release_id="r", programs=[{"program_id": "p", "version": "1", "module": "m"}])
    b = ReleaseManifest.build(release_id="r", programs=(ProgramRef(program_id="p", version="1", module="m"),))
    assert a == b and a.checksum == b.checksum


def test_same_content_same_ref(tmp_path):
    first = load_manifest(_write(tmp_path, BODY))
    second = load_manifest(_write(tmp_path, BODY.replace("programs:", "# comment\nprograms:")))
    assert first.ref == second.ref


def test_declared_checksum_must_match(tmp_path):
    with pytest.raises(ManifestError, match="checksum"):
        load_manifest(_write(tmp_path, BODY + "checksum: " + "0" * 64 + "\n"))
    good = load_manifest(_write(tmp_path, BODY))
    assert load_manifest(_write(tmp_path, BODY + f"checksum: {good.checksum}\n")) == good


def test_skill_referencing_unknown_program_rejected(tmp_path):
    text = BODY.replace("skills: []", "skills:\n  - {vertical_id: V, skill_version: '1', program_id: missing}")
    with pytest.raises(ManifestError, match="unknown programs"):
        load_manifest(_write(tmp_path, text))


def test_release_id_must_match_file_name(tmp_path):
    _write(tmp_path, BODY, name="other")
    with pytest.raises(ManifestError, match="does not match"):
        ReleaseRegistry(tmp_path).load("other")


def test_unknown_release(tmp_path):
    with pytest.raises(ManifestError, match="no manifest"):
        ReleaseRegistry(tmp_path).load("nope")


def test_phase_c_release_names_the_c02_programs_and_its_evidence_taxonomy():
    manifest = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR).load("cfr-v2-phase-c")
    assert {"c02.pass1", "c02.pass2"} <= {p.program_id for p in manifest.programs}
    assert manifest.evidence_sources == "evidence-sources-1"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evidence_sources", "evidence-sources-1"),
        ("routing_verticals", "sha256:" + "a" * 64),
        ("procedure_snapshot", "sha256:" + "b" * 64),
        ("evidence_services", "evidence-services-1"),
        ("chc_snapshot", "sha256:" + "e" * 64),
        ("chc_store", {"name": "chc_1", "fingerprint": "sha256:" + "c" * 64}),
        ("amex_policies_store", {"name": "amex_policies_1", "fingerprint": "sha256:" + "d" * 64}),
    ],
)
def test_manifests_without_an_optional_pin_keep_their_checksum(field, value):
    """Manifests pinned before a field existed must still validate (their JSON has no key)."""
    from cfr_v2.contracts import canonical_hash

    manifest = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR).load("cfr-v2-phase-b")
    legacy = manifest.model_dump(
        mode="json",
        exclude={
            "checksum",
            "evidence_sources",
            "routing_verticals",
            "procedure_snapshot",
            "evidence_services",
            "chc_snapshot",
            "chc_store",
            "amex_policies_store",
        },
    )
    assert manifest.checksum == canonical_hash(legacy)
    pinned_before = {**legacy, "checksum": manifest.checksum}  # what an older version froze
    assert ReleaseManifest.model_validate(pinned_before) == manifest

    pinned = ReleaseManifest.build(**legacy, **{field: value})
    assert pinned.checksum != manifest.checksum  # the field counts once it is set


def test_manifests_pinned_with_the_retired_store_fields_still_load():
    """chc_snapshot and amex_policies_snapshot (C05 contracts, never set) were retired for chc_store and
    amex_policies_store (LDR-0049); chc_snapshot is back (LDR-0050). A manifest frozen with both as
    null loads, with its checksum; amex_policies_snapshot set is refused; one CHC pin at most."""
    manifest = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR).load("cfr-v2-phase-h")
    frozen = {**manifest.model_dump(mode="json"), "chc_snapshot": None, "amex_policies_snapshot": None}
    del frozen["chc_store"], frozen["amex_policies_store"]
    assert ReleaseManifest.model_validate(frozen) == manifest
    with pytest.raises(ValueError, match="retired: pin amex_policies_store instead"):
        ReleaseManifest.model_validate({**frozen, "amex_policies_snapshot": "sha256:" + "c" * 64})
    body = {k: v for k, v in manifest.model_dump(mode="json").items() if k != "checksum"}
    pinned = ReleaseManifest.build(**{**body, "chc_snapshot": "sha256:" + "c" * 64})
    assert pinned.chc_snapshot == "sha256:" + "c" * 64 and pinned.checksum != manifest.checksum
    with pytest.raises(ValueError, match="pin chc_snapshot or chc_store, not both"):
        ReleaseManifest.build(
            **{
                **body,
                "chc_snapshot": "sha256:" + "c" * 64,
                "chc_store": {"name": "chc_1", "fingerprint": "sha256:" + "c" * 64},
            }
        )
    for bad in ({"name": "Chc", "fingerprint": "sha256:" + "c" * 64}, {"name": "chc_1", "fingerprint": "c" * 64}):
        with pytest.raises(ValueError):
            StorePin.model_validate(bad)


def test_a_routing_pin_must_be_an_artifact_ref():
    with pytest.raises(ValueError):
        ReleaseManifest.build(release_id="r", routing_verticals="config/verticals/knowledge_document.txt")


def test_unknown_evidence_taxonomy_is_rejected(tmp_path):
    _write(tmp_path, BODY + "evidence_sources: evidence-sources-99\n")
    with pytest.raises(ManifestError, match="evidence-sources-99"):
        ReleaseRegistry(tmp_path).load("r1")


def test_phase_d_release_adds_the_c03_selector():
    manifest = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR).load("cfr-v2-phase-d")
    versions = {p.program_id: p.version for p in manifest.programs}
    assert versions["c03.primary_selection"] == "select-1" and versions["c02.pass2"] == "pass2-1"
    assert manifest.evidence_sources == "evidence-sources-1"


def test_phase_e_release_routes_with_a_pinned_document_and_snapshot():
    manifest = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR).load("cfr-v2-phase-e")
    versions = {p.program_id: p.version for p in manifest.programs}
    assert versions["c04.routing"] == "route-1"
    assert manifest.routing_verticals and manifest.procedure_snapshot


def test_phase_f_release_differs_from_phase_e_only_in_the_routing_version():
    from cfr_v2.runtime.stages import STAGES

    registry = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR)
    e, f = registry.load("cfr-v2-phase-e"), registry.load("cfr-v2-phase-f")
    routing = next(s for s in STAGES if s.logical_task_id == "c04.routing")
    assert {p.program_id: p.version for p in f.programs}["c04.routing"] == routing.program_version == "route-2"
    before, after = ({p.program_id: p for p in m.programs} for m in (e, f))
    assert before.keys() == after.keys()
    assert {k for k in after if after[k] != before[k]} == {"c04.routing"}
    assert (f.routing_verticals, f.procedure_snapshot, f.evidence_sources) == (
        e.routing_verticals,
        e.procedure_snapshot,
        e.evidence_sources,
    )


def test_phase_h_release_adds_c05_to_phase_g_with_the_new_snapshot():
    from cfr_v2.runtime.stages import STAGES

    registry = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR)
    g, h = registry.load("cfr-v2-phase-g"), registry.load("cfr-v2-phase-h")
    before, after = ({p.program_id: p for p in m.programs} for m in (g, h))
    assert {k for k in after if after.get(k) != before.get(k)} == {"c05.verification", "c05.planning"}
    assert (after["c05.verification"].version, after["c05.planning"].version) == ("verify-1", "plan-1")
    assert {s.logical_task_id for s in STAGES} >= set(after)
    assert h.evidence_services == "evidence-services-1" and g.evidence_services is None
    assert h.procedure_snapshot != g.procedure_snapshot and h.routing_verticals == g.routing_verticals


def test_phase_i_release_is_phase_h_with_chc_available():
    """LDR-0049: chc's store is in Postgres, so version 2 of the services marks it available; nothing
    else changes (chc is pinned by store once C07 searches it)."""
    from cfr_v2.intake.settings import IntakeSettings
    from cfr_v2.registry.evidence_services import load_services
    from cfr_v2.runtime.release_check import stage_mismatches

    registry = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR)
    h, i = registry.load("cfr-v2-phase-h"), registry.load("cfr-v2-phase-i")
    differ = {k for k in type(h).model_fields if k not in ("release_id", "checksum") and getattr(h, k) != getattr(i, k)}
    assert differ == {"evidence_services"} and i.evidence_services == "evidence-services-2"
    assert i.chc_store is None
    assert [m.stage for m in stage_mismatches(i)] == ["c05.verification", "c05.planning"]  # phase J: verify-2, plan-2
    one, two = (load_services(v, REPO_ROOT / DEFAULT_REGISTRY_DIR) for v in (h.evidence_services, i.evidence_services))
    changed = {s.service_id for s in two.services if s != one.get(s.service_id)}
    assert changed == {"documents.chc"} and two.available("documents.chc") and not one.available("documents.chc")
    assert IntakeSettings().release_id != "cfr-v2-phase-i"  # phase J followed


def test_phase_j_release_is_phase_i_with_verify_2_plan_2_and_services_3():
    """LDR-0052: the verifier drafts, then reviews, reading the services' catalogue; planning gives the
    case-level branch one conduct check and warns of unanswerable points; nothing else changes."""
    from cfr_v2.intake.settings import IntakeSettings
    from cfr_v2.runtime.release_check import stage_mismatches

    registry = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR)
    i, j = registry.load("cfr-v2-phase-i"), registry.load("cfr-v2-phase-j")
    differ = {k for k in type(i).model_fields if k not in ("release_id", "checksum") and getattr(i, k) != getattr(j, k)}
    assert differ == {"programs", "evidence_services"} and j.evidence_services == "evidence-services-3"
    before, after = ({p.program_id: p for p in m.programs} for m in (i, j))
    assert {k for k in after if after[k] != before[k]} == {"c05.verification", "c05.planning"}
    assert (after["c05.verification"].version, after["c05.planning"].version) == ("verify-2", "plan-2")
    assert IntakeSettings().release_id != "cfr-v2-phase-j"
    assert [str(m) for m in stage_mismatches(j)] == ["c05.planning: code runs plan-3, release pins plan-2"]


def test_phase_k_release_is_phase_j_with_retrieval_and_its_chc_snapshot():
    """C07 (LDR-0053): the plan's document searches run, over the CHC store its snapshot names."""
    from cfr_v2.runtime.release_check import has_retrieval, stage_mismatches
    from cfr_v2.stores import chc_store_name

    registry = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR)
    j, k = registry.load("cfr-v2-phase-j"), registry.load("cfr-v2-phase-k")
    differ = {f for f in type(j).model_fields if f not in ("release_id", "checksum") and getattr(j, f) != getattr(k, f)}
    assert differ == {"programs", "chc_snapshot"}
    assert k.programs[:-1] == j.programs and k.programs[-1].program_id == "c07.retrieval"
    assert chc_store_name(k.chc_snapshot) == "cfr_chc_4a086d6ad750"
    assert has_retrieval(k) and not has_retrieval(j)
    assert [m.stage for m in stage_mismatches(k)] == ["c05.planning"]  # plan-3 came with phase L


def test_phase_l_release_is_phase_k_with_coverage_and_plan_3():
    """C08 (LDR-0062): the evidence is judged after retrieval."""
    from cfr_v2.runtime.release_check import require_compatible

    registry = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR)
    k, l = registry.load("cfr-v2-phase-k"), registry.load("cfr-v2-phase-l")
    differ = {f for f in type(k).model_fields if f not in ("release_id", "checksum") and getattr(k, f) != getattr(l, f)}
    assert differ == {"programs"}
    before, after = ({p.program_id: p.version for p in m.programs} for m in (k, l))
    assert {p: v for p, v in after.items() if before.get(p) != v} == {
        "c05.planning": "plan-3",
        "c08.coverage": "cover-1",
    }
    require_compatible(l)  # its stages are this code's (C08's earlier version too), and every connected store is pinned


def test_phase_m_release_is_phase_l_with_the_second_search():
    """C08's second search (LDR-0064): only C08's version changes, and new cases are admitted under it."""
    from cfr_v2.coverage.again import VERSIONS
    from cfr_v2.intake.settings import IntakeSettings
    from cfr_v2.runtime.release_check import require_compatible
    from cfr_v2.runtime.stages import COVERAGE

    registry = ReleaseRegistry(REPO_ROOT / DEFAULT_REGISTRY_DIR)
    l, m = registry.load("cfr-v2-phase-l"), registry.load("cfr-v2-phase-m")
    differ = {f for f in type(l).model_fields if f not in ("release_id", "checksum") and getattr(l, f) != getattr(m, f)}
    assert differ == {"programs"}
    before, after = ({p.program_id: p.version for p in r.programs} for r in (l, m))
    assert {p: v for p, v in after.items() if before.get(p) != v} == {"c08.coverage": "cover-2"}
    require_compatible(m)
    assert COVERAGE.versions == VERSIONS  # the worker's stage and C08 agree on what runs
    assert IntakeSettings().release_id == "cfr-v2-phase-m"
