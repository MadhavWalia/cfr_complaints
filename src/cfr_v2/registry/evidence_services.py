"""Evidence services registry (P4, LDR-0047): ``registry/evidence_services/<version>.yaml``.

The release manifest pins a version (``evidence_services``); C05 plans against it. A
service's ``description`` and ``examples`` reach the verification model, so any change is a
new version, like the evidence source taxonomy.

    python -m cfr_v2.registry.evidence_services check
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from cfr_v2.contracts import EvidenceServiceRegistry

from .manifests import DEFAULT_REGISTRY_DIR

SUBDIR = "evidence_services"


class EvidenceServiceError(ValueError):
    pass


def path_for(version: str, directory: Path = DEFAULT_REGISTRY_DIR) -> Path:
    return directory / SUBDIR / f"{version}.yaml"


def versions(directory: Path = DEFAULT_REGISTRY_DIR) -> list[str]:
    return sorted(p.stem for p in (directory / SUBDIR).glob("*.yaml"))


def load_services(version: str, directory: Path = DEFAULT_REGISTRY_DIR) -> EvidenceServiceRegistry:
    path = path_for(version, directory)
    if not path.is_file():
        raise EvidenceServiceError(f"no evidence services registry {version!r} at {path}")
    try:
        registry = EvidenceServiceRegistry.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (ValidationError, yaml.YAMLError, OSError, UnicodeDecodeError) as exc:
        raise EvidenceServiceError(f"{path}: {exc}") from None
    if registry.version != version:
        raise EvidenceServiceError(f"{path}: version {registry.version!r} does not match the file name")
    return registry


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args != ["check"]:
        print("usage: python -m cfr_v2.registry.evidence_services check", file=sys.stderr)
        return 2
    for version in versions():
        registry = load_services(version)
        print(f"{version}: {len(registry.services)} services")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
