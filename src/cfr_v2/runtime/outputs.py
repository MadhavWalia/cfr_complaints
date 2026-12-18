"""A stored output as ``step_checkpoint`` keeps it, and its registration when its task commits."""

from __future__ import annotations

from typing import Any

from cfr_v2.artifacts import StoredArtifact, register
from cfr_v2.contracts import ArtifactMetadata, Classification
from cfr_v2.state import CaseStateRepository


def described(stored: StoredArtifact) -> dict[str, Any]:
    return {
        "ref": stored.metadata.ref,
        "bucket": stored.bucket,
        "key": stored.key,
        "media_type": stored.metadata.media_type,
        "classification": stored.metadata.classification.value,
        "size_bytes": stored.metadata.size_bytes,
    }


def register_described(repo: CaseStateRepository, stored: dict[str, Any]) -> str:
    """Registers the artifact in the caller's transaction; returns its ref."""
    meta = ArtifactMetadata(
        ref=stored["ref"],
        media_type=stored["media_type"],
        classification=Classification(stored["classification"]),
        size_bytes=stored["size_bytes"],
    )
    register(repo, StoredArtifact(meta, stored["bucket"], stored["key"]))
    return meta.ref
