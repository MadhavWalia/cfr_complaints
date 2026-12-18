from __future__ import annotations

from typing import Any

import pytest

from cfr_v2.artifacts import ArtifactAccessDeniedError, ArtifactNotFoundError, ArtifactTooLargeError, object_key
from cfr_v2.contracts import AuthorizationContext, Classification, sha256_hex

INTERNAL, RESTRICTED = Classification.INTERNAL, Classification.RESTRICTED
READER = AuthorizationContext(principal="worker", purpose="contract")
BOTH = AuthorizationContext(
    principal="intake", purpose="contract", allowed_classifications=frozenset({"INTERNAL", "RESTRICTED"})
)
MISSING = "sha256:" + "0" * 64


def _put(store: Any, data: bytes, classification: Classification = INTERNAL, media_type: str = "text/plain"):
    return store.put(data, media_type=media_type, classification=classification)


class ArtifactStoreContract:
    """Give ``implementation``, a store, as a fixture, and ``small``, one that takes at most 4 bytes."""

    def test_an_artifact_is_named_by_its_content(self, implementation):
        stored = _put(implementation, b"hello")
        digest = sha256_hex(b"hello")
        assert stored.metadata.ref == f"sha256:{digest}" and stored.key == object_key(digest)
        assert (stored.metadata.media_type, stored.metadata.classification) == ("text/plain", INTERNAL)
        assert stored.metadata.size_bytes == 5
        assert implementation.get(stored.metadata.ref, classification=INTERNAL, authorization=READER) == b"hello"

    def test_storing_the_same_content_again_changes_nothing(self, implementation):
        assert _put(implementation, b"again") == _put(implementation, b"again")

    def test_empty_content_is_content(self, implementation):
        ref = _put(implementation, b"").metadata.ref
        assert implementation.get(ref, classification=INTERNAL, authorization=READER) == b""

    def test_each_classification_is_kept_apart(self, implementation):
        secret, shared = _put(implementation, b"secret", RESTRICTED), _put(implementation, b"shared")
        assert secret.bucket != shared.bucket
        assert implementation.get(secret.metadata.ref, classification=RESTRICTED, authorization=BOTH) == b"secret"
        with pytest.raises(ArtifactNotFoundError):  # asking for it as INTERNAL doesn't find it
            implementation.get(secret.metadata.ref, classification=INTERNAL, authorization=BOTH)

    def test_a_reader_without_permission_is_refused_before_anything_is_looked_up(self, implementation):
        secret = _put(implementation, b"secret", RESTRICTED).metadata.ref
        for ref in (secret, MISSING):  # the same answer, so it doesn't say which exist
            with pytest.raises(ArtifactAccessDeniedError):
                implementation.get(ref, classification=RESTRICTED, authorization=READER)

    def test_what_isnt_there_is_not_found(self, implementation):
        with pytest.raises(ArtifactNotFoundError):
            implementation.get(MISSING, classification=INTERNAL, authorization=READER)

    def test_a_malformed_ref_is_an_error_of_its_own(self, implementation):
        for ref in ("../etc/passwd", "sha256:short", "md5:" + "0" * 64):
            with pytest.raises(ValueError, match="not an artifact ref"):
                implementation.get(ref, classification=INTERNAL, authorization=READER)

    def test_content_over_the_limit_is_refused(self, small):
        _put(small, b"1234")
        with pytest.raises(ArtifactTooLargeError):
            _put(small, b"12345")
