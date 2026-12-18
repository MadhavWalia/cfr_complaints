"""The artifact store contract on RustFS, the local stand-in for the real object store (LDR-0009)."""

from __future__ import annotations

import pytest

from cfr_v2.artifacts import S3ArtifactStore
from tests.contracts.artifact_store import ArtifactStoreContract

pytestmark = pytest.mark.db


class TestRustFS(ArtifactStoreContract):
    @pytest.fixture
    def implementation(self, store):
        return store

    @pytest.fixture
    def small(self, store):
        return S3ArtifactStore(store.settings, max_bytes=4)
