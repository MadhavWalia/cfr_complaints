"""The in-memory stores do what the S3 store does. The same contract runs on RustFS in ``tests/db``."""

from __future__ import annotations

import boto3
import pytest
from moto import mock_aws

from cfr_v2.artifacts import InMemoryArtifactStore, OverlayArtifactStore, S3ArtifactStore, S3Credentials, S3Settings
from cfr_v2.artifacts.s3 import ReconnectingClient
from cfr_v2.contracts import Classification
from tests.contracts.artifact_store import INTERNAL, READER, ArtifactStoreContract

SETTINGS = S3Settings(
    endpoint_url=None,
    region_name="us-east-1",
    credentials=S3Credentials("test", "test"),
    restricted_credentials=None,
    ca_bundle=None,
    bucket="cfr-v2-test-artifacts",
    restricted_bucket="cfr-v2-test-artifacts-restricted",
)


class TestS3(ArtifactStoreContract):
    @pytest.fixture
    def implementation(self):
        with mock_aws():
            clients = {
                c: ReconnectingClient(lambda: boto3.client("s3", region_name="us-east-1")) for c in Classification
            }
            store = S3ArtifactStore(SETTINGS, clients=clients)
            store.ensure_buckets()
            yield store

    @pytest.fixture
    def small(self, implementation):
        return S3ArtifactStore(SETTINGS, clients=implementation._clients, max_bytes=4)


class TestInMemory(ArtifactStoreContract):
    @pytest.fixture
    def implementation(self):
        return InMemoryArtifactStore()

    @pytest.fixture
    def small(self):
        return InMemoryArtifactStore(max_bytes=4)


class TestOverlay(ArtifactStoreContract):
    @pytest.fixture
    def implementation(self):
        return OverlayArtifactStore(InMemoryArtifactStore())

    @pytest.fixture
    def small(self):
        return OverlayArtifactStore(InMemoryArtifactStore(max_bytes=4))

    def test_it_reads_the_base_and_never_writes_to_it(self):
        base = InMemoryArtifactStore()
        theirs = base.put(b"theirs", media_type="text/plain", classification=INTERNAL).metadata.ref
        overlay = OverlayArtifactStore(base)
        mine = overlay.put(b"mine", media_type="text/plain", classification=INTERNAL).metadata.ref
        for ref, body in ((theirs, b"theirs"), (mine, b"mine")):
            assert overlay.get(ref, classification=INTERNAL, authorization=READER) == body
        assert len(base.objects) == 1
