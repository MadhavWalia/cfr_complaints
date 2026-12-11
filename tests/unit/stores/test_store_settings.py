"""The stores' settings and names (LDR-0049): no database needed."""

from __future__ import annotations

import pytest

from cfr_v2.stores import (
    DEFAULT_STORES_URL,
    StoresDatabaseError,
    check_name,
    lightrag_environment,
    procedures_store_name,
    stores_url,
)
from cfr_v2.stores import settings as store_settings


def test_lightrag_reads_its_connection_from_the_stores_url_with_half_precision_hnsw():
    env = lightrag_environment("postgresql://us%40er:p%3Ass@db.local:6543/cfr_stores")
    assert env == {
        "POSTGRES_HOST": "db.local",
        "POSTGRES_PORT": "6543",
        "POSTGRES_USER": "us@er",
        "POSTGRES_PASSWORD": "p:ss",
        "POSTGRES_DATABASE": "cfr_stores",
        "POSTGRES_VECTOR_INDEX_TYPE": "HNSW_HALFVEC",  # 3072 dimensions pass plain HNSW's 2000
        "POSTGRES_SERVER_SETTINGS": "search_path=public",
    }
    assert lightrag_environment("postgresql://cfr@localhost/s")["POSTGRES_PORT"] == "5432"
    with pytest.raises(ValueError, match="names no database"):
        lightrag_environment("postgresql://cfr@localhost:5432/")


def test_the_url_comes_from_the_environment_else_the_local_docker_database():
    assert stores_url({}) == DEFAULT_STORES_URL == "postgresql://cfr:cfr@localhost:5432/cfr_stores"
    assert stores_url({"CFR_STORES_DATABASE_URL": "postgresql://x/y"}) == "postgresql://x/y"


def test_one_stores_database_per_process(monkeypatch):
    monkeypatch.setattr(store_settings, "_exported", None)
    environ: dict[str, str] = {}
    store_settings.export_lightrag_environment("postgresql://cfr@h:5432/a", environ)
    store_settings.export_lightrag_environment("postgresql://cfr@h:5432/a", environ)  # the same again: fine
    assert environ["POSTGRES_DATABASE"] == "a"
    with pytest.raises(StoresDatabaseError):
        store_settings.export_lightrag_environment("postgresql://cfr@h:5432/b", environ)
    assert environ["POSTGRES_DATABASE"] == "a"


def test_store_names():
    assert procedures_store_name("sha256:9fa877e8" + "0" * 56) == "cfr_procedures_9fa877e80000"
    for bad in ("sha256:../../x", "sha256:ABC", "sha256:12ab"):
        with pytest.raises(ValueError, match="not a snapshot ref"):
            procedures_store_name(bad)
    assert check_name("chc_1") == "chc_1"
    for bad in ("1chc", "Chc", "chc-1", "", "a" * 64, "chc;drop"):
        with pytest.raises(ValueError, match="not a store name"):
            check_name(bad)
