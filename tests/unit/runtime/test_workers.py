"""The code version a worker reports (LDR-0054)."""

from __future__ import annotations

import re

from cfr_v2.runtime import workers


def test_the_code_version_is_the_setting_when_given(monkeypatch):
    workers.code_version.cache_clear()
    monkeypatch.setenv("CFR_CODE_VERSION", "v" * 60)
    try:
        assert workers.code_version() == "v" * 40
    finally:
        workers.code_version.cache_clear()


def test_the_code_version_is_the_checkouts_commit_otherwise(monkeypatch):
    workers.code_version.cache_clear()
    monkeypatch.delenv("CFR_CODE_VERSION", raising=False)
    try:
        assert re.fullmatch(r"[0-9a-f]{12}\+?", workers.code_version() or "")
    finally:
        workers.code_version.cache_clear()


def test_without_git_there_is_no_version(monkeypatch):
    workers.code_version.cache_clear()
    monkeypatch.delenv("CFR_CODE_VERSION", raising=False)

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(workers.subprocess, "run", missing)
    try:
        assert workers.code_version() is None
    finally:
        workers.code_version.cache_clear()
