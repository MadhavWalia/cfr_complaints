"""The offline masker and case source do what the enterprise ones do."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest

from cfr_v2.intake import BigQueryCaseSource
from cfr_v2.intake.fakes import RegexMasker
from cfr_v2.intake.source import RecordsCaseSource
from tests.contracts.intake import CaseSourceContract, MaskerContract

ROWS = ({"case_no": "C-1", "msg_tx2": "hi"}, {"case_no": "C-2", "msg_tx2": "hello"})


class TestRegexMasker(MaskerContract):
    @pytest.fixture
    def implementation(self):
        return RegexMasker()


@pytest.mark.skipif(importlib.util.find_spec("ee_utils") is None, reason="ee_utils is enterprise only")
class TestEEUtilsMasker(MaskerContract):
    @pytest.fixture
    def implementation(self):
        from cfr_v2.intake.redaction import EEUtilsMasker

        return EEUtilsMasker()


class TestRecords(CaseSourceContract):
    @pytest.fixture
    def implementation(self):
        return RecordsCaseSource(dict(r) for r in ROWS)


class TestBigQuery(CaseSourceContract):
    @pytest.fixture
    def implementation(self, monkeypatch):
        """BigQuery's client library isn't installable here: its three parameter classes are stood in for."""
        parameter = lambda *args, **kwargs: SimpleNamespace()
        cloud = ModuleType("google.cloud")
        cloud.bigquery = SimpleNamespace(QueryJobConfig=parameter, ScalarQueryParameter=parameter)
        monkeypatch.setitem(sys.modules, "google", ModuleType("google"))
        monkeypatch.setitem(sys.modules, "google.cloud", cloud)

        class Client:
            def query(self, sql, job_config):
                return SimpleNamespace(result=lambda: iter([dict(r) for r in ROWS]), started=None)

        return BigQueryCaseSource(client=Client())
