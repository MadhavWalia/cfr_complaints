"""The in-memory case source does what the BigQuery one does."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from cfr_v2.intake import BigQueryCaseSource
from cfr_v2.intake.source import RecordsCaseSource
from tests.contracts.intake import CaseSourceContract

ROWS = ({"case_no": "C-1", "msg_tx2": "hi"}, {"case_no": "C-2", "msg_tx2": "hello"})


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
