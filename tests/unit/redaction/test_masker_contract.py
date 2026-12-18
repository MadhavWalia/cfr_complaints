"""The offline masker does what the enterprise one does. Where ``ee_utils`` is installed, both are run."""

from __future__ import annotations

import importlib.util

import pytest

from cfr_v2.redaction import EEUtilsMasker
from cfr_v2.redaction.fakes import RegexMasker
from tests.contracts.masker import MaskerContract


class TestRegexMasker(MaskerContract):
    @pytest.fixture
    def implementation(self):
        return RegexMasker()


@pytest.mark.skipif(importlib.util.find_spec("ee_utils") is None, reason="ee_utils is enterprise only")
class TestEEUtilsMasker(MaskerContract):
    @pytest.fixture
    def implementation(self):
        return EEUtilsMasker()
