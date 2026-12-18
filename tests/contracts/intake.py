from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import date
from typing import Any

from cfr_v2.intake import PII_TOKEN, align_masked
from cfr_v2.intake.source import source_case_id

# Invented: example.com and 555 numbers.
TEXT = "Customer: write to avery.lindqvist@example.com about the fee. Agent: noted, the fee was $39.\nCustomer: thanks."


class MaskerContract:
    """Give ``implementation``, a masker, as a fixture."""

    def test_personal_data_becomes_the_token_and_the_rest_is_untouched(self, implementation):
        masked = implementation.mask(TEXT)
        assert "avery.lindqvist@example.com" not in masked and PII_TOKEN in masked
        # the ranges it replaced can be found again, which is how redaction gets its offsets (LDR-0010)
        removed = [TEXT[start:end] for start, end in align_masked(TEXT, masked, PII_TOKEN)]
        assert any("avery.lindqvist@example.com" in r for r in removed)

    def test_text_without_personal_data_comes_back_as_it_was(self, implementation):
        for text in ("The fee was reversed.", "", "  two  spaces\nand a line "):
            assert implementation.mask(text) == text

    def test_the_same_text_is_masked_the_same_way(self, implementation):
        assert implementation.mask(TEXT) == implementation.mask(TEXT)

    def test_it_names_its_version(self, implementation):
        """Stored with every redaction, so a change of masker can be told."""
        assert isinstance(implementation.version, str) and implementation.version


class CaseSourceContract:
    """Give ``implementation``, a source holding the cases C-1 and C-2 in that order, as a fixture."""

    @staticmethod
    def fetch(source: Any) -> Iterator[Mapping[str, Any]]:
        return source.fetch(start_date=date(2026, 9, 1), end_date=date(2026, 9, 7))

    def test_it_gives_each_case_once_in_order(self, implementation):
        assert [source_case_id(row) for row in self.fetch(implementation)] == ["C-1", "C-2"]

    def test_the_rows_come_one_at_a_time(self, implementation):
        rows = self.fetch(implementation)
        assert iter(rows) is rows and source_case_id(next(rows)) == "C-1"

    def test_changing_a_row_doesnt_change_the_source(self, implementation):
        for row in self.fetch(implementation):
            row["case_no"] = "changed"  # type: ignore[index]
        assert [source_case_id(row) for row in self.fetch(implementation)] == ["C-1", "C-2"]
