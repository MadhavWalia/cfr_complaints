from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import date
from typing import Any

from cfr_v2.intake.source import source_case_id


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
