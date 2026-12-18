from __future__ import annotations

from cfr_v2.case_numbers import case_list


def test_case_lists_split_on_lines_commas_and_spaces_and_skip_a_header(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text('case_no\n"GC-1", GC-2;GC-3\nGC-1\n', encoding="utf-8")
    assert case_list(["GC-0"], path) == ("GC-0", "GC-1", "GC-2", "GC-3")
