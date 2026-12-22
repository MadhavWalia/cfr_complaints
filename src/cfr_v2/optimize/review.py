"""Reviewed rows as labels (LDR-0065): a stage's review workbook, the one the Evaluation page exports, read back
for optimizing that stage's prompt.

A row counts once the reviewer answered it. Its run comes from the workbook's hidden ``_check`` sheet, which
names the stored result each row was exported from, so the inputs are rebuilt from that run's committed results
and never from the workbook's text: an edit to a result cell changes nothing (and the evaluation reader already
leaves such a row out). A workbook from before ``_check`` existed names no run, so it can't be used.

The same row in two workbooks is used once, from the first given; when the reviewers' answers differ, that's
a problem to settle, never a silent choice. Problems hold sheet names, row numbers and case numbers only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cfr_v2.evaluation import STAGES
from cfr_v2.evaluation.workbook import Read, WorkbookError, read


@dataclass(frozen=True)
class Reviewed:
    """One answered row: what the reviewer said, and the run and stored result it was exported from."""

    row: Read
    run_id: str
    result_ref: str  # the stage's own result the row showed, as the export stamped it

    @property
    def case_no(self) -> str:
        return self.row["Case no"] or ""


@dataclass
class ReviewSet:
    rows: list[Reviewed] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    not_answered: int = 0  # rows the reviewer left empty: never used


def reviewed(stage_key: str, sheet: str, paths: Sequence[Path], answered: Callable[[Read], bool]) -> ReviewSet:
    """The answered rows of ``sheet`` across ``paths``, each once."""
    stage = STAGES[stage_key]
    found = ReviewSet()
    seen: dict[str, tuple[str, tuple[str | None, ...]]] = {}
    review_headers = [c.header for s in stage.sheets() if s.name == sheet for c in s.review if c.header != "Notes"]
    for path in paths:
        try:
            review = read(path, stage.sheets())
        except WorkbookError as exc:
            found.problems.append(str(exc))
            continue
        if review.about.get("Stage") not in (None, stage.title):
            found.problems.append(f"{path.name} is a review of {review.about['Stage']}, not {stage.title}")
            continue
        if not review.checked:
            found.problems.append(f"{path.name} names no run for its rows (exported before LDR-0042): export it again")
            continue
        found.problems += [f"{path.name}: {p.sheet} row {p.line}: {p.reason}" for p in review.problems]
        for row in review.rows.get(sheet, ()):
            if not answered(row):
                found.not_answered += 1
                continue
            answers = tuple(row[h] for h in review_headers)
            if row.key in seen:
                first, said = seen[row.key]
                if said != answers:
                    found.problems.append(
                        f"{path.name}: {sheet} row {row.line}: {first} answers it differently; {first}'s answer is used"
                    )
                continue
            seen[row.key] = (path.name, answers)
            run_id, _, result_ref = review.stamps.get((sheet, row.key), "").partition(" ")
            if not run_id:
                found.problems.append(f"{path.name}: {sheet} row {row.line}: names no run; export it again")
                continue
            found.rows.append(Reviewed(row, run_id, result_ref))
    return found


__all__ = ["ReviewSet", "Reviewed", "reviewed"]
