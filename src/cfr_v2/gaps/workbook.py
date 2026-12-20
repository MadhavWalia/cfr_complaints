"""The list of candidate systems, as a workbook to check. It quotes our own procedures: keep it local."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from cfr_v2 import xlsx

from .names import Candidate, Found, LeftOut

COLUMNS = (
    ("Name", 26),
    ("Also written as", 28),
    ("How sure", 11),
    ("Known already?", 16),
    ("Documents", 11),
    ("In procedures", 12),
    ("In CHC", 9),
    ("Mentions", 10),
    ("How it is used", 30),
    ("Example 1", 60),
    ("Example 2", 60),
    ("Example 3", 60),
    ("Is it a system? (Y/N)", 14),
    ("What it holds", 34),
    ("Who owns it", 24),
)
LEFT_OUT = (("Why it was left out", 34), ("Check this", 12))  # after the name, on their sheet
REVIEW = 3  # the last columns, for whoever checks the list


def _also(c: Candidate) -> str:
    several = f"short for more than one thing: {'; '.join(c.stands_for)}" if c.stands_for else ""
    return "\n".join(filter(None, (", ".join(c.also), several)))


def _row(c: Candidate) -> list[Any]:
    uses = ", ".join(f"{use} ({n})" for use, n in c.uses.items()) or "named only"
    examples = [f"{e.source.document} · {e.source.section} · {e.source.where}\n{e.snippet}" for e in c.examples]
    return [
        c.name,
        _also(c),
        "Clear" if c.clear else "Possible",
        c.known or "New",
        c.document_count,
        c.documents.get("procedures", 0),
        c.documents.get("chc", 0),
        c.mentions,
        uses,
        *(examples + [""] * 3)[:3],
        *[""] * REVIEW,
    ]


def _left_out(o: LeftOut) -> list[Any]:
    name, *rest = _row(o.candidate)
    return [name, o.why, "Check this" if o.check else "", *rest]


def _sheet(book: Any, title: str, columns: Sequence[tuple[str, int]], rows: Iterable[list[Any]]) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    sheet = book.create_sheet(title)
    xlsx.append(sheet, [name for name, _ in columns])
    for row in rows:
        xlsx.append(sheet, row)
    first_review = len(columns) - REVIEW + 1
    for i, (_, width) in enumerate(columns, start=1):
        sheet.column_dimensions[get_column_letter(i)].width = width
        sheet.cell(1, i).font = Font(bold=True)
        if i >= first_review:
            sheet.cell(1, i).fill = PatternFill("solid", start_color="DDEBF7")
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    if sheet.max_row > 1:
        yes_no = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
        sheet.add_data_validation(yes_no)
        yes_no.add(f"{get_column_letter(first_review)}2:{get_column_letter(first_review)}{sheet.max_row}")


def split(found: Found) -> tuple[list[Candidate], list[Candidate]]:
    """The names to check first, and the possible ones a single document has."""
    once = [c for c in found.candidates if not c.clear and c.known is None and c.document_count == 1]
    return [c for c in found.candidates if c not in once], once


def write(path: Path, found: Found, about: Sequence[tuple[str, str]]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font

    main, once = split(found)
    book = Workbook()
    read_me = book.active
    read_me.title = "read me"
    rows = [
        ("What this is", "Names our procedures and CHC articles use as places to look. Found by the words around them, not by a model."),
        ("What to do", "On 'systems', say which are systems. If you know, add what each holds and who owns it. Clear and New first."),
        ("How sure", "Clear: the text treats it as a system, or sends the reader to it in two documents or more. Possible: less than that."),
        ("seen once", "Possible names that only one document has. Mostly noise, but a rare system may be there."),
        ("left out", "Names on our list of things that are no system, and ordinary words. 'Check this' first: people are told to sign in to those."),
        ("Keep it local", "It quotes internal documents and names internal systems: don't put it in the repository."),
        *about,
        ("Sections read", f"{found.sources:,}"),
        ("Documents read", ", ".join(f"{kind} {n:,}" for kind, n in sorted(found.documents.items())) or "none"),
        ("Possibly masked", f"{found.masked:,} places where a system's name may have been masked as a person's, so it is missing here"),
        ("Known, but not named", ", ".join(found.unseen) or "none"),
    ]  # fmt: skip
    for row in rows:
        xlsx.append(read_me, row)
    read_me.column_dimensions["A"].width, read_me.column_dimensions["B"].width = 24, 110
    for label, text in read_me.iter_rows():
        label.font, text.alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top")
    _sheet(book, "systems", COLUMNS, map(_row, main))
    _sheet(book, "seen once", COLUMNS, map(_row, once))
    _sheet(book, "left out", (COLUMNS[0], *LEFT_OUT, *COLUMNS[1:]), map(_left_out, found.left_out))
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.part")  # a save that fails must not take the old workbook with it
    try:
        book.save(part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
