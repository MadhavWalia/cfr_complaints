"""Case numbers given to a command: on its command line, in a file, or both."""

from __future__ import annotations

import re
from pathlib import Path


def case_list(given: list[str], path: Path | None) -> tuple[str, ...]:
    """Case numbers from the command line and a .txt/.csv file: split on lines, commas, semicolons
    and spaces, repeats removed, order kept. A header such as ``case_no`` is skipped."""
    raw = list(given)
    if path is not None:
        raw += re.split(r"[\s,;]+", path.read_text(encoding="utf-8-sig"))
    found = [c.strip().strip('"') for c in raw]
    return tuple(dict.fromkeys(c for c in found if c and c.lower() not in ("case_no", "case no", "case")))
