"""Is a quote really in the section? Only spacing and quote marks may differ: anything else is another text."""

from __future__ import annotations

import re
import unicodedata

MIN_WORDS = 5  # "the customer" is in every section, and shows nothing
_INVISIBLE = re.compile(r"[\u00ad\u200b-\u200d\u2060\ufeff]")
_MARKS = re.compile(r"[\"'`\u2018\u2019\u201a\u201c\u201d\u201e\u00ab\u00bb]")
# Just before a quote, these turn it round. Without apostrophes, as the text is compared without them.
_NEGATED = re.compile(
    r"\b(?:not|never|no|nor|neither|without|unless|except|cannot|(?:do|does|did|ca|wo|is|are|was|were|should|must|could|would)nt)\W*$",
    re.IGNORECASE,
)
_ENDS = " .,;:…\u2026|*_-"


def normalised(text: str) -> str:
    text = _MARKS.sub("", _INVISIBLE.sub("", unicodedata.normalize("NFC", text)))
    return " ".join(text.split())


def words(quote: str) -> str | None:
    """The quote as it is looked for, or None if it is too short to show anything."""
    wanted = normalised(quote).strip(_ENDS)
    return wanted if len(re.findall(r"\w+", wanted)) >= MIN_WORDS else None


def is_in(quote: str, section: str) -> bool:
    """Word for word, and not cut where the cut changes what it says: "refundable" out of "non-refundable",
    "$1" out of "$1,000", or "promise a date" out of "never promise a date"."""
    wanted = words(quote)
    if wanted is None:
        return False
    text = normalised(section)
    whole = re.finditer(rf"(?<!\w)(?<!\w[-.,/]){re.escape(wanted)}(?!\w)(?![-.,/:]\w)(?! ?%)", text)
    return any(not _NEGATED.search(text[: m.start()]) for m in whole)
