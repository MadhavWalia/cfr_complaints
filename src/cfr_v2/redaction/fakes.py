"""An offline masker, for tests and synthetic cases."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .core import PII_TOKEN

_EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
_PHONE = r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b"
_CARD = r"\b\d{4}[ -]?\d{6}[ -]?\d{5}\b|\b\d{15,16}\b"


class RegexMasker:
    """Mimics ``ee_utils`` masking mode: emails, phone and card numbers, and listed names."""

    version = "regex-fake-1"

    def __init__(self, names: Iterable[str] = ()) -> None:
        alternatives = [_EMAIL, _PHONE, _CARD] + [rf"\b{re.escape(n)}\b" for n in sorted(names, key=len, reverse=True)]
        self._pattern = re.compile("|".join(f"(?:{a})" for a in alternatives))

    def mask(self, text: str) -> str:
        return self._pattern.sub(PII_TOKEN, text)
