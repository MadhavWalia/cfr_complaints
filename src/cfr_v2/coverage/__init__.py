"""C08: does what we found answer each question, and how ready is each claim (LDR-0062;
lld/components/c08-coverage/README.md). It never says whether American Express made an error."""

from __future__ import annotations

from .evidence import PointEvidence, Retrieved, gather
from .program import COVER_PROGRAM_ID, COVER_VERSION
from .readiness import claims_coverage, review_flags
from .reading import Subject, cover, found_quotes, reading_calls
from .rules import judge_records, judge_unread, needs_reading

__all__ = [
    "COVER_PROGRAM_ID",
    "COVER_VERSION",
    "PointEvidence",
    "Retrieved",
    "Subject",
    "claims_coverage",
    "cover",
    "found_quotes",
    "gather",
    "judge_records",
    "judge_unread",
    "needs_reading",
    "reading_calls",
    "review_flags",
]
