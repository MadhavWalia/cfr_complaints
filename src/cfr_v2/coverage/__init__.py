"""C08: does what we found answer each question, and how ready is each claim (LDR-0062;
lld/components/c08-coverage/README.md). It never says whether American Express made an error."""

from __future__ import annotations

from .evidence import PointEvidence, Retrieved, gather
from .readiness import claims_coverage, review_flags
from .rules import judge_records, judge_unread, needs_reading

__all__ = [
    "PointEvidence",
    "Retrieved",
    "claims_coverage",
    "gather",
    "judge_records",
    "judge_unread",
    "needs_reading",
    "review_flags",
]
