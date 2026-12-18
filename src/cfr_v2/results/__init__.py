"""Reading what a case run's stages wrote (LDR-0055): the one way to a stored result, INTERNAL only, for
the console and the evaluation exports."""

from __future__ import annotations

from .reader import (
    RETRIEVAL_NODE,
    NotShown,
    ResultReader,
    RunResults,
    StageResult,
    Withheld,
    parse_result,
    read_run,
    run_tasks,
)
from .shapes import CustomerData, cited, customer_data, excerpt

__all__ = [
    "RETRIEVAL_NODE",
    "CustomerData",
    "NotShown",
    "ResultReader",
    "RunResults",
    "StageResult",
    "Withheld",
    "cited",
    "customer_data",
    "excerpt",
    "parse_result",
    "read_run",
    "run_tasks",
]
