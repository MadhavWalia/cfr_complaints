"""Evaluation by stage (LDR-0042): export a stage's results for review, read the reviewed workbook
back, and compute the stage's metrics.

    python -m cfr_v2.evaluation export routing --release cfr-v2-phase-e --out routing_review.xlsx
    python -m cfr_v2.evaluation score routing routing_review.xlsx --out-dir metrics/

The stages are Intake, Pass 1, Pass 2, Selection, Routing, Verification (C05's first step;
its trial, ``python -m cfr_v2.verification``, writes the same workbook), Retrieval (C07) and Coverage (C08). Planning has nothing to
review: it is deterministic, and the case page shows each plan.
"""

from __future__ import annotations

from .coverage import Coverage
from .intake import Intake
from .pass1 import Pass1
from .pass2 import Pass2
from .retrieval import Retrieval
from .routing import Routing
from .selection import Selection
from .stage import Stage
from .verification import Verification

STAGES: dict[str, Stage] = {
    s.key: s for s in (Intake(), Pass1(), Pass2(), Selection(), Routing(), Verification(), Retrieval(), Coverage())
}

__all__ = ["STAGES", "Stage"]
