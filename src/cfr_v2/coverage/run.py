"""C08 for the worker: one coverage task's points judged, with the model the worker shares."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cfr_v2.contracts import PointCoverage, VerificationPoint

from .evidence import Retrieved, gather
from .program import COVER_VERSION
from .reading import Subject, cover


@dataclass(frozen=True)
class Coverage:
    lm: Any  # a dspy.LM over the worker's gateway client
    version: str = COVER_VERSION

    async def cover(
        self, points: Sequence[VerificationPoint], retrieved: Sequence[Retrieved], subject: Subject
    ) -> tuple[PointCoverage, ...]:
        return await cover(gather(points, retrieved), subject, self.lm)
