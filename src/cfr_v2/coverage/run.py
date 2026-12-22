"""C08 for the worker: one coverage task's points judged, with the model the worker shares."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cfr_v2.contracts import PointCoverage, VerificationPoint

from .again import VERSIONS
from .evidence import Retrieved, gather
from .reading import Subject, cover


@dataclass(frozen=True)
class Coverage:
    lm: Any  # a dspy.LM over the worker's gateway client
    versions: tuple[str, ...] = VERSIONS

    async def cover(
        self,
        points: Sequence[VerificationPoint],
        retrieved: Sequence[Retrieved],
        subject: Subject,
        shown: Sequence[VerificationPoint] = (),
    ) -> tuple[PointCoverage, ...]:
        """``shown``: other points of the claim, whose sections are shown but who aren't asked about."""
        return await cover(gather(points, retrieved), subject, self.lm, shown=gather(shown, retrieved))
