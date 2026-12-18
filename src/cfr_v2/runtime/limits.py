"""How much new work one worker may take on (LDR-0056).

Reaching the limit fails nothing: the worker claims no more, finishes the cases it has, and stops. What it
didn't take stays queued. Cases already running can take the calls past ``max_calls``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable


class WorkLimit:
    """Shared by the worker's lanes. A lane reserves room before it claims, then settles with what it got,
    so two lanes claiming at once can't go over together. ``calls`` gives the model calls sent so far."""

    def __init__(
        self, *, max_cases: int | None = None, max_calls: int | None = None, calls: Callable[[], int] = lambda: 0
    ) -> None:
        self.max_cases, self.max_calls = max_cases, max_calls
        self._calls = calls
        self._cases: set[str] = set()
        self._reserved = 0
        self._lock = threading.Lock()

    def _spent(self) -> bool:
        return self.max_calls is not None and self._calls() >= self.max_calls

    def reserve(self, wanted: int) -> int:
        """How many of ``wanted`` cases may be claimed now."""
        with self._lock:
            if self._spent():
                return 0
            if self.max_cases is not None:
                wanted = min(wanted, self.max_cases - len(self._cases) - self._reserved)
            granted = max(0, wanted)
            self._reserved += granted
            return granted

    def settle(self, reserved: int, claimed: Iterable[str]) -> None:
        """Give back a reservation, counting the runs claimed under it. A retried run counts once."""
        with self._lock:
            self._reserved -= reserved
            self._cases.update(claimed)

    def reached(self) -> str | None:
        """Which limit stops new work, in words; None while there is room or a claim is under way."""
        with self._lock:
            if self._reserved:
                return None
            if self.max_cases is not None and len(self._cases) >= self.max_cases:
                return f"{len(self._cases)} cases taken (--max-cases {self.max_cases})"
            if self._spent():
                return f"{self._calls()} model calls made (--max-calls {self.max_calls})"
            return None
