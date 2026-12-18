"""What one case run may spend on the model (HD-09, LDR-0056).

The runtime opens a ``case_budget`` around a run, and every DSPy call made for it, on whatever task or
thread, is counted there before it is sent. A call is one request to the client: the client's own retries
of it aren't counted, nor are embeddings, nor calls LightRAG makes for itself (its workers outlive a case).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from cfr_v2.contracts import ExecutionBudget
from cfr_v2.telemetry import get_logger

from .client import BudgetExhaustedError, ModelUsage

logger = get_logger(__name__)


@dataclass
class BudgetTracker:
    """Usage against an ``ExecutionBudget``. Thread-safe. ``name`` and ``warn_at`` are for the log: a
    warning when that many calls have been made."""

    budget: ExecutionBudget
    name: str = "case"
    warn_at: int | None = None
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def reserve_call(self) -> None:
        with self._lock:
            limit = self.budget.max_model_calls
            if limit is not None and self.model_calls >= limit:
                raise BudgetExhaustedError(f"model call limit {limit} reached")
            self.model_calls += 1
            warn = self.model_calls == self.warn_at
        if warn:
            logger.warning("llm: %s has made %d model calls (limit %s)", self.name, self.warn_at, limit or "none")

    def record(self, usage: ModelUsage) -> None:
        with self._lock:
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
            over = []
            if self.budget.max_input_tokens is not None and self.input_tokens > self.budget.max_input_tokens:
                over.append("input")
            if self.budget.max_output_tokens is not None and self.output_tokens > self.budget.max_output_tokens:
                over.append("output")
        if over:
            raise BudgetExhaustedError(f"{'/'.join(over)} token budget exceeded")


_current: ContextVar[BudgetTracker | None] = ContextVar("cfr_case_budget", default=None)


def current_budget() -> BudgetTracker | None:
    """The budget of the case run this call is made for; None outside one (trials, optimization)."""
    return _current.get()


@contextmanager
def case_budget(tracker: BudgetTracker) -> Iterator[BudgetTracker]:
    token = _current.set(tracker)
    try:
        yield tracker
    finally:
        _current.reset(token)
