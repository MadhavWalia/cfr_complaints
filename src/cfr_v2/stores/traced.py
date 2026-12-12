"""Telemetry for snapshots (LDR-0051): a span per run, its redaction calls timed.

A run is one trace, ``stores.snapshot`` (or ``stores.snapshot.add``), that does not become current,
so a full snapshot's thousands of redactions don't nest under it. Each redaction's time goes to
``cfr.stores.stage.duration`` as stage ``redaction``; the run's counts go on its span at the end:
the snapshot's ref, its documents, how many were reused and left out, and the redaction calls.
Never text, names or URLs.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from cfr_v2.telemetry import detached_span, record_stage, set_attributes


class TimedMasker:
    """A masker whose calls are counted and timed, labelled with the snapshot's kind."""

    def __init__(self, masker: Any, kind: str) -> None:
        self.masker = masker
        self.version = masker.version  # the redaction version a snapshot records is the masker's
        self.kind = kind
        self.calls = 0
        self.seconds = 0.0

    def mask(self, text: str) -> str:
        started, outcome = time.monotonic(), "failed"
        try:
            masked = self.masker.mask(text)
            outcome = "ok"
            return masked
        finally:
            took = time.monotonic() - started
            self.calls += 1
            self.seconds += took
            record_stage("redaction", took, outcome, kind=self.kind)


@contextmanager
def snapshot_run(kind: str, masker: TimedMasker, *, adding: bool) -> Iterator[Any]:
    """The run's span; ``finished`` puts the counts on it. Left without them, it says ``failed``."""
    started = time.monotonic()
    name = "stores.snapshot.add" if adding else "stores.snapshot"
    with detached_span(name, kind=kind) as run_span:
        set_attributes(run_span, outcome="failed")
        try:
            yield run_span
        finally:
            set_attributes(run_span, redaction_calls=masker.calls)
            record_stage("snapshot", time.monotonic() - started, kind=kind)


def finished(run_span: Any, ref: str, snapshot: Any, reused: int) -> None:
    set_attributes(
        run_span,
        snapshot=ref,
        documents=len(snapshot.entries),
        reused=reused,
        failed=len(snapshot.failures),
        outcome="ok",
    )
