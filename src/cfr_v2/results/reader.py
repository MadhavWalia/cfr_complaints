"""A run's stage results, and the reader that only gives out INTERNAL ones.

A caller gets the artifacts the run's own stages wrote, and the baseline profile its Pass 2 names.
RESTRICTED artifacts (original transcripts, source records, redaction maps, the baseline's ref map) are
refused whatever is asked for: the state database must list the artifact as INTERNAL, and it is read from
the INTERNAL bucket with an identity allowed nothing else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from cfr_v2.contracts import AuthorizationContext, Classification
from cfr_v2.telemetry import get_logger

logger = get_logger(__name__)

# A stage's task is named for its component: c02.pass1 … c05.planning, then c07.retrieval and c08.coverage, which hold a
# plan's index and report. A plan's own tasks (retrieve.c1.documents.chc, coverage.c1, later assess.c1 …) never are.
STAGE_TASK = re.compile(r"^c\d{2}\.")


def is_stage(task: str) -> bool:
    return STAGE_TASK.match(task) is not None


TASKS_SQL = (
    "SELECT logical_task_id, program_version, status, error_code, output_artifact_refs, created_at"
    " FROM task_execution WHERE case_run_id = %(run)s ORDER BY created_at, logical_task_id"
)
CLASSIFICATIONS_SQL = "SELECT DISTINCT classification FROM artifact WHERE sha256 = %(sha)s"


@dataclass(frozen=True)
class StageResult:
    task: str
    version: str
    status: str
    error_code: str | None
    refs: tuple[str, ...]
    at: datetime


class StoredRun(Protocol):
    """What the reader needs to know of a run: what its stages and its plan's retrievals wrote."""

    @property
    def stages(self) -> tuple[StageResult, ...]: ...

    @property
    def nodes(self) -> tuple[StageResult, ...]: ...


@dataclass(frozen=True)
class RunResults:
    stages: tuple[StageResult, ...]
    nodes: tuple[StageResult, ...] = ()


def run_tasks[T: StageResult](tx, case_run_id: str, make: type[T] = StageResult) -> tuple[tuple[T, ...], tuple[T, ...]]:
    """The run's stages, and its plan's own tasks (retrievals, coverage …), oldest first. ``make`` is the caller's own
    kind of result."""
    tasks = [
        make(task, version, status, error, tuple(refs or ()), at)
        for task, version, status, error, refs, at in tx.all(TASKS_SQL, {"run": case_run_id})
    ]
    return (
        tuple(t for t in tasks if is_stage(t.task)),
        tuple(t for t in tasks if not is_stage(t.task)),
    )


def read_run(db, case_run_id: str) -> RunResults | None:
    with db.transaction() as tx:
        if tx.one("SELECT 1 FROM case_run WHERE case_run_id = %(run)s", {"run": case_run_id}) is None:
            return None
        return RunResults(*run_tasks(tx, case_run_id))


@dataclass(frozen=True)
class Withheld:
    """A result that isn't shown, and why."""

    reason: str


class NotShown(LookupError):
    """An artifact the reader won't give out: not this run's, or not INTERNAL."""


def parse_result(data: bytes) -> Any:
    try:
        return json.loads(data)
    except ValueError:
        return None


class ResultReader:
    """Reads INTERNAL artifacts as ``principal``, which says who is reading and gives no more access."""

    def __init__(self, db, store, *, principal: str, purpose: str) -> None:
        self.db, self.store = db, store
        self.authorization = AuthorizationContext(
            principal=principal,
            purpose=purpose,
            allowed_classifications=frozenset({Classification.INTERNAL.value}),
        )

    def internal(self, ref: Any) -> bytes:
        """An INTERNAL artifact by ref. For refs a stage wrote or a run's own result names; for a ref
        that comes from outside, a URL say, use ``result``."""
        if not isinstance(ref, str) or not ref.startswith("sha256:"):
            raise NotShown(str(ref))
        with self.db.transaction() as tx:
            stored = set(tx.column(CLASSIFICATIONS_SQL, {"sha": ref.removeprefix("sha256:")}))
        if Classification.INTERNAL.value not in stored:
            raise NotShown(ref)
        return self.store.get(ref, classification=Classification.INTERNAL, authorization=self.authorization)

    def result(self, run: StoredRun, ref: str) -> bytes:
        """A result one of ``run``'s own stages or retrievals wrote."""
        if not any(ref in task.refs for task in (*run.stages, *run.nodes)):
            raise NotShown(ref)
        return self.internal(ref)

    def baseline(self, run: StoredRun, pass2: Any) -> bytes:
        """The baseline profile Pass 2 was given: the customer accounts and fields it saw. Only the ref
        the run's own Pass 2 result names."""
        if not any(stage.task == "c02.pass2" and stage.refs for stage in run.stages):
            raise NotShown("no Pass 2 result")
        return self.internal(pass2.get("baseline_profile_ref") if isinstance(pass2, Mapping) else None)

    def evidence(self, run: StoredRun, index: Any) -> dict[str, Any]:
        """The retrievals' results by node, as C07's index lists them. One that isn't shown or can't be
        read is a ``Withheld``; a service that isn't connected has nothing to read, so it is left out."""
        found: dict[str, Any] = {}
        for entry in (index.get("entries") or ()) if isinstance(index, Mapping) else ():
            if entry.get("status") == "NOT_AVAILABLE":
                continue
            try:
                found[entry["node_id"]] = parse_result(self.result(run, entry["result_ref"]))
            except NotShown:
                found[entry["node_id"]] = Withheld("It isn't INTERNAL, so it isn't shown.")
            except Exception as exc:  # noqa: BLE001 - one unreadable result mustn't hide the others
                logger.warning("results: retrieval result unreadable: %s", type(exc).__name__)
                found[entry["node_id"]] = Withheld(f"Can't read it from the artifact store ({type(exc).__name__}).")
        return found
