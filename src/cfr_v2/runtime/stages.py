"""Stage definitions for ``case_intake_workflow`` and their handlers.

Phase A ships placeholder handlers; each later phase swaps in the real
component (C02 Understanding, C03 Selector, ...). A handler is a plain function,
never aware of the runner, so it is unit-testable on its own.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    state: str  # coarse case-run state entered before the stage runs (HD-04)
    logical_task_id: str
    program_version: str


STAGES: tuple[Stage, ...] = (
    # C02 in the worker (cfr_v2.understanding PASS1_VERSION / PASS2_VERSION); tests may keep placeholders.
    Stage("UNDERSTANDING", "c02.pass1", "pass1-2"),
    Stage("UNDERSTANDING", "c02.pass2", "pass2-1"),
    Stage("SELECTING", "c03.primary_selection", "select-1"),  # cfr_v2.selection.SELECT_VERSION
    Stage("ROUTING", "c04.routing", "route-2"),  # cfr_v2.routing ROUTE_VERSION (LDR-0021, LDR-0044)
    # C05 (LDR-0046; lld/components/c05-planner/flow.md): cfr_v2.verification VERIFY_VERSION, then
    # cfr_v2.planning PLAN_VERSION. Both under PLANNING, as C02's two passes are under UNDERSTANDING.
    Stage("PLANNING", "c05.verification", "verify-2"),  # LDR-0052: draft, then review
    Stage("PLANNING", "c05.planning", "plan-3"),  # LDR-0062: C08's version from the release, case coverage
)
FINAL_STATE = "PLAN_READY"  # after STAGES; where a run ends whose release has no retrieval


@dataclass(frozen=True)
class RetrievalStage:
    state: str
    done_state: str
    logical_task_id: str
    program_version: str  # the current one
    also_runs: tuple[str, ...] = ()  # older versions the worker still runs, for the runs pinned at them

    @property
    def versions(self) -> tuple[str, ...]:
        return (*self.also_runs, self.program_version)


# C07, after the plan (LDR-0053): its nodes are tasks of their own, so it isn't one of STAGES. A run
# gets it only if its release lists the program (phase K on); the others end at FINAL_STATE.
RETRIEVAL = RetrievalStage("RETRIEVING", "EVIDENCE_READY", "c07.retrieval", "retrieve-1")
# C08, after retrieval (LDR-0062), for a release that lists it as well: the plan's coverage tasks, then the report.
# cover-2 adds the second search (LDR-0064); phase L's runs stay at cover-1, without it.
COVERAGE = RetrievalStage("COVERING", "COVERAGE_READY", "c08.coverage", "cover-2", also_runs=("cover-1",))
FINISHED_STATES = (FINAL_STATE, RETRIEVAL.done_state, COVERAGE.done_state)


@dataclass(frozen=True)
class StageInput:
    case_run_id: str
    stage: Stage
    request_ref: str
    upstream_refs: tuple[str, ...]
    trace_id: str | None = None  # for TaskEnvelope.trace_id and gateway calls (LDR-0012)
    release_manifest_ref: str | None = None  # the run's pinned manifest (P4), e.g. for C02's evidence taxonomy


@dataclass(frozen=True)
class StageOutput:
    content: bytes
    media_type: str = "application/json"


StageHandler = Callable[[StageInput], StageOutput]


class PermanentStageError(RuntimeError):
    """A stage failure no retry can fix (a deterministic stage's invalid output, say): the run fails
    at once. The message names codes and refs only, never case text."""


def upstream_position(task: str) -> int:
    """Where an earlier stage's output sits in ``StageInput.upstream_refs``: each stage appends its own."""
    return next(i for i, s in enumerate(STAGES) if s.logical_task_id == task)


def placeholder_handler(inp: StageInput) -> StageOutput:
    """Deterministic stand-in output, so retries produce identical artifacts."""
    body = {
        "placeholder": True,
        "stage": inp.stage.logical_task_id,
        "case_run_id": inp.case_run_id,
        "upstream": list(inp.upstream_refs),
    }
    return StageOutput(json.dumps(body, sort_keys=True).encode())


def default_handlers() -> Mapping[str, StageHandler]:
    return {stage.logical_task_id: placeholder_handler for stage in STAGES}
