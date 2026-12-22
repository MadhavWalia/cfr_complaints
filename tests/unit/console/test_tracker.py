"""The case page's tracker for every shape a run can take: it must show each stage of the line the run's release
goes through, say which a re-run reused, and stop only where a finished run's release stops. A run that skipped a
stage once hid everything after it (2026-12-22): these are the shapes that do that."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from cfr_v2.console import cases

AT = datetime(2026, 12, 22, 9, tzinfo=UTC)
L = ("ADMITTED", "UNDERSTANDING", "SELECTING", "ROUTING", "PLANNING", "PLAN_READY", "RETRIEVING", "EVIDENCE_READY", "COVERING", "COVERAGE_READY")  # fmt: skip
LABELS = dict(cases.LINE)


def run(*states, rerun_from=None):
    events = [
        cases.Event(s, AT + timedelta(minutes=i), {"from": rerun_from} if s == "ADMITTED" and rerun_from else {})
        for i, s in enumerate(states)
    ]
    row = cases.CaseRow("run-1", "SYN1", "cfr-v2-phase-l", "x", "batch", states[-1], AT, AT)
    return cases.CaseRun(row, tuple(events), (), None)


def shown(r):
    return [(s.label, s.kind, s.detail == cases.REUSED) for s in cases.steps(r)]


def line(states, kind="done"):
    return [(LABELS[s], kind, False) for s in states]


@pytest.mark.parametrize(
    ("states", "ends_at"),
    [
        (L, "COVERAGE_READY"),  # phase L
        (L[:8], "EVIDENCE_READY"),  # phase K: no coverage
        (L[:6], "PLAN_READY"),  # phase J: no retrieval
    ],
)
def test_a_finished_run_shows_its_releases_stages_and_no_more(states, ends_at):
    assert shown(run(*states)) == line(states) and cases.steps(run(*states))[-1].label == LABELS[ends_at]


# What the worker records for a re-run: UNDERSTANDING when it starts, then the stage it re-runs from (tests/db/test_rerun.py)
RERUNS = {
    "c02.pass2": ("ADMITTED", "UNDERSTANDING", "SELECTING", "ROUTING", "PLANNING", "PLAN_READY"),
    "c03.primary_selection": ("ADMITTED", "UNDERSTANDING", "SELECTING", "ROUTING", "PLANNING", "PLAN_READY"),
    "c04.routing": ("ADMITTED", "UNDERSTANDING", "ROUTING", "PLANNING", "PLAN_READY"),
    "c05.verification": ("ADMITTED", "UNDERSTANDING", "PLANNING", "PLAN_READY"),
}


@pytest.mark.parametrize("rerun_from", sorted(RERUNS))
@pytest.mark.parametrize("tail", [(), L[6:8], L[6:]], ids=["J", "K", "L"])
def test_a_re_run_shows_every_stage_with_the_reused_ones_marked(rerun_from, tail):
    found = shown(run(*RERUNS[rerun_from], *tail, rerun_from=rerun_from))
    assert [label for label, _, _ in found] == [LABELS[s] for s in L[: 6 + len(tail)]]
    assert {kind for _, kind, _ in found} == {"done"}
    reused = {label for label, _, marked in found if marked}
    expected = {
        "c02.pass2": set(),
        "c03.primary_selection": {"C02 understanding"},
        "c04.routing": {"C02 understanding", "C03 selection"},
        "c05.verification": {"C02 understanding", "C03 selection", "C04 routing"},
    }
    assert reused == expected[rerun_from]


def test_a_run_going_on_shows_the_rest_to_come():
    found = shown(run(*L[:7]))
    assert found[6] == ("C07 retrieval", "current", False) and [k for _, k, _ in found[7:]] == ["todo"] * 3


def test_a_re_run_going_on_shows_what_it_reused_and_what_is_to_come():
    found = shown(run("ADMITTED", "UNDERSTANDING", "PLANNING", rerun_from="c05.verification"))
    assert [k for _, k, _ in found] == [
        "done",
        "done",
        "done",
        "done",
        "current",
        "todo",
        "todo",
        "todo",
        "todo",
        "todo",
    ]


@pytest.mark.parametrize("failed_in", ["ROUTING", "RETRIEVING", "COVERING"])
def test_a_failed_run_is_marked_where_it_failed_and_the_rest_left_to_do(failed_in):
    before = L[: L.index(failed_in) + 1]
    found = shown(run(*before, "FAILED"))
    at = L.index(failed_in)
    assert found[at][:2] == (LABELS[failed_in], "failed") and [k for _, k, _ in found[at + 1 :]] == ["todo"] * (9 - at)


def test_a_re_run_that_failed_keeps_its_reused_stages():
    found = shown(run("ADMITTED", "UNDERSTANDING", "PLANNING", "FAILED", rerun_from="c05.verification"))
    assert found[3] == ("C04 routing", "done", True) and found[4][:2] == ("C05 planning", "failed")


def test_a_run_cancelled_before_it_started():
    found = shown(run("ADMITTED", "CANCELLED"))
    assert found[0][:2] == ("Admitted", "stopped") and {k for _, k, _ in found[1:]} == {"todo"}


def test_a_retried_run_shows_each_stage_once():
    states = (
        "ADMITTED",
        "UNDERSTANDING",
        "SELECTING",
        "UNDERSTANDING",
        "SELECTING",
        *L[3:],
    )  # each attempt starts again
    assert shown(run(*states)) == line(L)


def test_a_stage_with_no_record_between_two_that_have_one_isnt_hidden():
    found = shown(run("ADMITTED", "UNDERSTANDING", "ROUTING", "PLANNING", "PLAN_READY"))  # not a re-run: no "from"
    assert found[2] == ("C03 selection", "done", False) and len(found) == 6


def test_the_line_is_every_state_a_run_can_be_in():
    from cfr_v2.state.repository import CASE_RUN_STATES

    assert {s for s, _ in cases.LINE} | {"FAILED", "CANCELLED"} == set(CASE_RUN_STATES)


def test_stages_and_plan_tasks_are_told_apart_by_name():
    """The case page lists stages; a plan's own tasks belong under C07 and C08. Retrievals were the only plan tasks,
    told by their name, until coverage tasks were listed as stages (2026-12-22)."""
    from cfr_v2.contracts import TaskKind
    from cfr_v2.planning.template import stage_node
    from cfr_v2.results import is_stage
    from cfr_v2.runtime import COVERAGE, RETRIEVAL, STAGES

    for task in (*(s.logical_task_id for s in STAGES), RETRIEVAL.logical_task_id, COVERAGE.logical_task_id):
        assert is_stage(task), task
    plan_tasks = ["retrieve.c1.documents.chc", "retrieve.case.structured_data", "retrieve.c1.documents.chc.2"]
    plan_tasks += [
        stage_node(kind, f"{kind.value.lower()}.c1", claim_id="c1").node_id
        for kind in TaskKind
        if kind is not TaskKind.RETRIEVAL
    ]
    plan_tasks += ["coverage.case", "conduct.case", "reconcile", "aggregate", "publication_check", "critique.c1.2"]
    for task in plan_tasks:
        assert not is_stage(task), task


def test_every_state_looks_the_same_wherever_it_is_shown():
    """The pipeline line, a run's label and the tracker read the finished states from the worker's one list, so a new
    end state can't be finished in one place and still running in another."""
    from cfr_v2.console.status import Stop
    from cfr_v2.runtime.stages import FINISHED_STATES
    from cfr_v2.state.repository import CASE_RUN_STATES

    for state in CASE_RUN_STATES:
        row = cases.CaseRow("r", "S", "rel", "x", "batch", state, AT, AT)
        finished = state in FINISHED_STATES
        assert (row.pill == "done") == finished, state
        assert (Stop(state, "x", 0).kind == "done") == finished, state
        assert (state in cases.TERMINAL) == (finished or state in ("FAILED", "CANCELLED")), state


# A re-run before it gets going: what the review of the first fix found (2026-12-22)
FROM_C05 = "c05.verification"
REUSED_LABELS = ["C02 understanding", "C03 selection", "C04 routing"]


def test_a_queued_re_run_waits_at_admitted_with_its_reused_stages_still_to_be_used():
    steps = cases.steps(run("ADMITTED", rerun_from=FROM_C05))
    assert (steps[0].label, steps[0].kind) == ("Admitted", "current")
    assert [(s.label, s.kind, s.detail) for s in steps[1:4]] == [(x, "todo", cases.WILL_REUSE) for x in REUSED_LABELS]
    found = shown(run("ADMITTED", rerun_from=FROM_C05))
    assert {kind for _, kind, _ in found[4:]} == {"todo"}


def test_a_re_run_that_just_started_is_current_at_its_first_stage_of_its_own():
    found = shown(run("ADMITTED", "UNDERSTANDING", rerun_from=FROM_C05))
    assert [label for label, kind, _ in found if kind == "current"] == ["C05 planning"]
    assert [kind for _, kind, marked in found if marked] == ["done"] * 3


def test_a_re_run_cancelled_before_it_started_is_stopped_at_admitted():
    found = shown(run("ADMITTED", "CANCELLED", rerun_from=FROM_C05))
    assert found[0][:2] == ("Admitted", "stopped")
    steps = cases.steps(run("ADMITTED", "CANCELLED", rerun_from=FROM_C05))
    assert [s.detail for s in steps[1:4]] == [cases.WOULD_HAVE_REUSED] * 3
    assert not any(kind in ("stopped", "failed") for label, kind, _ in found[1:])


def test_a_re_run_that_failed_on_starting_failed_at_its_first_stage_never_at_a_reused_one():
    steps = cases.steps(run("ADMITTED", "UNDERSTANDING", "FAILED", rerun_from=FROM_C05))
    failed = [s for s in steps if s.kind == "failed"]
    assert [s.label for s in failed] == ["C05 planning"] and failed[0].detail != cases.REUSED
    assert all(s.detail == cases.REUSED for s in steps if s.label in REUSED_LABELS)


def test_a_retry_never_moves_the_run_back():
    retried = (
        "ADMITTED",
        "UNDERSTANDING",
        "SELECTING",
        "ROUTING",
        "PLANNING",
        "PLAN_READY",
        "RETRIEVING",
        "UNDERSTANDING",
    )
    found = shown(run(*retried))
    assert [label for label, kind, _ in found if kind == "current"] == ["C07 retrieval"]


def test_a_run_with_no_events_shows_the_line_to_come():
    assert {
        kind
        for _, kind, _ in shown(cases.CaseRun(cases.CaseRow("r", "S", "rel", "x", "batch", None, AT, AT), (), (), None))
    } == {"todo"}
