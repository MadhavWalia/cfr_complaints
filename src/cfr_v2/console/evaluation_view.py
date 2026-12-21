"""The Evaluation page by stage (LDR-0042): its tabs, each stage's review instructions, and the scores
read back from finished score jobs. Reads job folders only."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .jobs import Job, JobRunner, JobStatus

HISTORY_ROWS = 10


@dataclass(frozen=True)
class StageView:
    key: str
    tab: str  # the tab's label: 1-2 words, as the DLS asks
    title: str  # the page heading: the tab's words and the stage code
    does: str  # one line: what the stage does and what the review asks
    review: tuple[str, ...] = ()  # how to review, step by step
    built: bool = True  # False: nothing to review yet (C05)


STAGES = (
    StageView(
        "intake",
        "Intake",
        "Intake (C01)",
        "Intake finds each case's call transcripts and joins them. The review asks: is the transcript this case's call?",
        (
            "Read the start of each transcript. Right call? is Y when it is the customer's call about this complaint, N when it isn't, Can't tell when the start isn't enough.",
            "Extra calls? is Y when unrelated calls are mixed in. Problem names what's wrong when something is.",
            "Cases without a transcript are listed for the counts; leave them empty.",
        ),
    ),
    StageView(
        "pass1",
        "Pass 1",
        "Pass 1 (C02)",
        "Pass 1 lists the customer's allegations and requests and the agent's statements, each with its quotes. The review asks: is each one said, and right?",
        (
            "On items, judge each row: Correct? (Y, Partly or N), and the right type if it's wrong. Quotes support it? says whether its quotes back it up.",
            "When an item shouldn't be there, say why in Should not be here because.",
            "On cases, give how many of each list were missed (0 when none) and, briefly, what. That is what estimates recall.",
        ),
    ),
    StageView(
        "pass2",
        "Pass 2",
        "Pass 2 (C02)",
        "Pass 2 groups the allegations into claims and grounds them: account and event window. The review asks: are the claims right, and how they're grounded? Its verification points are reviewed under Verification.",
        (
            "On claims, judge each claim (Y, Partly or N), its grouping, its account and its event window.",
            "On cases, give how many claims were missed (0 when none).",
        ),
    ),
    StageView(
        "selection",
        "Selection",
        "Selection (C03)",
        "C03 picks the claim the customer most wants put right, or answers AMBIGUOUS. The review asks: is that the main complaint?",
        (
            "Correct? is Y when the answer is right. For AMBIGUOUS, Y means the claims really are equally central.",
            "When it's N, give the right primary: a claim number, Unclear, or No eligible claim.",
            "Cases with one claim are decided without the model: they're scored on their own, not in the headline.",
        ),
    ),
    StageView(
        "routing",
        "Routing",
        "Routing (C04)",
        "C04 routes each claim to the vertical whose procedures apply. The review asks: is the vertical right for the claim?",
        (
            "Correct? is Y when the vertical is right. When it's N, pick the right one and say why in a sentence.",
            "Sections useful? says whether the procedure sections cited support the decision.",
            "Every rate counts claims, not cases.",
        ),
    ),
    StageView(
        "verification",
        "Verification",
        "Verification (C05)",
        "C05 writes the verification points for each routed claim, and a case-level check of the requests and statements no vertical reviews. The review asks: are the points useful, and complete?",
        (
            "On points, judge each one: Useful? (would an investigator check this, for this claim?) and Services right? (Y, Partly or N). Missing service, Neutral? and Query good? are optional.",
            "On claims, say whether the points are complete and give how many checks are missing (0 when none). That is what estimates recall.",
            "Points marked (not connected) name a service that can't run yet: judge whether it's the right place to look all the same.",
        ),
    ),
    StageView(
        "planning",
        "Planning",
        "Planning (C05)",
        "Planning has nothing to review: it builds each case's plan from the verification points by fixed rules, with no model. A case's page shows its plan; the points themselves are reviewed under Verification.",
        built=False,
    ),
    StageView(
        "retrieval",
        "Retrieval",
        "Retrieval (C07)",
        "C07 searches the document stores for each verification point and keeps the best passages. The review asks: did the search find the right guidance, and is it enough to answer the question?",
        (
            "Relevant hits? judges the search: are the passages about the question? Settles the point? judges the evidence: is what was expected there, so the question could be answered?",
            "Where nothing was found there is nothing to judge: leave both empty, and name the document under Missed a document? if one should have come back.",
            "A point searched in two stores has a row for each. Points whose services aren't connected yet have none.",
        ),
    ),
    StageView(
        "coverage",
        "Coverage",
        "Coverage (C08)",
        "C08 reads the guidance found for each question and says whether it answers it, quoting the words that do. The review asks: is C08 right?",
        (
            "Is C08 right? is Y when the sections answer the question as C08 says: fully, in part, or not at all. When it's N, give the right outcome.",
            "Saying ANSWERED when the sections don't is the worst mistake: it misleads every stage after C08. Check each quote supports the answer, not just the topic.",
            "Only questions guidance answers have rows. Those only records could answer aren't connected yet, so nothing was read.",
        ),
    ),
)
BY_KEY = {s.key: s for s in STAGES}


@dataclass(frozen=True)
class Score:
    job: Job
    report: dict[str, Any] | None  # None when the job failed or its file can't be read
    files: tuple[str, ...] = ()  # its outputs, for download links

    @property
    def headline(self) -> dict[str, Any] | None:
        return (self.report or {}).get("headline")


def _report(runner: JobRunner, job: Job, key: str) -> dict[str, Any] | None:
    if job.status is not JobStatus.DONE:
        return None
    try:
        return json.loads(runner.file(job.id, "outputs", f"{key}_metrics.json").read_text(encoding="utf-8"))
    except (KeyError, OSError, ValueError):
        return None


def scores(runner: JobRunner, key: str, jobs: list[Job] | None = None) -> list[Score]:
    """Every score job of a stage, newest first."""
    found = []
    for job in jobs if jobs is not None else runner.list():
        if job.command == f"evaluation.{key}_score":
            files = tuple(name for name, _ in runner.files(job.id, "outputs"))
            found.append(Score(job, _report(runner, job, key), files))
    return found


def exports(
    runner: JobRunner, key: str, jobs: list[Job] | None = None, limit: int = 5
) -> list[tuple[Job, tuple[str, ...]]]:
    """The stage's latest export jobs and their workbooks."""
    found = []
    for job in jobs if jobs is not None else runner.list():
        if job.command == f"evaluation.{key}_export":
            found.append((job, tuple(n for n, _ in runner.files(job.id, "outputs") if n.endswith(".xlsx"))))
            if len(found) == limit:
                break
    return found


def latest(found: list[Score]) -> Score | None:
    return next((s for s in found if s.report is not None), None)


def overview(runner: JobRunner) -> list[tuple[StageView, Score | None]]:
    jobs = runner.list()
    return [(stage, latest(scores(runner, stage.key, jobs)) if stage.built else None) for stage in STAGES]
