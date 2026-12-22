"""Gold spec for C08's reading (LDR-0065; the reading is LDR-0062's).

**Labels:** the Coverage review workbook (``python -m cfr_v2.evaluation export coverage``). A reviewed point's
right outcome is C08's when the reviewer says it is right, else the outcome they gave. A point C08 couldn't
judge (UNAVAILABLE) is left out: nothing was read, so it says nothing of the prompt.

**Inputs:** each call the reading made, rebuilt as the worker builds them (``coverage.reading_calls``) from the
run's committed plan, evidence index and results: the first reading of each claim over the first search's
sections; then, for the points searched again that got new sections, the second reading over both searches'
sections, with the claim's other points shown but not asked. One example is one call. A point is labelled in the
call its outcome came from; the call's other points, and those records settle, are asked as they were and never
scored. The run's report must be the one exported.

**Metric:** per labelled point of the call, the outcome the stage would make of the answer: NO is NOT_FOUND;
ANSWERS or PARTLY need a quote the stage finds (its own check, ``coverage.found_quotes``), else there is no answer;
an answer only partly shown is PARTIAL. 1 for the right outcome; 0.5 for PARTIAL against NOT_FOUND, as both
leave the point open and careful readers disagree there; 0 across answered and open. The example's score is the
mean over its labelled points.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import dspy

from .gold import GoldExample, GoldSet, Score
from .review import reviewed

STAGE, SHEET = "coverage", "points"
OPEN = frozenset({"PARTIAL", "NOT_FOUND"})


@dataclass(frozen=True)
class Label:
    outcomes: Mapping[str, str]  # point id -> the right outcome, for the call's reviewed points
    sections: Mapping[str, str]  # section id -> its text, to check the quotes as the stage does
    unjudged: int = 0  # points of the call nobody reviewed: asked, never scored


class CoverageSpec:
    prompt_id = "c08.coverage"
    review_stage = STAGE

    def read(self, paths: Sequence[Path], ctx) -> GoldSet:
        from cfr_v2.evaluation.coverage import OUTCOMES, RIGHT, SHOULD

        rows = reviewed(STAGE, SHEET, paths, lambda r: r[RIGHT] is not None)
        gold = GoldSet(problems=rows.problems)
        runs: dict[str, tuple[str, str, dict[str, str]]] = {}  # run -> (case no, report ref, point -> outcome)
        seen: dict[str, set[str]] = {}  # run -> every point a reviewer answered, used as a label or not
        labelled: dict[tuple[str, str, str], str] = {}  # one label per case and question, whichever runs they came from
        for found in rows.rows:
            r, point_id = found.row, found.row["Point"] or ""
            seen.setdefault(found.run_id, set()).add(point_id)
            said = (r["C08 says"] or "").split(" ", 1)[0]
            if said not in OUTCOMES:  # UNAVAILABLE: nothing was read
                continue
            right = said if r[RIGHT] == "Y" else r[SHOULD]
            if right is None:
                gold.problems.append(f"{found.case_no}: {SHEET} row {r.line}: marked N with no right outcome given")
                continue
            if r[RIGHT] == "N" and right == said:
                gold.problems.append(f"{found.case_no}: {SHEET} row {r.line}: marked N but given the outcome C08 gave")
                continue
            same = (
                found.case_no,
                point_id,
                r["Question"] or "",
            )  # ids are per run: the same id may ask another question
            if same in labelled:
                if labelled[same] != right:
                    gold.problems.append(
                        f"{found.case_no}: {SHEET} row {r.line}: another review of {point_id} says otherwise; the first is used"
                    )
                continue
            labelled[same] = right
            runs.setdefault(found.run_id, (found.case_no, found.result_ref, {}))[2][point_id] = right
        for run_id, (case_no, exported, outcomes) in runs.items():
            try:
                calls = self._calls(ctx, run_id, case_no, exported)
            except LookupError as exc:
                gold.problems.append(f"{case_no}: {exc}")
                continue
            for ids, inputs, scored, settled in calls:
                labels = {i: outcomes[i] for i in ids if i in outcomes and i in scored}
                if not labels:
                    continue
                sections = {s["id"]: s["text"] for s in json.loads(inputs["sections"])}
                # Nobody reviewed: asked, decided by the reading, and answered by no reviewer anywhere
                unjudged = sum(1 for i in ids if i not in seen.get(run_id, set()) and i not in settled)
                gold.examples.append(GoldExample(case_no, inputs, Label(labels, sections, unjudged)))
        return gold

    @staticmethod
    def _calls(
        ctx, run_id: str, case_no: str, exported: str
    ) -> list[tuple[tuple[str, ...], dict[str, str], set[str], set[str]]]:
        """Every call the run's reading made, with the points each may be scored on, rebuilt from its committed
        results as the worker made them (``runtime.coverage_exec``)."""
        from cfr_v2.contracts import (
            Classification,
            CoverageReport,
            CoverageResult,
            EvidenceIndex,
            EvidenceResult,
            PlanningResult,
            PointOutcome,
            RevisedPlan,
            TaskKind,
            VerificationSet,
        )
        from cfr_v2.coverage import Retrieved, Subject, gather, judge_records, reading_calls
        from cfr_v2.coverage.again import new_sections

        def load(ref, contract):
            return contract.model_validate_json(ctx.get(ref, Classification.INTERNAL))

        report, report_ref = ctx.committed(run_id, "c08.coverage", CoverageReport)
        planning, _ = ctx.committed(run_id, "c05.planning", PlanningResult)
        if report is None or planning is None:
            raise LookupError("its run has no committed coverage report")
        if exported and report_ref != exported:
            raise LookupError("its run was covered again since the export")
        plan, added = planning.plan, set()
        if report.plan_revision:
            revised, _ = ctx.committed(run_id, "plan.revision", RevisedPlan)
            if revised is None or revised.plan.revision != report.plan_revision:
                raise LookupError("the plan revision its report was judged on isn't committed")
            plan, added = revised.plan, set(revised.revision.added_node_ids)
        nodes = {n.node_id: n for n in plan.nodes}
        first, again = [], []
        for entry in load(report.index_ref, EvidenceIndex).entries:
            if entry.node_id not in nodes:
                raise LookupError(f"its index names a retrieval its plan doesn't: {entry.node_id}")
            searched_again = entry.node_id in added
            found = Retrieved(nodes[entry.node_id], load(entry.result_ref, EvidenceResult), searched_again)
            (again if searched_again else first).append(found)
        final = {
            c.point_id: c
            for claim in report.claims
            if claim.result_ref
            for c in load(claim.result_ref, CoverageResult).points
        }
        reread = {i for i, c in final.items() if c.searched_again and new_sections(i, first, again)}
        before = (  # the first round's outcomes: the order the second reading asks in (``again.choose``)
            {
                c.point_id: c
                for claim in report.claims
                for c in _first_round(ctx, run_id, claim.claim_id, CoverageResult, plan)
            }
            if reread
            else {}
        )
        # A point whose second reading was worse kept its first (``again.better``): its outcome came from there
        # ``better`` keeps the first one whole, only adding the second search's sources; a second reading that stood
        # has its own quotes, missing words and follow-up, so it never equals the first in all of them
        kept_first = {i for i in reread if i in before and _same_reading(final[i], before[i])}
        points = load(plan.verification_ref, VerificationSet).points
        calls = []
        for node in (n for n in plan.nodes if n.kind is TaskKind.COVERAGE):
            own = [p for p in points if p.claim_id == node.claim_id]
            if not own:
                continue
            request = next(
                (r.node.request for r in first if r.node.request is not None and r.node.claim_id == node.claim_id),
                None,
            )
            subject = Subject(
                case_id=case_no,
                claim_id=node.claim_id,
                statement=request.statement if request else None,
                vertical=node.vertical_id,
                event_start=request.event_window_start if request else None,
                event_end=request.event_window_end if request else None,
            )

            def scored(evidence, keep):
                """The ids whose outcome this reading decided, and those records settle: never scored, as the stage
                lets records override what it reads."""
                settled = {e.point.point_id for e in evidence if judge_records(e) is not None}
                return {
                    e.point.point_id for e in evidence if e.point.point_id not in settled and keep(e.point.point_id)
                }, settled

            evidence = gather(own, first)
            ok, settled = scored(evidence, lambda i: i not in reread or i in kept_first)
            calls += [(ids, inputs, ok, settled) for ids, inputs in reading_calls(evidence, subject)]
            order = {p.point_id: i for i, p in enumerate(points)}
            to_read = sorted(
                (p for p in own if p.point_id in reread),
                key=lambda p: (
                    getattr(before.get(p.point_id), "outcome", None) is PointOutcome.PARTIAL,
                    order[p.point_id],
                ),
            )
            if to_read:
                everything = [*first, *again]
                shown = gather([p for p in own if p.point_id not in reread], everything)
                evidence = gather(to_read, everything)
                ok, settled = scored(evidence, lambda i: i not in kept_first)
                calls += [(ids, inputs, ok, settled) for ids, inputs in reading_calls(evidence, subject, shown)]
        return calls

    def program(self, ctx) -> dspy.Module:
        from cfr_v2.coverage.program import Reader

        return Reader()

    def metric(self, label: Label, prediction: dspy.Prediction) -> Score:
        given = {}
        for answer in getattr(prediction, "answers", None) or ():
            given.setdefault(str(getattr(answer, "question_id", "")), answer)
        scores, wrong = [], []
        for point_id, right in sorted(label.outcomes.items()):
            got = self._outcome(given.get(point_id), label.sections)
            if got is None:
                scores.append(0.0)
                wrong.append(f"{point_id}: no answer the stage could use (none, or no quote found word for word)")
            elif got == right:
                scores.append(1.0)
            elif {got, right} <= OPEN:
                scores.append(0.5)
                wrong.append(f"{point_id}: said {got}; the right outcome is {right}")
            else:
                scores.append(0.0)
                wrong.append(f"{point_id}: said {got}; the right outcome is {right}")
        score = sum(scores) / len(scores) if scores else 0.0
        feedback = "; ".join(wrong) + "." if wrong else "Every reviewed question right."
        return Score(score, feedback, len(label.outcomes), label.unjudged)

    @staticmethod
    def _outcome(answer, sections: Mapping[str, str]) -> str | None:
        """What the stage makes of an answer, as on its last try; None when it can't use it."""
        from cfr_v2.coverage import found_quotes

        verdict = str(getattr(answer, "verdict", "")) if answer is not None else ""
        if verdict == "NO":
            return "NOT_FOUND"
        if verdict not in ("ANSWERS", "PARTLY"):
            return None
        found, unfound = found_quotes(getattr(answer, "quotes", None), sections)
        if not found:
            return None
        return "ANSWERED" if verdict == "ANSWERS" and not unfound else "PARTIAL"


def _same_reading(final, first) -> bool:
    return final.model_dump(exclude={"sources"}) == first.model_dump(exclude={"sources"})


def _first_round(ctx, run_id: str, claim_id: str | None, model, plan) -> tuple:
    """A claim's coverage result at revision 0, the one the second search replaced."""
    from cfr_v2.contracts import TaskKind

    node = next((n.node_id for n in plan.nodes if n.kind is TaskKind.COVERAGE and n.claim_id == claim_id), None)
    if node is None:
        return ()
    result, _ = ctx.committed(run_id, node, model, revision=0)
    return result.points if result is not None else ()


SPEC = CoverageSpec()

__all__ = ["SPEC", "CoverageSpec", "Label"]
