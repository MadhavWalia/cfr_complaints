"""Gold spec for C03 primary selection (LDR-0027, labelled from its review since LDR-0065; the definition is
LDR-0018's).

**Labels:** the Selection review workbook (``python -m cfr_v2.evaluation export selection``). A reviewed case's
right answer is the evaluation's own truth: C03's answer when the reviewer said it's correct, else the right
primary they gave (a claim number, Unclear, or No eligible claim). Cases with one claim are left out: the stage
answers them without the model.

**Inputs:** the claims and requests exactly as the stage sends them (``selector_inputs``), from the committed
claim set of the run the row was exported from.

**Metric:** a clear case scores 1 when the selector picks the labelled claim, 0.25 when it answers AMBIGUOUS
with that claim among its candidates, else 0; an unclear case scores 1 for AMBIGUOUS; a case with no eligible
claim scores 1 for NO_ELIGIBLE_CLAIM.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import dspy

from .gold import GoldExample, GoldSet, Score
from .review import reviewed

STAGE, SHEET = "selection", "cases"


@dataclass(frozen=True)
class Label:
    primary: str | None  # the claim id; None when unclear or none is eligible
    unclear: bool
    numbers: tuple[str, ...]  # claim ids in the order shown, for feedback by number
    none: bool = False  # no claim is eligible


class SelectionSpec:
    prompt_id = "c03.primary_selection"
    review_stage = STAGE

    def read(self, paths: Sequence[Path], ctx) -> GoldSet:
        from cfr_v2.contracts import ClaimSetRevision
        from cfr_v2.evaluation.selection import NONE, UNCLEAR, Case
        from cfr_v2.evaluation.stage import lines
        from cfr_v2.evaluation.workbook import text
        from cfr_v2.selection.selector import claim_order, selector_inputs

        rows = reviewed(STAGE, SHEET, paths, lambda r: r["Correct? (Y/N)"] is not None)
        gold = GoldSet(problems=rows.problems)
        labelled: dict[str, Label] = {}  # one example per case, whichever runs its rows came from
        for found in rows.rows:
            r, case_no = found.row, found.case_no
            if r["Decided without the model"] == "Y":
                continue
            truth = Case(r).truth
            if truth is None:
                gold.problems.append(f"{case_no}: {SHEET} row {r.line}: marked N with no right primary given")
                continue
            claim_set, _ = ctx.committed(found.run_id, "c02.pass2", ClaimSetRevision)
            if claim_set is None:
                gold.problems.append(f"{case_no}: its run has no committed claim set")
                continue
            ordered = claim_order(claim_set)
            ids = tuple(c.claim_id for c in ordered)
            shown = text(lines(f"C{i} {c.statement or ''}" for i, c in enumerate(ordered, start=1)))
            if shown != r["Claims"]:  # the claims were committed again since the export: C1 may be another claim
                gold.problems.append(f"{case_no}: {SHEET} row {r.line}: its claims don't match the run's")
                continue
            if truth in (UNCLEAR, NONE):
                label = Label(None, truth == UNCLEAR, ids, none=truth == NONE)
            else:
                n = int(truth[1:]) if truth[1:].isdigit() else 0
                if not 1 <= n <= len(ids):
                    gold.problems.append(f"{case_no}: {SHEET} row {r.line}: {truth} isn't one of its claims")
                    continue
                label = Label(ids[n - 1], False, ids)
            if case_no in labelled:
                if labelled[case_no] != label:
                    gold.problems.append(
                        f"{case_no}: {SHEET} row {r.line}: another row of the case says otherwise; the first is used"
                    )
                continue
            labelled[case_no] = label
            inputs = selector_inputs(claim_set) | {"claim_ids": list(ids)}
            gold.examples.append(GoldExample(case_no, inputs, label))
        return gold

    def program(self, ctx) -> dspy.Module:
        from cfr_v2.selection.selector import Selector

        return Selector()

    def metric(self, label: Label, prediction: dspy.Prediction) -> Score:
        answer = prediction.selection
        status = str(getattr(answer, "status", "") or "")
        chosen = getattr(answer, "claim_id", None)
        candidates = set(getattr(answer, "candidate_claim_ids", None) or ())
        name = {c: f"claim {i}" for i, c in enumerate(label.numbers, start=1)}
        if label.none:
            if status == "NO_ELIGIBLE_CLAIM":
                return Score(1.0, "Right: no claim is eligible.")
            return Score(0.0, "No claim is eligible: answer NO_ELIGIBLE_CLAIM.")
        if label.unclear:
            if status == "AMBIGUOUS":
                return Score(1.0, "Right: the claims are equally central.")
            return Score(
                0.0, f"Chose {name.get(chosen, chosen)}, but the claims are equally central: answer AMBIGUOUS."
            )
        if status == "SELECTED" and chosen == label.primary:
            return Score(1.0, "Right claim.")
        if status == "AMBIGUOUS":
            partial = label.primary in candidates
            return Score(
                0.25 if partial else 0.0,
                f"Answered AMBIGUOUS, but {name[label.primary]} is clearly the main complaint.",
            )
        return Score(0.0, f"Chose {name.get(chosen, chosen)}; the main complaint is {name[label.primary]}.")


SPEC = SelectionSpec()

__all__ = ["SPEC", "Label", "SelectionSpec"]
