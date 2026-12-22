"""Gold spec for C04 routing (LDR-0027, labelled from its review since LDR-0065; the router is LDR-0020's).

**Labels:** the Routing review workbook (``python -m cfr_v2.evaluation export routing``). A reviewed claim's
right answer is the evaluation's own truth: C04's vertical (or outcome) when every row of the claim is marked
correct, else the correct vertical the reviewer gave, from the current release's definitions or UNMAPPED /
NO_ELIGIBLE_VERTICAL.

**Inputs:** the claim and **the same sections**, frozen: rebuilt from the procedure snapshot the routing of the
row's run searched, so the router is optimized on its own and retrieval stays out of scope.

**Metric:** 1 when the outcome and vertical match the label, else 0; feedback names both.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import dspy

from .gold import GoldExample, GoldSet, Score
from .review import Reviewed, reviewed

OUTCOMES = ("UNMAPPED", "NO_ELIGIBLE_VERTICAL")
STAGE, SHEET = "routing", "routing"


@dataclass(frozen=True)
class Label:
    correct: str  # a vertical id, UNMAPPED or NO_ELIGIBLE_VERTICAL


class RoutingSpec:
    prompt_id = "c04.routing"
    review_stage = STAGE

    def read(self, paths: Sequence[Path], ctx) -> GoldSet:
        from cfr_v2.contracts import ClaimSetRevision, RoutingResult
        from cfr_v2.evaluation.routing import Claim
        from cfr_v2.evaluation.workbook import text
        from cfr_v2.routing.router import ClaimInput, claim_inputs

        rows = reviewed(STAGE, SHEET, paths, lambda r: r["Correct? (Y/N)"] is not None)
        gold = GoldSet(problems=rows.problems)
        allowed = {*ctx.catalog.ids, *OUTCOMES}
        labelled: dict[tuple[str, str], str] = {}  # one example per case and claim, whichever runs they came from
        claims: dict[tuple[str, str], list[Reviewed]] = {}
        for found in rows.rows:  # a claim routed to two verticals has two rows
            claims.setdefault((found.run_id, found.row["Claim"] or ""), []).append(found)
        for (run_id, statement), found in claims.items():
            case_no, line = found[0].case_no, found[0].row.line
            claim = Claim([f.row for f in found])
            right = claim.right
            if not claim.correct and right == claim.routed:
                gold.problems.append(f"{case_no}: {SHEET} row {line}: marked N but given the vertical it was routed to")
                continue
            if right is None:
                gold.problems.append(f"{case_no}: {SHEET} row {line}: marked N with no correct vertical given")
                continue
            if right not in allowed:
                gold.problems.append(f"{case_no}: {SHEET} row {line}: {right!r} isn't a current vertical")
                continue
            routing, ref = ctx.committed(run_id, "c04.routing", RoutingResult)
            claim_set, _ = ctx.committed(run_id, "c02.pass2", ClaimSetRevision)
            if routing is None or claim_set is None:
                gold.problems.append(f"{case_no}: its run has no committed routing result")
                continue
            if found[0].result_ref and ref != found[0].result_ref:
                gold.problems.append(f"{case_no}: {SHEET} row {line}: its run was routed again since the export")
                continue
            if routing.is_stale(claim_set.claim_set_hash) or not routing.procedures_ref:
                gold.problems.append(f"{case_no}: its routing is for an older claim set, or names no snapshot")
                continue
            inputs = {c.claim_id: c for c in ClaimInput.from_claim_set(claim_set)}
            shown = {c.claim_id: text(c.statement) or c.claim_id for c in claim_set.claims}  # as the export wrote it
            matched = [r for r in routing.claims if shown.get(r.claim_id, r.claim_id) == statement]
            if len(matched) != 1 or matched[0].claim_id not in inputs:
                gold.problems.append(f"{case_no}: {SHEET} row {line}: its claim isn't one of the run's, once")
                continue
            sections = self._sections(ctx, routing.procedures_ref, matched[0].sections_seen)
            if sections is None:
                gold.problems.append(f"{case_no}: {SHEET} row {line}: a section it was shown isn't in its snapshot")
                continue
            if (case_no, statement) in labelled:
                if labelled[case_no, statement] != right:
                    gold.problems.append(
                        f"{case_no}: {SHEET} row {line}: another review of the claim says otherwise; the first is used"
                    )
                continue
            labelled[case_no, statement] = right
            example_inputs = claim_inputs(inputs[matched[0].claim_id], sections) | {
                "section_ids": [s.section_id for s in sections]
            }
            gold.examples.append(GoldExample(case_no, example_inputs, Label(right)))
        return gold

    @staticmethod
    def _sections(ctx, procedures_ref: str, cited_sections):
        """The sections the router was shown, rebuilt from its snapshot; None when one is gone."""
        from cfr_v2.contracts import ProcedureHit
        from cfr_v2.routing.router import Section

        passages = ctx.passages(procedures_ref)
        sections = []
        for n, cited in enumerate(cited_sections, start=1):
            p = passages.get((cited.source_sha256, cited.section_index, cited.part))
            if p is None:
                return None
            hit = ProcedureHit(
                procedure_name=p.document.name,
                file_name=p.document.file_name,
                source_sha256=p.document.source_sha256,
                annual_review_date=p.document.annual_review_date,
                monthly_revision_date=p.document.monthly_revision_date,
                section_index=p.section.index,
                section_title=p.section.title,
                part=p.section.part,
                page_start=p.section.page_start,
                page_end=p.section.page_end,
                text=p.section.text,
                rank=n,
            )
            sections.append(Section(f"S{n}", hit))
        return sections

    def program(self, ctx) -> dspy.Module:
        from cfr_v2.routing.router import Router

        return Router(ctx.catalog)

    def metric(self, label: Label, prediction: dspy.Prediction) -> Score:
        answer = prediction.routing
        outcome = str(getattr(answer, "outcome", "") or "")
        vertical = getattr(answer, "vertical", None)
        got = vertical if outcome == "ROUTED" else outcome
        if got == label.correct:
            return Score(1.0, "Right.")
        return Score(0.0, f"Answered {got or 'nothing'}; the right answer is {label.correct}.")


SPEC = RoutingSpec()

__all__ = ["SPEC", "Label", "RoutingSpec"]
