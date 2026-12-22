"""Gold specs for C05's four prompts (LDR-0065 decision 4 and its addendum): claim points, case points, claim
review and case review, each optimized on its own and all four scored on the final points.

**Labels:** the Verification review workbook (``python -m cfr_v2.evaluation export verification``): each point's
Useful? and Services right?, and per claim (or the case-level check) its Missed checks and What's missing.

**Inputs:** each call unit as the stage builds it (``verification.inputs.claim_call`` / ``case_call``), from the
committed claim set, routing and Pass 1 baseline of the run the review was exported from, with the evidence
services its verification set was made with and the procedure sections its routing searched.

**Program:** the unit as the stage runs it: the draft, its review, the review applied (``build.apply_review``) and
the points checked (``build.check_points``). Only the prompt being optimized is a parameter; the others run at
their current instructions. Two model calls an example.

**Metric:** the final points are matched to the reviewed ones by question (content words in common, one to one,
best first). A point judged useful and kept scores 1, or 0.5 when the reviewer said its services were wrong and
they are the same; one judged not useful and dropped scores 1. Each missed check counts against the prompt until a
new point's question is found in "What's missing". A new point matching nothing judged is counted, never scored.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import dspy

from .gold import GoldExample, GoldSet, Score
from .review import reviewed

STAGE, POINTS, CLAIMS = "verification", "points", "claims"
SAME_QUESTION = 0.5  # share of content words two questions have in common to be the same check
MISSED_WORDS = 0.6  # of a new question's words, found in "What's missing"
USEFUL = ("Y", "Partly")


@dataclass(frozen=True)
class Reviewed:
    question: str
    services: frozenset[str]
    useful: bool | None  # None: nobody judged it
    services_right: str | None = None  # "Y", "Partly", "N" or None


@dataclass(frozen=True)
class Label:
    points: tuple[Reviewed, ...]
    missed: int = 0
    missed_words: str = ""


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) >= 4}


def _similarity(one: str, other: str) -> float:
    a, b = _words(one), _words(other)
    return len(a & b) / len(a | b) if a | b else 0.0


def _match(old: Sequence[Reviewed], new: Sequence[dict]) -> dict[int, int]:
    """Old index -> new index, one to one, the most similar questions first."""
    pairs = sorted(
        (
            (_similarity(o.question, n.get("question") or ""), i, j)
            for i, o in enumerate(old)
            for j, n in enumerate(new)
        ),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    out: dict[int, int] = {}
    used: set[int] = set()
    for score, i, j in pairs:
        if score < SAME_QUESTION:
            break
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


class _Hidden:
    """Holds the predictors not being optimized: DSPy never looks inside a plain object."""

    def __init__(self, verifier) -> None:
        self.verifier = verifier


class Planner(dspy.Module):
    """One call unit as the stage runs it, with only ``focus`` (``claim``, ``case``, ``review_claim`` or
    ``review_case``) a parameter."""

    def __init__(self, registry, focus: str) -> None:
        from cfr_v2.verification.program import Verifier

        super().__init__()
        verifier = Verifier([s.service_id for s in registry.services])
        self.focus, self.registry, self.services = focus, registry, verifier.services
        setattr(self, focus, getattr(verifier, focus))
        self._rest = _Hidden(verifier)

    def _predictor(self, name: str):
        return getattr(self, name) if name == self.focus else getattr(self._rest.verifier, name)

    def forward(self, *, origin_ids, section_ids=None, must_cover=(), required=None, **fields: str) -> dspy.Prediction:
        from cfr_v2.contracts import CheckKind
        from cfr_v2.verification.build import apply_review, check_points, draft_shown
        from cfr_v2.verification.program import RULES, case_signature, claim_signature, review_signature

        if getattr(self, self.focus).signature.instructions.count(RULES) != 1:
            return dspy.Prediction(points=[], rules_changed=True)  # LDR-0065 A1: scored 0, whatever it would plan
        claim = section_ids is not None
        drafter = self._predictor("claim" if claim else "case")
        reviewer = self._predictor("review_claim" if claim else "review_case")
        if claim:
            signature = claim_signature(self.services, origin_ids, section_ids, drafter.signature.instructions)
        else:
            signature = case_signature(self.services, origin_ids, drafter.signature.instructions)
        draft = list(drafter(signature=signature, **fields).points or ())
        ids, shown = draft_shown(draft)
        signature = review_signature(self.services, origin_ids, section_ids, ids, reviewer.signature.instructions)
        operations = list(reviewer(signature=signature, draft=shown, **fields).operations or ())
        points, _ = apply_review(draft, operations)
        checked = check_points(
            points,
            self.registry,
            origin_ids=origin_ids,
            section_ids=section_ids or (),
            must_cover=must_cover,
            required={k: CheckKind(v) for k, v in (required or {}).items()},
        )
        return dspy.Prediction(points=checked.points)


@dataclass
class VerificationSpec:
    prompt_id: str
    predictor: str
    review_stage: str = STAGE
    _registries: dict = field(default_factory=dict)

    @property
    def claim(self) -> bool:
        return self.predictor in ("claim", "review_claim")

    def read(self, paths: Sequence[Path], ctx) -> GoldSet:
        from cfr_v2.evaluation.verification import CASE_LEVEL

        points = reviewed(STAGE, POINTS, paths, lambda r: r["Useful? (Y/Partly/N)"] is not None)
        units = reviewed(STAGE, CLAIMS, paths, lambda r: r["Missed checks"] is not None)
        gold = GoldSet(problems=[*points.problems, *units.problems])
        runs: dict[str, str] = {}  # one run per case: the first given
        by_unit: dict[tuple[str, str], tuple[list, list]] = {}
        for kind, rows in ((0, points.rows), (1, units.rows)):
            for found in rows:
                if runs.setdefault(found.case_no, found.run_id) != found.run_id:
                    gold.problems.append(f"{found.case_no}: reviewed from two runs; the first given is used")
                    continue
                unit = found.row["Claim"] or ""
                if (unit == CASE_LEVEL) == self.claim:
                    continue  # the other kind of call
                by_unit.setdefault((found.run_id, unit), ([], []))[kind].append(found)
        for (run_id, unit), (point_rows, unit_rows) in by_unit.items():
            case_no = (point_rows or unit_rows)[0].case_no
            try:
                inputs, label = self._example(ctx, run_id, unit, point_rows, unit_rows)
            except LookupError as exc:
                gold.problems.append(f"{case_no}: {exc}")
                continue
            if any(p.useful is not None for p in label.points) or label.missed:
                gold.examples.append(GoldExample(case_no, inputs, label))
        return gold

    def _example(self, ctx, run_id: str, unit: str, point_rows, unit_rows):
        from cfr_v2.contracts import (
            REQUIRED_CHECK,
            BaselineProfile,
            ClaimRoutingOutcome,
            ClaimSetRevision,
            RoutingResult,
            VerificationSet,
        )
        from cfr_v2.evaluation.selection import ordered_claims
        from cfr_v2.procedures import corpus_passages
        from cfr_v2.verification.context import services_catalogue
        from cfr_v2.verification.inputs import (
            SERVICE_KIND,
            case_call,
            case_level_items,
            claim_call,
            section_texts,
            services_input,
        )

        verification, ref = ctx.committed(run_id, "c05.verification", VerificationSet)
        claim_set, _ = ctx.committed(run_id, "c02.pass2", ClaimSetRevision)
        routing, _ = ctx.committed(run_id, "c04.routing", RoutingResult)
        if verification is None or claim_set is None or routing is None:
            raise LookupError("its run has no committed verification, claims and routing")
        if any(f.result_ref and f.result_ref != ref for f in (*point_rows, *unit_rows)):
            raise LookupError("C05 ran again for its run since the export")
        if verification.evidence_services_version != ctx.release.evidence_services:
            raise LookupError("its points were planned with other evidence services than the current release's")
        registry = self._registry(ctx, verification.evidence_services_version)
        services, catalogue = services_input(registry), services_catalogue(registry, SERVICE_KIND)
        request_ref = ctx.request_ref(run_id)
        request = ctx.request(request_ref) if request_ref else None
        baseline = (
            BaselineProfile.model_validate_json(ctx.get(request.baseline_ref))
            if request is not None and request.baseline_ref
            else None
        )
        required = {r.request_id: REQUIRED_CHECK["request"].value for r in claim_set.requests} | {
            s.statement_id: REQUIRED_CHECK[s.kind.value].value for s in claim_set.agent_statements
        }
        if self.claim:
            number = {
                f"C{i}": c.get("claim_id") for i, c in enumerate(ordered_claims(claim_set.model_dump(mode="json")), 1)
            }
            claim_id = number.get(unit.split(":", 1)[0])
            routed = next(
                (r for r in routing.claims if r.claim_id == claim_id and r.outcome is ClaimRoutingOutcome.ROUTED), None
            )
            if routed is None:
                raise LookupError(f"{unit.split(':', 1)[0]} isn't a routed claim of its run")
            if ctx.catalog.sha256 != verification.verticals_sha256:
                raise LookupError("the current release's verticals aren't the ones its points were planned with")
            sections = (
                section_texts(corpus_passages(ctx.store, routing.procedures_ref)) if routing.procedures_ref else {}
            )
            call = claim_call(
                claim_set, routed, ctx.catalog.part(routed.candidates[0].vertical_id), sections, services,
                baseline=baseline, catalogue=catalogue,
            )  # fmt: skip
            inputs = {"origin_ids": list(call.origin_ids), "section_ids": list(call.section_ids),
                      "must_cover": list(call.linked), "required": required, **call.pack.fields}  # fmt: skip
            mine = [p for p in verification.points if p.claim_id == claim_id]
        else:
            items = case_level_items(claim_set, routing)
            if not items:
                raise LookupError("its run has no case-level check")
            call = case_call(claim_set, items, services, baseline=baseline, catalogue=catalogue)
            inputs = {"origin_ids": list(call.origin_ids), "must_cover": list(call.origin_ids),
                      "required": required, **call.pack.fields}  # fmt: skip
            mine = [p for p in verification.points if p.claim_id is None]
        answers = {(f.row["Point"] or "").split("\n", 1)[0]: f.row for f in point_rows}  # "v3\nalso C2" when shared
        points = tuple(
            Reviewed(
                p.question,
                frozenset(p.services),
                answers[p.point_id]["Useful? (Y/Partly/N)"] in USEFUL if p.point_id in answers else None,
                answers[p.point_id]["Services right? (Y/Partly/N)"] if p.point_id in answers else None,
            )
            for p in mine
        )
        row = unit_rows[0].row if unit_rows else None
        label = Label(
            points, int(row["Missed checks"] or 0) if row else 0, (row["What's missing"] or "") if row else ""
        )
        return inputs, label

    def _registry(self, ctx, version: str):
        from cfr_v2.registry.evidence_services import load_services

        if version not in self._registries:
            self._registries[version] = load_services(version, ctx.root / "registry")
        return self._registries[version]

    def program(self, ctx) -> dspy.Module:
        from cfr_v2.registry.evidence_services import load_services

        services = ctx.release.evidence_services
        if not services:
            raise ValueError(f"release {ctx.release.release_id} pins no evidence services")
        return Planner(load_services(services, ctx.root / "registry"), self.predictor)

    def metric(self, label: Label, prediction: dspy.Prediction) -> Score:
        if getattr(prediction, "rules_changed", False):
            return Score(0.0, "The RULES section changed: keep it word for word and change only the words around it.")
        new = [p for p in (getattr(prediction, "points", None) or ()) if isinstance(p, dict)]
        pairs = _match(label.points, new)
        points, total, judged, unjudged = 0.0, label.missed, 0, 0
        lost = kept_wrong = services = 0
        for i, old in enumerate(label.points):
            got = new[pairs[i]] if i in pairs else None
            if old.useful is None:
                unjudged += got is not None
                continue
            total += 1
            judged += got is not None
            if old.useful and got is None:
                lost += 1
            elif old.useful:
                same = frozenset(got.get("services") or ()) == old.services
                if old.services_right == "N" and same:
                    points += 0.5
                    services += 1
                else:
                    points += 1.0
            elif got is None:
                points += 1.0  # not useful, and dropped
            else:
                kept_wrong += 1
        found = 0
        for j, n in enumerate(new):
            if j in pairs.values():
                continue
            mine = _words(n.get("question") or "")
            if (
                found < label.missed
                and len(mine) >= 2
                and len(mine & _words(label.missed_words)) >= MISSED_WORDS * len(mine)
            ):
                found += 1
                judged += 1
            else:
                unjudged += 1
        points += found
        notes = [
            text.format(n)
            for n, text in (
                (lost, "points the reviewer found useful lost: {}"),
                (kept_wrong, "points the reviewer found not useful kept: {}"),
                (services, "points kept with the services the reviewer said were wrong: {}"),
                (label.missed - found, "checks the reviewer says were missed still missing: {}"),
            )
            if n
        ]
        score = points / total if total else 1.0
        return Score(score, "; ".join(notes) or "Every reviewed point right.", judged, unjudged)


SPECS = tuple(VerificationSpec(f"c05.verification:{p}", p) for p in ("claim", "case", "review_claim", "review_case"))

__all__ = ["SPECS", "Label", "Planner", "Reviewed", "VerificationSpec"]
