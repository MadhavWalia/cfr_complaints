"""Gold spec for C02 Pass 2 (LDR-0027, labelled from its review since LDR-0065): claims from Pass 1's items.

**Labels:** the Pass 2 review workbook (``python -m cfr_v2.evaluation export pass2``): the claims the run's
Pass 2 made, numbered C1, C2, … as the review numbers them, each with the reviewer's verdict, grouping, account
and event window answers, and the case's missed claims.

**Inputs:** exactly what the stage sends: Pass 1's texts and links, the customer's accounts from the baseline,
the received date (``pass2.program_inputs``), from the committed Pass 1 result and the request of the run the
review was exported from.

**Metric** (LDR-0065 §3): new claims are matched to the reviewed ones by the allegations they group (Jaccard ≥
0.5, greedily). A claim judged right and kept scores 1, half of it on the account and window the reviewer
confirmed; one judged wrong (not a real claim, or grouped wrongly) scores 1 when dropped, or regrouped. Each
missed claim counts against the prompt: the review gives no words a new claim could be matched to. A new claim
matching nothing judged is counted, never scored. Feedback names counts and the fields that disagreed.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import dspy

from .gold import GoldExample, GoldSet, Score
from .review import reviewed

MATCH = 0.5
STAGE, CLAIMS, CASES = "pass2", "claims", "cases"
RIGHT = ("Y", "Partly")


@dataclass(frozen=True)
class GoldClaim:
    allegations: frozenset[str]
    about_an_account: bool
    window: tuple[str | None, str | None]
    time_quality: str


@dataclass(frozen=True)
class ReviewedClaim:
    claim: GoldClaim  # as the run's Pass 2 made it
    right: bool | None  # None: nobody judged it
    regroup: bool = False  # the reviewer says it should be split, or merged
    split: bool = False  # split rather than merged
    account: str | None = None  # "Y", "N", "Not about an account" or None
    window: str | None = None  # "Y", "N", "Can't tell" or None


@dataclass(frozen=True)
class Label:
    claims: tuple[ReviewedClaim, ...]
    missed: int = 0
    # What the stage's own corrections need (``build_claim_set``), so a prediction is judged as the stage keeps it
    pass1: object = None  # Pass1Result
    baseline: object = None  # BaselineProfile | None
    baseline_ref: str | None = None
    received: dt.date | None = None
    taxonomy: object = None
    run_id: str = ""


class Pass2Spec:
    prompt_id = "c02.pass2"
    review_stage = STAGE

    def read(self, paths: Sequence[Path], ctx) -> GoldSet:
        from cfr_v2.contracts import BaselineProfile, ClaimSetRevision, Pass1Result
        from cfr_v2.selection.selector import claim_order
        from cfr_v2.understanding.handler import received_date
        from cfr_v2.understanding.pass2 import program_inputs

        claim_rows = reviewed(STAGE, CLAIMS, paths, lambda r: r["Claim correct? (Y/Partly/N)"] is not None)
        case_rows = reviewed(STAGE, CASES, paths, lambda r: r["Missed claims"] is not None)
        gold = GoldSet(problems=[*claim_rows.problems, *case_rows.problems])
        runs: dict[str, str] = {}  # one run per case: the first given
        by_run: dict[str, tuple[list, list]] = {}
        for kind, rows in ((0, claim_rows.rows), (1, case_rows.rows)):
            for found in rows:
                if runs.setdefault(found.case_no, found.run_id) != found.run_id:
                    gold.problems.append(f"{found.case_no}: reviewed from two runs; the first given is used")
                    continue
                by_run.setdefault(found.run_id, ([], []))[kind].append(found)
        for run_id, (claims, cases) in by_run.items():
            case_no = (claims or cases)[0].case_no
            claim_set, ref = ctx.committed(run_id, "c02.pass2", ClaimSetRevision)
            pass1, _ = ctx.committed(run_id, "c02.pass1", Pass1Result)
            request_ref = ctx.request_ref(run_id)
            if claim_set is None or pass1 is None or request_ref is None:
                gold.problems.append(f"{case_no}: its run has no committed Pass 1 and Pass 2 results")
                continue
            if any(f.result_ref and f.result_ref != ref for f in (*claims, *cases)):
                gold.problems.append(f"{case_no}: Pass 2 ran again for its run since the export")
                continue
            made_from = [(a.allegation_id, a.text) for a in claim_set.allegations]
            if made_from != [(a.allegation_id, a.text) for a in pass1.allegations]:
                gold.problems.append(f"{case_no}: its Pass 1 result isn't the one its claims were made from")
                continue
            ordered = claim_order(claim_set)
            answers = {f.row["Claim no"]: f.row for f in claims}
            judged = tuple(_reviewed(c, answers.get(f"C{i}")) for i, c in enumerate(ordered, start=1))
            missed = int(cases[0].row["Missed claims"] or 0) if cases else 0
            if not any(c.right is not None for c in judged) and not missed:
                continue
            request = ctx.request(request_ref)
            baseline = (
                BaselineProfile.model_validate_json(ctx.get(request.baseline_ref)) if request.baseline_ref else None
            )
            received = received_date(ctx.store, request, baseline)
            label = Label(judged, missed, pass1, baseline, request.baseline_ref, received, ctx.taxonomy, run_id)
            gold.examples.append(GoldExample(case_no, program_inputs(pass1, baseline, received), label))
        return gold

    def program(self, ctx) -> dspy.Module:
        from cfr_v2.understanding.pass2 import Pass2

        return Pass2(ctx.taxonomy)

    def metric(self, label: Label, prediction: dspy.Prediction) -> Score:
        from cfr_v2.selection.selector import claim_order
        from cfr_v2.understanding.pass2 import build_claim_set

        put_back: set[int] = set()  # claims the stage made for allegations the prediction left out
        if label.pass1 is None:  # a label made without the stage's inputs: the claims as the model wrote them
            predicted = [_from_prediction(c) for c in (prediction.claims or [])]
        else:  # as the stage keeps them: its corrections made, as they were for the claims reviewed
            built = build_claim_set(
                label.pass1,
                prediction.claims or [],
                getattr(prediction, "other_checks", None) or [],
                run_id=label.run_id or "optimize",
                baseline=label.baseline,
                baseline_ref=label.baseline_ref,
                received=label.received,
                taxonomy=label.taxonomy,
            )
            predicted = [_reviewed(c, None).claim for c in claim_order(built)]
            left_out = {f.ref for f in built.findings if f.issue.value == "UNCOVERED_ALLEGATION"}
            put_back = {j for j, c in enumerate(predicted) if c.allegations and c.allegations <= left_out}
        # A claim to split or merge is judged on how its allegations were regrouped, not by a one-to-one match:
        # a proper split or merge never matches it one to one
        plain = [i for i, c in enumerate(label.claims) if not (c.right and c.regroup)]
        pairs = {plain[g]: p for g, p in _match([label.claims[i].claim for i in plain], predicted)}
        regrouping = {  # the new claims each claim to regroup is judged by
            i: [j for j, n in enumerate(predicted) if n.allegations & c.claim.allegations]
            for i, c in enumerate(label.claims)
            if c.right and c.regroup
        }
        judged_new = {j for touching in regrouping.values() for j in touching}
        used = set(pairs.values()) | judged_new
        points, total, judged, unjudged = 0.0, label.missed, 0, 0
        wrong = {"lost": 0, "kept wrong": 0, "account": 0, "window": 0, "not regrouped": 0}
        for i, reviewed_claim in enumerate(label.claims):
            if reviewed_claim.right and reviewed_claim.regroup:
                total += 1
                touching = regrouping[i]
                judged += bool(touching)
                if _regrouped(reviewed_claim, [predicted[j] for j in touching]):
                    points += 1.0
                else:
                    wrong["not regrouped"] += 1
                continue
            got = predicted[pairs[i]] if i in pairs else None
            if reviewed_claim.right is None:
                unjudged += got is not None and pairs[i] not in judged_new  # judged once, as a regrouping
                continue
            total += 1
            judged += got is not None
            if reviewed_claim.right and got is None:
                wrong["lost"] += 1
            elif reviewed_claim.right:
                checks = _checks(reviewed_claim, got)
                for name, ok in checks:
                    wrong[name] += not ok
                points += 0.5 + 0.5 * sum(ok for _, ok in checks) / len(checks) if checks else 1.0
            elif got is None or pairs[i] in put_back:
                points += 1.0  # not a real claim, and dropped (the stage putting its allegation back aside)
            else:
                wrong["kept wrong"] += 1
        unjudged += len(predicted) - len(used)
        said = {
            "lost": "claims the reviewer judged right lost: {}",
            "kept wrong": "claims the reviewer judged wrong kept: {}",
            "not regrouped": "claims not split or merged as the reviewer asked: {}",
            "account": "account unlike the one the reviewer confirmed on {} claims",
            "window": "window unlike the one the reviewer confirmed on {} claims",
        }
        notes = [said[name].format(n) for name, n in wrong.items() if n]
        if label.missed:
            notes.append(f"{label.missed} claims the reviewer says were missed")
        score = points / total if total else 1.0
        return Score(score, "; ".join(notes) or "Every reviewed claim right.", judged, unjudged)


def _reviewed(claim, row) -> ReviewedClaim:
    from cfr_v2.contracts import AccountResolution

    made = GoldClaim(
        frozenset(claim.allegation_ids),
        claim.account_resolution is not AccountResolution.NOT_APPLICABLE,
        (_iso(claim.event_window_start), _iso(claim.event_window_end)),
        claim.time_quality.value if claim.time_quality else "",
    )
    if row is None:
        return ReviewedClaim(made, None)
    grouping = row["Grouping"]
    return ReviewedClaim(
        made,
        row["Claim correct? (Y/Partly/N)"] in RIGHT,
        grouping not in (None, "Right"),
        grouping == "Should be split",
        row["Account right?"],
        row["Event window right?"],
    )


def _regrouped(reviewed_claim: ReviewedClaim, touching: list[GoldClaim]) -> bool:
    """Regrouped as the reviewer asked: split into two or more claims within it, or merged into a larger one."""
    mine = reviewed_claim.claim.allegations
    if reviewed_claim.split:
        return len(touching) >= 2 and all(n.allegations < mine for n in touching)
    return any(n.allegations > mine for n in touching)


def _checks(reviewed_claim: ReviewedClaim, got: GoldClaim) -> list[tuple[str, bool]]:
    """What the reviewer confirmed of the claim, against the new claim: only what they could say."""
    made, out = reviewed_claim.claim, []
    if reviewed_claim.account == "Y":
        out.append(("account", got.about_an_account == made.about_an_account))
    elif reviewed_claim.account == "Not about an account":
        out.append(("account", not got.about_an_account))
    if reviewed_claim.window == "Y":
        out.append(("window", got.window == made.window))
    return out


def _iso(value) -> str | None:
    return value.isoformat() if value else None


def _date(text: str | None) -> str | None:
    if not text:
        return None
    try:
        return dt.date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        return None


def _from_prediction(claim) -> GoldClaim:
    return GoldClaim(
        frozenset(getattr(claim, "allegation_ids", None) or ()),
        bool(getattr(claim, "about_an_account", True)),
        (_date(getattr(claim, "event_window_start", None)), _date(getattr(claim, "event_window_end", None))),
        str(getattr(claim, "time_quality", "") or ""),
    )


def _match(gold: list[GoldClaim], predicted: list[GoldClaim]) -> list[tuple[int, int]]:
    """Gold index -> predicted index, one-to-one, by the overlap of the allegations they group."""
    pairs = sorted(
        ((_jaccard(g.allegations, p.allegations), i, j) for i, g in enumerate(gold) for j, p in enumerate(predicted)),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    used_g, used_p, out = set(), set(), []
    for score, i, j in pairs:
        if score < MATCH:
            break
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            out.append((i, j))
    return out


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


SPEC = Pass2Spec()

__all__ = ["SPEC", "GoldClaim", "Label", "Pass2Spec", "ReviewedClaim"]
