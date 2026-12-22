"""C05's four prompts optimized from the Verification review (LDR-0065 decision 4 and its addendum): the review's
units rebuilt as the stage built them, the stage's draft, review and checks run, and the final points scored."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from openpyxl import load_workbook

from cfr_v2.llm import FakeModelClient
from cfr_v2.llm.dspy_lm import gateway_lm
from cfr_v2.optimize.spec_verification import SPECS, Label, Planner, Reviewed
from cfr_v2.verification.context import services_catalogue
from cfr_v2.verification.inputs import SERVICE_KIND, case_call, case_level_items, claim_call, services_input
from cfr_v2.verification.run import verify_case
from tests.unit.verification.test_verification import CATALOG, CLAIM_SET, CONTEXT, PASSAGES, REGISTRY, ROUTING, _reply

CLAIM, CASE, REVIEW_CLAIM, _ = SPECS
SNAPSHOT = "sha256:" + "5" * 64
ROUTED = ROUTING.model_copy(update={"procedures_ref": SNAPSHOT})


class Ctx:
    catalog, store, root = CATALOG, None, None

    def __init__(self, results):
        self.results = results
        found = results.get("c05.verification", (None,))[0]
        self.release = SimpleNamespace(evidence_services=found.evidence_services_version if found else None)

    def committed(self, run_id, task, model, revision=None):
        return self.results.get(task, (None, None))

    def request_ref(self, run_id):
        return None


async def _reviewed(tmp_path, monkeypatch):
    """C05 run on the test case, its trial workbook, and a reviewer's answers: C1's v1 useful, v2 not; C1 missed
    one check; the case-level v4 useful."""
    from cfr_v2.evaluation.workbook import read
    from cfr_v2.verification import __main__ as trial

    monkeypatch.setattr("cfr_v2.procedures.corpus_passages", lambda store, ref: PASSAGES)
    monkeypatch.setattr(type(CLAIM), "_registry", lambda self, ctx, version: REGISTRY)
    found = await verify_case(
        CLAIM_SET, ROUTED, "sha256:" + "b" * 64, CONTEXT, gateway_lm(FakeModelClient(responder=_reply), "m")
    )
    path = trial.write_outputs([trial.Outcome("GC-1", "run-1", CLAIM_SET.model_dump(mode="json"), found)], tmp_path,
                               [("Stage", "Verification (C05)")], [s.service_id for s in REGISTRY.services])  # fmt: skip
    book = load_workbook(path)
    points, claims = book["points"], book["claims"]
    col = {c.value: c.column for c in points[1]}
    for line, useful, services in ((2, "Y", "N"), (3, "N", "Y"), (5, "Y", "Y")):
        points.cell(line, col["Useful? (Y/Partly/N)"], useful)
        points.cell(line, col["Services right? (Y/Partly/N)"], services)
    ccol = {c.value: c.column for c in claims[1]}
    claims.cell(2, ccol["Missed checks"], 1)
    claims.cell(2, ccol["What's missing"], "Whether the hold period was explained to the customer")
    book.save(path)
    stamp = next(
        iter(
            read(
                path, __import__("cfr_v2.evaluation", fromlist=["STAGES"]).STAGES["verification"].sheets()
            ).stamps.values()
        )
    )
    ref = stamp.partition(" ")[2] or "ref"
    ctx = Ctx({"c05.verification": (found, ref), "c02.pass2": (CLAIM_SET, "r2"), "c04.routing": (ROUTED, "r4")})
    return path, ctx, found


async def test_claim_units_are_rebuilt_as_the_stage_built_them_and_labelled_by_the_review(tmp_path, monkeypatch):
    path, ctx, _ = await _reviewed(tmp_path, monkeypatch)
    gold = CLAIM.read([path], ctx)
    assert gold.problems == []
    (example,) = gold.examples  # C1: C3 was routed but nobody reviewed it
    call = claim_call(CLAIM_SET, ROUTED.claims[0], CATALOG.part("HOLD"), CONTEXT.sections, services_input(REGISTRY),
                      catalogue=services_catalogue(REGISTRY, SERVICE_KIND))  # fmt: skip
    assert {k: v for k, v in example.inputs.items() if k in call.pack.fields} == call.pack.fields
    assert (example.inputs["origin_ids"], example.inputs["section_ids"]) == (list(call.origin_ids), ["p1", "p2"])
    assert [(p.useful, p.services_right) for p in example.label.points] == [(True, "N"), (False, "Y")]
    assert example.label.missed == 1
    case = CASE.read([path], ctx).examples
    assert len(case) == 1 and [p.useful for p in case[0].label.points] == [True, None]
    items = case_level_items(CLAIM_SET, ROUTED)
    expected = case_call(
        CLAIM_SET, items, services_input(REGISTRY), catalogue=services_catalogue(REGISTRY, SERVICE_KIND)
    )
    assert {k: v for k, v in case[0].inputs.items() if k in expected.pack.fields} == expected.pack.fields
    assert REVIEW_CLAIM.read([path], ctx).examples[0].inputs == example.inputs  # the review is scored on the same unit


async def test_the_planner_runs_the_stages_draft_review_and_checks_with_one_parameter(tmp_path, monkeypatch):
    import dspy

    from cfr_v2.llm.dspy_lm import _ADAPTER, CallBudget, ProgramCall, optimization_lm

    path, ctx, found = await _reviewed(tmp_path, monkeypatch)
    (example,) = CLAIM.read([path], ctx).examples
    planner = Planner(REGISTRY, "review_claim")
    assert [name for name, _ in planner.named_predictors()] == ["review_claim"]

    def reply(request):  # the optimizer's calls share one task id: a review is asked for operations
        if "operations" in ((request.output_schema or {}).get("properties") or {}):
            return {"operations": []}
        return _reply(request)

    client = FakeModelClient(responder=reply)
    call = ProgramCall("optimize.c05.verification:review_claim", "verify-2", "optimization", "test", True)
    with dspy.context(lm=optimization_lm(client, "m", call=call, budget=CallBudget(10)), adapter=_ADAPTER):
        prediction = planner(**example.inputs)
    assert [p["question"] for p in prediction.points] == [p.question for p in found.points if p.claim_id == "c1"]
    assert len(client.requests) == 2  # the draft, then its review
    scored = CLAIM.metric(example.label, prediction)
    # v1 kept with the services the reviewer called wrong (0.5), v2 the reviewer found not useful kept (0), and the
    # missed check still missing (0): of 3
    assert scored.score == pytest.approx(0.5 / 3)
    assert "points the reviewer found not useful kept: 1" in scored.feedback


def test_c05_metric_matches_points_by_question_and_counts_the_rest():
    label = Label(
        (
            Reviewed(
                "What does guidance say about the hold period for payments?", frozenset({"documents.chc"}), True, "Y"
            ),
            Reviewed("Was the refund the customer asked for issued?", frozenset({"structured_data"}), False),
            Reviewed("Did the agent tell the customer about the fee?", frozenset(), None),
        ),
        missed=1,
        missed_words="Whether the hold period was explained to the customer by the agent",
    )
    reworded = {"question": "What does the guidance say about the payment hold period?", "services": ["documents.chc"]}
    explained = {"question": "Was the hold period explained to the customer?", "services": ["historical_calls"]}
    other = {"question": "Which merchant placed the charge on the account?", "services": ["structured_data"]}
    best = CLAIM.metric(label, SimpleNamespace(points=[reworded, explained]))
    assert (best.score, best.judged, best.unjudged) == (1.0, 2, 0)  # kept, dropped, missed one found
    extra = CLAIM.metric(label, SimpleNamespace(points=[reworded, other]))
    assert (extra.score, extra.unjudged) == (pytest.approx(2 / 3), 1)
    assert "checks the reviewer says were missed still missing: 1" in extra.feedback
    assert CLAIM.metric(label, SimpleNamespace(points=[])).score == pytest.approx(1 / 3)  # only the drop is right


async def test_points_planned_with_other_evidence_services_are_left_out(tmp_path, monkeypatch):
    path, ctx, _ = await _reviewed(tmp_path, monkeypatch)
    ctx.release = SimpleNamespace(evidence_services="evidence-services-9")
    gold = CLAIM.read([path], ctx)
    assert gold.examples == [] and gold.problems == [
        "GC-1: its points were planned with other evidence services than the current release's"
    ]


def test_a_candidate_whose_rules_changed_plans_nothing_and_scores_zero():
    planner = Planner(REGISTRY, "claim")
    planner.claim.signature = planner.claim.signature.with_instructions("Plan the checks, with rules of my own.")
    prediction = planner(origin_ids=["a1"], section_ids=[], must_cover=[], required={})  # no model call is made
    scored = CLAIM.metric(Label((Reviewed("q", frozenset(), True),)), prediction)
    assert scored.score == 0.0 and "word for word" in scored.feedback
