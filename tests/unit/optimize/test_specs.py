"""Gold specs for every prompt (LDR-0027 phase 2): templates with frozen inputs, reading filled
workbooks back into examples, the checks a workbook must pass, and each metric."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from openpyxl import load_workbook

from cfr_v2.contracts import (
    ClaimRoutingOutcome,
    Pass1Result,
    ProcedureCitation,
    RoutingResult,
)
from cfr_v2.contracts.routing import ClaimRouting
from cfr_v2.llm import FakeModelClient
from cfr_v2.optimize import session
from cfr_v2.optimize.prompts import BY_ID
from cfr_v2.optimize.spec_pass1 import SPEC as PASS1
from cfr_v2.optimize.spec_pass2 import SPEC as PASS2
from cfr_v2.optimize.spec_routing import SPEC as ROUTING
from cfr_v2.optimize.spec_selection import SPEC as SELECTION
from cfr_v2.optimize.specs import SPECS
from cfr_v2.registry.evidence_sources import load_taxonomy
from cfr_v2.selection.selector import selector_inputs
from cfr_v2.understanding.pass2 import program_inputs
from tests.unit.evaluation.fakes import FakeReader, RoundTrip
from tests.unit.evaluation.fakes import results as ev_results
from tests.unit.evaluation.fakes import run as ev_run
from tests.unit.routing.test_router import CATALOG
from tests.unit.selection.test_selector import ALLEGATIONS, REQUESTS, STATEMENTS, _claim_set

REPO = Path(__file__).resolve().parents[3]
CLAIM_SET = _claim_set()
PASS1_RESULT = Pass1Result(
    case_id="GC-1", program_id="c02.pass1", program_version="pass1-2", transcript_ref="sha256:" + "1" * 64,
    allegations=ALLEGATIONS, requests=REQUESTS, agent_statements=STATEMENTS,
)  # fmt: skip
SNAPSHOT = "sha256:" + "a" * 64


def _passage(doc: int, section: int):
    document = SimpleNamespace(
        name=f"Procedure {doc}", file_name=f"Procedure {doc}.pdf", source_sha256=f"{doc:x}" * 64,
        annual_review_date=None, monthly_revision_date=None,
    )  # fmt: skip
    return SimpleNamespace(
        document=document,
        section=SimpleNamespace(index=section, title=f"{doc}.{section} Section", part=1, page_start=section,
                                page_end=section + 1, text=f"SECTION-TEXT {doc}.{section}"),
    )  # fmt: skip


PASSAGES = {(p.document.source_sha256, p.section.index, 1): p for p in (_passage(1, 1), _passage(2, 4))}


def _citation(p) -> ProcedureCitation:
    return ProcedureCitation(source_sha256=p.document.source_sha256, file_name=p.document.file_name,
                             section_index=p.section.index, part=1, section_title=p.section.title,
                             page_start=p.section.page_start, page_end=p.section.page_end)  # fmt: skip


ROUTING_RESULT = RoutingResult(
    claim_set_hash=CLAIM_SET.claim_set_hash, program_id="c04.routing", program_version="route-1",
    procedures_ref=SNAPSHOT,
    claims=(
        ClaimRouting(claim_id="c1", outcome=ClaimRoutingOutcome.UNMAPPED,
                     sections_seen=tuple(_citation(p) for p in PASSAGES.values())),
        ClaimRouting(claim_id="c2", outcome=ClaimRoutingOutcome.NO_ELIGIBLE_VERTICAL),
    ),
)  # fmt: skip


class FakeContext:
    """Every case number has a run; committed results come from ``results`` by task."""

    def __init__(self, results=None, *, missing=()):
        self.results = results or {
            "c02.pass1": (PASS1_RESULT, "ref-pass1"),
            "c02.pass2": (CLAIM_SET, "ref-claims"),
            "c04.routing": (ROUTING_RESULT, "ref-routing"),
        }
        self.missing = set(missing)
        self.taxonomy = load_taxonomy("evidence-sources-1", REPO / "registry")
        self.catalog = CATALOG
        self.store = None

    def runs(self, case_nos):
        return {c: (f"run-{c}", f"req-{c}", "rel@1") for c in case_nos if c not in self.missing}

    def committed(self, run_id, task, model):
        return self.results.get(task, (None, None))

    def request_ref(self, run_id):
        return f"req-{run_id}"

    def request(self, ref):
        return SimpleNamespace(baseline_ref=None, source_record_ref=None, transcript_ref="sha256:" + "1" * 64)

    def passages(self, ref):
        assert ref == SNAPSHOT
        return PASSAGES


def _fill(path: Path, sheet: str, rows: dict[str, list]) -> None:
    """Write answers the way a labeller would: by column name, on the given (1-based data) rows."""
    book = load_workbook(path)
    ws = book[sheet]
    header = [c.value for c in ws[1]]
    for row_no, values in rows.items():
        for column, value in values:
            ws.cell(row=int(row_no) + 1, column=header.index(column) + 1, value=value)
    book.save(path)


def test_every_prompt_has_a_spec():
    assert set(SPECS) == set(BY_ID)


# --- C03 -------------------------------------------------------------------------------------


def _selection_review(tmp_path, answers: dict, name="selection.xlsx", claim_set=None):
    """A Selection review workbook as the Evaluation page exports it: one row per case, from ``answers``
    (case number -> C03's answer)."""
    from cfr_v2.evaluation.selection import Selection

    trip = RoundTrip(tmp_path, Selection())
    trip.path = tmp_path / name
    pass2 = (claim_set or CLAIM_SET).model_dump(mode="json")
    trip.export(
        [row for case_no, answer in answers.items()
         for row in Selection().rows(ev_run(case_no, f"run-{case_no}"),
                                     ev_results(**{"c02.pass2": pass2, "c03.primary_selection": answer}), FakeReader())]
    )  # fmt: skip
    return trip


def _picked(claim_id):
    return {"status": "SELECTED", "claim_id": claim_id, "rationale": "x"}


def test_c03_labels_come_from_the_reviewed_selection_workbook(tmp_path):
    ctx = FakeContext()
    trip = _selection_review(tmp_path, {
        "GC-1": _picked("c2"), "GC-2": _picked("c1"), "GC-3": {"status": "AMBIGUOUS", "candidate_claim_ids": ["c1", "c2"]},
        "GC-4": _picked("c1"), "GC-5": _picked("c1"), "GC-6": {"status": "NO_ELIGIBLE_CLAIM"},
    })  # fmt: skip
    trip.answer("cases", {2: {"Correct? (Y/N)": "Y"}, 3: {"Correct? (Y/N)": "N", "Right primary (if not)": "C1"},
                          4: {"Correct? (Y/N)": "y"}, 6: {"Correct? (Y/N)": "N"}, 7: {"Correct? (Y/N)": "Y"}})  # fmt: skip
    gold = SELECTION.read([trip.path], ctx)
    assert [e.case_id for e in gold.examples] == ["GC-1", "GC-2", "GC-3", "GC-6"]  # GC-4 left unanswered
    first, second, third, fourth = (e.label for e in gold.examples)
    assert (first.primary, second.primary) == ("c2", "c2")  # C1 is c2: claims in the order raised
    assert third.unclear and fourth.none
    assert gold.examples[0].inputs == selector_inputs(CLAIM_SET) | {"claim_ids": ["c2", "c1"]}
    assert gold.problems == ["GC-5: cases row 6: marked N with no right primary given"]


def test_c03_review_problems_are_named_and_never_guessed(tmp_path):
    ctx = FakeContext()
    first = _selection_review(tmp_path, {"GC-1": _picked("c2")}, "ab.xlsx")
    first.answer("cases", {2: {"Correct? (Y/N)": "Y"}})
    second = _selection_review(tmp_path, {"GC-1": _picked("c2")}, "cd.xlsx")
    second.answer("cases", {2: {"Correct? (Y/N)": "N", "Right primary (if not)": "C2"}})
    gold = SELECTION.read([first.path, second.path], ctx)
    assert [e.label.primary for e in gold.examples] == ["c2"]  # the first workbook's answer
    assert gold.problems == ["cd.xlsx: cases row 2: ab.xlsx answers it differently; ab.xlsx's answer is used"]
    one = _selection_review(tmp_path, {"GC-9": _picked("c1")}, "one.xlsx", _claim_set(CLAIM_SET.claims[:1]))
    one.answer("cases", {2: {"Correct? (Y/N)": "Y"}})
    assert SELECTION.read([one.path], ctx).examples == []  # decided without the model
    other = FakeContext({"c02.pass2": (_claim_set(CLAIM_SET.claims[:1]), "ref")})
    assert any("don't match the run's" in p for p in SELECTION.read([first.path], other).problems)
    routing = tmp_path / "routing.xlsx"
    RoundTrip(tmp_path, __import__("cfr_v2.evaluation.routing", fromlist=["Routing"]).Routing()).export([], {})
    assert "no sheet 'cases'" in SELECTION.read([routing], ctx).problems[0]


def _selection(status, claim_id=None, candidates=()):
    return SimpleNamespace(selection=SimpleNamespace(status=status, claim_id=claim_id, candidate_claim_ids=candidates))


def test_c03_metric():
    from cfr_v2.optimize.spec_selection import Label

    clear, unclear = Label("c1", False, ("c1", "c2")), Label(None, True, ("c1", "c2"))
    assert SELECTION.metric(clear, _selection("SELECTED", "c1")).score == 1.0
    wrong = SELECTION.metric(clear, _selection("SELECTED", "c2"))
    assert wrong.score == 0.0 and wrong.feedback == "Chose claim 2; the main complaint is claim 1."
    assert SELECTION.metric(clear, _selection("AMBIGUOUS", None, ["c1", "c2"])).score == 0.25
    assert SELECTION.metric(unclear, _selection("AMBIGUOUS", None, ["c1", "c2"])).score == 1.0
    assert SELECTION.metric(unclear, _selection("SELECTED", "c1")).score == 0.0
    none = Label(None, False, ("c1", "c2"), none=True)
    assert SELECTION.metric(none, _selection("NO_ELIGIBLE_CLAIM")).score == 1.0
    assert SELECTION.metric(none, _selection("SELECTED", "c1")).score == 0.0


# --- Pass 2 ----------------------------------------------------------------------------------


def _pass2_review(tmp_path, answers, missed=1):
    """The run's claims as the Pass 2 review shows them: C1 is c2 (a1), C2 is c1 (a2, a3), in the order raised."""
    from cfr_v2.evaluation.pass2 import Pass2

    trip = RoundTrip(tmp_path, Pass2())
    trip.export(
        list(
            Pass2().rows(
                ev_run("GC-1", "run-GC-1"), ev_results(**{"c02.pass2": CLAIM_SET.model_dump(mode="json")}), FakeReader()
            )
        )
    )
    trip.answer("claims", answers)
    trip.answer("cases", {2: {"Missed claims": missed}})
    return trip, FakeContext({"c02.pass1": (PASS1_RESULT, "ref-pass1"), "c02.pass2": (CLAIM_SET, "sha256:0")})


def _claim(ids, about=False, start=None, end=None, quality="UNKNOWN"):
    """A claim as Pass 2's model writes it."""
    return SimpleNamespace(statement="Customer says x", allegation_ids=list(ids), about_an_account=about, account_refs=[],
                           entities=[], event_window_start=start, event_window_end=end, time_quality=quality,
                           grounding_note=None, evidence_needs=[])  # fmt: skip


def _claims(*claims):
    return SimpleNamespace(claims=list(claims), other_checks=[])


def test_pass2_labels_come_from_its_review_and_inputs_from_the_run(tmp_path):
    trip, ctx = _pass2_review(tmp_path, {
        2: {"Claim correct? (Y/Partly/N)": "Y", "Grouping": "Right", "Account right?": "Not about an account"},
        3: {"Claim correct? (Y/Partly/N)": "N"},
    })  # fmt: skip
    gold = PASS2.read([trip.path], ctx)
    assert gold.problems == [] and len(gold.examples) == 1
    (example,) = gold.examples
    assert example.inputs == program_inputs(PASS1_RESULT, None, None)
    rude, charged = example.label.claims
    assert (rude.claim.allegations, rude.right, rude.account) == (frozenset({"a1"}), True, "Not about an account")
    assert (charged.claim.allegations, charged.right, example.label.missed) == (frozenset({"a2", "a3"}), False, 1)

    kept = PASS2.metric(example.label, _claims(_claim(["a1"]), _claim(["a2", "a3"])))
    assert (kept.score, kept.judged, kept.unjudged) == (pytest.approx(1 / 3), 2, 0)  # the claim judged wrong kept
    assert (
        "claims the reviewer judged wrong kept: 1" in kept.feedback
        and "1 claims the reviewer says were missed" in kept.feedback
    )
    account = PASS2.metric(example.label, _claims(_claim(["a1"], about=True), _claim(["a2", "a3"])))
    assert account.score == pytest.approx(0.5 / 3) and "account unlike" in account.feedback
    merged = PASS2.metric(example.label, _claims(_claim(["a1", "a2", "a3"])))
    assert merged.score == 0.0 and "claims the reviewer judged right lost: 1" in merged.feedback


def test_pass2_a_prediction_is_judged_as_the_stage_keeps_it(tmp_path):
    """The stage gives an allegation in no claim a claim of its own: a prediction leaving a2 and a3 out is judged on
    the claims the stage would have made."""
    trip, ctx = _pass2_review(tmp_path, {2: {"Claim correct? (Y/Partly/N)": "Y"}}, missed=0)
    (example,) = PASS2.read([trip.path], ctx).examples
    left_out = PASS2.metric(example.label, _claims(_claim(["a1"])))
    assert (left_out.score, left_out.judged, left_out.unjudged) == (1.0, 1, 2)  # a2's and a3's own claims: unjudged


def test_pass2_a_claim_to_split_scores_when_regrouped_and_a_review_of_a_rerun_is_refused(tmp_path):
    trip, ctx = _pass2_review(
        tmp_path, {3: {"Claim correct? (Y/Partly/N)": "Y", "Grouping": "Should be split"}}, missed=0
    )
    (example,) = PASS2.read([trip.path], ctx).examples
    assert PASS2.metric(example.label, _claims(_claim(["a1"]), _claim(["a2"]), _claim(["a3"]))).score == 1.0
    assert PASS2.metric(example.label, _claims(_claim(["a1"]), _claim(["a2", "a3"]))).score == 0.0
    ctx.results["c02.pass2"] = (CLAIM_SET, "sha256:newer")
    gold = PASS2.read([trip.path], ctx)
    assert gold.examples == [] and gold.problems == ["GC-1: Pass 2 ran again for its run since the export"]


def test_pass2_a_pass1_result_other_than_the_claims_were_made_from_is_refused(tmp_path):
    trip, ctx = _pass2_review(tmp_path, {2: {"Claim correct? (Y/Partly/N)": "Y"}})
    other = PASS1_RESULT.model_copy(update={"allegations": PASS1_RESULT.allegations[:1]})
    ctx.results["c02.pass1"] = (other, "ref")
    gold = PASS2.read([trip.path], ctx)
    assert gold.examples == [] and gold.problems == ["GC-1: its Pass 1 result isn't the one its claims were made from"]


# --- C04 -------------------------------------------------------------------------------------


def _routing_review(tmp_path, claim_set=None, routing=None):
    from cfr_v2.evaluation.routing import Routing

    trip = RoundTrip(tmp_path, Routing())
    parsed = {"c02.pass2": (claim_set or CLAIM_SET).model_dump(mode="json"), "c03.primary_selection": _picked("c2"),
              "c04.routing": (routing or ROUTING_RESULT).model_dump(mode="json")}  # fmt: skip
    trip.export(list(Routing().rows(ev_run("GC-1", "run-GC-1"), ev_results(**parsed), FakeReader())),
                {"verticals": (*CATALOG.ids, "UNMAPPED", "NO_ELIGIBLE_VERTICAL")})  # fmt: skip
    return trip


def test_c04_labels_come_from_the_reviewed_routing_workbook_with_the_same_sections(tmp_path):
    from cfr_v2.routing.router import ClaimInput, claim_inputs

    ctx = FakeContext({**FakeContext().results, "c04.routing": (ROUTING_RESULT, "sha256:2")})  # the export's ref
    trip = _routing_review(tmp_path)
    trip.answer("routing", {2: {"Correct? (Y/N)": "N", "Correct vertical (if not)": CATALOG.ids[0]},
                            3: {"Correct? (Y/N)": "Y"}})  # fmt: skip
    gold = ROUTING.read([trip.path], ctx)
    assert gold.problems == [] and len(gold.examples) == 2
    first = gold.examples[0]
    assert first.inputs["section_ids"] == ["S1", "S2"] and "SECTION-TEXT 2.4" in first.inputs["sections"]
    claim = next(c for c in ClaimInput.from_claim_set(CLAIM_SET) if c.claim_id == "c1")
    assert first.inputs["claim"] == claim_inputs(claim, [])["claim"]
    assert first.label.correct == CATALOG.ids[0] and gold.examples[1].label.correct == "NO_ELIGIBLE_VERTICAL"
    rerouted = ROUTING.read([trip.path], FakeContext())  # the run's routing now isn't the one exported
    assert rerouted.examples == [] and all("routed again since the export" in p for p in rerouted.problems)


def test_c04_a_correct_vertical_no_longer_defined_is_a_problem(tmp_path):
    ctx = FakeContext({**FakeContext().results, "c04.routing": (ROUTING_RESULT, "sha256:2")})
    trip = _routing_review(tmp_path)
    trip.answer("routing", {2: {"Correct? (Y/N)": "N", "Correct vertical (if not)": CATALOG.ids[0]}})
    ctx.catalog = SimpleNamespace(ids=("somewhere-else",))
    assert ROUTING.read([trip.path], ctx).problems == [
        f"GC-1: routing row 2: {CATALOG.ids[0]!r} isn't a current vertical"
    ]


def test_c04_metric():
    from cfr_v2.optimize.spec_routing import Label

    routed = SimpleNamespace(routing=SimpleNamespace(outcome="ROUTED", vertical="fees"))
    assert ROUTING.metric(Label("fees"), routed).score == 1.0
    wrong = ROUTING.metric(Label("NO_ELIGIBLE_VERTICAL"), routed)
    assert wrong.score == 0.0 and wrong.feedback == "Answered fees; the right answer is NO_ELIGIBLE_VERTICAL."


# --- Pass 1 ----------------------------------------------------------------------------------

TRANSCRIPT = "Customer: I was charged a late fee after paying on time. Please refund the fee."


def test_pass1_reads_the_gold_workbook_and_scores_by_quote(tmp_path, monkeypatch):
    from cfr_v2.understanding import score as score_module
    from cfr_v2.understanding.pass1 import ExtractedAllegation, ExtractedRequest
    from cfr_v2.understanding.scoring import CaseText

    monkeypatch.setattr(score_module, "case_text", lambda store, ref: CaseText((("i1", TRANSCRIPT),)))
    path = tmp_path / "gold.xlsx"
    PASS1.template(["GC-1"], path, FakeContext())
    _fill(
        path,
        "cases",
        {
            "1": [
                ("labeller", "AB"),
                ("allegation_count", 1),
                ("request_count", 1),
                ("statement_count", 0),
                ("speaker_labels", "reliable"),
                ("could_not_label", "N"),
            ]
        },
    )
    _fill(
        path,
        "allegations",
        {
            "1": [
                ("case_no", "GC-1"),
                ("allegation_no", 1),
                ("allegation", "Late fee"),
                ("type", "Claim"),
                ("about", "system"),
                ("quote", "charged a late fee"),
                ("ambiguous", "N"),
            ]
        },
    )
    _fill(path, "requests", {"1": [("case_no", "GC-1"), ("request_no", 1), ("request", "Refund"),
                                   ("request_type", "refund_or_credit"), ("quote", "refund the fee"),
                                   ("for_allegations", 1), ("ambiguous", "N")]})  # fmt: skip
    gold = PASS1.read([path], FakeContext())
    assert gold.problems == [] and gold.examples[0].inputs == {"transcript": TRANSCRIPT}
    label = gold.examples[0].label

    def allegation(quote, kind="CLAIM"):
        return ExtractedAllegation(allegation="Customer says x", kind=kind, about="system", quotes=[quote],
                                   details=[], issue_indicators=[], ambiguous=False, ambiguity_note=None)  # fmt: skip

    request = ExtractedRequest(request="Customer asks x", type="refund_or_credit", quotes=["Please refund the fee"],
                               for_allegations=[1], ambiguous=False, ambiguity_note=None)  # fmt: skip
    right = SimpleNamespace(allegations=[allegation("charged a late fee after")], requests=[request],
                            agent_statements=[])  # fmt: skip
    assert PASS1.metric(label, right).score == 1.0
    missed = PASS1.metric(label, SimpleNamespace(allegations=[], requests=[request], agent_statements=[]))
    assert missed.score == pytest.approx(2 / 3) and "allegations: found 0 of 1" in missed.feedback
    invented = SimpleNamespace(allegations=[allegation("charged a late fee", "IMPACT"), allegation("on time")],
                               requests=[request], agent_statements=[])  # fmt: skip
    scored = PASS1.metric(label, invented)
    assert (
        scored.score < 1.0 and "wrong type on 1 of 1" in scored.feedback and "1 not in the gold set" in scored.feedback
    )
    assert "late fee" not in scored.feedback  # counts and types only


# --- a real run over a spec ---------------------------------------------------------------------


def test_a_run_over_the_c03_spec_end_to_end(tmp_path, monkeypatch):
    """The C03 program and metric work under an optimizer: per-call signatures, the JSON adapter, the cap."""
    from tests.unit.optimize.test_optimize import HINT
    from tests.unit.optimize.test_optimize import _fill as fill_schema

    ctx = FakeContext()
    trip = _selection_review(tmp_path, {f"GC-{i}": _picked("c2") for i in range(24)})
    trip.answer("cases", {line: {"Correct? (Y/N)": "Y"} for line in range(2, 26)})  # claim 1 is c2
    gold = SELECTION.read([trip.path], ctx)
    assert len(gold.examples) == 24

    def responder(request):
        props = (request.output_schema or {}).get("properties", {})
        if "selection" in props:  # the selector: right only when told to look at what the customer asks for
            chosen = "c2" if "UPPERCASE" in request.instructions else "c1"
            return {
                "selection": {"status": "SELECTED", "claim_id": chosen, "candidate_claim_ids": [], "rationale": "x"}
            }
        if request.output_schema is None:
            return {"text": f"```\n{HINT}\n```"}
        return {k: fill_schema(v) for k, v in props.items()}

    report = session.run(SELECTION, BY_ID["c03.primary_selection"], gold, ctx,
                         client=FakeModelClient(responder=responder), model_id="fake", method="copro",
                         budget="light", cap=2000, seed=1, threads=2, out=tmp_path / "run", say=lambda line: None)  # fmt: skip
    assert report.stopped is None and report.better
    patch = (tmp_path / "run" / "patch.diff").read_text()
    assert '+SELECT_VERSION = "select-2"' in patch and "src/cfr_v2/selection/selector.py" in patch


def test_a_review_exported_before_its_rows_named_their_run_is_refused(tmp_path):
    trip = _selection_review(tmp_path, {"GC-1": _picked("c2")})
    trip.answer("cases", {2: {"Correct? (Y/N)": "Y"}})
    book = load_workbook(trip.path)
    del book["_check"]
    book.save(trip.path)
    gold = SELECTION.read([trip.path], FakeContext())
    assert gold.examples == [] and "names no run for its rows" in gold.problems[0]


def test_a_prompt_labelled_by_its_review_has_no_template(tmp_path, capsys):
    from cfr_v2.optimize.__main__ import main

    assert main(["template", "c04.routing", "--case-no", "GC-1", "--out", str(tmp_path / "x.xlsx")]) == 2
    assert "python -m cfr_v2.evaluation export routing" in capsys.readouterr().err
    assert not (tmp_path / "x.xlsx").exists()


def _restated(claim_set, claim_id, statement):
    claims = tuple(
        c.model_copy(update={"statement": statement}) if c.claim_id == claim_id else c for c in claim_set.claims
    )
    return _claim_set(claims)


def test_c03_a_claim_set_committed_again_since_the_export_is_refused_even_with_the_same_count(tmp_path):
    trip = _selection_review(tmp_path, {"GC-1": _picked("c2")})
    trip.answer("cases", {2: {"Correct? (Y/N)": "Y"}})
    changed = FakeContext({"c02.pass2": (_restated(CLAIM_SET, "c1", "ANOTHER CLAIM"), "ref")})
    gold = SELECTION.read([trip.path], changed)
    assert gold.examples == [] and gold.problems == ["GC-1: cases row 2: its claims don't match the run's"]


def test_c03_one_case_reviewed_from_two_runs_gives_one_example(tmp_path):
    from cfr_v2.evaluation.selection import Selection

    trip = RoundTrip(tmp_path, Selection())
    pass2 = CLAIM_SET.model_dump(mode="json")
    trip.export([row for run_id, answer in (("run-a", _picked("c2")), ("run-b", _picked("c1")))
                 for row in Selection().rows(ev_run("GC-1", run_id),
                                             ev_results(**{"c02.pass2": pass2, "c03.primary_selection": answer}), FakeReader())])  # fmt: skip
    trip.answer("cases", {2: {"Correct? (Y/N)": "Y"}, 3: {"Correct? (Y/N)": "Y"}})  # C1 (c2), then C2 (c1)
    gold = SELECTION.read([trip.path], FakeContext())
    assert [e.label.primary for e in gold.examples] == ["c2"]
    assert gold.problems == ["GC-1: cases row 3: another row of the case says otherwise; the first is used"]


def test_c04_matches_a_claim_the_export_trimmed(tmp_path):
    claim_set = _restated(CLAIM_SET, "c1", CLAIM_SET.claims[0].statement + "  \n")
    routing = ROUTING_RESULT.model_copy(update={"claim_set_hash": claim_set.claim_set_hash})
    ctx = FakeContext({**FakeContext().results, "c02.pass2": (claim_set, "ref"), "c04.routing": (routing, "sha256:2")})
    trip = _routing_review(tmp_path, claim_set, routing)
    trip.answer("routing", {2: {"Correct? (Y/N)": "Y"}, 3: {"Correct? (Y/N)": "Y"}})
    gold = ROUTING.read([trip.path], ctx)
    assert gold.problems == [] and len(gold.examples) == 2


# --- C08 (LDR-0065) ----------------------------------------------------------------------------------


SECTION = "A pending hold is released seven calendar days after the merchant cancels the customer\u2019s purchase."
LONG = "is released seven calendar days after the merchant cancels"


def _read(*answers):
    """Answers as the reading gives them: (id, verdict, [(section id, quoted text), ...])."""
    return SimpleNamespace(answers=[SimpleNamespace(question_id=i, verdict=v, quotes=[SimpleNamespace(section_id=d, text=t) for d, t in q])
                                    for i, v, q in answers])  # fmt: skip


def test_c08_metric_scores_each_reviewed_question_and_half_between_partial_and_not_found():
    from cfr_v2.optimize.spec_coverage import SPEC as COVERAGE
    from cfr_v2.optimize.spec_coverage import Label

    label = Label({"v1": "ANSWERED", "v2": "NOT_FOUND", "v3": "PARTIAL"}, {"d1": SECTION, "d2": "Something else."})
    right = COVERAGE.metric(
        label, _read(("v1", "ANSWERS", [("d1", LONG)]), ("v2", "NO", []), ("v3", "PARTLY", [("d1", LONG)]))
    )
    assert (right.score, right.feedback) == (1.0, "Every reviewed question right.")
    close = COVERAGE.metric(
        label, _read(("v1", "ANSWERS", [("d1", LONG)]), ("v2", "PARTLY", [("d1", LONG)]), ("v3", "NO", []))
    )
    assert close.score == 2 / 3 and "v2: said PARTIAL; the right outcome is NOT_FOUND" in close.feedback
    across = COVERAGE.metric(label, _read(("v1", "NO", []), ("v3", "ANSWERS", [("d1", LONG)])))
    assert across.score == 0.0 and "v2: no answer the stage could use" in across.feedback  # not answered at all


def test_c08_metric_reads_quotes_as_the_stage_does():
    from cfr_v2.optimize.spec_coverage import SPEC as COVERAGE
    from cfr_v2.optimize.spec_coverage import Label

    label = Label({"v1": "ANSWERED"}, {"d1": SECTION, "d2": "Something else entirely."})
    assert (
        COVERAGE.metric(label, _read(("v1", "ANSWERS", [("d2", LONG)]))).score == 1.0
    )  # credited to the wrong section
    straight = "after the merchant cancels the customer's purchase"  # the section has a curly apostrophe
    assert COVERAGE.metric(label, _read(("v1", "ANSWERS", [("d1", straight)]))).score == 1.0
    assert COVERAGE.metric(label, _read(("v1", "ANSWERS", [("d1", "seven calendar days")]))).score == 0.0  # too short
    partly = COVERAGE.metric(
        label, _read(("v1", "ANSWERS", [("d1", LONG), ("d1", "words that are not in any section")]))
    )
    assert partly.score == 0.0 and "said PARTIAL" in partly.feedback  # only partly shown: the stage calls it partial


def test_c08_instructions_say_the_quote_cap_the_contract_sets():
    from cfr_v2.contracts import QUOTES_MAX
    from cfr_v2.coverage.program import INSTRUCTIONS

    assert f"1 to {QUOTES_MAX} passages" in INSTRUCTIONS  # written out, so an optimized prompt can be patched in


def test_c08_reading_runs_without_an_event_loop_for_the_optimizer():
    from cfr_v2.coverage.program import Reader

    assert BY_ID["c08.coverage"].current_instructions() == Reader().read.signature.instructions
    assert callable(Reader().forward)


def test_c08_an_optimized_prompt_is_written_back_with_the_version_bumped():
    from cfr_v2.optimize.report import patch

    diff = patch(BY_ID["c08.coverage"], "Read the sections and answer each question.")
    assert (
        '+INSTRUCTIONS = """Read the sections and answer each question."""' in diff
        and '+COVER_VERSION = "cover-3"' in diff
    )
    assert "src/cfr_v2/coverage/program.py" in diff


def test_c04_marked_wrong_but_given_the_same_vertical_is_no_label(tmp_path):
    ctx = FakeContext({**FakeContext().results, "c04.routing": (ROUTING_RESULT, "sha256:2")})
    trip = _routing_review(tmp_path)
    trip.answer("routing", {2: {"Correct? (Y/N)": "N", "Correct vertical (if not)": "UNMAPPED"}})  # as routed
    gold = ROUTING.read([trip.path], ctx)
    assert gold.examples == [] and gold.problems == [
        "GC-1: routing row 2: marked N but given the vertical it was routed to"
    ]


# --- Pass 1 from its review (LDR-0065) ------------------------------------------------------------


def _extracted(text, quote, kind="CLAIM"):
    from cfr_v2.understanding.pass1 import ExtractedAllegation

    return ExtractedAllegation(allegation=text, kind=kind, about="system", quotes=[quote], details=[],
                               issue_indicators=[], ambiguous=False, ambiguity_note=None)  # fmt: skip


def _refund():
    from cfr_v2.understanding.pass1 import ExtractedRequest

    return ExtractedRequest(request="Customer asks for a refund", type="refund_or_credit", quotes=["refund the fee"],
                            for_allegations=[1], ambiguous=False, ambiguity_note=None)  # fmt: skip


def _pass1_review(tmp_path, monkeypatch):
    """A Pass 1 run's items, exported for review: a1 judged right, r1 wrong; one allegation missed."""
    from cfr_v2.evaluation.pass1 import Pass1
    from cfr_v2.understanding import score as score_module
    from cfr_v2.understanding.pass1 import build_pass1_result
    from cfr_v2.understanding.scoring import CaseText

    monkeypatch.setattr(score_module, "case_text", lambda store, ref: CaseText((("i1", TRANSCRIPT),)))
    result = build_pass1_result([_extracted("Customer says a late fee was charged", "charged a late fee")],
                                [_refund()], [], (("i1", TRANSCRIPT),), case_id="GC-1", transcript_ref="sha256:" + "1" * 64)  # fmt: skip
    trip = RoundTrip(tmp_path, Pass1())
    trip.export(
        list(
            Pass1().rows(
                ev_run("GC-1", "run-GC-1"), ev_results(**{"c02.pass1": result.model_dump(mode="json")}), FakeReader()
            )
        )
    )
    trip.answer(
        "items",
        {
            2: {"Correct? (Y/Partly/N)": "Y"},
            3: {"Correct? (Y/Partly/N)": "N", "Should not be here because": "Not said"},
        },
    )
    trip.answer("cases", {2: {"Missed allegations": 1, "Missed requests": 0, "Missed agent statements": 0,
                              "What was missed": "The customer paid on time, before the due date"}})  # fmt: skip
    return trip, FakeContext({"c02.pass1": (result, "sha256:0")})


def test_pass1_review_scores_what_the_reviewer_judged_and_counts_the_rest(tmp_path, monkeypatch):
    trip, ctx = _pass1_review(tmp_path, monkeypatch)
    gold = PASS1.read([trip.path], ctx)
    assert gold.problems == [] and len(gold.examples) == 1
    (example,) = gold.examples
    assert example.inputs == {"transcript": TRANSCRIPT}
    label = example.label
    assert (
        label.verdicts == {"a1": (True, "CLAIM"), "r1": (False, "refund_or_credit")}
        and label.missed["allegations"] == 1
    )
    fee = _extracted("Customer says a late fee was charged", "charged a late fee after")
    paid = _extracted("Customer says they paid on time before the due date", "paying on time")
    best = PASS1.metric(label, SimpleNamespace(allegations=[fee, paid], requests=[], agent_statements=[]))
    assert (best.score, best.judged, best.unjudged) == (1.0, 2, 0)  # kept, dropped, and the missed one found
    old = PASS1.metric(label, SimpleNamespace(allegations=[fee], requests=[_refund()], agent_statements=[]))
    assert old.score == pytest.approx(1 / 3)  # the wrong request kept, the missed allegation still missing
    assert "requests: 1 the reviewer judged wrong were kept" in old.feedback
    assert "allegations: 1 of 1 the reviewer says were missed still missing" in old.feedback
    other = _extracted("Customer says the agent was rude", "Please refund")
    new = PASS1.metric(label, SimpleNamespace(allegations=[fee, other], requests=[], agent_statements=[]))
    assert (new.score, new.unjudged) == (pytest.approx(2 / 3), 1)  # a new item nobody judged: counted, not scored
    typed = PASS1.metric(
        label,
        SimpleNamespace(
            allegations=[_extracted("x y z", "charged a late fee", "IMPACT")], requests=[], agent_statements=[]
        ),
    )
    assert typed.score == pytest.approx(1.5 / 3) and "kept with the wrong type" in typed.feedback


def test_pass1_a_review_and_a_gold_workbook_of_one_case_use_the_gold_one(tmp_path, monkeypatch):
    trip, ctx = _pass1_review(tmp_path, monkeypatch)
    path = tmp_path / "gold.xlsx"
    PASS1.template(["GC-1"], path, ctx)
    _fill(path, "cases", {"1": [("labeller", "AB"), ("allegation_count", 1), ("request_count", 0), ("statement_count", 0),
                                ("speaker_labels", "reliable"), ("could_not_label", "N")]})  # fmt: skip
    _fill(path, "allegations", {"1": [("case_no", "GC-1"), ("allegation_no", 1), ("allegation", "Late fee"), ("type", "Claim"),
                                      ("about", "system"), ("quote", "charged a late fee"), ("ambiguous", "N")]})  # fmt: skip
    gold = PASS1.read([trip.path, path], ctx)
    assert [type(e.label).__name__ for e in gold.examples] == ["Label"]
    assert gold.problems == ["GC-1: in a gold workbook and a review; the gold workbook is used"]


def test_pass1_review_from_a_run_whose_pass1_ran_again_is_refused(tmp_path, monkeypatch):
    trip, ctx = _pass1_review(tmp_path, monkeypatch)
    ctx.results["c02.pass1"] = (ctx.results["c02.pass1"][0], "sha256:newer")
    gold = PASS1.read([trip.path], ctx)
    assert gold.examples == [] and gold.problems == ["GC-1: Pass 1 ran again for its run since the export"]


def test_pass1_a_gold_case_that_cant_be_used_leaves_the_review_in_place(tmp_path, monkeypatch):
    trip, ctx = _pass1_review(tmp_path, monkeypatch)
    path = tmp_path / "gold.xlsx"
    PASS1.template(["GC-1"], path, ctx)
    _fill(path, "cases", {"1": [("labeller", "AB"), ("allegation_count", 0), ("request_count", 0), ("statement_count", 0),
                                ("speaker_labels", "reliable"), ("could_not_label", "N")]})  # fmt: skip
    ctx.missing = {"GC-1"}  # the gold path finds no case run for it
    gold = PASS1.read([trip.path, path], ctx)
    assert [type(e.label).__name__ for e in gold.examples] == ["ReviewLabel"]
    assert not any("the gold workbook is used" in p for p in gold.problems)


def test_c08_scores_say_how_many_questions_were_judged_and_not():
    from cfr_v2.optimize.spec_coverage import SPEC as COVERAGE
    from cfr_v2.optimize.spec_coverage import Label

    scored = COVERAGE.metric(Label({"v1": "NOT_FOUND"}, {"d1": SECTION}, unjudged=4), _read(("v1", "NO", [])))
    assert (scored.score, scored.judged, scored.unjudged) == (1.0, 1, 4)


def test_pass2_regrouping_counts_only_in_the_direction_the_reviewer_asked(tmp_path):
    trip, ctx = _pass2_review(
        tmp_path, {3: {"Claim correct? (Y/Partly/N)": "Y", "Grouping": "Should be split"}}, missed=0
    )
    (split,) = PASS2.read([trip.path], ctx).examples
    further = PASS2.metric(split.label, _claims(_claim(["a1", "a2", "a3"])))  # merged further, the opposite
    assert further.score == 0.0 and "not split or merged as the reviewer asked: 1" in further.feedback
    trip, ctx = _pass2_review(
        tmp_path, {2: {"Claim correct? (Y/Partly/N)": "Y", "Grouping": "Should merge with another claim"}}, missed=0
    )
    (merge,) = PASS2.read([trip.path], ctx).examples
    merged = PASS2.metric(merge.label, _claims(_claim(["a1", "a2", "a3"])))
    assert (merged.score, merged.judged, merged.unjudged) == (1.0, 1, 0)  # its new claim is the regrouping: judged
    assert PASS2.metric(merge.label, _claims(_claim(["a1"]), _claim(["a2", "a3"]))).score == 0.0


def test_pass1_a_review_of_a_case_without_a_transcript_is_a_problem_not_a_failure(tmp_path, monkeypatch):
    trip, ctx = _pass1_review(tmp_path, monkeypatch)
    result = ctx.results["c02.pass1"][0].model_copy(update={"transcript_ref": None})
    ctx.results["c02.pass1"] = (result, "sha256:0")
    gold = PASS1.read([trip.path], ctx)
    assert gold.examples == [] and gold.problems == ["GC-1: the case has no transcript"]


def test_pass2_a_claim_judged_not_real_and_left_out_is_dropped_though_the_stage_puts_its_allegation_back(tmp_path):
    trip, ctx = _pass2_review(tmp_path, {2: {"Claim correct? (Y/Partly/N)": "N"}}, missed=0)  # C1 is {a1}
    (example,) = PASS2.read([trip.path], ctx).examples
    left_out = PASS2.metric(example.label, _claims(_claim(["a2", "a3"])))  # the stage gives a1 a claim back
    assert left_out.score == 1.0
    assert PASS2.metric(example.label, _claims(_claim(["a1"]), _claim(["a2", "a3"]))).score == 0.0  # kept
