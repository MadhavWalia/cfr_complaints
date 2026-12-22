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
from cfr_v2.optimize.spec_pass2 import GoldClaim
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


def test_pass2_template_and_reading_the_claims(tmp_path):
    ctx = FakeContext()
    path = tmp_path / "pass2.xlsx"
    assert PASS2.template(["GC-1", "GC-2"], path, ctx) == []
    book = load_workbook(path)
    assert [r[2].value for r in book["allegations"].iter_rows(min_row=2)][:1] == [ALLEGATIONS[0].text]
    assert book["allegations"].protection.sheet and not book["claims"].protection.sheet  # claims: add rows
    claims = [
        [("case_no", "GC-1"), ("claim_no", 1), ("allegation_nos", "2, 3"), ("about_an_account", "N"),
         ("event_window_start", "2026-09-03"), ("event_window_end", "2026-09-03"), ("time_quality", "EXACT")],
        [("case_no", "GC-1"), ("claim_no", 2), ("allegation_nos", "1"), ("about_an_account", "N"),
         ("time_quality", "UNKNOWN")],
        [("case_no", "GC-2"), ("claim_no", 1), ("allegation_nos", "1, 9"), ("about_an_account", "N"),
         ("time_quality", "UNKNOWN")],
    ]  # fmt: skip
    _fill(path, "claims", {str(i): row for i, row in enumerate(claims, start=1)})
    gold = PASS2.read([path], ctx)
    assert [e.case_id for e in gold.examples] == ["GC-1"]
    assert any("GC-2" in p and "isn't one of the case's 1 to 3" in p for p in gold.problems)
    example = gold.examples[0]
    assert example.inputs == program_inputs(PASS1_RESULT, None, None)
    assert example.label[0] == GoldClaim(frozenset({"a2", "a3"}), False, ("2026-09-03", "2026-09-03"), "EXACT")
    assert "evidence_1" not in [c.value for c in book["claims"][1]]  # needs are C05's now (LDR-0046)


def _claim(ids, about=False, start=None, end=None, quality="UNKNOWN", sources=()):
    needs = [SimpleNamespace(source_type=s) for s in sources]
    return SimpleNamespace(allegation_ids=list(ids), about_an_account=about, event_window_start=start,
                           event_window_end=end, time_quality=quality, evidence_needs=needs)  # fmt: skip


def test_pass2_metric():
    label = (
        GoldClaim(frozenset({"a2", "a3"}), False, ("2026-09-03", "2026-09-03"), "EXACT"),
        GoldClaim(frozenset({"a1"}), False, (None, None), "UNKNOWN"),
    )
    right = [_claim(["a2", "a3"], start="2026-09-03", end="2026-09-03", quality="EXACT", sources=["transactions"]),
             _claim(["a1"])]  # fmt: skip
    assert PASS2.metric(label, SimpleNamespace(claims=right)).score == 1.0
    merged = PASS2.metric(label, SimpleNamespace(claims=[_claim(["a1", "a2", "a3"])]))
    assert merged.score <= 0.5 and "1 of 2 matched" in merged.feedback  # it overlaps one well enough
    no_needs = PASS2.metric(label, SimpleNamespace(claims=[_claim(["a2", "a3"], start="2026-09-03",
                                                                  end="2026-09-03", quality="EXACT"), _claim(["a1"])]))  # fmt: skip
    assert no_needs.score == 1.0  # evidence needs are no longer scored
    window = PASS2.metric(label, SimpleNamespace(claims=[_claim(["a2", "a3"], quality="EXACT"), _claim(["a1"])]))
    assert 0.8 < window.score < 1.0 and "window wrong on 1 of 2" in window.feedback
    assert PASS2.metric((), SimpleNamespace(claims=[])).score == 1.0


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
