"""The coverage review (C08): a row per guidance question, and how the reviewer's answers score."""

from __future__ import annotations

from cfr_v2.evaluation import STAGES
from cfr_v2.evaluation.coverage import RIGHT, SHOULD, Coverage
from tests.unit.evaluation.fakes import FakeReader, find, results, run
from tests.unit.evaluation.test_eval_retrieval import PASS2, VERIFICATION, _passage

H = "a" * 64
SECTION = {"service_id": "documents.chc", "source_sha256": H, "section_index": 3, "part": 1}
INDEX = {"entries": [{"node_id": "retrieve.c1.documents.chc", "service_id": "documents.chc", "claim_id": "c1", "status": "ANSWERED", "result_ref": "sha256:x"}]}  # fmt: skip
EVIDENCE = {
    "retrieve.c1.documents.chc": {
        "status": "ANSWERED",
        "passages": [
            _passage("v1", 1, url="https://help.example.com/one", text="A hold is released after seven days. " * 3, **SECTION),
            _passage("v2", 1, url="https://help.example.com/two", service_id="documents.chc", source_sha256=H, section_index=9, part=1),
        ],
    }
}  # fmt: skip


def _covered(point_id, outcome, **kw):
    return {
        "point_id": point_id,
        "priority": "CORE",
        "outcome": outcome,
        "sources": [{"node_id": "retrieve.c1.documents.chc", "service_id": "documents.chc", "reason": None}],
        "quotes": [],
        **kw,
    }


COVERAGE = [
    {
        "claim_id": "c1",
        "points": [
            _covered("v1", "ANSWERED", quotes=[{"section": SECTION, "text": "A hold is released after seven days", "timing": "NEWER_THAN_EVENT"}], applies_when=["Zephyr Card"]),
            _covered("v2", "PARTIAL", missing="the Finch Card", follow_up={"query": "holds on the Finch Card"}),
            _covered("v9", "UNAVAILABLE", reason="NOT_CONNECTED", sources=[{"node_id": "retrieve.c1.structured_data", "service_id": "structured_data", "reason": "NOT_CONNECTED"}]),
        ],
    },
    {"claim_id": None, "points": [_covered("v11", "NOT_FOUND", sources_disagree=False)]},
]  # fmt: skip


class Reader(FakeReader):
    def evidence(self, results):
        return EVIDENCE

    def coverage(self, results):
        return COVERAGE


def _rows(case_no="C-1", run_id="run-1"):
    parsed = {
        "c02.pass2": PASS2,
        "c05.verification": VERIFICATION,
        "c07.retrieval": INDEX,
        "c08.coverage": {"claims": []},
    }
    return list(Coverage().rows(run(case_no, run_id), results(**parsed), Reader()))


def test_it_is_a_review_stage():
    assert STAGES["coverage"].task == "c08.coverage"


def test_a_row_per_guidance_question_with_what_c08_read_and_said(roundtrip):
    trip = roundtrip(Coverage())
    trip.export(_rows())
    rows = trip.rows("points")
    assert [r["Point"] for r in rows] == ["v1", "v2", "v11"]  # v9 only records could answer
    one = rows[0]
    assert one["Claim"].startswith("C1: Hold not released") and one["Vertical"] == "HOLD"
    assert one["Question"] == "QUESTION-v1" and one["Would settle it"] == "the guidance on holds"
    assert one["Sections found"].startswith(
        "1. Pending charges · Releases (https://help.example.com/one) [documents.chc]"
    )
    assert one["C08 says"] == "ANSWERED" and one["Applies when"] == "Zephyr Card"
    assert (
        one["Quotes"]
        == "“A hold is released after seven days”\n— Pending charges · Releases (https://help.example.com/one) · revised after the event"
    )
    assert (rows[1]["C08 says"], rows[1]["Missing"], rows[1]["Better search"]) == (
        "PARTIAL",
        "the Finch Card",
        "holds on the Finch Card",
    )
    assert rows[2]["Claim"] == "Case-level check" and rows[2]["Sections found"] is None
    assert one[RIGHT] is None and one[SHOULD] is None


def test_wrongly_answered_and_wrongly_missing_are_scored(roundtrip):
    trip = roundtrip(Coverage())
    trip.export([row for n in range(2) for row in _rows(f"C-{n}", f"run-{n}")])
    trip.answer("points", {
        2: {RIGHT: "N", SHOULD: "PARTIAL"},  # C-0 v1: answered, but only partly
        3: {RIGHT: "N", SHOULD: "ANSWERED"},  # C-0 v2: partial, but answered
        4: {RIGHT: "Y"},  # C-0 v11
        5: {RIGHT: "Y"},  # C-1 v1
        6: {RIGHT: "N"},  # no right outcome: reported
        7: {RIGHT: "Y", SHOULD: "ANSWERED"},  # right, and another outcome given: reported
    })  # fmt: skip
    from cfr_v2.evaluation import workbook as wb

    review = wb.read(trip.path, Coverage().sheets())
    report = Coverage().score(review)
    assert report.headline.value == 3 / 6
    judged = {row[0]: row[1] for row in find(report, "Judgements")}
    assert judged["Wrongly answered: C08 says ANSWERED, the reviewer doesn't"] == 1 / 2
    assert judged["Wrongly missing: the reviewer says ANSWERED, C08 doesn't"] == 1 / 4
    agree = {row[0]: row[1:4] for row in find(report, "C08 says, and what is right")}
    assert agree["ANSWERED"] == [1, 1, 0] and agree["PARTIAL"] == [1, 0, 0] and agree["NOT_FOUND"] == [0, 0, 2]
    said = sorted(p.reason for p in review.problems)
    assert len(said) == 2 and "without the right outcome" in said[0] + said[1] and "only 'right'" in said[0] + said[1]


def test_every_reviewed_stage_has_its_tab_and_its_commands():
    """Coverage was added to the commands but not the Evaluation page's own list: nothing showed it."""
    from cfr_v2.console.commands import REVIEWED
    from cfr_v2.console.evaluation_view import STAGES as TABS

    built = {s.key for s in TABS if s.built}
    assert built == set(STAGES) == {key for key, *_ in REVIEWED}


def test_an_answer_c08_couldnt_find_out_is_counted_as_missed(roundtrip):
    unavailable = [{"claim_id": "c1", "points": [_covered("v1", "UNAVAILABLE", reason="BLOCKED")]}]

    class Blocked(Reader):
        def coverage(self, results):
            return unavailable

    parsed = {
        "c02.pass2": PASS2,
        "c05.verification": VERIFICATION,
        "c07.retrieval": INDEX,
        "c08.coverage": {"claims": []},
    }
    trip = roundtrip(Coverage())
    trip.export(list(Coverage().rows(run(), results(**parsed), Blocked())))
    trip.answer("points", {2: {RIGHT: "N", SHOULD: "ANSWERED"}})
    judged = {row[0]: row[1] for row in find(trip.score(), "Judgements")}
    assert judged["Wrongly missing: the reviewer says ANSWERED, C08 doesn't"] == 1.0
