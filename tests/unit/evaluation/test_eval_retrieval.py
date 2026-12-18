"""The retrieval review (C07): a row per point and store searched, and how the answers score."""

from __future__ import annotations

import pytest

from cfr_v2.console import cases
from cfr_v2.console.cases import Withheld, cited, excerpt
from cfr_v2.evaluation.retrieval import MISSED, RELEVANT, SETTLES, Retrieval
from tests.unit.evaluation.fakes import FakeReader, find, results, run

PASS2 = {
    "allegations": [{"allegation_id": "a1", "text": "x"}, {"allegation_id": "a2", "text": "y"}],
    "claims": [
        {"claim_id": "c1", "statement": "Hold not released", "allegation_ids": ["a1"]},
        {"claim_id": "c2", "statement": "Upload refused", "allegation_ids": ["a2"]},
    ],
}


def _point(point_id, claim_id, **kw):
    return {
        "point_id": point_id,
        "claim_id": claim_id,
        "question": f"QUESTION-{point_id}",
        "check_kind": "RIGHT",
        "answer_kind": "RULE",
        "priority": "CORE",
        "expected_evidence": "the guidance on holds",
        "search": {"query": f"QUERY-{point_id}", "low_level_keywords": ["hold"], "high_level_keywords": ["holds"]},
        **kw,
    }


VERIFICATION = {
    "claims": [{"claim_id": "c1", "vertical_id": "HOLD"}, {"claim_id": "c2", "vertical_id": "SERVICING"}],
    "points": [
        _point("v1", "c1", shared_with=["c2"]),
        _point("v2", "c1", priority="SUPPORTING"),
        _point("v10", "c2"),
        _point("v11", None),
    ],
}


def _passage(point_id, rank, **kw):
    return {
        "point_id": point_id,
        "rank": rank,
        "document": "Pending charges",
        "section": "Releases",
        "text": "T " * 400,
        **kw,
    }


def _entry(node, service, claim_id, status):
    return {"node_id": node, "service_id": service, "claim_id": claim_id, "status": status, "result_ref": "sha256:x"}


INDEX = {
    "entries": [
        _entry("retrieve.c1.documents.chc", "documents.chc", "c1", "PARTIAL"),
        _entry("retrieve.c1.structured_data", "structured_data", "c1", "NOT_AVAILABLE"),
        _entry("retrieve.c2.documents.cfr_procedures", "documents.cfr_procedures", "c2", "FAILED"),
        _entry("retrieve.case.documents.chc", "documents.chc", None, "NOT_FOUND"),
    ]
}
EVIDENCE = {
    "retrieve.c1.documents.chc": {
        "status": "PARTIAL",
        "passages": [
            _passage("v1", 2, url="https://help.example.com/two"),
            _passage("v1", 1, url="https://help.example.com/one"),
        ],
        "unanswered_point_ids": ["v2"],
        "blocked_point_ids": ["v2"],
    },
    "retrieve.c2.documents.cfr_procedures": {
        "status": "FAILED",
        "unanswered_point_ids": ["v10"],
        "error_code": "STORE_UNAVAILABLE",
    },
    "retrieve.case.documents.chc": {"status": "NOT_FOUND", "unanswered_point_ids": ["v11"]},
}


class Reader(FakeReader):
    def evidence(self, results):
        return EVIDENCE


def _rows(case_no="C-1", run_id="run-1"):
    parsed = {"c02.pass2": PASS2, "c05.verification": VERIFICATION, "c07.retrieval": INDEX}
    return list(Retrieval().rows(run(case_no, run_id), results(**parsed), Reader()))


def test_a_row_per_point_searched_with_what_was_asked_and_what_came_back(roundtrip):
    trip = roundtrip(Retrieval())
    trip.export(_rows())
    rows = trip.rows("points")
    assert [(r["Point"], r["Store"], r["Result"]) for r in rows] == [
        ("v1\nalso C2", "documents.chc", "2 found"),
        ("v2", "documents.chc", "Blocked"),
        ("v10", "documents.cfr_procedures", "Failed: STORE_UNAVAILABLE"),
        ("v11", "documents.chc", "Nothing found"),
    ]  # not the service that isn't connected
    first, last = rows[0], rows[-1]
    assert (first["Claim"], first["Vertical"], last["Claim"], last["Vertical"]) == (
        "C1: Hold not released",
        "HOLD",
        "Case-level check",
        None,
    )
    assert (first["Check"], first["Priority"], first["Question"], first["Expected evidence"]) == (
        "RIGHT (rule)",
        "CORE",
        "QUESTION-v1",
        "the guidance on holds",
    )
    assert (first["Search query"], first["Keywords"]) == ("QUERY-v1", "hold\nholds")
    one, two = first["Passages"].split("\n\n")
    assert one.startswith("1. Pending charges · Releases (https://help.example.com/one)\nT T")
    assert two.startswith("2. ") and "/two" in two and len(two) < 400  # the start of its text only
    assert len({r["Ref"] for r in rows}) == 4


def test_a_passage_is_cited_by_its_pages_or_its_address():
    section = {"document": "Holds", "section": "Release"}
    assert cited({**section, "page_start": 3, "page_end": 3}) == "Holds · Release (p. 3)"
    assert cited({**section, "page_start": 3, "page_end": 5}) == "Holds · Release (pp. 3–5)"
    assert cited({"document": "Holds", "section": ""}) == "Holds"
    assert excerpt("a  b\nc") == "a b c" and excerpt("word " * 100, 12) == "word word…"


def test_relevance_and_whether_it_settles_the_point_are_scored_where_something_was_found(roundtrip):
    trip = roundtrip(Retrieval())
    trip.export([row for n in range(4) for row in _rows(f"C-{n}", f"run-{n}")])
    trip.answer("points", {
        2: {RELEVANT: "Y", SETTLES: "Y"},
        6: {RELEVANT: "Y", SETTLES: "N"},
        10: {RELEVANT: "Partly", SETTLES: "N"},
        5: {MISSED: "Holds after a purchase"},  # nothing found, though there was something
        9: {RELEVANT: "N"},  # nothing was found, so there is nothing to judge
    })  # fmt: skip
    from cfr_v2.evaluation import workbook as wb

    review = wb.read(trip.path, trip.stage.sheets())
    report = trip.stage.score(review)
    assert (report.headline.hits, report.headline.n) == (2.5, 3)
    assert report.counts == {
        "searches": 16,
        "searches that found something": 4,
        "searches reviewed": 3,
        "searches not reviewed": 1,
    }
    assert [(p.line, p.reason.split(",")[0]) for p in review.problems] == [(9, "nothing was found")]
    main = {r[0]: r[1] for r in find(report, "Searches")}
    assert main["Settles the point"] == 1 / 3 and main["Relevant, but leaves the point open"] == 0.5
    assert main["Searches with a missed document named, total"] == 1  # no rate: an empty row says nothing
    assert find(report, "By vertical") == [["HOLD", 3, 2.5 / 3, 1 / 3]]
    empty = {r[0]: r[2] for r in find(report, "Searches that found nothing (no review needed)")}
    assert empty == {"documents.cfr_procedures": 0.0, "documents.chc": 4 / 12}  # a failure isn't "nothing"
    missed = next(t for t in report.texts if t.title == "Documents missed")
    assert missed.rows[0][-1] == "Holds after a purchase"
    assert "Holds after a purchase" not in str(report.json())


def test_an_answer_given_alone_is_counted_and_the_missing_one_reported(roundtrip):
    from cfr_v2.evaluation import workbook as wb

    trip = roundtrip(Retrieval())
    trip.export([row for n in range(3) for row in _rows(f"C-{n}", f"run-{n}")])
    trip.answer("points", {2: {RELEVANT: "Y", SETTLES: "Y"}, 6: {SETTLES: "N"}, 10: {RELEVANT: "N"}})
    review = wb.read(trip.path, trip.stage.sheets())
    report = trip.stage.score(review)
    main = {r[0]: r[1] for r in find(report, "Searches")}
    assert (main["Relevant hits"], main["Settles the point"]) == (0.5, 0.5)
    assert find(report, "By store") == [["documents.chc", 3, 0.5, 0.5]]
    assert [(p.line, p.reason.split(" has")[0]) for p in review.problems] == [
        (6, "Relevant hits?"),
        (10, "Settles the point?"),
    ]


def test_points_without_a_check_or_priority_are_not_called_case_level(roundtrip):
    """verify-1's points have neither."""
    trip = roundtrip(Retrieval())
    gone = ("check_kind", "answer_kind", "priority")
    old = [{k: v for k, v in p.items() if k not in gone} for p in VERIFICATION["points"]]
    parsed = {"c02.pass2": PASS2, "c05.verification": {**VERIFICATION, "points": old}, "c07.retrieval": INDEX}
    trip.export(list(Retrieval().rows(run(), results(**parsed), Reader())))
    trip.answer("points", {2: {RELEVANT: "Y", SETTLES: "Y"}})
    report = trip.score()
    named = [find(report, t)[0][0] for t in ("By check", "By priority", "By vertical")]
    assert named == ["Not given", "Not given", "HOLD"]


def test_a_case_with_a_result_that_cant_be_read_is_skipped_not_cut_short(monkeypatch):
    from cfr_v2.evaluation.source import Reader as StoredReader
    from cfr_v2.evaluation.source import UnreadableEvidenceError

    found = {"a": {"status": "NOT_FOUND"}, "b": Withheld("the store timed out")}
    monkeypatch.setattr(cases, "read_evidence", lambda *a: found)
    with pytest.raises(UnreadableEvidenceError, match="1 of 2 retrieval results can't be read"):
        StoredReader(None, None).evidence(results())
