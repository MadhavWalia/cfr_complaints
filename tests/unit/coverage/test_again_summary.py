"""Why second searches answer what they do (counts only): how each outcome moved, what the search brought back,
and how far the better search strayed from the first."""

from __future__ import annotations

from cfr_v2.contracts import PointOutcome, SearchSpec, SectionRef, UnansweredReason
from cfr_v2.coverage.again_summary import Searched, lines, similarity, tally
from tests.unit.contracts.test_coverage import CHC, H, point, quote, source

ANSWERED, PARTIAL, NOT_FOUND, _ = PointOutcome
R = UnansweredReason


def ref(index: int) -> SectionRef:
    return SectionRef(service_id=CHC, source_sha256=H, section_index=index, part=1)


def searched(first, final, *, before=(0,), again=(1,), query="pending hold release", follow="days until a hold lapses"):
    return Searched(first, final, query, follow, frozenset(map(ref, before)), frozenset(map(ref, again)))


PART = point(PARTIAL, quotes=(quote(),), missing="how many days", follow_up=SearchSpec(query="q"))


def test_each_point_searched_again_is_sorted_by_what_its_search_brought():
    answered = point(ANSWERED, source(), source(second=True), quotes=(quote(index=1),))
    still = point(PARTIAL, source(), source(second=True), quotes=(quote(),), missing="how many days")
    failed = point(PARTIAL, source(), source(reason=R.FAILED, second=True), quotes=(quote(),), missing="m")
    found = [
        searched(PART, answered),  # new section, answered
        searched(PART, still),  # new section, same thing missing
        searched(PART, still, again=(0,)),  # only what the first search found
        searched(PART, still, again=()),  # nothing at all
        searched(PART, failed, again=()),
    ]
    t = tally([found, []])
    assert (t.points, t.cases) == (5, 1)
    assert t.brought == {"new sections": 2, "only sections found before": 1, "no section": 1, "the search failed": 1}
    assert (t.new_not_improved, t.same_missing) == (1, 1)
    assert t.moves == {("PARTIAL", "ANSWERED"): 1, ("PARTIAL", "PARTIAL"): 4}


def test_a_better_search_close_to_the_first_is_counted_as_nearly_the_same():
    assert similarity("pending hold release days", "release of a pending hold, days") == 1.0
    assert similarity("pending hold release", "merchant refund timing") == 0.0
    copy = searched(PART, PART, again=(0,), follow="the pending hold release")
    t = tally([[copy, searched(PART, PART)]])
    assert t.close == {"only sections found before": 1}


def test_the_text_holds_counts_and_labels_only():
    found = [
        searched(
            PART,
            point(ANSWERED, source(), source(second=True), quotes=(quote(index=1),)),
            query="SECRET-QUERY",
            follow="SECRET-FOLLOW",
        )
    ]
    text = "\n".join(lines(tally([found])))
    assert "SECRET" not in text and "how many days" not in text
    assert "points searched again: 1, in 1 cases" in text
    assert "outcome, first → now: PARTIAL → ANSWERED 1 (100%)" in text
    assert "what the second search brought: new sections 1 (100%)" in text
    assert lines(tally([])) == ["no point was searched again"]


def test_a_first_reading_that_stood_is_counted_apart_from_a_gap_named_again():
    stood = PART.model_copy(update={"sources": (*PART.sources, source(second=True))})  # ``better`` kept the first
    named = point(PARTIAL, source(), source(second=True), quotes=(quote(),), missing="how many days")
    t = tally([[searched(PART, stood), searched(PART, named)]])
    assert (t.new_not_improved, t.first_stood, t.same_missing) == (2, 1, 1)
    assert "a worse second reading, so the first stands, in 1" in "\n".join(lines(t))


def test_a_search_the_results_dont_show_is_never_called_the_same_search():
    assert similarity("", "") == 0.0 and similarity("a b c", "a b c") == 0.0  # no word long enough to compare
    t = tally([[searched(PART, PART, query="", follow="")]])
    assert (t.no_search, t.likeness, t.close) == (1, [], {})
    text = "\n".join(lines(t))
    assert "searches the results don't show, so not compared: 1" in text and "nearly the same" not in text


def test_an_unreadable_retrieval_makes_the_case_unreadable_not_empty():
    import pytest

    from cfr_v2.coverage.__main__ import _sections
    from cfr_v2.results import Withheld

    index = {
        "entries": [
            {"node_id": "retrieve.c1.chc.again", "status": "ANSWERED"},
            {"node_id": "x", "status": "NOT_AVAILABLE"},
        ]
    }
    with pytest.raises(LookupError, match="can't be read"):
        _sections(index, {"retrieve.c1.chc.again": Withheld("no")}, {"retrieve.c1.chc.again"})
    assert _sections({"entries": [index["entries"][1]]}, {}, set()) == {}  # not connected: nothing was asked
