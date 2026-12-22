"""The trial summary (counts only): what it counts, and that nothing of a case gets into it."""

from __future__ import annotations

from cfr_v2.contracts import (
    ClaimCoverage,
    CoverageReport,
    CoverageResult,
    OpenPoint,
    PointOutcome,
    PointPriority,
    Readiness,
    ReviewCause,
    ReviewFlag,
    SearchSpec,
    UnansweredReason,
)
from cfr_v2.coverage.summary import lines, tally
from tests.unit.contracts.test_coverage import RECORDS, REF, fact, point, quote, source

R = UnansweredReason
ANSWERED, PARTIAL, NOT_FOUND, UNAVAILABLE = PointOutcome
SUPPORTING = PointPriority.SUPPORTING


LIMITED = (ReviewFlag(cause=ReviewCause.LIMITED, claim_id="c1", point_ids=("v1",)),)


def case(points, claims=None, review=LIMITED, revision=0, version="cover-2"):
    claims = claims or (ClaimCoverage(claim_id="c1", readiness=Readiness.LIMITED, core_point_ids=("v1",), open_points=(OpenPoint(point_id="v1", outcome=UNAVAILABLE, reason=R.NOT_CONNECTED),)),)  # fmt: skip
    report = CoverageReport(run_id="r", index_ref=REF, plan_revision=revision, claims=claims, review=review)
    return report, [
        CoverageResult(run_id="r", claim_id="c1", plan_revision=revision, program_version=version, points=points)
    ]


def test_it_counts_outcomes_reasons_quotes_and_second_searches():
    found = [
        point(UNAVAILABLE, source(RECORDS, R.NOT_CONNECTED), reason=R.NOT_CONNECTED, point_id="v1"),
        point(ANSWERED, quotes=(quote(), quote(index=1)), applies_when=("Zephyr Card",), point_id="v2"),
        point(NOT_FOUND, follow_up=SearchSpec(query="q"), point_id="v3"),
        point(PARTIAL, quotes=(quote(),), missing="m", follow_up=SearchSpec(query="q"), point_id="v4"),
        point(NOT_FOUND, source(reason=R.NOTHING_FOUND), reason=R.NOTHING_FOUND, point_id="v5"),
        point(NOT_FOUND, point_id="v6").model_copy(update={"priority": SUPPORTING}),
        point(ANSWERED, source(RECORDS), facts=(fact(),), point_id="v7"),
    ]
    t = tally([case(found), case(found[:1])])
    assert t.runs == 2 and t.readiness == {"LIMITED": 2} and t.review == {"LIMITED": 2}
    assert t.outcomes["guidance", "CORE", "NOT_FOUND"] == 2 and t.outcomes["records", "CORE", "UNAVAILABLE"] == 2
    assert t.reasons == {"NOT_CONNECTED": 2, "NOT_FOUND, read": 1, "PARTIAL, read": 1, "NOTHING_FOUND": 1}
    assert (t.answers_with_quotes, t.quotes, t.conditions, t.follow_ups) == (2, 3, 1, 2)
    # v3 and v4 qualified and weren't searched again: v5 has no better search to try, and v6 isn't essential
    assert (t.left_out, t.not_searchable, t.would_qualify) == (0, 2, 0)  # under the limit: chosen, nothing to search


def test_a_run_without_the_second_search_says_what_would_qualify_and_what_the_limit_would_leave_out():
    short = [point(NOT_FOUND, follow_up=SearchSpec(query="q"), point_id=f"v{n}") for n in range(1, 6)]
    t = tally([case(short, version="cover-1"), case(short[:2], version="cover-1")])
    assert (t.would_qualify, t.would_leave_out, t.over_limit, t.left_out) == (7, 2, 1, 0)
    text = "\n".join(lines(t))
    assert (
        "in runs without the second search, would qualify for one: 7 points; the limit of 3 a case would leave out 2, in 1 cases"
        in text
    )
    assert "second searches:" not in text


def test_what_the_second_search_did_is_counted_by_outcome():
    again = SearchSpec(query="q")
    found = [
        point(ANSWERED, source(), source(second=True), quotes=(quote(),), point_id="v1"),
        point(NOT_FOUND, source(), source(reason=R.FAILED, second=True), follow_up=again, point_id="v2"),
        point(NOT_FOUND, follow_up=again, point_id="v3"),
    ]
    t = tally([case(found, revision=1), case(found[:1], revision=1)])
    assert t.searched_again == {"ANSWERED": 2, "NOT_FOUND": 1}
    assert (t.cases_searched, t.left_out, t.not_searchable) == (2, 0, 1)  # v3: within the limit, not searchable
    text = "\n".join(lines(t))
    assert (
        "second searches: 3 points in 2 cases; the limit of 3 a case left out 0 more that qualified, in 0 cases;"
        " 1 chosen had no document store to search again"
    ) in text
    assert "searched again: 3 points, now ANSWERED 2 (67%), NOT_FOUND 1 (33%)" in text


def test_the_text_holds_counts_and_labels_only():
    found = [point(ANSWERED, quotes=(quote(text="a pending hold is released after seven days"),))]
    text = "\n".join(lines(tally([case(found)])))
    assert "seven days" not in text and "Zephyr" not in text and "cases: 1" in text
    assert "guidance, CORE: 1: ANSWERED 1 (100%)" in text
    assert "\n".join(lines(tally([])))  # nothing read: still says so, without dividing by nothing


def test_only_what_is_over_the_limit_counts_as_left_out_by_it():
    again, best = SearchSpec(query="q"), {"quotes": (quote(),)}
    searched = [point(ANSWERED, source(), source(second=True), point_id=f"v{n}", **best) for n in (1, 2, 3)]
    waiting = [point(NOT_FOUND, follow_up=again, point_id=f"v{n}") for n in (4, 5)]
    t = tally([case([*searched, *waiting], revision=1)])
    assert (t.left_out, t.cases_left_out, t.not_searchable) == (2, 1, 0)


def test_a_run_at_a_version_this_code_doesnt_run_is_counted_apart():
    searched = point(ANSWERED, source(), source(second=True), quotes=(quote(),), point_id="v2")
    t = tally([case([point(NOT_FOUND, follow_up=SearchSpec(query="q")), searched], revision=1, version="cover-9")])
    assert (t.unknown_version, t.would_qualify, t.left_out, t.searched_again) == (1, 0, 0, {})
    assert not any(line.startswith(("second searches:", "searched again:")) for line in lines(t))  # counted apart
    assert "runs at a C08 version this code doesn't run, so not counted for second searches: 1" in "\n".join(lines(t))
