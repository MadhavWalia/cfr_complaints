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


def case(points, claims=None, review=LIMITED, revision=0):
    claims = claims or (ClaimCoverage(claim_id="c1", readiness=Readiness.LIMITED, core_point_ids=("v1",), open_points=(OpenPoint(point_id="v1", outcome=UNAVAILABLE, reason=R.NOT_CONNECTED),)),)  # fmt: skip
    report = CoverageReport(run_id="r", index_ref=REF, plan_revision=revision, claims=claims, review=review)
    return report, [
        CoverageResult(run_id="r", claim_id="c1", plan_revision=revision, program_version="cover-2", points=points)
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
    # v3 and v4: v5 has no better search to try, and v6 isn't essential
    assert t.second_searches == 2 and t.over_limit == 0


def test_more_than_three_count_as_three_and_the_case_is_counted():
    short = [point(NOT_FOUND, follow_up=SearchSpec(query="q"), point_id=f"v{n}") for n in range(1, 6)]
    t = tally([case(short)])
    assert (t.second_searches, t.over_limit) == (3, 1)


def test_what_the_second_search_did_is_counted_by_outcome():
    again = SearchSpec(query="q")
    found = [
        point(ANSWERED, source(), source(second=True), quotes=(quote(),), point_id="v1"),
        point(NOT_FOUND, source(), source(reason=R.FAILED, second=True), follow_up=again, point_id="v2"),
        point(NOT_FOUND, follow_up=again, point_id="v3"),
    ]
    t = tally([case(found, revision=1)])
    assert t.searched_again == {"ANSWERED": 1, "NOT_FOUND": 1}
    assert t.second_searches == 1  # v3 only: v2 was searched again already
    assert "searched again: 2 points, now ANSWERED 1 (50%), NOT_FOUND 1 (50%)" in "\n".join(lines(t))


def test_the_text_holds_counts_and_labels_only():
    found = [point(ANSWERED, quotes=(quote(text="a pending hold is released after seven days"),))]
    text = "\n".join(lines(tally([case(found)])))
    assert "seven days" not in text and "Zephyr" not in text and "cases: 1" in text
    assert "guidance, CORE: 1: ANSWERED 1 (100%)" in text
    assert "\n".join(lines(tally([])))  # nothing read: still says so, without dividing by nothing
