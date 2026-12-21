"""C08's rules in code (LDR-0062 §3.1): when a record answers a point, and when we only can't tell."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from cfr_v2.contracts import (
    AnswerKind,
    CheckKind,
    ClaimVerification,
    ClaimVerificationOutcome,
    CoverageReason,
    CoverageReport,
    EventSummary,
    EvidenceFact,
    EvidencePassage,
    EvidenceRequest,
    EvidenceResult,
    EvidenceResultStatus,
    NeededRecord,
    PointCoverage,
    PointOutcome,
    PointPriority,
    Readiness,
    RequestPoint,
    ReviewCause,
    SearchCondition,
    Searched,
    SearchSpec,
    TaskKind,
    TaskNode,
    UnansweredPoint,
    UnansweredReason,
    Value,
    VerificationPoint,
    VerificationScope,
    VerificationSet,
    request_id_for,
)
from cfr_v2.coverage import (
    Retrieved,
    claims_coverage,
    gather,
    judge_records,
    judge_unread,
    needs_reading,
    review_flags,
)
from cfr_v2.coverage.rules import REASON_ORDER

R = UnansweredReason
H = "a" * 64
REF = f"sha256:{H}"
CHC, PROCEDURES, POLICIES = "documents.chc", "documents.cfr_procedures", "documents.amex_policies"
RECORDS, LETTERS = "structured_data", "correspondence"
ANSWERED, PARTIAL, NOT_FOUND, UNAVAILABLE = PointOutcome
JULY_5 = date(2026, 7, 5)


def a_point(
    point_id="v1", check=CheckKind.HAPPENED, priority=PointPriority.CORE, claim="c1", **kw
) -> VerificationPoint:
    kind = AnswerKind.RULE if check in (CheckKind.EXPECTED, CheckKind.RIGHT, CheckKind.DUE) else AnswerKind.FACT
    return VerificationPoint(
        point_id=point_id,
        scope="CLAIM" if claim else "CASE",
        claim_id=claim,
        question="Was the charge reversed?",
        services=kw.pop("services", (RECORDS,)),
        check_kind=check,
        answer_kind=kind,
        expected_evidence="a reversal",
        priority=priority,
        **kw,
    )


def searched(end=JULY_5, seen=37, start=date(2026, 6, 27)) -> Searched:
    return Searched(
        start=start, end=end, complete_through=end, time_zone="America/Phoenix", records_seen=seen,
        confirmed=tuple(SearchCondition),
    )  # fmt: skip


def a_fact(fact_id="f1", name="charge_reversed", value="49.90", **kw) -> EvidenceFact:
    fields = {
        "fact_id": fact_id,
        "point_id": "v1",
        "name": name,
        "value": Value(value=value) if value is not None else None,
        "source": "billing",
        "observed_at": datetime(2026, 8, 1, tzinfo=UTC),
        "temporal_quality": "HISTORICAL_VERIFIED",
        "account_ref": "A1",
    }
    return EvidenceFact(**fields | kw)


def absence(fact_id="f1", end=JULY_5, start=date(2026, 6, 27), **kw) -> EvidenceFact:
    return a_fact(fact_id, value=None, absent=True, searched=searched(end, start=start), **kw)


def a_passage(service=CHC, point_id="v1") -> EvidencePassage:
    return EvidencePassage(
        point_id=point_id, service_id=service, snapshot=REF, document="Holds", source_sha256=H, section_index=0,
        section="Release", part=1, text="A hold is released after seven days.", rank=1,
    )  # fmt: skip


def got(service, *found, reason: R | None = None, points=("v1",), claim="c1", second=False) -> Retrieved:
    """One service's result: facts or passages, or the reason it has none."""
    scope = VerificationScope.CLAIM if claim else VerificationScope.CASE
    request = EvidenceRequest(
        request_id=request_id_for(scope, claim, service),
        service_id=service,
        scope=scope,
        claim_id=claim,
        statement="a charge was not reversed" if claim else None,
        points=tuple(
            RequestPoint(point_id=p, question="?", search=SearchSpec(query="q") if "documents" in service else None)
            for p in points
        ),
    )
    node = TaskNode(
        node_id=f"retrieve.{claim or 'case'}.{service}{'.2' if second else ''}",
        kind=TaskKind.RETRIEVAL,
        capability_id=service,
        capability_version="1",
        scope=scope,
        claim_id=claim,
        point_ids=points,
        request=request,
    )
    fields = {"unanswered_point_ids": () if found else points}
    status = EvidenceResultStatus.ANSWERED if found else EvidenceResultStatus.NOT_FOUND
    if reason is R.NOT_CONNECTED:
        status = EvidenceResultStatus.NOT_AVAILABLE
    elif reason in (R.FAILED, R.BLOCKED):
        status, fields["error_code"] = EvidenceResultStatus.FAILED, reason.value
        fields["blocked_point_ids"] = points if reason is R.BLOCKED else ()
    elif reason is not None and reason is not R.NOTHING_FOUND:
        needed = NeededRecord(kind="TRANSACTIONS") if reason in (R.NO_THEME, R.NOT_KEPT, R.NO_CHECK) else None
        fields["unanswered_reasons"] = tuple(UnansweredPoint(point_id=p, reason=reason, needed=needed) for p in points)
    kind = "passages" if found and isinstance(found[0], EvidencePassage) else "facts"
    result = EvidenceResult(
        request_id=request.request_id, service_id=service, service_version="1", status=status, **{kind: found}, **fields
    )
    assert result.fits(request)
    return Retrieved(node, result, second)


def judged(*retrieved, point=None, due_on=None) -> PointCoverage:
    (evidence,) = gather([point or a_point()], retrieved)
    return judge_unread(evidence, due_on)


def test_a_fact_answers_and_is_cited():
    c = judged(got(RECORDS, a_fact()))
    assert (c.outcome, c.reason, c.searched_through) == (ANSWERED, None, None)
    assert [(f.node_id, f.fact_id) for f in c.facts] == [("retrieve.c1.structured_data", "f1")]


def test_a_proven_absence_answers_up_to_the_last_day_searched():
    c = judged(got(RECORDS, absence()))
    assert (c.outcome, c.searched_through) == (ANSWERED, JULY_5)
    # two accounts, searched to different days: only the earlier one holds for both
    c = judged(got(RECORDS, absence(), absence("f2", date(2026, 7, 3), account_ref="A2")))
    assert c.searched_through == date(2026, 7, 3)


def test_an_incomplete_fact_is_a_partial_answer_even_beside_whole_ones():
    summary = a_fact(
        name="attempts", value=40, incomplete=R.TRUNCATED, searched=searched(seen=40),
        summary=EventSummary(listed=1, first_on=date(2026, 6, 28), last_on=JULY_5),
    )  # fmt: skip
    event = a_fact("f2", name="attempt", occurred_on=date(2026, 6, 28), listed_in="f1", searched=searched(seen=40))
    c = judged(got(RECORDS, summary, event))
    assert (c.outcome, c.reason, len(c.facts)) == (PARTIAL, R.TRUNCATED, 2)


def test_one_service_with_the_whole_answer_is_enough():
    part = a_fact(incomplete=R.DATA_NOT_LOADED)
    c = judged(got(RECORDS, part), got(LETTERS, a_fact(source="letters")))
    assert (c.outcome, len(c.facts)) == (ANSWERED, 2)
    c = judged(got(RECORDS, a_fact()), got(LETTERS, reason=R.FAILED))
    assert c.outcome is ANSWERED and [s.reason for s in c.sources] == [None, R.FAILED]


@pytest.mark.parametrize(
    ("due_on", "outcome", "reason"),
    [
        (None, PARTIAL, CoverageReason.NO_DUE_DATE),
        (date(2026, 7, 8), PARTIAL, CoverageReason.NOT_DUE_YET),
        (JULY_5, ANSWERED, None),  # the whole day was searched
        (date(2026, 7, 1), ANSWERED, None),
    ],
)
def test_a_promise_is_broken_only_once_its_day_has_passed(due_on, outcome, reason):
    promise = a_point(check=CheckKind.KEPT)
    c = judged(got(RECORDS, absence()), point=promise, due_on=due_on)
    assert (c.outcome, c.reason, c.searched_through) == (outcome, reason, JULY_5)
    # one thing done and another not: still can't be called broken
    c = judged(got(RECORDS, a_fact(name="case_opened"), absence("f2")), point=promise, due_on=due_on)
    assert c.outcome is outcome
    assert judged(got(RECORDS, a_fact()), point=promise, due_on=due_on).outcome is ANSWERED


def test_a_search_that_began_after_the_due_day_cant_show_a_broken_promise():
    late = absence(start=date(2026, 7, 10), end=date(2026, 7, 12))
    promise = a_point(check=CheckKind.KEPT)
    c = judged(got(RECORDS, late), point=promise, due_on=date(2026, 7, 1))
    assert (c.outcome, c.reason) == (PARTIAL, CoverageReason.SEARCHED_LATER)
    c = judged(got(RECORDS, late), got(LETTERS, absence()), point=promise, due_on=date(2026, 7, 1))
    assert c.outcome is ANSWERED  # the other one did search that day


def test_one_service_doesnt_answer_for_what_another_found_missing():
    promise = a_point(check=CheckKind.KEPT)
    done, missing = a_fact(name="case_opened"), absence(name="callback_made")
    c = judged(got(LETTERS, done), got(RECORDS, missing), point=promise)
    assert (c.outcome, c.reason) == (PARTIAL, CoverageReason.NO_DUE_DATE)
    # unless it found that very thing: then they disagree
    c = judged(got(LETTERS, a_fact(name="callback_made")), got(RECORDS, missing), point=promise)
    assert c.outcome is ANSWERED and c.sources_disagree


def test_the_last_day_searched_is_the_best_searchs():
    c = judged(got(RECORDS, absence()), got(LETTERS, absence(end=date(2026, 7, 3))))
    assert c.searched_through == JULY_5


def test_a_failed_second_search_leaves_the_first_outcome():
    rule = a_point(check=CheckKind.RIGHT)
    c = judged(got(CHC), got(CHC, reason=R.FAILED, second=True), point=rule)
    assert (c.outcome, c.reason, c.searched_again) == (NOT_FOUND, R.NOTHING_FOUND, True)


@pytest.mark.parametrize("reason", sorted(set(R) - {R.NOTHING_FOUND, R.BLOCKED}))
def test_a_record_service_with_no_answer_is_never_a_no(reason):
    c = judged(got(RECORDS, reason=reason))
    assert (c.outcome, c.reason) == (UNAVAILABLE, reason)


def test_every_reason_has_its_place_in_the_order():
    assert sorted(REASON_ORDER) == sorted(R)


def test_the_reason_shown_is_the_one_that_says_most():
    c = judged(got(RECORDS, reason=R.NOT_CONNECTED), got(LETTERS, reason=R.NOT_KEPT))
    assert c.reason is R.NOT_KEPT
    c = judged(got(RECORDS, reason=R.NOT_PROVEN), got(LETTERS, reason=R.FAILED))
    assert c.reason is R.FAILED


@pytest.mark.parametrize(
    ("retrieved", "outcome", "reason"),
    [
        ((got(CHC),), NOT_FOUND, R.NOTHING_FOUND),
        ((got(CHC), got(PROCEDURES)), NOT_FOUND, R.NOTHING_FOUND),
        ((got(CHC), got(POLICIES, reason=R.NOT_CONNECTED)), NOT_FOUND, R.NOTHING_FOUND),
        ((got(POLICIES, reason=R.NOT_CONNECTED),), UNAVAILABLE, R.NOT_CONNECTED),
        ((got(CHC), got(PROCEDURES, reason=R.BLOCKED)), UNAVAILABLE, R.BLOCKED),
        ((got(CHC), got(PROCEDURES, reason=R.FAILED)), UNAVAILABLE, R.FAILED),
        ((got(CHC), got(RECORDS, reason=R.NOT_CONNECTED)), UNAVAILABLE, R.NOT_CONNECTED),
    ],
)
def test_guidance_that_found_nothing(retrieved, outcome, reason):
    c = judged(*retrieved, point=a_point(check=CheckKind.RIGHT))
    assert (c.outcome, c.reason) == (outcome, reason)


def test_sections_wait_for_the_reading_call():
    (evidence,) = gather([a_point(check=CheckKind.RIGHT)], [got(CHC, a_passage())])
    assert needs_reading(evidence) and judge_records(evidence) is None
    with pytest.raises(ValueError, match="sections to read"):
        judge_unread(evidence)
    (settled,) = gather([a_point()], [got(CHC, a_passage()), got(RECORDS, a_fact())])
    assert not needs_reading(settled) and judge_unread(settled).outcome is ANSWERED


OTHER = {"source": "ledger"}
NEW_YORK = searched(date(2026, 7, 10)).model_copy(update={"time_zone": "America/New_York"})


def money(amount: str, **kw) -> EvidenceFact:
    return a_fact(**kw).model_copy(update={"value": Value(value=amount, unit="USD")})


def count(n: int, **kw) -> EvidenceFact:
    summary = EventSummary(listed=0, first_on=date(2026, 6, 28), last_on=JULY_5)
    return a_fact(value=n, summary=summary, **{"searched": searched(seen=99), **kw})


@pytest.mark.parametrize(
    ("one", "other", "disagree"),
    [
        (a_fact(), a_fact(**OTHER), False),
        (a_fact(), a_fact(value="59.90", **OTHER), True),
        (a_fact(), a_fact(value="59.90", account_ref="A2", **OTHER), False),  # another account
        (a_fact(), a_fact(name="charge_posted", value="59.90", **OTHER), False),  # another thing
        (a_fact(), absence(**OTHER), True),
        (a_fact(occurred_on=date(2026, 7, 1)), absence(**OTHER), True),
        (a_fact(occurred_on=date(2026, 7, 9)), absence(**OTHER), False),  # after the last day searched
        (a_fact(occurred_on=date(2026, 7, 1)), a_fact(value="59.90", occurred_on=date(2026, 7, 2), **OTHER), False),
        (a_fact(occurred_on=date(2026, 7, 1)), a_fact(value="59.90", occurred_on=date(2026, 7, 1), **OTHER), True),
        (a_fact(incomplete=R.TRUNCATED), a_fact(value="59.90", **OTHER), False),
        (absence(), absence(**OTHER), False),
        (a_fact(incomplete=R.TRUNCATED), absence(**OTHER), True),  # "at least one" and none
        (a_fact(recorded_on=date(2026, 7, 9)), absence(**OTHER), False),
        (money("49.90"), money("49.9", **OTHER), False),
        (money("49.90"), money("49.91", **OTHER), True),
        (count(12), count(40, **OTHER), True),
        (count(12), count(40, searched=searched(date(2026, 7, 20), 99), **OTHER), False),  # over more days
        (count(12), absence(**OTHER), True),
        (
            count(12),
            absence(start=date(2026, 7, 3), end=date(2026, 7, 4), **OTHER),
            False,
        ),  # between its first and last
        # 22:30 on 5 July in Phoenix is 6 July in New York
        (a_fact(occurred_at=datetime(2026, 7, 6, 5, 30, tzinfo=UTC), searched=NEW_YORK), absence(**OTHER), True),
    ],
)
def test_sources_that_cant_both_be_right_are_marked(one, other, disagree):
    assert judged(got(RECORDS, one), got(LETTERS, other)).sources_disagree is disagree
    assert judged(got(LETTERS, other), got(RECORDS, one)).sources_disagree is disagree


def test_a_point_nobody_was_asked_about_is_a_fault():
    with pytest.raises(ValueError, match="no retrieval was asked about v2"):
        gather([a_point("v2")], [got(RECORDS, a_fact())])


def test_a_point_that_doesnt_say_if_it_is_essential_is_refused():
    old = VerificationPoint(point_id="v1", scope="CLAIM", claim_id="c1", question="?", services=(RECORDS,))
    with pytest.raises(ValueError, match="verify-2"):
        judged(got(RECORDS, a_fact()), point=old)


# Readiness


def a_set(points, unrouted=()) -> VerificationSet:
    claims = sorted({c for p in points for c in p.claim_ids})
    entries = [
        ClaimVerification(
            claim_id=c, outcome=ClaimVerificationOutcome.VERIFIED, vertical_id="cbo", routing_outcome="ROUTED",
            point_ids=tuple(p.point_id for p in points if c in p.claim_ids),
        )
        for c in claims
    ]  # fmt: skip
    entries += [ClaimVerification(claim_id=c, outcome="NO_VERTICAL", routing_outcome="UNMAPPED") for c in unrouted]
    items = ({"origin": "s9", "reason": "UNLINKED"},) if any(p.claim_id is None for p in points) else ()
    return VerificationSet(
        case_id="case", run_id="r", claim_set_hash=H, routing_ref=REF, program_version="verify-2",
        evidence_services_version="3", verticals_sha256=H, claims=tuple(entries), points=tuple(points),
        case_level_items=items,
    )  # fmt: skip


def report(points, retrieved, unrouted=()) -> CoverageReport:
    made = a_set(points, unrouted)
    covered = {e.point.point_id: judge_unread(e) for e in gather(points, retrieved)}
    claims = claims_coverage(made, covered, {"c1": REF})
    flags = review_flags(made, covered, claims)
    return CoverageReport(run_id="r", index_ref=REF, plan_revision=0, claims=claims, review=flags)


def causes(r: CoverageReport) -> dict:
    return {(f.cause, f.claim_id): f.point_ids for f in r.review}


def test_a_claim_is_ready_when_its_essential_points_are_answered():
    side = a_point("v2", priority=PointPriority.SUPPORTING)
    r = report([a_point(), side], [got(RECORDS, a_fact()), got(LETTERS, reason=R.NOT_CONNECTED, points=("v2",))])
    (c1,) = r.claims
    assert (c1.readiness, c1.core_point_ids, c1.open_points, c1.result_ref) == (Readiness.READY, ("v1",), (), REF)
    assert not r.needs_review


def test_a_limited_claim_names_its_open_points_and_why():
    r = report([a_point()], [got(RECORDS, reason=R.NOT_CONNECTED)], unrouted=("c2",))
    c1, c2 = r.claims
    assert c1.readiness is Readiness.LIMITED and c2.readiness is Readiness.NOT_ASSESSED
    assert [(p.point_id, p.outcome, p.reason) for p in c1.open_points] == [("v1", UNAVAILABLE, R.NOT_CONNECTED)]
    assert causes(r) == {(ReviewCause.LIMITED, "c1"): ("v1",), (ReviewCause.NOT_ASSESSED, "c2"): ()}


def test_a_claim_with_no_essential_point_is_limited():
    r = report([a_point(priority=PointPriority.SUPPORTING)], [got(RECORDS, a_fact())])
    assert r.claims[0].readiness is Readiness.LIMITED and causes(r) == {(ReviewCause.LIMITED, "c1"): ()}


def test_a_shared_point_counts_for_every_claim_it_serves():
    shared = a_point(shared_with=("c2",))
    own = a_point("v2", claim="c2")
    r = report(
        [shared, own], [got(RECORDS, reason=R.FAILED), got(LETTERS, a_fact(point_id="v2"), points=("v2",), claim="c2")]
    )
    assert [(c.claim_id, c.readiness) for c in r.claims] == [("c1", Readiness.LIMITED), ("c2", Readiness.LIMITED)]
    assert causes(r)[ReviewCause.RETRIEVAL_FAILED, "c2"] == ("v1",)


def test_the_case_level_check_has_its_own_readiness():
    case = a_point("v2", claim=None)
    r = report(
        [a_point(), case], [got(RECORDS, a_fact()), got(LETTERS, reason=R.NOT_CONNECTED, points=("v2",), claim=None)]
    )
    assert [(c.claim_id, c.readiness) for c in r.claims] == [("c1", Readiness.READY), (None, Readiness.LIMITED)]


def test_a_failure_is_flagged_even_where_the_claim_is_ready():
    r = report([a_point()], [got(RECORDS, a_fact()), got(LETTERS, reason=R.FAILED)])
    assert r.claims[0].readiness is Readiness.READY
    assert causes(r) == {(ReviewCause.RETRIEVAL_FAILED, "c1"): ("v1",)}
