"""C08's contracts: an answer always shows its evidence, and "can't tell" is never read as "no" (LDR-0062)."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from cfr_v2.contracts import (
    ClaimCoverage,
    CoverageReason,
    CoverageReport,
    CoverageResult,
    EvidencePassage,
    FactRef,
    GuidanceTiming,
    OpenPoint,
    PointCoverage,
    PointOutcome,
    PointPriority,
    PointSource,
    Quote,
    Readiness,
    ReviewCause,
    ReviewFlag,
    SearchSpec,
    SectionRef,
    UnansweredReason,
)

H = "a" * 64
REF = f"sha256:{H}"
R = UnansweredReason
CHC, PROCEDURES, RECORDS = "documents.chc", "documents.cfr_procedures", "structured_data"


def source(service: str = CHC, reason: R | None = None, *, second: bool = False) -> PointSource:
    node = f"retrieve.c1.{service}{'.2' if second else ''}"
    return PointSource(node_id=node, service_id=service, reason=reason, second_search=second)


def quote(service: str = CHC, text: str = "a hold is released after seven days", index: int = 0) -> Quote:
    return Quote(section=SectionRef(service_id=service, source_sha256=H, section_index=index, part=1), text=text)


def fact(service: str = RECORDS) -> FactRef:
    return FactRef(node_id=f"retrieve.c1.{service}", fact_id="f1")


def point(outcome: PointOutcome, *sources: PointSource, **kw) -> PointCoverage:
    return PointCoverage(
        point_id=kw.pop("point_id", "v1"),
        priority=PointPriority.CORE,
        outcome=outcome,
        sources=sources or (source(),),
        **kw,
    )


ANSWERED, PARTIAL, NOT_FOUND, UNAVAILABLE = PointOutcome


@pytest.mark.parametrize(
    "made",
    [
        lambda: point(ANSWERED, quotes=(quote(),), applies_when=("consumer cards",)),
        lambda: point(ANSWERED, source(), source(PROCEDURES), quotes=(quote(), quote(PROCEDURES))),
        lambda: point(ANSWERED, quotes=(quote(PROCEDURES),)),  # a section found for another question
        lambda: point(ANSWERED, source(RECORDS), facts=(fact(),), searched_through=date(2026, 7, 5)),
        lambda: point(ANSWERED, source(), source(PROCEDURES, R.FAILED), quotes=(quote(),)),
        lambda: point(PARTIAL, quotes=(quote(),), missing="what applies to this product"),
        lambda: point(PARTIAL, source(RECORDS), facts=(fact(),), reason=R.TRUNCATED),
        lambda: point(PARTIAL, source(RECORDS), facts=(fact(),), reason=CoverageReason.NOT_DUE_YET),
        lambda: point(NOT_FOUND, follow_up=SearchSpec(query="retry after a decline")),
        lambda: point(NOT_FOUND, source(reason=R.NOTHING_FOUND), reason=R.NOTHING_FOUND),
        lambda: point(NOT_FOUND, source(), source("documents.amex_policies", R.NOT_CONNECTED)),
        lambda: point(UNAVAILABLE, source(RECORDS, R.NOT_CONNECTED), reason=R.NOT_CONNECTED),
        lambda: point(UNAVAILABLE, source(RECORDS, R.NOT_PROVEN), reason=R.NOT_PROVEN),
        lambda: point(UNAVAILABLE, reason=CoverageReason.NOT_VERIFIED),
        lambda: point(NOT_FOUND, source(), source(reason=R.FAILED, second=True)),  # the first outcome stands
        lambda: point(NOT_FOUND, source(reason=R.NOTHING_FOUND), source(second=True)),
        lambda: point(UNAVAILABLE, source(), source(RECORDS, R.FAILED), reason=R.FAILED),
        lambda: point(UNAVAILABLE, reason=R.BLOCKED),  # sections came, and the filter stopped their reading
    ],
)
def test_each_outcome_as_the_design_has_it(made):
    p = made()
    assert p.is_open == (p.outcome is not ANSWERED)
    assert PointCoverage.model_validate_json(p.model_dump_json()) == p


@pytest.mark.parametrize(
    ("made", "said"),
    [
        (lambda: point(ANSWERED), "cites a fact or a quote"),
        (lambda: point(PARTIAL, missing="x"), "cites a fact or a quote"),
        (lambda: point(NOT_FOUND, quotes=(quote(),)), "nothing else does"),
        (lambda: point(ANSWERED, source(reason=R.FAILED), quotes=(quote(),)), "a source that gave something"),
        # "can't tell" is never "there is none"
        (lambda: point(NOT_FOUND, source(RECORDS, R.NOT_PROVEN)), "UNAVAILABLE"),
        (lambda: point(NOT_FOUND, source(reason=R.NOT_CONNECTED)), "may have the answer"),
        (lambda: point(NOT_FOUND, source(), source(PROCEDURES, R.BLOCKED)), "may have the answer"),
        (lambda: point(NOT_FOUND, source(), source(PROCEDURES, R.TRUNCATED)), "may have the answer"),
        (lambda: point(NOT_FOUND, source(), source(RECORDS, R.FAILED)), "only guidance"),
        (lambda: point(UNAVAILABLE, source(RECORDS, R.FAILED), reason=R.NOT_CONNECTED), "one that a source gave"),
        (lambda: point(UNAVAILABLE, source(reason=R.NOTHING_FOUND), reason=R.FAILED), "one that a source gave"),
        (lambda: quote(text=" \n"), "blank"),
        (lambda: point(UNAVAILABLE), "can't have the reason"),
        (lambda: point(UNAVAILABLE, source(reason=R.NOTHING_FOUND), reason=R.NOTHING_FOUND), "can't have the reason"),
        (lambda: point(UNAVAILABLE, reason=CoverageReason.NOT_DUE_YET), "can't have the reason"),
        (lambda: point(ANSWERED, quotes=(quote(),), reason=R.TRUNCATED), "can't have the reason"),
        (lambda: point(NOT_FOUND, source(reason=R.NOTHING_FOUND)), "no section came back"),
        (lambda: point(NOT_FOUND, reason=R.NOTHING_FOUND), "no section came back"),
        (
            lambda: point(UNAVAILABLE, source(reason=R.FAILED), reason=CoverageReason.NOT_VERIFIED),
            "about reading the sections",
        ),
        # a partial answer says what is missing
        (lambda: point(PARTIAL, quotes=(quote(),)), "says what is missing"),
        (lambda: point(ANSWERED, quotes=(quote(),), missing="x"), "nothing is missing"),
        (lambda: point(PARTIAL, quotes=(quote(),), missing="x", reason=R.TRUNCATED), "says what is missing"),
        (lambda: point(PARTIAL, quotes=(quote(),), reason=R.TRUNCATED), "only a fact"),
        (lambda: point(PARTIAL, quotes=(quote(),), missing=" "), "never empty"),
        # evidence is from where it says
        (lambda: point(ANSWERED, facts=(fact(CHC),)), "a record service"),
        (lambda: point(ANSWERED, source(RECORDS), quotes=(quote(),)), "needs guidance"),
        (lambda: point(ANSWERED, source(), source(), quotes=(quote(),)), "listed once"),
        (lambda: point(ANSWERED, quotes=(quote(), quote())), "cited once"),
        (lambda: point(ANSWERED, quotes=(quote(),), searched_through=date(2026, 7, 5)), "only an absence"),
        (
            lambda: point(ANSWERED, source(RECORDS), facts=(fact(),), applies_when=("x",)),
            "guidance that is quoted",
        ),
        (lambda: point(ANSWERED, quotes=(quote(),), follow_up=SearchSpec(query="x")), "fell short"),
        (
            lambda: point(
                PARTIAL, source(RECORDS), facts=(fact(),), reason=R.TRUNCATED, follow_up=SearchSpec(query="x")
            ),
            "fell short",
        ),
        (lambda: point(ANSWERED, quotes=tuple(quote(index=i) for i in range(4))), "at most 3"),
    ],
)
def test_an_outcome_that_claims_too_much_is_refused(made, said):
    with pytest.raises(ValidationError, match=said):
        made()


def test_every_reason_a_service_can_give_has_a_place():
    for reason in set(R) - {R.NOTHING_FOUND}:
        assert point(UNAVAILABLE, source(RECORDS, reason), reason=reason).is_open


def test_reasons_come_back_as_what_they_were():
    for reason in (R.TRUNCATED, CoverageReason.NO_DUE_DATE):
        p = point(PARTIAL, source(RECORDS), facts=(fact(),), reason=reason)
        assert PointCoverage.model_validate_json(p.model_dump_json()).reason is reason
    assert not {r.value for r in R} & {r.value for r in CoverageReason}  # or the two couldn't be told apart


def test_a_section_found_twice_is_one_section():
    passage = EvidencePassage(
        point_id="v1", service_id=CHC, snapshot=REF, document="Holds", source_sha256=H, section_index=2,
        section="Release", part=1, text="…", rank=1,
    )  # fmt: skip
    assert SectionRef.of(passage) == SectionRef.of(passage.model_copy(update={"point_id": "v2", "rank": 4}))


def test_a_quotes_timing_is_unknown_until_told():
    assert quote().timing is GuidanceTiming.UNKNOWN


def test_a_result_has_each_point_once_and_second_searches_only_later():
    one = point(ANSWERED, quotes=(quote(),))
    with pytest.raises(ValidationError, match="one outcome"):
        CoverageResult(run_id="r", claim_id="c1", plan_revision=0, program_version="cover-1", points=(one, one))
    again = point(ANSWERED, source(), source(second=True), quotes=(quote(),))
    assert again.searched_again and not one.searched_again
    with pytest.raises(ValidationError, match="later plan revision"):
        CoverageResult(run_id="r", plan_revision=0, program_version="cover-1", points=(again,))
    assert CoverageResult(run_id="r", plan_revision=1, program_version="cover-1", points=(again,)).claim_id is None


OPEN = OpenPoint(point_id="v1", outcome=UNAVAILABLE, reason=R.NOT_CONNECTED)
READY = ClaimCoverage(claim_id="c3", readiness=Readiness.READY, core_point_ids=("v9",), result_ref=REF)
LIMITED = ClaimCoverage(
    claim_id="c1", readiness=Readiness.LIMITED, core_point_ids=("v1", "v3"), open_points=(OPEN,), result_ref=REF
)
NO_VERTICAL = ClaimCoverage(claim_id="c2", readiness=Readiness.NOT_ASSESSED)


@pytest.mark.parametrize(
    "fields",
    [
        {"readiness": "READY", "core_point_ids": ("v1",), "open_points": (OPEN,)},
        {"readiness": "READY"},  # nothing essential was asked
        {"readiness": "LIMITED", "core_point_ids": ("v1",)},
        {"readiness": "LIMITED", "core_point_ids": ("v3",), "open_points": (OPEN,)},
        {"readiness": "LIMITED", "core_point_ids": ("v1", "v1"), "open_points": (OPEN,)},
        {"readiness": "NOT_ASSESSED", "core_point_ids": ("v1",)},
        {"readiness": "NOT_ASSESSED", "claim_id": None},
    ],
)
def test_readiness_follows_from_the_essential_points(fields):
    with pytest.raises(ValidationError):
        ClaimCoverage(**{"claim_id": "c1", **fields})


def test_a_claim_with_no_essential_point_is_limited_and_an_answered_point_is_not_open():
    assert ClaimCoverage(claim_id="c1", readiness=Readiness.LIMITED).open_points == ()
    with pytest.raises(ValidationError, match="isn't open"):
        OpenPoint(point_id="v1", outcome=ANSWERED)


def test_an_open_point_always_says_why():
    for outcome, reason, missing in (
        (UNAVAILABLE, None, None),
        (NOT_FOUND, R.FAILED, None),
        (PARTIAL, None, None),
        (PARTIAL, None, " "),
    ):
        with pytest.raises(ValidationError):
            OpenPoint(point_id="v1", outcome=outcome, reason=reason, missing=missing)
    assert OpenPoint(point_id="v1", outcome=PARTIAL, missing="the rule for this product").missing


def test_the_report_flags_exactly_the_claims_a_person_must_see():
    flags = (
        ReviewFlag(cause=ReviewCause.LIMITED, claim_id="c1", point_ids=("v1",)),
        ReviewFlag(cause=ReviewCause.NOT_ASSESSED, claim_id="c2"),
    )
    made = {"run_id": "r", "index_ref": REF, "plan_revision": 0}
    report = CoverageReport(**made, claims=(LIMITED, NO_VERTICAL, READY), review=flags)
    assert report.needs_review and CoverageReport.model_validate_json(report.model_dump_json()) == report
    assert not CoverageReport(**made, claims=(READY,)).needs_review
    for claims, review in (
        ((LIMITED,), ()),  # never passed on in silence
        ((READY,), (ReviewFlag(cause=ReviewCause.LIMITED, claim_id="c3"),)),
        ((READY, READY), ()),
        ((READY,), (ReviewFlag(cause=ReviewCause.SEARCH_BLOCKED, claim_id="c9", point_ids=("v9",)),)),
        ((LIMITED,), (flags[0], flags[0])),
    ):
        with pytest.raises(ValidationError):
            CoverageReport(**made, claims=claims, review=review)


def test_a_failure_behind_an_open_point_is_named_in_the_report():
    for reason, cause in (
        (R.FAILED, ReviewCause.RETRIEVAL_FAILED),
        (R.BLOCKED, ReviewCause.SEARCH_BLOCKED),
        (CoverageReason.NOT_VERIFIED, ReviewCause.NOT_VERIFIED),
    ):
        opened = OpenPoint(point_id="v1", outcome=UNAVAILABLE, reason=reason)
        claim = ClaimCoverage(claim_id="c1", readiness=Readiness.LIMITED, core_point_ids=("v1",), open_points=(opened,))
        limited = ReviewFlag(cause=ReviewCause.LIMITED, claim_id="c1", point_ids=("v1",))
        made = {"run_id": "r", "index_ref": REF, "plan_revision": 0, "claims": (claim,)}
        with pytest.raises(ValidationError, match="is flagged"):
            CoverageReport(**made, review=(limited,))
        # a supporting point's failure may be named beside it
        both = ReviewFlag(cause=cause, claim_id="c1", point_ids=("v1", "v2"))
        assert CoverageReport(**made, review=(limited, both)).needs_review


def test_flags_name_the_right_points():
    made = {"run_id": "r", "index_ref": REF, "plan_revision": 0, "claims": (LIMITED,)}
    with pytest.raises(ValidationError, match="names the claim's open points"):
        CoverageReport(**made, review=(ReviewFlag(cause=ReviewCause.LIMITED, claim_id="c1", point_ids=("v99",)),))
    for cause, ids in (
        (ReviewCause.LIMITED, ("v1", "v1")),
        (ReviewCause.LIMITED, ("one",)),
        (ReviewCause.NOT_ASSESSED, ("v1",)),
        (ReviewCause.RETRIEVAL_FAILED, ()),
    ):
        with pytest.raises(ValidationError):
            ReviewFlag(cause=cause, claim_id="c1", point_ids=ids)
