"""C05 contracts: verification set, evidence requests and results, and the plan additions."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from cfr_v2.contracts import (
    ANSWER_KINDS,
    RESERVED_CAPABILITIES,
    AnswerKind,
    CaseLevelItem,
    CaseLevelReason,
    CheckKind,
    ClaimRoutingOutcome,
    ClaimVerification,
    ClaimVerificationOutcome,
    ComparedValue,
    EventSummary,
    EvidenceFact,
    EvidenceIndex,
    EvidenceIndexEntry,
    EvidencePassage,
    EvidenceRequest,
    EvidenceResult,
    EvidenceResultStatus,
    EvidenceService,
    EvidenceServiceRegistry,
    ExecutionPlan,
    NeededRecord,
    PlanIssue,
    PlannerSource,
    PlanValidationReport,
    PointPriority,
    ProcedureCitation,
    RecordKind,
    RequestPoint,
    SearchCondition,
    Searched,
    SearchSpec,
    ServiceKind,
    ServiceStatus,
    TaskEdge,
    TaskKind,
    TaskNode,
    TemporalQuality,
    UnansweredPoint,
    UnansweredReason,
    ValidationIssue,
    Value,
    VerificationPoint,
    VerificationScope,
    VerificationSet,
    request_id_for,
    service_problems,
)

H = "a" * 64
REF = "sha256:" + "b" * 64
CLAIM, CASE = VerificationScope.CLAIM, VerificationScope.CASE


def _citation(i: int) -> ProcedureCitation:
    return ProcedureCitation(
        source_sha256=H, file_name="p.pdf", section_index=i, part=1, section_title="s", page_start=1, page_end=1
    )


def _point(pid="v1", scope=CLAIM, claim_id="c1", services=("structured_data",), **kw) -> VerificationPoint:
    return VerificationPoint(point_id=pid, scope=scope, claim_id=claim_id, question="q?", services=services, **kw)


def _verified(claim_id="c1", point_ids=("v1",), sections=2) -> ClaimVerification:
    return ClaimVerification(
        claim_id=claim_id,
        outcome=ClaimVerificationOutcome.VERIFIED,
        vertical_id="AUTHORIZATION",
        routing_outcome=ClaimRoutingOutcome.ROUTED,
        point_ids=point_ids,
        sections_shown=tuple(_citation(i) for i in range(sections)),
    )


def _set(claims, points=(), items=()) -> VerificationSet:
    return VerificationSet(
        case_id="k",
        run_id="r",
        claim_set_hash=H,
        routing_ref=REF,
        program_version="verify-1",
        evidence_services_version="evidence-services-1",
        verticals_sha256=H,
        claims=claims,
        points=points,
        case_level_items=items,
    )


REGISTRY = EvidenceServiceRegistry(
    version="evidence-services-1",
    services=(
        EvidenceService(
            service_id="structured_data",
            version="1",
            kind=ServiceKind.STRUCTURED_DATA,
            status=ServiceStatus.NOT_AVAILABLE,
            description="d",
        ),
        EvidenceService(
            service_id="documents.cfr_procedures",
            version="1",
            kind=ServiceKind.DOCUMENT_SEARCH,
            status=ServiceStatus.AVAILABLE,
            description="d",
        ),
    ),
)


# -- registry ----------------------------------------------------------------------


def test_registry_rejects_duplicate_services_and_answers_lookups():
    assert REGISTRY.available("documents.cfr_procedures")
    assert not REGISTRY.available("structured_data")
    assert not REGISTRY.available("nope")
    with pytest.raises(ValidationError, match="unique"):
        EvidenceServiceRegistry(version="x", services=REGISTRY.services * 2)


@pytest.mark.parametrize("bad", ["Structured", "documents.", "1docs", "documents-chc"])
def test_service_ids_are_dotted_lowercase(bad):
    with pytest.raises(ValidationError):
        EvidenceService(
            service_id=bad, version="1", kind=ServiceKind.STRUCTURED_DATA, status="AVAILABLE", description="d"
        )


# -- verification points and set ------------------------------------------------------


def test_point_scope_and_claim_go_together():
    assert _point(scope=CASE, claim_id=None)
    with pytest.raises(ValidationError, match="names its claim"):
        _point(claim_id=None)
    with pytest.raises(ValidationError, match="names its claim"):
        _point(scope=CASE)


def test_case_points_are_shown_no_sections():
    with pytest.raises(ValidationError, match="no procedure sections"):
        _point(scope=CASE, claim_id=None, sections=("p1",))


@pytest.mark.parametrize(
    ("field", "value"),
    [("origins", ("x1",)), ("origins", ("a1", "a1")), ("sections", ("1",)), ("services", ("a", "a"))],
)
def test_point_ids_are_checked(field, value):
    with pytest.raises(ValidationError):
        _point(**{field: value})


def test_a_point_may_name_several_services():
    p = _point(services=("structured_data", "documents.cfr_procedures"), search_query="dispute timeline")
    assert service_problems((p,), REGISTRY) == []


def test_service_problems_need_the_registry():
    assert service_problems((_point(services=("documents.cfr_procedures",)),), REGISTRY) == [
        "v1: a document search without a query"
    ]
    assert service_problems((_point(search_query="x"),), REGISTRY) == ["v1: a query without a document search"]
    assert service_problems((_point(services=("historical_calls",)),), REGISTRY) == [
        "v1: unknown service historical_calls"
    ]


# -- verify-2 (LDR-0052): what settles a point, the search spec, shared points ----------------

SETTLED = {
    "check_kind": CheckKind.HAPPENED,
    "answer_kind": AnswerKind.FACT,
    "expected_evidence": "the authorization log for the day",
    "priority": PointPriority.CORE,
}


def test_a_verify_1_point_still_loads_and_its_query_becomes_a_search():
    stored = {"point_id": "v1", "scope": "CLAIM", "claim_id": "c1", "question": "q?", "services": ["documents.chc"]}
    p = VerificationPoint.model_validate({**stored, "search_query": "pending holds"})
    assert p.search == SearchSpec(query="pending holds") and p.search_query == "pending holds"
    assert p.check_kind is None and p.priority is None
    assert VerificationPoint.model_validate({**stored, "search_query": None}).search is None
    request = RequestPoint.model_validate({"point_id": "v1", "question": "q?", "search_query": "pending holds"})
    assert request.search_query == "pending holds"
    assert VerificationPoint.model_validate_json(p.model_dump_json()) == p  # saved as search


def test_what_settles_a_point_comes_whole():
    assert _point(**SETTLED).claim_ids == ("c1",)
    for missing in SETTLED:
        with pytest.raises(ValidationError, match="go together"):
            _point(**{k: v for k, v in SETTLED.items() if k != missing})
    with pytest.raises(ValidationError, match="expected_evidence is empty"):
        _point(**{**SETTLED, "expected_evidence": "  "})


@pytest.mark.parametrize("check", list(CheckKind))
@pytest.mark.parametrize("answer", list(AnswerKind))
def test_each_check_takes_only_its_answer_kinds(check, answer):
    kw = {**SETTLED, "check_kind": check, "answer_kind": answer}
    if answer in ANSWER_KINDS[check]:
        assert _point(**kw).answer_kind is answer
    else:
        with pytest.raises(ValidationError, match="can't take"):
            _point(**kw)


def test_only_an_agents_fact_takes_either_answer_kind():
    assert [c for c, kinds in ANSWER_KINDS.items() if len(kinds) == 2] == [CheckKind.TRUE]
    assert set(ANSWER_KINDS) == set(CheckKind)


@pytest.mark.parametrize(
    "kw",
    [
        {"query": " "},
        {"query": "q", "low_level_keywords": ("a",) * 2},
        {"query": "q", "low_level_keywords": ("",)},
        {"query": "q", "low_level_keywords": tuple("abcdefg")},
        {"query": "q", "high_level_keywords": tuple("abcd")},
    ],
)
def test_a_bad_search_is_rejected(kw):
    with pytest.raises(ValidationError):
        SearchSpec(**kw)


def test_a_shared_point_serves_each_of_its_claims():
    shared = _point("v1", shared_with=("c2",))
    assert shared.claim_ids == ("c1", "c2")
    found = _set((_verified("c1", ("v1",)), _verified("c2", ("v1", "v2"))), (shared, _point("v2", claim_id="c2")))
    assert [p.point_id for p in found.points_for("c2")] == ["v1", "v2"]
    assert [p.point_id for p in found.points_for("c1")] == ["v1"]
    with pytest.raises(ValidationError, match="point_ids do not match"):  # c2 must list it
        _set((_verified("c1", ("v1",)), _verified("c2", ())), (shared,))
    unrouted = ClaimVerification(
        claim_id="c2", outcome=ClaimVerificationOutcome.NO_VERTICAL, routing_outcome=ClaimRoutingOutcome.UNMAPPED
    )
    with pytest.raises(ValidationError, match="not VERIFIED"):
        _set((_verified("c1", ("v1",)), unrouted), (shared,))


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"scope": CASE, "claim_id": None, "shared_with": ("c2",)}, "only a CLAIM point"),
        ({"shared_with": ("c1",)}, "each once"),
        ({"shared_with": ("c2", "c2")}, "each once"),
    ],
)
def test_bad_sharing_is_rejected(kw, match):
    with pytest.raises(ValidationError, match=match):
        _point(**kw)


def test_a_service_must_give_the_points_answer_kind():
    rules_only = EvidenceService(
        service_id="documents.chc",
        version="1",
        kind=ServiceKind.DOCUMENT_SEARCH,
        status=ServiceStatus.AVAILABLE,
        description="d",
        answers=(AnswerKind.RULE,),
    )
    registry = EvidenceServiceRegistry(version="x", services=(*REGISTRY.services, rules_only))
    fact = _point(services=("documents.chc",), search=SearchSpec(query="q"), **SETTLED)
    assert service_problems((fact,), registry) == ["v1: documents.chc gives no FACT answers"]
    assert service_problems((_point(**SETTLED),), registry) == []  # no catalogue: any kind
    assert rules_only.can_answer(AnswerKind.RULE) and REGISTRY.services[0].can_answer(AnswerKind.RULE)


def test_the_case_conduct_check_has_a_reserved_capability():
    assert RESERVED_CAPABILITIES[TaskKind.CASE_CONDUCT] == "c09.case_conduct"
    assert {PlanIssue.SERVICES_VERSION_MISMATCH, PlanIssue.UNANSWERABLE_POINTS, PlanIssue.CORE_UNANSWERABLE} <= set(
        PlanIssue
    )


def test_claim_outcome_follows_routing():
    with pytest.raises(ValidationError, match="ROUTED"):
        ClaimVerification(
            claim_id="c1", outcome=ClaimVerificationOutcome.VERIFIED, routing_outcome=ClaimRoutingOutcome.UNMAPPED
        )
    with pytest.raises(ValidationError, match="names its vertical"):
        ClaimVerification(
            claim_id="c1", outcome=ClaimVerificationOutcome.VERIFIED, routing_outcome=ClaimRoutingOutcome.ROUTED
        )
    with pytest.raises(ValidationError, match="no vertical, points"):
        ClaimVerification(
            claim_id="c1",
            outcome=ClaimVerificationOutcome.NO_VERTICAL,
            routing_outcome=ClaimRoutingOutcome.NO_ELIGIBLE_VERTICAL,
            point_ids=("v1",),
        )


def test_case_level_items_name_claims_only_when_moved_from_them():
    assert CaseLevelItem(origin="r1", reason=CaseLevelReason.UNLINKED)
    assert CaseLevelItem(origin="s2", reason=CaseLevelReason.FROM_UNROUTED_CLAIM, claim_ids=("c2",))
    with pytest.raises(ValidationError):
        CaseLevelItem(origin="s2", reason=CaseLevelReason.FROM_UNROUTED_CLAIM)
    with pytest.raises(ValidationError):
        CaseLevelItem(origin="a1", reason=CaseLevelReason.UNLINKED)  # allegations always belong to a claim


def _unrouted(claim_id="c2"):
    return ClaimVerification(
        claim_id=claim_id, outcome=ClaimVerificationOutcome.NO_VERTICAL, routing_outcome=ClaimRoutingOutcome.UNMAPPED
    )


def test_a_valid_set_with_a_case_level_branch():
    vs = _set(
        (_verified(), _unrouted()),
        points=(_point(sections=("p2",)), _point("v2", scope=CASE, claim_id=None, origins=("r1",))),
        items=(CaseLevelItem(origin="r1", reason=CaseLevelReason.FROM_UNROUTED_CLAIM, claim_ids=("c2",)),),
    )
    assert vs.covers({"c1", "c2"}) and not vs.covers({"c1"})
    assert [p.point_id for p in vs.points_for(None)] == ["v2"]


@pytest.mark.parametrize(
    ("claims", "points", "match"),
    [
        ((_verified(), _verified()), (_point(),), "one ClaimVerification"),
        ((_verified(point_ids=("v1",)),), (_point(), _point()), "unique"),
        ((_verified(point_ids=()), _unrouted()), (_point(claim_id="c2"),), "not a VERIFIED claim"),
        ((_verified(point_ids=("v1", "v2")),), (_point(),), "do not match"),
        ((_verified(sections=1),), (_point(sections=("p2",)),), "not shown"),
        ((_verified(),), (_point(), _point("v2", scope=CASE, claim_id=None)), "need case-level items"),
    ],
)
def test_inconsistent_sets_are_rejected(claims, points, match):
    with pytest.raises(ValidationError, match=match):
        _set(claims, points)


# -- evidence requests and results ---------------------------------------------------------


def _request(scope=CLAIM, claim_id="c1", service_id="structured_data", **kw) -> EvidenceRequest:
    body = {"statement": "the second charge was not reversed"} if scope is CLAIM else {}
    return EvidenceRequest(
        request_id=request_id_for(scope, claim_id, service_id),
        service_id=service_id,
        scope=scope,
        claim_id=claim_id,
        points=(RequestPoint(point_id="v1", question="q?"),),
        case_received_date=date(2026, 11, 2),
        **{**body, **kw},
    )


def test_request_ids_are_stable_and_checked():
    assert request_id_for(CLAIM, "c1", "structured_data") == "claim-c1-structured_data"
    assert request_id_for(CASE, None, "historical_calls") == "case-case-historical_calls"
    with pytest.raises(ValidationError, match="does not match"):
        EvidenceRequest(
            request_id="x",
            service_id="structured_data",
            scope=CLAIM,
            claim_id="c1",
            statement="s",
            points=(RequestPoint(point_id="v1", question="q?"),),
            case_received_date=date(2026, 11, 2),
        )


def test_case_requests_carry_no_claim_context():
    assert _request(scope=CASE, claim_id=None, service_id="historical_calls", lookback_months=6)
    with pytest.raises(ValidationError, match="no claim context"):
        _request(scope=CASE, claim_id=None, account_refs=("A1",))


@pytest.mark.parametrize(
    "kw",
    [
        {"account_refs": ("4111111111111111",)},
        {"account_refs": ("A1", "A1")},
        {"event_window_start": date(2026, 10, 2), "event_window_end": date(2026, 10, 1)},
        {"lookback_months": 0},
        {"statement": None},
    ],
)
def test_bad_requests_are_rejected(kw):
    with pytest.raises(ValidationError):
        _request(**kw)


def _fact(point_id="v1", fact_id=None, **kw) -> EvidenceFact:
    body = {
        "fact_id": fact_id or f"f{point_id[1:]}",
        "point_id": point_id,
        "name": "charge_reversed",
        "value": Value(value=True),
        "source": "label",
        "observed_at": datetime(2026, 11, 3, tzinfo=UTC),
        "temporal_quality": TemporalQuality.HISTORICAL_VERIFIED,
    }
    return EvidenceFact(**{**body, **kw})


def _why(**reasons: str) -> tuple[UnansweredPoint, ...]:
    """``v2="NO_KEY"``; a missing source names the kind of record it needed."""
    missing = {"NO_THEME", "NOT_KEPT", "NO_CHECK"}
    needed = NeededRecord(kind=RecordKind.MESSAGE_DELIVERY)
    return tuple(
        UnansweredPoint(point_id=p, reason=r, needed=needed if r in missing else None) for p, r in reasons.items()
    )


def _result(status, facts=(), unanswered=(), reason="NO_HISTORY") -> EvidenceResult:
    return EvidenceResult(
        request_id="claim-c1-structured_data",
        service_id="structured_data",
        service_version="1",
        status=status,
        facts=facts,
        unanswered_point_ids=unanswered,
        unanswered_reasons=_why(**dict.fromkeys(unanswered, reason)),
        error_code="STORE_UNAVAILABLE" if status is EvidenceResultStatus.FAILED else None,
    )


def test_result_status_matches_its_payload():
    assert _result(EvidenceResultStatus.ANSWERED, (_fact(),)).fits(_request())
    assert _result(EvidenceResultStatus.FAILED)  # "cannot tell", never "no"
    for status, facts, unanswered in [
        (EvidenceResultStatus.FAILED, (_fact(),), ()),
        (EvidenceResultStatus.NOT_AVAILABLE, (_fact(),), ()),
        (EvidenceResultStatus.ANSWERED, (_fact(),), ("v2",)),
        (EvidenceResultStatus.PARTIAL, (), ("v2",)),
        (EvidenceResultStatus.PARTIAL, (_fact(),), ("v1",)),
    ]:
        with pytest.raises(ValidationError):
            _result(status, facts, unanswered)


def test_a_result_fits_only_its_request():
    assert not _result(EvidenceResultStatus.ANSWERED, (_fact("v9"),)).fits(_request())
    assert not _result(EvidenceResultStatus.FAILED).fits(_request(service_id="documents.cfr_procedures"))


# -- what a record service says: facts, and why there is none (LDR-0060) ----------------------

SEARCHED = Searched(
    start=date(2026, 6, 1),
    end=date(2026, 6, 30),
    complete_through=date(2026, 7, 2),
    time_zone="America/Phoenix",
    records_seen=60,
    confirmed=tuple(SearchCondition),
)
ABSENT = {"value": None, "absent": True, "searched": SEARCHED}


def _searched(**kw) -> Searched:
    return Searched.model_validate(SEARCHED.model_dump() | kw)


def test_a_fact_says_when_it_happened_where_it_was_looked_for_and_what_it_compares():
    sides = (
        ComparedValue(source="rli", value="5000.00", unit="USD", as_of=date(2026, 6, 3)),
        ComparedValue(source="account_history", value="2000.50", unit="USD", as_of=date(2026, 6, 30)),
    )
    for fact in (
        _fact(account_ref="A1", check="events_in_window", occurred_at=datetime(2026, 6, 27, tzinfo=UTC)),
        _fact(occurred_on=date(2026, 6, 27), recorded_on=date(2026, 6, 29), searched=SEARCHED),
        _fact(check="compare_values", value=Value(value="DIFFERENT"), compared=sides),
        _fact(value=Value(value=3), incomplete="TRUNCATED"),
        _fact(**ABSENT),
    ):
        assert EvidenceFact.model_validate_json(fact.model_dump_json()) == fact


@pytest.mark.parametrize(
    "value", [Value(value=True), Value(value=1), Value(value="1"), Value(value="-0.10", unit="USD")]
)
def test_a_value_comes_back_as_it_was(value):
    again = Value.model_validate_json(value.model_dump_json())
    assert again == value and type(again.value) is type(value.value)


@pytest.mark.parametrize(
    "kw",
    [{"value": 49.9}, {"value": float("nan")}, {"value": 2.0}, {"value": None}, {"value": " "}, {"value": [1]}]
    + [{"value": v, "unit": "USD"} for v in (50, "49,90", "NaN", "1e3", True)],
)
def test_a_value_is_exact_and_never_empty(kw):
    with pytest.raises(ValidationError):
        Value(**kw)


@pytest.mark.parametrize("missing", list(SearchCondition))
def test_an_absence_needs_every_condition_confirmed(missing):
    some = _searched(confirmed=tuple(c for c in SearchCondition if c is not missing))
    assert _fact(searched=some).searched.can_prove_absence is False  # found facts needn't prove it
    with pytest.raises(ValidationError, match="every condition"):
        _fact(**{**ABSENT, "searched": some})


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"value": None}, "has a value"),
        ({"absent": True, "searched": SEARCHED}, "has a value"),
        ({**ABSENT, "searched": None}, "every condition"),
        ({**ABSENT, "temporal_quality": TemporalQuality.CURRENT_ONLY}, "keeps history"),
        ({**ABSENT, "occurred_on": date(2026, 6, 2)}, "no time"),
        ({**ABSENT, "incomplete": "TRUNCATED"}, "needs all the data"),
        ({"incomplete": "NO_KEY"}, "wasn't loaded or was cut off"),
        ({"occurred_on": date(2026, 6, 2), "occurred_at": datetime(2026, 6, 2, tzinfo=UTC)}, "not both"),
        ({"compared": (ComparedValue(source="rli", value=1),)}, "at least two"),
        ({"compared": (ComparedValue(source="rli", value=1),) * 2, "incomplete": "TRUNCATED"}, "needs all the data"),
        ({"searched": SEARCHED, "occurred_on": date(2026, 7, 1)}, "inside the dates"),
        ({"searched": SEARCHED, "occurred_at": datetime(2026, 7, 1, 7, tzinfo=UTC)}, "inside the dates"),
        ({"searched": SEARCHED, "observed_at": datetime(2026, 7, 3, 1, tzinfo=UTC)}, "once it is over"),  # 2 July there
        ({"value": Value(value=False)}, "is an absence"),
        ({"value": Value(value=0), "check": "events_in_window"}, "is an absence"),
        ({"outside_request": True}, "names its account"),
        ({"account_ref": "371234567890123"}, "pattern"),
        ({"fact_id": "1"}, "pattern"),
        ({"check": "Events In Window"}, "pattern"),
    ],
)
def test_a_fact_that_claims_too_much_is_rejected(kw, match):
    with pytest.raises(ValidationError, match=match):
        _fact(**kw)


def test_days_are_the_sources_own():
    assert _fact(searched=SEARCHED, occurred_at=datetime(2026, 7, 1, 6, 59, tzinfo=UTC))  # still 30 June there
    assert _fact(searched=SEARCHED, observed_at=datetime(2026, 7, 3, 7, tzinfo=UTC))


def test_zero_of_something_is_a_value():
    assert _fact(value=Value(value=0, unit="days")) and _fact(value=Value(value="0.00", unit="USD"))


def test_a_search_cant_find_more_than_it_saw():
    none = _searched(records_seen=0)
    assert _fact(**{**ABSENT, "searched": none})
    with pytest.raises(ValidationError, match="than it saw"):
        _fact(searched=none, occurred_on=date(2026, 6, 2))
    with pytest.raises(ValidationError, match="than it saw"):
        _events(3, count=61)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"start": date(2026, 7, 1)}, "before it starts"),
        ({"complete_through": date(2026, 6, 29)}, "last complete day"),
        ({"confirmed": (SearchCondition.KEY_WORKS,) * 2}, "confirmed once"),
        ({"records_seen": -1}, "greater"),
        ({"time_zone": "Phoenix"}, "time zone"),
        ({"time_zone": ""}, "time zone"),
    ],
)
def test_a_search_ends_on_a_complete_day(kw, match):
    with pytest.raises(ValidationError, match=match):
        _searched(**kw)


def _events(listed: int, count: int = 40, **kw) -> tuple[EvidenceFact, ...]:
    summary = EventSummary(
        listed=listed, first_on=date(2026, 6, 2), last_on=date(2026, 6, 28), total=Value(value="812.40", unit="USD")
    )
    head = _fact(fact_id="f1", value=Value(value=count), searched=SEARCHED, summary=summary, **kw)
    day = date(2026, 6, 3)
    return (head, *(_fact(fact_id=f"f{i + 2}", occurred_on=day, listed_in="f1") for i in range(listed)))


def test_many_events_come_as_a_summary_and_the_ones_that_matter():
    result = _result(EvidenceResultStatus.ANSWERED, _events(20))
    assert (result.facts[0].value.value, len(result.facts)) == (40, 21)
    assert _result(EvidenceResultStatus.ANSWERED, tuple(_fact(fact_id=f"f{i}") for i in range(1, 21)))


def test_facts_that_dont_agree_with_each_other_are_rejected():
    head, *listed = _events(3)
    absent = _fact(fact_id="f9", **ABSENT)
    for facts, match in [
        ((head, *listed[:2]), "how many of its events"),
        (tuple(listed), "belongs to a summary"),
        ((head, *listed[:2], _fact("v2", fact_id="f8", occurred_on=date(2026, 6, 3), listed_in="f1")), "is about"),
        ((head, *listed[:2], listed[2].model_copy(update={"account_ref": "A9"})), "is about"),
        ((head, *listed[:2], listed[2].model_copy(update={"occurred_on": date(2026, 6, 29)})), "first and last"),
        ((*_events(20), _fact(fact_id="f30")), "at most 20"),
        ((_fact(), _fact()), "own id"),
        (tuple(_fact(fact_id=f"f{i}") for i in range(1, 22)), "at most 20"),
        ((_fact(), absent), "both found and absent"),
    ]:
        with pytest.raises(ValidationError, match=match):
            _result(EvidenceResultStatus.ANSWERED, facts)
    other_account = _fact(account_ref="A2")  # absent on one account and found on another: two facts
    assert _result(EvidenceResultStatus.ANSWERED, (other_account, absent))
    with pytest.raises(ValidationError, match="number of events"):
        _events(3, count=2)
    with pytest.raises(ValidationError):
        _events(21)


def test_a_result_says_why_each_point_is_unanswered():
    partial = _result(EvidenceResultStatus.PARTIAL, (_fact(),), ("v2",))
    assert (partial.why_unanswered("v1"), partial.why_unanswered("v2")) == (None, UnansweredReason.NO_HISTORY)
    with pytest.raises(ValueError, match="not asked"):
        partial.why_unanswered("v9")
    assert _result(EvidenceResultStatus.FAILED).why_unanswered("v1") is UnansweredReason.FAILED
    assert _result(EvidenceResultStatus.NOT_AVAILABLE).why_unanswered("v1") is UnansweredReason.NOT_CONNECTED
    searched = _found(EvidenceResultStatus.NOT_FOUND, unanswered_point_ids=("v1", "v2"), blocked_point_ids=("v2",))
    assert searched.why_unanswered("v1") is UnansweredReason.NOTHING_FOUND  # a document search, which looked
    assert searched.why_unanswered("v2") is UnansweredReason.BLOCKED


def test_the_points_a_service_could_not_look_for_are_told_apart():
    def nothing(reason):
        return _result(EvidenceResultStatus.NOT_FOUND, unanswered=("v1",), reason=reason).unsearched_point_ids

    assert nothing("NOT_PROVEN") == ()  # it looked
    assert nothing("DATA_NOT_LOADED") == nothing("NOT_KEPT") == ("v1",)


def test_a_result_stored_before_reasons_were_kept_still_loads():
    stored = _found(EvidenceResultStatus.NOT_FOUND, unanswered_point_ids=("v1",)).model_dump(mode="json")
    for later in ("unanswered_reasons", "records_ref"):
        del stored[later]
    assert EvidenceResult.model_validate(stored).why_unanswered("v1") is UnansweredReason.NOTHING_FOUND
    entry = EvidenceIndexEntry(node_id="a", service_id="documents.chc", status="NOT_FOUND", result_ref=REF)
    old = entry.model_dump(mode="json")
    del old["unsearched_point_ids"]
    assert EvidenceIndexEntry.model_validate(old) == entry


@pytest.mark.parametrize(
    ("status", "kw", "match"),
    [
        ("NOT_FOUND", {"unanswered_point_ids": ("v1",)}, "has one reason"),  # could it look, or not?
        ("PARTIAL", {"facts": (_fact(),), "unanswered_point_ids": ("v2",)}, "has one reason"),
        ("NOT_FOUND", {"unanswered_point_ids": ("v1", "v2"), "unanswered_reasons": _why(v1="NO_KEY")}, "has one"),
        ("ANSWERED", {"facts": (_fact(),), "unanswered_reasons": _why(v1="NO_KEY")}, "has one"),
        ("NOT_FOUND", {"unanswered_point_ids": ("v1",), "unanswered_reasons": _why(v1="NO_KEY") * 2}, "has one"),
        ("NOT_FOUND", {"unanswered_point_ids": ("v1",), "unanswered_reasons": _why(v1="BLOCKED")}, "itself"),
        ("NOT_FOUND", {"unanswered_point_ids": ("v1",), "unanswered_reasons": _why(v1="NOTHING_FOUND")}, "NOT_PROVEN"),
        (
            "FAILED",
            {"unanswered_point_ids": ("v1",), "unanswered_reasons": _why(v1="NO_KEY"), "error_code": "X"},
            "reason for all",
        ),
    ],
)
def test_a_record_service_gives_each_unanswered_point_one_reason(status, kw, match):
    with pytest.raises(ValidationError, match=match):
        EvidenceResult(
            request_id="claim-c1-structured_data",
            service_id="structured_data",
            service_version="1",
            status=status,
            **kw,
        )


def test_a_missing_source_names_the_kind_of_record_and_nothing_about_the_customer():
    with pytest.raises(ValidationError, match="names the kind"):
        UnansweredPoint(point_id="v1", reason="NOT_KEPT")
    with pytest.raises(ValidationError, match="names the kind"):
        UnansweredPoint(point_id="v1", reason="NO_KEY", needed=NeededRecord(kind="DISPUTES"))
    assert NeededRecord(kind="OTHER", description="branch visit records")
    for kw in (
        {"kind": "OTHER"},
        {"kind": "OTHER", "description": "  "},
        {"kind": "DISPUTES", "description": "x"},
        {"kind": "OTHER", "description": "case 1234"},
        {"kind": "OTHER", "description": "a@example.com"},
        {"kind": "OTHER", "description": "x" * 81},
    ):
        with pytest.raises(ValidationError):
            NeededRecord(**kw)


def test_a_fact_about_an_account_the_request_didnt_name_says_so():
    request = _request(account_refs=("A1",))
    for account, outside, fits in (("A1", False, True), ("A2", True, True), ("A2", False, False), ("A1", True, False)):
        fact = _fact(account_ref=account, outside_request=outside)
        assert _result(EvidenceResultStatus.ANSWERED, (fact,)).fits(request) is fits
    assert _result(EvidenceResultStatus.ANSWERED, (_fact(),)).fits(request)  # about the customer, not an account
    assert _result(EvidenceResultStatus.ANSWERED, (_fact(account_ref="A2"),)).fits(_request())  # none was named


# -- C07: passages, nothing found, the index ------------------------------------------------


def _passage(point_id="v1", rank=1, **kw) -> EvidencePassage:
    fields = {
        "service_id": "documents.chc",
        "snapshot": REF,
        "document": "Pending charges",
        "source_sha256": H,
        "section_index": 0,
        "section": "Releases",
        "part": 1,
        "url": "https://help.example.com/pending",
        "text": "A merchant releases a pending charge.",
    }
    return EvidencePassage(point_id=point_id, rank=rank, **{**fields, **kw})


def _found(status, **kw) -> EvidenceResult:
    return EvidenceResult(
        request_id="claim-c1-documents.chc", service_id="documents.chc", service_version="1", status=status, **kw
    )


def test_a_document_search_answers_with_passages():
    result = _found(EvidenceResultStatus.PARTIAL, passages=(_passage(), _passage(rank=2)), unanswered_point_ids=("v2",))
    assert result.answered_point_ids == {"v1"}
    assert EvidenceResult.model_validate_json(result.model_dump_json()) == result
    assert _passage(url=None, page_start=3, page_end=4)
    for pages in ({"page_start": 3}, {"page_start": 4, "page_end": 3}):
        with pytest.raises(ValidationError, match="pages|page"):
            _passage(**pages)


@pytest.mark.parametrize(
    ("status", "kw", "match"),
    [
        ("ANSWERED", {}, "ANSWERED"),
        ("ANSWERED", {"facts": (_fact("v2"),), "passages": (_passage(),)}, "never both"),
        ("ANSWERED", {"passages": (_passage(service_id="documents.cfr_procedures"),)}, "own service"),
        ("ANSWERED", {"passages": (_passage(), _passage())}, "own rank"),
        ("ANSWERED", {"passages": (_passage(),), "error_code": "X"}, "error code"),
        ("NOT_FOUND", {}, "names the points"),
        ("NOT_FOUND", {"passages": (_passage(),), "unanswered_point_ids": ("v2",)}, "carries no"),
        ("NOT_FOUND", {"unanswered_point_ids": ("v1",), "blocked_point_ids": ("v1",)}, "FAILED, not NOT_FOUND"),
        ("NOT_FOUND", {"unanswered_point_ids": ("v1", "v1")}, "listed once"),
        (
            "PARTIAL",
            {"passages": (_passage(),), "unanswered_point_ids": ("v2",), "blocked_point_ids": ("v1",)},
            "one of",
        ),
        ("FAILED", {}, "error code"),
    ],
)
def test_bad_document_results_are_rejected(status, kw, match):
    with pytest.raises(ValidationError, match=match):
        _found(EvidenceResultStatus(status), **kw)


def test_nothing_found_is_not_a_failure_and_a_blocked_point_is_told_apart():
    nothing = _found(EvidenceResultStatus.NOT_FOUND, unanswered_point_ids=("v1", "v2"), blocked_point_ids=("v2",))
    assert nothing.error_code is None and nothing.blocked_point_ids == ("v2",)
    blocked = _found(
        EvidenceResultStatus.FAILED, unanswered_point_ids=("v1",), blocked_point_ids=("v1",), error_code="BLOCKED"
    )
    assert blocked.status is EvidenceResultStatus.FAILED


def test_a_result_that_loses_a_point_does_not_fit():
    both = tuple(RequestPoint(point_id=p, question="q?") for p in ("v1", "v2"))
    request = _request().model_copy(update={"points": both})
    assert not _result(EvidenceResultStatus.ANSWERED, (_fact(),)).fits(request)  # v2 is never mentioned
    assert _result(EvidenceResultStatus.PARTIAL, (_fact(),), ("v2",)).fits(request)
    assert _result(EvidenceResultStatus.NOT_AVAILABLE).fits(request)


def test_the_index_has_one_entry_per_node_and_says_when_a_retrieval_failed():
    def entry(node, status):
        return EvidenceIndexEntry(node_id=node, service_id="documents.chc", status=status, result_ref=REF)

    quiet = (entry("a", EvidenceResultStatus.NOT_FOUND), entry("b", EvidenceResultStatus.NOT_AVAILABLE))
    index = {"run_id": "r", "plan_ref": REF, "plan_revision": 0}
    assert not EvidenceIndex(**index, entries=quiet).needs_review
    assert EvidenceIndex(**index, entries=(*quiet, entry("c", EvidenceResultStatus.FAILED))).needs_review
    blocked = quiet[0].model_copy(update={"node_id": "d", "blocked_point_ids": ("v2",)})
    assert EvidenceIndex(**index, entries=(*quiet, blocked)).needs_review  # "nothing found" may not be true
    with pytest.raises(ValidationError, match="one entry"):
        EvidenceIndex(**index, entries=quiet[:1] * 2)


# -- plan additions ----------------------------------------------------------------------


def _retrieval(request: EvidenceRequest, runnable=True) -> TaskNode:
    return TaskNode(
        node_id=f"retrieve.{request.claim_id or 'case'}.{request.service_id}",
        kind=TaskKind.RETRIEVAL,
        capability_id=request.service_id,
        capability_version="1",
        claim_id=request.claim_id,
        scope=request.scope,
        point_ids=request.point_ids,
        request=request,
        runnable=runnable,
    )


def _stage(node_id, kind, claim_id=None, scope=CLAIM) -> TaskNode:
    return TaskNode(
        node_id=node_id,
        kind=kind,
        capability_id=RESERVED_CAPABILITIES[kind],
        capability_version="reserved",
        claim_id=claim_id,
        scope=scope,
    )


def test_retrieval_tasks_match_their_request():
    request = _request()
    assert _retrieval(request, runnable=False)
    with pytest.raises(ValidationError, match="service, scope and claim"):
        TaskNode(
            node_id="n",
            kind=TaskKind.RETRIEVAL,
            capability_id="other",
            capability_version="1",
            claim_id="c1",
            point_ids=("v1",),
            request=request,
        )
    with pytest.raises(ValidationError, match="exactly its request's points"):
        TaskNode(
            node_id="n",
            kind=TaskKind.RETRIEVAL,
            capability_id="structured_data",
            capability_version="1",
            claim_id="c1",
            request=request,
        )


def test_only_retrievals_carry_requests_or_can_be_not_runnable():
    with pytest.raises(ValidationError, match="only a RETRIEVAL"):
        TaskNode(
            node_id="n",
            kind=TaskKind.COVERAGE,
            capability_id="c08.coverage",
            capability_version="reserved",
            runnable=False,
        )
    with pytest.raises(ValidationError, match="no claim or vertical"):
        _stage("coverage.case", TaskKind.COVERAGE, claim_id="c1", scope=CASE)


def test_plan_counts_its_runnable_retrievals():
    nodes = (
        _retrieval(_request(), runnable=False),
        _retrieval(_request(service_id="documents.cfr_procedures")),
        _stage("coverage.c1", TaskKind.COVERAGE, "c1"),
    )
    edges = tuple(TaskEdge(upstream=n.node_id, downstream="coverage.c1") for n in nodes[:2])
    body = {
        "run_id": "r",
        "revision": 0,
        "claim_set_hash": H,
        "planner": PlannerSource.TEMPLATE,
        "nodes": nodes,
        "edges": edges,
        "verification_ref": REF,
        "routing_ref": REF,
        "evidence_services_version": "evidence-services-1",
    }
    assert ExecutionPlan(**body, runnable_retrievals=1).topological_order()[-1] == "coverage.c1"
    with pytest.raises(ValidationError, match="runnable_retrievals"):
        ExecutionPlan(**body, runnable_retrievals=2)


def test_a_valid_report_may_carry_warnings():
    warning = ValidationIssue(code="OVER_BUDGET", message="3 runnable retrievals, limit 2")
    assert PlanValidationReport(run_id="r", revision=0, valid=True, warnings=(warning,))
