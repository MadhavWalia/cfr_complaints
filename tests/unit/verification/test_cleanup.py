"""The clean-up rules (LDR-0052 §5.4): services that can't answer (C3), sections no procedure search
uses (C4), duplicates merged and shared across claims (C5), the allegation cap (C6), and each linked
item's required check (C7). Each rule records a finding, and the set they make is valid."""

from __future__ import annotations

from cfr_v2.contracts import (
    REQUIRED_CHECK,
    AnswerKind,
    CheckKind,
    EvidenceServiceRegistry,
    VerificationIssue,
)
from cfr_v2.verification.build import (
    ALLEGATION_CAP,
    Checked,
    ClaimOutcome,
    build_set,
    check_points,
    consolidate,
)
from tests.unit.verification.test_verification import CLAIM_SET, REGISTRY, ROUTING, _point

REF = "sha256:" + "b" * 64
CATALOGUED = EvidenceServiceRegistry(
    version="evidence-services-x",
    services=tuple(
        s.model_copy(
            update={"answers": (AnswerKind.FACT,) if s.service_id == "structured_data" else (AnswerKind.RULE,)}
        )
        for s in REGISTRY.services
    ),
)


def _issues(checked):
    return [(f.issue, f.ref) for f in checked.findings]


# --- C3, C4, C7: one call ---------------------------------------------------------------------------


def test_a_service_that_cant_give_the_answer_kind_is_removed_and_a_point_left_with_none_dropped():
    rule = {"check_kind": "EXPECTED", "answer_kind": "RULE"}
    checked = check_points(
        [
            _point(origins=["a1"], services=["structured_data", "documents.cfr_procedures"], search_query="q", **rule),
            _point(origins=["a1"], services=["structured_data"], question="only records", **rule),
        ],
        CATALOGUED,
        origin_ids=("a1",),
    )
    assert [p["services"] for p in checked.points] == [("documents.cfr_procedures",)]
    assert _issues(checked) == [
        (VerificationIssue.SERVICE_CANT_ANSWER, "structured_data"),
        (VerificationIssue.SERVICE_CANT_ANSWER, "structured_data"),
    ]
    # without a catalogue (earlier service versions), any service can give any answer kind
    assert len(check_points([_point(origins=["a1"], **rule)], REGISTRY, origin_ids=("a1",)).points) == 1


def test_a_section_stays_only_on_a_point_a_procedure_search_answers():
    checked = check_points(
        [
            _point(origins=["a1"], sections=["p1"]),
            _point(origins=["a1"], services=["documents.cfr_procedures"], search_query="q", sections=["p1"]),
        ],
        REGISTRY,
        origin_ids=("a1",),
        section_ids=("p1",),
    )
    assert [p["sections"] for p in checked.points] == [(), ("p1",)]
    assert _issues(checked) == [(VerificationIssue.SECTION_DROPPED, "p1")]


def test_each_linked_item_needs_its_own_check():
    required = {"r1": REQUIRED_CHECK["request"], "s1": REQUIRED_CHECK["COMMITMENT"], "s2": REQUIRED_CHECK["ADVICE"]}
    assert required == {"r1": CheckKind.DONE, "s1": CheckKind.KEPT, "s2": CheckKind.RIGHT}
    checked = check_points(
        [
            _point(origins=["r1"]),  # DONE: right for a request
            _point(origins=["s1"]),  # DONE: a commitment wants KEPT
            _point(
                origins=["s2"],
                check_kind="RIGHT",
                answer_kind="RULE",
                services=["documents.cfr_procedures"],
                search_query="q",
            ),
        ],
        REGISTRY,
        origin_ids=("r1", "s1", "s2", "s3"),
        must_cover=("r1", "s1", "s2", "s3"),
        required=required | {"s3": CheckKind.TRUE},
    )
    assert _issues(checked) == [
        (VerificationIssue.REQUIRED_CHECK_MISSING, "s1"),
        (VerificationIssue.NOT_COVERED, "s3"),  # no point at all: NOT_COVERED, not both
    ]


def test_verify_1_points_are_never_held_to_a_required_check():
    legacy = {k: v for k, v in _point(origins=["s1"]).items() if k not in ("check_kind", "answer_kind", "priority")}
    legacy.pop("expected_evidence")
    checked = check_points([legacy], REGISTRY, origin_ids=("s1",), must_cover=("s1",), required={"s1": CheckKind.KEPT})
    assert checked.findings == []


# --- C5 and C6: across the case ----------------------------------------------------------------------


def _checked(*points) -> Checked:
    return Checked(points=check_points(list(points), REGISTRY, origin_ids=_ORIGINS, section_ids=("p1", "p2")).points)


_ORIGINS = ("a1", "a2", "a3", "a4", "r1", "r2", "r3", "s1", "s2")


def _set(c1: Checked, c3: Checked, case: Checked | None = None, claim_set=CLAIM_SET):
    claims = [
        ClaimOutcome("c1", "HOLD", ROUTING.claims[0].sections_seen, c1),
        ClaimOutcome("c3", "RLA", (), c3),
    ]
    return build_set(
        claim_set,
        ROUTING,
        REF,
        claims=claims,
        case_items=(),
        case_checked=case,
        registry=REGISTRY,
        verticals_sha256=None,
        program_version="verify-2",
    )


def test_a_duplicate_within_a_claim_joins_the_earlier_point():
    procedures = {"services": ["documents.cfr_procedures"], "search_query": "q"}
    found = _set(
        _checked(_point(origins=["r1"], sections=[]), _point(origins=["r1"], sections=["p1"], **procedures)),
        _checked(_point(origins=["a4"], question="other")),
    )
    (v1,) = found.points_for("c1")
    assert v1.services == ("structured_data", "documents.cfr_procedures") and v1.sections == ("p1",)
    assert v1.search_query == "q"
    assert [(f.issue, f.ref, f.claim_id) for f in found.findings] == [(VerificationIssue.MERGED, "v1", "c1")]


def test_the_same_check_from_two_claims_is_one_point_both_claims_share():
    found = _set(
        _checked(_point(origins=["r1"], sections=[])),
        _checked(_point(origins=["r1"], question="Was the refund done?")),  # other words, same item and check
    )
    (shared,) = found.points
    assert (shared.point_id, shared.claim_id, shared.shared_with) == ("v1", "c1", ("c3",))
    assert [c.point_ids for c in found.claims if c.point_ids] == [("v1",), ("v1",)]
    assert [(f.issue, f.ref, f.claim_id) for f in found.findings] == [(VerificationIssue.MERGED, "v1", "c3")]


def test_allegation_points_merge_only_when_they_ask_the_same_thing():
    same = _point(origins=["a1"], question="Were the pending holds released on the account?")
    reworded = _point(origins=["a1"], question="Were the pending holds on the account released?")
    different = _point(origins=["a1"], question="Was a fraud flag placed on the account?")
    other_check = _point(origins=["a1"], question=same["question"], check_kind="TRUE")
    found = _set(_checked(same, reworded, different, other_check), _checked(_point(origins=["a4"])))
    assert [p.question for p in found.points_for("c1")] == [same["question"], different["question"], same["question"]]
    assert [f.issue for f in found.findings] == [VerificationIssue.MERGED]


def test_case_level_and_verify_1_points_are_never_merged_with_others():
    legacy = {k: v for k, v in _point(origins=["r1"]).items() if k not in ("check_kind", "answer_kind", "priority")}
    legacy.pop("expected_evidence")
    kept, merged, _ = consolidate(
        [("c1", Checked(points=[dict(legacy), dict(legacy)])), (None, _checked(_point(origins=["r1"])))]
        + [("c3", _checked(_point(origins=["r1"])))]
    )
    assert [k.claim_id for k in kept] == ["c1", "c1", None, "c3"] and merged == []


def test_a_claim_keeps_at_most_six_allegation_points_core_first():
    allegations = [
        _point(origins=["a1"], question=f"allegation check {i} about {i * 'x'}", priority=priority)
        for i, priority in enumerate(["SUPPORTING", "SUPPORTING"] + ["CORE"] * 6, start=1)
    ]
    items = [_point(origins=["r1"]), _point(origins=["s1"], check_kind="KEPT")]
    found = _set(_checked(*allegations, *items), _checked(_point(origins=["a4"])))
    c1 = found.points_for("c1")
    assert ALLEGATION_CAP == 6 and len(c1) == 6 + 2  # the linked items' points are never capped
    assert all(p.priority.value == "CORE" for p in c1 if p.origins == ("a1",))  # both SUPPORTING went
    assert [(f.issue, f.claim_id) for f in found.findings] == [(VerificationIssue.CAPPED, "c1")] * 2


def test_a_shared_point_is_never_capped():
    allegations = [_point(origins=["a1"], question=f"check {i} {i * 'y'}") for i in range(1, 8)]
    shared = _point(origins=["a1"], question="check 7 yyyyyyy")  # the same as c1's last, from c3
    found = _set(_checked(*allegations), _checked(shared))
    assert len(found.points_for("c1")) == 7  # six own, plus the seventh kept because c3 shares it
    assert found.points_for("c3")[0].shared_with == ("c3",)


# --- found in the step 4 review ------------------------------------------------------------------------


def test_a_duplicate_of_a_point_the_cap_drops_goes_with_it():
    allegations = [_point(origins=["a1"], question=f"check {i} {i * 'z'}", priority="SUPPORTING") for i in range(1, 8)]
    again = _point(origins=["a1"], question="check 7 zzzzzzz", priority="SUPPORTING")  # joins the 7th
    found = _set(_checked(*allegations, again), _checked(_point(origins=["a4"])))
    assert len(found.points_for("c1")) == ALLEGATION_CAP
    assert [f.issue for f in found.findings] == [VerificationIssue.CAPPED]  # not MERGED into a gone point


def test_points_with_other_answer_kinds_are_not_merged():
    rule = _point(
        origins=["s2"],
        check_kind="TRUE",
        answer_kind="RULE",
        services=["documents.cfr_procedures"],
        search_query="q",
    )
    fact = _point(origins=["s2"], check_kind="TRUE", answer_kind="FACT")
    found = _set(_checked(rule), _checked(fact))
    assert [(p.claim_id, p.answer_kind.value, p.services) for p in found.points] == [
        ("c1", "RULE", ("documents.cfr_procedures",)),
        ("c3", "FACT", ("structured_data",)),
    ]


def test_two_questions_on_one_item_from_one_call_both_stay():
    found = _set(
        _checked(
            _point(origins=["r1"], question="Was the refund issued?"),
            _point(origins=["r1"], question="Was the confirmation letter sent?"),
        ),
        _checked(_point(origins=["a4"])),
    )
    assert len(found.points_for("c1")) == 2 and found.findings == ()


def test_a_point_that_also_covers_a_linked_item_is_never_capped():
    allegations = [_point(origins=["a1"], question=f"check {i} {i * 'w'}") for i in range(1, 7)]
    mixed = _point(
        origins=["a3", "r1"], question="Was the refund the customer asked for issued?", priority="SUPPORTING"
    )
    found = _set(_checked(*allegations, mixed), _checked(_point(origins=["a4"])))
    assert any(p.origins == ("a3", "r1") for p in found.points_for("c1")) and found.findings == ()


def test_a_core_duplicate_makes_the_point_it_joins_core():
    weak = _point(origins=["a1"], question="Were the pending holds released?", priority="SUPPORTING")
    others = [_point(origins=["a1"], question=f"check {i} {i * 'v'}") for i in range(1, 7)]
    strong = _point(origins=["a1"], question="Were the pending holds released?", priority="CORE")
    found = _set(_checked(weak, *others, strong), _checked(_point(origins=["a4"])))
    kept = [p for p in found.points_for("c1") if p.question == weak["question"]]
    assert len(kept) == 1 and kept[0].priority.value == "CORE"
    assert {f.issue for f in found.findings} == {VerificationIssue.MERGED, VerificationIssue.CAPPED}


def test_claims_about_other_accounts_or_times_keep_their_own_point():
    """A shared point is retrieved once, in its owner's context: claims scoped otherwise don't share."""
    other_account = CLAIM_SET.model_copy(
        update={
            "claims": tuple(
                c.model_copy(update={"account_refs": ("A2",)}) if c.claim_id == "c3" else c for c in CLAIM_SET.claims
            )
        }
    )
    found = _set(_checked(_point(origins=["r1"])), _checked(_point(origins=["r1"])), claim_set=other_account)
    assert [(p.claim_id, p.shared_with) for p in found.points] == [("c1", ()), ("c3", ())]
    assert found.findings == ()


def test_a_second_question_on_a_shared_item_survives_the_merge_across_claims():
    """Claims that each wrote one check on a request share it; when one wrote two, they differ."""
    refund, letter = "Was the refund issued to the card?", "Was the confirmation letter sent?"
    found = _set(
        _checked(_point(origins=["r1"], question="Was the refund issued?")),
        _checked(_point(origins=["r1"], question=refund), _point(origins=["r1"], question=letter)),
    )
    assert letter in {p.question for p in found.points_for("c3")}
    same = _set(
        _checked(_point(origins=["r1"], question=refund)),
        _checked(_point(origins=["r1"], question=refund), _point(origins=["r1"], question=letter)),
    )
    assert [(p.question, p.shared_with) for p in same.points] == [(refund, ("c3",)), (letter, ())]
