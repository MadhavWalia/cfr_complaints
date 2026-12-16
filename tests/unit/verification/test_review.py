"""verify-2 (LDR-0052 S3, S4, C1): a draft, its review's operations applied in code, the checks on what
settles each point, and the whole call against a fake model."""

from __future__ import annotations

import json

import pytest

from cfr_v2.contracts import (
    AnswerKind,
    CheckKind,
    PointPriority,
    ReviewReason,
    VerificationIssue,
)
from cfr_v2.llm import FakeModelClient, ModelBlockedError
from cfr_v2.llm.dspy_lm import gateway_lm
from cfr_v2.verification import verify_case
from cfr_v2.verification.build import apply_review, check_points, draft_ids
from cfr_v2.verification.program import DRAFT_CASE, DRAFT_CLAIM, REVIEW_CASE, REVIEW_CLAIM, RULES, Verifier
from tests.unit.verification.test_verification import CLAIM_SET, CONTEXT, REGISTRY, ROUTING, _point, _reply

REF = "sha256:" + "b" * 64


def _draft(*origins):
    return [_point(origins=list(o), question=f"Q{i}") for i, o in enumerate(origins, start=1)]


def _op(action, draft_id=None, reason=None, into=None, points=()):
    return {"action": action, "draft_id": draft_id, "reason": reason, "into": into, "points": list(points)}


def _found(findings):
    return [(f.issue, f.ref, f.reason) for f in findings]


# --- applying the review ------------------------------------------------------------------------


def test_a_draft_point_without_an_operation_is_kept():
    draft = _draft(["a1"], ["r1"])
    points, findings = apply_review(draft, [_op("KEEP", "d1")])
    assert [p["question"] for p in points] == ["Q1", "Q2"] and findings == []
    assert draft_ids(draft) == ("d1", "d2")


def test_each_operation_changes_the_draft_and_is_recorded_with_its_reason():
    draft = _draft(["a1"], ["a1", "r1"], ["s1"], ["a2"], ["r2"])
    edited = _point(origins=["a1"], question="Q1 rewritten")
    split = [_point(origins=["a2"], question="Q4 facts"), _point(origins=["a2"], question="Q4 rules")]
    added = _point(origins=["s2"], question="Q added")
    points, findings = apply_review(
        draft,
        [
            _op("EDIT", "d1", "PRESUPPOSES", points=[edited]),
            _op("MERGE", "d2", "DUPLICATE", into="d1"),
            _op("DROP", "d3", "NOT_ANSWERABLE"),
            _op("SPLIT", "d4", "MIXED_KINDS", points=split),
            _op("KEEP", "d5"),
            _op("ADD", None, "MISSING_CHECK", points=[added]),
        ],
    )
    assert [p["question"] for p in points] == ["Q1 rewritten", "Q4 facts", "Q4 rules", "Q5", "Q added"]
    assert points[0]["origins"] == ["a1", "r1"]  # the merged point's origins joined the edit
    assert _found(findings) == [
        (VerificationIssue.REVIEW_EDITED, "d1", ReviewReason.PRESUPPOSES),
        (VerificationIssue.REVIEW_MERGED, "d2", ReviewReason.DUPLICATE),
        (VerificationIssue.REVIEW_DROPPED, "d3", ReviewReason.NOT_ANSWERABLE),
        (VerificationIssue.REVIEW_SPLIT, "d4", ReviewReason.MIXED_KINDS),
        (VerificationIssue.REVIEW_ADDED, None, ReviewReason.MISSING_CHECK),
    ]


@pytest.mark.parametrize(
    "op",
    [
        _op("EDIT", "d9", points=[_point()]),  # unknown id
        _op("EDIT", "d1"),  # no point
        _op("EDIT", "d1", points=[_point(), _point()]),  # two points
        _op("SPLIT", "d1", points=[_point()]),  # one point
        _op("MERGE", "d1", into="d1"),  # into itself
        _op("MERGE", "d1", into="d2"),  # into a later point
        _op("MERGE", "d1"),  # into nothing
        _op("ADD", "d1", points=[_point()]),  # ADD names a draft point
        _op("ADD"),  # ADD with no point
        _op("RENAME", "d1"),  # no such action
    ],
)
def test_an_operation_that_cannot_apply_is_ignored(op):
    draft = _draft(["a1"], ["r1"])
    points, findings = apply_review(draft, [op])
    assert [p["question"] for p in points] == ["Q1", "Q2"]
    assert [f.issue for f in findings] == [VerificationIssue.REVIEW_OP_INVALID]


def test_only_the_first_operation_on_a_point_counts():
    points, findings = apply_review(_draft(["a1"]), [_op("DROP", "d1", "OUT_OF_SCOPE"), _op("KEEP", "d1")])
    assert points == []
    assert [f.issue for f in findings] == [VerificationIssue.REVIEW_DROPPED, VerificationIssue.REVIEW_OP_INVALID]


def test_merges_follow_a_chain_and_a_merge_into_a_dropped_point_keeps_the_point():
    draft = _draft(["a1"], ["r1"], ["s1"])
    chain = [_op("MERGE", "d2", "DUPLICATE", into="d1"), _op("MERGE", "d3", "DUPLICATE", into="d2")]
    points, _ = apply_review(draft, chain)
    assert [(p["question"], p["origins"]) for p in points] == [("Q1", ["a1", "r1", "s1"])]
    # A merge into a point the review drops can't apply: the merged point stays, with its origins.
    points, findings = apply_review(
        draft, [_op("DROP", "d1", "OUT_OF_SCOPE"), _op("MERGE", "d2", "DUPLICATE", into="d1")]
    )
    assert [(p["question"], p["origins"]) for p in points] == [("Q2", ["r1"]), ("Q3", ["s1"])]
    assert [(f.issue, f.ref) for f in findings] == [
        (VerificationIssue.REVIEW_DROPPED, "d1"),
        (VerificationIssue.REVIEW_OP_INVALID, "d2"),
    ]
    # ... and a merge into that kept point then joins it.
    points, _ = apply_review(
        draft,
        [
            _op("DROP", "d1", "OUT_OF_SCOPE"),
            _op("MERGE", "d2", "DUPLICATE", into="d1"),
            _op("MERGE", "d3", "DUPLICATE", into="d2"),
        ],
    )
    assert [(p["question"], p["origins"]) for p in points] == [("Q2", ["r1", "s1"])]


def test_an_unknown_reason_is_recorded_as_none():
    _, findings = apply_review(_draft(["a1"]), [_op("DROP", "d1", "BECAUSE")])
    assert _found(findings) == [(VerificationIssue.REVIEW_DROPPED, "d1", None)]


# --- what settles a point -------------------------------------------------------------------------


def _checked(**kw):
    return check_points([_point(**kw)], REGISTRY, origin_ids=("a1", "r1"))


def test_what_settles_a_point_is_carried_into_the_set():
    found = _checked(check_kind="EXPECTED", answer_kind="RULE", priority="SUPPORTING").points[0]
    assert (found["check_kind"], found["answer_kind"], found["priority"]) == (
        CheckKind.EXPECTED,
        AnswerKind.RULE,
        PointPriority.SUPPORTING,
    )
    assert found["expected_evidence"] == "the account's records"


def test_a_verify_1_point_has_nothing_to_settle_it():
    legacy = {
        k: v for k, v in _point().items() if k not in ("check_kind", "answer_kind", "expected_evidence", "priority")
    }
    found = check_points([legacy], REGISTRY, origin_ids=("r1",)).points[0]
    assert "check_kind" not in found


def test_an_answer_kind_its_check_cant_take_is_fixed_when_only_one_fits():
    checked = _checked(check_kind="EXPECTED", answer_kind="FACT")
    assert checked.points[0]["answer_kind"] is AnswerKind.RULE
    assert [f.issue for f in checked.findings] == [VerificationIssue.ANSWER_KIND_FIXED]


@pytest.mark.parametrize(
    "kw",
    [{"check_kind": "GUESSED"}, {"answer_kind": None}, {"priority": "HIGH"}, {"expected_evidence": "  "}],
)
def test_a_point_missing_what_settles_it_is_dropped(kw):
    checked = _checked(**kw)
    assert checked.points == [] and [f.issue for f in checked.findings] == [VerificationIssue.INCOMPLETE_POINT]


# --- the program ----------------------------------------------------------------------------------


def test_the_drafts_and_the_reviews_share_the_rules_word_for_word():
    for instructions in (DRAFT_CLAIM, DRAFT_CASE, REVIEW_CLAIM, REVIEW_CASE):
        assert RULES in instructions
    verifier = Verifier([s.service_id for s in REGISTRY.services])
    assert [name for name, _ in verifier.named_predictors()] == ["claim", "case", "review_claim", "review_case"]
    for needed in ("check_kind", "Never state a rule as given", "at most 30 words", "does_not_hold"):
        assert needed in RULES


# --- a whole case -----------------------------------------------------------------------------------


def test_the_review_sees_the_pack_and_the_numbered_draft_and_its_operations_apply(loop):
    def reply(request):
        if request.task_id == "c05.review_claim":
            draft = json.loads(_input(request, "draft"))
            if any(d["question"] == "drop me" for d in draft):
                gone = next(d["id"] for d in draft if d["question"] == "drop me")
                return {"operations": [_op("DROP", gone, "NOT_ANSWERABLE")]}
            return {"operations": []}
        if request.task_id == "c05.verify_claim" and "HOLD-RULES" in _body(request):
            return {"points": [_point(origins=["a1"]), _point(origins=["r1", "s1"], question="drop me")]}
        return _reply(request)

    client = FakeModelClient(responder=reply)
    found = loop.run(verify_case(CLAIM_SET, ROUTING, REF, CONTEXT, gateway_lm(client, "m")))
    c1 = next(c for c in found.claims if c.claim_id == "c1")
    assert [found.points_for("c1")[0].origins] == [("a1",)] and len(c1.point_ids) == 1
    assert (VerificationIssue.REVIEW_DROPPED, "d2", ReviewReason.NOT_ANSWERABLE, "c1") in [
        (f.issue, f.ref, f.reason, f.claim_id) for f in found.findings
    ]
    # the dropped point's linked items are now uncovered, and say so
    assert {f.ref for f in found.findings if f.issue is VerificationIssue.NOT_COVERED} >= {"r1", "s1"}
    review = next(r for r in client.requests if r.task_id == "c05.review_claim" and "HOLD-RULES" in _body(r))
    assert [d["id"] for d in json.loads(_input(review, "draft"))] == ["d1", "d2"]
    for name in ("case_facts", "guidance_titles", "services"):
        assert name in _body(review)
    assert RULES.splitlines()[0] in review.instructions


def test_a_blocked_review_fails_the_case(loop):
    def reply(request):
        if request.task_id == "c05.review_case":
            raise ModelBlockedError("blocked")
        return _reply(request)

    with pytest.raises(ModelBlockedError):
        loop.run(verify_case(CLAIM_SET, ROUTING, REF, CONTEXT, gateway_lm(FakeModelClient(responder=reply), "m")))


def _body(request) -> str:
    return request.instructions + json.dumps(request.inputs) + "".join(m.content for m in request.messages)


def _input(request, name: str) -> str:
    """One input field's value from the chat adapter's user message (``[[ ## name ## ]]`` blocks)."""
    text = "".join(m.content for m in request.messages)
    start = text.index(f"[[ ## {name} ## ]]") + len(f"[[ ## {name} ## ]]")
    ends = [i for i in (text.find("[[ ##", start), text.find("\n\nRespond with", start)) if i >= 0]
    return text[start : min(ends, default=len(text))].strip()


@pytest.fixture
def loop():
    from cfr_v2.llm import ModelLoop

    lp = ModelLoop()
    yield lp
    lp.close()


def test_a_merge_keeps_what_the_merged_point_needed():
    """Its CORE priority, services, search and sections join the point it merges into, as its origins do."""
    weak = _point(origins=["a1"], priority="SUPPORTING", services=["documents.chc"])
    strong = _point(origins=["r1"], services=["documents.cfr_procedures"], search_query="q", sections=["p1"])
    (point,), _ = apply_review([weak, strong], [_op("MERGE", "d2", "DUPLICATE", into="d1")])
    assert (point["priority"], point["services"], point["sections"], point["origins"]) == (
        "CORE",
        ["documents.chc", "documents.cfr_procedures"],
        ["p1"],
        ["a1", "r1"],
    )
    assert point["search"]["query"] == "q"


def test_a_point_with_no_origin_is_dropped_and_the_rules_ask_for_one():
    for origins in ([], ["x9"]):
        checked = _checked(origins=origins)
        assert checked.points == [] and checked.findings[-1].issue is VerificationIssue.INCOMPLETE_POINT
    assert "At least one: a point with none is dropped." in RULES
