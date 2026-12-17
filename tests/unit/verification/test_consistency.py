"""Repeat-run agreement (LDR-0052 §8): two runs of the same cases, matched by what each point checks."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from cfr_v2.llm import FakeModelClient
from cfr_v2.llm.dspy_lm import gateway_lm
from cfr_v2.verification import verify_case
from cfr_v2.verification.consistency import TARGETS, compare, point_key
from tests.unit.verification.test_verification import CLAIM_SET, CONTEXT, REGISTRY, ROUTING, _point, _reply

REF = "sha256:" + "b" * 64


def _run(responder):
    return asyncio.run(
        verify_case(CLAIM_SET, ROUTING, REF, CONTEXT, gateway_lm(FakeModelClient(responder=responder), "m"))
    )


def test_two_identical_runs_agree_fully():
    one, two = _run(_reply), _run(_reply)
    found = compare([(one, two)])
    assert (found.cases, found.points, found.services, found.count_change) == (1, 1.0, 1.0, 0.0)
    assert found.items_missing_check == 2  # the fake's DONE for s1 and s2 (C7), the same in both runs
    assert all("NOT met" not in line for line in found.lines()[1:5] if "n/a" not in line)


def test_a_run_that_differs_is_measured_by_what_its_points_check_not_their_words():
    def reworded(request):
        answer = _reply(request)
        for p in answer.get("points", ()):
            p["question"] = "Other words entirely?"  # same checks, other wording: still the same points
        return answer

    def fewer(request):
        answer = _reply(request)
        if request.task_id == "c05.verify_claim" and "HOLD-RULES" in request.instructions + "".join(
            m.content for m in request.messages
        ):
            return {"points": [_point(origins=["a1"], services=["structured_data"])]}  # one point, other services
        return answer

    base = _run(_reply)
    assert compare([(base, _run(reworded))]).points == 1.0
    found = compare([(base, _run(fewer))])
    assert found.points < 1.0 and found.services < 1.0 and found.count_change > 0
    lines = found.lines()
    assert lines[0] == "repeat runs of 1 cases:" and any("NOT met" in line for line in lines)


def test_keyword_agreement_compares_the_matched_searches():
    def searching(words):
        def reply(request):
            answer = _reply(request)
            for p in answer.get("points", ()):
                if p.get("search"):
                    p["search"]["low_level_keywords"] = words
            return answer

        return reply

    found = compare([(_run(searching(["a", "b", "c"])), _run(searching(["a", "b", "d"])))])
    assert found.keywords == 0.5 and TARGETS["keywords"] == 0.6


def test_points_are_keyed_by_claim_origins_check_and_answer_kind():
    one = _run(_reply).points[0]
    assert point_key(one) == ("c1", frozenset({"a1"}), one.check_kind, one.answer_kind)


def test_the_trial_summary_reports_the_repeat_runs():
    from cfr_v2.verification import __main__ as trial

    one, two = _run(_reply), _run(_reply)
    outcomes = [trial.Outcome("GC-1", "run-1", CLAIM_SET.model_dump(mode="json"), one, repeat=two)]
    lines = trial.summary(outcomes, REGISTRY, SimpleNamespace(calls=0), 1.0)
    assert "repeat runs of 1 cases:" in lines
    assert any(line.startswith("checks: DONE (fact)") for line in lines)
    assert any(line.startswith("CORE points:") for line in lines)


def test_points_sharing_a_key_count_as_many_as_there_are():
    def triple(request):
        answer = _reply(request)
        if request.task_id == "c05.verify_claim" and "HOLD-RULES" in request.instructions + "".join(
            m.content for m in request.messages
        ):
            first = answer["points"][0]
            answer["points"] = [first, {**first, "question": "Another?"}, {**first, "question": "A third?"}]
        return answer

    once, thrice = _run(_reply), _run(triple)
    assert len(thrice.points_for("c1")) > len(once.points_for("c1"))
    assert compare([(once, thrice)]).points < 1.0  # not hidden by the shared key


def test_a_failed_repeat_leaves_the_first_run_counted():
    from cfr_v2.verification import __main__ as trial

    outcomes = [
        trial.Outcome("GC-1", "run-1", CLAIM_SET.model_dump(mode="json"), _run(_reply), repeat_error="TimeoutError")
    ]
    lines = trial.summary(outcomes, REGISTRY, SimpleNamespace(calls=0), 1.0)
    assert lines[0] == "1 cases verified, 0 failed"
    assert "repeat runs failed: 1 ({'TimeoutError': 1}); left out of the agreement" in lines
    assert not any(line.startswith("repeat runs of") for line in lines)


def test_the_order_points_were_written_in_is_not_a_difference():
    def two(first_services):
        def reply(request):
            answer = _reply(request)
            if request.task_id == "c05.verify_claim":
                both = [
                    _point(origins=["a1"], question="Was the hold placed?", services=["structured_data"]),
                    _point(origins=["a1"], question="Did a letter go out?", services=["historical_calls"]),
                ]
                answer["points"] = both if first_services == "structured_data" else both[::-1]
                for p in answer["points"]:
                    p["origins"] = ["a1"] if "HOLD-RULES" in str(request.messages) else ["a4"]
            return answer

        return reply

    found = compare([(_run(two("structured_data")), _run(two("historical_calls")))])
    assert (found.points, found.services) == (1.0, 1.0)
