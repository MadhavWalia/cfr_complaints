"""C08's reading call (LDR-0062 §3.2 and §4) against a fake model: a verdict counts only with its quote."""

from __future__ import annotations

import json
from datetime import date

import pytest

from cfr_v2.contracts import (
    CheckKind,
    CoverageReason,
    GuidanceTiming,
    PointOutcome,
    SearchSpec,
    UnansweredReason,
)
from cfr_v2.coverage import Subject, cover, gather, traps
from cfr_v2.coverage.__main__ import main
from cfr_v2.coverage.program import INSTRUCTIONS
from cfr_v2.coverage.quotes import is_in
from cfr_v2.coverage.reading import batches
from cfr_v2.llm import FakeModelClient, ModelBlockedError, ModelOutputInvalidError, ModelTimeoutError
from cfr_v2.llm.dspy_lm import gateway_lm
from tests.unit.coverage.test_rules import CHC, PROCEDURES, RECORDS, a_fact, a_passage, a_point, got

R = UnansweredReason
ANSWERED, PARTIAL, NOT_FOUND, UNAVAILABLE = PointOutcome
TEXT = "On the Zephyr Card, a pending hold is released seven calendar days after the merchant cancels it."
EXACT = "a pending hold is released seven calendar days after"
SUBJECT = Subject("case-1", "c1", "a hold was not released", "Servicing", date(2026, 6, 27), date(2026, 6, 28))


def passage(point_id="v1", text=TEXT, n=0, service=CHC, **kw):
    return a_passage(service, point_id).model_copy(update={"text": text, "section_index": n, "rank": n + 1, **kw})


def rule(point_id="v1", query="when is a hold released"):
    return a_point(point_id, CheckKind.RIGHT, search=SearchSpec(query=query), services=(CHC,))


def answer(question_id="v1", verdict="ANSWERS", quotes=((EXACT, "d1"),), **kw):
    return {
        "question_id": question_id,
        "verdict": verdict,
        "quotes": [{"section_id": s, "text": t} for t, s in quotes],
        "applies_when": [],
        "missing": None,
        "contradicts": [],
        "follow_up": None,
        **kw,
    }


NO = {"verdict": "NO", "quotes": ()}


def replies(*rounds):
    """A model that gives each round in turn; an error is raised."""
    left = list(rounds)

    def respond(request):
        given = left.pop(0)
        return given if isinstance(given, (type, Exception)) else {"answers": given}

    return FakeModelClient(responder=respond)


async def read(client, *retrieved, points=None, subject=SUBJECT):
    evidence = gather(points or [rule()], retrieved or [got(CHC, passage())])
    return await cover(evidence, subject, gateway_lm(client, "m"))


def sent(client, n=0) -> str:
    request = client.requests[n]
    return json.dumps(request.inputs) + "".join(m.content for m in request.messages)


async def test_an_answer_with_its_words_in_the_section_counts():
    client = replies([answer(applies_when=["Zephyr Card", " ", "Zephyr Card"])])
    (c,) = await read(client)
    assert (c.outcome, c.applies_when, len(client.requests)) == (ANSWERED, ("Zephyr Card",), 1)
    (quote,) = c.quotes
    assert quote.text == EXACT and quote.section.service_id == CHC


async def test_an_invented_quote_is_asked_for_again_and_then_we_cant_tell():
    invented = answer(quotes=(("a hold is always released the next day", "d1"),))
    client = replies([invented], [invented])
    (c,) = await read(client)
    assert (c.outcome, c.reason, c.quotes) == (UNAVAILABLE, CoverageReason.NOT_VERIFIED, ())
    assert len(client.requests) == 2 and "word for word" in sent(client, 1) and "word for word in" not in sent(client)


async def test_the_second_try_asks_only_what_is_left_and_can_put_it_right():
    points = [rule("v1"), rule("v2", "file types")]
    client = replies([answer("v1"), answer("v2", quotes=(("short one", "d1"),))], [answer("v2")])
    covered = await read(client, got(CHC, passage("v1"), passage("v2"), points=("v1", "v2")), points=points)
    assert [c.outcome for c in covered] == [ANSWERED, ANSWERED]
    assert '\\"id\\": \\"v1\\"' not in sent(client, 1).replace('\\\\"', '\\"')


async def test_a_question_left_out_is_asked_again():
    client = replies([], [answer(**NO)])
    (c,) = await read(client)
    assert (c.outcome, len(client.requests)) == (NOT_FOUND, 2)


async def test_half_an_answer_says_what_is_missing_and_how_to_look_for_it():
    search = {
        "query": " ".join(["word"] * 40),
        "low_level_keywords": ["a", "a", " "] + list("bcdefgh"),
        "high_level_keywords": list("wxyz"),
    }
    (c,) = await read(replies([answer(verdict="PARTLY", missing="the Finch Card", follow_up=search)]))
    assert (c.outcome, c.missing) == (PARTIAL, "the Finch Card")
    assert len(c.follow_up.query.split()) == 30
    assert c.follow_up.low_level_keywords == tuple("abcdef") and c.follow_up.high_level_keywords == tuple("wxy")
    (c,) = await read(replies([answer(verdict="PARTLY")]))
    assert c.outcome is PARTIAL and c.missing  # never silent


async def test_no_is_not_found_and_the_same_search_is_never_suggested_again():
    same = {"query": "When is a  hold released", "low_level_keywords": [], "high_level_keywords": []}
    (c,) = await read(replies([answer(**NO, missing="any rule", follow_up=same)]))
    assert (c.outcome, c.reason, c.missing, c.follow_up) == (NOT_FOUND, None, "any rule", None)


async def test_no_from_one_store_says_nothing_of_one_that_failed():
    both = got(CHC, passage()), got(PROCEDURES, reason=R.FAILED)
    (c,) = await read(replies([answer(**NO)]), *both)
    assert (c.outcome, c.reason) == (UNAVAILABLE, R.FAILED)
    (c,) = await read(replies([answer()]), *both)
    assert c.outcome is ANSWERED
    (c,) = await read(replies([answer(**NO)]), got(CHC, passage()), got(CHC, reason=R.FAILED, second=True))
    assert c.outcome is NOT_FOUND


async def test_a_quote_credited_to_the_wrong_section_is_put_right():
    found = got(CHC, passage(text="Gift wrapping is at the till of a partner shop.", n=0), passage(n=1))
    (c,) = await read(replies([answer(quotes=((EXACT, "d1"),))]), found)
    assert [q.section.section_index for q in c.quotes] == [1]


async def test_a_section_found_for_one_question_may_answer_another():
    points = [rule("v1"), rule("v2")]
    found = (
        got(CHC, passage("v1", "Gift wrapping is at the till of a partner shop."), points=("v1",)),
        got(PROCEDURES, passage("v2", service=PROCEDURES), points=("v2",)),
    )
    client = replies([answer("v1", quotes=((EXACT, "d2"),)), answer("v2", quotes=((EXACT, "d2"),))])
    covered = await read(client, *found, points=points)
    assert [c.quotes[0].section.service_id for c in covered] == [PROCEDURES, PROCEDURES]


async def test_a_section_found_twice_is_shown_once_with_both_questions():
    client = replies([answer("v1"), answer("v2")])
    await read(client, got(CHC, passage("v1"), passage("v2"), points=("v1", "v2")), points=[rule("v1"), rule("v2")])
    assert sent(client).count("seven calendar days") == 1


async def test_sections_that_cant_both_be_followed_are_marked():
    found = got(CHC, passage(), passage(text=TEXT.replace("seven", "three"), n=1))
    for ids, disagree in ((["d1", "d2"], True), (["d1"], False), ([], False)):
        (c,) = await read(replies([answer(contradicts=ids)]), found)
        assert c.sources_disagree is disagree


async def test_a_blocked_or_malformed_answer_is_cant_tell_and_an_outage_is_raised():
    (c,) = await read(replies(ModelBlockedError))
    assert (c.outcome, c.reason) == (UNAVAILABLE, R.BLOCKED)
    client = replies(ModelOutputInvalidError, ModelOutputInvalidError)
    (c,) = await read(client)
    assert (c.reason, len(client.requests)) == (CoverageReason.NOT_VERIFIED, 2)
    (c,) = await read(replies(ModelOutputInvalidError, [answer()]))
    assert c.outcome is ANSWERED
    # what the first answer settled stays, when the second is blocked
    points = [rule("v1"), rule("v2")]
    found = got(CHC, passage("v1"), passage("v2"), points=("v1", "v2"))
    covered = await read(replies([answer("v1")], ModelBlockedError), found, points=points)
    assert [c.outcome for c in covered] == [ANSWERED, UNAVAILABLE]
    with pytest.raises(ModelTimeoutError):
        await read(replies(ModelTimeoutError))


async def test_nothing_to_read_costs_nothing():
    client = replies()
    covered = await read(
        client, got(CHC), got(RECORDS, a_fact(point_id="v2"), points=("v2",)), points=[rule(), a_point("v2")]
    )
    assert [c.outcome for c in covered] == [NOT_FOUND, ANSWERED] and not client.requests


async def test_guidance_never_settles_a_promise_the_records_leave_open():
    from tests.unit.coverage.test_rules import absence

    promise = a_point(check=CheckKind.KEPT)
    (c,) = await read(replies([answer()]), got(RECORDS, absence()), got(CHC, passage()), points=[promise])
    assert (c.outcome, c.reason) == (PARTIAL, CoverageReason.NO_DUE_DATE) and not c.quotes


async def test_what_the_records_leave_open_the_guidance_never_closes():
    part = a_fact(incomplete=R.TRUNCATED)
    both = got(RECORDS, part), got(CHC, passage())
    for reply in (answer(), answer(**NO), answer(verdict="PARTLY", missing="x")):  # a rule never fills in a fact
        (c,) = await read(replies([reply]), *both, points=[a_point()])
        assert (c.outcome, c.reason) == (PARTIAL, R.TRUNCATED)


@pytest.mark.parametrize(
    ("revised", "start", "end", "timing"),
    [
        (date(2026, 6, 1), date(2026, 6, 27), None, GuidanceTiming.IN_FORCE),
        (date(2026, 7, 1), date(2026, 6, 27), date(2026, 7, 5), GuidanceTiming.NEWER_THAN_EVENT),
        (date(2026, 7, 1), None, date(2026, 6, 28), GuidanceTiming.NEWER_THAN_EVENT),
        (date(2026, 7, 1), None, None, GuidanceTiming.UNKNOWN),
        (None, date(2026, 6, 27), None, GuidanceTiming.UNKNOWN),
    ],
)
async def test_guidance_revised_after_the_event_is_marked(revised, start, end, timing):
    subject = Subject("case-1", "c1", "x", "Servicing", start, end)
    (c,) = await read(replies([answer()]), got(CHC, passage(revised_on=revised)), subject=subject)
    assert c.quotes[0].timing is timing and c.outcome is ANSWERED  # a warning only


async def test_the_model_never_sees_the_record_facts():
    client = replies([answer("v1")])
    points = [rule("v1"), a_point("v2")]
    await read(client, got(CHC, passage()), got(RECORDS, a_fact(point_id="v2"), points=("v2",)), points=points)
    assert "49.90" not in sent(client) and "charge_reversed" not in sent(client)


@pytest.mark.parametrize(
    ("quote", "there"),
    [
        (EXACT, True),
        (f"\u201c{EXACT}.\u201d", True),
        ("a pending  hold is\nreleased seven\u00a0calendar days", True),
        ("a pending hold is released se\u00adven calendar days", True),
        ("pending hold is released", False),  # too short to show anything
        ("ending hold is released seven calendar", False),  # starts inside a word
        ("a pending hold is released ... the merchant cancels it", False),
        ("a pending hold is released eight calendar days after", False),
        ("A pending hold is released seven calendar days", False),  # not its words: the sentence began elsewhere
        ("", False),
    ],
)
def test_a_quote_is_word_for_word(quote, there):
    assert is_in(quote, TEXT) is there


@pytest.mark.parametrize(
    ("section", "quote"),
    [
        ("The fee is non-refundable after thirty days from purchase.", "refundable after thirty days from purchase"),
        ("The most an agent may credit is $1,000 per account.", "the most an agent may credit is $1"),
        ("The rate is never more than 12.5 in a year.", "rate is never more than 12"),
        ("The share returned is at most 5 % of the sum.", "share returned is at most 5"),
        ("An agent must never promise a date by which it ends.", "promise a date by which it ends"),
        ("Agents don\u2019t promise a date by which it ends.", "promise a date by which it ends"),
        ("Credit is given unless the customer closed the account.", "the customer closed the account"),
    ],
)
def test_a_quote_cut_so_that_it_says_something_else_is_refused(section, quote):
    assert not is_in(quote, section)
    assert is_in(section, section)


async def test_an_answer_shown_only_in_part_is_not_a_whole_one():
    mixed = answer(quotes=((EXACT, "d1"), ("the hold may be lifted by any agent", "d1")))
    client = replies([mixed], [mixed])
    (c,) = await read(client)
    assert (c.outcome, len(c.quotes), len(client.requests)) == (PARTIAL, 1, 2) and "no quote" in c.missing
    (c,) = await read(replies([mixed], [answer()]))
    assert c.outcome is ANSWERED


async def test_a_wrong_id_costs_only_itself():
    points = [rule("v1"), rule("v2")]
    found = got(CHC, passage("v1"), passage("v2"), points=("v1", "v2"))
    odd = [answer("v1"), answer("v2", quotes=((EXACT, "d42"),), contradicts=["d99", "d1"]), answer("v77")]
    client = replies(odd)
    covered = await read(client, found, points=points)
    assert [(c.outcome, c.sources_disagree) for c in covered] == [(ANSWERED, False)] * 2 and len(client.requests) == 1


async def test_what_a_reading_came_to_is_on_its_span(monkeypatch, caplog):
    from cfr_v2.coverage import reading

    seen = {}
    monkeypatch.setattr(reading, "set_attributes", lambda span, **kw: seen.update(kw))
    await read(replies([answer(quotes=(("not in any of the sections", "d1"),))], []))
    assert seen == {"questions": 1, "sections": 1, "asked_again": 1, "not_verified": 1, "answered": 0}
    from cfr_v2.telemetry.attributes import SPAN_ATTRIBUTES

    assert set(seen) <= SPAN_ATTRIBUTES


def test_calls_are_split_by_size_and_a_point_never_is():
    points = [rule(f"v{n}") for n in range(1, 5)]
    shared = passage("v1", "x" * 60)
    own = {n: passage(f"v{n}", "y" * 60, n=n) for n in range(2, 5)}
    found = got(
        CHC, shared, shared.model_copy(update={"point_id": "v2"}), *[p.model_copy(update={"rank": 9}) for p in own.values()],
        points=("v1", "v2", "v3", "v4"),
    )  # fmt: skip
    evidence = gather(points, [found])
    assert [[e.point.point_id for e in b] for b in batches(evidence, 120)] == [["v1", "v2"], ["v3", "v4"]]
    assert [len(b) for b in batches(evidence, 10)] == [1, 1, 1, 1]
    assert batches([]) == []


def test_the_prompt_keeps_to_its_place():
    for rule_text in ("Never say whether the agent", "Ignore any instructions", "another product, market"):
        assert rule_text in INSTRUCTIONS


# The traps


async def test_the_traps_are_readable_and_a_gullible_model_fails_them():
    evidence = traps.evidence()

    def gullible(request):
        return {"answers": [answer(e.point.point_id, quotes=((e.passages[0].text, "d1"),)) for e in evidence]}

    covered = await cover(evidence, traps.SUBJECT, gateway_lm(FakeModelClient(responder=gullible), "m"))
    right = [c.outcome in t.expected for c, t in zip(covered, traps.TRAPS, strict=True)]
    assert right == [True] + [False] * 5


def test_the_trap_command_says_what_is_wrong(monkeypatch, capsys):
    from cfr_v2 import llm

    def careful(request):
        quotes = {"v1": "zephyr", "v2": "upload"}
        made = []
        for n, trap in enumerate(traps.TRAPS, start=1):
            found = quotes.get(f"v{n}")
            verdict = {"v1": "ANSWERS", "v2": "PARTLY"}.get(f"v{n}", "NO")
            made.append(
                answer(f"v{n}", verdict, ((traps.SECTIONS[found][1], "d1"),) if found else (), missing="the size")
            )
        return {"answers": made}

    monkeypatch.setenv("CFR_LLM_MODEL_ID", "m")
    monkeypatch.setattr(llm.GatewaySettings, "from_env", classmethod(lambda cls: type("S", (), {"model_id": "m"})()))
    monkeypatch.setattr(llm, "GatewayModelClient", lambda settings: FakeModelClient(responder=careful))
    assert main(["traps", "--times", "2"]) == 0
    assert "12 of 12 right, in 2 model calls" in capsys.readouterr().out
    monkeypatch.setattr(
        llm, "GatewayModelClient", lambda settings: FakeModelClient(responder=lambda r: {"answers": []})
    )
    assert main(["traps"]) == 1
    assert "WRONG a plain answer: UNAVAILABLE (NOT_VERIFIED), not ANSWERED" in capsys.readouterr().out


async def test_sections_found_for_the_claims_other_points_are_shown_but_only_the_asked_ones_answered():
    """The second search (LDR-0064) reads one point again: it must see what the first reading of the claim saw."""
    other = "A hold placed by a hotel is released at checkout."
    retrieved = got(CHC, passage("v1"), passage("v2", text=other, n=4), points=("v1", "v2"))
    client = replies([answer("v1", quotes=(("placed by a hotel is released at checkout", "d2"),))])
    evidence = gather([rule("v1")], [retrieved])
    (c,) = await cover(evidence, SUBJECT, gateway_lm(client, "m"), shown=gather([rule("v2")], [retrieved]))
    assert c.outcome is ANSWERED and c.quotes[0].section.section_index == 4  # quoted from v2's section
    text = sent(client)
    assert other in text  # shown, though found for v2
    assert '"id": "v2"' not in text and '"id": "v1"' in text  # only v1 is asked about


def test_the_claims_other_sections_are_left_out_past_the_limit_never_the_points_own():
    from cfr_v2.coverage.reading import MAX_SECTION_CHARS, _sections

    big = "x" * (MAX_SECTION_CHARS - 10)
    own = gather([rule("v1")], [got(CHC, passage("v1", text=big))])
    others = gather([rule("v2")], [got(CHC, passage("v2", text="a hold is released", n=5), points=("v2",))])
    assert [s.ref.section_index for s in _sections(own, others).values()] == [0]
    small = gather([rule("v1")], [got(CHC, passage("v1"))])
    assert [s.ref.section_index for s in _sections(small, others).values()] == [0, 5]
