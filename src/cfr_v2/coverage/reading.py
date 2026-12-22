"""Reading the guidance found for one claim's questions, or the case-level ones (LDR-0062 §3.2 and §4).

A model reads, code checks. An answer without a quote that is in a section is asked for once more, and
then counts as "couldn't find out", never as "there is none".
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import dspy

from cfr_v2.contracts import (
    QUOTES_MAX,
    CoverageReason,
    EvidencePassage,
    GuidanceTiming,
    PointCoverage,
    PointOutcome,
    Quote,
    SearchSpec,
    SectionRef,
    UnansweredReason,
)
from cfr_v2.contracts.verification import HIGH_LEVEL_KEYWORDS_MAX, LOW_LEVEL_KEYWORDS_MAX, QUERY_MAX_WORDS
from cfr_v2.llm import ModelBlockedError, ModelOutputInvalidError
from cfr_v2.telemetry import set_attributes, span

from .evidence import PointEvidence
from .program import COVER_PROGRAM_ID, COVER_VERSION, Reader
from .quotes import is_in
from .rules import judge_records, judge_unread, needs_reading, priority_of, unsearched

READ_TASK_ID = "c08.read"
MAX_SECTION_CHARS = 160_000  # of one call's sections, about 40,000 tokens
NO_QUOTE = "a quote could not be found word for word in a section"
PART_UNSHOWN = "Part of the answer had no quote that could be found."
UNSAID = "The reading gave no more than this."
NO_ANSWER = "it was not answered"


@dataclass(frozen=True)
class Subject:
    """What is judged: a claim, or (``claim_id`` None) the case-level check."""

    case_id: str
    claim_id: str | None = None
    statement: str | None = None
    vertical: str | None = None
    event_start: date | None = None
    event_end: date | None = None


@dataclass
class _Section:
    section_id: str
    ref: SectionRef
    passage: EvidencePassage
    found_for: list[str] = field(default_factory=list)


async def cover(
    evidence: Sequence[PointEvidence],
    subject: Subject,
    lm: dspy.LM,
    *,
    due: Mapping[str, date] | None = None,
    trace_id: str | None = None,
    shown: Sequence[PointEvidence] = (),
) -> tuple[PointCoverage, ...]:
    """Every point's outcome, in order. No call when nothing has to be read. ``shown``: the claim's other points,
    whose sections are shown too, within the limit, but who aren't asked about: a section found for one question
    may answer another, as in a reading of the whole claim."""
    due = due or {}
    for e in evidence:
        priority_of(e)  # refused before anything is paid for
    to_read = [e for e in evidence if needs_reading(e, due.get(e.point.point_id))]
    read: dict[str, PointCoverage] = {}
    for batch in batches(to_read):
        read |= await _read(batch, subject, lm, due, trace_id, shown)
    return tuple(read.get(e.point.point_id) or judge_unread(e, due.get(e.point.point_id)) for e in evidence)


def batches(evidence: Iterable[PointEvidence], limit: int = MAX_SECTION_CHARS) -> list[list[PointEvidence]]:
    """The points split so that each call's sections stay under the limit, a section counted once. A point is
    never split: its sections are read together."""
    made: list[list[PointEvidence]] = []
    shown: dict[SectionRef, int] = {}
    for e in evidence:
        own = {SectionRef.of(p): len(p.text) for p in e.passages}
        if not made or sum((shown | own).values()) > limit:
            made.append([])
            shown = {}
        made[-1].append(e)
        shown |= own
    return made


async def _read(
    batch: Sequence[PointEvidence],
    subject: Subject,
    lm: dspy.LM,
    due: Mapping[str, date],
    trace_id: str | None,
    shown: Sequence[PointEvidence] = (),
) -> dict[str, PointCoverage]:
    sections = _sections(batch, shown)
    by_id = {e.point.point_id: e for e in batch}
    covered: dict[str, PointCoverage] = {}
    problems = dict.fromkeys(by_id, "")
    asked_again = 0
    with span(READ_TASK_ID, program=COVER_PROGRAM_ID, program_version=COVER_VERSION) as s:
        for attempt in range(2):
            asking = [by_id[i] for i in problems]
            asked_again = len(asking) if attempt else 0
            try:
                answers = await _ask(asking, sections, subject, lm, problems, trace_id)
            except ModelBlockedError:
                if attempt == 0:
                    covered |= {i: _unread(by_id[i], UnansweredReason.BLOCKED, due) for i in problems}
                    problems = {}
                break
            except ModelOutputInvalidError:
                answers = {}
            still: dict[str, str] = {}
            for e in asking:
                point_id = e.point.point_id
                found = _checked(e, answers.get(point_id), sections, subject, due.get(point_id), last=attempt > 0)
                if isinstance(found, str):
                    still[point_id] = found
                else:
                    covered[point_id] = found
            problems = still
            if not problems:
                break
        covered |= {i: _unread(by_id[i], CoverageReason.NOT_VERIFIED, due) for i in problems}
        set_attributes(
            s,
            questions=len(batch),
            sections=len(sections),
            asked_again=asked_again,
            not_verified=len(problems),
            answered=sum(not c.is_open for c in covered.values()),
        )
    return covered


def _sections(batch: Sequence[PointEvidence], shown: Sequence[PointEvidence] = ()) -> dict[str, _Section]:
    """Every section once, numbered in the order first found, with the questions it was found for. The batch's
    own come first; then those of ``shown``, while they fit under the limit."""
    by_ref: dict[SectionRef, _Section] = {}
    size, asked = 0, {e.point.point_id for e in batch}
    for e in (*batch, *(e for e in shown if e.point.point_id not in asked)):
        own = e.point.point_id in asked
        for passage in e.passages:
            ref = SectionRef.of(passage)
            if ref not in by_ref:
                if not own and size + len(passage.text) > MAX_SECTION_CHARS:
                    continue
                by_ref[ref] = _Section(f"d{len(by_ref) + 1}", ref, passage)
                size += len(passage.text)
            if e.point.point_id not in by_ref[ref].found_for:
                by_ref[ref].found_for.append(e.point.point_id)
    return {s.section_id: s for s in by_ref.values()}


def reading_inputs(
    asking: Sequence[PointEvidence], sections: Mapping[str, _Section], subject: Subject, problems: Mapping[str, str]
) -> dict[str, str]:
    """One call's inputs, as the reading program takes them."""
    points = [e.point for e in asking]
    claim = {
        "statement": subject.statement,
        "vertical": subject.vertical,
        "event_start": subject.event_start,
        "event_end": subject.event_end,
    }
    questions = [
        {
            "id": p.point_id,
            "check": p.check_kind,
            "question": p.question,
            "what_was_said": p.proposition,
            "would_settle_it": p.expected_evidence,
            "earlier_query": p.search_query,
        }
        for p in points
    ]
    shown = [
        {
            "id": s.section_id,
            "store": s.ref.service_id,
            "document": s.passage.document,
            "section": s.passage.section,
            "found_for": s.found_for,
            "text": s.passage.text,
        }
        for s in sections.values()
    ]
    return {
        "claim": _json(claim),
        "questions": _json(questions),
        "sections": _json(shown),
        "earlier_problem": "; ".join(f"{i}: {why}" for i, why in problems.items() if why),
    }


def reading_calls(
    evidence: Sequence[PointEvidence], subject: Subject, shown: Sequence[PointEvidence] = ()
) -> list[tuple[tuple[str, ...], dict[str, str]]]:
    """The calls ``cover`` makes on its first try, each with the ids it asks about and its inputs, built as it
    builds them: to optimize the prompt on exactly what it read (LDR-0065)."""
    to_read = [e for e in evidence if needs_reading(e)]
    return [
        (tuple(e.point.point_id for e in batch), reading_inputs(batch, _sections(batch, shown), subject, {}))
        for batch in batches(to_read)
    ]


def found_quotes(given: Iterable[Any], sections: Mapping[str, str]) -> tuple[int, int]:
    """How many of an answer's quotes the stage finds in the sections (by id, the text), and how many it doesn't:
    its own check, the named section first, then any other."""
    found = unfound = 0
    for quote in given or ():
        named = sections.get(getattr(quote, "section_id", ""))
        texts = (*([named] if named is not None else []), *(t for t in sections.values() if t is not named))
        if any(is_in(getattr(quote, "text", "") or "", t) for t in texts):
            found += 1
        else:
            unfound += 1
    return found, unfound


async def _ask(
    asking: Sequence[PointEvidence],
    sections: Mapping[str, _Section],
    subject: Subject,
    lm: dspy.LM,
    problems: Mapping[str, str],
    trace_id: str | None,
) -> dict[str, Any]:
    from cfr_v2.llm.dspy_lm import ProgramCall, run_program

    prediction = await run_program(
        Reader(),
        lm=lm,
        call=ProgramCall(
            program_id=COVER_PROGRAM_ID,
            program_version=COVER_VERSION,
            case_id=subject.case_id,
            task_id=READ_TASK_ID,
            redacted=True,  # questions and statements paraphrase redacted text; sections are redacted at snapshot
            trace_id=trace_id,
        ),
        **reading_inputs(asking, sections, subject, problems),
    )
    answers: dict[str, Any] = {}
    for answer in prediction.answers or ():
        answers.setdefault(answer.question_id, answer)  # the first, if a question is answered twice
    return answers


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _checked(
    e: PointEvidence,
    answer: Any,
    sections: Mapping[str, _Section],
    subject: Subject,
    due_on: date | None,
    *,
    last: bool,
) -> PointCoverage | str:
    """The answer as an outcome, or what is wrong with it. On the last try an answer that is only partly shown
    is a partial one."""
    if answer is None:
        return NO_ANSWER
    if answer.verdict == "NO":
        return _not_answered(e, answer, due_on)
    quotes, unfound = _quotes(answer.quotes, sections, subject)
    if not quotes or (unfound and not last):
        return NO_QUOTE
    whole = answer.verdict == "ANSWERS" and not unfound
    missing = _text(answer.missing) or (PART_UNSHOWN if unfound else UNSAID)
    records = judge_records(e, due_on)
    if records is not None and (not whole or records.is_open):
        return records  # a record's part is proven; and guidance never settles what the records leave open
    against = {i for i in answer.contradicts or () if i in sections}
    return PointCoverage(
        point_id=e.point.point_id,
        priority=priority_of(e),
        outcome=PointOutcome.ANSWERED if whole else PointOutcome.PARTIAL,
        sources=e.sources,
        facts=records.facts if records else (),
        searched_through=records.searched_through if records else None,
        quotes=quotes,
        applies_when=tuple(dict.fromkeys(c.strip() for c in answer.applies_when or () if c.strip())),
        missing=None if whole else missing,
        sources_disagree=len(against) > 1 or bool(records and records.sources_disagree),
        follow_up=None if whole else _follow_up(e, answer.follow_up),
    )


def _not_answered(e: PointEvidence, answer: Any, due_on: date | None) -> PointCoverage:
    if (records := judge_records(e, due_on)) is not None:
        return records
    if (why := unsearched(e)) is not None:
        return _unavailable(e, why)  # what wasn't searched may have the answer
    return PointCoverage(
        point_id=e.point.point_id,
        priority=priority_of(e),
        outcome=PointOutcome.NOT_FOUND,
        sources=e.sources,
        missing=_text(answer.missing),
        follow_up=_follow_up(e, answer.follow_up),
    )


def _unread(e: PointEvidence, why: UnansweredReason | CoverageReason, due: Mapping[str, date]) -> PointCoverage:
    """Sections came back and couldn't be judged; the records, if any, still count."""
    return judge_records(e, due.get(e.point.point_id)) or _unavailable(e, why)


def _unavailable(e: PointEvidence, why: UnansweredReason | CoverageReason) -> PointCoverage:
    return PointCoverage(
        point_id=e.point.point_id,
        priority=priority_of(e),
        outcome=PointOutcome.UNAVAILABLE,
        reason=why,
        sources=e.sources,
    )


def _quotes(given: Iterable[Any], sections: Mapping[str, _Section], subject: Subject) -> tuple[tuple[Quote, ...], int]:
    """The quotes that are really there, and how many aren't. One credited to the wrong section is put right."""
    found: dict[Quote, None] = {}
    unfound = 0
    for quote in given or ():
        named = sections.get(quote.section_id)
        for section in (*([named] if named else []), *(s for s in sections.values() if s is not named)):
            if is_in(quote.text, section.passage.text):
                found[Quote(section=section.ref, text=quote.text.strip(), timing=_timing(section, subject))] = None
                break
        else:
            unfound += 1
    return tuple(found)[:QUOTES_MAX], unfound


def _timing(section: _Section, subject: Subject) -> GuidanceTiming:
    """Guidance revised after the event began may have said something else then."""
    revised, event = section.passage.revised_on, subject.event_start or subject.event_end
    if revised is None or event is None:
        return GuidanceTiming.UNKNOWN
    return GuidanceTiming.NEWER_THAN_EVENT if revised > event else GuidanceTiming.IN_FORCE


def _follow_up(e: PointEvidence, search: Any) -> SearchSpec | None:
    """The suggested search, within the limits, or None when it is the earlier one again."""
    query = " ".join((search.query if search else "").split()[:QUERY_MAX_WORDS])
    if not query or query.casefold() == " ".join((e.point.search_query or "").split()).casefold():
        return None

    def keywords(given: Iterable[str], most: int) -> tuple[str, ...]:
        return tuple(dict.fromkeys(k.strip() for k in given or () if k.strip()))[:most]

    return SearchSpec(
        query=query,
        low_level_keywords=keywords(search.low_level_keywords, LOW_LEVEL_KEYWORDS_MAX),
        high_level_keywords=keywords(search.high_level_keywords, HIGH_LEVEL_KEYWORDS_MAX),
    )


def _text(value: str | None) -> str | None:
    return (value or "").strip() or None
