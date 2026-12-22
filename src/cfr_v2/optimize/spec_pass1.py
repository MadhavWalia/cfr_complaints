"""Gold spec for C02 Pass 1 (LDR-0027; its review as labels too since LDR-0065).

**Gold workbooks** (``understanding.gold``) label every item, so they score best. Input: the case's redacted
transcript, as the stage sends it. Label: the labeller's items with their quotes located in that transcript
(``scoring.gold_side``; a quote with redacted text in it is found in the original and mapped across). Metric: the
predicted items placed in the same transcript (``build_pass1_result``) and matched to the gold ones by quote
overlap, as ``score run`` does; the score is the mean F1 over allegations, requests and agent statements.

**Review workbooks** (``python -m cfr_v2.evaluation export pass1``) judge what an earlier prompt wrote. Input: the
redacted transcript of the run the review was exported from. Label: that run's items, each with the reviewer's
verdict and right type, and the case's missed counts and words. Metric (LDR-0065 §3): the new items are matched
to the reviewed ones by quote overlap. An item judged right and kept scores 1 (0.5 with the wrong type); one
judged wrong and dropped scores 1. Each missed item counts against the prompt until a new item's words are found
in the reviewer's "What was missed". A new item that matches nothing judged is counted, never scored.

Feedback holds counts and types only: gold quotes can hold unredacted text and never reach a model.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import dspy

from .gold import GoldExample, GoldSet, Score

MIN_OVERLAP = 0.3
LISTS = (("allegations", "allegations"), ("requests", "requests"), ("statements", "agent statements"))


REVIEW, ITEMS, CASES = "pass1", "items", "cases"
LIST_OF = {"Allegation": "allegations", "Request": "requests", "Agent statement": "statements"}
LIST_WORDS = {"Allegation": "allegations", "Request": "requests", "Agent statement": "agent statements"}
MISSED_WORDS = 0.6  # of a new item's words, found in "What was missed", for it to be one the reviewer meant


@dataclass(frozen=True)
class Label:
    case_no: str
    side: object  # scoring.Side: the gold items with located spans
    segments: tuple[tuple[str, str], ...]  # the redacted transcript the spans index
    transcript_ref: str


@dataclass(frozen=True)
class ReviewLabel:
    case_no: str
    side: object  # scoring.Side: the reviewed run's items, as the stage placed them
    segments: tuple[tuple[str, str], ...]
    transcript_ref: str
    verdicts: dict  # item key -> (right?, the right type); only the items a reviewer judged
    missed: dict  # list key -> how many the reviewer says were missed
    missed_words: str  # "What was missed"


def is_review(path: Path) -> bool:
    """A Pass 1 review workbook rather than a gold one: it has the review's ``items`` sheet."""
    from openpyxl import load_workbook

    try:
        book = load_workbook(path, read_only=True)
    except Exception:  # noqa: BLE001 - not a workbook at all: the gold reader says so
        return False
    try:
        return ITEMS in book.sheetnames
    finally:
        book.close()


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) >= 4}


def in_missed(item_text: str, missed_words: str) -> bool:
    """Whether a new item says what the reviewer wrote was missed: most of its words are in theirs."""
    mine, theirs = _content(item_text), _content(missed_words)
    return len(mine) >= 2 and len(mine & theirs) >= MISSED_WORDS * len(mine)


class Pass1Spec:
    prompt_id = "c02.pass1"
    reads_review = REVIEW  # besides its gold workbooks, which have a template (so no ``review_stage``)

    def template(self, case_ids: Sequence[str], out: Path, ctx) -> list[str]:
        from cfr_v2.understanding.gold import write_template

        write_template(list(case_ids), out)
        return []

    def read(self, paths: Sequence[Path], ctx) -> GoldSet:
        from cfr_v2.understanding.gold import GoldError, read_gold
        from cfr_v2.understanding.pass1 import transcript_text
        from cfr_v2.understanding.score import case_text
        from cfr_v2.understanding.scoring import gold_side

        reviews = [p for p in paths if is_review(p)]
        gold = self._reviewed(reviews, ctx) if reviews else GoldSet()
        reviewed_cases = {e.case_id for e in gold.examples}
        paths = [p for p in paths if p not in reviews]
        cases = {}
        for path in paths:
            try:
                for case in read_gold(path):
                    cases.setdefault(case.case_no, case)  # the first workbook given wins for a shared case
            except GoldError as exc:
                gold.problems.append(str(exc))
        labelled = {c: v for c, v in cases.items() if not v.could_not_label}
        runs = ctx.runs(sorted(labelled))
        for case_no, case in sorted(labelled.items()):
            if case_no not in runs:
                gold.problems.append(f"{case_no}: no case run in the state database; admit it first")
                continue
            request = ctx.request(runs[case_no][1])
            if request.transcript_ref is None:
                gold.problems.append(f"{case_no}: the case has no transcript")
                continue
            text = case_text(ctx.store, request.transcript_ref)
            side, problems = gold_side(case, text)
            gold.problems += [f"{p.case_no}: {p.source} sheet {p.sheet} row {p.row}: quote not found" for p in problems]
            label = Label(case_no, side, tuple(text.segments), request.transcript_ref)
            if case_no in reviewed_cases:  # a gold workbook labels every item: it wins over a review
                gold.problems.append(f"{case_no}: in a gold workbook and a review; the gold workbook is used")
                gold.examples = [e for e in gold.examples if e.case_id != case_no]
            gold.examples.append(GoldExample(case_no, {"transcript": transcript_text(text.segments)}, label))
        return gold

    def _reviewed(self, paths: Sequence[Path], ctx) -> GoldSet:
        from cfr_v2.contracts import Pass1Result
        from cfr_v2.understanding.pass1 import transcript_text
        from cfr_v2.understanding.score import case_text
        from cfr_v2.understanding.scoring import pipeline_side

        from .review import reviewed

        items = reviewed(REVIEW, ITEMS, paths, lambda r: r["Correct? (Y/Partly/N)"] is not None)
        cases = reviewed(REVIEW, CASES, paths, lambda r: any(r[f"Missed {w}"] is not None for w in LIST_WORDS.values()))
        gold = GoldSet(problems=[*items.problems, *cases.problems])
        runs: dict[str, str] = {}  # one run per case: the first given
        by_run: dict[str, tuple[list, list]] = {}
        for kind, rows in ((0, items.rows), (1, cases.rows)):
            for found in rows:
                first = runs.setdefault(found.case_no, found.run_id)
                if first != found.run_id:
                    gold.problems.append(f"{found.case_no}: reviewed from two runs; the first given is used")
                    continue
                by_run.setdefault(found.run_id, ([], []))[kind].append(found)
        for run_id, (item_rows, case_rows) in by_run.items():
            case_no = (item_rows or case_rows)[0].case_no
            result, ref = ctx.committed(run_id, "c02.pass1", Pass1Result)
            if result is None:
                gold.problems.append(f"{case_no}: its run has no committed Pass 1 result")
                continue
            if any(f.result_ref and f.result_ref != ref for f in (*item_rows, *case_rows)):
                gold.problems.append(f"{case_no}: Pass 1 ran again for its run since the export")
                continue
            side = pipeline_side(result)
            keys = {i.key for i in (*side.allegations, *side.requests, *side.statements)}
            verdicts = {}
            for f in item_rows:
                r = f.row
                if r["No"] not in keys:
                    gold.problems.append(f"{case_no}: {ITEMS} row {r.line}: {r['No']} isn't one of its run's items")
                    continue
                verdicts[r["No"]] = (r["Correct? (Y/Partly/N)"] != "N", r["Right type (if not)"] or r["Type"] or "")
            missed, words = {}, ""
            if case_rows:
                r = case_rows[0].row
                missed = {LIST_OF[w]: int(r[f"Missed {LIST_WORDS[w]}"] or 0) for w in LIST_WORDS}
                words = r["What was missed"] or ""
            if not verdicts and not any(missed.values()):
                continue
            if result.transcript_ref is None:
                gold.problems.append(f"{case_no}: the case has no transcript")
                continue
            text = case_text(ctx.store, result.transcript_ref)
            label = ReviewLabel(case_no, side, tuple(text.segments), result.transcript_ref, verdicts, missed, words)
            gold.examples.append(GoldExample(case_no, {"transcript": transcript_text(text.segments)}, label))
        return gold

    def program(self, ctx) -> dspy.Module:
        from cfr_v2.understanding.pass1 import Pass1

        return Pass1()

    def metric(self, label: Label | ReviewLabel, prediction: dspy.Prediction) -> Score:
        from cfr_v2.understanding.pass1 import build_pass1_result
        from cfr_v2.understanding.scoring import pipeline_side, score_sides

        if isinstance(label, ReviewLabel):
            return self._against_review(label, prediction)

        result = build_pass1_result(
            prediction.allegations or [],
            prediction.requests or [],
            prediction.agent_statements or [],
            label.segments,
            case_id=label.case_no,
            transcript_ref=label.transcript_ref,
        )
        scores = score_sides(label.side, pipeline_side(result), MIN_OVERLAP)
        f1s, notes = [], []
        for key, name in LISTS:
            s = scores[key]
            # From the counts: the scorer's f1 is None when one side is empty, which must score 0, not 1
            f1s.append(1.0 if s.gold == s.predicted == 0 else 2 * s.matched / (s.gold + s.predicted))
            if s.matched < s.gold or s.predicted > s.matched:
                notes.append(f"{name}: found {s.matched} of {s.gold}, {s.predicted - s.matched} not in the gold set")
            if s.matched and s.same_kind < s.matched:
                notes.append(f"{name}: wrong type on {s.matched - s.same_kind} of {s.matched} found")
        if result.dropped:
            notes.append(f"{len(result.dropped)} items dropped: their quotes weren't exact copies of the transcript")
        return Score(sum(f1s) / len(f1s), "; ".join(notes) or "All items found with the right types.")

    @staticmethod
    def _against_review(label: ReviewLabel, prediction: dspy.Prediction) -> Score:
        from cfr_v2.understanding.pass1 import build_pass1_result
        from cfr_v2.understanding.scoring import pipeline_side

        result = build_pass1_result(
            prediction.allegations or [],
            prediction.requests or [],
            prediction.agent_statements or [],
            label.segments,
            case_id=label.case_no,
            transcript_ref=label.transcript_ref,
        )
        new = pipeline_side(result)
        texts = {
            **{a.allegation_id: a.text for a in result.allegations},
            **{r.request_id: r.text for r in result.requests},
            **{s.statement_id: s.text for s in result.agent_statements},
        }
        tally = [0.0, 0, 0, 0]  # points, total, judged, unjudged
        notes = []
        for key, name in LISTS:
            for i, n in enumerate(_against_list(label, key, name, getattr(new, key), texts, notes)):
                tally[i] += n
        points, total, judged, unjudged = tally
        if result.dropped:
            notes.append(f"{len(result.dropped)} items dropped: their quotes weren't exact copies of the transcript")
        score = points / total if total else 1.0
        return Score(score, "; ".join(notes) or "Every reviewed item right.", int(judged), int(unjudged))


def _against_list(label: ReviewLabel, key: str, name: str, new_items, texts: dict, notes: list[str]):
    """One list's points, its total, and the new items judged and not; what went wrong goes to ``notes``."""
    from cfr_v2.understanding.scoring import match

    old_items = getattr(label.side, key)
    pairs = match(old_items, new_items, MIN_OVERLAP)
    kind = {i.key: i.kind for i in new_items}
    points, total, judged, unjudged = 0.0, 0, 0, 0
    lost = kept_wrong = wrong_type = 0
    for item in old_items:
        got = pairs.get(item.key)
        if item.key not in label.verdicts:
            unjudged += got is not None  # matched an item nobody judged
            continue
        right, right_kind = label.verdicts[item.key]
        total += 1
        judged += got is not None
        if right and got is not None:
            points += 1.0 if kind[got] == right_kind else 0.5
            wrong_type += kind[got] != right_kind
        elif right:
            lost += 1
        elif got is not None:
            kept_wrong += 1
        else:
            points += 1.0  # judged wrong, and dropped
    wanted, found = label.missed.get(key, 0), 0
    for item in new_items:
        if item.key in pairs.values():
            continue
        if found < wanted and in_missed(texts.get(item.key, ""), label.missed_words):
            found += 1
        else:
            unjudged += 1
    for n, said in (
        (lost, "the reviewer judged right were lost"),
        (kept_wrong, "the reviewer judged wrong were kept"),
        (wrong_type, "kept with the wrong type"),
        (wanted - found, f"of {wanted} the reviewer says were missed still missing"),
    ):
        if n:
            notes.append(f"{name}: {n} {said}")
    return points + found, total + wanted, judged + found, unjudged


SPEC = Pass1Spec()

__all__ = ["SPEC", "Label", "Pass1Spec", "ReviewLabel", "in_missed", "is_review"]
