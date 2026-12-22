"""Which case runs an export covers, and their stored results (LDR-0042 §3, §5).

**The runs.** One per case: its latest run under the release, among those whose stage succeeded,
admitted in the window when one is given. Then one of the three choices of the export form (Q5):
every such case, a random sample of N (a seeded order, so the same seed gives the same sample), or
the cases listed.

**The results.** Read as the case page reads them, through ``cfr_v2.results``: only artifacts the run's own
stages wrote, or that its Pass 1 result names (the transcript), and only INTERNAL ones. So the
redacted transcript can be read, never the original, the redaction map, the notes or the baseline's
identifiers. Read-only, so an export is safe while a worker runs.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from cfr_v2.results import NotShown, ResultReader, RunResults, parse_result, read_run

LATEST_RUNS_SQL = (
    "SELECT case_run_id, source_case_id, created_at FROM ("
    " SELECT DISTINCT ON (c.source_case_id) r.case_run_id, c.source_case_id, r.created_at"
    ' FROM case_run r JOIN "case" c ON c.case_id = r.case_id'
    " JOIN release_manifest rm ON rm.manifest_ref = r.release_manifest_ref"
    " WHERE rm.release_id = %(release)s"
    " AND EXISTS (SELECT 1 FROM task_execution t WHERE t.case_run_id = r.case_run_id"
    " AND t.logical_task_id = %(task)s AND t.status = 'SUCCEEDED')"
    " AND (%(start)s::timestamptz IS NULL OR r.created_at >= %(start)s)"
    " AND (%(end)s::timestamptz IS NULL OR r.created_at < %(end)s)"
    " AND (%(cases)s::text[] IS NULL OR c.source_case_id = ANY(%(cases)s))"
    " AND NOT EXISTS (SELECT 1 FROM case_run_retired x WHERE x.case_run_id = r.case_run_id)"  # LDR-0045
    " ORDER BY c.source_case_id, r.created_at DESC, r.case_run_id"
    ") latest"
    " ORDER BY CASE WHEN %(seed)s::text IS NULL THEN NULL ELSE md5(case_run_id || %(seed)s::text) END,"
    " created_at, case_run_id"
    " LIMIT %(limit)s"
)
CURRENT_SQL = (  # the latest successful result of a stage, per run: to tell which exported rows went stale
    "SELECT DISTINCT ON (case_run_id) case_run_id, output_artifact_refs->>0 FROM task_execution"
    " WHERE case_run_id = ANY(%(runs)s) AND logical_task_id = %(task)s AND status = 'SUCCEEDED'"
    " ORDER BY case_run_id, created_at DESC"
)
MIN_CASES, MAX_CASES = 10, 500


@dataclass(frozen=True)
class Choice:
    """The export form's "which cases": all of them, a random sample, or a list."""

    sample: int | None = None
    seed: str | None = None
    case_nos: tuple[str, ...] = ()

    @property
    def mode(self) -> str:
        return "chosen" if self.case_nos else "sample" if self.sample else "all"

    def with_seed(self) -> Choice:
        """A random sample always has a seed, made up when none was given, so it can be repeated."""
        if self.sample and not self.seed:
            return Choice(self.sample, secrets.token_hex(4), self.case_nos)
        return self

    def describe(self) -> str:
        if self.case_nos:
            return f"{len(self.case_nos)} cases listed"
        if self.sample:
            return f"a random sample of {self.sample} (seed {self.seed})"
        return "every case"


@dataclass(frozen=True)
class Run:
    case_run_id: str
    case_no: str
    admitted: datetime


@dataclass
class Selection:
    runs: list[Run]
    not_found: list[str] = field(default_factory=list)  # listed cases with no run that fits


def select_runs(
    db, *, task: str, release: str, start: datetime | None, end: datetime | None, choice: Choice
) -> Selection:
    params = {
        "task": task,
        "release": release,
        "start": start,
        "end": end,
        "cases": list(choice.case_nos) or None,
        "seed": choice.seed if choice.sample else None,
        "limit": choice.sample,
    }
    with db.transaction() as tx:
        runs = [Run(r[0], r[1], r[2]) for r in tx.all(LATEST_RUNS_SQL, params)]
    found = {r.case_no for r in runs}
    return Selection(runs, [c for c in choice.case_nos if c not in found])


def current_refs(db, task: str, case_run_ids: Sequence[str]) -> dict[str, str]:
    """Each run's latest successful result of ``task`` now."""
    if not case_run_ids:
        return {}
    with db.transaction() as tx:
        return {r[0]: r[1] for r in tx.all(CURRENT_SQL, {"runs": list(case_run_ids), "task": task})}


@dataclass
class Results:
    """One run's stage results (parsed JSON), and the refs they came from."""

    run: RunResults
    parsed: dict[str, Any] = field(default_factory=dict)
    refs: dict[str, str] = field(default_factory=dict)

    def get(self, task: str) -> Any:
        return self.parsed.get(task)


class UnreadableEvidenceError(RuntimeError):
    """Counts only."""


class Reader:
    """Reads runs' results and redacted transcripts, INTERNAL only."""

    def __init__(self, db, store):
        self.db = db
        self.reader = ResultReader(db, store, principal="evaluation", purpose="export results for review")

    def results(self, case_run_id: str, tasks: Sequence[str]) -> Results | None:
        run = read_run(self.db, case_run_id)
        if run is None:
            return None
        found = Results(run)
        for stage in run.stages:  # oldest first: the latest success wins
            if stage.task in tasks and stage.status == "SUCCEEDED" and stage.refs:
                found.parsed[stage.task] = parse_result(self.reader.result(run, stage.refs[0]))
                found.refs[stage.task] = stage.refs[0]
        return found

    def evidence(self, results: Results) -> dict[str, Any]:
        """The run's retrieval results by node, as its index lists them (C07). One that can't be read
        raises, so the case is listed as skipped: without it, its rows would just be missing."""
        found = self.reader.evidence(results.run, results.get("c07.retrieval"))
        unread = sum(1 for r in found.values() if not isinstance(r, Mapping))
        if unread:
            raise UnreadableEvidenceError(f"{unread} of {len(found)} retrieval results can't be read")
        return found

    def judged_on(self, results: Results) -> tuple[Any, dict[str, Any]]:
        """The evidence index C08 judged the run on, and its results by node. After a second search (LDR-0064)
        that is the report's own index, with the second search's retrievals; else C07's."""
        report = results.get("c08.coverage")
        ref = report.get("index_ref") if isinstance(report, Mapping) else None
        if not ref or ref == results.refs.get("c07.retrieval"):
            return results.get("c07.retrieval"), self.evidence(results)
        try:
            index = parse_result(self.reader.result(results.run, ref))
        except NotShown as exc:
            raise UnreadableEvidenceError("the index C08 judged on can't be read") from exc
        found = self.reader.evidence(results.run, index)
        unread = sum(1 for r in found.values() if not isinstance(r, Mapping))
        if unread:
            raise UnreadableEvidenceError(f"{unread} of {len(found)} retrieval results can't be read")
        return index, found

    def coverage(self, results: Results) -> list[Any]:
        """The run's coverage results (C08), one per claim with points of its own, as its report lists them. One
        that can't be read raises, as with the evidence."""
        report = results.get("c08.coverage")
        refs = [c.get("result_ref") for c in (report or {}).get("claims") or () if c.get("result_ref")]
        try:
            return [parse_result(self.reader.result(results.run, r)) for r in refs]
        except NotShown as exc:
            raise UnreadableEvidenceError(f"a coverage result of {len(refs)} can't be read") from exc

    def baseline(self, results: Results) -> Any:
        """The baseline profile the run's Pass 2 was given, or None."""
        pass2 = results.get("c02.pass2")
        try:
            return parse_result(self.reader.baseline(results.run, pass2))
        except NotShown:
            return None

    def transcript(self, results: Results) -> Transcript | None:
        """The redacted transcript the run's Pass 1 read: only the ref its own result names."""
        pass1 = results.get("c02.pass1")
        ref = pass1.get("transcript_ref") if isinstance(pass1, dict) else None
        if not ref:
            return None
        canonical = json.loads(self.reader.internal(ref))
        texts, quality, sources, length = {}, None, 0, 0
        for interaction in canonical.get("interactions", ()):
            text = self.reader.internal(interaction["redacted_text_ref"])
            texts[interaction["interaction_id"]] = text.decode("utf-8")
            quality = quality or interaction.get("linkage_quality")
            sources += len(interaction.get("source_interaction_ids") or ())
            length += int(interaction.get("redacted_length") or 0)
        return Transcript(texts, quality, sources, length)


@dataclass(frozen=True)
class Transcript:
    texts: dict[str, str]  # interaction id -> redacted text
    linkage_quality: str | None  # intake's exact_match_flag
    calls: int  # how many transcripts intake joined
    length: int  # characters, redacted

    @property
    def text(self) -> str:
        return "\n\n".join(self.texts.values())

    def quote(self, span: dict[str, Any]) -> str:
        body = self.texts.get(span.get("interaction_id", ""), "")
        return body[int(span.get("start", 0)) : int(span.get("end", 0))]
