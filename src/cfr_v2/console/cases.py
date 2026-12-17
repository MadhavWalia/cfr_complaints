"""What the Cases and Releases pages read (LDR-0023 decisions 7 and 8). Read-only.

Stage results are read through an INTERNAL-only reader, and only refs a run's stages wrote: the
console never reads RESTRICTED artifacts (transcripts, source records, redaction maps), whatever
it is asked for. The one other read is the baseline profile Pass 2 names in its result (the
customer accounts it was given, INTERNAL); the baseline's ref map is RESTRICTED and never read.
Each case links to its trace and logs in Grafana.

The list's filters (LDR-0037) are SQL where Postgres holds the fact (dates, the admission's
transcript and baseline, a failed stage) and the local fact index (``facts.py``) where only a
stage result does (claims, the primary claim, verticals, grounding).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cfr_v2.contracts import AuthorizationContext, Classification, ReleaseManifest
from cfr_v2.registry.evidence_services import load_services
from cfr_v2.runtime.release_check import Mismatch, has_retrieval, retrieval_problems, stage_mismatches
from cfr_v2.runtime.stages import STAGES
from cfr_v2.telemetry import get_logger

from .status import LINE

logger = get_logger(__name__)

READER = AuthorizationContext(principal="console", purpose="show stage results")  # INTERNAL only
STATES = (*(state for state, _ in LINE), "FAILED", "CANCELLED")
STATE_LABELS = dict(LINE) | {"FAILED": "Failed", "CANCELLED": "Cancelled"}
STAGE_LABELS = {
    "c02.pass1": "C02 Pass 1",
    "c02.pass2": "C02 Pass 2",
    "c03.primary_selection": "C03 selection",
    "c04.routing": "C04 routing",
    "c05.verification": "C05 verification",
    "c05.planning": "C05 planning",
    "c07.retrieval": "C07 retrieval",
}
RETRIEVAL_NODE = "retrieve."
PAGE_ROWS = 50

_LATEST = (
    "SELECT DISTINCT ON (case_run_id) case_run_id, state, created_at FROM case_run_event"
    " ORDER BY case_run_id, event_id DESC"
)
_RUNS = (
    f"WITH latest AS ({_LATEST})"
    " SELECT r.case_run_id, c.source_case_id, rm.release_id, r.release_manifest_ref, r.lane, l.state,"
    " r.created_at, l.created_at"
    ' FROM case_run r JOIN "case" c ON c.case_id = r.case_id'
    " LEFT JOIN latest l ON l.case_run_id = r.case_run_id"
    " LEFT JOIN release_manifest rm ON rm.manifest_ref = r.release_manifest_ref"
)
_LAST_OK = (  # the latest successful result of a stage
    "(SELECT t.output_artifact_refs->>0 FROM task_execution t WHERE t.case_run_id = r.case_run_id"
    " AND t.logical_task_id = '{task}' AND t.status = 'SUCCEEDED' ORDER BY t.created_at DESC LIMIT 1)"
)
CASES_SQL = (
    f"WITH latest AS ({_LATEST})"
    " SELECT r.case_run_id, c.source_case_id, rm.release_id, r.release_manifest_ref, r.lane, l.state,"
    " r.created_at, l.created_at, "
    + ", ".join(_LAST_OK.format(task=task) for task in ("c02.pass2", "c03.primary_selection", "c04.routing"))
    + ", x.case_run_id IS NOT NULL"  # retired (LDR-0045)
    ' FROM case_run r JOIN "case" c ON c.case_id = r.case_id'
    " LEFT JOIN latest l ON l.case_run_id = r.case_run_id"
    " LEFT JOIN release_manifest rm ON rm.manifest_ref = r.release_manifest_ref"
    " LEFT JOIN case_run_event a ON a.case_run_id = r.case_run_id AND a.state = 'ADMITTED'"
    " LEFT JOIN case_run_event v ON v.case_run_id = r.case_run_id AND v.state = 'EVIDENCE_READY'"
    " LEFT JOIN case_run_retired x ON x.case_run_id = r.case_run_id"
    " WHERE (%(state)s::text[] IS NULL OR l.state = ANY(%(state)s))"
    " AND (%(retired)s::text = 'show' OR (x.case_run_id IS NOT NULL) = (%(retired)s::text = 'only'))"
    " AND (%(release)s::text IS NULL OR rm.release_id = %(release)s)"
    " AND (%(q)s::text IS NULL OR c.source_case_id ILIKE %(like)s OR r.case_run_id = %(q)s)"
    " AND (%(admitted_from)s::date IS NULL OR r.created_at >= %(admitted_from)s::date)"
    " AND (%(admitted_to)s::date IS NULL OR r.created_at < %(admitted_to)s::date + 1)"
    " AND (%(transcript)s::text IS NULL OR coalesce(a.detail->>'transcript', '') = %(transcript)s)"
    " AND (%(baseline)s::text IS NULL OR (coalesce(a.detail->>'baseline', '') = 'present') = (%(baseline)s = 'present'))"
    " AND (%(needs_review)s::text IS NULL OR v.detail->>'needs_review' = %(needs_review)s)"
    " AND (%(failed_at)s::text IS NULL OR (EXISTS (SELECT 1 FROM task_execution f WHERE f.case_run_id = r.case_run_id"
    " AND f.logical_task_id = %(failed_at)s AND f.status IN ('FAILED_RETRYABLE', 'FAILED_PERMANENT'))"
    " AND NOT EXISTS (SELECT 1 FROM task_execution s WHERE s.case_run_id = r.case_run_id"
    " AND s.logical_task_id = %(failed_at)s AND s.status = 'SUCCEEDED')))"
    " ORDER BY r.created_at DESC, r.case_run_id LIMIT %(limit)s OFFSET %(offset)s"
)
CASE_SQL = f"{_RUNS} WHERE r.case_run_id = %(run)s"
EVENTS_SQL = "SELECT state, created_at, detail FROM case_run_event WHERE case_run_id = %(run)s ORDER BY event_id"
TASKS_SQL = (
    "SELECT logical_task_id, program_version, status, error_code, output_artifact_refs, created_at"
    " FROM task_execution WHERE case_run_id = %(run)s ORDER BY created_at, logical_task_id"
)
JOB_SQL = (
    "SELECT status, attempts, max_attempts, last_error, lease_owner, trace_context, updated_at"
    " FROM workflow_job WHERE case_run_id = %(run)s"
)
CLASSIFICATIONS_SQL = "SELECT DISTINCT classification FROM artifact WHERE sha256 = %(sha)s"
RELEASES_SQL = (
    "SELECT rm.release_id, rm.manifest_ref, rm.created_at, count(r.case_run_id), count(x.case_run_id)"
    " FROM release_manifest rm LEFT JOIN case_run r ON r.release_manifest_ref = rm.manifest_ref"
    " LEFT JOIN case_run_retired x ON x.case_run_id = r.case_run_id"
    " GROUP BY 1, 2, 3 ORDER BY rm.created_at DESC"
)
RETIRED_SQL = "SELECT retired_at, reason FROM case_run_retired WHERE case_run_id = %(run)s"


@dataclass(frozen=True)
class CaseRow:
    case_run_id: str
    case_no: str
    release_id: str | None
    manifest_ref: str
    lane: str
    state: str | None
    admitted_at: datetime
    updated_at: datetime | None
    claims: int | None = None  # from the fact index, on the list only; None: no Pass 2 result indexed
    retired: bool = False  # hidden unless the Retired filter asks (LDR-0045)

    @property
    def state_label(self) -> str:
        return STATE_LABELS.get(self.state or "", self.state or "Not started")

    @property
    def pill(self) -> str:
        return {
            "PLAN_READY": "done",
            "EVIDENCE_READY": "done",
            "FAILED": "failed",
            "CANCELLED": "waiting",
            "ADMITTED": "waiting",
        }.get(self.state or "", "running")


@dataclass(frozen=True)
class Event:
    state: str
    at: datetime
    detail: dict[str, Any]

    @property
    def label(self) -> str:
        return STATE_LABELS.get(self.state, self.state)


@dataclass(frozen=True)
class StageResult:
    task: str
    version: str
    status: str
    error_code: str | None
    refs: tuple[str, ...]
    at: datetime

    @property
    def label(self) -> str:
        return STAGE_LABELS.get(self.task, self.task)

    @property
    def pill(self) -> str:
        """In the console's one status vocabulary: running, done, failed, waiting."""
        return {"SUCCEEDED": "done", "FAILED_RETRYABLE": "failed", "FAILED_PERMANENT": "failed"}.get(
            self.status, "waiting"
        )

    @property
    def status_label(self) -> str:
        return {
            "SUCCEEDED": "done",
            "FAILED_RETRYABLE": "failed, to retry",
            "FAILED_PERMANENT": "failed",
            "CANCELLED": "cancelled",
        }.get(self.status, self.status.replace("_", " ").lower())


@dataclass(frozen=True)
class WorkflowJob:
    status: str
    attempts: int
    max_attempts: int
    last_error: str | None
    lease_owner: str | None
    trace_id: str | None
    updated_at: datetime


@dataclass(frozen=True)
class CaseRun:
    row: CaseRow
    events: tuple[Event, ...]
    stages: tuple[StageResult, ...]
    job: WorkflowJob | None
    retired: tuple[datetime, str | None] | None = None  # when and why, if retired (LDR-0045)
    nodes: tuple[StageResult, ...] = ()  # its plan's retrievals (C07), by node id: shown under C07's index

    @property
    def refs(self) -> set[str]:
        """Every artifact its stages wrote: the only ones the console reads for this run."""
        return {ref for s in (*self.stages, *self.nodes) for ref in s.refs}


@dataclass(frozen=True)
class Step:
    """One stage of the line on the case page's tracker (the DLS Multi-Step Tracker)."""

    label: str
    kind: str  # done, current, failed, todo
    at: datetime | None = None
    gap: float | None = None  # seconds since the step before it
    detail: Mapping[str, Any] = field(default_factory=dict)
    ended: datetime | None = None  # when it failed or was cancelled in this stage


TERMINAL = ("PLAN_READY", "EVIDENCE_READY", "FAILED", "CANCELLED")


def steps(run: CaseRun) -> list[Step]:
    """Every stage of the line, in order: the ones reached with their time, the latest one current
    while the run goes on, the one it failed or was cancelled in marked so, then the ones not reached."""
    reached = {e.state: e for e in run.events}
    last = run.events[-1].state if run.events else None
    found: list[Step] = []
    previous: datetime | None = None
    for state, label in LINE:
        event = reached.get(state)
        if event is None:
            if last == "PLAN_READY":
                break  # its release has no retrieval, so the plan is where the run ends (LDR-0053)
            found.append(Step(label, "todo"))
            continue
        kind = "current" if state == last and last not in TERMINAL else "done"
        found.append(Step(label, kind, event.at, _gap(previous, event.at), event.detail))
        previous = event.at
    stopped = next((reached[s] for s in ("FAILED", "CANCELLED") if s in reached), None)
    if stopped is not None:
        kind = "failed" if stopped.state == "FAILED" else "stopped"
        where = max((i for i, step in enumerate(found) if step.kind != "todo"), default=None)
        if where is None:
            found.insert(0, Step(STATE_LABELS[stopped.state], kind, stopped.at, None, stopped.detail))
        else:  # the stage it was in when it failed or was cancelled
            step = found[where]
            found[where] = Step(step.label, kind, step.at, step.gap, {**step.detail, **stopped.detail}, stopped.at)
    return found


def _gap(before: datetime | None, at: datetime) -> float | None:
    return None if before is None else (at - before).total_seconds()


def _row(r: Sequence[Any]) -> CaseRow:
    return CaseRow(*r)


# --- the list's filters (LDR-0037) -------------------------------------------------------------

# C05 can fail too, since it stopped being a placeholder. C07's own result never does: a retrieval
# that fails is in its index, and the run goes on (LDR-0053).
FAILED_AT = {task: label for task, label in STAGE_LABELS.items() if task != "c07.retrieval"}
TRANSCRIPT = {"present": "With a transcript", "absent": "Without a transcript"}
BASELINE = {"present": "With customer accounts", "absent": "Without customer accounts"}
PRIMARY = {"SELECTED": "Selected", "AMBIGUOUS": "Ambiguous", "NO_ELIGIBLE_CLAIM": "No eligible claim"}
GROUNDING = {
    "GROUNDED": "Grounded",
    "PARTIAL": "Partial",
    "EVENT_TIME_APPROXIMATE": "Event time approximate",
    "UNGROUNDED": "Ungrounded",
}
ACCOUNTS = {
    "RESOLVED": "One account",
    "CANDIDATES": "Several possible accounts",
    "NONE": "No account named",
    "NOT_APPLICABLE": "Not about an account",
}
EVIDENCE = {"review": "Needs review: a retrieval failed or was blocked", "clear": "No retrieval failed"}
RETIRED = {"show": "Shown with the rest", "only": "Only retired runs"}  # unset: hidden (LDR-0045)
ROUTING_OUTCOMES = ("UNMAPPED", "NO_ELIGIBLE_VERTICAL")
MAX_CLAIMS = 99


def _date(value: str | None) -> date | None:
    try:
        return date.fromisoformat((value or "").strip()) if value else None
    except ValueError:
        return None


def _count(value: str | None) -> int | None:
    try:
        n = int((value or "").strip())
    except ValueError:
        return None
    return n if 0 <= n <= MAX_CLAIMS else None


def _one_of(value: str | None, allowed: Mapping[str, str] | Sequence[str]) -> str | None:
    return value if value in allowed else None


def _values(params: Mapping[str, Any], name: str) -> list[str]:
    """Every value of ``name``: repeated parameters (a multi-select) or one comma-separated value
    (the links the page builds)."""
    raw = params.getlist(name) if hasattr(params, "getlist") else [params.get(name)]
    return [v.strip() for item in raw if item for v in str(item).split(",") if v.strip()]


def _many(params: Mapping[str, Any], name: str, allowed: Mapping[str, str] | Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(v for v in _values(params, name) if v in allowed))


@dataclass(frozen=True)
class CaseFilters:
    """What the Cases page filters on. Values not on offer are dropped, never passed to SQL."""

    q: str = ""
    state: tuple[str, ...] = ()  # any of these stages (a multi-select)
    admitted_from: date | None = None
    admitted_to: date | None = None
    transcript: str | None = None
    baseline: str | None = None
    failed_at: str | None = None
    evidence: str | None = None  # how C07's retrievals went; a run without them matches neither
    claims_min: int | None = None
    claims_max: int | None = None
    primary: str | None = None
    vertical: tuple[str, ...] = ()  # a claim routed to any of these (a multi-select)
    grounding: str | None = None
    account: str | None = None
    retired: str | None = None  # "show" or "only"; unset: retired runs are hidden

    RESULT_FIELDS = ("claims_min", "claims_max", "primary", "vertical", "grounding", "account")
    MORE_FIELDS = (
        "admitted_from",
        "admitted_to",
        "transcript",
        "baseline",
        "failed_at",
        "evidence",
        "retired",
        *RESULT_FIELDS,
    )

    @classmethod
    def parse(cls, params: Mapping[str, Any]) -> CaseFilters:
        claims_min, claims_max = _count(params.get("claims_min")), _count(params.get("claims_max"))
        if claims_min is not None and claims_max is not None and claims_max < claims_min:
            claims_min, claims_max = claims_max, claims_min
        start, end = _date(params.get("admitted_from")), _date(params.get("admitted_to"))
        if start and end and end < start:
            start, end = end, start
        verticals = tuple(dict.fromkeys(v for v in _values(params, "vertical") if len(v) <= 80))[:20]
        return cls(
            q=(params.get("q") or "").strip(),
            state=_many(params, "state", STATES),
            admitted_from=start,
            admitted_to=end,
            transcript=_one_of(params.get("transcript"), TRANSCRIPT),
            baseline=_one_of(params.get("baseline"), BASELINE),
            failed_at=_one_of(params.get("failed_at"), FAILED_AT),
            evidence=_one_of(params.get("evidence"), EVIDENCE),
            claims_min=claims_min,
            claims_max=claims_max,
            primary=_one_of(params.get("primary"), PRIMARY),
            vertical=verticals,
            grounding=_one_of(params.get("grounding"), GROUNDING),
            account=_one_of(params.get("account"), ACCOUNTS),
            retired=_one_of(params.get("retired"), RETIRED),
        )

    @property
    def on_results(self) -> bool:
        """Whether a filter needs the stage results (the fact index), not just Postgres."""
        return any(getattr(self, name) not in (None, ()) for name in self.RESULT_FIELDS)

    @property
    def more(self) -> int:
        """How many of the "More filters" are set; a date or claims range counts once."""
        return len(self.chips())

    @property
    def active(self) -> bool:
        return bool(self.q) or bool(self.state) or self.more > 0

    def query(self, **changes: Any) -> dict[str, str]:
        """The filters as URL parameters, with ``changes``; unset ones left out."""
        values = {f.name: getattr(self, f.name) for f in fields(self)} | changes
        return {
            k: ",".join(v) if isinstance(v, tuple) else str(v) for k, v in values.items() if v not in (None, "", ())
        }

    def chips(self) -> list[tuple[str, tuple[str, ...]]]:
        """The "More filters" in use, as (label, the parameters removing it clears)."""
        found: list[tuple[str, tuple[str, ...]]] = []
        start, end = self.admitted_from, self.admitted_to
        if start or end:
            label = (
                f"Admitted {start} to {end}"
                if start and end
                else f"Admitted from {start}"
                if start
                else f"Admitted by {end}"
            )
            found.append((label, ("admitted_from", "admitted_to")))
        for name, labels in (("transcript", TRANSCRIPT), ("baseline", BASELINE)):
            value = getattr(self, name)
            if value:
                found.append((labels[value], (name,)))
        if self.failed_at:
            found.append((f"Failed at {FAILED_AT[self.failed_at]}", ("failed_at",)))
        if self.evidence:
            found.append(
                (f"Evidence: {EVIDENCE[self.evidence][0].lower()}{EVIDENCE[self.evidence][1:]}", ("evidence",))
            )
        if self.retired:
            found.append(("Retired runs shown" if self.retired == "show" else "Only retired runs", ("retired",)))
        lo, hi = self.claims_min, self.claims_max
        if lo is not None or hi is not None:
            if lo == hi:
                label = f"{lo} claim{'' if lo == 1 else 's'}"
            elif hi is None:
                label = f"{lo} or more claims"
            elif lo is None:
                label = f"Up to {hi} claim{'' if hi == 1 else 's'}"
            else:
                label = f"{lo} to {hi} claims"
            found.append((label, ("claims_min", "claims_max")))
        if self.primary:
            found.append((f"Primary claim: {PRIMARY[self.primary].lower()}", ("primary",)))
        if self.vertical:
            found.append((f"Vertical: {', '.join(self.vertical)}", ("vertical",)))
        if self.grounding:
            found.append((f"A claim {GROUNDING[self.grounding].lower()}", ("grounding",)))
        if self.account:
            found.append((f"A claim: {ACCOUNTS[self.account].lower()}", ("account",)))
        return found

    def matches(self, facts: Mapping[str, Mapping[str, Any]]) -> bool:
        """``facts`` by task. A result filter needs that stage's result: a run without it doesn't match."""
        pass2, c03, c04 = (facts.get(t) for t in ("c02.pass2", "c03.primary_selection", "c04.routing"))
        if self.claims_min is not None or self.claims_max is not None or self.grounding or self.account:
            if pass2 is None:
                return False
            n = int(pass2.get("claims", 0))
            if self.claims_min is not None and n < self.claims_min:
                return False
            if self.claims_max is not None and n > self.claims_max:
                return False
            if self.grounding and self.grounding not in pass2.get("grounding", ()):
                return False
            if self.account and self.account not in pass2.get("accounts", ()):
                return False
        if self.primary and (c03 is None or c03.get("primary") != self.primary):
            return False
        return not (self.vertical and (c04 is None or not set(self.vertical) & set(c04.get("verticals", ()))))


@dataclass(frozen=True)
class CasePage:
    rows: list[CaseRow]
    more: bool  # is there a next page
    unindexed: int = 0  # runs with a result the fact index doesn't hold yet: result filters can't see them


def list_cases(
    db, *, release: str | None = None, filters: CaseFilters | None = None, offset: int = 0, facts=None
) -> CasePage:
    """A page of case runs, newest first. ``q`` matches a case number (part of it) or a run id.

    Filters Postgres holds go into the SQL. Result filters read ``facts`` (a ``FactIndex``): every
    run the SQL keeps is checked, then paged here.
    """
    filters = filters or CaseFilters()
    q = filters.q or None
    offset = max(0, offset)
    on_results = filters.on_results and facts is not None
    params = {
        "state": list(filters.state) or None,
        "release": release or None,
        "q": q,
        "like": f"%{q}%" if q else None,
        "admitted_from": filters.admitted_from,
        "admitted_to": filters.admitted_to,
        "transcript": filters.transcript,
        "baseline": filters.baseline,
        "failed_at": filters.failed_at,
        "needs_review": {"review": "true", "clear": "false"}.get(filters.evidence or ""),
        "retired": filters.retired or "hide",
        "limit": None if on_results else PAGE_ROWS + 1,  # one more: is there a next page
        "offset": 0 if on_results else offset,
    }
    with db.transaction() as tx:
        found = tx.all(CASES_SQL, params)
    known = facts.get(ref for r in found for ref in r[8:11]) if facts is not None else {}
    unindexed = sum(1 for r in found for ref in r[8:11] if ref and ref not in known)
    rows: list[CaseRow] = []
    for r in found:
        by_task = {
            task: known[ref]
            for task, ref in zip(("c02.pass2", "c03.primary_selection", "c04.routing"), r[8:11], strict=True)
            if ref in known
        }
        if on_results and not filters.matches(by_task):
            continue
        claims = by_task.get("c02.pass2", {}).get("claims")
        rows.append(CaseRow(*r[:8], claims=claims, retired=bool(r[11]) if len(r) > 11 else False))
    if on_results:
        page = rows[offset : offset + PAGE_ROWS + 1]
        return CasePage(page[:PAGE_ROWS], len(page) > PAGE_ROWS, unindexed)
    return CasePage(rows[:PAGE_ROWS], len(rows) > PAGE_ROWS, unindexed)


@dataclass(frozen=True)
class Matching:
    """Every run a filter matches, across all pages (the Cases page's "Select all", LDR-0045)."""

    ids: tuple[str, ...]
    unindexed: int  # runs whose results the fact index doesn't hold yet: result filters may miss them


def matching_runs(db, *, release: str | None, filters: CaseFilters, facts=None) -> Matching:
    """The runs ``list_cases`` would list on every page, newest first, read again now."""
    params = {
        "state": list(filters.state) or None,
        "release": release or None,
        "q": filters.q or None,
        "like": f"%{filters.q}%" if filters.q else None,
        "admitted_from": filters.admitted_from,
        "admitted_to": filters.admitted_to,
        "transcript": filters.transcript,
        "baseline": filters.baseline,
        "failed_at": filters.failed_at,
        "needs_review": {"review": "true", "clear": "false"}.get(filters.evidence or ""),
        "retired": filters.retired or "hide",
        "limit": None,
        "offset": 0,
    }
    with db.transaction() as tx:
        found = tx.all(CASES_SQL, params)
    if not (filters.on_results and facts is not None):
        return Matching(tuple(r[0] for r in found), 0)
    known = facts.get(ref for r in found for ref in r[8:11])
    unindexed = sum(1 for r in found for ref in r[8:11] if ref and ref not in known)
    ids = []
    for r in found:
        by_task = {
            task: known[ref]
            for task, ref in zip(("c02.pass2", "c03.primary_selection", "c04.routing"), r[8:11], strict=True)
            if ref in known
        }
        if filters.matches(by_task):
            ids.append(r[0])
    return Matching(tuple(ids), unindexed)


def trace_id(traceparent: str | None) -> str | None:
    """The trace id from a W3C traceparent, ``00-<32 hex>-<16 hex>-<flags>``."""
    parts = (traceparent or "").split("-")
    return parts[1] if len(parts) == 4 and len(parts[1]) == 32 else None


def read_case(db, case_run_id: str) -> CaseRun | None:
    with db.transaction() as tx:
        found = tx.one(CASE_SQL, {"run": case_run_id})
        if found is None:
            return None
        events = tuple(
            Event(s, at, d if isinstance(d, dict) else {}) for s, at, d in tx.all(EVENTS_SQL, {"run": case_run_id})
        )
        tasks = [
            StageResult(task, version, status, error, tuple(refs or ()), at)
            for task, version, status, error, refs, at in tx.all(TASKS_SQL, {"run": case_run_id})
        ]
        nodes = tuple(t for t in tasks if t.task.startswith(RETRIEVAL_NODE))
        stages = tuple(t for t in tasks if not t.task.startswith(RETRIEVAL_NODE))
        job = tx.one(JOB_SQL, {"run": case_run_id})
        retired = tx.one(RETIRED_SQL, {"run": case_run_id})
    workflow = None
    if job is not None:
        status, attempts, max_attempts, last_error, owner, context, updated = job
        workflow = WorkflowJob(status, attempts, max_attempts, last_error, owner, trace_id(context), updated)
    return CaseRun(_row(found), events, stages, workflow, (retired[0], retired[1]) if retired else None, nodes)


@dataclass(frozen=True)
class Withheld:
    """A stage result the page doesn't show, and why."""

    reason: str


class NotShown(LookupError):
    """An artifact the console won't read: not this run's, or not INTERNAL."""


def read_result(db, store, run: CaseRun, ref: str) -> bytes:
    """A stage result of ``run``, INTERNAL only. Anything else raises ``NotShown``."""
    if ref not in run.refs or not ref.startswith("sha256:"):
        raise NotShown(ref)
    with db.transaction() as tx:
        stored = set(tx.column(CLASSIFICATIONS_SQL, {"sha": ref.removeprefix("sha256:")}))
    if Classification.INTERNAL.value not in stored:
        raise NotShown(ref)
    return store.get(ref, classification=Classification.INTERNAL, authorization=READER)


def read_evidence(db, store, run: CaseRun, index: Any) -> dict[str, Any]:
    """The retrievals' results by node, as C07's index lists them. One that isn't shown or can't be
    read is a ``Withheld``; a service that isn't connected has nothing to read, so it is left out."""
    found: dict[str, Any] = {}
    for entry in (index.get("entries") or ()) if isinstance(index, Mapping) else ():
        if entry.get("status") == "NOT_AVAILABLE":
            continue
        try:
            found[entry["node_id"]] = parse_result(read_result(db, store, run, entry["result_ref"]))
        except NotShown:
            found[entry["node_id"]] = Withheld("It isn't INTERNAL, so the console doesn't show it.")
        except Exception as exc:  # noqa: BLE001 - one unreadable result mustn't hide the others
            logger.warning("console: retrieval result unreadable: %s", type(exc).__name__)
            found[entry["node_id"]] = Withheld(f"Can't read it from the artifact store ({type(exc).__name__}).")
    return found


def read_baseline(db, store, run: CaseRun, pass2: Any) -> bytes:
    """The baseline profile Pass 2 was given: the customer accounts and fields it saw.

    Only the ref the run's own Pass 2 result names, and only INTERNAL; anything else raises
    ``NotShown``. Never the ref map (RESTRICTED), which holds the identifiers.
    """
    ref = pass2.get("baseline_profile_ref") if isinstance(pass2, Mapping) else None
    pass2_refs = {r for s in run.stages if s.task == "c02.pass2" for r in s.refs}
    if not isinstance(ref, str) or not ref.startswith("sha256:") or not pass2_refs:
        raise NotShown(str(ref))
    with db.transaction() as tx:
        stored = set(tx.column(CLASSIFICATIONS_SQL, {"sha": ref.removeprefix("sha256:")}))
    if Classification.INTERNAL.value not in stored:
        raise NotShown(ref)
    return store.get(ref, classification=Classification.INTERNAL, authorization=READER)


# The baseline's fields, in the order the case page shows them (BaselineAccount).
ACCOUNT_FIELDS = (
    ("product", "Product"),
    ("co_brand_partner", "Co-brand"),
    ("business_unit", "Business unit"),
    ("account_type", "Type"),
    ("status_at_case", "Status at case"),
    ("opened_month", "Opened"),
    ("card_replaced_month", "Card replaced"),
    ("holder", "Holder"),
    ("card_role", "Card role"),
    ("role_detail", "Role detail"),
    ("market", "Market"),
)


@dataclass(frozen=True)
class CustomerData:
    """What Pass 2 was given about the customer, shaped for the case page."""

    received: str | None  # the case received date Pass 2 saw
    temporal_quality: str | None
    accounts: list[Mapping[str, Any]]
    columns: list[tuple[str, str]]  # only the fields some account has
    claims_by_account: dict[str, int]  # account ref → how many claims name it

    def label(self, ref: str) -> str:
        """``A1 · Platinum Card`` (the product, when known)."""
        account = next((a for a in self.accounts if a.get("account_ref") == ref), None)
        product = (account or {}).get("product")
        return f"{ref} · {product}" if product else ref

    def is_case_account(self, ref: str) -> bool:
        return any(a.get("account_ref") == ref and a.get("is_case_account") for a in self.accounts)


@dataclass(frozen=True)
class PlanBranch:
    """One claim's part of a C05 plan (or the case-level check's), as the case page shows it."""

    claim_id: str | None  # None: the case-level check
    vertical: str | None
    points: tuple[Mapping[str, Any], ...]  # the verification points, from c05.verification
    retrievals: tuple[Mapping[str, Any], ...]  # the RETRIEVAL tasks: service, runnable, point ids
    injected: tuple[str, ...] = ()  # tasks the controller added


@dataclass(frozen=True)
class PlanView:
    branches: tuple[PlanBranch, ...]
    tasks: int
    retrievals: int
    runnable: int
    injected: tuple[str, ...]
    warnings: tuple[str, ...]


def plan_view(results: Mapping[str, Any]) -> PlanView | None:
    """C05's plan grouped by branch, claims in plan order then the case-level check (planning-stage.md
    decision 8). ``None`` when there is no plan to show."""
    planning = results.get("c05.planning")
    if not isinstance(planning, Mapping) or not isinstance(planning.get("plan"), Mapping):
        return None
    plan, report = planning["plan"], planning.get("report") or {}
    verification = results.get("c05.verification")
    points = verification.get("points", []) if isinstance(verification, Mapping) else []
    order: dict[str | None, list[Mapping[str, Any]]] = {}
    for node in plan.get("nodes", []):
        if node.get("kind") in ("RETRIEVAL", "COVERAGE", "ASSESSMENT", "CRITIQUE", "CASE_CONDUCT"):
            order.setdefault(node.get("claim_id"), []).append(node)
    branches = []
    all_retrievals = [n for n in plan.get("nodes", []) if n.get("kind") == "RETRIEVAL"]
    for claim_id, nodes in order.items():
        # A point shared with this claim is retrieved once, under the claim that owns it (LDR-0052 §6).
        shared = {
            p.get("point_id") for p in points if isinstance(p, Mapping) and claim_id in (p.get("shared_with") or ())
        }
        retrievals = tuple(
            n for n in all_retrievals if n.get("claim_id") == claim_id or shared & set(n.get("point_ids") or ())
        )
        branches.append(
            PlanBranch(
                claim_id,
                next((n.get("vertical_id") for n in nodes if n.get("vertical_id")), None),
                tuple(
                    p
                    for p in points
                    if isinstance(p, Mapping)
                    and (p.get("claim_id") == claim_id or claim_id in (p.get("shared_with") or ()))
                ),
                retrievals,
                tuple(n["node_id"] for n in nodes if n.get("injected_by_controller")),
            )
        )
    branches.sort(key=lambda b: b.claim_id is None)  # the case-level check last
    return PlanView(
        tuple(branches),
        len(plan.get("nodes", [])),
        len(all_retrievals),
        int(plan.get("runnable_retrievals") or 0),
        tuple(report.get("injected_node_ids") or ()),
        tuple(w.get("message", "") for w in report.get("warnings") or ()),
    )


EXCERPT_CHARS = 300  # of a passage, on the case page and in the review workbook


def excerpt(text: str, most: int = EXCERPT_CHARS) -> str:
    """The start of a passage on one line, cut at a word."""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= most else flat[:most].rsplit(" ", 1)[0] + "…"


def cited(passage: Mapping[str, Any]) -> str:
    """Where a passage is from: the document, its section, and its pages or address."""
    start, end = passage.get("page_start"), passage.get("page_end")
    pages = f"p. {start}" if start == end else f"pp. {start}–{end}"
    where = pages if start else passage.get("url")
    named = " · ".join(x for x in (passage.get("document"), passage.get("section")) if x)
    return f"{named} ({where})" if where else named


@dataclass(frozen=True)
class PassageView:
    cited: str  # the document, its section and its pages
    excerpt: str
    url: str | None  # an article's, when it is a web address


@dataclass(frozen=True)
class PointEvidence:
    point_id: str
    question: str
    passages: tuple[PassageView, ...]
    blocked: bool  # the gateway blocked its search: nothing found may not mean nothing there


@dataclass(frozen=True)
class RetrievalView:
    node_id: str
    service: str
    status: str
    said: str  # what came back, in words
    points: tuple[PointEvidence, ...]
    ref: str
    problem: str | None = None  # why its result can't be shown


@dataclass(frozen=True)
class EvidenceView:
    """C07's results grouped by claim, then the case-level check."""

    branches: tuple[tuple[str | None, tuple[RetrievalView, ...]], ...]
    asked: int  # services that were asked; the rest aren't connected
    found: int  # searches, a point in a store, that found something
    searched: int
    needs_review: bool
    unread: int = 0  # retrievals whose result can't be shown: the counts leave them out


def evidence_view(results: Mapping[str, Any], evidence: Mapping[str, Any]) -> EvidenceView | None:
    """What the case page shows under C07; ``None`` without an index."""
    index, verification = results.get("c07.retrieval"), results.get("c05.verification")
    if not isinstance(index, Mapping) or not isinstance(index.get("entries"), list):
        return None
    points = (verification.get("points") or ()) if isinstance(verification, Mapping) else ()
    questions = {p.get("point_id"): p.get("question") or "" for p in points if isinstance(p, Mapping)}
    branches: dict[str | None, list[RetrievalView]] = {}
    searched = found = asked = 0
    for entry in index["entries"]:
        status, result = entry.get("status"), evidence.get(entry.get("node_id"))
        views: list[PointEvidence] = []
        if isinstance(result, Mapping):
            blocked = set(result.get("blocked_point_ids") or ())
            by_point: dict[str, list[Mapping[str, Any]]] = {p: [] for p in result.get("unanswered_point_ids") or ()}
            for passage in result.get("passages") or ():
                by_point.setdefault(passage.get("point_id"), []).append(passage)
            for point_id, passages in sorted(by_point.items(), key=lambda kv: int(kv[0][1:])):
                shown = tuple(
                    PassageView(cited({**p, "url": None}), excerpt(p.get("text", "")), _web_address(p.get("url")))
                    for p in sorted(passages, key=lambda p: p.get("rank") or 0)
                )
                views.append(PointEvidence(point_id, questions.get(point_id, ""), shown, point_id in blocked))
        if status != "NOT_AVAILABLE":
            asked += 1
        searched += len(views)
        with_hits = sum(1 for v in views if v.passages)
        found += with_hits
        said = {
            "ANSWERED": "Found something for every point",
            "PARTIAL": f"Found something for {with_hits} of {len(views)} points"
            if views
            else "Found something for some points",
            "NOT_FOUND": "Found nothing",
            "FAILED": f"Failed ({result.get('error_code')})" if isinstance(result, Mapping) else "Failed",
            "NOT_AVAILABLE": "Not connected yet",
        }.get(status, status or "")
        branches.setdefault(entry.get("claim_id"), []).append(
            RetrievalView(
                entry.get("node_id") or "",
                entry.get("service_id") or "",
                status or "",
                said,
                tuple(views),
                entry.get("result_ref") or "",
                result.reason if isinstance(result, Withheld) else None,
            )
        )
    ordered = sorted(branches.items(), key=lambda kv: kv[0] is None)  # the case-level check last
    review = any(e.get("status") == "FAILED" or e.get("blocked_point_ids") for e in index["entries"])
    unread = sum(1 for _, retrievals in ordered for r in retrievals if r.problem)
    return EvidenceView(tuple((c, tuple(r)) for c, r in ordered), asked, found, searched, review, unread)


def _web_address(url: Any) -> str | None:
    """Only a web address becomes a link: it comes from a file, not from us."""
    return url if isinstance(url, str) and url.startswith(("https://", "http://")) else None


def customer_data(pass2: Mapping[str, Any], baseline: Any) -> CustomerData:
    accounts = (
        [a for a in (baseline or {}).get("accounts", ()) if isinstance(a, Mapping)]
        if isinstance(baseline, Mapping)
        else []
    )
    columns = [(key, label) for key, label in ACCOUNT_FIELDS if any(a.get(key) for a in accounts)]
    used: dict[str, int] = {}
    for claim in pass2.get("claims", ()):
        for ref in (claim.get("account_refs") or ()) if isinstance(claim, Mapping) else ():
            used[ref] = used.get(ref, 0) + 1
    received = pass2.get("case_received_date") or (
        baseline.get("case_received_date") if isinstance(baseline, Mapping) else None
    )
    quality = baseline.get("temporal_quality") if isinstance(baseline, Mapping) else None
    return CustomerData(received, quality, accounts, columns, used)


def parse_result(data: bytes) -> Any:
    try:
        return json.loads(data)
    except ValueError:
        return None


# --- Grafana (decision 8): links, never embedding ----------------------------------------------

TEMPO = {"type": "tempo", "uid": "tempo"}  # the provisioned datasources (docker/observability/grafana)
LOKI = {"type": "loki", "uid": "loki"}


def _explore(base: str, datasource: dict, query: dict, start: datetime, end: datetime) -> str:
    pane = {
        "datasource": datasource["uid"],
        "queries": [{"refId": "A", "datasource": datasource, **query}],
        "range": {"from": str(int(start.timestamp() * 1000)), "to": str(int(end.timestamp() * 1000))},
    }
    return f"{base.rstrip('/')}/explore?schemaVersion=1&orgId=1&panes={quote(json.dumps({'a': pane}, separators=(',', ':')))}"


def _window(run: CaseRun) -> tuple[datetime, datetime]:
    last = max([run.row.admitted_at, *(e.at for e in run.events)])
    return run.row.admitted_at - timedelta(minutes=10), last + timedelta(hours=1)


def trace_url(base: str, run: CaseRun) -> str | None:
    if run.job is None or run.job.trace_id is None:
        return None
    return _explore(base, TEMPO, {"queryType": "traceql", "query": run.job.trace_id}, *_window(run))


def logs_url(base: str, run: CaseRun) -> str | None:
    if run.job is None or run.job.trace_id is None:
        return None
    expr = f'{{service_name=~"cfr.*"}} | trace_id="{run.job.trace_id}"'
    return _explore(base, LOKI, {"expr": expr, "queryType": "range"}, *_window(run))


# --- releases ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pinned:
    manifest_ref: str
    pinned_at: datetime
    runs: int
    retired: int = 0  # of its runs (LDR-0045)


@dataclass
class Release:
    release_id: str
    manifest: ReleaseManifest | None = None  # from registry/releases/<id>.yaml
    problem: str | None = None  # why the file couldn't be read
    mismatches: list[Mismatch] = field(default_factory=list)
    pinned: list[Pinned] = field(default_factory=list)  # every version pinned in the database, newest first
    blockers: list[str] = field(default_factory=list)  # why new cases can't be admitted under it

    @property
    def current_ref(self) -> str | None:
        return self.manifest.ref if self.manifest else None

    @property
    def runs(self) -> int:
        return sum(p.runs for p in self.pinned)


def procedure_store_problem(snapshot: str, env: Mapping[str, str]) -> str | None:
    """Why the snapshot's store in Postgres can't serve routing (LDR-0049), or None when it can."""
    return _store_problem("procedures", snapshot, env)


def chc_store_problem(snapshot: str, env: Mapping[str, str]) -> str | None:
    """Why the CHC snapshot's store can't serve retrieval (C07), or None when it can."""
    return _store_problem("chc", snapshot, env)


def _store_problem(kind: str, snapshot: str, env: Mapping[str, str]) -> str | None:
    from cfr_v2.state import Database
    from cfr_v2.stores import StoreKind, StoreRecords, stores_url
    from cfr_v2.stores.procedures import ProcedureStoreError, snapshot_store

    db = Database(stores_url(env), max_connections=1)
    try:
        snapshot_store(StoreRecords(db), StoreKind(kind), snapshot)
        return None
    except ProcedureStoreError as exc:
        return str(exc)
    except db.driver.Error as exc:
        return f"can't read the stores database ({type(exc).__name__})"
    finally:
        db.close()


def blockers(
    release: Release,
    root: Path,
    env: Mapping[str, str],
    *,
    store_problem: Callable[[str], str | None] | None = None,
    chc_problem: Callable[[str], str | None] | None = None,
) -> list[str]:
    """Why new cases shouldn't be admitted under ``release``; empty when it can be made current.
    The same checks intake and the worker make, and the C04 stage's: a release that fails one
    would admit cases certain to fail. ``store_problem`` and ``chc_problem``: the snapshots' store
    checks (Postgres); CHC's matters only to a release that retrieves (C07)."""
    if release.problem or release.manifest is None:
        return ["its file can't be read" if release.problem else "its file is no longer in the registry"]
    found = []
    if release.mismatches:
        found.append("its stage versions don't match this code, so intake refuses it")
    manifest = release.manifest
    if not manifest.routing_verticals or not manifest.procedure_snapshot:
        found.append("it pins no knowledge document or procedure snapshot, so routing would fail")
    else:
        check = store_problem or (lambda ref: procedure_store_problem(ref, env))
        if problem := check(manifest.procedure_snapshot):
            found.append(f"its procedure snapshot's store isn't ready: {problem}")
    unpinned = retrieval_problems(manifest, lambda v: load_services(v, root / "registry"))
    found += [f"it can't retrieve: {p}" for p in unpinned]
    if has_retrieval(manifest) and manifest.chc_snapshot:
        check = chc_problem or (lambda ref: chc_store_problem(ref, env))
        if problem := check(manifest.chc_snapshot):
            found.append(f"its CHC snapshot's store isn't ready: {problem}")
    return found


def read_releases(registry: Path, db_rows: Callable[[], list[tuple]] | None) -> tuple[list[Release], str | None]:
    """Releases in the registry and the database. Returns them and why the database couldn't be read."""
    from cfr_v2.registry import ReleaseRegistry

    found: dict[str, Release] = {}
    reg = ReleaseRegistry(registry)
    for path in sorted((registry / "releases").glob("*.yaml")):
        release = found.setdefault(path.stem, Release(path.stem))
        try:
            release.manifest = reg.load(path.stem)
            release.mismatches = stage_mismatches(release.manifest, STAGES)
        except Exception as exc:  # noqa: BLE001 - shown on the page; a broken file mustn't hide the rest
            first = (str(exc).replace(str(registry), "registry").splitlines() or [type(exc).__name__])[0]
            release.problem = f"{path.name}: {first}"
    error = None
    if db_rows is not None:
        try:
            for release_id, ref, at, runs, *retired in db_rows():
                pinned = Pinned(ref, at, int(runs), int(retired[0]) if retired else 0)
                found.setdefault(release_id, Release(release_id)).pinned.append(pinned)
        except Exception as exc:  # noqa: BLE001 - the page shows the type; the message can name hosts
            error = type(exc).__name__
    return sorted(found.values(), key=lambda r: r.release_id, reverse=True), error


__all__ = [
    "PAGE_ROWS",
    "STAGES",
    "STATES",
    "CaseFilters",
    "CasePage",
    "CaseRow",
    "CaseRun",
    "CustomerData",
    "NotShown",
    "PlanBranch",
    "PlanView",
    "Release",
    "Withheld",
    "blockers",
    "customer_data",
    "list_cases",
    "logs_url",
    "parse_result",
    "plan_view",
    "read_baseline",
    "read_case",
    "read_releases",
    "read_result",
    "steps",
    "trace_url",
]
