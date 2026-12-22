"""What the Cases and Releases pages read (LDR-0023 decisions 7 and 8). Read-only.

Stage results are read through ``cfr_v2.results`` only, whose reader gives out a run's own INTERNAL
results: the console never reads RESTRICTED artifacts (transcripts, source records, redaction maps),
whatever it is asked for. Each case links to its trace and logs in Grafana.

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

from cfr_v2.contracts import PointCoverage, ReleaseManifest
from cfr_v2.contracts.evidence import DOCUMENT_SERVICES
from cfr_v2.coverage.again import SECOND_SEARCHES_PER_CASE, qualifies, searches_again
from cfr_v2.registry.evidence_services import load_services
from cfr_v2.results import StageResult as StoredResult
from cfr_v2.results import Withheld, cited, excerpt, run_tasks
from cfr_v2.runtime.release_check import Mismatch, has_retrieval, retrieval_problems, stage_mismatches
from cfr_v2.runtime.stages import FINISHED_STATES, STAGES
from cfr_v2.telemetry import get_logger

from .status import LINE

logger = get_logger(__name__)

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
    "c08.coverage": "C08 coverage",
}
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
# Each case's newest run under the release shown, not retired (LDR-0063), worked out once: asking "is there a newer
# run?" row by row scanned the runs once per run, 9 s for 10,000 runs (2026-12-22)
_NEWEST = (
    "SELECT DISTINCT ON (n.case_id) n.case_id, n.created_at, n.case_run_id FROM case_run n"
    " LEFT JOIN release_manifest nm ON nm.manifest_ref = n.release_manifest_ref"
    " WHERE (%(release)s::text IS NULL OR nm.release_id = %(release)s)"
    " AND NOT EXISTS (SELECT 1 FROM case_run_retired y WHERE y.case_run_id = n.case_run_id)"
    " ORDER BY n.case_id, n.created_at DESC, n.case_run_id DESC"
)
CASES_SQL = (
    f"WITH latest AS ({_LATEST}), newest AS ({_NEWEST})"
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
    " LEFT JOIN newest w ON w.case_id = r.case_id"
    " WHERE (%(state)s::text[] IS NULL OR l.state = ANY(%(state)s))"
    " AND (%(retired)s::text = 'show' OR (x.case_run_id IS NOT NULL) = (%(retired)s::text = 'only'))"
    " AND (%(release)s::text IS NULL OR rm.release_id = %(release)s)"
    # One run per case unless asked (LDR-0063): is there a newer run of the case, under the release shown, not retired
    " AND (%(copies)s::text = 'every' OR r.case_run_id = %(q)s"
    " OR coalesce((w.created_at, w.case_run_id) > (r.created_at, r.case_run_id), false) = (%(copies)s::text = 'older'))"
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
JOB_SQL = (
    "SELECT status, attempts, max_attempts, last_error, lease_owner, trace_context, updated_at"
    " FROM workflow_job WHERE case_run_id = %(run)s"
)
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
            **dict.fromkeys(ENDS, "done"),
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
class StageResult(StoredResult):
    """With the words and colours the pages show it in."""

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
    nodes: tuple[StageResult, ...] = ()  # its plan's own tasks, by node id: retrievals are shown under C07's index


@dataclass(frozen=True)
class Step:
    """One stage of the line on the case page's tracker (the DLS Multi-Step Tracker)."""

    label: str
    kind: str  # done, current, failed, todo
    at: datetime | None = None
    gap: float | None = None  # seconds since the step before it
    detail: Mapping[str, Any] = field(default_factory=dict)
    ended: datetime | None = None  # when it failed or was cancelled in this stage


ENDS = FINISHED_STATES  # where a run that went well can end, by its release (LDR-0053, LDR-0062)
TERMINAL = (*ENDS, "FAILED", "CANCELLED")


REUSED = {"reused": "from the run it re-ran"}
WILL_REUSE = {"will reuse": "the result of the run it re-runs"}  # a re-run not started yet
WOULD_HAVE_REUSED = {"would have reused": "the result of the run it re-ran"}  # stopped before it started
STOPS = ("FAILED", "CANCELLED")


def rerun_start(run: CaseRun) -> int | None:
    """Where in ``STAGES`` a re-run starts (LDR-0045), from what its admission recorded; None for a first run."""
    admitted = next((e for e in run.events if e.state == "ADMITTED"), None)
    start = (admitted.detail or {}).get("from") if admitted else None
    ids = [s.logical_task_id for s in STAGES]
    return ids.index(start) if start in ids else None


def reused_states(run: CaseRun) -> frozenset[str]:
    """The stages a re-run copied from the run it re-ran: those before the one it re-ran from, but not one that shares
    its state with it (Pass 1 and Pass 2 are both UNDERSTANDING)."""
    at = rerun_start(run)
    return frozenset() if at is None else frozenset(s.state for s in STAGES[:at]) - {STAGES[at].state}


def position(run: CaseRun) -> str | None:
    """The furthest stage of the line the run has reached. A retry records its first stage again, and a re-run records
    UNDERSTANDING when it starts, though both go on from further along: neither moves a run back."""
    states = [state for state, _ in LINE]
    reused, at = reused_states(run), rerun_start(run)
    seen = [e.state for e in run.events if e.state in states]
    if at is not None:  # a state it reused stands for the first stage it runs itself
        seen = [STAGES[at].state if state in reused else state for state in seen]
    return max(seen, key=states.index, default=None)


def steps(run: CaseRun) -> list[Step]:
    """Every stage of the line, in order: the ones passed, with their time where one was recorded; the ones a re-run
    reused; where the run is, as current, or failed or cancelled there; then the ones to come. A run that finished stops
    at its last stage: its release goes no further. Every shape is in tests/unit/console/test_tracker.py."""
    reached = {e.state: e for e in run.events}  # the latest of each
    stop = next((reached[s] for s in STOPS if s in reached), None)
    reused = reused_states(run)
    started = any(e.state not in ("ADMITTED", *STOPS) for e in run.events)
    at = position(run)
    here = [state for state, _ in LINE].index(at) if at else -1
    finished = stop is None and at in ENDS
    found: list[Step] = []
    previous: datetime | None = None
    for i, (state, label) in enumerate(LINE):
        if state in reused:  # copied at admission; shown as done once the re-run is under way
            if started:
                found.append(Step(label, "done", detail=REUSED))
            else:
                found.append(Step(label, "todo", detail=WOULD_HAVE_REUSED if stop else WILL_REUSE))
            continue
        if i > here:
            if finished:
                break  # its release stops there: no retrieval, or no coverage (LDR-0053, LDR-0062)
            found.append(Step(label, "todo"))
            continue
        event = reached.get(state)
        when = {"at": event.at, "gap": _gap(previous, event.at), "detail": event.detail} if event else {}
        if event:
            previous = event.at
        if i < here:
            found.append(Step(label, "done", **when))  # passed: with no record of it, there is no time to show
        elif stop is not None:  # where it failed or was cancelled
            kind = "failed" if stop.state == "FAILED" else "stopped"
            detail = {**(event.detail if event else {}), **stop.detail}
            found.append(Step(label, kind, when.get("at"), when.get("gap"), detail, stop.at))
        else:
            found.append(Step(label, "done" if finished else "current", **when))
    if stop is not None and here < 0:  # stopped before anything: no stage to mark
        found.insert(
            0,
            Step(
                STATE_LABELS[stop.state], "failed" if stop.state == "FAILED" else "stopped", stop.at, None, stop.detail
            ),
        )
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
COPIES = {"every": "Every run", "older": "Only older runs"}  # unset: the latest of each case (LDR-0063)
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
    copies: str | None = None  # "every" or "older"; unset: each case's latest run only

    @property
    def shown_copies(self) -> str:
        """Which runs of a case to list. Asking for retired runs shows every one of them: a retired older copy would
        otherwise stay hidden behind the run that replaced it, and couldn't be restored or purged."""
        return self.copies or ("every" if self.retired else "latest")

    RESULT_FIELDS = ("claims_min", "claims_max", "primary", "vertical", "grounding", "account")
    MORE_FIELDS = (
        "admitted_from",
        "admitted_to",
        "transcript",
        "baseline",
        "failed_at",
        "evidence",
        "retired",
        "copies",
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
            copies=_one_of(params.get("copies"), COPIES),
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
        shown = {"show": "Retired runs shown", "only": "Only retired runs"}
        found += [
            (label[value], (name,))
            for name, value, label in (("retired", self.retired, shown), ("copies", self.copies, COPIES))
            if value
        ]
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
        "copies": filters.shown_copies,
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
        "copies": filters.shown_copies,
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
        stages, nodes = run_tasks(tx, case_run_id, StageResult)
        job = tx.one(JOB_SQL, {"run": case_run_id})
        retired = tx.one(RETIRED_SQL, {"run": case_run_id})
    workflow = None
    if job is not None:
        status, attempts, max_attempts, last_error, owner, context, updated = job
        workflow = WorkflowJob(status, attempts, max_attempts, last_error, owner, trace_id(context), updated)
    return CaseRun(_row(found), events, stages, workflow, (retired[0], retired[1]) if retired else None, nodes)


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
    outcome: str  # what came of it, in words: "Nothing found" only when it was looked for


@dataclass(frozen=True)
class RetrievalView:
    node_id: str
    service: str
    status: str
    said: str  # what came back: a badge
    detail: str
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


# Why a record service has no answer (LDR-0060). Only the first two looked.
REASON_WORDS = {
    "NOTHING_FOUND": "Nothing found",
    "NOT_PROVEN": "No record found, but it may exist",
    "NOT_KEPT": "This source doesn't keep that",
    "NO_KEY": "No key to look it up by",
    "NO_THEME": "No data for this yet",
    "NO_CHECK": "No check for this yet",
    "NO_DATES": "The claim gives no date to search by",
    "NOT_APPROVED": "Not approved for this use",
    "NO_HISTORY": "The source keeps no history",
    "OUTSIDE_WINDOW": "Older than the data we have",
    "DATA_NOT_LOADED": "The data wasn't loaded",
    "TRUNCATED": "Too many records to read",
    "AMBIGUOUS": "Several records fit",
}
LOOKED = ("NOTHING_FOUND", "NOT_PROVEN")


def _facts_outcome(facts: Sequence[Mapping[str, Any]]) -> str:
    """A record service's facts for a point: a summary by its count, not by the events listed under it."""
    said = []
    for f in facts:
        if f.get("summary"):
            count = (f.get("value") or {}).get("value")
            said.append(f"{'at least ' if f.get('incomplete') else ''}{count} event{'' if count == 1 else 's'}")
    single = [f for f in facts if not (f.get("summary") or f.get("listed_in") or f.get("absent"))]
    if single:
        partial = " from part of the data" if any(f.get("incomplete") for f in single) else ""
        said.append(f"{len(single)} fact{'' if len(single) == 1 else 's'}{partial}")
    absent = sum(1 for f in facts if f.get("absent"))
    if absent:
        said.append("shown not to be recorded" if absent == len(facts) else f"{absent} shown not to be recorded")
    words = ", ".join(said)
    return words[:1].upper() + words[1:]


def _point_outcome(result: Mapping[str, Any], point_id: str, passages: int, reason: str) -> str:
    if passages:
        return f"{passages} passage{'' if passages == 1 else 's'}"
    if facts := [f for f in result.get("facts") or () if f.get("point_id") == point_id]:
        return _facts_outcome(facts)
    if point_id in (result.get("blocked_point_ids") or ()):
        return "Blocked by the gateway"
    if result.get("status") == "FAILED":
        return "Not searched"
    return REASON_WORDS.get(reason, "No answer")


def _said(status: str, reasons: Mapping[str, str], points: int, answered: int, error: str | None) -> tuple[str, str]:
    """What came back, as a badge of at most three words (the DLS Badge's limit) and its detail."""
    if status == "PARTIAL":
        return "Partly found", f"{answered} of {points} points" if points else ""
    if status == "FAILED":
        return "Failed", error or ""
    if status == "NOT_FOUND":  # it may not have been able to look (LDR-0060)
        unsearched = sum(1 for r in reasons.values() if r not in LOOKED)
        if unsearched:
            return "Couldn't look", "" if unsearched == points else f"for {unsearched} of {points} points"
        return ("Not proven", "no record found") if "NOT_PROVEN" in reasons.values() else ("Nothing found", "")
    return {"ANSWERED": ("Found", "something for every point"), "NOT_AVAILABLE": ("Not connected yet", "")}.get(
        status, (status, "")
    )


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
        reasons: dict[str, str] = {}
        answered: set[str] = set()
        if isinstance(result, Mapping):
            reasons = {u.get("point_id"): u.get("reason") for u in result.get("unanswered_reasons") or ()}
            by_point: dict[str, list[Mapping[str, Any]]] = {p: [] for p in result.get("unanswered_point_ids") or ()}
            for fact in result.get("facts") or ():
                by_point.setdefault(fact.get("point_id"), [])
            for passage in result.get("passages") or ():
                by_point.setdefault(passage.get("point_id"), []).append(passage)
            answered = set(by_point) - set(result.get("unanswered_point_ids") or ())
            for point_id, passages in sorted(by_point.items(), key=lambda kv: int(kv[0][1:])):
                shown = tuple(
                    PassageView(cited({**p, "url": None}), excerpt(p.get("text", "")), _web_address(p.get("url")))
                    for p in sorted(passages, key=lambda p: p.get("rank") or 0)
                )
                said_of = _point_outcome(result, point_id, len(shown), reasons.get(point_id, "NOTHING_FOUND"))
                views.append(PointEvidence(point_id, questions.get(point_id, ""), shown, said_of))
        if status != "NOT_AVAILABLE":
            asked += 1
        searched += len(views)
        with_hits = len(answered)
        found += with_hits
        error = result.get("error_code") if isinstance(result, Mapping) else None
        said, detail = _said(status or "", reasons, len(views), with_hits, error)
        if status == "NOT_FOUND" and not isinstance(result, Mapping):  # unread: it may not have looked
            said, detail = "Can't be shown", ""
        branches.setdefault(entry.get("claim_id"), []).append(
            RetrievalView(
                entry.get("node_id") or "",
                entry.get("service_id") or "",
                status or "",
                said,
                detail,
                tuple(views),
                entry.get("result_ref") or "",
                result.reason if isinstance(result, Withheld) else None,
            )
        )
    ordered = sorted(branches.items(), key=lambda kv: kv[0] is None)  # the case-level check last
    review = any(e.get("status") == "FAILED" or e.get("blocked_point_ids") for e in index["entries"])
    unread = sum(1 for _, retrievals in ordered for r in retrievals if r.problem)
    return EvidenceView(tuple((c, tuple(r)) for c, r in ordered), asked, found, searched, review, unread)


# --- C08 coverage (LDR-0062 step 7): each claim's readiness, and each question's outcome and quotes --------------

# Badges: 1 to 3 words, sentence case (the DLS Text Badge), with the status they show
OUTCOME_BADGE = {
    "ANSWERED": ("Answered", "success"),
    "PARTIAL": ("Partly answered", "information"),
    "NOT_FOUND": ("Not found", ""),  # the guidance was searched: none of it answers
    "UNAVAILABLE": ("Couldn't find out", "caution"),  # never "not found": nothing could look, or check
}
READINESS_BADGE = {
    "READY": ("Ready", "success"),
    "LIMITED": ("Limited", "caution"),
    "NOT_ASSESSED": ("Not assessed", ""),
}
COVERAGE_REASONS = REASON_WORDS | {
    "NOTHING_FOUND": "No section came back",
    "NOT_CONNECTED": "The source isn't connected yet",
    "FAILED": "The search failed",
    "BLOCKED": "Blocked by the gateway",
    "NOT_VERIFIED": "No quote could be found word for word",
    "NO_DUE_DATE": "No due date to judge it by",
    "NOT_DUE_YET": "Not due yet",
    "SEARCHED_LATER": "The records searched start after it was due",
}
REVIEW_WORDS = {
    "LIMITED": "an essential question is open",
    "NOT_ASSESSED": "a claim has no vertical",
    "RETRIEVAL_FAILED": "a search failed",
    "SEARCH_BLOCKED": "a search was blocked",
    "NOT_VERIFIED": "a quote couldn't be checked",
}


@dataclass(frozen=True)
class QuoteView:
    text: str
    cited: str  # where it is from, or "a section searched" when that section can't be shown
    url: str | None
    newer: bool  # the guidance was revised after the event began: it may have said otherwise then


@dataclass(frozen=True)
class PointCoverageView:
    point_id: str
    question: str
    essential: bool
    outcome: str  # the badge's words
    tone: str  # its status
    reason: str | None
    quotes: tuple[QuoteView, ...]
    applies_when: tuple[str, ...]
    missing: str | None
    searched_again: bool
    better_search: str | None  # what C08 would search for next; only while it wasn't searched again
    records: str | None = None  # the facts cited, counted as under C07, never their values
    searched_through: str | None = None  # an absence holds up to this day
    disagree: bool = False  # two sources can't both hold: C11 settles it
    second_search: str | None = None  # what the second search did, or why there wasn't one (LDR-0064 addendum)
    services: tuple[str, ...] = ()  # the sources first asked about it, in plan order
    open: bool = False


@dataclass(frozen=True)
class SourceGroupView:
    """The questions asked of one source, or of the same few sources together, under a claim."""

    label: str  # its services, "structured_data and documents.chc"
    points: tuple[PointCoverageView, ...]  # open first, then answered, each by id

    @property
    def open(self) -> int:
        """Its questions not fully answered, supporting ones too: shown as "not answered", never as "open", which
        the claim line keeps for its essential questions."""
        return sum(p.open for p in self.points)


@dataclass(frozen=True)
class ClaimCoverageView:
    claim_id: str | None
    readiness: str
    tone: str
    essential: int
    answered: int  # of the essential questions
    points: tuple[PointCoverageView, ...]  # its own; a question shared with it is shown under the claim that owns it
    groups: tuple[SourceGroupView, ...] = ()  # the same questions, by the sources asked (LDR-0064 addendum)


@dataclass(frozen=True)
class CoverageView:
    claims: tuple[ClaimCoverageView, ...]
    review: tuple[str, ...]  # why a person must look, in words
    searched_again: int  # questions C08 searched for again (LDR-0064)
    unread: int = 0  # claims whose result can't be shown
    essential: int = 0  # the case's essential questions, a shared one once
    answered: int = 0  # of those
    searches_again: bool = True  # False: the run's C08 version has no second search, said once for the section


def coverage_view(
    results: Mapping[str, Any],
    judged: Mapping[str, Any],
    evidence: Mapping[str, Any],
    index: Any,
    first: Mapping[str | None, Any] | None = None,
    version: str | None = None,
) -> CoverageView | None:
    """What the case page shows under C08; ``None`` without its report. ``judged``: the claims' coverage results
    by ref; ``evidence`` and ``index``: what the report was judged on, to say where each quote is from. ``first``:
    the first round's result of each claim a second search replaced, by claim id; ``version``: C08's, which says
    whether the run searches again at all."""
    report, verification = results.get("c08.coverage"), results.get("c05.verification")
    if not isinstance(report, Mapping) or not isinstance(report.get("claims"), list):
        return None
    points = (verification.get("points") or ()) if isinstance(verification, Mapping) else ()
    questions = {p.get("point_id"): p.get("question") or "" for p in points if isinstance(p, Mapping)}
    sections: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    facts: dict[tuple[Any, Any], Mapping[str, Any]] = {}
    for entry in (index.get("entries") or ()) if isinstance(index, Mapping) else ():
        result = evidence.get(entry.get("node_id"))
        if not isinstance(result, Mapping):
            continue
        for passage in result.get("passages") or ():
            sections.setdefault(_section_key(passage), passage)
        for fact in result.get("facts") or ():
            facts[entry.get("node_id"), fact.get("fact_id")] = fact
    try:
        again = version is None or searches_again(version)
    except ValueError:  # a version this code doesn't run: say nothing about why there was no second search
        again = True
    order: dict[str, int] = {}  # the services in the order the plan asked them
    for entry in (index.get("entries") or ()) if isinstance(index, Mapping) else ():
        order.setdefault(entry.get("service_id"), len(order))
    read: list[tuple[Mapping[str, Any], Mapping[str, Any] | None]] = []
    for claim in report["claims"]:
        result = judged.get(claim.get("result_ref")) if claim.get("result_ref") else None
        read.append((claim, result if isinstance(result, Mapping) else None))
    searched_ids = sorted(
        {
            c.get("point_id")
            for _, result in read
            for c in (result or {}).get("points") or ()
            if any(s.get("second_search") for s in c.get("sources") or ())
        },
        key=_point_number,
    )
    claims, unread, searched_count = [], 0, len(searched_ids)
    for claim, result in read:
        if claim.get("result_ref") and result is None:
            unread += 1
        earlier = (first or {}).get(claim.get("claim_id"))
        before = {
            c.get("point_id"): c
            for c in ((earlier if isinstance(earlier, Mapping) else result) or {}).get("points") or ()
        }
        views = []
        for c in sorted((result or {}).get("points") or (), key=lambda c: _point_number(c.get("point_id"))):
            words, tone = OUTCOME_BADGE.get(c.get("outcome"), (c.get("outcome") or "", ""))
            searched = any(s.get("second_search") for s in c.get("sources") or ())
            quotes = []
            for q in c.get("quotes") or ():
                where = sections.get(_section_key(q.get("section") or {}))
                quotes.append(
                    QuoteView(
                        (q.get("text") or "").strip(),
                        cited({**where, "url": None}) if where else "a section searched",
                        _web_address(where.get("url")) if where else None,
                        q.get("timing") == "NEWER_THAN_EVENT",
                    )
                )
            follow = (c.get("follow_up") or {}).get("query")
            cited_facts = [facts.get((f.get("node_id"), f.get("fact_id"))) for f in c.get("facts") or ()]
            records = _facts_outcome([f for f in cited_facts if f]) if any(cited_facts) else None
            if c.get("facts") and not all(cited_facts):
                records = f"{records}, and facts that can't be shown" if records else "Facts that can't be shown"
            views.append(
                PointCoverageView(
                    c.get("point_id") or "",
                    questions.get(c.get("point_id"), ""),
                    c.get("priority") == "CORE",
                    words,
                    tone,
                    COVERAGE_REASONS.get(c.get("reason"), c.get("reason")) if c.get("reason") else None,
                    tuple(quotes),
                    tuple(c.get("applies_when") or ()),
                    c.get("missing"),
                    searched,
                    follow if follow and not searched and c.get("outcome") != "ANSWERED" else None,
                    records,
                    c.get("searched_through"),
                    bool(c.get("sources_disagree")),
                    _second_search(c, before.get(c.get("point_id")), again, searched_ids),
                    tuple(
                        sorted(
                            dict.fromkeys(
                                s.get("service_id") or "" for s in c.get("sources") or () if not s.get("second_search")
                            ),
                            key=lambda v: (order.get(v, len(order)), v),
                        )
                    ),
                    c.get("outcome") != "ANSWERED",
                )
            )
        readiness, tone = READINESS_BADGE.get(claim.get("readiness"), (claim.get("readiness") or "", ""))
        core = claim.get("core_point_ids") or ()
        still_open = {o.get("point_id") for o in claim.get("open_points") or ()}
        claims.append(
            ClaimCoverageView(
                claim.get("claim_id"),
                readiness,
                tone,
                len(core),
                len(set(core) - still_open),
                tuple(views),
                _by_source(views, order),
            )
        )
    claims.sort(key=lambda c: c.claim_id is None)  # the case-level check last
    causes = dict.fromkeys(REVIEW_WORDS.get(f.get("cause"), f.get("cause")) for f in report.get("review") or ())
    # A question shared by claims is one question: counted once, and open if it is open for any of them
    core = {p for c in report["claims"] for p in c.get("core_point_ids") or ()}
    still_open = {o.get("point_id") for c in report["claims"] for o in c.get("open_points") or ()}
    return CoverageView(tuple(claims), tuple(causes), searched_count, unread, len(core), len(core - still_open), again)


def _point_number(point_id: Any) -> int:
    digits = str(point_id or "v0")[1:]
    return int(digits) if digits.isdigit() else 0


def _by_source(points: Sequence[PointCoverageView], order: Mapping[str, int]) -> tuple[SourceGroupView, ...]:
    """Single sources first, in plan order, then the questions asked of several together: each question once."""
    groups: dict[tuple[str, ...], list[PointCoverageView]] = {}
    for p in points:
        groups.setdefault(p.services, []).append(p)
    keys = sorted(groups, key=lambda k: (len(k) > 1, [order.get(v, len(order)) for v in k], k))
    return tuple(
        SourceGroupView(
            " and ".join(k) or "no source",
            tuple(sorted(groups[k], key=lambda p: (not p.open, _point_number(p.point_id)))),
        )
        for k in keys
    )


def _lower(words: str) -> str:
    return words[:1].lower() + words[1:]


def _second_search(
    final: Mapping[str, Any], before: Mapping[str, Any] | None, again: bool, searched: Sequence[str]
) -> str | None:
    """What the second search did for a question, or why it had none (LDR-0064 addendum). None: a question the
    first round answered, which needed none."""
    tried = [s for s in final.get("sources") or () if s.get("second_search")]
    before = before or final
    was = before.get("outcome")
    if tried:
        query = ((before.get("follow_up") or {}) if before is not final else {}).get("query")
        said = f"Searched again with “{query}”." if query else "Searched again."
        if all(s.get("reason") in ("FAILED", "BLOCKED") for s in tried):
            return f"{said} The search failed, so the first outcome stands."
        now = final.get("outcome")
        if before is final or was not in OUTCOME_BADGE or now not in OUTCOME_BADGE:
            return said  # the first round can't be read: no outcome before is named
        if now != was:
            return f"{said} {OUTCOME_BADGE[was][0]} → {_lower(OUTCOME_BADGE[now][0])}."
        return f"{said} Still {_lower(OUTCOME_BADGE[now][0])}: nothing better came back."
    if was == "ANSWERED":
        return None
    if not again:
        return None  # said once, for the whole section
    if was == "UNAVAILABLE":
        return "Not searched again: the first search couldn't look."
    if before.get("priority") != "CORE":
        return "Not searched again: only essential questions are."
    if not all(str(s.get("service_id") or "").startswith(DOCUMENT_SERVICES) for s in before.get("sources") or ()):
        return "Not searched again: it needs records, which a new document search can't add."
    if not (before.get("follow_up") or {}).get("query"):
        return "Not searched again: C08 suggested no better search."
    try:
        due = qualifies(PointCoverage.model_validate(before))
    except ValueError:
        due = False
    if due and len(searched) >= SECOND_SEARCHES_PER_CASE:
        named = ", ".join(searched[:-1]) + f" and {searched[-1]}" if len(searched) > 1 else searched[0]
        return f"Not searched again: the case's {len(searched)} second searches went to {named}."
    return "Not searched again."  # an open question always says, even when the reason can't be told


def _section_key(passage: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(passage.get(k) for k in ("service_id", "source_sha256", "section_index", "part"))


def _web_address(url: Any) -> str | None:
    """Only a web address becomes a link: it comes from a file, not from us."""
    return url if isinstance(url, str) and url.startswith(("https://", "http://")) else None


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
    from cfr_v2.stores.opening import ProcedureStoreError, snapshot_store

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
    "PlanBranch",
    "PlanView",
    "Release",
    "blockers",
    "list_cases",
    "logs_url",
    "plan_view",
    "read_case",
    "read_releases",
    "steps",
    "trace_url",
]
