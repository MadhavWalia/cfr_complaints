"""C05 output: validated, revisioned task DAG (ADR-01).

The C05 additions (scope, points, requests, runnable) are in lld/components/c05-planner/contracts.md §5.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from ._base import SHA256_PATTERN, Contract
from .artifacts import ArtifactRef
from .evidence import EvidenceRequest
from .verification import VerificationScope


class TaskKind(StrEnum):
    RETRIEVAL = "RETRIEVAL"
    COVERAGE = "COVERAGE"
    ASSESSMENT = "ASSESSMENT"
    CRITIQUE = "CRITIQUE"
    RECONCILIATION = "RECONCILIATION"
    AGGREGATION = "AGGREGATION"
    PUBLICATION_CHECK = "PUBLICATION_CHECK"
    CASE_CONDUCT = "CASE_CONDUCT"  # the case-level branch's one check, in place of coverage to critique (LDR-0052 §6)


MANDATORY_TASK_KINDS: frozenset[TaskKind] = frozenset(
    {TaskKind.COVERAGE, TaskKind.CRITIQUE, TaskKind.RECONCILIATION, TaskKind.PUBLICATION_CHECK}
)

# Stages C08–C13 don't exist yet: their nodes name these ids at version ``reserved``. A stage's
# real version replaces ``reserved`` in a new release once it is built.
RESERVED_VERSION = "reserved"
RESERVED_CAPABILITIES: dict[TaskKind, str] = {
    TaskKind.COVERAGE: "c08.coverage",
    TaskKind.ASSESSMENT: "c09.assessment",
    TaskKind.CRITIQUE: "c10.critique",
    TaskKind.RECONCILIATION: "c11.reconciliation",
    TaskKind.AGGREGATION: "c12.aggregation",
    TaskKind.PUBLICATION_CHECK: "c13.publication_check",
    TaskKind.CASE_CONDUCT: "c09.case_conduct",
}


class TaskNode(Contract):
    node_id: str = Field(min_length=1)
    kind: TaskKind
    capability_id: str = Field(min_length=1)
    capability_version: str = Field(min_length=1)
    claim_id: str | None = None
    vertical_id: str | None = None
    injected_by_controller: bool = False
    scope: VerificationScope = VerificationScope.CLAIM
    point_ids: tuple[str, ...] = ()  # the verification points this task serves
    request: EvidenceRequest | None = None  # RETRIEVAL only: exactly what the service will get
    runnable: bool = True  # False: its service is NOT_AVAILABLE; kept in the plan, never run

    @model_validator(mode="after")
    def _consistent(self) -> TaskNode:
        if self.scope is VerificationScope.CASE and (self.claim_id or self.vertical_id):
            raise ValueError("a case-level task names no claim or vertical")
        if self.kind is not TaskKind.RETRIEVAL and (self.request is not None or not self.runnable):
            raise ValueError("only a RETRIEVAL task carries a request or can be not runnable")
        if self.request is not None:
            r = self.request
            if (r.service_id, r.scope, r.claim_id) != (self.capability_id, self.scope, self.claim_id):
                raise ValueError("the request's service, scope and claim are the task's")
            if r.point_ids != self.point_ids:
                raise ValueError("the task serves exactly its request's points")
        return self


class TaskEdge(Contract):
    upstream: str = Field(min_length=1)
    downstream: str = Field(min_length=1)

    @model_validator(mode="after")
    def _no_self_loop(self) -> TaskEdge:
        if self.upstream == self.downstream:
            raise ValueError("self-loop edge")
        return self


class PlannerSource(StrEnum):
    TEMPLATE = "TEMPLATE"
    DSPY = "DSPY"


class ExecutionPlan(Contract):
    """Structural validity only; authorization and budget checks belong to the controller."""

    run_id: str
    revision: int = Field(ge=0)
    claim_set_hash: str = Field(pattern=SHA256_PATTERN)
    planner: PlannerSource
    nodes: tuple[TaskNode, ...] = Field(min_length=1)
    edges: tuple[TaskEdge, ...] = ()
    verification_ref: ArtifactRef  # the VerificationSet it was planned from
    routing_ref: ArtifactRef
    evidence_services_version: str = Field(min_length=1)
    runnable_retrievals: int = Field(ge=0)  # RETRIEVAL tasks that can run now; shown in the console

    @model_validator(mode="after")
    def _well_formed_dag(self) -> ExecutionPlan:
        ids = [n.node_id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("node ids must be unique")
        known = set(ids)
        for e in self.edges:
            if e.upstream not in known or e.downstream not in known:
                raise ValueError(f"edge references unknown node: {e.upstream}->{e.downstream}")
        if self.topological_order() is None:
            raise ValueError("plan contains a cycle")
        runnable = sum(1 for n in self.nodes if n.kind is TaskKind.RETRIEVAL and n.runnable)
        if self.runnable_retrievals != runnable:
            raise ValueError(f"runnable_retrievals is {self.runnable_retrievals}, the plan has {runnable}")
        return self

    def topological_order(self) -> list[str] | None:
        """Deterministic Kahn ordering (ties broken by node id); ``None`` if cyclic."""
        indegree = {n.node_id: 0 for n in self.nodes}
        children: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            indegree[e.downstream] += 1
            children[e.upstream].append(e.downstream)
        ready = sorted(n for n, d in indegree.items() if d == 0)
        order: list[str] = []
        while ready:
            node = ready.pop(0)
            order.append(node)
            for child in children[node]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
            ready.sort()
        return order if len(order) == len(self.nodes) else None


class PlanRevisionTrigger(StrEnum):
    INITIAL = "INITIAL"
    CLAIM_SET_REVISED = "CLAIM_SET_REVISED"
    MORE_EVIDENCE_REQUESTED = "MORE_EVIDENCE_REQUESTED"
    RECONCILIATION_REASSESSMENT = "RECONCILIATION_REASSESSMENT"


class PlanRevision(Contract):
    run_id: str
    revision: int = Field(ge=0)
    previous_revision: int | None = Field(default=None, ge=0)
    trigger: PlanRevisionTrigger
    added_node_ids: tuple[str, ...] = ()
    cancelled_node_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _lineage(self) -> PlanRevision:
        if (self.trigger is PlanRevisionTrigger.INITIAL) != (self.previous_revision is None):
            raise ValueError("only the INITIAL revision has no predecessor")
        if self.previous_revision is not None and self.previous_revision >= self.revision:
            raise ValueError("revisions must increase")
        return self


class PlanIssue(StrEnum):
    """The controller's checks (contracts.md §6). All deterministic."""

    STALE_CLAIM_SET = "STALE_CLAIM_SET"
    STALE_ROUTING = "STALE_ROUTING"
    CYCLE = "CYCLE"
    UNKNOWN_CAPABILITY = "UNKNOWN_CAPABILITY"
    UNROUTED_CLAIM_PLANNED = "UNROUTED_CLAIM_PLANNED"
    POINT_WITHOUT_TASK = "POINT_WITHOUT_TASK"
    TASK_WITHOUT_POINT = "TASK_WITHOUT_POINT"
    RUNNABLE_MISMATCH = "RUNNABLE_MISMATCH"
    MANDATORY_MISSING = "MANDATORY_MISSING"  # injected by the controller, not invalid
    OVER_BUDGET = "OVER_BUDGET"  # a warning until real runs set the limits (OQ-08)
    # LDR-0052 §6
    SERVICES_VERSION_MISMATCH = "SERVICES_VERSION_MISMATCH"  # verification and plan pin other services: invalid
    UNANSWERABLE_POINTS = "UNANSWERABLE_POINTS"  # a warning: points no runnable service can answer
    CORE_UNANSWERABLE = "CORE_UNANSWERABLE"  # a warning: a CORE point among them
    SHARED_POINT_UNWIRED = "SHARED_POINT_UNWIRED"  # a shared point's retrieval doesn't reach another claim's coverage


class ValidationIssue(Contract):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    node_id: str | None = None


class PlanValidationReport(Contract):
    run_id: str
    revision: int = Field(ge=0)
    valid: bool
    issues: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()  # never make a plan invalid (e.g. OVER_BUDGET)
    injected_node_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _valid_has_no_issues(self) -> PlanValidationReport:
        if self.valid and self.issues:
            raise ValueError("a valid report carries no issues")
        if not self.valid and not self.issues:
            raise ValueError("an invalid report must explain why")
        return self


class RevisedPlan(Contract):
    """A plan revised after C05, by C08's second search (LDR-0064): the plan at its new revision, and what
    the revision added. It holds every task of the plan before it, which keeps its results."""

    plan: ExecutionPlan
    revision: PlanRevision

    @model_validator(mode="after")
    def _one_revision(self) -> RevisedPlan:
        if self.revision.trigger is PlanRevisionTrigger.INITIAL:
            raise ValueError("the first plan is C05's PlanningResult")
        if (self.plan.run_id, self.plan.revision) != (self.revision.run_id, self.revision.revision):
            raise ValueError("the plan and its revision must be the same run and revision")
        ids = {n.node_id for n in self.plan.nodes}
        if not self.revision.added_node_ids or not set(self.revision.added_node_ids) <= ids:
            raise ValueError("a revision adds tasks, and they are in its plan")
        if set(self.revision.cancelled_node_ids) & ids:
            raise ValueError("a cancelled task isn't in the plan")
        return self


class PlanningResult(Contract):
    """``c05.planning``'s one artifact (the runtime stores one per stage): a valid plan, its revision
    and the controller's report. An invalid plan is never stored: the stage fails instead."""

    plan: ExecutionPlan
    revision: PlanRevision
    report: PlanValidationReport

    @model_validator(mode="after")
    def _one_plan(self) -> PlanningResult:
        if not self.report.valid:
            raise ValueError("only a valid plan is stored")
        runs = {self.plan.run_id, self.revision.run_id, self.report.run_id}
        revisions = {self.plan.revision, self.revision.revision, self.report.revision}
        if len(runs) != 1 or len(revisions) != 1:
            raise ValueError("the plan, its revision and its report must be the same run and revision")
        return self
