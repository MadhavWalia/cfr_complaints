"""The controller (ADR-01; flow.md §4.6): checks a proposed plan, and adds missing mandatory stages.

Deterministic. Issues make a plan invalid; warnings don't. The checks run on any proposal, so
they hold for a planner other than the template (LDR-0003) and are tested on plans built by hand.
Missing mandatory stages (coverage and critique per branch, reconciliation and the publication
check per case) are injected and listed, not counted as issues.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from cfr_v2.contracts import (
    RESERVED_CAPABILITIES,
    RESERVED_VERSION,
    ClaimVerificationOutcome,
    EvidenceServiceRegistry,
    ExecutionPlan,
    PlanIssue,
    PlanValidationReport,
    PointPriority,
    TaskEdge,
    TaskKind,
    TaskNode,
    ValidationIssue,
    VerificationSet,
)

from .template import branch_key, stage_node


@dataclass(frozen=True)
class Budget:
    """Warning limits per case (OQ-08). None: no limit, as until C07 runs real retrievals."""

    runnable_retrievals: int | None = None
    model_calls: int | None = None


def _issue(code: PlanIssue, message: str, node_id: str | None = None) -> ValidationIssue:
    return ValidationIssue(code=code.value, message=message, node_id=node_id)


def inject_mandatory(
    plan: ExecutionPlan, capabilities: Mapping[str, str] | None = None
) -> tuple[ExecutionPlan, tuple[str, ...]]:
    """Adds a claim branch's missing coverage or critique, the case-level branch's missing conduct
    check (LDR-0052 §6), and the case's missing reconciliation or publication check, wired where the
    template would put them. ``capabilities``: the release's versions for C08 to C13, which they are given."""
    nodes = list(plan.nodes)
    edges = list(plan.edges)
    injected: list[str] = []
    taken = {n.node_id for n in nodes}

    def add(node: TaskNode) -> None:
        nodes.append(node)
        taken.add(node.node_id)
        injected.append(node.node_id)

    def free(node_id: str) -> str:
        found, n = node_id, 2
        while found in taken:
            found, n = f"{node_id}.{n}", n + 1
        return found

    branches: dict[str, tuple[str | None, str | None]] = {}
    for n in plan.nodes:
        if n.kind in BRANCH_KINDS:
            branches.setdefault(branch_key(n.claim_id), (n.claim_id, n.vertical_id))

    def of(kind: TaskKind, key: str) -> list[str]:
        return [n.node_id for n in nodes if n.kind is kind and branch_key(n.claim_id) == key]

    for key, (claim_id, vertical_id) in branches.items():
        if claim_id is None:
            if not of(TaskKind.CASE_CONDUCT, key):
                node_id = free(f"conduct.{key}")
                add(stage_node(TaskKind.CASE_CONDUCT, node_id, injected=True, capabilities=capabilities))
                before = of(TaskKind.COVERAGE, key) or of(TaskKind.RETRIEVAL, key)  # plan-3 judges the evidence first
                edges += [TaskEdge(upstream=b, downstream=node_id) for b in before]
                edges += [TaskEdge(upstream=node_id, downstream=r) for r in of_kind(nodes, TaskKind.RECONCILIATION)]
            continue
        if not of(TaskKind.COVERAGE, key):
            node_id = free(f"coverage.{key}")
            add(
                stage_node(
                    TaskKind.COVERAGE,
                    node_id,
                    claim_id=claim_id,
                    vertical_id=vertical_id,
                    injected=True,
                    capabilities=capabilities,
                )
            )
            edges += [TaskEdge(upstream=r, downstream=node_id) for r in of(TaskKind.RETRIEVAL, key)]
            edges += [TaskEdge(upstream=node_id, downstream=a) for a in of(TaskKind.ASSESSMENT, key)]
        if not of(TaskKind.CRITIQUE, key):
            node_id = free(f"critique.{key}")
            add(
                stage_node(
                    TaskKind.CRITIQUE,
                    node_id,
                    claim_id=claim_id,
                    vertical_id=vertical_id,
                    injected=True,
                    capabilities=capabilities,
                )
            )
            before = of(TaskKind.ASSESSMENT, key) or of(TaskKind.COVERAGE, key)
            edges += [TaskEdge(upstream=b, downstream=node_id) for b in before]
            edges += [TaskEdge(upstream=node_id, downstream=r) for r in of_kind(nodes, TaskKind.RECONCILIATION)]
    if not of_kind(nodes, TaskKind.RECONCILIATION):
        node_id = free("reconcile")
        add(stage_node(TaskKind.RECONCILIATION, node_id, injected=True, capabilities=capabilities))
        ends = of_kind(nodes, TaskKind.CRITIQUE) + of_kind(nodes, TaskKind.CASE_CONDUCT)
        edges += [TaskEdge(upstream=c, downstream=node_id) for c in ends]
        edges += [TaskEdge(upstream=node_id, downstream=a) for a in of_kind(nodes, TaskKind.AGGREGATION)]
    if not of_kind(nodes, TaskKind.PUBLICATION_CHECK):
        node_id = free("publication_check")
        add(stage_node(TaskKind.PUBLICATION_CHECK, node_id, injected=True, capabilities=capabilities))
        before = of_kind(nodes, TaskKind.AGGREGATION) or of_kind(nodes, TaskKind.RECONCILIATION)
        edges += [TaskEdge(upstream=b, downstream=node_id) for b in before]
    if not injected:
        return plan, ()
    unique = list(dict.fromkeys((e.upstream, e.downstream) for e in edges))
    body = plan.model_dump(mode="json")
    body["nodes"] = [n.model_dump(mode="json") for n in nodes]
    body["edges"] = [{"upstream": u, "downstream": d} for u, d in unique]
    return ExecutionPlan.model_validate(body), tuple(injected)


# The nodes that make up a branch: a claim's retrieve, coverage, assess and critique; the case's
# retrieve and conduct check.
BRANCH_KINDS = (
    TaskKind.RETRIEVAL,
    TaskKind.COVERAGE,
    TaskKind.ASSESSMENT,
    TaskKind.CRITIQUE,
    TaskKind.CASE_CONDUCT,
)


def of_kind(nodes: list[TaskNode], kind: TaskKind) -> list[str]:
    return [n.node_id for n in nodes if n.kind is kind]


def validate(  # noqa: C901
    plan: ExecutionPlan,
    *,
    claim_set_hash: str,
    routing_ref: str,
    verification: VerificationSet,
    registry: EvidenceServiceRegistry,
    capabilities: Mapping[str, str] | None = None,
    budget: Budget | None = None,
    model_calls: int = 0,
) -> tuple[ExecutionPlan, PlanValidationReport]:
    """The plan with any mandatory stage injected, and the report. ``capabilities``: the real
    versions a release pins for C08–C13 once built (``reserved`` until then)."""
    issues: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    # 1-2: the inputs are current.
    for name, found in (("plan", plan.claim_set_hash), ("verification", verification.claim_set_hash)):
        if found != claim_set_hash:
            issues.append(_issue(PlanIssue.STALE_CLAIM_SET, f"the {name} is for another claim set"))
    for name, found in (("plan", plan.routing_ref), ("verification", verification.routing_ref)):
        if found != routing_ref:
            issues.append(_issue(PlanIssue.STALE_ROUTING, f"the {name} is for another routing result"))
    if plan.evidence_services_version != registry.version:
        issues.append(_issue(PlanIssue.UNKNOWN_CAPABILITY, "the plan names another services registry version"))
    if verification.evidence_services_version != registry.version:  # LDR-0052 §6: refused, not warned
        issues.append(
            _issue(
                PlanIssue.SERVICES_VERSION_MISMATCH,
                f"the verification used {verification.evidence_services_version}, the plan {registry.version}",
            )
        )

    # 9: mandatory stages, before the checks that read the nodes.
    plan, injected = inject_mandatory(plan, capabilities)

    # 3: acyclic (the contract refuses a cyclic plan, so this only guards a future change).
    if plan.topological_order() is None:
        issues.append(_issue(PlanIssue.CYCLE, "the plan has a cycle"))

    # 4: every capability is known.
    pinned = capabilities or {}
    for n in plan.nodes:
        if n.kind is TaskKind.RETRIEVAL:
            service = registry.get(n.capability_id)
            if service is None or service.version != n.capability_version:
                issues.append(_issue(PlanIssue.UNKNOWN_CAPABILITY, "not a service of the pinned registry", n.node_id))
        else:
            expected = RESERVED_CAPABILITIES[n.kind]
            version = pinned.get(expected, RESERVED_VERSION)
            if n.capability_id != expected or n.capability_version != version:
                issues.append(_issue(PlanIssue.UNKNOWN_CAPABILITY, f"expected {expected}@{version}", n.node_id))

    # 5: no claim without a vertical is planned.
    verified = {c.claim_id for c in verification.claims if c.outcome is ClaimVerificationOutcome.VERIFIED}
    for n in plan.nodes:
        if n.claim_id is not None and n.claim_id not in verified:
            issues.append(_issue(PlanIssue.UNROUTED_CLAIM_PLANNED, f"{n.claim_id} is not VERIFIED", n.node_id))

    # 6-7: points and retrievals match.
    points = {p.point_id: p for p in verification.points}
    served: set[str] = set()
    for n in plan.nodes:
        if n.kind is not TaskKind.RETRIEVAL:
            continue
        known = [p for p in n.point_ids if p in points and n.capability_id in points[p].services]
        if not known or len(known) != len(n.point_ids):
            issues.append(
                _issue(PlanIssue.TASK_WITHOUT_POINT, "serves a point that doesn't name it, or none", n.node_id)
            )
        served.update(known)
    for point_id in points:
        if point_id not in served:
            issues.append(_issue(PlanIssue.POINT_WITHOUT_TASK, f"{point_id} has no retrieval"))
    # A shared point (LDR-0052) is retrieved once: each other claim's coverage must be wired to it.
    edges = {(e.upstream, e.downstream) for e in plan.edges}
    for p in verification.points:
        serving = [n.node_id for n in plan.nodes if n.kind is TaskKind.RETRIEVAL and p.point_id in n.point_ids]
        for other in p.shared_with:
            coverage = [n.node_id for n in plan.nodes if n.kind is TaskKind.COVERAGE and n.claim_id == other]
            if not any((r, c) in edges for r in serving for c in coverage):
                issues.append(
                    _issue(
                        PlanIssue.SHARED_POINT_UNWIRED,
                        f"{p.point_id} reaches no coverage of {other}",
                        coverage[0] if coverage else None,
                    )
                )

    # 8: runnable follows the pinned registry.
    for n in plan.nodes:
        if n.kind is TaskKind.RETRIEVAL and n.runnable != registry.available(n.capability_id):
            issues.append(_issue(PlanIssue.RUNNABLE_MISMATCH, "runnable doesn't match the registry", n.node_id))

    # LDR-0052 §6: points no runnable service can answer, per branch; a warning, not an issue.
    for claim_id in [c.claim_id for c in verification.claims if c.vertical_id] + [None]:
        points = verification.points_for(claim_id)
        dead = [p for p in points if not any(registry.available(s) for s in p.services)]
        if not dead:
            continue
        key = branch_key(claim_id)
        node = f"coverage.{key}" if claim_id else f"conduct.{key}"
        warnings.append(
            _issue(
                PlanIssue.UNANSWERABLE_POINTS,
                f"{key}: no connected service can answer {len(dead)} of {len(points)} points",
                node,
            )
        )
        core = [p.point_id for p in dead if p.priority is PointPriority.CORE]
        if core:
            warnings.append(
                _issue(PlanIssue.CORE_UNANSWERABLE, f"{key}: CORE points among them: {', '.join(core)}", node)
            )

    # 10: budget, a warning only (OQ-08).
    if budget is not None:
        if budget.runnable_retrievals is not None and plan.runnable_retrievals > budget.runnable_retrievals:
            warnings.append(
                _issue(
                    PlanIssue.OVER_BUDGET,
                    f"{plan.runnable_retrievals} runnable retrievals, limit {budget.runnable_retrievals}",
                )
            )
        if budget.model_calls is not None and model_calls > budget.model_calls:
            warnings.append(_issue(PlanIssue.OVER_BUDGET, f"{model_calls} model calls, limit {budget.model_calls}"))

    report = PlanValidationReport(
        run_id=plan.run_id,
        revision=plan.revision,
        valid=not issues,
        issues=tuple(issues),
        warnings=tuple(warnings),
        injected_node_ids=injected,
    )
    return plan, report
