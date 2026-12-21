"""The template planner (LDR-0003; flow.md §4.2–4.5): verification's points, turned into a task graph.

No model and no judgement: each VERIFIED claim gets a branch (one retrieval per service its points
name, then coverage, assessment and critique), the case-level check gets one when it has points,
and the case ends with reconciliation, aggregation and the publication check. A retrieval for a
service the pinned registry marks NOT_AVAILABLE is planned with ``runnable=False``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from cfr_v2.contracts import (
    RESERVED_CAPABILITIES,
    RESERVED_VERSION,
    ClaimSetRevision,
    ClaimVerificationOutcome,
    EvidenceRequest,
    EvidenceServiceRegistry,
    ExecutionPlan,
    GroundedClaim,
    PlannerSource,
    RequestPoint,
    ServiceKind,
    TaskEdge,
    TaskKind,
    TaskNode,
    VerificationPoint,
    VerificationScope,
    VerificationSet,
    request_id_for,
)

PLAN_PROGRAM_ID = "c05.planning"
PLAN_VERSION = "plan-3"  # bump on any change to the template's branches, requests, nodes or edges
CASE = "case"  # the case-level branch's key in node ids
DEFAULT_LOOKBACK_MONTHS = 6  # Historical Calls (LDR-0047 decision 2); a setting


def branch_key(claim_id: str | None) -> str:
    return claim_id or CASE


def stage_node(
    kind: TaskKind,
    node_id: str,
    *,
    claim_id: str | None = None,
    vertical_id: str | None = None,
    injected: bool = False,
    capabilities: Mapping[str, str] | None = None,
) -> TaskNode:
    """A C08-C13 task, at the version the release lists for it, else ``reserved``: one that won't run yet."""
    capability = RESERVED_CAPABILITIES[kind]
    return TaskNode(
        node_id=node_id,
        kind=kind,
        capability_id=capability,
        capability_version=(capabilities or {}).get(capability, RESERVED_VERSION),
        claim_id=claim_id,
        vertical_id=vertical_id,
        scope=VerificationScope.CLAIM if claim_id else VerificationScope.CASE,
        injected_by_controller=injected,
    )


def requests_for(
    points: Sequence[VerificationPoint],
    claim: GroundedClaim | None,
    claim_set: ClaimSetRevision,
    registry: EvidenceServiceRegistry,
    *,
    lookback_months: int,
) -> list[EvidenceRequest]:
    """One request per service the points name, in the order the services first appear (flow.md §4.3)."""
    by_service: dict[str, list[VerificationPoint]] = {}
    for p in points:
        for s in p.services:
            by_service.setdefault(s, []).append(p)
    scope = VerificationScope.CLAIM if claim else VerificationScope.CASE
    claim_id = claim.claim_id if claim else None
    requests = []
    for service_id, served in by_service.items():
        service = registry.get(service_id)
        context = {}
        if claim is not None:
            context = {
                "statement": claim.statement,
                "event_window_start": claim.event_window_start,
                "event_window_end": claim.event_window_end,
                "time_quality": claim.time_quality,
                "account_refs": claim.account_refs,
            }
        historical = service is not None and service.kind is ServiceKind.HISTORICAL_CALLS
        requests.append(
            EvidenceRequest(
                request_id=request_id_for(scope, claim_id, service_id),
                service_id=service_id,
                scope=scope,
                claim_id=claim_id,
                points=tuple(
                    RequestPoint(
                        point_id=p.point_id,
                        question=p.question,
                        proposition=p.proposition,
                        search=p.search,
                        check_kind=p.check_kind,
                        answer_kind=p.answer_kind,
                        expected_evidence=p.expected_evidence,
                    )
                    for p in served
                ),
                case_received_date=claim_set.case_received_date,
                lookback_months=lookback_months if historical else None,
                **context,
            )
        )
    return requests


def template_plan(
    claim_set: ClaimSetRevision,
    verification: VerificationSet,
    verification_ref: str,
    registry: EvidenceServiceRegistry,
    *,
    run_id: str,
    lookback_months: int = DEFAULT_LOOKBACK_MONTHS,
    capabilities: Mapping[str, str] | None = None,
) -> ExecutionPlan:
    """``capabilities``: the versions the run's release lists for C08 to C13."""

    def stage(kind: TaskKind, node_id: str, **kw) -> TaskNode:
        return stage_node(kind, node_id, capabilities=capabilities, **kw)

    nodes: list[TaskNode] = []
    edges: list[TaskEdge] = []
    critiques: list[str] = []
    branches: list[tuple[GroundedClaim | None, str | None]] = []
    for c in verification.claims:
        if c.outcome is ClaimVerificationOutcome.VERIFIED:
            claim = claim_set.claim(c.claim_id)
            if claim is None:
                raise ValueError(f"verification names {c.claim_id}, which the claim set doesn't have")
            branches.append((claim, c.vertical_id))
    if verification.points_for(None):
        branches.append((None, None))
    for claim, vertical_id in branches:
        claim_id = claim.claim_id if claim else None
        key = branch_key(claim_id)
        retrievals = []
        # A shared point (LDR-0052) is retrieved once, in its own claim's request; the other claims'
        # coverage reads that result (the edges below).
        owned = tuple(p for p in verification.points if p.claim_id == claim_id)
        for request in requests_for(owned, claim, claim_set, registry, lookback_months=lookback_months):
            service = registry.get(request.service_id)
            node = TaskNode(
                node_id=f"retrieve.{key}.{request.service_id}",
                kind=TaskKind.RETRIEVAL,
                capability_id=request.service_id,
                capability_version=service.version if service else "unknown",
                claim_id=claim_id,
                vertical_id=vertical_id,
                scope=request.scope,
                point_ids=request.point_ids,
                request=request,
                runnable=registry.available(request.service_id),
            )
            nodes.append(node)
            retrievals.append(node.node_id)
        coverage = f"coverage.{key}"
        if claim_id is None:  # the case-level branch: coverage, then one conduct check (LDR-0052 §6, LDR-0062)
            conduct = f"conduct.{key}"
            nodes += [stage(TaskKind.COVERAGE, coverage), stage(TaskKind.CASE_CONDUCT, conduct)]
            edges += [TaskEdge(upstream=r, downstream=coverage) for r in retrievals]
            edges.append(TaskEdge(upstream=coverage, downstream=conduct))
            critiques.append(conduct)
            continue
        assess, critique = f"assess.{key}", f"critique.{key}"
        nodes += [
            stage(TaskKind.COVERAGE, coverage, claim_id=claim_id, vertical_id=vertical_id),
            stage(TaskKind.ASSESSMENT, assess, claim_id=claim_id, vertical_id=vertical_id),
            stage(TaskKind.CRITIQUE, critique, claim_id=claim_id, vertical_id=vertical_id),
        ]
        edges += [TaskEdge(upstream=r, downstream=coverage) for r in retrievals]
        edges += [TaskEdge(upstream=coverage, downstream=assess), TaskEdge(upstream=assess, downstream=critique)]
        critiques.append(critique)
    for p in verification.points:
        for other in p.shared_with:
            for service_id in p.services:
                edge = TaskEdge(
                    upstream=f"retrieve.{branch_key(p.claim_id)}.{service_id}", downstream=f"coverage.{other}"
                )
                if edge not in edges:
                    edges.append(edge)
    nodes += [
        stage(TaskKind.RECONCILIATION, "reconcile"),
        stage(TaskKind.AGGREGATION, "aggregate"),
        stage(TaskKind.PUBLICATION_CHECK, "publication_check"),
    ]
    edges += [TaskEdge(upstream=c, downstream="reconcile") for c in critiques]
    edges += [
        TaskEdge(upstream="reconcile", downstream="aggregate"),
        TaskEdge(upstream="aggregate", downstream="publication_check"),
    ]
    return ExecutionPlan(
        run_id=run_id,
        revision=0,
        claim_set_hash=claim_set.claim_set_hash,
        planner=PlannerSource.TEMPLATE,
        nodes=tuple(nodes),
        edges=tuple(edges),
        verification_ref=verification_ref,
        routing_ref=verification.routing_ref,
        evidence_services_version=registry.version,
        runnable_retrievals=sum(1 for n in nodes if n.kind is TaskKind.RETRIEVAL and n.runnable),
    )
