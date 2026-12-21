"""The ``c05.planning`` stage handler (planning-stage.md; flow.md §4).

Reads the claim set (``c02.pass2``), the routing result's ref (``c04.routing``) and the verification
set (``c05.verification``) from the upstream refs, and the evidence services registry the run's
pinned release names. Builds the template plan, runs the controller, and returns one
``PlanningResult``. An invalid plan fails the stage at once (``PermanentStageError``): the template
planner only makes one through a bug or stale input, so a retry can't help. Only the issue codes are
logged.
"""

from __future__ import annotations

import os
import threading
from collections import Counter
from collections.abc import Callable, Mapping

from cfr_v2.artifacts import ArtifactStore
from cfr_v2.contracts import (
    RESERVED_CAPABILITIES,
    AuthorizationContext,
    ClaimSetRevision,
    Classification,
    EvidenceServiceRegistry,
    PlanningResult,
    PlanRevision,
    PlanRevisionTrigger,
    ReleaseManifest,
    TaskKind,
    VerificationSet,
    canonical_json,
)
from cfr_v2.runtime.stages import PermanentStageError, StageHandler, StageInput, StageOutput, upstream_position
from cfr_v2.telemetry import get_logger, set_attributes, span

from .controller import Budget, validate
from .template import DEFAULT_LOOKBACK_MONTHS, PLAN_PROGRAM_ID, PLAN_VERSION, template_plan

logger = get_logger(__name__)

STAGE_ID = "c05.planning"
LOOKBACK_ENV = "CFR_HISTORICAL_CALLS_LOOKBACK_MONTHS"
_READER = AuthorizationContext(principal=STAGE_ID, purpose="claim set, verification")


class PlanningSetupError(RuntimeError):
    """The run's release can't plan: no services registry pinned. Names refs only."""


def lookback_months(env: Mapping[str, str] = os.environ) -> int:
    value = int(env.get(LOOKBACK_ENV, DEFAULT_LOOKBACK_MONTHS))
    if value < 1:
        raise ValueError(f"{LOOKBACK_ENV} must be 1 or more")
    return value


ServiceResources = Callable[[str | None], EvidenceServiceRegistry]  # manifest ref -> its services registry


class PinnedServices:
    """The services registry a run's pinned manifest names, cached per version."""

    def __init__(self, manifests: Callable[[str], ReleaseManifest], load: Callable[[str], EvidenceServiceRegistry]):
        self.manifests, self.load = manifests, load
        self._cache: dict[str, EvidenceServiceRegistry] = {}
        self._lock = threading.Lock()

    def capabilities(self, manifest_ref: str | None) -> dict[str, str]:
        """The versions the run's release lists for C08 to C13: their tasks will run at those."""
        if manifest_ref is None:
            return {}
        built = set(RESERVED_CAPABILITIES.values())
        return {p.program_id: p.version for p in self.manifests(manifest_ref).programs if p.program_id in built}

    def __call__(self, manifest_ref: str | None) -> EvidenceServiceRegistry:
        if manifest_ref is None:
            raise PlanningSetupError("the case run has no release manifest, so nothing names its services")
        manifest = self.manifests(manifest_ref)
        if manifest.evidence_services is None:
            raise PlanningSetupError(f"release {manifest.ref} pins no evidence_services: it can't plan")
        with self._lock:
            found = self._cache.get(manifest.evidence_services)
            if found is None:
                found = self._cache[manifest.evidence_services] = self.load(manifest.evidence_services)
            return found


def make_planning_handler(
    store: ArtifactStore,
    services: ServiceResources,
    *,
    lookback: int | None = None,
    budget: Budget | None = None,
) -> StageHandler:
    months = lookback if lookback is not None else lookback_months()
    claim_at, routing_at, verification_at = (
        upstream_position(t) for t in ("c02.pass2", "c04.routing", "c05.verification")
    )

    def read(ref: str) -> bytes:
        return store.get(ref, classification=Classification.INTERNAL, authorization=_READER)

    def handle(inp: StageInput) -> StageOutput:
        claim_set = ClaimSetRevision.model_validate_json(read(inp.upstream_refs[claim_at]))
        routing_ref = inp.upstream_refs[routing_at]
        verification_ref = inp.upstream_refs[verification_at]
        verification = VerificationSet.model_validate_json(read(verification_ref))
        with span(STAGE_ID, program=PLAN_PROGRAM_ID, program_version=PLAN_VERSION) as planning_span:
            try:
                registry = services(inp.release_manifest_ref)
            except PlanningSetupError as exc:  # the runner logs only the type; this says what to fix
                logger.error("planning: run %s can't plan: %s", inp.case_run_id, exc)
                raise
            capabilities = getattr(services, "capabilities", lambda _: {})(inp.release_manifest_ref)
            proposed = template_plan(
                claim_set,
                verification,
                verification_ref,
                registry,
                run_id=inp.case_run_id,
                lookback_months=months,
                capabilities=capabilities,
            )
            plan, report = validate(
                proposed,
                capabilities=capabilities,
                claim_set_hash=claim_set.claim_set_hash,
                routing_ref=routing_ref,
                verification=verification,
                registry=registry,
                budget=budget,
            )
            kinds = Counter(n.kind for n in plan.nodes)
            set_attributes(
                planning_span,
                nodes=len(plan.nodes),
                retrievals=kinds[TaskKind.RETRIEVAL],
                runnable_retrievals=plan.runnable_retrievals,
                injected=len(report.injected_node_ids),
                issues=len(report.issues),
                warnings=len(report.warnings),
                valid=report.valid,
            )
            if not report.valid:
                codes = sorted({i.code for i in report.issues})
                logger.error("planning: run %s made an invalid plan: %s", inp.case_run_id, ", ".join(codes))
                raise PermanentStageError(f"invalid plan: {', '.join(codes)}")
        revision = PlanRevision(
            run_id=plan.run_id,
            revision=plan.revision,
            trigger=PlanRevisionTrigger.INITIAL,
            added_node_ids=tuple(n.node_id for n in plan.nodes),
        )
        return StageOutput(canonical_json(PlanningResult(plan=plan, revision=revision, report=report)))

    return handle
