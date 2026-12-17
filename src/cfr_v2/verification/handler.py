"""The ``c05.verification`` stage handler (verification-stage.md; flow.md §3).

Reads the claim set (``c02.pass2``) and the routing result (``c04.routing``) from the upstream refs.
What verification needs outside the code comes from the run's pinned release manifest: the knowledge
document (``routing_verticals``) and the evidence services registry (``evidence_services``); the
section texts come from the snapshot routing searched (``RoutingResult.procedures_ref``). Returns the
``VerificationSet``. Any failed call fails the stage, so the runner retries it; a blocked answer
fails it permanently.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

import dspy
from pydantic import ValidationError

from cfr_v2.artifacts import ArtifactStore
from cfr_v2.artifacts.store import ArtifactError
from cfr_v2.contracts import (
    AuthorizationContext,
    BaselineProfile,
    ClaimRoutingOutcome,
    ClaimSetRevision,
    Classification,
    EvidenceServiceRegistry,
    ReleaseManifest,
    RoutingResult,
    VerificationFinding,
    VerificationIssue,
    VerificationScope,
    canonical_json,
)
from cfr_v2.llm import ModelLoop, model_loop
from cfr_v2.routing.verticals import VerticalCatalog
from cfr_v2.runtime.stages import StageHandler, StageInput, StageOutput, upstream_position
from cfr_v2.telemetry import get_logger, set_attributes, span

from .inputs import SectionKey, SectionText, section_texts
from .program import VERIFY_PROGRAM_ID, VERIFY_VERSION
from .run import VerificationContext, verify_case

logger = get_logger(__name__)

STAGE_ID = "c05.verification"
_READER = AuthorizationContext(principal=STAGE_ID, purpose="claim set, routing, baseline, verticals, procedures")


class VerificationSetupError(RuntimeError):
    """The run's release can't verify: a missing pin or document. Names refs only."""


# manifest ref, the snapshot routing searched, and whether the verticals are needed (a claim was routed)
VerificationResources = Callable[[str | None, str | None, bool], VerificationContext]


class PinnedVerification:
    """What verification needs for a run's pinned manifest: the verticals (cached per document), the
    section texts (cached per snapshot) and the services registry (cached per version)."""

    def __init__(
        self,
        store: ArtifactStore,
        manifests: Callable[[str], ReleaseManifest],
        load_services: Callable[[str], EvidenceServiceRegistry],
        passages: Callable[[str], Any] | None = None,
    ) -> None:
        self.store = store
        self.manifests = manifests
        self.load_services = load_services
        self.passages = passages
        self._catalogs: dict[str, VerticalCatalog] = {}
        self._sections: dict[str, Mapping[SectionKey, SectionText]] = {}
        self._services: dict[str, EvidenceServiceRegistry] = {}
        self._lock = threading.Lock()

    def __call__(
        self, manifest_ref: str | None, procedures_ref: str | None, verticals: bool = True
    ) -> VerificationContext:
        if manifest_ref is None:
            raise VerificationSetupError("the case run has no release manifest, so nothing says how to verify")
        manifest = self.manifests(manifest_ref)
        if manifest.evidence_services is None or (verticals and manifest.routing_verticals is None):
            raise VerificationSetupError(
                f"release {manifest.ref} pins no routing_verticals or evidence_services: it can't verify"
            )
        with self._lock:
            return VerificationContext(
                self._catalog(manifest.routing_verticals) if verticals else None,
                self._section_texts(procedures_ref),
                self._registry(manifest.evidence_services),
            )

    def _catalog(self, ref: str) -> VerticalCatalog:
        found = self._catalogs.get(ref)
        if found is None:
            raw = self.store.get(ref, classification=Classification.INTERNAL, authorization=_READER)
            found = self._catalogs[ref] = VerticalCatalog.parse(raw.decode("utf-8"))
            missing = [v for v in found.ids if v not in found.parts]
            if missing:  # their claims fail; the others verify
                logger.error("verification: %s has no rules section for %s", ref, ", ".join(missing))
        return found

    def _section_texts(self, ref: str | None) -> Mapping[SectionKey, SectionText]:
        if ref is None:  # no claims were routed against a snapshot
            return {}
        found = self._sections.get(ref)
        if found is None:
            if self.passages is None:
                from cfr_v2.procedures import corpus_passages

                passages = corpus_passages(self.store, ref)
            else:
                passages = self.passages(ref)
            found = self._sections[ref] = section_texts(passages)
            logger.info("verification: %d sections from %s", len(found), ref)
        return found

    def _registry(self, version: str) -> EvidenceServiceRegistry:
        found = self._services.get(version)
        if found is None:
            found = self._services[version] = self.load_services(version)
        return found


def load_baseline(read: Callable[[str], bytes], claim_set: ClaimSetRevision) -> BaselineProfile | None:
    """The baseline Pass 2 used (INTERNAL; its products go into the context pack), or None without one."""
    ref = claim_set.baseline_profile_ref
    return BaselineProfile.model_validate_json(read(ref)) if ref else None


def make_verification_handler(
    store: ArtifactStore, lm: dspy.LM, resources: VerificationResources, *, loop: ModelLoop | None = None
) -> StageHandler:
    claim_at, routing_at = upstream_position("c02.pass2"), upstream_position("c04.routing")

    def read(ref: str) -> bytes:
        return store.get(ref, classification=Classification.INTERNAL, authorization=_READER)

    def handle(inp: StageInput) -> StageOutput:
        claim_set = ClaimSetRevision.model_validate_json(read(inp.upstream_refs[claim_at]))
        routing_ref = inp.upstream_refs[routing_at]
        routing = RoutingResult.model_validate_json(read(routing_ref))
        unreadable = False
        try:
            baseline = load_baseline(read, claim_set)
        except (ArtifactError, ValidationError) as exc:
            # Gone or invalid: no retry can help, so the pack goes without products and the set says so.
            # A storage or connection error is raised: the run is retried, not verified with less.
            logger.warning(
                "verification: run %s: baseline %s unreadable (%s); verifying without it",
                inp.case_run_id,
                claim_set.baseline_profile_ref,
                type(exc).__name__,
            )
            baseline, unreadable = None, True
        with span(STAGE_ID, program=VERIFY_PROGRAM_ID, program_version=VERIFY_VERSION) as verification_span:
            try:
                routed = any(c.outcome is ClaimRoutingOutcome.ROUTED for c in routing.claims)
                context = resources(inp.release_manifest_ref, routing.procedures_ref, routed)
            except VerificationSetupError as exc:  # the runner logs only the type; this says what to fix
                logger.error("verification: run %s can't verify: %s", inp.case_run_id, exc)
                raise
            found = (loop or model_loop()).run(
                verify_case(
                    claim_set,
                    routing,
                    routing_ref,
                    context,
                    lm,
                    trace_id=inp.trace_id,
                    run_id=inp.case_run_id,
                    baseline=baseline,
                )
            )
            if unreadable:
                note = VerificationFinding(
                    issue=VerificationIssue.BASELINE_UNREADABLE, ref=claim_set.baseline_profile_ref
                )
                found = found.model_copy(update={"findings": (note, *found.findings)})
            scopes = Counter(p.scope for p in found.points)
            set_attributes(
                verification_span,
                claims=len(found.claims),
                verified=sum(1 for c in found.claims if c.vertical_id),
                points=len(found.points),
                case_points=scopes[VerificationScope.CASE],
                case_items=len(found.case_level_items),
                findings=len(found.findings),
            )
        return StageOutput(canonical_json(found))

    return handle
