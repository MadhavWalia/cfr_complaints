"""Verifying one case: the calls, the checks and the ``VerificationSet`` (LDR-0046).

Shared by the trial command and, later, the worker stage, so the two can't drift apart. Errors are
raised: one failed call fails the case (a blocked answer included, verification-stage.md decision 6).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass

import dspy

from cfr_v2.contracts import (
    BaselineProfile,
    ClaimRoutingOutcome,
    ClaimSetRevision,
    EvidenceServiceRegistry,
    RoutingResult,
    VerificationSet,
)
from cfr_v2.routing.verticals import VerticalCatalog
from cfr_v2.telemetry import set_attributes, span

from .build import Checked, ClaimOutcome, build_set, check_points
from .context import services_catalogue
from .inputs import SERVICE_KIND, SectionKey, SectionText, case_call, case_level_items, claim_call, services_input
from .program import VERIFY_PROGRAM_ID, VERIFY_VERSION, Verifier

CLAIM_TASK_ID = "c05.verify_claim"
CASE_TASK_ID = "c05.verify_case"
CONCURRENCY = 4  # calls of one case at once; the rate gate still limits the process


@dataclass(frozen=True)
class VerificationContext:
    """What verification needs from the run's release: the verticals, the snapshot's section texts
    (routing's ``procedures_ref``) and the evidence services."""

    catalog: VerticalCatalog | None  # None when no claim was routed: nothing needs the verticals
    sections: Mapping[SectionKey, SectionText]
    registry: EvidenceServiceRegistry


async def verify_case(
    claim_set: ClaimSetRevision,
    routing: RoutingResult,
    routing_ref: str,
    context: VerificationContext,
    lm: dspy.LM,
    *,
    trace_id: str | None = None,
    run_id: str | None = None,
    baseline: BaselineProfile | None = None,
) -> VerificationSet:
    from cfr_v2.llm.dspy_lm import ProgramCall, run_program

    if routing.is_stale(claim_set.claim_set_hash):
        raise ValueError("the routing result is for another claim set")
    registry = context.registry
    services = services_input(registry)
    catalogue = services_catalogue(registry, SERVICE_KIND)
    verifier = Verifier([s.service_id for s in registry.services])
    gate = asyncio.Semaphore(CONCURRENCY)

    def call(task_id: str) -> ProgramCall:
        return ProgramCall(
            program_id=VERIFY_PROGRAM_ID,
            program_version=VERIFY_VERSION,
            case_id=claim_set.case_id,
            task_id=task_id,
            redacted=True,  # claim set texts paraphrase redacted text; sections are redacted at snapshot
            trace_id=trace_id,
        )

    routed = [r for r in routing.claims if r.outcome is ClaimRoutingOutcome.ROUTED]
    if routed and context.catalog is None:
        raise ValueError("routed claims need the vertical definitions")
    calls = [
        claim_call(
            claim_set,
            r,
            context.catalog.part(r.candidates[0].vertical_id),
            context.sections,
            services,
            baseline=baseline,
            catalogue=catalogue,
        )
        for r in routed
    ]
    items = case_level_items(claim_set, routing)
    case = case_call(claim_set, items, services, baseline=baseline, catalogue=catalogue) if items else None

    async def one_claim(c) -> ClaimOutcome:
        async with gate:
            with span("c05.verify_claim", program=VERIFY_PROGRAM_ID, program_version=VERIFY_VERSION) as s:
                prediction = await run_program(
                    verifier,
                    lm=lm,
                    call=call(CLAIM_TASK_ID),
                    origin_ids=c.origin_ids,
                    section_ids=c.section_ids,
                    **c.inputs,
                )
                checked = check_points(
                    prediction.points,
                    registry,
                    origin_ids=c.origin_ids,
                    section_ids=c.section_ids,
                    must_cover=c.linked,
                )
                set_attributes(s, vertical=c.vertical_id, points=len(checked.points), findings=len(checked.findings))
        return ClaimOutcome(c.claim.claim_id, c.vertical_id, c.sections, checked)

    async def one_case() -> Checked:
        async with gate:
            with span("c05.verify_case", program=VERIFY_PROGRAM_ID, program_version=VERIFY_VERSION) as s:
                prediction = await run_program(
                    verifier, lm=lm, call=call(CASE_TASK_ID), origin_ids=case.origin_ids, **case.inputs
                )
                checked = check_points(
                    prediction.points, registry, origin_ids=case.origin_ids, must_cover=case.origin_ids
                )
                set_attributes(s, items=len(items), points=len(checked.points), findings=len(checked.findings))
        return checked

    try:
        async with asyncio.TaskGroup() as group:
            claim_tasks = [group.create_task(one_claim(c)) for c in calls]
            case_task = group.create_task(one_case()) if case else None
    except* Exception as failed:  # noqa: BLE001 - re-raised as is
        raise failed.exceptions[0] from None
    return build_set(
        claim_set,
        routing,
        routing_ref,
        claims=[t.result() for t in claim_tasks],
        case_items=items,
        case_checked=case_task.result() if case_task else None,
        registry=registry,
        verticals_sha256=context.catalog.sha256 if context.catalog else None,
        program_version=VERIFY_VERSION,
        run_id=run_id,
        context_packs=[c.pack.ref() for c in calls] + ([case.pack.ref()] if case else []),
    )
