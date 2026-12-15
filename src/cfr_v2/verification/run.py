"""Verifying one case: the calls, the checks and the ``VerificationSet`` (LDR-0046).

Shared by the trial command and, later, the worker stage, so the two can't drift apart. Errors are
raised: one failed call fails the case (a blocked answer included, verification-stage.md decision 6).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import dspy

from cfr_v2.contracts import (
    REQUIRED_CHECK,
    BaselineProfile,
    ClaimRoutingOutcome,
    ClaimSetRevision,
    EvidenceServiceRegistry,
    RoutingResult,
    VerificationSet,
)
from cfr_v2.routing.verticals import VerticalCatalog
from cfr_v2.telemetry import set_attributes, span

from .build import Checked, ClaimOutcome, apply_review, build_set, check_points, draft_ids
from .context import services_catalogue
from .inputs import SERVICE_KIND, SectionKey, SectionText, case_call, case_level_items, claim_call, services_input
from .program import VERIFY_PROGRAM_ID, VERIFY_VERSION, Verifier

CLAIM_TASK_ID = "c05.verify_claim"
CASE_TASK_ID = "c05.verify_case"
REVIEW_CLAIM_TASK_ID = "c05.review_claim"
REVIEW_CASE_TASK_ID = "c05.review_case"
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
    required = {r.request_id: REQUIRED_CHECK["request"] for r in claim_set.requests} | {
        s.statement_id: REQUIRED_CHECK[s.kind.value] for s in claim_set.agent_statements
    }  # each linked item's own check (LDR-0052 §5.4 C7)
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

    async def draft_and_review(
        draft_task: str, review_task: str, origin_ids: Sequence[str], section_ids: Sequence[str] | None, fields
    ) -> tuple[list, list, int]:
        """The draft, then its review (LDR-0052 S3, S4): the reviewed points and the review's findings."""
        drafted = await run_program(
            verifier, lm=lm, call=call(draft_task), origin_ids=origin_ids, section_ids=section_ids, **fields
        )
        draft = list(drafted.points or ())
        ids = draft_ids(draft)
        shown = [{"id": i, **_dump(p)} for i, p in zip(ids, draft, strict=True)]
        reviewed = await run_program(
            verifier,
            lm=lm,
            call=call(review_task),
            origin_ids=origin_ids,
            section_ids=section_ids,
            draft_ids=ids,
            draft=json.dumps(shown, ensure_ascii=False),
            **fields,
        )
        operations = list(reviewed.operations or ())
        points, findings = apply_review(draft, operations)
        return points, findings, len(draft)

    async def one_claim(c) -> ClaimOutcome:
        async with gate:
            with span("c05.verify_claim", program=VERIFY_PROGRAM_ID, program_version=VERIFY_VERSION) as s:
                points, reviewed, drafted = await draft_and_review(
                    CLAIM_TASK_ID, REVIEW_CLAIM_TASK_ID, c.origin_ids, c.section_ids, c.pack.fields
                )
                checked = check_points(
                    points,
                    registry,
                    origin_ids=c.origin_ids,
                    section_ids=c.section_ids,
                    must_cover=c.linked,
                    required=required,
                )
                checked.findings[:0] = reviewed
                set_attributes(
                    s,
                    vertical=c.vertical_id,
                    drafted=drafted,
                    operations=len(reviewed),
                    points=len(checked.points),
                    findings=len(checked.findings),
                )
        return ClaimOutcome(c.claim.claim_id, c.vertical_id, c.sections, checked)

    async def one_case() -> Checked:
        async with gate:
            with span("c05.verify_case", program=VERIFY_PROGRAM_ID, program_version=VERIFY_VERSION) as s:
                points, reviewed, drafted = await draft_and_review(
                    CASE_TASK_ID, REVIEW_CASE_TASK_ID, case.origin_ids, None, case.pack.fields
                )
                checked = check_points(
                    points, registry, origin_ids=case.origin_ids, must_cover=case.origin_ids, required=required
                )
                checked.findings[:0] = reviewed
                set_attributes(
                    s,
                    items=len(items),
                    drafted=drafted,
                    operations=len(reviewed),
                    points=len(checked.points),
                    findings=len(checked.findings),
                )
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


def _dump(point) -> dict:
    """A draft point as the review sees it: its fields, JSON-ready."""
    if isinstance(point, dict):
        return point
    dump = getattr(point, "model_dump", None)
    return dump(mode="json") if callable(dump) else dict(vars(point))
