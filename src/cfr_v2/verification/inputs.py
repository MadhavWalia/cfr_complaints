"""What each verification call sees, built in code (LDR-0046; verification-stage.md decisions 2, 5).

A **claim call** sees the claim (statement, entities, event window, time quality, received date), its
CLAIM and IMPACT allegations with their details, the requests and agent statements linked to it, its
vertical's part of the knowledge document, and the procedure sections routing saw (``p1…``).

The **case-level call** sees the case-level items: requests and agent statements linked to no claim,
or only to claims with no vertical, with the statements of those claims.

Never accounts, the baseline, spans, quotes or the transcript. A request is linked to a claim when it
names one of the claim's allegations; an agent statement when it names one of them, or a request
linked to the claim.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from cfr_v2.contracts import (
    BaselineProfile,
    CaseLevelItem,
    CaseLevelReason,
    ClaimRouting,
    ClaimRoutingOutcome,
    ClaimSetRevision,
    EvidenceServiceRegistry,
    GroundedClaim,
    ProcedureCitation,
    RoutingResult,
    ServiceKind,
)

from .context import ContextPack, case_facts, case_pack, claim_facts, claim_pack

SERVICE_KIND = {
    ServiceKind.STRUCTURED_DATA: "records",
    ServiceKind.DOCUMENT_SEARCH: "document search",
    ServiceKind.HISTORICAL_CALLS: "earlier calls",
    ServiceKind.CORRESPONDENCE: "correspondence",
}
CASE_LEVEL_REASON = {
    CaseLevelReason.UNLINKED: "linked to no claim",
    CaseLevelReason.FROM_UNROUTED_CLAIM: "linked only to a claim no vertical reviews",
}

SectionKey = tuple[str, int, int]  # source_sha256, section index, part


@dataclass(frozen=True)
class SectionText:
    procedure: str
    title: str
    pages: str
    text: str


def section_key(c: ProcedureCitation) -> SectionKey:
    return (c.source_sha256, c.section_index, c.part)


def section_texts(passages: Sequence) -> dict[SectionKey, SectionText]:
    """The snapshot's sections by key, from ``cfr_v2.procedures.corpus_passages``."""
    return {
        (p.document.source_sha256, p.section.index, p.section.part): SectionText(
            p.document.name, p.section.title, f"{p.section.page_start}-{p.section.page_end}", p.section.text
        )
        for p in passages
    }


class MissingSectionError(LookupError):
    """A section routing saw is not in the snapshot: the wrong snapshot was given."""


@dataclass(frozen=True)
class Links:
    """Which claims each request and agent statement is linked to."""

    requests: dict[str, tuple[str, ...]]
    statements: dict[str, tuple[str, ...]]

    @classmethod
    def of(cls, claim_set: ClaimSetRevision) -> Links:
        owner = {a: c.claim_id for c in claim_set.claims for a in c.allegation_ids}

        def claims_of(allegation_ids: Sequence[str]) -> tuple[str, ...]:
            return tuple(dict.fromkeys(owner[a] for a in allegation_ids if a in owner))

        requests = {r.request_id: claims_of(r.allegation_ids) for r in claim_set.requests}
        statements = {}
        for s in claim_set.agent_statements:
            via = [c for r in s.request_ids for c in requests.get(r, ())]
            statements[s.statement_id] = tuple(dict.fromkeys([*claims_of(s.allegation_ids), *via]))
        return cls(requests, statements)

    def items_of(self, claim_id: str) -> tuple[str, ...]:
        """The claim's linked requests, then statements, in Pass 1's order."""
        return tuple(i for i, claims in (*self.requests.items(), *self.statements.items()) if claim_id in claims)

    def all(self) -> dict[str, tuple[str, ...]]:
        return {**self.requests, **self.statements}


def case_level_items(claim_set: ClaimSetRevision, routing: RoutingResult) -> tuple[CaseLevelItem, ...]:
    """Requests and statements linked to no claim, or only to claims with no vertical (LDR-0046 decision 7)."""
    routed = {c.claim_id for c in routing.claims if c.outcome is ClaimRoutingOutcome.ROUTED}
    items = []
    for origin, claims in Links.of(claim_set).all().items():
        if not claims:
            items.append(CaseLevelItem(origin=origin, reason=CaseLevelReason.UNLINKED))
        elif not routed & set(claims):
            items.append(CaseLevelItem(origin=origin, reason=CaseLevelReason.FROM_UNROUTED_CLAIM, claim_ids=claims))
    return tuple(items)


def _item(claim_set: ClaimSetRevision, origin: str) -> dict[str, str]:
    for r in claim_set.requests:
        if r.request_id == origin:
            return {"id": origin, "kind": "customer request", "type": r.request_type.value, "text": r.text}
    for s in claim_set.agent_statements:
        if s.statement_id == origin:
            return {"id": origin, "kind": "agent statement", "type": s.kind.value, "text": s.text}
    raise KeyError(origin)


def item_kinds(claim_set: ClaimSetRevision) -> dict[str, str]:
    """Every allegation, request and statement id, with its kind in words."""
    return {
        **{a.allegation_id: "allegation" for a in claim_set.allegations},
        **{r.request_id: "request" for r in claim_set.requests},
        **{s.statement_id: "statement" for s in claim_set.agent_statements},
    }


def item_texts(claim_set: ClaimSetRevision) -> dict[str, str]:
    return {
        **{a.allegation_id: a.text for a in claim_set.allegations},
        **{r.request_id: r.text for r in claim_set.requests},
        **{s.statement_id: s.text for s in claim_set.agent_statements},
    }


def services_input(registry: EvidenceServiceRegistry) -> str:
    """Every service, connected or not: the model picks by where the evidence lives (contracts.md §3.1)."""
    return json.dumps(
        [
            {
                "id": s.service_id,
                "kind": SERVICE_KIND[s.kind],
                "description": s.description,
                "examples": list(s.examples),
            }
            for s in registry.services
        ],
        ensure_ascii=False,
    )


@dataclass(frozen=True)
class ClaimCall:
    """One routed claim's call: its inputs, and the ids it may answer with."""

    claim: GroundedClaim
    vertical_id: str
    sections: tuple[ProcedureCitation, ...]  # as routing saw them; p1 is the first
    origin_ids: tuple[str, ...]  # its allegations, then its linked requests and statements
    linked: tuple[str, ...]  # its linked requests and statements: each needs a point
    inputs: dict[str, str] = field(default_factory=dict)
    pack: ContextPack | None = None  # LDR-0052 §4.1: what verify-2 is shown, hashed on the set

    @property
    def section_ids(self) -> tuple[str, ...]:
        return tuple(f"p{i}" for i in range(1, len(self.sections) + 1))


@dataclass(frozen=True)
class CaseCall:
    items: tuple[CaseLevelItem, ...]
    inputs: dict[str, str] = field(default_factory=dict)
    pack: ContextPack | None = None

    @property
    def origin_ids(self) -> tuple[str, ...]:
        return tuple(i.origin for i in self.items)


def claim_call(
    claim_set: ClaimSetRevision,
    routing: ClaimRouting,
    vertical_part: str,
    sections: Mapping[SectionKey, SectionText],
    services: str,
    *,
    baseline: BaselineProfile | None = None,
    catalogue: str | None = None,
) -> ClaimCall:
    """``services`` is verify-1's list; ``catalogue`` (the services with what they hold) goes in the pack."""
    claim = claim_set.claim(routing.claim_id)
    if claim is None:
        raise KeyError(routing.claim_id)
    vertical_id = routing.candidates[0].vertical_id
    allegations = {a.allegation_id: a for a in claim_set.allegations}
    linked = Links.of(claim_set).items_of(claim.claim_id)
    shown = []
    for i, citation in enumerate(routing.sections_seen, start=1):
        found = sections.get(section_key(citation))
        if found is None:
            raise MissingSectionError(f"{citation.file_name} section {citation.section_index} part {citation.part}")
        shown.append(
            {
                "id": f"p{i}",
                "procedure": found.procedure,
                "section": found.title,
                "pages": found.pages,
                "text": found.text,
            }
        )
    window = None
    if claim.event_window_start or claim.event_window_end:
        window = {"start": _day(claim.event_window_start), "end": _day(claim.event_window_end)}
    inputs = {
        "claim": json.dumps(
            {
                "statement": claim.statement,
                "entities": [{"type": e.entity_type, "reference": e.reference} for e in claim.entities],
                "event_window": window,
                "time_quality": claim.time_quality.value,
                "case_received_date": _day(claim_set.case_received_date) or "unknown",
            },
            ensure_ascii=False,
        ),
        "allegations": json.dumps(
            [
                {
                    "id": a.allegation_id,
                    "kind": a.kind.value,
                    "text": a.text,
                    "details": [{"type": d.detail_type.value, "text": d.text} for d in a.details],
                }
                for a in (allegations[i] for i in claim.allegation_ids if i in allegations)
            ],
            ensure_ascii=False,
        ),
        "linked_items": json.dumps([_item(claim_set, i) for i in linked], ensure_ascii=False),
        "vertical": vertical_part,
        "sections": json.dumps(shown, ensure_ascii=False),
        "services": services,
    }
    facts = claim_facts(
        claim, claim_set, baseline, vertical_id=vertical_id, section_titles=[s["section"] for s in shown], linked=linked
    )
    return ClaimCall(
        claim,
        vertical_id,
        routing.sections_seen,
        (*claim.allegation_ids, *linked),
        linked,
        inputs,
        claim_pack(claim.claim_id, inputs, facts, catalogue or services),
    )


def case_call(
    claim_set: ClaimSetRevision,
    items: Sequence[CaseLevelItem],
    services: str,
    *,
    baseline: BaselineProfile | None = None,
    catalogue: str | None = None,
) -> CaseCall:
    statements = {c.claim_id: c.statement for c in claim_set.claims}
    rows = []
    for item in items:
        row = {**_item(claim_set, item.origin), "why_here": CASE_LEVEL_REASON[item.reason]}
        if item.claim_ids:
            row["claims"] = [statements[c] for c in item.claim_ids if c in statements]
        rows.append(row)
    inputs = {
        "case_received_date": _day(claim_set.case_received_date) or "unknown",
        "items": json.dumps(rows, ensure_ascii=False),
        "services": services,
    }
    facts = case_facts(claim_set, baseline, [i.origin for i in items])
    return CaseCall(tuple(items), inputs, case_pack(inputs, facts, catalogue or services))


def _day(value) -> str | None:
    return value.isoformat() if value else None
