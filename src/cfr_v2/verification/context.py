"""The context pack (LDR-0052 §4.1, step S1): everything one verification call is shown, built in code.

A claim's pack holds what ``verify-1`` showed (the claim, its allegations, its linked requests and
agent statements, the vertical's definition, the routed sections and the services) and adds:

- **case facts**: the products of the accounts the claim names (from the baseline: product, co-brand
  partner, business unit, account type, card role, market; never an account ref or an identifier);
  the merchants and products the customer named; the processes (the vertical and the routed
  sections' titles); and the channels the texts mention (phone call, online portal or app, email,
  letter, text message, chat, branch), found by a fixed keyword map;
- **guidance titles**: what the guidance probe found (LDR-0052 §4.2). Empty until the probe exists,
  after C07;
- the services' **catalogue** (``answers``, ``holds``, ``does_not_hold``), when the registry has one.

The case-level pack holds the case-level items, the received date, the case account's product and
the same channels, guidance titles and services.

Every list keeps the order of its source (claim-set order, routing's order), so the same inputs give
the same bytes. The pack's hash, ``canonical_hash`` of its fields, is recorded on the
``VerificationSet`` (``context_packs``): two runs shown the same thing have the same hash.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from cfr_v2.contracts import (
    BaselineProfile,
    ClaimSetRevision,
    ContextPackRef,
    DetailType,
    EvidenceServiceRegistry,
    GroundedClaim,
    canonical_hash,
)

# The baseline fields a pack shows, in this order. Never account_ref, holder, dates or status.
PRODUCT_FIELDS = ("product", "co_brand_partner", "business_unit", "account_type", "card_role", "market")
NAMED_ENTITY_TYPES = ("merchant", "product")
REDACTED_MARK = "⟦"  # a redacted span in a section title: the title is left out of the processes

# How a customer was dealt with, from the texts' own words. Fixed, so a pack never varies with a model.
CHANNELS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in (
        ("phone call", r"\b(?:phone|phoned|call|called|calls|calling|rang|callback)\b"),
        ("online portal or app", r"\b(?:portal|online|website|app|upload|uploaded|uploading|log ?in)\b"),
        ("email", r"\be-?mail(?:s|ed|ing)?\b"),
        ("letter", r"\bletters?\b|(?<!e-)\bmailed\b"),
        ("text message", r"\b(?:text messages?|texted|sms)\b"),
        ("chat", r"\b(?:chat|live chat|messenger)\b"),
        ("branch or in person", r"\b(?:branch|in person)\b"),
    )
)


@dataclass(frozen=True)
class ContextPack:
    """One call's pack: ``fields`` are the model-facing inputs, each a JSON string or plain text."""

    claim_id: str | None  # None: the case-level call
    fields: Mapping[str, str]

    @property
    def sha256(self) -> str:
        return canonical_hash({"claim_id": self.claim_id, "fields": dict(self.fields)})

    def ref(self) -> ContextPackRef:
        return ContextPackRef(claim_id=self.claim_id, sha256=self.sha256)


def _dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _unique(values: Iterable[str]) -> list[str]:
    """Non-empty values once each (compared case-insensitively), in their first order."""
    seen: set[str] = set()
    found = []
    for value in values:
        text = " ".join(value.split())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            found.append(text)
    return found


def products(baseline: BaselineProfile | None, account_refs: Sequence[str]) -> list[dict[str, str]]:
    """The products of ``account_refs``, in that order, without their refs. The case account is named as such."""
    if baseline is None:
        return []
    by_ref = {a.account_ref: a for a in baseline.accounts}
    found = []
    for ref in account_refs:
        account = by_ref.get(ref)
        if account is None:
            continue
        shown = {f: getattr(account, f) for f in PRODUCT_FIELDS if getattr(account, f)}
        if shown:
            found.append({"account": "the case account" if account.is_case_account else "another account", **shown})
    return found


def channels(texts: Iterable[str]) -> list[str]:
    """The channels the texts mention, in ``CHANNELS`` order."""
    joined = "\n".join(texts)
    return [name for name, pattern in CHANNELS if pattern.search(joined)]


def _named(claim: GroundedClaim, claim_set: ClaimSetRevision) -> list[str]:
    allegations = {a.allegation_id: a for a in claim_set.allegations}
    entities = [e.reference for e in claim.entities if e.entity_type.lower() in NAMED_ENTITY_TYPES]
    details = [
        d.text
        for a in (allegations[i] for i in claim.allegation_ids if i in allegations)
        for d in a.details
        if d.detail_type is DetailType.MERCHANT_OR_PRODUCT
    ]
    return _unique([*entities, *details])


def _claim_texts(claim: GroundedClaim, claim_set: ClaimSetRevision, linked: Sequence[str]) -> list[str]:
    allegations = {a.allegation_id: a for a in claim_set.allegations}
    texts = [claim.statement]
    for a in (allegations[i] for i in claim.allegation_ids if i in allegations):
        texts += [a.text, *(d.text for d in a.details)]
    return texts + item_texts(claim_set, linked)


def item_texts(claim_set: ClaimSetRevision, origins: Sequence[str]) -> list[str]:
    wanted = set(origins)
    return [r.text for r in claim_set.requests if r.request_id in wanted] + [
        s.text for s in claim_set.agent_statements if s.statement_id in wanted
    ]


def claim_facts(
    claim: GroundedClaim,
    claim_set: ClaimSetRevision,
    baseline: BaselineProfile | None,
    *,
    vertical_id: str,
    section_titles: Sequence[str],
    linked: Sequence[str],
) -> dict[str, list]:
    return {
        "products": products(baseline, claim.account_refs),
        "merchants_or_products_named": _named(claim, claim_set),
        "processes": _unique([vertical_id, *(t for t in section_titles if REDACTED_MARK not in t)]),
        "channels": channels(_claim_texts(claim, claim_set, linked)),
    }


def case_facts(
    claim_set: ClaimSetRevision, baseline: BaselineProfile | None, origins: Sequence[str]
) -> dict[str, list]:
    case_account = next((a.account_ref for a in baseline.accounts if a.is_case_account), None) if baseline else None
    return {
        "products": products(baseline, [case_account] if case_account else []),
        "channels": channels(item_texts(claim_set, origins)),
    }


def services_catalogue(registry: EvidenceServiceRegistry, kind_names: Mapping[object, str]) -> str:
    """Every service, connected or not (the model picks by where the evidence lives), with the
    catalogue when the registry version has one."""
    rows = []
    for s in registry.services:
        row: dict[str, object] = {
            "id": s.service_id,
            "kind": kind_names[s.kind],
            "description": s.description,
            "examples": list(s.examples),
        }
        if s.answers:
            row["answers"] = [a.value for a in s.answers]
            row["holds"] = list(s.holds)
            row["does_not_hold"] = list(s.does_not_hold)
        rows.append(row)
    return _dumps(rows)


def claim_pack(claim_id: str, inputs: Mapping[str, str], facts: Mapping[str, list], services: str) -> ContextPack:
    """A claim's pack: ``inputs`` are verify-1's (claim, allegations, linked_items, vertical, sections)."""
    return ContextPack(
        claim_id,
        {
            "claim": inputs["claim"],
            "allegations": inputs["allegations"],
            "linked_items": inputs["linked_items"],
            "case_facts": _dumps(facts),
            "vertical": inputs["vertical"],
            "sections": inputs["sections"],
            "guidance_titles": _dumps([]),  # the probe, after C07
            "services": services,
        },
    )


def case_pack(inputs: Mapping[str, str], facts: Mapping[str, list], services: str) -> ContextPack:
    """The case-level pack: ``inputs`` are verify-1's (case_received_date, items)."""
    return ContextPack(
        None,
        {
            "case_received_date": inputs["case_received_date"],
            "items": inputs["items"],
            "case_facts": _dumps(facts),
            "guidance_titles": _dumps([]),
            "services": services,
        },
    )
