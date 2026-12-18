"""How parts of a result are put into words, the same on the case page and in the review workbooks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# The baseline's fields, in the order the case page shows them (BaselineAccount).
ACCOUNT_FIELDS = (
    ("product", "Product"),
    ("co_brand_partner", "Co-brand"),
    ("business_unit", "Business unit"),
    ("account_type", "Type"),
    ("status_at_case", "Status at case"),
    ("opened_month", "Opened"),
    ("card_replaced_month", "Card replaced"),
    ("holder", "Holder"),
    ("card_role", "Card role"),
    ("role_detail", "Role detail"),
    ("market", "Market"),
)


@dataclass(frozen=True)
class CustomerData:
    """What Pass 2 was given about the customer, shaped for the case page."""

    received: str | None  # the case received date Pass 2 saw
    temporal_quality: str | None
    accounts: list[Mapping[str, Any]]
    columns: list[tuple[str, str]]  # only the fields some account has
    claims_by_account: dict[str, int]  # account ref → how many claims name it

    def label(self, ref: str) -> str:
        """``A1 · Platinum Card`` (the product, when known)."""
        account = next((a for a in self.accounts if a.get("account_ref") == ref), None)
        product = (account or {}).get("product")
        return f"{ref} · {product}" if product else ref

    def is_case_account(self, ref: str) -> bool:
        return any(a.get("account_ref") == ref and a.get("is_case_account") for a in self.accounts)


def customer_data(pass2: Mapping[str, Any], baseline: Any) -> CustomerData:
    accounts = (
        [a for a in (baseline or {}).get("accounts", ()) if isinstance(a, Mapping)]
        if isinstance(baseline, Mapping)
        else []
    )
    columns = [(key, label) for key, label in ACCOUNT_FIELDS if any(a.get(key) for a in accounts)]
    used: dict[str, int] = {}
    for claim in pass2.get("claims", ()):
        for ref in (claim.get("account_refs") or ()) if isinstance(claim, Mapping) else ():
            used[ref] = used.get(ref, 0) + 1
    received = pass2.get("case_received_date") or (
        baseline.get("case_received_date") if isinstance(baseline, Mapping) else None
    )
    quality = baseline.get("temporal_quality") if isinstance(baseline, Mapping) else None
    return CustomerData(received, quality, accounts, columns, used)


EXCERPT_CHARS = 300  # of a passage, on the case page and in the review workbook


def excerpt(text: str, most: int = EXCERPT_CHARS) -> str:
    """The start of a passage on one line, cut at a word."""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= most else flat[:most].rsplit(" ", 1)[0] + "…"


def cited(passage: Mapping[str, Any]) -> str:
    """Where a passage is from: the document, its section, and its pages or address."""
    start, end = passage.get("page_start"), passage.get("page_end")
    pages = f"p. {start}" if start == end else f"pp. {start}–{end}"
    where = pages if start else passage.get("url")
    named = " · ".join(x for x in (passage.get("document"), passage.get("section")) if x)
    return f"{named} ({where})" if where else named
