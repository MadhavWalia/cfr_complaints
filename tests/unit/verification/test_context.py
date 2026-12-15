"""The context pack (LDR-0052 §4.1): case facts built in code, the pack's fields and its hash."""

from __future__ import annotations

import json

import pytest

from cfr_v2.contracts import (
    AgentStatement,
    AgentStatementKind,
    AllegationDetail,
    AnswerKind,
    BaselineAccount,
    BaselineProfile,
    CaseLevelItem,
    CaseLevelReason,
    ClaimSetRevision,
    DetailType,
    EntityRef,
    EvidenceService,
    EvidenceServiceRegistry,
    ServiceKind,
    ServiceStatus,
    SpanRef,
)
from cfr_v2.verification.context import (
    CHANNELS,
    PRODUCT_FIELDS,
    case_facts,
    channels,
    claim_facts,
    products,
    services_catalogue,
)
from cfr_v2.verification.inputs import SERVICE_KIND, case_call, claim_call, services_input
from tests.unit.verification.test_verification import (
    ALLEGATIONS,
    CLAIM_SET,
    CLAIMS,
    PASSAGES,
    REGISTRY,
    REQUESTS,
    ROUTING,
    STATEMENTS,
    _claim,
)

BASELINE = BaselineProfile(
    query_version="q1",
    accounts=(
        BaselineAccount(
            account_ref="A1",
            is_case_account=True,
            product="Gold Card",
            co_brand_partner="Airline Partner",
            business_unit="Consumer",
            account_type="Charge",
            status_at_case="Active",
            opened_month="2020-01",
            holder="Customer",
            card_role="Basic",
            market="US",
        ),
        BaselineAccount(account_ref="A2", is_case_account=False, product="Business Line", status_at_case="Closed"),
        BaselineAccount(account_ref="A3", is_case_account=False),  # nothing to show
    ),
)


def _span():
    return (SpanRef(interaction_id="i1", start=0, end=5),)


def test_products_show_only_the_claims_accounts_and_never_their_refs_or_status():
    found = products(BASELINE, ("A2", "A1", "A3", "A9"))
    assert found == [
        {"account": "another account", "product": "Business Line"},
        {
            "account": "the case account",
            "product": "Gold Card",
            "co_brand_partner": "Airline Partner",
            "business_unit": "Consumer",
            "account_type": "Charge",
            "card_role": "Basic",
            "market": "US",
        },
    ]
    shown = json.dumps(found)
    assert not any(hidden in shown for hidden in ("A1", "A2", "Active", "Closed", "2020-01", "Customer"))
    assert set(PRODUCT_FIELDS) >= {k for row in found for k in row if k != "account"}
    assert products(None, ("A1",)) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I called and the agent said", ["phone call"]),
        ("the portal would not take my upload", ["online portal or app"]),
        ("they sent an e-mail and then mailed a letter", ["email", "letter"]),
        ("I got a text message, then texted back", ["text message"]),
        ("the text response on my card was wrong", []),  # "text" alone is not a channel
        ("in the branch, then on live chat", ["chat", "branch or in person"]),
        ("the charge posted twice", []),
        ("I emailed them, they were emailing back", ["email"]),
        ("they e-mailed me", ["email"]),  # not a letter
        ("a letter was mailed", ["letter"]),
    ],
)
def test_channels_come_from_a_fixed_keyword_map(text, expected):
    assert channels([text]) == expected
    assert [name for name, _ in CHANNELS] == [
        "phone call",
        "online portal or app",
        "email",
        "letter",
        "text message",
        "chat",
        "branch or in person",
    ]


def _with_named_things() -> ClaimSetRevision:
    detail = AllegationDetail(detail_type=DetailType.MERCHANT_OR_PRODUCT, text="Watch Shop", span=_span()[0])
    other = AllegationDetail(detail_type=DetailType.AMOUNT, text="100", span=_span()[0])
    allegations = (
        ALLEGATIONS[0].model_copy(update={"details": (detail, other), "text": "the portal kept failing"}),
        *ALLEGATIONS[1:],
    )
    claim = _claim("c1", ("a1", "a2")).model_copy(
        update={
            "entities": (
                EntityRef(entity_type="merchant", reference="watch shop"),  # the same, differently cased
                EntityRef(entity_type="Product", reference="Gold Card"),
                EntityRef(entity_type="fee", reference="late fee"),
            )
        }
    )
    claims = (claim, *CLAIMS[1:])
    statements = (
        STATEMENTS[0].model_copy(update={"text": "I will email you the form"}),
        *STATEMENTS[1:],
    )
    return ClaimSetRevision(
        case_id="GC-1",
        run_id="run-1",
        revision=0,
        allegations=allegations,
        requests=REQUESTS,
        agent_statements=statements,
        claims=claims,
        claim_set_hash=ClaimSetRevision.compute_hash(allegations, claims, REQUESTS, statements),
    )


def test_claim_facts_name_products_merchants_processes_and_channels():
    claim_set = _with_named_things()
    facts = claim_facts(
        claim_set.claims[0],
        claim_set,
        BASELINE,
        vertical_id="AUTHORIZATION",
        section_titles=["Decision Process", "⟦PII⟧ Pay Over Time", "decision  process", "Fraud Types"],
        linked=("r1", "s1"),
    )
    assert [p["product"] for p in facts["products"]] == ["Gold Card"]  # the claim names A1 only
    assert facts["merchants_or_products_named"] == ["watch shop", "Gold Card"]  # the detail repeats the entity
    assert facts["processes"] == ["AUTHORIZATION", "Decision Process", "Fraud Types"]  # redacted and repeats out
    assert facts["channels"] == ["online portal or app", "email"]  # the allegation and the linked statement


def test_case_facts_show_the_case_account_and_the_items_channels():
    claim_set = _with_named_things()
    facts = case_facts(claim_set, BASELINE, ["s1"])
    assert facts == {"products": [products(BASELINE, ("A1",))[0]], "channels": ["email"]}
    assert case_facts(claim_set, None, []) == {"products": [], "channels": []}


CATALOGUED = EvidenceServiceRegistry(
    version="evidence-services-3",
    services=(
        EvidenceService(
            service_id="documents.chc",
            version="1",
            kind=ServiceKind.DOCUMENT_SEARCH,
            status=ServiceStatus.AVAILABLE,
            description="guidance",
            answers=(AnswerKind.RULE,),
            holds=("what an agent should say",),
            does_not_hold=("account records",),
        ),
    ),
)


def test_the_catalogue_reaches_the_pack_only_when_the_registry_has_one():
    with_one = json.loads(services_catalogue(CATALOGUED, SERVICE_KIND))
    assert with_one == [
        {
            "id": "documents.chc",
            "kind": "document search",
            "description": "guidance",
            "examples": [],
            "answers": ["RULE"],
            "holds": ["what an agent should say"],
            "does_not_hold": ["account records"],
        }
    ]
    assert json.loads(services_catalogue(REGISTRY, SERVICE_KIND)) == json.loads(services_input(REGISTRY))


def _call(claim_set=CLAIM_SET, baseline=BASELINE, catalogue=None):
    from cfr_v2.verification.inputs import section_texts

    return claim_call(
        claim_set,
        ROUTING.claims[0],
        "VERTICAL PART",
        section_texts(PASSAGES),
        services_input(REGISTRY),
        baseline=baseline,
        catalogue=catalogue,
    )


def test_a_claim_pack_is_verify_1s_inputs_plus_facts_titles_and_catalogue():
    call = _call(catalogue=services_catalogue(CATALOGUED, SERVICE_KIND))
    pack = call.pack
    assert pack.claim_id == "c1"
    assert list(pack.fields) == [
        "claim",
        "allegations",
        "linked_items",
        "case_facts",
        "vertical",
        "sections",
        "guidance_titles",
        "services",
    ]
    for name in ("claim", "allegations", "linked_items", "vertical", "sections"):
        assert pack.fields[name] == call.inputs[name]
    assert json.loads(pack.fields["guidance_titles"]) == []  # the probe comes after C07
    assert json.loads(pack.fields["case_facts"])["processes"] == ["HOLD", "T1", "T2"]
    assert json.loads(pack.fields["services"])[0]["answers"] == ["RULE"]
    assert call.inputs["services"] == services_input(REGISTRY)  # verify-1's own inputs are unchanged


def test_the_same_inputs_give_the_same_hash_and_any_change_another():
    first, again = _call().pack, _call().pack
    assert first.sha256 == again.sha256 and len(first.sha256) == 64
    assert _call(baseline=None).pack.sha256 != first.sha256
    assert _call(claim_set=_with_named_things()).pack.sha256 != first.sha256
    assert first.ref().model_dump() == {"claim_id": "c1", "sha256": first.sha256}


def test_a_case_pack_holds_the_items_and_the_case_facts():
    items = (CaseLevelItem(origin="s2", reason=CaseLevelReason.UNLINKED),)
    statements = (
        STATEMENTS[0],
        AgentStatement(
            statement_id="s2", text="our team is open until six by phone", kind=AgentStatementKind.FACT, spans=_span()
        ),
    )
    claim_set = CLAIM_SET.model_copy(update={"agent_statements": statements})
    call = case_call(claim_set, items, services_input(REGISTRY), baseline=BASELINE)
    assert call.pack.claim_id is None
    assert list(call.pack.fields) == ["case_received_date", "items", "case_facts", "guidance_titles", "services"]
    assert json.loads(call.pack.fields["case_facts"])["channels"] == ["phone call"]
    assert call.pack.fields["items"] == call.inputs["items"]


def test_the_set_records_one_pack_per_call(loop_and_lm):
    from cfr_v2.verification import verify_case
    from cfr_v2.verification.inputs import section_texts
    from cfr_v2.verification.run import VerificationContext
    from tests.unit.verification.test_verification import CATALOG

    ROUTING_REF = "sha256:" + "b" * 64

    loop, lm = loop_and_lm
    context = VerificationContext(CATALOG, section_texts(PASSAGES), REGISTRY)
    found = loop.run(verify_case(CLAIM_SET, ROUTING, ROUTING_REF, context, lm, baseline=BASELINE))
    assert [p.claim_id for p in found.context_packs] == ["c1", "c3", None]  # routed claims, then the case
    again = loop.run(verify_case(CLAIM_SET, ROUTING, ROUTING_REF, context, lm, baseline=BASELINE))
    assert again.context_packs == found.context_packs
    other = loop.run(verify_case(CLAIM_SET, ROUTING, ROUTING_REF, context, lm))  # no baseline
    assert [p.sha256 for p in other.context_packs] != [p.sha256 for p in found.context_packs]


@pytest.fixture
def loop_and_lm():
    from cfr_v2.llm import FakeModelClient, ModelLoop
    from cfr_v2.llm.dspy_lm import gateway_lm
    from tests.unit.verification.test_verification import _reply

    loop = ModelLoop()
    yield loop, gateway_lm(FakeModelClient(responder=_reply), "m")
    loop.close()
