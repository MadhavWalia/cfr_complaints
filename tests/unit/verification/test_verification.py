"""C05 verification (LDR-0046): the vertical parts, the inputs, the checks and one case end to end."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from cfr_v2.contracts import (
    AccountResolution,
    AgentStatement,
    AgentStatementKind,
    Allegation,
    CandidateRoute,
    CaseLevelReason,
    ClaimRouting,
    ClaimRoutingOutcome,
    ClaimScope,
    ClaimSetRevision,
    ClaimVerificationOutcome,
    CustomerRequest,
    EvidenceService,
    EvidenceServiceRegistry,
    GroundedClaim,
    GroundingStatus,
    ProcedureCitation,
    RequestType,
    RouteSource,
    RoutingResult,
    ServiceKind,
    ServiceStatus,
    SpanRef,
    StatementKind,
    TimeQuality,
    VerificationIssue,
    VerificationScope,
)
from cfr_v2.llm import FakeModelClient, ModelBlockedError
from cfr_v2.llm.dspy_lm import gateway_lm
from cfr_v2.routing.verticals import VerticalCatalog, VerticalDocumentError
from cfr_v2.verification import (
    Links,
    MissingSectionError,
    VerificationContext,
    case_level_items,
    check_points,
    claim_call,
    section_texts,
    verify_case,
)

DOCUMENT = """## KNOWLEDGE DOCUMENT

## VERTICAL INDEX — KEYWORD ROUTING

**HOLD:** payment hold

**RLA (RESPONSIBLE LENDING ACTIONS):** line reduction

**FRAUD:** fraud

**UNMAPPED OPERATIONAL RISK:** gap

## CFR-CONTEXT VS EXECUTION-FAILURE BOUNDARY
BOUNDARY-TEXT

## VERTICAL RULES

### RLA (RESPONSIBLE LENDING ACTIONS)
**Op-Risk principle:** RLA-RULES lines are cut only as the procedure says.
### Sub-heading kept in RLA
RLA-MORE

## HOLD
**Op-Risk principle:** HOLD-RULES payments are held only as the procedure says.

### UNMAPPED OPERATIONAL RISK
UNMAPPED-TEXT
"""
CATALOG = VerticalCatalog.parse(DOCUMENT)
H = "a" * 64


# --- vertical parts ----------------------------------------------------------------------


def test_each_vertical_gets_only_its_own_rules():
    rla, hold = CATALOG.part("RLA"), CATALOG.part("HOLD")
    assert rla.startswith("### RLA (RESPONSIBLE LENDING ACTIONS)") and "RLA-MORE" in rla and "HOLD" not in rla
    assert hold.startswith("## HOLD") and "HOLD-RULES" in hold and "UNMAPPED-TEXT" not in hold
    assert "BOUNDARY-TEXT" not in rla + hold
    with pytest.raises(VerticalDocumentError, match="FRAUD"):
        CATALOG.part("FRAUD")
    assert VerticalCatalog.parse(DOCUMENT.split("## VERTICAL RULES")[0]).parts == {}


# --- a case ------------------------------------------------------------------------------


def _span(start):
    return (SpanRef(interaction_id="i1", start=start, end=start + 5),)


def _allegation(aid, kind=StatementKind.CLAIM):
    return Allegation(allegation_id=aid, text=f"TEXT-{aid}", kind=kind, scope=ClaimScope.SYSTEM, spans=_span(0))


def _claim(cid, aids):
    return GroundedClaim(
        claim_id=cid,
        allegation_ids=aids,
        statement=f"STATEMENT-{cid}",
        account_refs=("A1",),
        account_resolution=AccountResolution.RESOLVED,
        time_quality=TimeQuality.EXACT,
        grounding_status=GroundingStatus.GROUNDED,
    )


ALLEGATIONS = (_allegation("a1"), _allegation("a2", StatementKind.IMPACT), _allegation("a3"), _allegation("a4"))
CLAIMS = (_claim("c1", ("a1", "a2")), _claim("c2", ("a3",)), _claim("c3", ("a4",)))
REQUESTS = (
    CustomerRequest(
        request_id="r1",
        text="REQ-r1",
        request_type=RequestType.REFUND_OR_CREDIT,
        spans=_span(1),
        allegation_ids=("a1",),
    ),
    CustomerRequest(
        request_id="r2", text="REQ-r2", request_type=RequestType.CALLBACK, spans=_span(2), allegation_ids=("a3",)
    ),
    CustomerRequest(request_id="r3", text="REQ-r3", request_type=RequestType.OTHER, spans=_span(3)),
)
STATEMENTS = (
    AgentStatement(
        statement_id="s1", text="SAID-s1", kind=AgentStatementKind.COMMITMENT, spans=_span(4), request_ids=("r1",)
    ),
    AgentStatement(statement_id="s2", text="SAID-s2", kind=AgentStatementKind.FACT, spans=_span(5)),
)
CLAIM_SET = ClaimSetRevision(
    case_id="GC-1",
    run_id="run-1",
    revision=0,
    allegations=ALLEGATIONS,
    requests=REQUESTS,
    agent_statements=STATEMENTS,
    claims=CLAIMS,
    claim_set_hash=ClaimSetRevision.compute_hash(ALLEGATIONS, CLAIMS, REQUESTS, STATEMENTS),
)


def _citation(i):
    return ProcedureCitation(
        source_sha256=H, file_name="P.pdf", section_index=i, part=1, section_title=f"T{i}", page_start=i, page_end=i
    )


ROUTING = RoutingResult(
    claim_set_hash=CLAIM_SET.claim_set_hash,
    program_id="c04.route",
    program_version="route-2",
    claims=(
        ClaimRouting(
            claim_id="c1",
            outcome=ClaimRoutingOutcome.ROUTED,
            candidates=(CandidateRoute(vertical_id="HOLD", confidence=0.9, source=RouteSource.MODEL),),
            sections_seen=(_citation(1), _citation(2)),
        ),
        ClaimRouting(claim_id="c2", outcome=ClaimRoutingOutcome.UNMAPPED),
        ClaimRouting(
            claim_id="c3",
            outcome=ClaimRoutingOutcome.ROUTED,
            candidates=(CandidateRoute(vertical_id="RLA", confidence=0.6, source=RouteSource.MODEL),),
        ),
    ),
)
PASSAGES = [
    SimpleNamespace(
        document=SimpleNamespace(source_sha256=H, name="Proc"),
        section=SimpleNamespace(index=i, part=1, title=f"T{i}", page_start=i, page_end=i, text=f"SECTION-{i}"),
    )
    for i in (1, 2, 3)
]
REGISTRY = EvidenceServiceRegistry(
    version="evidence-services-1",
    services=(
        EvidenceService(
            service_id="structured_data",
            version="1",
            kind=ServiceKind.STRUCTURED_DATA,
            status=ServiceStatus.NOT_AVAILABLE,
            description="records",
        ),
        EvidenceService(
            service_id="documents.cfr_procedures",
            version="1",
            kind=ServiceKind.DOCUMENT_SEARCH,
            status=ServiceStatus.AVAILABLE,
            description="procedures",
        ),
        EvidenceService(
            service_id="historical_calls",
            version="1",
            kind=ServiceKind.HISTORICAL_CALLS,
            status=ServiceStatus.NOT_AVAILABLE,
            description="calls",
        ),
    ),
)
CONTEXT = VerificationContext(CATALOG, section_texts(PASSAGES), REGISTRY)


def test_links_follow_allegations_and_requests():
    links = Links.of(CLAIM_SET)
    assert links.requests == {"r1": ("c1",), "r2": ("c2",), "r3": ()}
    assert links.statements == {"s1": ("c1",), "s2": ()}  # s1 through r1
    assert links.items_of("c1") == ("r1", "s1")


def test_case_level_items_are_unlinked_or_from_unrouted_claims():
    items = {i.origin: i for i in case_level_items(CLAIM_SET, ROUTING)}
    assert set(items) == {"r2", "r3", "s2"}
    assert items["r2"].reason is CaseLevelReason.FROM_UNROUTED_CLAIM and items["r2"].claim_ids == ("c2",)
    assert items["r3"].reason is items["s2"].reason is CaseLevelReason.UNLINKED


def test_a_claim_call_sees_its_claim_vertical_and_sections_and_no_accounts():
    call = claim_call(CLAIM_SET, ROUTING.claims[0], CATALOG.part("HOLD"), CONTEXT.sections, "[]")
    assert call.origin_ids == ("a1", "a2", "r1", "s1") and call.linked == ("r1", "s1")
    assert call.section_ids == ("p1", "p2")
    sent = json.dumps(call.inputs)
    assert "HOLD-RULES" in call.inputs["vertical"] and "RLA-RULES" not in sent
    assert all(t in sent for t in ("TEXT-a2", "REQ-r1", "SAID-s1", "SECTION-1", "SECTION-2"))
    assert "A1" not in sent and "SECTION-3" not in sent and "REQ-r2" not in sent
    with pytest.raises(MissingSectionError):
        claim_call(CLAIM_SET, ROUTING.claims[0], "", {}, "[]")


def _point(**kw):
    """A verify-2 point as the model answers it; ``search_query`` is shorthand for a search."""
    query = kw.pop("search_query", None)
    return {
        "check_kind": "DONE",
        "answer_kind": "FACT",
        "question": "Was it done?",
        "proposition": None,
        "origins": ["r1"],
        "services": ["structured_data"],
        "expected_evidence": "the account's records",
        "search": {"query": query, "low_level_keywords": [], "high_level_keywords": []} if query else None,
        "priority": "CORE",
        "sections": [],
        **kw,
    }


def test_checks_remove_what_is_unknown_and_record_it():
    checked = check_points(
        [
            _point(services=["nope", "structured_data"], origins=["r1", "x9"], sections=["p1", "p7"]),
            _point(services=["documents.cfr_procedures"], origins=["s1"]),  # no query: the service goes
            _point(
                services=["documents.cfr_procedures"], search_query="  hold period  ", origins=["a1"], sections=["p2"]
            ),
            _point(search_query="a query with no store"),
            _point(question="  "),
        ],
        REGISTRY,
        origin_ids=("a1", "r1", "s1"),
        section_ids=("p1", "p2"),
        must_cover=("r1", "s1"),
    )
    assert [(p["origins"], p["services"], p["sections"], p["search"]) for p in checked.points] == [
        (("r1",), ("structured_data",), (), None),  # p1 dropped: no procedure search would use it (C4)
        (("a1",), ("documents.cfr_procedures",), ("p2",), {"query": "hold period"}),
        (("r1",), ("structured_data",), (), None),
    ]
    assert [(f.issue, f.ref) for f in checked.findings] == [
        (VerificationIssue.UNKNOWN_SERVICE, "nope"),
        (VerificationIssue.UNKNOWN_ORIGIN, "x9"),
        (VerificationIssue.SECTION_DROPPED, "p1"),
        (VerificationIssue.UNKNOWN_SECTION, "p7"),
        (VerificationIssue.MISSING_QUERY, "documents.cfr_procedures"),
        (VerificationIssue.NOT_COVERED, "s1"),
    ]


# --- end to end, with a fake model ----------------------------------------------------------


def _reply(request):
    if request.task_id in ("c05.review_claim", "c05.review_case"):
        return {"operations": []}  # every draft point kept
    body = json.dumps(request.inputs) + "".join(m.content for m in request.messages)
    if request.task_id == "c05.verify_case":
        return {"points": [_point(origins=["r2", "r3"], services=["historical_calls"]), _point(origins=["s2"])]}
    if "HOLD-RULES" in body:
        return {
            "points": [
                _point(
                    origins=["a1"],
                    services=["structured_data", "documents.cfr_procedures"],
                    search_query="payment hold period",
                    sections=["p2"],
                ),
                _point(origins=["r1", "s1"]),
            ]
        }
    return {"points": [_point(origins=["a4"])]}


async def test_one_case_end_to_end():
    client = FakeModelClient(responder=_reply)
    found = await verify_case(CLAIM_SET, ROUTING, "sha256:" + "b" * 64, CONTEXT, gateway_lm(client, "m"))
    assert [(c.claim_id, c.outcome, c.point_ids) for c in found.claims] == [
        ("c1", ClaimVerificationOutcome.VERIFIED, ("v1", "v2")),
        ("c2", ClaimVerificationOutcome.NO_VERTICAL, ()),
        ("c3", ClaimVerificationOutcome.VERIFIED, ("v3",)),
    ]
    assert [p.scope for p in found.points].count(VerificationScope.CASE) == 2
    assert found.points[0].services == ("structured_data", "documents.cfr_procedures")
    # The fake answers DONE for every point: s1's COMMITMENT wants KEPT and s2's FACT wants TRUE (C7).
    assert [(f.issue, f.ref, f.claim_id) for f in found.findings] == [
        (VerificationIssue.REQUIRED_CHECK_MISSING, "s1", "c1"),
        (VerificationIssue.REQUIRED_CHECK_MISSING, "s2", None),
    ]
    assert found.claims[0].sections_shown == ROUTING.claims[0].sections_seen
    assert (found.verticals_sha256, found.program_version) == (CATALOG.sha256, "verify-2")
    assert sorted(r.task_id for r in client.requests) == [  # each call drafts, then reviews its draft
        "c05.review_case",
        "c05.review_claim",
        "c05.review_claim",
        "c05.verify_case",
        "c05.verify_claim",
        "c05.verify_claim",
    ]
    for r in client.requests:
        assert r.program_id == "c05.verification" and r.redacted
        sent = r.instructions + json.dumps(r.inputs) + "".join(m.content for m in r.messages)
        assert "A1" not in sent and "BOUNDARY-TEXT" not in sent


async def test_a_blocked_answer_fails_the_case():
    def reply(request):
        if request.task_id == "c05.verify_case":
            raise ModelBlockedError("blocked")
        return _reply(request)

    with pytest.raises(ModelBlockedError):
        await verify_case(
            CLAIM_SET, ROUTING, "sha256:" + "b" * 64, CONTEXT, gateway_lm(FakeModelClient(responder=reply), "m")
        )


async def test_stale_routing_is_refused():
    stale = ROUTING.model_copy(update={"claim_set_hash": "c" * 64})
    with pytest.raises(ValueError, match="another claim set"):
        await verify_case(CLAIM_SET, stale, "sha256:" + "b" * 64, CONTEXT, gateway_lm(FakeModelClient(), "m"))


# --- the trial's outputs and the review round trip ------------------------------------------


async def test_trial_writes_sets_and_a_workbook_that_scores(tmp_path):
    from openpyxl import load_workbook

    from cfr_v2.evaluation import STAGES
    from cfr_v2.evaluation.workbook import read
    from cfr_v2.verification import __main__ as trial

    client = FakeModelClient(responder=_reply)
    found = await verify_case(CLAIM_SET, ROUTING, "sha256:" + "b" * 64, CONTEXT, gateway_lm(client, "m"))
    outcomes = [
        trial.Outcome("GC/1", "run-1", CLAIM_SET.model_dump(mode="json"), found),
        trial.Outcome("GC-2", "run-2", error="ModelBlockedError"),
    ]
    metered = SimpleNamespace(calls=3, input_tokens=3000, output_tokens=300)
    lines = trial.summary(outcomes, REGISTRY, metered, 9.0)
    assert lines[0] == "1 cases verified, 1 failed ({'ModelBlockedError': 1})"
    assert "points per routed claim: 2, mean 1.50, median 1.5, p90 2, max 2" in lines
    assert "points per case-level check: 1, mean 2.00, median 2, p90 2, max 2" in lines
    assert any(line.startswith("points naming only services not connected yet: 4 of 5") for line in lines)

    path = trial.write_outputs(
        outcomes, tmp_path, [("Stage", "Verification (C05)")], [s.service_id for s in REGISTRY.services]
    )
    assert json.loads((tmp_path / "sets" / "GC_1.json").read_text())["case_id"] == "GC-1"

    book = load_workbook(path)
    points, claims = book["points"], book["claims"]
    head = [c.value for c in points[1]]
    rows = [dict(zip(head, (c.value for c in r), strict=True)) for r in points.iter_rows(min_row=2)]
    assert [(r["Claim"], r["Point"]) for r in rows] == [
        ("C1: STATEMENT-c1", "v1"),
        ("C1: STATEMENT-c1", "v2"),
        ("C3: STATEMENT-c3", "v3"),
        ("Case-level check", "v4"),
        ("Case-level check", "v5"),
    ]
    assert rows[0]["Services"] == "structured_data (not connected)\ndocuments.cfr_procedures"
    assert rows[0]["Sections"] == "P: T2, p. 2" and rows[0]["From"] == "a1 (allegation): TEXT-a1"
    # verify-2's columns: what settles the point (LDR-0052)
    assert (rows[0]["Check"], rows[0]["Priority"], rows[0]["Expected evidence"]) == (
        "DONE (fact)",
        "CORE",
        "the account's records",
    )
    assert rows[0]["Search query"] == "payment hold period" and rows[0]["Keywords"] is None
    chead = [c.value for c in claims[1]]
    crows = [dict(zip(chead, (c.value for c in r), strict=True)) for r in claims.iter_rows(min_row=2)]
    assert [(r["Claim"], r["Points"]) for r in crows] == [
        ("C1: STATEMENT-c1", 2),
        ("C3: STATEMENT-c3", 1),
        ("Case-level check", 2),
    ]
    assert crows[0]["Linked items"] == "r1 (request): REQ-r1\ns1 (statement): SAID-s1"
    assert crows[0]["Corrections"] == "A linked item lacks its own check (s1)"
    assert "r2 (request): REQ-r2 [from a claim no vertical reviews]" in crows[2]["Linked items"]

    # A reviewer's answers.
    col = {h: i + 1 for i, h in enumerate(head)}
    for line, useful, services in ((2, "Y", "Y"), (3, "Partly", "N"), (4, "N", "Y"), (5, "Y", "Partly")):
        points.cell(line, col["Useful? (Y/Partly/N)"], useful)
        points.cell(line, col["Services right? (Y/Partly/N)"], services)
    points.cell(3, col["Missing service"], "historical_calls")
    ccol = {h: i + 1 for i, h in enumerate(chead)}
    for line, complete, missed in ((2, "N", 2), (3, "Y", 0), (4, "Y", 0)):
        claims.cell(line, ccol["Points complete? (Y/N)"], complete)
        claims.cell(line, ccol["Missed checks"], missed)
    claims.cell(2, ccol["What's missing"], "MISSING-TEXT")
    book.save(path)

    stage = STAGES["verification"]
    review = read(path, stage.sheets())
    assert review.problems == []
    report = stage.score(review)
    assert report.headline.hits == 2.5 and report.headline.n == 4  # Y, Partly, N, Y
    tables = {t.title: t for t in report.tables}
    complete = dict(tables["Completeness"].rows)
    assert complete["Missed checks, total"] == 2
    assert complete["Estimated recall"].hits == 2.5 and complete["Estimated recall"].n == 4.5
    services = {r[0]: r for r in tables["Services"].rows}
    assert services["historical_calls"][3] == 1
    sizes = {r[0]: r for r in tables["Points per claim (no review needed)"].rows}
    assert sizes["All claims"][1:] == (2, 1.5, 1.5, 2, 2) and sizes["Case-level check"][5] == 2
    assert "MISSING-TEXT" not in json.dumps(report.json())  # reviewers' text stays in the xlsx copy
    assert [t.title for t in report.texts] == ["Points marked not useful", "What's missing"]
    assert {r[0]: r[1] for r in tables["By check"].rows} == {"DONE (fact)": 4}
    assert {r[0]: r[1] for r in tables["By priority"].rows} == {"CORE": 4}


def test_a_shared_point_is_one_row_marked_for_its_other_claims_and_counts_for_each():
    """LDR-0052 §5.4 C5: a point merged across claims has one points row, under its own claim, that
    names the others; each claim's row counts it."""
    from datetime import datetime

    from cfr_v2.evaluation.source import Run
    from cfr_v2.evaluation.verification import verification_rows

    run = Run(case_run_id="run-1", case_no="K-1", admitted=datetime(2026, 12, 1))
    pass2 = {
        "allegations": [{"allegation_id": "a1", "text": "x"}, {"allegation_id": "a2", "text": "y"}],
        "claims": [
            {"claim_id": "c1", "statement": "one", "allegation_ids": ["a1"]},
            {"claim_id": "c2", "statement": "two", "allegation_ids": ["a2"]},
        ],
    }
    verification = {
        "claims": [
            {"claim_id": "c1", "outcome": "VERIFIED", "vertical_id": "V", "point_ids": ["v1"]},
            {"claim_id": "c2", "outcome": "VERIFIED", "vertical_id": "W", "point_ids": ["v1", "v2"]},
        ],
        "points": [
            {"point_id": "v1", "claim_id": "c1", "shared_with": ["c2"], "question": "q1", "services": []},
            {"point_id": "v2", "claim_id": "c2", "question": "q2", "services": [], "search": {"query": "s"}},
        ],
    }
    rows = list(verification_rows(run, pass2, verification))
    points = [r.values for r in rows if r.sheet == "points"]
    assert [(v[1], v[3]) for v in points] == [("C1: one", "v1\nalso C2"), ("C2: two", "v2")]  # Claim stays plain
    assert points[1][8] == "s"  # a verify-2 search shows its query
    claims = [r.values for r in rows if r.sheet == "claims"]
    assert [(v[1], v[4]) for v in claims] == [("C1: one", 1), ("C2: two", 2)]


def test_a_search_is_cut_to_its_limits_and_the_cut_recorded():
    from cfr_v2.verification.build import search_of

    long = " ".join(f"w{i}" for i in range(40))
    found, trimmed = search_of(
        {
            "search": {
                "query": long,
                "low_level_keywords": ["a", " a ", "", "b", "c", "d", "e", "f", "g"],
                "high_level_keywords": ["x"],
            }
        }
    )
    assert trimmed and len(found["query"].split()) == 30
    assert found["low_level_keywords"] == ("a", "b", "c", "d", "e", "f") and found["high_level_keywords"] == ("x",)
    assert search_of({"search_query": " hold period "}) == ({"query": "hold period"}, False)  # verify-1
    assert search_of({"search": {"query": "  "}}) == (None, False)
    checked = check_points(
        [_point(services=["documents.cfr_procedures"], search={"query": long}, origins=["a1"])],
        REGISTRY,
        origin_ids=("a1",),
    )
    assert [f.issue for f in checked.findings] == [VerificationIssue.QUERY_TRIMMED]
    assert len(checked.points[0]["search"]["query"].split()) == 30


def test_a_workbook_exported_before_verify_2s_columns_still_reads(tmp_path):
    """The Check, Priority, Expected evidence and Keywords columns are optional: an older export,
    fingerprinted without them, uploads with nothing reported as edited."""
    from datetime import datetime

    from openpyxl import load_workbook

    from cfr_v2.evaluation import STAGES
    from cfr_v2.evaluation.source import Run
    from cfr_v2.evaluation.verification import verification_rows
    from cfr_v2.evaluation.workbook import Row, read, write

    client = FakeModelClient(responder=_reply)
    found = asyncio.run(verify_case(CLAIM_SET, ROUTING, "sha256:" + "b" * 64, CONTEXT, gateway_lm(client, "m")))
    stage = STAGES["verification"]
    new = {"Check", "Priority", "Expected evidence", "Keywords"}
    sheets = stage.sheets()
    old = tuple(
        type(sheet)(sheet.name, tuple(c for c in sheet.columns if c.header not in new), sheet.key, sheet.retired)
        for sheet in sheets
    )
    dropped = {
        sheet.name: {i for i, c in enumerate(sheet.results) if c.header in new} for sheet in sheets
    }  # the cells the earlier version didn't write
    run = Run("run-1", "GC-1", datetime(2026, 12, 1))
    rows = [
        Row(r.sheet, tuple(v for i, v in enumerate(r.values) if i not in dropped[r.sheet]), r.stamp)
        for r in verification_rows(run, CLAIM_SET.model_dump(mode="json"), found.model_dump(mode="json"), "run-1 ")
    ]
    path = tmp_path / "old.xlsx"
    write(path, old, rows, lambda: [("Stage", "Verification (C05)")])
    assert not new & {c.value for c in load_workbook(path)["points"][1]}
    review = read(path, sheets)
    assert review.problems == []
