"""Cases and releases (LDR-0023 step 4) without a database: the INTERNAL-only reader, Grafana links,
the releases read from the registry, and the pages when Postgres is down."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from cfr_v2.artifacts import InMemoryArtifactStore
from cfr_v2.console import cases
from cfr_v2.console.app import create_app
from cfr_v2.console.settings import ConsoleSettings, write_env_value
from cfr_v2.contracts import Classification
from cfr_v2.registry import ReleaseRegistry
from cfr_v2.results import NotShown, ResultReader, Withheld
from cfr_v2.results.reader import CLASSIFICATIONS_SQL

REPO = Path(__file__).resolve().parents[3]
AT = datetime(2026, 11, 12, 9, 0, tzinfo=UTC)


def _run(*refs: str, traceparent: str | None = None) -> cases.CaseRun:
    row = cases.CaseRow("run-1", "SYN11", "cfr-v2-phase-l", "cfr-v2-phase-l@abc", "batch", "PLAN_READY", AT, AT)
    stage = cases.StageResult("c02.pass2", "pass2-1", "SUCCEEDED", None, refs, AT)
    job = cases.WorkflowJob("SUCCEEDED", 1, 3, None, None, cases.trace_id(traceparent), AT)
    return cases.CaseRun(row, (cases.Event("ADMITTED", AT, {}),), (stage,), job)


def test_grafana_links_open_the_runs_trace_and_logs():
    run = _run(traceparent="00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01")
    assert (
        cases.trace_id("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01") == "0af7651916cd43dd8448eb211c80319c"
    )
    assert cases.trace_id(None) is None and cases.trace_id("garbage") is None
    trace = urlsplit(cases.trace_url("http://localhost:3000/", run))
    assert trace.path == "/explore"
    pane = json.loads(parse_qs(trace.query)["panes"][0])["a"]
    assert pane["datasource"] == "tempo" and pane["queries"][0]["query"] == "0af7651916cd43dd8448eb211c80319c"
    assert int(pane["range"]["from"]) < int(AT.timestamp() * 1000) < int(pane["range"]["to"])
    logs = json.loads(parse_qs(urlsplit(cases.logs_url("http://localhost:3000", run)).query)["panes"][0])["a"]
    assert logs["queries"][0]["expr"] == '{service_name=~"cfr.*"} | trace_id="0af7651916cd43dd8448eb211c80319c"'
    assert cases.trace_url("http://g", _run()) is None and cases.logs_url("http://g", _run()) is None


def test_releases_come_from_the_registry_and_the_database(tmp_path):
    releases, error = cases.read_releases(REPO / "registry", None)
    assert error is None
    phase_e = next(r for r in releases if r.release_id == "cfr-v2-phase-l")
    assert phase_e.manifest is not None and phase_e.mismatches == []  # it matches this code
    phase_b = next(r for r in releases if r.release_id == "cfr-v2-phase-b")
    assert phase_b.mismatches  # older stage versions

    (tmp_path / "releases").mkdir()
    (tmp_path / "releases" / "broken.yaml").write_text("release_id: [")
    rows = [("gone", "gone@111111111111", AT, 4), ("broken", "broken@222222222222", AT, 0)]
    found, error = cases.read_releases(tmp_path, lambda: rows)
    by_id = {r.release_id: r for r in found}
    assert by_id["broken"].problem == "broken.yaml: while parsing a flow node"
    assert by_id["gone"].manifest is None and by_id["gone"].runs == 4

    def down():
        raise ConnectionError("db.internal.example:5432 refused")

    found, error = cases.read_releases(tmp_path, down)
    assert error == "ConnectionError"  # the type, never the message


@pytest.fixture
def client(tmp_path):
    env = dict(os.environ) | {
        "CFR_RELEASE_ID": "cfr-v2-phase-l",
        "CFR_STATE_DATABASE_URL": "postgresql://x@127.0.0.1:1/x",
    }
    app = create_app(ConsoleSettings(repo_root=REPO, workspace=tmp_path, env=env))
    return TestClient(app, base_url="http://127.0.0.1:8765")


def test_the_pages_say_when_the_database_is_down(client):
    page = client.get("/cases?state=ROUTING&q=SYN")
    # refused, or timed out: WSL drops a connection to a closed port instead of refusing it
    shown = ("Can't read the state database (OperationalError)", "Can't read the state database (ConnectionTimeout)")
    assert page.status_code == 200 and any(s in page.text for s in shown)
    assert 'value="SYN"' in page.text and 'name="state" value="ROUTING" checked' in page.text
    releases = client.get("/releases")
    assert releases.status_code == 200 and "Can't read the state database" in releases.text
    assert 'id="cfr-v2-phase-l"' in releases.text and "New cases use it" in releases.text
    assert "Matches this code" in releases.text and "this code runs pass1-2" in releases.text  # an older release
    assert client.get("/cases/run-1").status_code == 503


# --- the case page, with results shaped like the real stages' -----------------------------------

PASS1 = {
    "allegations": [{"text": "Charged a late fee after paying on time", "kind": "FACT", "scope": "CARD_ACCOUNT"}],
    "requests": [{"text": "Refund the fee", "request_type": "REFUND"}],
    "agent_statements": [{"text": "Said the payment posted late", "kind": "EXPLANATION"}],
    "dropped": [{"item_list": "allegations", "index": 1, "reason": "NO_SPAN"}],
}
PASS2 = {
    "claims": [
        {
            "claim_id": "c1",
            "statement": "A late fee was charged although the payment was on time",
            "grounding_status": "GROUNDED",
            "account_refs": ["A1"],
            "account_resolution": "RESOLVED",
            "event_window_start": "2026-09-01",
            "event_window_end": "2026-09-30",
            "evidence_needs": [{"description": "Payment posting date", "source_type": "payments_and_balance"}],
        }
    ],
    "findings": [{"issue": "UNCOVERED_ALLEGATION", "ref": "a2"}],
    "baseline_profile_ref": "sha256:" + "b" * 64,
    "case_received_date": "2026-10-02",
}
BASELINE = {
    "query_version": "lumi-baseline-1",
    "temporal_quality": "CURRENT_ONLY",
    "accounts": [
        {"account_ref": "A1", "is_case_account": True, "product": "Platinum Card", "status_at_case": "Active"},
        {"account_ref": "A2", "is_case_account": False, "product": "Gold Card", "holder": "Other cardholder"},
    ],
}
C03 = {"status": "SELECTED", "claim_id": "c1", "rationale": "The fee is what the customer wants put right."}
C04 = {
    "claims": [
        {
            "claim_id": "c1",
            "outcome": "ROUTED",
            "candidates": [
                {
                    "vertical_id": "fees_and_interest",
                    "confidence": 0.82,
                    "source": "MODEL",
                    "rationale": "A disputed late fee.",
                    "procedures": [
                        {"file_name": "Fees.pdf", "section_title": "Late fees", "page_start": 4, "page_end": 5}
                    ],
                }
            ],
            "sections_seen": [{"file_name": "Fees.pdf"}],
        }
    ],
}
RESULTS = {
    "c02.pass1": PASS1,
    "c02.pass2": PASS2,
    "c03.primary_selection": C03,
    "c04.routing": C04,
    "c05.planning": {"placeholder": True},
}


def fake_case(traceparent: str | None = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01") -> cases.CaseRun:
    row = cases.CaseRow("run-1", "SYN11", "cfr-v2-phase-l", "cfr-v2-phase-l@abc", "batch", "PLAN_READY", AT, AT)
    stages = tuple(
        cases.StageResult(task, "v1", "SUCCEEDED", None, (f"sha256:{n:064x}",), AT) for n, task in enumerate(RESULTS)
    )
    events = tuple(
        cases.Event(s, AT, {"attempt": 1} if s == "ROUTING" else {})
        for s in ("ADMITTED", "UNDERSTANDING", "SELECTING", "ROUTING", "PLANNING", "PLAN_READY")
    )
    job = cases.WorkflowJob("SUCCEEDED", 1, 3, None, None, cases.trace_id(traceparent), AT)
    return cases.CaseRun(row, events, stages, job)


def serve_fake_case(monkeypatch, run: cases.CaseRun, withheld: str = "c02.pass2") -> None:
    """The case page's reads, answered from ``RESULTS``; ``withheld`` is refused as RESTRICTED."""
    by_ref = {s.refs[0]: s.task for s in run.stages}

    def result(reader, case, ref):
        if by_ref[ref] == withheld:
            raise NotShown(ref)
        return json.dumps(RESULTS[by_ref[ref]]).encode()

    monkeypatch.setattr(cases, "read_case", lambda db, case_run_id: run if case_run_id == run.row.case_run_id else None)
    monkeypatch.setattr(ResultReader, "result", result)
    monkeypatch.setattr(ResultReader, "baseline", lambda reader, case, pass2: json.dumps(BASELINE).encode())


def test_the_case_page_shows_each_stages_result(client, monkeypatch):
    client.app.state.store = InMemoryArtifactStore()  # no S3 settings here
    serve_fake_case(monkeypatch, fake_case(), withheld="none")
    page = client.get("/cases/run-1").text
    for text in (
        "Charged a late fee after paying on time",  # Pass 1
        "1 item dropped by the checks",
        "Payment posting date",  # Pass 2
        "Corrected by the checks: Uncovered allegation.",
        "The fee is what the customer wants put right.",  # C03, with the claim's statement
        "fees_and_interest",  # C04
        "82%",
        "Late fees",
        "A placeholder: this stage isn",  # C05
        "/explore?schemaVersion=1",  # Grafana
        "attempt: 1",  # an event's detail
    ):
        assert text in page, text
    assert page.count("A late fee was charged although the payment was on time") == 4  # Pass 2, its JSON, C03, C04


C05_VERIFICATION = {
    "claims": [{"claim_id": "c1", "outcome": "VERIFIED", "vertical_id": "HOLD", "point_ids": ["v1"]}],
    "points": [
        {
            "point_id": "v1",
            "claim_id": "c1",
            "question": "POINT-ONE posted before the due date?",
            "proposition": "AGENT-SAID it posted on time",
            "services": ["structured_data", "documents.cfr_procedures"],
        },
        {
            "point_id": "v2",
            "claim_id": None,
            "question": "POINT-TWO was the callback made?",
            "proposition": None,
            "services": ["historical_calls"],
        },
    ],
    "case_level_items": [{"origin": "r1", "reason": "UNLINKED", "claim_ids": []}],
    "findings": [{"issue": "NOT_COVERED", "ref": "s1", "claim_id": "c1"}],
}


def _task(node_id, kind, claim_id=None, **more):
    return {
        "node_id": node_id,
        "kind": kind,
        "claim_id": claim_id,
        "capability_id": more.pop("service", "c08.coverage"),
        "runnable": True,
        "point_ids": [],
        "injected_by_controller": False,
        **more,
    }


C05_PLANNING = {
    "plan": {
        "nodes": [
            _task(
                "retrieve.c1.structured_data",
                "RETRIEVAL",
                "c1",
                service="structured_data",
                runnable=False,
                point_ids=["v1"],
                vertical_id="HOLD",
            ),
            _task(
                "retrieve.c1.documents.cfr_procedures",
                "RETRIEVAL",
                "c1",
                service="documents.cfr_procedures",
                point_ids=["v1"],
                vertical_id="HOLD",
            ),
            _task("coverage.c1", "COVERAGE", "c1", vertical_id="HOLD"),
            _task(
                "retrieve.case.historical_calls",
                "RETRIEVAL",
                service="historical_calls",
                runnable=False,
                point_ids=["v2"],
            ),
            _task("coverage.case", "COVERAGE", injected_by_controller=True),
            _task("reconcile", "RECONCILIATION"),
        ],
        "runnable_retrievals": 1,
    },
    "report": {"valid": True, "injected_node_ids": ["coverage.case"], "warnings": [{"message": "BUDGET-WARNING"}]},
}


def test_the_case_page_shows_c05s_points_and_plan(client, monkeypatch):
    client.app.state.store = InMemoryArtifactStore()
    monkeypatch.setitem(RESULTS, "c05.verification", C05_VERIFICATION)
    monkeypatch.setitem(RESULTS, "c05.planning", C05_PLANNING)
    serve_fake_case(monkeypatch, fake_case(), withheld="none")
    page = client.get("/cases/run-1").text
    for text in (
        "C05 verification",
        "POINT-ONE posted before the due date?",
        '<p class="tags">Tests: AGENT-SAID it posted on time</p>',
        '<span class="vertical">CASE-LEVEL CHECK</span>',
        "POINT-TWO was the callback made?",
        'Corrected by the checks: Not covered <span class="mono">s1</span>.',
        "6 tasks · 3 retrievals, 1 can run now",
        '<span class="mono">documents.cfr_procedures</span> <span class="badge information">Can run</span>',
        '<span class="mono">structured_data</span> <span class="badge">Not connected yet</span>',
        'Added by the controller: <span class="mono">coverage.case</span>.',
        "BUDGET-WARNING",
        "Then one conduct check (not built yet).",
    ):
        assert text in page, text
    # each point is its own accordion: closed, its id and services with the question as a preview
    assert '<details class="point-fold"><summary><span class="point-title"><span class="mono">v1</span>' in page
    assert 'aria-hidden="true">POINT-ONE posted before the due date?</span></summary>' in page
    assert page.count('class="vertical">CASE-LEVEL CHECK</span>') == 2  # verification and the plan
    assert "from before C05" not in page  # Pass 2's own points are retired once C05 has run
    plan = cases.plan_view(RESULTS)
    assert [b.claim_id for b in plan.branches] == ["c1", None]  # the case-level check last
    assert [p["point_id"] for p in plan.branches[1].points] == ["v2"]
    assert cases.plan_view({"c05.planning": {"placeholder": True}}) is None
    shared = {
        "c05.planning": {
            "plan": {
                "nodes": [
                    {"node_id": "retrieve.c1.documents.chc", "kind": "RETRIEVAL", "claim_id": "c1"},
                    {"node_id": "coverage.c2", "kind": "COVERAGE", "claim_id": "c2"},
                ]
            }
        },
        "c05.verification": {"points": [{"point_id": "v1", "claim_id": "c1", "shared_with": ["c2"]}]},
    }
    shared["c05.planning"]["plan"]["nodes"][0]["point_ids"] = ["v1"]
    branches = {b.claim_id: b for b in cases.plan_view(shared).branches}
    # ... and so does its retrieval, which runs once under the claim that owns it
    assert [n["node_id"] for n in branches["c2"].retrievals] == ["retrieve.c1.documents.chc"]
    by_claim = {c: [p["point_id"] for p in b.points] for c, b in branches.items()}
    assert by_claim == {"c1": ["v1"], "c2": ["v1"]}  # a shared point shows under each claim it serves


def test_the_long_parts_of_a_result_are_accordions_closed_by_default(client, monkeypatch):
    """Pass 1's groups, Pass 2's verification points per claim, and C04's reasoning and sections fold away,
    leaving the claims and the verticals in view."""
    import re

    client.app.state.store = InMemoryArtifactStore()
    serve_fake_case(monkeypatch, fake_case(), withheld="none")
    page = client.get("/cases/run-1").text
    folds = re.findall(r'<details class="fold[^"]*"( open)?><summary>(.*?)</summary>', page, flags=re.DOTALL)
    summaries = [" ".join(re.sub(r"<[^>]+>", " ", text).split()) for _, text in folds]
    assert summaries == [
        "Allegations 1",  # Pass 1: Panel accordions
        "Requests 1",
        "Agent statements 1",
        "Customer data 2 accounts",  # Pass 2: what it was given
        "Show Hide Pass 2&#39;s verification points, from before C05 (1)",  # Text accordions; no C05 result here
        "Show Hide reasoning",  # C04, under the vertical
        "Show Hide sections it relied on (1)",
        "Show Hide all sections it was shown (1)",
    ]
    assert not any(opened for opened, _ in folds)  # closed until asked
    # what stays in view: the claim, its tags, and the vertical with its confidence
    assert re.search(
        r"Grounded · account <span class=\"nowrap\">A1 · Platinum Card, the case account</span>.*?"
        r"<details class=\"fold\"><summary><span class=\"when-closed\">Show</span>",
        page,
        re.DOTALL,
    )
    assert re.search(
        r'<span class="vertical">fees_and_interest</span>.*?82%.*?</span> reasoning</summary>', page, re.DOTALL
    )


def test_a_withheld_result_says_why_and_a_run_without_a_trace_has_no_links(client, monkeypatch):
    client.app.state.store = InMemoryArtifactStore()  # no S3 settings here
    serve_fake_case(monkeypatch, fake_case(traceparent=None), withheld="c02.pass2")
    page = client.get("/cases/run-1").text
    assert "It isn&#39;t INTERNAL, so the console doesn&#39;t show it." in page
    assert "No trace was recorded" in page and "/explore?" not in page
    assert client.get("/cases/other").status_code == 404


def test_stage_statuses_use_the_one_vocabulary():
    def stage(status):
        return cases.StageResult("c02.pass1", "v", status, None, (), AT)

    assert [(stage(s).pill, stage(s).status_label) for s in ("SUCCEEDED", "FAILED_RETRYABLE", "CANCELLED")] == [
        ("done", "done"),
        ("failed", "failed, to retry"),
        ("waiting", "cancelled"),
    ]


# --- making a release current --------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A copy of the registry, with a .env so it can be written, and the current release's snapshot
    standing in as imported into the stores database (the Postgres check is the DB tests')."""
    root = tmp_path / "repo"
    shutil.copytree(REPO / "registry", root / "registry")
    (root / ".env").write_text("# settings\nexport CFR_RELEASE_ID=cfr-v2-phase-b  # old\nCFR_OTHER=1\n")
    snapshot = ReleaseRegistry(root / "registry").load("cfr-v2-phase-l").procedure_snapshot
    monkeypatch.setattr(cases, "procedure_store_problem", lambda ref, env: None if ref == snapshot else "no store")
    chc = ReleaseRegistry(root / "registry").load("cfr-v2-phase-l").chc_snapshot
    monkeypatch.setattr(cases, "chc_store_problem", lambda ref, env: None if ref == chc else "no store")
    return root


def test_a_ready_release_can_be_made_current(repo, monkeypatch):
    monkeypatch.delenv("CFR_LIGHTRAG_WORKDIR", raising=False)
    settings = ConsoleSettings.load(repo, workspace=repo / "var")
    app = create_app(settings)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    page = client.get("/releases").text
    assert '<form method="post" action="/releases/cfr-v2-phase-l/current"' in page
    assert "Can't be made current: its stage versions don&#39;t match this code" in page  # phase-b
    assert 'action="/releases/cfr-v2-phase-b/current"' not in page

    assert client.post("/releases/cfr-v2-phase-l/current").status_code == 403  # no CSRF token
    sent = client.post("/releases/cfr-v2-phase-l/current", data={"csrf": app.state.csrf}, follow_redirects=False)
    assert sent.status_code == 303 and sent.headers["location"] == "/releases#cfr-v2-phase-l"
    assert (repo / ".env").read_text() == "# settings\nexport CFR_RELEASE_ID=cfr-v2-phase-l\nCFR_OTHER=1\n"
    assert settings.release_id == "cfr-v2-phase-l" and app.state.runner.env["CFR_RELEASE_ID"] == "cfr-v2-phase-l"
    assert "New cases use it" in client.get("/releases").text

    refused = client.post("/releases/cfr-v2-phase-b/current", data={"csrf": app.state.csrf})
    assert refused.status_code == 409 and "don't match this code" in refused.json()["detail"]
    assert client.post("/releases/nope/current", data={"csrf": app.state.csrf}).status_code == 404
    assert "CFR_RELEASE_ID=cfr-v2-phase-l" in (repo / ".env").read_text()  # unchanged by the refusals


def test_a_release_whose_snapshot_has_no_store_is_not_made_current(repo):
    releases, _ = cases.read_releases(repo / "registry", None)
    phase_i = next(r for r in releases if r.release_id == "cfr-v2-phase-l")
    assert cases.blockers(phase_i, repo, {}) == []
    missing = "no store cfr_procedures_9fa877e86ea9 for snapshot …: import its folder"
    assert cases.blockers(phase_i, repo, {}, store_problem=lambda ref: missing) == [
        f"its procedure snapshot's store isn't ready: {missing}"
    ]
    # ... and its CHC store, for a release that retrieves; phase J doesn't, so it isn't asked
    assert cases.blockers(phase_i, repo, {}, chc_problem=lambda ref: "not complete") == [
        "its CHC snapshot's store isn't ready: not complete"
    ]
    j = next(r for r in releases if r.release_id == "cfr-v2-phase-j")
    assert not any("CHC" in b for b in cases.blockers(j, repo, {}, chc_problem=lambda ref: "not complete"))


def test_the_env_file_keeps_every_other_line(tmp_path):
    path = tmp_path / ".env"
    write_env_value(path, "CFR_RELEASE_ID", "a")  # no file yet
    assert path.read_text() == "CFR_RELEASE_ID=a\n"
    path.write_text("A=1\n# CFR_RELEASE_ID=commented\nCFR_RELEASE_ID=b\nB='x y'\n")
    write_env_value(path, "CFR_RELEASE_ID", "c")
    assert path.read_text() == "A=1\n# CFR_RELEASE_ID=commented\nCFR_RELEASE_ID=c\nB='x y'\n"
    for bad in ("a b", "a\nB=1", "$(x)", ""):
        with pytest.raises(ValueError, match="not a plain value"):
            write_env_value(path, "CFR_RELEASE_ID", bad)


def test_a_new_release_is_written_from_the_releases_page(repo, monkeypatch):
    monkeypatch.delenv("CFR_LIGHTRAG_WORKDIR", raising=False)
    settings = ConsoleSettings.load(repo, workspace=repo / "var")
    app = create_app(settings)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    snapshot = "sha256:" + "b" * 64
    page = client.get(f"/releases?snapshot={snapshot}").text
    assert 'id="new-release"' in page and f'value="{snapshot}"' in page  # from a finished build's next step
    verticals = ReleaseRegistry(repo / "registry").load("cfr-v2-phase-l").routing_verticals
    form = {
        "csrf": app.state.csrf,
        "base": "cfr-v2-phase-l",
        "release_id": "cfr-v2-phase-n",
        "procedure_snapshot": "__other__",
        "procedure_snapshot_other": snapshot,
        "routing_verticals": verticals,
        "chc_snapshot": "__other__",
        "chc_snapshot_other": "sha256:" + "c" * 64,
    }
    assert (
        f'value="{form["chc_snapshot_other"]}"'
        in client.get(f"/releases?chc_snapshot={form['chc_snapshot_other']}").text
    )  # from a finished CHC build's next step
    sent = client.post("/releases/new", data=form, follow_redirects=False)
    assert sent.status_code == 303 and sent.headers["location"].startswith("/releases?written=cfr-v2-phase-n&base=")
    assert ReleaseRegistry(repo / "registry").load("cfr-v2-phase-n").procedure_snapshot == snapshot
    assert ReleaseRegistry(repo / "registry").load("cfr-v2-phase-n").chc_snapshot == form["chc_snapshot_other"]
    shown = client.get(sent.headers["location"]).text
    assert 'Wrote <span class="mono">registry/releases/cfr-v2-phase-n.yaml</span>' in shown
    assert "procedure_snapshot" in shown and "git add registry/releases/cfr-v2-phase-n.yaml" in shown
    # its snapshot has no store here, so it can't be made current yet
    assert "Can&#39;t be made current" in shown or "Can't be made current" in shown

    again = client.post("/releases/new", data=form)
    assert again.status_code == 422 and "cfr-v2-phase-n already exists" in again.text
    assert f'value="{snapshot}"' in again.text  # the typed ref is kept
    assert client.post("/releases/new", data={k: v for k, v in form.items() if k != "csrf"}).status_code == 403


def test_a_next_step_opens_its_form_filled_in(repo, monkeypatch):
    settings = ConsoleSettings.load(repo, workspace=repo / "var")
    client = TestClient(create_app(settings), base_url="http://127.0.0.1:8765")
    snapshot = "sha256:" + "c" * 64
    page = client.get(f"/stores/procedures?fill=stores.build&snapshot={snapshot}").text
    assert 'id="stores.build" open' in page and f'value="{snapshot}"' in page
    assert 'value="16"' in page  # the other fields keep their defaults
    assert client.get("/stores/procedures?fill=routing.publish").status_code == 404  # another area's command


# --- Pass 2's customer data (LDR-0037) -----------------------------------------------------------


def test_pass2_shows_the_customer_data_it_was_given_and_which_claims_used_it(client, monkeypatch):
    client.app.state.store = InMemoryArtifactStore()
    serve_fake_case(monkeypatch, fake_case(), withheld="none")
    page = client.get("/cases/run-1").text
    for text in (
        "Customer accounts Pass 2 was given",
        "the case received date (2026-10-02)",
        "current data, not history",
        '<th scope="col"><span class="mono">A1</span><span class="badge information">Case account</span></th>',
        "Platinum Card",
        "Other cardholder",  # a field only one account has still gets its column
        '<th scope="row">Status at case</th>',
    ):
        assert text in page, text
    assert ">Co-brand</th>" not in page  # no account has one: no empty row
    assert '<th scope="row">Claims naming it</th><td>1</td><td>—</td>' in page  # A1 by one claim, A2 by none


def test_a_case_without_a_baseline_says_so(client, monkeypatch):
    client.app.state.store = InMemoryArtifactStore()
    pass2 = {k: v for k, v in PASS2.items() if k != "baseline_profile_ref"} | {
        "claims": [
            PASS2["claims"][0] | {"account_refs": [], "account_resolution": "NONE", "grounding_status": "PARTIAL"}
        ]
    }
    monkeypatch.setitem(RESULTS, "c02.pass2", pass2)
    serve_fake_case(monkeypatch, fake_case(), withheld="none")
    page = client.get("/cases/run-1").text
    assert "No customer accounts were found for this case at admission" in page
    assert "Partial · no account named" in page


# --- the list's filters (LDR-0037) -------------------------------------------------------------


def test_filters_keep_only_values_on_offer():
    f = cases.CaseFilters.parse({
        "q": " SYN ", "state": "DROP TABLE", "transcript": "absent", "baseline": "maybe", "failed_at": "c04.routing",
        "claims_min": "5", "claims_max": "2", "primary": "AMBIGUOUS", "grounding": "x", "account": "NONE",
        "admitted_from": "2026-11-20", "admitted_to": "2026-11-01", "vertical": "fees_and_interest",
    })  # fmt: skip
    assert (f.q, f.state, f.transcript, f.baseline, f.failed_at) == ("SYN", (), "absent", None, "c04.routing")
    assert (f.claims_min, f.claims_max) == (2, 5)  # swapped into order
    assert (str(f.admitted_from), str(f.admitted_to)) == ("2026-11-01", "2026-11-20")
    assert (f.primary, f.grounding, f.account, f.vertical) == ("AMBIGUOUS", None, "NONE", ("fees_and_interest",))
    assert f.on_results and f.more == 7 and f.active
    assert [label for label, _ in f.chips()] == [
        "Admitted 2026-11-01 to 2026-11-20",
        "Without a transcript",
        "Failed at C04 routing",
        "2 to 5 claims",
        "Primary claim: ambiguous",
        "Vertical: fees_and_interest",
        "A claim: no account named",
    ]
    assert cases.CaseFilters.parse({"claims_min": "-1", "claims_max": "abc"}).on_results is False
    assert cases.CaseFilters.parse({"claims_min": "3", "claims_max": "3"}).chips()[0][0] == "3 claims"
    assert cases.CaseFilters.parse({"claims_min": "2"}).chips()[0][0] == "2 or more claims"


def test_result_filters_need_the_stages_result():
    facts = {
        "c02.pass2": {"claims": 3, "grounding": ["GROUNDED", "PARTIAL"], "accounts": ["RESOLVED"]},
        "c03.primary_selection": {"primary": "SELECTED"},
        "c04.routing": {"verticals": ["fees_and_interest", "UNMAPPED"]},
    }

    def keeps(**kw):
        return cases.CaseFilters.parse(kw).matches(facts)

    assert keeps(claims_min="2", claims_max="3") and not keeps(claims_min="4") and not keeps(claims_max="2")
    assert keeps(grounding="PARTIAL") and not keeps(grounding="UNGROUNDED")
    assert keeps(account="RESOLVED") and not keeps(account="CANDIDATES")
    assert keeps(primary="SELECTED") and not keeps(primary="AMBIGUOUS")
    assert keeps(vertical="UNMAPPED") and keeps(vertical="cards,UNMAPPED") and not keeps(vertical="cards")
    assert not cases.CaseFilters.parse({"claims_min": "0"}).matches({})  # no Pass 2 result: can't match


class ListDb:
    """Answers the list query with fixed rows, and records the parameters it was given."""

    def __init__(self, rows):
        self.rows, self.params = rows, None

    @contextmanager
    def transaction(self):
        db = self

        class Tx:
            def all(self, sql, params=None):
                assert sql == cases.CASES_SQL
                db.params = params
                return db.rows[: params["limit"]] if params["limit"] else db.rows

        yield Tx()


def _listed(n: int, claims: int) -> tuple:
    refs = (f"sha256:{n:064x}", None, None)
    return (f"run-{n}", f"SYN{n}", "cfr-v2-phase-l", "cfr-v2-phase-l@abc", "batch", "PLAN_READY", AT, AT, *refs)


def test_the_list_pages_in_sql_until_a_result_filter_is_on(tmp_path):
    from cfr_v2.console.facts import FactIndex

    rows = [_listed(n, claims=n % 4) for n in range(1, 121)]
    index = FactIndex(tmp_path / "facts.sqlite")
    index.put(
        (r[8], "c02.pass2", {"claims": n % 4}) for n, r in enumerate(rows, start=1) if n <= 100
    )  # 20 not read yet
    db = ListDb(rows)

    page = cases.list_cases(db, release="cfr-v2-phase-l", filters=cases.CaseFilters(), facts=index)
    assert db.params["limit"] == cases.PAGE_ROWS + 1 and len(page.rows) == cases.PAGE_ROWS and page.more
    assert page.rows[0].claims == 1  # the column, from the index

    two = cases.CaseFilters.parse({"claims_min": "2", "claims_max": "2"})
    page = cases.list_cases(db, release="cfr-v2-phase-l", filters=two, facts=index)
    assert db.params["limit"] is None and db.params["offset"] == 0  # every run, filtered and paged here
    assert [r.claims for r in page.rows] == [2] * 25 and not page.more
    assert page.unindexed == 20


def test_the_cases_page_offers_the_filters_and_shows_those_in_use(client, monkeypatch):
    asked = []
    monkeypatch.setattr(cases, "list_cases", lambda db, **kw: asked.append(kw) or cases.CasePage([], False))
    page = client.get("/cases?release=&claims_min=2&primary=AMBIGUOUS&transcript=absent&state=FAILED").text
    assert asked[-1]["filters"].claims_min == 2 and asked[-1]["release"] == ""
    for text in (
        'name="claims_min"',
        'name="admitted_from"',
        'name="failed_at"',
        'name="grounding"',
        'name="vertical"',
    ):
        assert text in page, text
    assert '<span class="count">(3 on)</span>' in page
    assert "<span>2 or more claims</span>" in page and "<span>Primary claim: ambiguous</span>" in page
    # removing a chip keeps the rest; "Clear these" keeps the main row
    assert 'href="/cases?state=FAILED&amp;transcript=absent&amp;primary=AMBIGUOUS&amp;release="' in page
    assert 'href="/cases?state=FAILED&amp;release=">Clear these' in page
    assert "No case runs match" in page


def test_the_pager_keeps_both_chevrons_and_disables_the_one_at_an_end(client, monkeypatch):
    from datetime import UTC, datetime

    at = datetime(2026, 11, 20, 9, 0, tzinfo=UTC)
    row = cases.CaseRow("run-1", "SYN1", "cfr-v2-phase-l", "x", "batch", "PLAN_READY", at, at, claims=2)
    monkeypatch.setattr(cases, "list_cases", lambda db, **kw: cases.CasePage([row], True))
    first = client.get("/cases?release=").text
    assert "Case runs 1–1" in first
    assert 'aria-disabled="true" aria-label="Newer case runs (this is the first page)"' in first
    assert 'aria-label="Older case runs"' in first and "offset=50" in first
    assert 'placeholder="Search case runs" aria-describedby="q-help"' in first  # the search field's hint


def test_stage_and_vertical_take_several_values_from_the_multi_selects(client, monkeypatch):
    asked = []
    monkeypatch.setattr(cases, "list_cases", lambda db, **kw: asked.append(kw) or cases.CasePage([], False))
    page = client.get("/cases?release=&state=FAILED&state=ROUTING&state=DROP&vertical=cards&vertical=UNMAPPED").text
    f = asked[-1]["filters"]
    assert f.state == ("FAILED", "ROUTING") and f.vertical == ("cards", "UNMAPPED")
    assert f.query()["state"] == "FAILED,ROUTING"  # links carry them comma-separated, and parse back
    assert cases.CaseFilters.parse({"state": "FAILED,ROUTING"}).state == ("FAILED", "ROUTING")
    assert "<span>Vertical: cards, UNMAPPED</span>" in page
    assert 'name="state" value="FAILED" checked' in page and ">2 items</span>" in page


# --- the fact index ----------------------------------------------------------------------------


def test_facts_hold_counts_and_values_never_text():
    from cfr_v2.console.facts import facts_of

    assert facts_of("c02.pass2", PASS2) == {
        "claims": 1, "allegations": 0, "grounding": ["GROUNDED"], "accounts": ["RESOLVED"], "baseline": True,
    }  # fmt: skip
    assert facts_of("c03.primary_selection", C03) == {"primary": "SELECTED"}
    assert facts_of("c04.routing", C04) == {"verticals": ["fees_and_interest"]}
    assert facts_of("c04.routing", {"claims": [{"outcome": "UNMAPPED"}]}) == {"verticals": ["UNMAPPED"]}
    assert facts_of("c02.pass2", None) == {} and facts_of("c05.planning", {"x": 1}) == {}
    assert "late fee" not in json.dumps([facts_of(t, d) for t, d in RESULTS.items()])


def test_the_indexer_reads_only_results_it_lacks(tmp_path):
    from cfr_v2.console.facts import RESULT_REFS_SQL, FactIndex, Indexer

    store = InMemoryArtifactStore()
    pass2 = store.put(json.dumps(PASS2).encode(), media_type="application/json", classification=Classification.INTERNAL)
    routing = store.put(json.dumps(C04).encode(), media_type="application/json", classification=Classification.INTERNAL)
    secret = store.put(b"transcript", media_type="text/plain", classification=Classification.RESTRICTED)
    rows = [
        ("c02.pass2", pass2.metadata.ref),
        ("c04.routing", routing.metadata.ref),
        ("c03.primary_selection", secret.metadata.ref),
    ]

    class RefsDb:
        @contextmanager
        def transaction(self):
            class Tx:
                def all(self, sql, params=None):
                    assert sql == RESULT_REFS_SQL
                    return rows

                def column(self, sql, params):
                    assert sql == CLASSIFICATIONS_SQL
                    return ["RESTRICTED" if params["sha"] in secret.metadata.ref else "INTERNAL"]

            yield Tx()

    now = [0.0]
    indexer = Indexer(FactIndex(tmp_path / "facts.sqlite"), clock=lambda: now[0])
    progress = indexer.start(RefsDb(), store, wait=True)
    assert (progress.running, progress.done, progress.total, progress.failed) == (
        False,
        3,
        3,
        1,
    )  # RESTRICTED: not read
    assert indexer.index.get([pass2.metadata.ref])[pass2.metadata.ref]["claims"] == 1
    assert indexer.index.verticals() == ["fees_and_interest"]
    now[0] = 5.0
    assert indexer.start(RefsDb(), store, wait=True) is progress  # checked moments ago: no new pass
    now[0] = 60.0
    assert indexer.start(RefsDb(), store, wait=True).total == 1  # only the unreadable one is retried


# --- the timeline as a multi-step tracker, and button labels ------------------------------------


def _events(*states):
    from datetime import timedelta

    return tuple(cases.Event(s, AT + timedelta(minutes=i), {}) for i, s in enumerate(states))


def test_the_tracker_shows_every_stage_and_where_a_run_stopped():
    run = fake_case()
    assert {s.kind for s in cases.steps(run)} == {"done"}  # Plan ready: every stage done

    going = cases.CaseRun(run.row, _events("ADMITTED", "UNDERSTANDING"), run.stages, run.job)
    assert [s.kind for s in cases.steps(going)] == ["done", "current"] + ["todo"] * 8
    assert cases.steps(going)[1].gap == 60.0

    failed = cases.CaseRun(
        run.row, _events("ADMITTED", "UNDERSTANDING", "SELECTING", "ROUTING", "FAILED"), run.stages, run.job
    )
    found = cases.steps(failed)
    assert [(s.label, s.kind) for s in found][3:] == [
        ("C04 routing", "failed"),
        ("C05 planning", "todo"),
        ("Plan ready", "todo"),
        ("C07 retrieval", "todo"),
        ("Evidence ready", "todo"),
        ("C08 coverage", "todo"),
        ("Coverage ready", "todo"),
    ]
    assert found[3].ended == AT.replace(minute=4)

    cancelled = cases.CaseRun(run.row, _events("ADMITTED", "CANCELLED"), run.stages, run.job)
    assert [s.kind for s in cases.steps(cancelled)][:2] == ["stopped", "todo"]


def test_button_labels_are_title_case_and_assets_carry_a_version(tmp_path):
    from cfr_v2.console.app import asset_version
    from cfr_v2.console.formats import title

    assert title("Delete the job and its files") == "Delete the Job and Its Files"
    assert title("Run the trial") == "Run the Trial" and title("Export LDR-0037 notes") == "Export LDR-0037 Notes"
    (tmp_path / "console.css").write_text("a{}")
    first = asset_version(tmp_path)
    (tmp_path / "console.css").write_text("a{color:red}")
    assert asset_version(tmp_path) != first and len(first) == 10


def test_a_shared_point_is_listed_under_every_claim_it_serves(client, monkeypatch):
    """LDR-0052 C5: a point merged across claims shows under each claim, as its point_ids say."""
    client.app.state.store = InMemoryArtifactStore()
    shared = {
        **C05_VERIFICATION,
        "claims": [
            {"claim_id": "c1", "outcome": "VERIFIED", "vertical_id": "HOLD", "point_ids": ["v1"]},
            {"claim_id": "c2", "outcome": "VERIFIED", "vertical_id": "RLA", "point_ids": ["v1"]},
        ],
        "points": [{**C05_VERIFICATION["points"][0], "shared_with": ["c2"]}, C05_VERIFICATION["points"][1]],
    }
    monkeypatch.setitem(RESULTS, "c05.verification", shared)
    serve_fake_case(monkeypatch, fake_case(), withheld="none")
    page = client.get("/cases/run-1").text
    assert page.count('<span class="mono">v1</span>') == 2
    assert page.count('<span class="muted">1 point</span>') == 3  # c1, c2 (sharing v1), and the case level's v2


def test_a_run_that_ends_at_the_plan_shows_no_later_steps_and_one_with_evidence_shows_them():
    """A release without retrieval ends its runs at the plan (LDR-0053): nothing is left to do."""
    import dataclasses

    run = fake_case()
    assert [s.label for s in cases.steps(run)][-1] == "Plan ready"
    more = tuple(cases.Event(s, AT, {}) for s in ("RETRIEVING", "EVIDENCE_READY"))
    on = cases.steps(dataclasses.replace(run, events=(*run.events, *more[:1])))
    assert [(s.label, s.kind) for s in on][-4:-2] == [("C07 retrieval", "current"), ("Evidence ready", "todo")]
    done = cases.steps(dataclasses.replace(run, events=(*run.events, *more)))
    assert {s.kind for s in done} == {"done"} and len(done) == 8  # its release has no coverage
    covered = tuple(cases.Event(s, AT, {}) for s in ("COVERING", "COVERAGE_READY"))
    whole = cases.steps(dataclasses.replace(run, events=(*run.events, *more, *covered)))
    assert {s.kind for s in whole} == {"done"} and [s.label for s in whole][-2:] == ["C08 coverage", "Coverage ready"]
    assert dataclasses.replace(run.row, state="EVIDENCE_READY").pill == "done"
    assert dataclasses.replace(run.row, state="COVERAGE_READY").pill == "done"


# --- C07's evidence on the case page ---------------------------------------------------------------


def _entry(node, service, claim_id, status, **more):
    return {
        "node_id": node,
        "service_id": service,
        "claim_id": claim_id,
        "status": status,
        "result_ref": f"sha256:{node}",
        **more,
    }


C07_INDEX = {
    "entries": [
        _entry("retrieve.case.documents.chc", "documents.chc", None, "NOT_FOUND"),
        _entry("retrieve.c1.documents.chc", "documents.chc", "c1", "PARTIAL", blocked_point_ids=["v2"]),
        _entry("retrieve.c1.documents.cfr_procedures", "documents.cfr_procedures", "c1", "FAILED"),
        _entry("retrieve.c1.structured_data", "structured_data", "c1", "NOT_AVAILABLE"),
    ]
}
C07_EVIDENCE = {
    "retrieve.case.documents.chc": {"status": "NOT_FOUND", "unanswered_point_ids": ["v2"]},
    "retrieve.c1.documents.chc": {
        "status": "PARTIAL",
        "passages": [
            {"point_id": "v1", "rank": 2, "document": "SECOND-DOC", "section": "S", "text": "<b>BOLD</b>", "url": "javascript:alert(1)"},
            {"point_id": "v1", "rank": 1, "document": "FIRST-DOC", "section": "S", "text": "LONG " * 200, "url": "https://help.example.com/a?b=1&c=2"},
        ],
        "unanswered_point_ids": ["v2"],
        "blocked_point_ids": ["v2"],
    },
    "retrieve.c1.documents.cfr_procedures": {"status": "FAILED", "unanswered_point_ids": ["v1"], "error_code": "STORE_UNAVAILABLE"},
}  # fmt: skip


def test_evidence_is_grouped_by_claim_with_the_case_level_check_last():
    view = cases.evidence_view({"c07.retrieval": C07_INDEX, "c05.verification": C05_VERIFICATION}, C07_EVIDENCE)
    assert [claim for claim, _ in view.branches] == ["c1", None]
    (_, retrievals), _ = view.branches
    assert [(r.service, r.said, r.detail) for r in retrievals] == [
        ("documents.chc", "Partly found", "1 of 2 points"),
        ("documents.cfr_procedures", "Failed", "STORE_UNAVAILABLE"),
        ("structured_data", "Not connected yet", ""),
    ]
    assert (view.asked, view.searched, view.found, view.needs_review) == (3, 4, 1, True)
    first, blocked = retrievals[0].points
    assert [p.cited for p in first.passages] == ["FIRST-DOC · S", "SECOND-DOC · S"]  # best first
    assert [p.url for p in first.passages] == ["https://help.example.com/a?b=1&c=2", None]  # only a web address
    assert (first.outcome, blocked.outcome, blocked.passages) == ("2 passages", "Blocked by the gateway", ())
    assert cases.evidence_view({"c07.retrieval": Withheld("no")}, {}) is None
    unread = cases.evidence_view({"c07.retrieval": C07_INDEX}, {"retrieve.c1.documents.chc": Withheld("GONE")})
    gone = unread.branches[0][1][0]
    assert (gone.problem, gone.said, unread.unread) == ("GONE", "Partly found", 1)


def _record_view(status, **result):
    """The case page's view of one record service's result."""
    index = {"entries": [_entry("n", "structured_data", "c1", status)]}
    view = cases.evidence_view({"c07.retrieval": index}, {"n": {"status": status, **result}})
    (_, (retrieval,)) = view.branches[0]
    return view, retrieval


def _why(**reasons):
    return {
        "unanswered_point_ids": list(reasons),
        "unanswered_reasons": [{"point_id": p, "reason": r} for p, r in reasons.items()],
    }


@pytest.mark.parametrize(
    ("reasons", "said", "outcomes"),
    [
        ({"v1": "NO_KEY", "v2": "NOT_KEPT"}, ("Couldn't look", ""), ["No key to look it up by", "This source doesn't keep that"]),
        ({"v1": "NOT_PROVEN", "v2": "DATA_NOT_LOADED"}, ("Couldn't look", "for 1 of 2 points"), ["No record found, but it may exist", "The data wasn't loaded"]),
        ({"v1": "NOT_PROVEN"}, ("Not proven", "no record found"), ["No record found, but it may exist"]),
        ({"v1": "A_LATER_REASON"}, ("Couldn't look", ""), ["No answer"]),
    ],
)  # fmt: skip
def test_a_service_that_could_not_look_never_reads_as_nothing_found(reasons, said, outcomes):
    _, retrieval = _record_view("NOT_FOUND", **_why(**reasons))
    assert ((retrieval.said, retrieval.detail), [p.outcome for p in retrieval.points]) == (said, outcomes)


@pytest.mark.parametrize("status", ["ANSWERED", "PARTIAL", "NOT_FOUND", "FAILED", "NOT_AVAILABLE"])
def test_a_badge_has_at_most_three_words(status):
    _, retrieval = _record_view(status)
    assert 0 < len(retrieval.said.split()) <= 3


def test_every_reason_a_service_can_state_has_words():
    from cfr_v2.contracts import UnansweredReason
    from cfr_v2.contracts.facts import DERIVED_REASONS, LOOKED

    assert set(cases.REASON_WORDS) == {r.value for r in UnansweredReason if r not in DERIVED_REASONS}
    assert set(cases.LOOKED) == {r.value for r in LOOKED}


def test_a_record_services_facts_are_counted():
    facts = [{"point_id": "v1"}, {"point_id": "v1"}, {"point_id": "v2", "absent": True}]
    view, retrieval = _record_view("PARTIAL", facts=facts, **_why(v3="NO_CHECK"))
    assert [p.outcome for p in retrieval.points] == ["2 facts", "Shown not to be recorded", "No check for this yet"]
    assert (view.searched, view.found, retrieval.detail) == (3, 2, "2 of 3 points")


def test_an_events_summary_is_counted_once_and_partial_data_is_said():
    def fact(value=True, **kw):
        return {"point_id": "v1", "value": {"value": value}, **kw}

    listed = [fact(listed_in="f1")] * 20
    for facts, said in (
        ([fact(40, summary={"listed": 20}), *listed], "40 events"),
        ([fact(500, summary={"listed": 0}, incomplete="TRUNCATED")], "At least 500 events"),
        ([fact(incomplete="TRUNCATED")], "1 fact from part of the data"),
        ([fact(), {"point_id": "v1", "absent": True}], "1 fact, 1 shown not to be recorded"),
    ):
        _, retrieval = _record_view("ANSWERED", facts=facts)
        assert [p.outcome for p in retrieval.points] == [said]


def test_an_unread_result_never_says_nothing_was_found():
    index = {"entries": [_entry("n", "structured_data", "c1", "NOT_FOUND", unsearched_point_ids=["v1"])]}
    view = cases.evidence_view({"c07.retrieval": index}, {"n": Withheld("GONE")})
    assert view.branches[0][1][0].said == "Can't be shown"


def test_the_case_page_shows_what_each_retrieval_found(client, monkeypatch):
    client.app.state.store = InMemoryArtifactStore()
    monkeypatch.setitem(RESULTS, "c05.verification", C05_VERIFICATION)
    monkeypatch.setitem(RESULTS, "c07.retrieval", C07_INDEX)
    serve_fake_case(monkeypatch, fake_case(), withheld="none")
    monkeypatch.setattr(ResultReader, "evidence", lambda reader, run, index: C07_EVIDENCE)
    page = client.get("/cases/run-1").text
    for text in (
        "C07 retrieval",
        "4 searches, 1 found something",
        '<span class="badge caution">Needs review</span>',
        "2 passages",
        "Blocked by the gateway",
        "Not searched",
        "Nothing found",
        '<a href="https://help.example.com/a?b=1&amp;c=2" target="_blank" rel="noopener noreferrer">FIRST-DOC · S</a>',
        "&lt;b&gt;BOLD&lt;/b&gt;",
        "Failed</span> STORE_UNAVAILABLE",
        "Not connected yet</span>",
    ):
        assert text in page, text
    assert "<b>BOLD" not in page and 'href="javascript:' not in page
    assert page.count("LONG ") <= 60  # the start of a passage, not all of it
    assert page.index("FIRST-DOC") < page.index("SECOND-DOC")


def test_the_evidence_filter_is_offered_kept_and_removable():
    filters = cases.CaseFilters.parse({"evidence": "review"})
    assert filters.evidence == "review" and filters.active
    assert filters.chips() == [("Evidence: needs review: a retrieval failed or was blocked", ("evidence",))]
    assert filters.query() == {"evidence": "review"}
    assert cases.CaseFilters.parse({"evidence": "x'; --"}).evidence is None


def test_a_case_still_shows_when_the_artifact_store_cant_be_set_up(client, monkeypatch):
    """Each result says it can't be read, and the page itself works."""
    from cfr_v2.console import app as console_app

    class NoStore:
        @classmethod
        def from_env(cls, *args, **kwargs):
            raise KeyError("S3_ACCESSKEY")

    monkeypatch.setattr(cases, "read_case", lambda db, case_run_id: fake_case())
    monkeypatch.setattr(console_app, "S3Settings", NoStore, raising=False)
    monkeypatch.setattr("cfr_v2.artifacts.S3Settings", NoStore)
    page = client.get("/cases/run-1")
    assert page.status_code == 200 and "read it from the artifact store (KeyError)" in page.text


def test_a_new_release_can_leave_out_the_chc_snapshot(repo):
    """Choosing none means none, not the current release's pin."""
    app = create_app(ConsoleSettings.load(repo, workspace=repo / "var"))
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    registry = ReleaseRegistry(repo / "registry")
    j = registry.load("cfr-v2-phase-j")
    form = {
        "csrf": app.state.csrf,
        "base": "cfr-v2-phase-j",
        "release_id": "no-chc",
        "procedure_snapshot": j.procedure_snapshot,
        "routing_verticals": j.routing_verticals,
        "chc_snapshot": "",
    }
    assert client.post("/releases/new", data=form, follow_redirects=False).status_code == 303
    assert registry.load("no-chc").chc_snapshot is None


def test_a_broken_evidence_services_file_blocks_its_releases_and_the_page_still_shows(repo):
    (repo / "registry" / "evidence_services" / "evidence-services-3.yaml").write_text("version: [unclosed\n")
    app = create_app(ConsoleSettings.load(repo, workspace=repo / "var"))
    page = TestClient(app, base_url="http://127.0.0.1:8765").get("/releases")
    assert page.status_code == 200 and "it can&#39;t retrieve" in page.text


# --- C08 coverage (LDR-0062 step 7) ------------------------------------------------------------------

SECTION_A = {"service_id": "documents.chc", "source_sha256": "a" * 64, "section_index": 1, "part": 1}
SECTION_NEW = {"service_id": "documents.chc", "source_sha256": "a" * 64, "section_index": 7, "part": 1}
C08_INDEX = {
    "entries": [
        *C07_INDEX["entries"],
        _entry("retrieve.c1.documents.chc.again", "documents.chc", "c1", "ANSWERED"),
    ]
}
C08_EVIDENCE = C07_EVIDENCE | {
    "retrieve.c1.documents.chc.again": {
        "status": "ANSWERED",
        "passages": [{"point_id": "v1", "rank": 1, "document": "NEW-DOC", "section": "Days", "text": "x", "url": "https://help.example.com/new", **SECTION_NEW}],
    }
}  # fmt: skip
C08_RESULT_C1 = {
    "claim_id": "c1",
    "plan_revision": 1,
    "points": [
        {
            "point_id": "v1", "priority": "CORE", "outcome": "ANSWERED",
            "sources": [{"node_id": "retrieve.c1.documents.chc", "service_id": "documents.chc", "reason": None},
                        {"node_id": "retrieve.c1.documents.chc.again", "service_id": "documents.chc", "reason": None, "second_search": True}],
            "quotes": [{"section": SECTION_NEW, "text": "QUOTED-<i>WORDS</i>", "timing": "NEWER_THAN_EVENT"},
                       {"section": SECTION_A, "text": "FROM-A-GONE-SECTION", "timing": "UNKNOWN"}],
            "applies_when": ["ZEPHYR-CARD"], "follow_up": {"query": "NEVER-SHOWN-ONCE-SEARCHED"},
        },
    ],
}  # fmt: skip
C08_RESULT_CASE = {
    "claim_id": None,
    "plan_revision": 0,
    "points": [
        {"point_id": "v2", "priority": "CORE", "outcome": "UNAVAILABLE", "reason": "BLOCKED", "sources": [{"node_id": "retrieve.case.documents.chc", "service_id": "documents.chc", "reason": "BLOCKED"}]},
        {"point_id": "v3", "priority": "SUPPORTING", "outcome": "PARTIAL", "missing": "MISSING-PART", "follow_up": {"query": "BETTER-QUERY"},
         "quotes": [{"section": SECTION_A, "text": "PART-QUOTE"}], "sources": [{"node_id": "retrieve.case.documents.chc", "service_id": "documents.chc", "reason": None}]},
    ],
}  # fmt: skip
C08_REPORT = {
    "index_ref": "sha256:" + "9" * 64,
    "plan_revision": 1,
    "claims": [
        {"claim_id": None, "readiness": "LIMITED", "core_point_ids": ["v2"], "open_points": [{"point_id": "v2", "outcome": "UNAVAILABLE", "reason": "BLOCKED"}], "result_ref": "sha256:case"},
        {"claim_id": "c1", "readiness": "READY", "core_point_ids": ["v1"], "open_points": [], "result_ref": "sha256:c1"},
        {"claim_id": "c2", "readiness": "NOT_ASSESSED"},
    ],
    "review": [{"cause": "LIMITED", "claim_id": None, "point_ids": ["v2"]}, {"cause": "SEARCH_BLOCKED", "claim_id": None, "point_ids": ["v2"]}],
}  # fmt: skip
JUDGED = {"sha256:c1": C08_RESULT_C1, "sha256:case": C08_RESULT_CASE}


def _coverage(judged=JUDGED):
    results = {"c08.coverage": C08_REPORT, "c05.verification": C05_VERIFICATION}
    return cases.coverage_view(results, judged, C08_EVIDENCE, C08_INDEX)


def test_coverage_shows_each_claims_readiness_with_the_case_level_check_last():
    view = _coverage()
    assert [(c.claim_id, c.readiness, c.tone, c.essential, c.answered) for c in view.claims] == [
        ("c1", "Ready", "success", 1, 1),
        ("c2", "Not assessed", "", 0, 0),
        (None, "Limited", "caution", 1, 0),
    ]
    assert view.review == ("an essential question is open", "a search was blocked")
    assert (view.searched_again, view.unread) == (1, 0)
    assert cases.coverage_view({"c08.coverage": Withheld("no")}, {}, {}, None) is None


def test_each_question_shows_its_outcome_quotes_and_where_they_are_from():
    (v1,) = _coverage().claims[0].points
    assert (v1.outcome, v1.tone, v1.essential, v1.searched_again) == ("Answered", "success", True, True)
    new, gone = v1.quotes
    assert (new.cited, new.url, new.newer) == ("NEW-DOC · Days", "https://help.example.com/new", True)
    assert (gone.cited, gone.url, gone.newer) == ("a section searched", None, False)  # its section isn't in the index
    assert v1.applies_when == ("ZEPHYR-CARD",) and v1.better_search is None  # searched again: never a third
    blocked, partial = _coverage().claims[2].points
    assert (blocked.outcome, blocked.tone, blocked.reason) == ("Couldn't find out", "caution", "Blocked by the gateway")
    assert (partial.outcome, partial.essential, partial.missing, partial.better_search) == (
        "Partly answered", False, "MISSING-PART", "BETTER-QUERY",
    )  # fmt: skip


def test_a_claims_result_that_cant_be_read_is_counted_not_hidden():
    view = _coverage({"sha256:c1": Withheld("GONE")})
    assert view.unread == 2 and all(not c.points for c in view.claims)


def test_every_outcome_readiness_reason_and_cause_has_words():
    from cfr_v2.contracts import CoverageReason, PointOutcome, Readiness, ReviewCause, UnansweredReason

    assert set(cases.OUTCOME_BADGE) == {o.value for o in PointOutcome}
    assert all(0 < len(w.split()) <= 3 for w, _ in (*cases.OUTCOME_BADGE.values(), *cases.READINESS_BADGE.values()))
    assert set(cases.READINESS_BADGE) == {r.value for r in Readiness}
    assert {r.value for r in (*UnansweredReason, *CoverageReason)} <= set(cases.COVERAGE_REASONS)
    assert set(cases.REVIEW_WORDS) == {c.value for c in ReviewCause}


def test_the_case_page_shows_coverage_from_the_index_it_was_judged_on(client, monkeypatch):
    client.app.state.store = InMemoryArtifactStore()
    for task, result in (
        ("c05.verification", C05_VERIFICATION),
        ("c07.retrieval", C07_INDEX),
        ("c08.coverage", C08_REPORT),
    ):
        monkeypatch.setitem(RESULTS, task, result)
    first_c1 = {"claim_id": "c1", "plan_revision": 0, "points": [
        {"point_id": "v1", "priority": "CORE", "outcome": "PARTIAL", "missing": "M", "follow_up": {"query": "FIRST-QUERY"},
         "quotes": [{"section": SECTION_A, "text": "W"}], "sources": [C08_RESULT_C1["points"][0]["sources"][0]]},
    ]}  # fmt: skip
    nodes = tuple(
        cases.StageResult("coverage.c1", "cover-2", "SUCCEEDED", None, (ref,), AT)
        for ref in ("sha256:c1first", "sha256:c1")
    )
    run = dataclasses.replace(fake_case(), nodes=nodes)
    serve_fake_case(monkeypatch, run, withheld="none")
    extra = {
        "sha256:c1": C08_RESULT_C1,
        "sha256:c1first": first_c1,
        "sha256:case": C08_RESULT_CASE,
        C08_REPORT["index_ref"]: C08_INDEX,
    }
    by_ref = {s.refs[0]: s.task for s in run.stages}
    monkeypatch.setattr(
        ResultReader, "result", lambda reader, case, ref: json.dumps(extra.get(ref) or RESULTS[by_ref[ref]]).encode()
    )
    asked = []

    def evidence(reader, case, index):
        asked.append(sorted(e["node_id"] for e in index["entries"]))
        return {k: v for k, v in C08_EVIDENCE.items() if k in {e["node_id"] for e in index["entries"]}}

    monkeypatch.setattr(ResultReader, "evidence", evidence)
    page = client.get("/cases/run-1").text
    assert asked[1] == ["retrieve.c1.documents.chc.again"]  # only the second search's results are read again
    for text in (
        "C08 coverage",
        "1 of 2 essential questions answered · 1 searched again",
        "A person must look: an essential question is open; a search was blocked.",
        '<span class="badge success">Ready</span> 1 of 1 essential answered',
        '<span class="badge success">Answered</span>',
        "searched again",
        "“QUOTED-&lt;i&gt;WORDS&lt;/i&gt;”",
        '<a href="https://help.example.com/new" target="_blank" rel="noopener noreferrer">NEW-DOC · Days</a>',
        "revised after the event",
        "Applies when: ZEPHYR-CARD",
        "Blocked by the gateway",
        "Not answered: MISSING-PART",
        "A better search: BETTER-QUERY",
        (
            '<details class="point-fold source-fold"><summary><span class="point-title"><span class="mono">documents.chc</span>'
            ' <span class="count">· 1 question, 0 not answered</span></span></summary>'
        ),
        "<strong>Second search.</strong> Searched again with “FIRST-QUERY”. Partly answered → answered.",
    ):
        assert text in page, text
    assert "<i>WORDS" not in page and "NEVER-SHOWN-ONCE-SEARCHED" not in page


def test_a_question_shared_by_claims_is_counted_once_for_the_case():
    report = {
        "index_ref": "sha256:" + "9" * 64,
        "claims": [
            {"claim_id": "c1", "readiness": "READY", "core_point_ids": ["v1"], "open_points": []},
            {"claim_id": "c2", "readiness": "LIMITED", "core_point_ids": ["v1", "v2"], "open_points": [{"point_id": "v2", "outcome": "NOT_FOUND"}]},
        ],
    }  # fmt: skip
    view = cases.coverage_view({"c08.coverage": report}, {}, {}, None)
    assert (view.essential, view.answered) == (2, 1)
    assert [(c.essential, c.answered) for c in view.claims] == [(1, 1), (2, 1)]  # each claim counts its own


def test_a_question_answered_by_records_shows_them_counted_and_any_disagreement():
    index = {"entries": [_entry("retrieve.c1.structured_data", "structured_data", "c1", "ANSWERED")]}
    evidence = {"retrieve.c1.structured_data": {"status": "ANSWERED", "facts": [
        {"fact_id": "f1", "point_id": "v1", "name": "charge_reversed", "value": {"value": "SECRET-AMOUNT"}},
        {"fact_id": "f2", "point_id": "v1", "absent": True},
    ]}}  # fmt: skip
    point = {
        "point_id": "v1", "priority": "CORE", "outcome": "ANSWERED", "searched_through": "2026-07-05", "sources_disagree": True,
        "sources": [{"node_id": "retrieve.c1.structured_data", "service_id": "structured_data", "reason": None}],
        "facts": [{"node_id": "retrieve.c1.structured_data", "fact_id": "f1"}, {"node_id": "retrieve.c1.structured_data", "fact_id": "f2"},
                  {"node_id": "retrieve.c1.structured_data", "fact_id": "f9"}],
    }  # fmt: skip
    report = {"claims": [{"claim_id": "c1", "readiness": "READY", "core_point_ids": ["v1"], "result_ref": "sha256:r"}]}
    view = cases.coverage_view({"c08.coverage": report}, {"sha256:r": {"points": [point]}}, evidence, index)
    (v1,) = view.claims[0].points
    assert v1.records == "1 fact, 1 shown not to be recorded, and facts that can't be shown"
    assert (v1.searched_through, v1.disagree) == ("2026-07-05", True)
    assert "SECRET-AMOUNT" not in repr(v1)  # counted, never shown


# --- C08 questions by source, and what the second search did (LDR-0064 addendum) ---------------------------


def _src(service, node=None, reason=None, again=False):
    return {
        "node_id": node or f"retrieve.c1.{service}",
        "service_id": service,
        "reason": reason,
        "second_search": again,
    }


def _pc(point_id, outcome, sources, priority="CORE", follow=None, quoted=True):
    point = {"point_id": point_id, "priority": priority, "outcome": outcome, "sources": sources}
    if outcome in ("ANSWERED", "PARTIAL") and quoted:
        point["quotes"] = [{"section": SECTION_A, "text": "SOME WORDS"}]
    if outcome == "PARTIAL":
        point["missing"] = "THE REST"
    if follow:
        point["follow_up"] = {"query": follow}
    return point


ORDER_INDEX = {
    "entries": [
        _entry("retrieve.c1.structured_data", "structured_data", "c1", "ANSWERED"),
        _entry("retrieve.c1.documents.cfr_procedures", "documents.cfr_procedures", "c1", "ANSWERED"),
        _entry("retrieve.c1.documents.chc", "documents.chc", "c1", "PARTIAL"),
    ]
}


def _one_claim(points, first=None, version=None, index=ORDER_INDEX):
    report = {
        "plan_revision": 1,
        "claims": [{"claim_id": "c1", "readiness": "LIMITED", "core_point_ids": [], "result_ref": "sha256:r"}],
    }
    return cases.coverage_view({"c08.coverage": report}, {"sha256:r": {"claim_id": "c1", "points": points}}, {}, index,
                               {"c1": {"claim_id": "c1", "plan_revision": 0, "points": first}} if first else None, version)  # fmt: skip


def test_questions_are_grouped_by_the_sources_first_asked_single_ones_first_in_plan_order():
    view = _one_claim([
        _pc("v1", "ANSWERED", [_src("documents.chc")]),
        _pc("v2", "PARTIAL", [_src("structured_data"), _src("documents.chc")]),
        _pc("v3", "NOT_FOUND", [_src("documents.chc"), _src("documents.chc", "retrieve.c1.documents.chc.again", "NOTHING_FOUND", True)]),
        _pc("v4", "ANSWERED", [_src("documents.cfr_procedures")]),
        _pc("v5", "PARTIAL", [_src("documents.chc")], "SUPPORTING"),
    ])  # fmt: skip
    groups = [(g.label, [p.point_id for p in g.points]) for g in view.claims[0].groups]
    assert groups == [
        ("documents.cfr_procedures", ["v4"]),
        ("documents.chc", ["v3", "v5", "v1"]),  # open first, each by id; a second search isn't a source of its own
        ("structured_data and documents.chc", ["v2"]),  # several sources: one group, the question once
    ]
    assert [g.open for g in view.claims[0].groups] == [0, 2, 1]
    assert sorted(p.point_id for g in view.claims[0].groups for p in g.points) == [
        p.point_id for p in view.claims[0].points
    ]


def test_a_question_searched_again_says_with_what_and_how_its_outcome_moved():
    first = [
        _pc("v1", "PARTIAL", [_src("documents.chc")], follow="HOLD PERIOD QUERY"),
        _pc("v2", "PARTIAL", [_src("documents.chc")], follow="SECOND QUERY"),
        _pc("v3", "NOT_FOUND", [_src("documents.chc")], follow="THIRD QUERY"),
    ]
    again = _src("documents.chc", "retrieve.c1.documents.chc.again", None, True)
    failed = _src("documents.chc", "retrieve.c1.documents.chc.again", "FAILED", True)
    view = _one_claim(
        [
            _pc("v1", "ANSWERED", [_src("documents.chc"), again], follow="NEWER-SUGGESTION"),
            _pc("v2", "PARTIAL", [_src("documents.chc"), again]),
            _pc("v3", "NOT_FOUND", [_src("documents.chc"), failed]),
        ],
        first,
        "cover-2",
    )
    said = {p.point_id: p.second_search for p in view.claims[0].points}
    assert said == {
        "v1": "Searched again with “HOLD PERIOD QUERY”. Partly answered → answered.",
        "v2": "Searched again with “SECOND QUERY”. Still partly answered: nothing better came back.",
        "v3": "Searched again with “THIRD QUERY”. The search failed, so the first outcome stands.",
    }
    assert all(p.better_search is None for p in view.claims[0].points)  # never a third search


def test_a_question_not_searched_again_says_why():
    chosen = [_pc(f"v{n}", "PARTIAL", [_src("documents.chc"), _src("documents.chc", "retrieve.c1.documents.chc.again", None, True)]) for n in (1, 2, 3)]  # fmt: skip
    open_ = [
        _pc("v4", "PARTIAL", [_src("documents.chc")], "SUPPORTING", follow="Q"),
        _pc("v5", "PARTIAL", [_src("structured_data"), _src("documents.chc")], follow="Q"),
        _pc("v6", "PARTIAL", [_src("documents.chc")]),
        _pc("v7", "UNAVAILABLE", [_src("documents.chc", reason="BLOCKED")], quoted=False),
        _pc("v8", "PARTIAL", [_src("documents.chc")], follow="Q"),
        _pc("v9", "ANSWERED", [_src("documents.chc")]),
    ]
    said = {p.point_id: p.second_search for p in _one_claim([*chosen, *open_], version="cover-2").claims[0].points}
    assert {k: v for k, v in said.items() if k not in ("v1", "v2", "v3")} == {
        "v4": "Not searched again: only essential questions are.",
        "v5": "Not searched again: it needs records, which a new document search can't add.",
        "v6": "Not searched again: C08 suggested no better search.",
        "v7": "Not searched again: the first search couldn't look.",
        "v8": "Not searched again: the case's 3 second searches went to v1, v2 and v3.",
        "v9": None,  # answered the first time: it needed none
    }
    view = _one_claim([_pc("v1", "PARTIAL", [_src("documents.chc")], follow="Q")], version="cover-1")
    (older,) = view.claims[0].points
    assert older.second_search is None and not view.searches_again  # said once, for the section
    assert older.better_search == "Q"


def test_without_the_first_round_a_search_again_names_no_query_nor_an_outcome_before():
    again = _src("documents.chc", "retrieve.c1.documents.chc.again", None, True)
    (v1,) = _one_claim([_pc("v1", "ANSWERED", [_src("documents.chc"), again], follow="NEWER")]).claims[0].points
    assert v1.second_search == "Searched again."  # not "still answered": the second search may be what answered it


def test_an_outcome_the_second_reading_moved_down_is_shown_as_a_move():
    first = [_pc("v1", "NOT_FOUND", [_src("documents.chc", reason="NOTHING_FOUND")], follow="Q")]
    blocked = _src("documents.chc", "retrieve.c1.documents.chc.again", "BLOCKED", True)
    unread = {
        **_pc("v1", "UNAVAILABLE", [_src("documents.chc", reason="NOTHING_FOUND"), {**blocked, "reason": None}]),
        "reason": "NOT_VERIFIED",
    }
    (v1,) = _one_claim([unread], first, "cover-2").claims[0].points
    assert v1.second_search == "Searched again with “Q”. Not found → couldn't find out."


def test_an_open_question_always_says_something_about_a_second_search():
    (v1,) = _one_claim([_pc("v1", "PARTIAL", [_src("documents.chc")], follow="Q")], version="cover-2").claims[0].points
    assert v1.second_search == "Not searched again."  # it qualified, yet wasn't searched, and no slot went elsewhere
