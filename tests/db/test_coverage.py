"""C08 in the worker (LDR-0062) on the real runner, Postgres and S3: after the retrievals, each coverage task is
judged and committed once, then the report; through a model that is busy, and a worker lost half-way."""

from __future__ import annotations

import json

import pytest

from cfr_v2.contracts import (
    AnswerKind,
    AuthorizationContext,
    CheckKind,
    ClaimVerification,
    ClaimVerificationOutcome,
    Classification,
    CoverageReport,
    CoverageResult,
    EvidenceIndex,
    EvidencePassage,
    EvidenceRequest,
    EvidenceResult,
    EvidenceResultStatus,
    ExecutionPlan,
    PlannerSource,
    PlanningResult,
    PlanRevision,
    PlanRevisionTrigger,
    PlanValidationReport,
    PointOutcome,
    PointPriority,
    ProgramRef,
    Readiness,
    ReleaseManifest,
    RequestPoint,
    ReviewCause,
    RevisedPlan,
    SearchSpec,
    TaskEdge,
    TaskKind,
    TaskNode,
    VerificationPoint,
    VerificationScope,
    VerificationSet,
    canonical_json,
    request_id_for,
)
from cfr_v2.coverage.run import Coverage
from cfr_v2.llm import FakeModelClient
from cfr_v2.llm.client import ModelRateLimitedError
from cfr_v2.llm.dspy_lm import gateway_lm
from cfr_v2.registry import load_pinned, pin_manifest
from cfr_v2.retrieval import RetrievalSettings
from cfr_v2.runtime import COVERAGE, RETRIEVAL, STAGES, StageOutput, WorkflowFailedError, submit
from cfr_v2.runtime.coverage_exec import CoverageExecutor
from cfr_v2.runtime.plan_exec import Retrieval
from cfr_v2.state import CaseStateRepository

from .spike.conftest import make_request, run_id

pytestmark = pytest.mark.db

H, REF = "a" * 64, "sha256:" + "b" * 64
READER = AuthorizationContext(principal="test", purpose="check")
CHC = "documents.chc"
RULE = "A pending hold on the Zephyr Card is released seven calendar days after the merchant cancels the purchase."
QUOTE = "is released seven calendar days after the merchant cancels"
CLAIMS = {"c1": "v1", "c2": "v2"}  # each claim's one point; c1's search finds the rule, c2's nothing


def _point(claim_id: str, point_id: str) -> VerificationPoint:
    return VerificationPoint(
        point_id=point_id,
        scope=VerificationScope.CLAIM,
        claim_id=claim_id,
        question="When is a pending hold released?",
        services=(CHC,),
        search=SearchSpec(query="pending hold release"),
        check_kind=CheckKind.EXPECTED,
        answer_kind=AnswerKind.RULE,
        expected_evidence="the guidance on releasing holds",
        priority=PointPriority.CORE,
    )


def _planning(store, version: str):
    """A ``c05.planning`` handler: a search and a coverage task per claim, over a stored verification set."""

    def handle(inp) -> StageOutput:
        points = tuple(_point(c, p) for c, p in CLAIMS.items())
        verification = VerificationSet(
            case_id="case", run_id=inp.case_run_id, claim_set_hash=H, routing_ref=REF, program_version="verify-2",
            evidence_services_version="evidence-services-3", verticals_sha256=H, points=points,
            claims=tuple(
                ClaimVerification(
                    claim_id=c, outcome=ClaimVerificationOutcome.VERIFIED, vertical_id="SERVICING",
                    routing_outcome="ROUTED", point_ids=(p,),
                )
                for c, p in CLAIMS.items()
            ),
        )  # fmt: skip
        verification_ref = store.put(
            canonical_json(verification), media_type="application/json", classification=Classification.INTERNAL
        ).metadata.ref
        nodes, edges = [], []
        for claim_id, point_id in CLAIMS.items():
            request = EvidenceRequest(
                request_id=request_id_for(VerificationScope.CLAIM, claim_id, CHC),
                service_id=CHC, scope=VerificationScope.CLAIM, claim_id=claim_id, statement="a hold stayed",
                points=(RequestPoint(point_id=point_id, question="?", search=SearchSpec(query="pending hold")),),
            )  # fmt: skip
            retrieve = TaskNode(
                node_id=f"retrieve.{claim_id}.{CHC}", kind=TaskKind.RETRIEVAL, capability_id=CHC,
                capability_version="1", claim_id=claim_id, point_ids=(point_id,), request=request,
            )  # fmt: skip
            coverage = TaskNode(
                node_id=f"coverage.{claim_id}", kind=TaskKind.COVERAGE, capability_id="c08.coverage",
                capability_version=version, claim_id=claim_id, vertical_id="SERVICING",
            )  # fmt: skip
            nodes += [retrieve, coverage]
            edges.append(TaskEdge(upstream=retrieve.node_id, downstream=coverage.node_id))
        plan = ExecutionPlan(
            run_id=inp.case_run_id, revision=0, claim_set_hash=H, planner=PlannerSource.TEMPLATE, nodes=tuple(nodes),
            edges=tuple(edges), verification_ref=verification_ref, routing_ref=REF,
            evidence_services_version="evidence-services-3", runnable_retrievals=len(CLAIMS),
        )  # fmt: skip
        result = PlanningResult(
            plan=plan,
            revision=PlanRevision(run_id=inp.case_run_id, revision=0, trigger=PlanRevisionTrigger.INITIAL),
            report=PlanValidationReport(run_id=inp.case_run_id, revision=0, valid=True),
        )
        return StageOutput(canonical_json(result))

    return handle


class Guidance:
    """The CHC search: the rule for c1, nothing for c2."""

    version, timeout_sec, service_id = "1", 10.0, CHC

    def __init__(self):
        self.asked = []

    async def retrieve(self, request, context):
        self.asked.append(request.claim_id)
        point = request.point_ids[0]
        found = ()
        if request.claim_id == "c1":
            found = (
                EvidencePassage(
                    point_id=point, service_id=CHC, snapshot=REF, document="Holds", source_sha256=H,
                    section_index=0, section="Release", part=1, text=RULE, rank=1,
                ),
            )  # fmt: skip
        return EvidenceResult(
            request_id=request.request_id, service_id=CHC, service_version="1",
            status=EvidenceResultStatus.ANSWERED if found else EvidenceResultStatus.NOT_FOUND,
            passages=found, unanswered_point_ids=() if found else (point,),
        )  # fmt: skip


class Model:
    """A model that finds the rule, after the given troubles."""

    def __init__(self, *troubles):
        self.troubles = list(troubles)
        self.client = FakeModelClient(responder=self.answer)

    def answer(self, request):
        if self.troubles:
            raise self.troubles.pop(0)
        quote = [{"section_id": "d1", "text": QUOTE}]
        return {
            "answers": [
                {"question_id": "v1", "verdict": "ANSWERS", "quotes": quote, "applies_when": ["Zephyr Card"],
                 "missing": None, "contradicts": [], "follow_up": None},
            ]
        }  # fmt: skip


def _start(running, store, *, model=None, version=COVERAGE.program_version, covers=True):
    guidance, model = Guidance(), model or Model()
    running.handlers = {**running.handlers, "c05.planning": _planning(store, version)}
    running.retrieval = Retrieval(
        lambda ref: load_pinned(ref, store=store, db=running.db, authorization=READER),
        {CHC: guidance},
        RetrievalSettings(backoff_sec=0),
        coverage=Coverage(gateway_lm(model.client, "m")),
    )
    later = (RETRIEVAL, COVERAGE) if covers else (RETRIEVAL,)
    programs = [
        ProgramRef(program_id=s.logical_task_id, version=s.program_version, module="m") for s in (*STAGES, *later)
    ]
    manifest = ReleaseManifest.build(
        release_id="cfr-v2-coverage-test", programs=tuple(programs), procedure_snapshot=REF, chc_snapshot=REF
    )
    return pin_manifest(manifest, store=store, db=running.db), guidance, model


def _read(running, store, case):
    with running.db.transaction() as tx:
        repo = CaseStateRepository(tx)
        states = repo.state_history(run_id(case))
        commits = {c.logical_task_id: c for c in repo.committed_results(run_id(case))}
        attempts = {t: repo.task_attempts(run_id(case), t) for t in commits}
        detail = tx.scalar(
            "SELECT detail FROM case_run_event WHERE case_run_id = %(r)s AND state = 'COVERAGE_READY'",
            {"r": run_id(case)},
        )

    def load(task, contract):
        ref = commits[task].output_artifact_refs[0]
        return contract.model_validate_json(
            store.get(ref, classification=Classification.INTERNAL, authorization=READER)
        )

    return states, commits, attempts, detail, load


def test_after_the_retrievals_each_claims_evidence_is_judged_and_reported(running, store):
    ref, _guidance, model = _start(running, store)
    _, handle = submit(make_request("covered"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    states, commits, attempts, detail, load = _read(running, store, "covered")
    assert states[-4:] == ["RETRIEVING", "EVIDENCE_READY", "COVERING", "COVERAGE_READY"]
    c1, c2 = load("coverage.c1", CoverageResult), load("coverage.c2", CoverageResult)
    assert [(p.point_id, p.outcome) for p in (*c1.points, *c2.points)] == [
        ("v1", PointOutcome.ANSWERED),
        ("v2", PointOutcome.NOT_FOUND),
    ]
    assert c1.points[0].quotes[0].text == QUOTE and c1.points[0].applies_when == ("Zephyr Card",)
    assert len(model.client.requests) == 1  # c2 had nothing to read
    report = load(COVERAGE.logical_task_id, CoverageReport)
    assert [(c.claim_id, c.readiness) for c in report.claims] == [("c1", Readiness.READY), ("c2", Readiness.LIMITED)]
    assert report.claims[0].result_ref == commits["coverage.c1"].output_artifact_refs[0]
    assert [(f.cause, f.claim_id, f.point_ids) for f in report.review] == [(ReviewCause.LIMITED, "c2", ("v2",))]
    assert report.index_ref == commits[RETRIEVAL.logical_task_id].output_artifact_refs[0]
    assert detail == {"needs_review": True, "READY": 1, "LIMITED": 1}
    assert all(a == ["COMMITTED"] for a in attempts.values())


def test_a_busy_model_retries_the_run_and_nothing_done_is_done_again(running, store):
    ref, guidance, model = _start(running, store, model=Model(ModelRateLimitedError("429")))
    _, handle = submit(make_request("busy"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    states, _, attempts, _, _ = _read(running, store, "busy")
    assert sorted(guidance.asked) == ["c1", "c2"]  # the searches weren't made again
    assert states.count("RETRIEVING") == 1 and states.count("EVIDENCE_READY") == 1  # nor shown again
    assert len(model.client.requests) == 2 and all(a == ["COMMITTED"] for a in attempts.values())


def test_a_judgement_saved_but_not_committed_is_committed_without_reading_again(running, store, monkeypatch):
    ref, _, model = _start(running, store)
    commit, lost = CoverageExecutor._commit, []

    def lost_once(self, node, *args):
        if node.node_id == "coverage.c1" and not lost:
            lost.append(node.node_id)
            raise ConnectionError("the worker is gone")
        return commit(self, node, *args)

    monkeypatch.setattr(CoverageExecutor, "_commit", lost_once)
    _, handle = submit(make_request("lost"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    assert lost and len(model.client.requests) == 1
    _, _, attempts, _, _ = _read(running, store, "lost")
    assert attempts["coverage.c1"] == ["COMMITTED"]


def test_a_model_that_cant_be_used_fails_the_run_at_coverage(running, store):
    from cfr_v2.llm.client import ModelConfigError

    ref, _, _ = _start(running, store, model=Model(ModelConfigError("x")))
    _, handle = submit(make_request("unusable"), release_manifest_ref=ref)
    with pytest.raises(WorkflowFailedError, match="ModelConfigError"):
        handle.get_result()
    states, commits, _, _, _ = _read(running, store, "unusable")
    assert states[-2:] == ["COVERING", "FAILED"] and RETRIEVAL.logical_task_id in commits
    with running.db.transaction() as tx:
        error = tx.scalar(
            "SELECT detail->>'error' FROM case_run_event WHERE case_run_id = %(r)s AND state = 'FAILED'",
            {"r": run_id("unusable")},
        )
    assert error == "ModelConfigError"  # the model's error, in the stage it happened in


def test_the_evidence_reaches_coverage_in_the_plans_order_whatever_finished_first(running, store):
    import asyncio

    ref, guidance, _ = _start(running, store)
    answer = guidance.retrieve

    async def c1_last(request, context):
        if request.claim_id == "c1":
            await asyncio.sleep(0.2)
        return await answer(request, context)

    guidance.retrieve, seen = c1_last, []
    cover = running.retrieval.coverage.cover

    async def watch(points, retrieved, subject):
        seen.append([r.node.node_id for r in retrieved])
        return await cover(points, retrieved, subject)

    object.__setattr__(running.retrieval.coverage, "cover", watch)
    _, handle = submit(make_request("ordered"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    assert guidance.asked == ["c2", "c1"] or guidance.asked == ["c1", "c2"]
    assert all(s == [f"retrieve.c1.{CHC}", f"retrieve.c2.{CHC}"] for s in seen) and seen


def test_a_plan_made_for_another_coverage_version_fails_the_run(running, store):
    ref, _, model = _start(running, store, version="reserved")
    _, handle = submit(make_request("stale-plan"), release_manifest_ref=ref)
    with pytest.raises(WorkflowFailedError, match="CoverageNotRunnableError"):
        handle.get_result()
    states, _, _, _, _ = _read(running, store, "stale-plan")
    assert states[-1] == "FAILED" and not model.client.requests


def test_a_release_without_coverage_ends_at_the_evidence(running, store):
    ref, _, model = _start(running, store, covers=False)
    _, handle = submit(make_request("evidence-only"), release_manifest_ref=ref)
    assert handle.get_result() == "EVIDENCE_READY" and not model.client.requests


def test_the_summary_reads_a_releases_cases_and_gives_counts_only(running, store):
    from cfr_v2.coverage.__main__ import read_cases
    from cfr_v2.coverage.summary import lines, tally
    from cfr_v2.results import ResultReader

    ref, _, _ = _start(running, store)
    for case in ("summary-1", "summary-2"):
        _, handle = submit(make_request(case), release_manifest_ref=ref)
        assert handle.get_result() == "COVERAGE_READY"
    reader = ResultReader(running.db, store, principal="test", purpose="check")
    read = read_cases(running.db, reader, "cfr-v2-coverage-test")
    found = tally(read)
    assert (found.runs, read.unreadable, found.readiness) == (2, 0, {"READY": 2, "LIMITED": 2})
    assert found.outcomes["guidance", "CORE", "ANSWERED"] == 2
    # v2 found nothing at all: its reading suggested no better search
    assert (found.left_out, found.would_qualify) == (0, 0)
    text = "\n".join(lines(found))
    assert "summary-1" not in text and "seven calendar days" not in text and "cases: 2" in text
    assert tally(read_cases(running.db, reader, "another-release")).runs == 0

    class Missing:  # one case's report is gone from the store
        def __init__(self):
            self.calls = 0

        def result(self, run, ref):
            self.calls += 1
            if self.calls == 1:
                from cfr_v2.artifacts import ArtifactNotFoundError

                raise ArtifactNotFoundError(ref)
            return reader.result(run, ref)

    read = read_cases(running.db, Missing(), "cfr-v2-coverage-test")
    assert (tally(read).runs, read.unreadable) == (1, 1)  # the other one is still counted


def test_a_covered_case_exports_for_review(running, store):
    from cfr_v2.evaluation.coverage import Coverage
    from cfr_v2.evaluation.source import Reader, Run

    ref, _, _ = _start(running, store)
    _, handle = submit(make_request("review-1"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    reader = Reader(running.db, store)
    stage = Coverage()
    stored = reader.results(run_id("review-1"), stage.tasks)
    rows = list(stage.rows(Run(run_id("review-1"), "review-1", None), stored, reader))
    said = {r.values[3]: r.values[9] for r in rows}
    assert said == {"v1": "ANSWERED", "v2": "NOT_FOUND (NOTHING_FOUND)"}  # no section came back for v2
    quoted = next(r.values[10] for r in rows if r.values[3] == "v1")
    assert QUOTE in quoted and "Holds · Release" in quoted


# --- the second search (LDR-0064) -------------------------------------------------------------------

PART = "A pending hold on the Zephyr Card is released once the merchant cancels the purchase."
PART_QUOTE = "is released once the merchant cancels the purchase"
BETTER_QUERY = "how many days until a cancelled purchase's pending hold on the Zephyr Card is released"


class FirstPart(Guidance):
    """c1's first search finds only part of the rule, its second search the rule; c2's finds nothing either time."""

    async def retrieve(self, request, context):
        point = request.points[0]
        again = point.search.query == BETTER_QUERY
        self.asked.append((request.claim_id, again))
        found = ()
        if request.claim_id == "c1":
            found = (
                EvidencePassage(
                    point_id=point.point_id, service_id=CHC, snapshot=REF, document="Holds", source_sha256=H,
                    section_index=1 if again else 0, section="Release", part=1, text=RULE if again else PART, rank=1,
                ),
            )  # fmt: skip
        return EvidenceResult(
            request_id=request.request_id, service_id=CHC, service_version="1",
            status=EvidenceResultStatus.ANSWERED if found else EvidenceResultStatus.NOT_FOUND,
            passages=found, unanswered_point_ids=() if found else (point.point_id,),
        )  # fmt: skip


class Reread(Model):
    """Partly, with a better search, until it is shown the whole rule (the second section, d2). ``busy_on``: the
    call that gets a 429, once."""

    def __init__(self, busy_on=None):
        super().__init__()
        self.busy_on, self.calls = busy_on, 0

    def answer(self, request):
        self.calls += 1
        if self.calls == self.busy_on:
            raise ModelRateLimitedError("429")
        shown = "".join(m.content for m in request.messages) + json.dumps(request.inputs)
        if "seven calendar days" in shown:
            return {"answers": [{"question_id": "v1", "verdict": "ANSWERS", "quotes": [{"section_id": "d2", "text": QUOTE}], "applies_when": [], "missing": None, "contradicts": [], "follow_up": None}]}  # fmt: skip
        follow_up = {"query": BETTER_QUERY, "low_level_keywords": ["pending hold", "days"], "high_level_keywords": ["holds"]}  # fmt: skip
        return {"answers": [{"question_id": "v1", "verdict": "PARTLY", "quotes": [{"section_id": "d1", "text": PART_QUOTE}], "applies_when": [], "missing": "how many days it takes", "contradicts": [], "follow_up": follow_up}]}  # fmt: skip


def _again(running, store, *, model=None, version=COVERAGE.program_version):
    ref, _, model = _start(running, store, model=model or Reread(), version=version)
    guidance = FirstPart()
    running.retrieval.adapters[CHC] = guidance
    return ref, guidance, model


def _commits(running, case):
    with running.db.transaction() as tx:
        return CaseStateRepository(tx).committed_results(run_id(case))


def test_an_essential_question_left_open_is_searched_again_and_the_better_answer_stands(running, store):
    ref, guidance, model = _again(running, store)
    _, handle = submit(make_request("again"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    states, commits, attempts, _, load = _read(running, store, "again")
    assert states[-2:] == ["COVERING", "COVERAGE_READY"]  # no state of its own
    assert sorted(guidance.asked) == [("c1", False), ("c1", True), ("c2", False)]  # c2 had no better search
    assert len(model.client.requests) == 2  # the first reading, then c1's again
    by_revision = {(c.logical_task_id, c.plan_revision) for c in _commits(running, "again")}
    assert {
        ("plan.revision", 1),
        (f"retrieve.c1.{CHC}.again", 1),
        ("coverage.c1", 0),
        ("coverage.c1", 1),
    } <= by_revision
    assert ("coverage.c2", 1) not in by_revision  # nothing of c2's was searched again
    revised = load("plan.revision", RevisedPlan)
    assert revised.revision.added_node_ids == (f"retrieve.c1.{CHC}.again",)
    report = load(COVERAGE.logical_task_id, CoverageReport)
    assert report.plan_revision == 1
    assert [(c.claim_id, c.readiness) for c in report.claims] == [("c1", Readiness.READY), ("c2", Readiness.LIMITED)]
    c1 = CoverageResult.model_validate_json(
        store.get(report.claims[0].result_ref, classification=Classification.INTERNAL, authorization=READER)
    )
    (v1,) = c1.points
    assert (c1.plan_revision, v1.outcome, v1.searched_again) == (1, PointOutcome.ANSWERED, True)
    assert [q.text for q in v1.quotes] == [QUOTE]
    index = EvidenceIndex.model_validate_json(
        store.get(report.index_ref, classification=Classification.INTERNAL, authorization=READER)
    )
    assert (index.plan_revision, len(index.entries)) == (1, 3)
    assert report.index_ref in commits[COVERAGE.logical_task_id].output_artifact_refs
    assert attempts.pop("coverage.c1") == ["COMMITTED", "COMMITTED"]  # once per revision
    assert all(a == ["COMMITTED"] for a in attempts.values())

    # The review workbook shows both sections, the new one marked
    from cfr_v2.evaluation.coverage import Coverage as Review
    from cfr_v2.evaluation.source import Reader, Run

    reader, stage = Reader(running.db, store), Review()
    stored = reader.results(run_id("again"), stage.tasks)
    rows = list(stage.rows(Run(run_id("again"), "again", None), stored, reader))
    v1_row = next(r.values for r in rows if r.values[3] == "v1")
    assert v1_row[9] == "ANSWERED (searched again)" and "second search" in v1_row[8] and RULE[:40] in v1_row[8]


def test_a_retry_after_the_second_search_doesnt_search_or_read_again(running, store):
    ref, guidance, model = _again(running, store, model=Reread(busy_on=2))  # the second reading is busy once
    _, handle = submit(make_request("again-busy"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    assert sorted(guidance.asked) == [("c1", False), ("c1", True), ("c2", False)]
    assert len(model.client.requests) == 3  # the first reading once, the second twice
    _, _, attempts, _, _ = _read(running, store, "again-busy")
    assert attempts.pop("coverage.c1") == ["COMMITTED", "COMMITTED"]
    assert all(a == ["COMMITTED"] for a in attempts.values())


def test_a_phase_l_run_keeps_one_round(running, store):
    ref, guidance, model = _again(running, store, version="cover-1")
    _, handle = submit(make_request("once"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    _, commits, _, _, load = _read(running, store, "once")
    assert sorted(guidance.asked) == [("c1", False), ("c2", False)] and len(model.client.requests) == 1
    assert "plan.revision" not in commits and load(COVERAGE.logical_task_id, CoverageReport).plan_revision == 0
    assert commits[COVERAGE.logical_task_id].program_version == "cover-1"


def test_a_reviewed_coverage_workbook_rebuilds_the_readings_calls_to_optimize_on(running, store, tmp_path):
    """LDR-0065: the reviewed rows label the reading's own calls, rebuilt from the run's committed results, with
    the second search's sections too."""
    from openpyxl import load_workbook

    from cfr_v2.evaluation import workbook as wb
    from cfr_v2.evaluation.coverage import Coverage as Review
    from cfr_v2.evaluation.source import Reader, Run
    from cfr_v2.optimize.context import Context
    from cfr_v2.optimize.spec_coverage import SPEC

    ref, _, _ = _again(running, store)
    _, handle = submit(make_request("again-review"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    reader, stage = Reader(running.db, store), Review()
    stored = reader.results(run_id("again-review"), stage.tasks)
    path = tmp_path / "coverage.xlsx"
    rows = list(stage.rows(Run(run_id("again-review"), "again-review", None), stored, reader))
    wb.write(path, stage.sheets({}), rows, lambda: [("Stage", stage.title)])
    book = load_workbook(path)
    sheet = book["points"]
    headers = {c.value: c.column for c in sheet[1]}
    for line in range(2, sheet.max_row + 1):
        sheet.cell(row=line, column=headers["Is C08 right? (Y/N)"], value="Y")
    book.save(path)

    ctx = Context(env={})
    ctx.__dict__.update(db=running.db, store=store)  # the test's database and store, not the environment's
    gold = SPEC.read([path], ctx)
    assert gold.problems == []
    # v1's outcome came from its second reading, over both searches' sections: its first reading isn't scored,
    # and v2 had nothing to read, so no call was made for it
    (example,) = gold.examples
    assert example.case_id == "again-review" and dict(example.label.outcomes) == {"v1": "ANSWERED"}
    assert example.label.unjudged == 0  # v1 is reviewed; a point reviewed but scored elsewhere is never unjudged
    sections = json.loads(example.inputs["sections"])
    assert [s["text"] for s in sections] == [PART, RULE]  # the first's first
    assert json.loads(example.inputs["questions"])[0]["id"] == "v1" and example.inputs["earlier_problem"] == ""
    first_call = SPEC._calls(ctx, run_id("again-review"), "again-review", "")[0]
    assert [s["text"] for s in json.loads(first_call[1]["sections"])] == [PART] and first_call[2] == set()
    with pytest.raises(LookupError, match="covered again since the export"):
        SPEC._calls(ctx, run_id("again-review"), "again-review", "sha256:" + "0" * 64)


def test_a_case_read_once_rebuilds_its_first_reading_to_optimize_on(running, store, tmp_path):
    from openpyxl import load_workbook

    from cfr_v2.evaluation import workbook as wb
    from cfr_v2.evaluation.coverage import Coverage as Review
    from cfr_v2.evaluation.source import Reader, Run
    from cfr_v2.optimize.context import Context
    from cfr_v2.optimize.spec_coverage import SPEC

    ref, _, _ = _start(running, store)
    _, handle = submit(make_request("once-review"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    reader, stage = Reader(running.db, store), Review()
    rows = list(
        stage.rows(
            Run(run_id("once-review"), "once-review", None), reader.results(run_id("once-review"), stage.tasks), reader
        )
    )
    path = tmp_path / "coverage.xlsx"
    wb.write(path, stage.sheets({}), rows, lambda: [("Stage", stage.title)])
    book = load_workbook(path)
    sheet = book["points"]
    headers = {c.value: c.column for c in sheet[1]}
    for line in range(2, sheet.max_row + 1):  # the reviewer says v1 is only partly answered
        sheet.cell(row=line, column=headers["Is C08 right? (Y/N)"], value="N")
        sheet.cell(row=line, column=headers["The right outcome"], value="PARTIAL")
    book.save(path)
    ctx = Context(env={})
    ctx.__dict__.update(db=running.db, store=store)
    gold = SPEC.read([path], ctx)
    (example,) = gold.examples
    assert dict(example.label.outcomes) == {"v1": "PARTIAL"}
    assert [s["text"] for s in json.loads(example.inputs["sections"])] == [RULE]
    for line in range(2, sheet.max_row + 1):  # N, but the outcome C08 gave: no label, and said so
        sheet.cell(row=line, column=headers["The right outcome"], value="ANSWERED")
    book.save(path)
    gold = SPEC.read([path], ctx)
    assert gold.examples == [] and gold.problems == [
        "once-review: points row 2: marked N but given the outcome C08 gave"
    ]


class Worse(Reread):
    """Partly at first; once shown the second search's section too, it says nothing answers: worse, so the first
    reading stands (LDR-0064 §6)."""

    def answer(self, request):
        shown = "".join(m.content for m in request.messages) + json.dumps(request.inputs)
        if "seven calendar days" in shown:
            return {"answers": [{"question_id": "v1", "verdict": "NO", "quotes": [], "applies_when": [], "missing": "all of it", "contradicts": [], "follow_up": None}]}  # fmt: skip
        return super().answer(request)


def test_a_point_whose_first_reading_stood_is_labelled_on_its_first_call(running, store, tmp_path):
    from openpyxl import load_workbook

    from cfr_v2.evaluation import workbook as wb
    from cfr_v2.evaluation.coverage import Coverage as Review
    from cfr_v2.evaluation.source import Reader, Run
    from cfr_v2.optimize.context import Context
    from cfr_v2.optimize.spec_coverage import SPEC

    ref, _, _ = _again(running, store, model=Worse())
    _, handle = submit(make_request("worse-review"), release_manifest_ref=ref)
    assert handle.get_result() == "COVERAGE_READY"
    reader, stage = Reader(running.db, store), Review()
    rows = list(
        stage.rows(
            Run(run_id("worse-review"), "worse-review", None),
            reader.results(run_id("worse-review"), stage.tasks),
            reader,
        )
    )
    assert next(r.values[9] for r in rows if r.values[3] == "v1").startswith("PARTIAL")  # the first reading stood
    path = tmp_path / "coverage.xlsx"
    wb.write(path, stage.sheets({}), rows, lambda: [("Stage", stage.title)])
    book = load_workbook(path)
    sheet = book["points"]
    headers = {c.value: c.column for c in sheet[1]}
    for line in range(2, sheet.max_row + 1):
        sheet.cell(row=line, column=headers["Is C08 right? (Y/N)"], value="Y")
    book.save(path)
    ctx = Context(env={})
    ctx.__dict__.update(db=running.db, store=store)
    (example,) = SPEC.read([path], ctx).examples
    assert dict(example.label.outcomes) == {"v1": "PARTIAL"}
    assert [s["text"] for s in json.loads(example.inputs["sections"])] == [PART]  # the first call: what it read


def test_the_second_search_diagnosis_reads_each_point_searched_again(running, store):
    from cfr_v2.coverage.__main__ import read_searched
    from cfr_v2.coverage.again_summary import lines, tally
    from cfr_v2.results import ResultReader

    better, _, _ = _again(running, store)
    _, handle = submit(make_request("diag-better"), release_manifest_ref=better)
    assert handle.get_result() == "COVERAGE_READY"
    worse, _, _ = _again(running, store, model=Worse())
    _, handle = submit(make_request("diag-worse"), release_manifest_ref=worse)
    assert handle.get_result() == "COVERAGE_READY"
    reader = ResultReader(running.db, store, principal="test", purpose="check")
    read = read_searched(running.db, reader, "cfr-v2-coverage-test")
    cases = [c for c in read if c]
    assert read.unreadable == 0 and len(cases) == 2
    by_outcome = {s.final.outcome.value: s for (s,) in cases}
    improved, kept = by_outcome["ANSWERED"], by_outcome["PARTIAL"]
    assert (improved.first.outcome.value, improved.brought, improved.improved) == ("PARTIAL", "new sections", True)
    assert (kept.first.outcome.value, kept.brought, kept.improved, kept.first_stood) == (
        "PARTIAL",
        "new sections",
        False,
        True,
    )
    assert not improved.first_stood
    assert improved.follow_up == BETTER_QUERY and improved.query == "pending hold"  # as its retrieval asked it
    assert len(improved.sections_first) == len(improved.sections_again) == 1
    text = "\n".join(lines(tally(read_searched(running.db, reader, "cfr-v2-coverage-test"))))
    assert "points searched again: 2, in 2 cases" in text and "diag-" not in text
