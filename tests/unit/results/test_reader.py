"""The INTERNAL-only reader of a run's stage results (LDR-0055)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest

from cfr_v2.artifacts import ArtifactAccessDeniedError, ArtifactNotFoundError, InMemoryArtifactStore
from cfr_v2.contracts import Classification
from cfr_v2.results import NotShown, ResultReader, RunResults, StageResult, Withheld, read_run
from cfr_v2.results.reader import CLASSIFICATIONS_SQL, TASKS_SQL

AT = datetime(2026, 11, 12, 9, 0, tzinfo=UTC)
BASELINE = {"accounts": [{"account_ref": "A1"}]}


class FakeDb:
    """Answers the classification lookup only: which buckets hold a sha256."""

    def __init__(self, classifications: dict[str, set[str]]):
        self.classifications = classifications

    @contextmanager
    def transaction(self):
        db = self

        class Tx:
            def column(self, sql, params):
                assert sql == CLASSIFICATIONS_SQL
                return sorted(db.classifications.get(params["sha"], set()))

        yield Tx()


def _result(*refs: str, task: str = "c02.pass2") -> StageResult:
    return StageResult(task, "v1", "SUCCEEDED", None, refs, AT)


def _put(store, body: bytes, classification=Classification.INTERNAL) -> str:
    return store.put(body, media_type="application/json", classification=classification).metadata.ref


def _reader(store, stored: dict[str, str]) -> ResultReader:
    db = FakeDb({ref.removeprefix("sha256:"): {classification} for ref, classification in stored.items()})
    return ResultReader(db, store, principal="test", purpose="check")


def test_only_internal_results_of_the_run_itself_are_read():
    store = InMemoryArtifactStore()
    internal, node, other = (_put(store, body) for body in (b'{"claims": []}', b'{"status": "FOUND"}', b"{}"))
    restricted = _put(store, b"transcript", Classification.RESTRICTED)
    reader = _reader(store, {internal: "INTERNAL", node: "INTERNAL", other: "INTERNAL", restricted: "RESTRICTED"})
    run = RunResults((_result(internal, restricted),), (_result(node, task="retrieve.c1.documents.chc"),))
    assert reader.result(run, internal) == b'{"claims": []}'
    assert reader.result(run, node) == b'{"status": "FOUND"}'
    for ref in (restricted, other, "../etc/passwd"):
        with pytest.raises(NotShown):  # RESTRICTED, or not one of this run's results
            reader.result(run, ref)


def test_a_reader_is_refused_restricted_artifacts_whatever_the_database_says():
    store = InMemoryArtifactStore()
    restricted = _put(store, b"transcript", Classification.RESTRICTED)
    reader = _reader(store, {restricted: "INTERNAL"})  # listed wrongly
    with pytest.raises(ArtifactNotFoundError):  # only the INTERNAL bucket is looked in
        reader.internal(restricted)
    assert reader.authorization.allowed_classifications == frozenset({"INTERNAL"})
    with pytest.raises(ArtifactAccessDeniedError):
        store.get(restricted, classification=Classification.RESTRICTED, authorization=reader.authorization)


def test_each_caller_reads_under_its_own_name():
    seen = []

    class Store:
        def get(self, ref, *, classification, authorization):
            seen.append(authorization.principal)
            return b"{}"

    ref = "sha256:" + "a" * 64
    for principal in ("console", "evaluation"):
        ResultReader(FakeDb({"a" * 64: {"INTERNAL"}}), Store(), principal=principal, purpose="x").internal(ref)
    assert seen == ["console", "evaluation"]


def test_only_the_baseline_pass2_names_is_read_and_only_if_internal():
    store = InMemoryArtifactStore()
    profile = _put(store, json.dumps(BASELINE).encode())
    ref_map = _put(store, b'{"entries": []}', Classification.RESTRICTED)
    reader = _reader(store, {profile: "INTERNAL", ref_map: "RESTRICTED"})
    run = RunResults((_result("sha256:" + "c" * 64),))
    assert json.loads(reader.baseline(run, {"baseline_profile_ref": profile})) == BASELINE
    for pass2 in ({"baseline_profile_ref": ref_map}, {"baseline_profile_ref": "../x"}, {}, None):
        with pytest.raises(NotShown):
            reader.baseline(run, pass2)
    with pytest.raises(NotShown):  # a run without a Pass 2 result names no baseline
        reader.baseline(RunResults(()), {"baseline_profile_ref": profile})


def test_evidence_says_why_a_retrieval_isnt_shown_and_leaves_out_unconnected_services():
    store = InMemoryArtifactStore()
    found, hidden = _put(store, b'{"status": "FOUND"}'), _put(store, b"{}", Classification.RESTRICTED)
    lost = "sha256:" + "d" * 64  # listed, but not in the store
    reader = _reader(store, {found: "INTERNAL", hidden: "RESTRICTED", lost: "INTERNAL"})
    run = RunResults((), (_result(found, hidden, lost, task="retrieve.x"),))
    index = {
        "entries": [
            {"node_id": "a", "status": "FOUND", "result_ref": found},
            {"node_id": "b", "status": "FOUND", "result_ref": hidden},
            {"node_id": "c", "status": "FOUND", "result_ref": lost},
            {"node_id": "d", "status": "NOT_AVAILABLE"},
        ]
    }
    evidence = reader.evidence(run, index)
    assert evidence == {
        "a": {"status": "FOUND"},
        "b": Withheld("It isn't INTERNAL, so it isn't shown."),
        "c": Withheld("Can't read it from the artifact store (ArtifactNotFoundError)."),
    }
    assert reader.evidence(run, None) == {}


def test_a_run_is_its_stages_and_its_retrievals_and_an_unknown_one_is_none():
    class Db:
        @contextmanager
        def transaction(self):
            class Tx:
                def one(self, sql, params):
                    return (1,) if params["run"] == "run-1" else None

                def all(self, sql, params):
                    assert sql == TASKS_SQL
                    return [
                        ("c05.planning", "v1", "SUCCEEDED", None, ["sha256:a"], AT),
                        ("retrieve.c1", "v1", "FAILED_PERMANENT", "X", None, AT),
                    ]

            yield Tx()

    run = read_run(Db(), "run-1")
    assert [s.task for s in run.stages] == ["c05.planning"]
    assert [(n.task, n.refs) for n in run.nodes] == [("retrieve.c1", ())]
    assert read_run(Db(), "gone") is None
