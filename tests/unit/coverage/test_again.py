"""The second search (LDR-0064): which points, the plan revision, and which outcome stands."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from cfr_v2.contracts import (
    CoverageReason,
    ExecutionPlan,
    PlannerSource,
    PlanRevisionTrigger,
    PointOutcome,
    PointPriority,
    RevisedPlan,
    SearchSpec,
    TaskEdge,
    TaskKind,
    TaskNode,
    UnansweredReason,
    VerificationScope,
)
from cfr_v2.coverage.again import (
    AGAIN,
    SECOND_SEARCHES_PER_CASE,
    better,
    choose,
    new_sections,
    qualifies,
    revise,
    searches_again,
)
from tests.unit.contracts.test_coverage import RECORDS, point, quote, source
from tests.unit.coverage.test_rules import CHC, PROCEDURES, a_passage, got

R = UnansweredReason
ANSWERED, PARTIAL, NOT_FOUND, UNAVAILABLE = PointOutcome
BETTER = SearchSpec(query="how long a hold on a co-brand card lasts", low_level_keywords=("hold",))
H = "sha256:" + "e" * 64


def open_point(outcome=NOT_FOUND, point_id="v1", sources=(), **kw):
    kw.setdefault("follow_up", BETTER)
    if outcome is PARTIAL:
        kw.setdefault("quotes", (quote(),))
        kw.setdefault("missing", "the co-brand card")
    return point(outcome, *sources, point_id=point_id, **kw)


def points(*claims_points):
    """A verification set's shape, as ``choose`` reads it: claims in order, and points with their claim."""
    claims = [SimpleNamespace(claim_id=c) for c in dict.fromkeys(c for c, _ in claims_points if c)]
    return SimpleNamespace(claims=claims, points=[SimpleNamespace(point_id=p, claim_id=c) for c, p in claims_points])


# --- which points --------------------------------------------------------------------------


def test_only_essential_guidance_points_that_fell_short_with_a_better_search_qualify():
    assert qualifies(open_point(NOT_FOUND)) and qualifies(open_point(PARTIAL))
    assert not qualifies(open_point(NOT_FOUND, follow_up=None))
    assert not qualifies(open_point(NOT_FOUND).model_copy(update={"priority": PointPriority.SUPPORTING}))
    assert not qualifies(point(ANSWERED, quotes=(quote(),)))
    assert not qualifies(point(UNAVAILABLE, source(RECORDS, R.NOT_CONNECTED), reason=R.NOT_CONNECTED))
    assert not qualifies(open_point(PARTIAL, sources=(source(), source(RECORDS, R.NOT_CONNECTED))))  # records too
    assert not qualifies(
        open_point(NOT_FOUND, sources=(source(), source(reason=R.FAILED, second=True)))
    )  # never a third


def test_at_most_three_not_found_first_then_in_claim_and_point_order():
    covered = {
        "v1": open_point(PARTIAL, "v1"),
        "v2": open_point(NOT_FOUND, "v2"),
        "v3": open_point(PARTIAL, "v3"),
        "v4": open_point(NOT_FOUND, "v4"),
        "v5": open_point(NOT_FOUND, "v5"),
        "v6": open_point(NOT_FOUND, "v6", follow_up=None),
    }
    shape = points(("c2", "v1"), ("c2", "v2"), (None, "v3"), ("c1", "v4"), (None, "v5"), ("c1", "v6"))
    shape.claims = [SimpleNamespace(claim_id="c1"), SimpleNamespace(claim_id="c2")]
    chosen = choose(shape, covered)
    assert len(chosen) == SECOND_SEARCHES_PER_CASE
    # NOT_FOUND first: c1's v4, then c2's v2, then the case-level v5; no PARTIAL is left a place
    assert [c.point_id for c in chosen] == ["v4", "v2", "v5"]
    assert choose(points(("c1", "v1")), {"v1": point(ANSWERED, quotes=(quote(),))}) == ()


# --- the revision ------------------------------------------------------------------------------


def coverage_node(claim="c1"):
    return TaskNode(
        node_id=f"coverage.{claim}",
        kind=TaskKind.COVERAGE,
        capability_id="c08.coverage",
        capability_version="cover-2",
        scope=VerificationScope.CLAIM,
        claim_id=claim,
    )


def first_plan(*retrieved):
    nodes = [r.node for r in retrieved] + [coverage_node()]
    return ExecutionPlan(
        run_id="run-1",
        revision=0,
        claim_set_hash="a" * 64,
        planner=PlannerSource.TEMPLATE,
        nodes=tuple(nodes),
        edges=tuple(TaskEdge(upstream=r.node.node_id, downstream="coverage.c1") for r in retrieved),
        verification_ref=H,
        routing_ref=H,
        evidence_services_version="evidence-services-3",
        runnable_retrievals=sum(1 for r in retrieved if r.node.runnable),
    )


def test_the_revision_asks_every_store_first_asked_with_only_the_chosen_points_and_their_better_search():
    chc = got(CHC, a_passage(CHC), a_passage(CHC, "v2"), points=("v1", "v2"))
    procedures = got(PROCEDURES, a_passage(PROCEDURES), points=("v1",))
    records = got(RECORDS, reason=R.NOT_CONNECTED, points=("v1",))
    plan = first_plan(chc, procedures, records)
    revised = revise(plan, [open_point(NOT_FOUND, "v1")], [chc, procedures, records])
    assert isinstance(revised, RevisedPlan)
    assert revised.revision.trigger is PlanRevisionTrigger.MORE_EVIDENCE_REQUESTED
    assert (revised.revision.previous_revision, revised.plan.revision) == (0, 1)
    added = {n.node_id: n for n in revised.plan.nodes if n.node_id.endswith(AGAIN)}
    assert set(added) == {f"retrieve.c1.{CHC}{AGAIN}", f"retrieve.c1.{PROCEDURES}{AGAIN}"}  # records never
    assert set(revised.revision.added_node_ids) == set(added)
    for node in added.values():
        assert node.point_ids == ("v1",) and node.request.point_ids == ("v1",)  # v2 isn't asked again
        assert node.request.points[0].search == BETTER
        first = next(n for n in plan.nodes if f"{n.node_id}{AGAIN}" == node.node_id)
        assert node.request.request_id == first.request.request_id  # stable across revisions
    assert revised.plan.runnable_retrievals == plan.runnable_retrievals + 2
    assert {(e.upstream, e.downstream) for e in revised.plan.edges} >= {(i, "coverage.c1") for i in added}
    assert set(revised.plan.nodes) >= set(plan.nodes)  # everything already done stays


def test_a_revision_must_add_something_and_never_starts_a_plan():
    records = got(RECORDS, reason=R.NOT_CONNECTED, points=("v1",))
    with pytest.raises(ValueError, match="no document store"):
        revise(first_plan(records), [open_point(NOT_FOUND, "v1")], [records])
    chc = got(CHC, a_passage(CHC))
    revised = revise(first_plan(chc), [open_point(NOT_FOUND, "v1")], [chc])
    with pytest.raises(ValidationError, match="adds tasks"):
        RevisedPlan(plan=revised.plan, revision=revised.revision.model_copy(update={"added_node_ids": ()}))
    with pytest.raises(ValidationError, match="the first plan"):
        RevisedPlan(
            plan=revised.plan,
            revision=revised.revision.model_copy(
                update={"trigger": PlanRevisionTrigger.INITIAL, "previous_revision": None}
            ),
        )


# --- which outcome stands --------------------------------------------------------------------


def test_new_sections_are_those_the_first_search_didnt_find():
    first = [got(CHC, a_passage(CHC))]
    same = [got(CHC, a_passage(CHC), second=True)]
    other = a_passage(CHC).model_copy(update={"section_index": 7})
    assert not new_sections("v1", first, same)
    assert new_sections("v1", first, [got(CHC, other, second=True)])
    assert not new_sections("v2", first, [got(CHC, other, second=True)])  # another point's


TRIED = (source(second=True),)


def test_the_second_reading_stands_unless_it_is_worse():
    first = open_point(PARTIAL)
    answered = point(ANSWERED, source(), *TRIED, quotes=(quote(),))
    assert better(first, answered, TRIED) is answered
    same = open_point(PARTIAL, sources=(source(), *TRIED), missing="still the co-brand card")
    assert better(first, same, TRIED) is same  # it read everything the first did, and more
    worse = open_point(NOT_FOUND, sources=(source(), *TRIED))
    kept = better(first, worse, TRIED)
    assert kept.outcome is PARTIAL and kept.quotes == first.quotes and kept.searched_again
    lost = point(UNAVAILABLE, source(), *TRIED, reason=CoverageReason.NOT_VERIFIED)
    assert better(first, lost, TRIED).outcome is PARTIAL


def test_nothing_new_keeps_the_first_and_shows_the_search_was_tried():
    first = open_point(NOT_FOUND)
    gave_nothing = (source(reason=R.NOTHING_FOUND, second=True),)
    kept = better(first, None, gave_nothing)
    assert kept.outcome is NOT_FOUND and kept.searched_again and kept.sources[-1] == gave_nothing[0]


def test_sections_where_the_first_search_had_none_replace_nothing_came_back():
    """'Nothing came back' is no longer true once the second search brought sections, even unread ones."""
    first = open_point(NOT_FOUND, sources=(source(reason=R.NOTHING_FOUND),), reason=R.NOTHING_FOUND)
    unread = point(UNAVAILABLE, source(reason=R.NOTHING_FOUND), *TRIED, reason=CoverageReason.NOT_VERIFIED)
    assert better(first, unread, TRIED) is unread


def test_a_version_says_whether_it_searches_again():
    assert not searches_again("cover-1") and searches_again("cover-2")
    with pytest.raises(ValueError):
        searches_again("cover-0")
