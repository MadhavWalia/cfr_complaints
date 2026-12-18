"""What every evidence adapter must do (C07, ADR-05's adapter conformance). Subclass ``AdapterContract``
in a service's tests and give it the service's cases; a service isn't done until these pass."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any

from cfr_v2.contracts import (
    EvidenceRequest,
    EvidenceResult,
    EvidenceResultStatus,
    ReleaseManifest,
    RequestPoint,
    VerificationScope,
    request_id_for,
)
from cfr_v2.retrieval import RetrievalContext, RetrievalSettings, run_retrieval

SNAPSHOT = "sha256:" + "4" * 64
CARD_NUMBER = re.compile(r"\b\d{13,19}\b")


def context(**pins) -> RetrievalContext:
    pins = {"procedure_snapshot": SNAPSHOT, "chc_snapshot": SNAPSHOT, **pins}
    return RetrievalContext("run-1", ReleaseManifest.build(release_id="r", **pins))


def request_for(service_id: str, points: tuple[RequestPoint, ...]) -> EvidenceRequest:
    return EvidenceRequest(
        request_id=request_id_for(VerificationScope.CLAIM, "c1", service_id),
        service_id=service_id,
        scope=VerificationScope.CLAIM,
        claim_id="c1",
        points=points,
        statement="the hold was not released",
        account_refs=("A1",),
    )


async def no_wait(_: float) -> None:
    return None


def run(adapter: Any, request: EvidenceRequest, ctx: RetrievalContext | None = None, **settings) -> EvidenceResult:
    return asyncio.run(run_retrieval(adapter, request, ctx or context(), RetrievalSettings(**settings), sleep=no_wait))


@dataclass
class Case:
    """A service set up to answer one way, and the request to give it."""

    adapter: Any
    request: EvidenceRequest


class AdapterContract:
    def answers(self) -> Case:
        """Something is found for the first point and nothing for the second."""
        raise NotImplementedError

    def finds_nothing(self) -> Case:
        raise NotImplementedError

    def cannot_answer(self) -> Case:
        """The service can't answer, now or later."""
        raise NotImplementedError

    def test_it_answers_every_point_asked(self):
        case = self.answers()
        direct = asyncio.run(case.adapter.retrieve(case.request, context()))
        assert direct.fits(case.request)  # itself, not by the wrapper's correction
        result = run(case.adapter, case.request)
        first, second = case.request.point_ids
        assert result.status is EvidenceResultStatus.PARTIAL
        assert (result.answered_point_ids, result.unanswered_point_ids) == ({first}, (second,))
        assert (result.service_id, result.service_version) == (case.adapter.service_id, case.adapter.version)

    def test_its_result_survives_storage_and_names_no_account_number(self):
        case = self.answers()
        stored = run(case.adapter, case.request).model_dump_json()
        assert EvidenceResult.model_validate_json(stored).fits(case.request)
        assert not CARD_NUMBER.search(re.sub(r"[0-9a-f]{64}", "", stored))

    def test_the_same_request_gives_the_same_points(self):
        case = self.answers()
        one, two = (run(case.adapter, case.request) for _ in range(2))
        assert one.answered_point_ids == two.answered_point_ids

    def test_nothing_found_is_an_answer(self):
        case = self.finds_nothing()
        result = run(case.adapter, case.request)
        assert (result.status, result.error_code) == (EvidenceResultStatus.NOT_FOUND, None)

    def test_what_it_cannot_answer_is_failed_with_a_code_and_no_message(self):
        case = self.cannot_answer()
        result = run(case.adapter, case.request)
        assert result.status is EvidenceResultStatus.FAILED
        assert result.unanswered_point_ids == case.request.point_ids
        assert re.fullmatch(r"[A-Z][A-Z_]+", result.error_code)

    def test_it_allows_itself_a_limited_time(self):
        assert 0 < self.answers().adapter.timeout_sec < 3600
