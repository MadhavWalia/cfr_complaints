"""C07: one adapter per evidence service, behind one method (ADR-05, LDR-0047).

An ``EvidenceAdapter`` takes a whole ``EvidenceRequest`` and answers with one ``EvidenceResult``. How it
gets there (a search per point, one call per claim, its own batching, tables and identifiers) is its
own concern. ``run_retrieval`` wraps every adapter alike: the time limit, the retries of an outage,
the trace, failures turned into results, and the check that no point was lost. Every adapter passes
the same contract tests (tests/unit/retrieval/contract.py).

What an adapter raises, and what it means for the case:

- ``ServiceUnavailableError``: the service is down or too slow. Tried again a few times, then
  recorded as FAILED and the case goes on (LDR-0053 decision 6). An adapter turns its client's own
  timeouts into this: a bare ``TimeoutError`` is taken for our database's.
- ``RetrievalFailedError``: no retry can help. Recorded as FAILED at once.
- A ``ValidationError``: what it found breaks the rules for evidence (LDR-0060), such as an event outside
  the dates searched. Asking again gives the same, so it is recorded as FAILED, this service only.
- A permanent ``ModelError``: likewise, with its own code. A retryable one is raised: the gateway
  client has already retried, and the runner re-queues the run, as it does for every stage.
- Anything else (our database or storage, a bug, a misconfigured model) is raised too: it isn't this
  case's evidence that is missing.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError

from cfr_v2.contracts import EvidenceRequest, EvidenceResult, EvidenceResultStatus, ReleaseManifest, TaskStatus
from cfr_v2.llm.client import ModelConfigError, ModelError
from cfr_v2.telemetry import get_logger, record_retrieval, set_attributes, span

logger = get_logger(__name__)


class ServiceUnavailableError(RuntimeError):
    """The service can't be reached or didn't answer in time. ``code`` only: never a message."""

    def __init__(self, code: str = "UNAVAILABLE") -> None:
        super().__init__(code)
        self.code = code


class RetrievalFailedError(RuntimeError):
    """The service can't answer this request, now or later. ``code`` only: never a message."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class RetrievalContext:
    """What a service may need beyond the request, which names accounts only as A1, A2… and no case.

    A service that needs the customer's real identifiers finds them itself, from the case run's
    restricted reference map. Nothing here or in a result ever holds one.
    """

    case_run_id: str
    manifest: ReleaseManifest  # the run's release: the snapshots and stores it pins


class EvidenceAdapter(Protocol):
    service_id: str
    version: str  # the service version in the registry that this adapter answers for
    timeout_sec: float  # one try's limit; a service behind the gateway allows for its retries

    async def retrieve(self, request: EvidenceRequest, context: RetrievalContext) -> EvidenceResult: ...


@dataclass(frozen=True)
class RetrievalSettings:
    attempts: int = 3  # tries while a service is unavailable, the first included
    backoff_sec: float = 2.0  # before the second try, doubling after that
    limit: int = 5  # passages per point (C07 decision 3)
    max_per_document: int = 2
    node_concurrency: int = 4  # one case's retrievals at once (LDR-0053 decision 4)

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> RetrievalSettings:
        d = cls()
        return cls(
            attempts=max(1, int(env.get("CFR_RETRIEVAL_ATTEMPTS", d.attempts))),
            backoff_sec=float(env.get("CFR_RETRIEVAL_BACKOFF_SEC", d.backoff_sec)),
            limit=int(env.get("CFR_RETRIEVAL_LIMIT", d.limit)),
            max_per_document=int(env.get("CFR_RETRIEVAL_MAX_PER_DOCUMENT", d.max_per_document)),
            node_concurrency=max(1, int(env.get("CFR_RETRIEVAL_NODE_CONCURRENCY", d.node_concurrency))),
        )


def failed(adapter: EvidenceAdapter, request: EvidenceRequest, code: str) -> EvidenceResult:
    """Nothing could be told about any point of the request."""
    return EvidenceResult(
        request_id=request.request_id,
        service_id=adapter.service_id,
        service_version=adapter.version,
        status=EvidenceResultStatus.FAILED,
        unanswered_point_ids=request.point_ids,
        error_code=code,
    )


async def run_retrieval(
    adapter: EvidenceAdapter,
    request: EvidenceRequest,
    context: RetrievalContext,
    settings: RetrievalSettings | None = None,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> EvidenceResult:
    """One request answered by its service: always a result that fits it, or an error the run must see."""
    settings = settings or RetrievalSettings()
    if request.service_id != adapter.service_id:
        raise ValueError(f"a request for {request.service_id} was given to {adapter.service_id}")
    with span("c07.retrieve", service=adapter.service_id, points=len(request.points)) as retrieve_span:
        result, attempt = await _answer(adapter, request, context, settings, sleep)
        if not (result.fits(request) and result.service_version == adapter.version):
            logger.error("retrieval: %s answered another request, or lost a point", adapter.service_id)
            result = failed(adapter, request, "RESULT_MISMATCH")
        found = len(result.answered_point_ids)
        set_attributes(
            retrieve_span,
            found=found,
            unanswered=len(request.points) - found,
            outcome=result.error_code or result.status.value,
            attempt=attempt,
        )
        record_retrieval(adapter.service_id, found=found, unanswered=len(request.points) - found)
        return result


async def _answer(
    adapter: EvidenceAdapter,
    request: EvidenceRequest,
    context: RetrievalContext,
    settings: RetrievalSettings,
    sleep: Callable[[float], Awaitable[None]],
) -> tuple[EvidenceResult, int]:
    attempt = 0
    while True:
        attempt += 1
        try:
            async with asyncio.timeout(adapter.timeout_sec) as limit:
                return await adapter.retrieve(request, context), attempt
        except (ServiceUnavailableError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError) and not limit.expired():
                raise  # not our limit: something of ours timed out (the database's driver raises this too)
            code = exc.code if isinstance(exc, ServiceUnavailableError) else "TIMEOUT"
            logger.warning(
                "retrieval: %s unavailable (%s), try %d of %d", adapter.service_id, code, attempt, settings.attempts
            )
            if attempt >= settings.attempts:
                return failed(adapter, request, code), attempt
        except RetrievalFailedError as exc:
            logger.warning("retrieval: %s failed (%s)", adapter.service_id, exc.code)
            return failed(adapter, request, exc.code), attempt
        except ValidationError as exc:
            logger.error("retrieval: %s gave an invalid %s", adapter.service_id, exc.title)  # no values
            return failed(adapter, request, "RESULT_INVALID"), attempt
        except ModelConfigError:
            raise
        except ModelError as exc:
            if exc.task_status is not TaskStatus.FAILED_PERMANENT:
                raise
            logger.warning("retrieval: %s failed (%s)", adapter.service_id, exc.error_code)
            return failed(adapter, request, exc.error_code), attempt
        await sleep(settings.backoff_sec * 2 ** (attempt - 1))
