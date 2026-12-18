"""The ``c04.routing`` stage handler (LDR-0021).

Reads the claim set from the upstream ``c02.pass2`` artifact (INTERNAL) and nothing else: no
request, transcript, baseline or case categories. Routes every claim (LDR-0020) and returns a
``RoutingResult`` bound to the claim set's hash; a later claim-set revision makes it stale.

What a decision depends on outside the code comes from the run's pinned release manifest: the
knowledge document (an artifact) and the procedure snapshot. The LightRAG store is that snapshot's
store in Postgres, ``cfr_procedures_<hash12>``, checked to hold exactly its procedures (LDR-0049).

Any failed claim fails the stage, so the runner retries it: a case never moves on with a partial
routing. A search the gateway blocks is not a failure: that claim is routed without sections.
"""

from __future__ import annotations

import asyncio
import threading
from collections import Counter
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

import dspy

from cfr_v2.artifacts import ArtifactStore
from cfr_v2.contracts import (
    AuthorizationContext,
    ClaimRoutingOutcome,
    ClaimSetRevision,
    Classification,
    ReleaseManifest,
    RoutingResult,
    canonical_json,
)
from cfr_v2.llm import ModelLoop, model_loop
from cfr_v2.runtime.stages import STAGES, StageHandler, StageInput, StageOutput
from cfr_v2.telemetry import get_logger, record_route, set_attributes, span

from .route import RoutedClaim, decision, route_claim, search_claims
from .router import ROUTE_PROGRAM_ID, ROUTE_VERSION, ClaimInput, Router
from .verticals import VerticalCatalog

logger = get_logger(__name__)

STAGE_ID = "c04.routing"
ROUTE_CONCURRENCY = 4  # claims of one case routed at once; the rate gate still limits the process
# Each stage appends its output to the upstream refs, so the claim set sits at Pass 2's position.
_CLAIM_SET = next(i for i, s in enumerate(STAGES) if s.logical_task_id == "c02.pass2")
_READER = AuthorizationContext(principal=STAGE_ID, purpose="claim set, verticals, procedures")


class RoutingSetupError(RuntimeError):
    """The run's release can't route: a missing pin, store or document. Names refs only."""


@dataclass(frozen=True)
class RoutingContext:
    catalog: VerticalCatalog
    search: Any  # ProcedureSearch
    procedures_ref: str


RoutingResources = Callable[[str | None], RoutingContext]  # manifest ref -> what routing needs


def load_claim_set(store: ArtifactStore, ref: str) -> ClaimSetRevision:
    return ClaimSetRevision.model_validate_json(
        store.get(ref, classification=Classification.INTERNAL, authorization=_READER)
    )


async def route_set(
    claim_set: ClaimSetRevision, context: RoutingContext, lm: dspy.LM, *, trace_id: str | None = None
) -> list[RoutedClaim]:
    """Every claim: the case's searches together (one keyword call, one embedding call; LDR-0044),
    then the router a few claims at once. The first failure cancels the rest and is raised."""
    router = Router(context.catalog)
    gate = asyncio.Semaphore(ROUTE_CONCURRENCY)
    claims = ClaimInput.from_claim_set(claim_set)
    found = await search_claims(claim_set.case_id, claims, context.search, lm, trace_id=trace_id) if claims else []

    async def one(claim: ClaimInput, result) -> RoutedClaim:
        async with gate:
            return await route_claim(
                claim_set.case_id, claim, context.search, router, lm, trace_id=trace_id, found=result
            )

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(c, f)) for c, f in zip(claims, found, strict=True)]
    except* Exception as failed:  # noqa: BLE001 - re-raised as is
        raise failed.exceptions[0] from None  # the runner classifies the error itself (a ModelError, say)
    return [t.result() for t in tasks]


def make_routing_handler(
    store: ArtifactStore, lm: dspy.LM, resources: RoutingResources, *, loop: ModelLoop | None = None
) -> StageHandler:
    def handle(inp: StageInput) -> StageOutput:
        claim_set = load_claim_set(store, inp.upstream_refs[_CLAIM_SET])
        with span("c04.routing", program=ROUTE_PROGRAM_ID, program_version=ROUTE_VERSION) as routing_span:
            routed: list[RoutedClaim] = []
            context = None
            if claim_set.claims:  # no claims (no transcript, say): nothing to route, nothing to pin
                try:
                    context = resources(inp.release_manifest_ref)
                except RoutingSetupError as exc:  # the runner logs only the type; this says what to fix
                    logger.error("routing: run %s can't route: %s", inp.case_run_id, exc)
                    raise
                routed = (loop or model_loop()).run(route_set(claim_set, context, lm, trace_id=inp.trace_id))
            result = RoutingResult(
                claim_set_hash=claim_set.claim_set_hash,
                program_id=ROUTE_PROGRAM_ID,
                program_version=ROUTE_VERSION,
                claims=tuple(r.routing for r in routed),
                procedures_ref=context and context.procedures_ref,
                verticals_sha256=context and context.catalog.sha256,
            )
            outcomes = Counter(r.routing.outcome for r in routed)
            set_attributes(
                routing_span,
                claims=len(routed),
                routed=outcomes[ClaimRoutingOutcome.ROUTED],
                unmapped=outcomes[ClaimRoutingOutcome.UNMAPPED],
                no_eligible=outcomes[ClaimRoutingOutcome.NO_ELIGIBLE_VERTICAL],
                searches_blocked=sum(r.blocked for r in routed),
            )
        for r in routed:
            record_route(decision(r.routing))
        return StageOutput(canonical_json(result))

    return handle


class PinnedRouting:
    """What routing needs for a run's pinned release manifest: the vertical definitions, cached
    per document, and the search over each snapshot's store, opened on first use on the model loop
    (its call workers are bound to that loop), kept, and closed by ``close``. One worker serves the
    releases of several snapshots (LDR-0049; LDR-0024's one store per worker is lifted).

    ``manifests`` resolves a manifest ref; ``open_search`` opens the search over a snapshot. Both
    are parameters so tests can do without a database or a real store.
    """

    def __init__(
        self,
        store: ArtifactStore,
        manifests: Callable[[str], ReleaseManifest],
        open_search: Callable[[str, AsyncExitStack], Any],
        *,
        loop: ModelLoop | None = None,
    ) -> None:
        self.store = store
        self.manifests = manifests
        self.open_search = open_search
        self.loop = loop
        self._catalogs: dict[str, VerticalCatalog] = {}
        self._searches: dict[str, Any] = {}
        self._stack = AsyncExitStack()
        self._lock = threading.Lock()

    def __call__(self, manifest_ref: str | None) -> RoutingContext:
        if manifest_ref is None:
            raise RoutingSetupError("the case run has no release manifest, so nothing says how to route")
        manifest = self.manifests(manifest_ref)
        if manifest.routing_verticals is None or manifest.procedure_snapshot is None:
            raise RoutingSetupError(
                f"release {manifest.ref} pins no routing_verticals or procedure_snapshot: it can't route"
            )
        with self._lock:
            return RoutingContext(
                self._catalog(manifest.routing_verticals),
                self._open(manifest.procedure_snapshot),
                manifest.procedure_snapshot,
            )

    def _catalog(self, ref: str) -> VerticalCatalog:
        catalog = self._catalogs.get(ref)
        if catalog is None:
            raw = self.store.get(ref, classification=Classification.INTERNAL, authorization=_READER)
            catalog = self._catalogs[ref] = VerticalCatalog.parse(raw.decode("utf-8"))
            logger.info("routing: %d verticals from %s", len(catalog.ids), ref)
        return catalog

    def _open(self, procedures_ref: str) -> Any:
        found = self._searches.get(procedures_ref)
        if found is not None:
            return found
        stack = AsyncExitStack()

        async def enter() -> Any:
            try:
                return await self.open_search(procedures_ref, stack)
            except BaseException:
                await stack.aclose()
                raise

        search = (self.loop or model_loop()).run(enter())
        self._stack.push_async_callback(stack.aclose)
        self._searches[procedures_ref] = search
        logger.info("routing: the store of %s opened", procedures_ref)
        return search

    def close(self) -> None:
        with self._lock:
            stack, self._stack, self._searches = self._stack, AsyncExitStack(), {}
        (self.loop or model_loop()).run(stack.aclose())


def store_opener(artifacts: ArtifactStore, url: str, embedder: Any, client: Any):
    """Opens ``procedure.search`` over a snapshot's store in Postgres (LDR-0049), after its checks:
    complete, holding the snapshot, the same embedding model, and exactly the snapshot's procedures.
    A failed check is a ``RoutingSetupError`` naming what to do."""
    from cfr_v2.state import Database

    db = Database(url, max_connections=2)

    async def open_search(procedures_ref: str, stack: AsyncExitStack) -> Any:
        from cfr_v2.procedures.store_search import open_procedure_search
        from cfr_v2.stores.engine import StoreMismatchError
        from cfr_v2.stores.opening import ProcedureStoreError

        try:
            return await open_procedure_search(
                procedures_ref, stack, artifacts=artifacts, db=db, url=url, embedder=embedder, client=client
            )
        except (ProcedureStoreError, StoreMismatchError) as exc:
            raise RoutingSetupError(str(exc)) from exc

    open_search.close = db.close  # type: ignore[attr-defined] - the store records' pool, closed with the worker
    return open_search
