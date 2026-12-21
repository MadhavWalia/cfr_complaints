"""Worker process: run case-run jobs from the Postgres queue until stopped.

    python -m cfr_v2.runtime --max-cases 10       # run at most 10 queued cases, then stop
    python -m cfr_v2.runtime --max-calls 500      # take no new case once 500 model calls are made
    python -m cfr_v2.runtime --no-limit           # run everything queued, and whatever arrives
    python -m cfr_v2.runtime --max-cases 10 --max-queued 10   # and don't start if more than 10 wait

Every queued case calls the models, so a limit must be given, or ``--no-limit`` (LDR-0056). At a limit
the worker finishes the cases it has and stops; nothing fails, and the rest stay queued.

Before starting, it lists the queued jobs by release and refuses to start while any belong to a
release whose stage versions differ from this code's (LDR-0022), or when more are queued than
``--max-queued``. ``--allow-incompatible`` starts anyway.

Stops on SIGTERM or Ctrl+C: waits up to ``--drain-timeout`` for running jobs, then
hands the rest back so another worker takes them at once (LDR-0011). Configuration
comes from the environment (see ``.env.example``).
"""

from __future__ import annotations

import argparse
import signal
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

from cfr_v2.artifacts import S3ArtifactStore, S3Settings
from cfr_v2.contracts import AuthorizationContext, Lane
from cfr_v2.telemetry import get_logger, init_telemetry, shutdown_telemetry

from .app import start_runtime, stop_runtime
from .context import Runtime
from .limits import WorkLimit
from .plan_exec import Retrieval
from .settings import RuntimeSettings
from .stages import StageHandler, default_handlers

if TYPE_CHECKING:
    from cfr_v2.llm import GatewayEmbeddingClient, Metered

logger = get_logger("cfr_v2.runtime.worker")  # not __name__: run as -m, that is "__main__", outside cfr_v2's logging
_ROUTING_READER = AuthorizationContext(principal="c04.routing", purpose="release manifest")
_RETRIEVAL_READER = AuthorizationContext(principal="c07.retrieval", purpose="release manifest")
_MANIFEST_READER = AuthorizationContext(principal="worker", purpose="queued releases")


def gateway_clients() -> tuple[Metered, GatewayEmbeddingClient]:
    """The worker's one client of each kind: its limits and its 429 cooldown cover the whole process
    (LDR-0013), so routing and retrieval must share them. The chat client counts its calls, for ``--max-calls``."""
    from cfr_v2.llm import GatewayEmbeddingClient, GatewayModelClient, GatewaySettings, Metered

    return Metered(GatewayModelClient(GatewaySettings.from_env())), GatewayEmbeddingClient()


def stage_handlers(
    store: S3ArtifactStore,
    on_stop: list[Callable[[], None]] | None = None,
    clients: tuple[Metered, GatewayEmbeddingClient] | None = None,
) -> dict[str, StageHandler]:
    """Real components where they exist (C02 Pass 1 and Pass 2, C03, C04, C05), placeholders for the rest.

    Pass 2's evidence source taxonomy is the one the run's pinned release manifest names
    (``evidence-sources-1`` when it names none); each claim set records the version used.
    C04 routes with the knowledge document and procedure snapshot the manifest pins, over the
    snapshot's store in Postgres (``cfr_procedures_<hash12>`` in ``CFR_STORES_DATABASE_URL``, checked
    and opened on first use, LDR-0049). C05
    verifies with the manifest's knowledge document and evidence services, and the sections of the
    snapshot routing searched; it plans against the same services registry (flow.md). ``on_stop``
    gets what must be closed when the worker stops.
    """
    from cfr_v2.llm.dspy_lm import gateway_lm
    from cfr_v2.planning import PinnedServices, make_planning_handler
    from cfr_v2.registry import load_pinned
    from cfr_v2.registry.evidence_services import load_services
    from cfr_v2.registry.evidence_sources import PinnedTaxonomies
    from cfr_v2.routing.handler import PinnedRouting, make_routing_handler, store_opener
    from cfr_v2.selection import make_selection_handler
    from cfr_v2.stores import stores_url
    from cfr_v2.understanding import make_pass1_handler, make_pass2_handler
    from cfr_v2.verification.handler import PinnedVerification, make_verification_handler

    from . import context

    client, embedder = clients or gateway_clients()
    lm = gateway_lm(client, client.inner.settings.model_id)
    taxonomies = PinnedTaxonomies(store, db=lambda: context.current().db)  # the pool opens with the runtime
    open_search = store_opener(store, stores_url(), embedder, client)
    routing = PinnedRouting(
        store,
        lambda ref: load_pinned(ref, store=store, db=context.current().db, authorization=_ROUTING_READER),
        open_search,
    )
    if on_stop is not None:
        on_stop += [routing.close, open_search.close]

    def manifest(ref: str):
        return load_pinned(ref, store=store, db=context.current().db, authorization=_ROUTING_READER)

    verification = PinnedVerification(store, manifest, load_services)
    services = PinnedServices(manifest, load_services)
    return {
        **default_handlers(),
        "c02.pass1": make_pass1_handler(store, lm),
        "c02.pass2": make_pass2_handler(store, lm, taxonomies),
        "c03.primary_selection": make_selection_handler(store, lm),
        "c04.routing": make_routing_handler(store, lm, routing),
        "c05.verification": make_verification_handler(store, lm, verification),
        "c05.planning": make_planning_handler(store, services),
    }


def plan_retrieval(
    store: S3ArtifactStore,
    on_stop: list[Callable[[], None]],
    clients: tuple[Metered, GatewayEmbeddingClient],
) -> Retrieval:
    """What runs the plans of releases that have retrieval (C07): the document services' adapters, over
    the stores those releases pin, each opened on first use; and C08's reading, for releases that list it.
    No other service is connected yet."""
    from cfr_v2.coverage.run import Coverage
    from cfr_v2.llm import model_loop
    from cfr_v2.llm.dspy_lm import gateway_lm
    from cfr_v2.registry import load_pinned
    from cfr_v2.retrieval import RetrievalSettings, document_adapters
    from cfr_v2.state import Database
    from cfr_v2.stores import stores_url

    from . import context

    settings = RetrievalSettings.from_env()
    url = stores_url()
    stores = Database(url, max_connections=2)
    client, embedder = clients
    adapters = document_adapters(store, stores, url, embedder, client, settings)
    on_stop += [lambda adapter=a: model_loop().run(adapter.close()) for a in adapters.values()]
    on_stop.append(stores.close)
    return Retrieval(
        lambda ref: load_pinned(ref, store=store, db=context.current().db, authorization=_RETRIEVAL_READER),
        adapters,
        settings,
        coverage=Coverage(gateway_lm(client, client.inner.settings.model_id)),
    )


def queue_is_runnable(
    settings: RuntimeSettings, store: S3ArtifactStore, *, max_queued: int | None, allow_incompatible: bool
) -> bool:
    """What is queued, by release, before any of it runs (LDR-0022). False: don't start."""
    from cfr_v2.registry import load_pinned
    from cfr_v2.state import Database
    from cfr_v2.stores import StoreKind, StoreRecords, stores_url
    from cfr_v2.stores.opening import procedure_store, snapshot_store

    from .release_check import QUEUE_SQL, assess_queue, over_cap, queue_problems, store_problems

    db = Database(settings.state_database_url, max_connections=1)
    stores = Database(stores_url(), max_connections=1)
    try:
        with db.transaction() as tx:
            rows = [tuple(r) for r in tx.all(QUEUE_SQL)]

        def resolve(ref: str):
            return load_pinned(ref, store=store, db=db, authorization=_MANIFEST_READER)

        releases = assess_queue(rows, resolve)
        problems = queue_problems(releases) + store_problems(
            releases,
            resolve,
            lambda snapshot: procedure_store(StoreRecords(stores), snapshot),
            lambda snapshot: snapshot_store(StoreRecords(stores), StoreKind.CHC, snapshot),
        )
    finally:
        db.close()
        stores.close()
    for r in releases:
        logger.info(
            "worker: %d queued, %d running under %s (%s)",
            r.queued,
            r.running,
            r.manifest_ref,
            "matches this code" if r.compatible else "doesn't match this code",
        )
    if not releases:
        logger.info("worker: nothing queued")
    runnable = True
    for problem in problems:
        logger.error("worker: %s", problem)
    if problems and not allow_incompatible:
        logger.error(
            "worker: not starting. Those runs would call the models, then fail or run stages their release "
            "didn't pin. Readmit them under the current release, bring in the store named, or start with "
            "--allow-incompatible"
        )
        runnable = False
    cap = over_cap(releases, max_queued)
    if cap:
        logger.error("worker: not starting: %s", cap)
        runnable = False
    return runnable


def wait_for_stop(stop: threading.Event, runtime: Runtime, *, poll_sec: float = 0.5) -> None:
    """Until told to stop, or the limit is reached and the cases taken have finished."""
    announced = False
    while not stop.wait(poll_sec):
        why = runtime.limit.reached() if runtime.limit is not None else None
        if why and not announced:
            logger.info("worker: limit reached: %s. Finishing the cases it has; the rest stay queued", why)
            announced = True
        if why and runtime.runner.idle():
            return


def _at_least_one(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.runtime", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--lanes", default="batch,realtime", help="comma-separated lanes to serve (default: batch,realtime)"
    )
    parser.add_argument("--drain-timeout", type=float, default=30.0, help="seconds to wait for running jobs on stop")
    parser.add_argument("--max-cases", type=_at_least_one, metavar="N", help="run at most this many cases, then stop")
    parser.add_argument(
        "--max-calls",
        type=_at_least_one,
        metavar="N",
        help="take no new case once this many model calls are made, then stop; running cases finish, so it can go over",
    )
    parser.add_argument("--no-limit", action="store_true", help="run everything queued, and whatever arrives")
    parser.add_argument(
        "--max-queued",
        type=int,
        help="don't start if more jobs than this are queued (each runs real model calls)",
    )
    parser.add_argument(
        "--allow-incompatible",
        action="store_true",
        help="start even though queued jobs belong to a release whose stage versions differ from this code's",
    )
    args = parser.parse_args(argv)
    try:
        lanes = [Lane(name.strip()) for name in args.lanes.split(",") if name.strip()]
    except ValueError as exc:
        parser.error(str(exc))
    if not lanes:
        parser.error("at least one lane is required")
    limited = args.max_cases is not None or args.max_calls is not None
    if limited == args.no_limit:
        parser.error("give --max-cases or --max-calls (every queued case calls the models), or --no-limit, not both")

    init_telemetry(service_name="cfr-v2-worker")  # ee_config resolves its file, as for redaction
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())

    store = S3ArtifactStore(S3Settings.from_env())
    settings = RuntimeSettings.from_env()
    if not queue_is_runnable(settings, store, max_queued=args.max_queued, allow_incompatible=args.allow_incompatible):
        shutdown_telemetry()
        return 2
    on_stop: list[Callable[[], None]] = []
    clients = gateway_clients()
    limit = None
    if limited:
        limit = WorkLimit(max_cases=args.max_cases, max_calls=args.max_calls, calls=lambda: clients[0].sent)
    runtime = start_runtime(
        settings,
        store,
        handlers=stage_handlers(store, on_stop, clients),
        listen_lanes=lanes,
        retrieval=plan_retrieval(store, on_stop, clients),
        limit=limit,
    )
    try:
        wait_for_stop(stop, runtime)
        logger.info("worker: stopping (drain timeout %.0fs)", args.drain_timeout)
    finally:
        stop_runtime(workflow_completion_timeout_sec=args.drain_timeout, closing=on_stop)
        shutdown_telemetry()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
