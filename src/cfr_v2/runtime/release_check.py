"""Release compatibility checks (LDR-0022): before admitting cases, and before a worker starts.

A case run keeps the release manifest it was admitted under (ADR-14), and the worker runs the
stages in this code (``STAGES``). When a stage's version in the code moves on, runs admitted under
an older release no longer match: on 2026-11-10 a worker started for a three-case test also ran
about 8,600 queued runs of an older release through C02 and C03, and every one failed at the new
routing stage. These checks stop that before any model is called:

- **Intake** refuses to admit under a release whose stage versions differ from the code's.
- **A worker** lists what is queued, by release, and refuses to start while queued or running jobs
  belong to a release it can't run, or when more are queued than ``--max-queued`` allows.

Both can be overridden on purpose (``--allow-incompatible``). The messages name releases, stages,
versions and counts only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from cfr_v2.contracts import EvidenceServiceRegistry, ReleaseManifest, ServiceKind, ServiceStatus

from .stages import COVERAGE, RETRIEVAL, STAGES, Stage


@dataclass(frozen=True)
class Mismatch:
    stage: str
    code_version: str
    release_version: str | None  # None: the release doesn't name this stage

    def __str__(self) -> str:
        pinned = self.release_version or "nothing"
        return f"{self.stage}: code runs {self.code_version}, release pins {pinned}"


def stage_mismatches(manifest: ReleaseManifest, stages: Sequence[Stage] = STAGES) -> list[Mismatch]:
    """Stages whose version in the release differs from the version this code runs. Retrieval and coverage
    count only when the release lists them: one that doesn't ends its runs earlier (LDR-0053, LDR-0062)."""
    pinned = {p.program_id: p.version for p in manifest.programs}
    late = [
        Mismatch(step.logical_task_id, step.program_version, pinned[step.logical_task_id])
        for step in (RETRIEVAL, COVERAGE)
        if pinned.get(step.logical_task_id, step.program_version) != step.program_version
    ]
    return [
        Mismatch(s.logical_task_id, s.program_version, pinned.get(s.logical_task_id))
        for s in stages
        if pinned.get(s.logical_task_id) != s.program_version
    ] + late


# The pin that names each document service's store (C07 decision 4).
STORE_PINS = {
    "documents.cfr_procedures": "procedure_snapshot",
    "documents.chc": "chc_snapshot",
    "documents.amex_policies": "amex_policies_store",
}


def unpinned_stores(manifest: ReleaseManifest, registry: EvidenceServiceRegistry) -> list[str]:
    """Connected document services whose store the release doesn't pin: their retrievals would be
    planned as runnable, then have nothing to search."""
    problems = []
    for s in registry.services:
        if s.kind is not ServiceKind.DOCUMENT_SEARCH or s.status is not ServiceStatus.AVAILABLE:
            continue
        pin = STORE_PINS.get(s.service_id)
        if pin is None:
            problems.append(f"{s.service_id} is connected, but no release pin names its store")
        elif pin == "chc_snapshot" and manifest.chc_store is not None:
            problems.append(f"{s.service_id} is connected, but is pinned by chc_store: C07 searches a chc_snapshot")
        elif getattr(manifest, pin) is None:
            problems.append(f"{s.service_id} is connected, but the release pins no {pin}")
    return problems


class IncompatibleReleaseError(RuntimeError):
    pass


def has_retrieval(manifest: ReleaseManifest) -> bool:
    return any(p.program_id == RETRIEVAL.logical_task_id for p in manifest.programs)


def retrieval_problems(
    manifest: ReleaseManifest, load_services: Callable[[str], EvidenceServiceRegistry] | None = None
) -> list[str]:
    """Why a release that retrieves can't: every connected store must be pinned (C07 decision 4). Empty
    for a release without retrieval. ``load_services`` reads the caller's registry directory."""
    if not has_retrieval(manifest):
        return []
    if manifest.evidence_services is None:
        return ["it pins no evidence_services"]
    from cfr_v2.registry import evidence_services

    try:
        registry = (load_services or evidence_services.load_services)(manifest.evidence_services)
    except evidence_services.EvidenceServiceError as exc:
        return [str(exc)]
    return unpinned_stores(manifest, registry)


def require_compatible(
    manifest: ReleaseManifest,
    stages: Sequence[Stage] = STAGES,
    load_services: Callable[[str], EvidenceServiceRegistry] | None = None,
) -> None:
    mismatches = stage_mismatches(manifest, stages)
    if mismatches:
        raise IncompatibleReleaseError(
            f"release {manifest.ref} doesn't match this code: " + "; ".join(str(m) for m in mismatches)
        )
    problems = retrieval_problems(manifest, load_services)
    if problems:
        raise IncompatibleReleaseError(f"release {manifest.ref} can't retrieve: " + "; ".join(problems))


@dataclass(frozen=True)
class QueuedRelease:
    manifest_ref: str
    queued: int
    running: int
    mismatches: tuple[Mismatch, ...]
    unknown: bool = False  # the manifest was never pinned, so nothing says what it runs

    @property
    def compatible(self) -> bool:
        return not self.unknown and not self.mismatches


QUEUE_SQL = (
    "SELECT c.release_manifest_ref, j.status, count(*) FROM workflow_job j"
    " JOIN case_run c USING (case_run_id) WHERE j.status IN ('QUEUED', 'RUNNING') GROUP BY 1, 2"
)


def assess_queue(
    rows: Iterable[tuple[str, str, int]],
    resolve: Callable[[str], ReleaseManifest],
    stages: Sequence[Stage] = STAGES,
) -> list[QueuedRelease]:
    """``rows``: (manifest ref, job status, count) for queued and running jobs. ``resolve`` loads a
    pinned manifest and raises for one that was never pinned."""
    counts: dict[str, dict[str, int]] = {}
    for ref, status, count in rows:
        counts.setdefault(ref, {})[status] = int(count)
    found = []
    for ref, by_status in sorted(counts.items()):
        try:
            mismatches, unknown = tuple(stage_mismatches(resolve(ref), stages)), False
        except Exception:  # noqa: BLE001 - an unknown release is reported, not raised
            mismatches, unknown = (), True
        found.append(QueuedRelease(ref, by_status.get("QUEUED", 0), by_status.get("RUNNING", 0), mismatches, unknown))
    return found


def queue_problems(releases: Sequence[QueuedRelease]) -> list[str]:
    """Queued or running jobs this code can't run, by release."""
    problems = []
    for r in releases:
        jobs = f"{r.queued} queued and {r.running} running"
        if r.unknown:
            problems.append(f"{jobs} under {r.manifest_ref}, a release that was never pinned")
        elif r.mismatches:
            detail = "; ".join(str(m) for m in r.mismatches)
            problems.append(f"{jobs} under {r.manifest_ref}, which doesn't match this code ({detail})")
    return problems


def store_problems(
    releases: Sequence[QueuedRelease],
    resolve: Callable[[str], ReleaseManifest],
    check_store: Callable[[str], None],
    check_chc_store: Callable[[str], None] | None = None,
    load_services: Callable[[str], EvidenceServiceRegistry] | None = None,
) -> list[str]:
    """Releases with work whose snapshots' stores can't be searched (LDR-0049). Without the procedures'
    each run would spend Pass 1, Pass 2 and C03's model calls, then fail at routing; without CHC's, a
    release that retrieves would record every servicing question as failed. The checks raise, with
    what to do, for a snapshot whose store is missing or unfinished."""
    problems = []
    for r in releases:
        if not r.compatible or not (r.queued or r.running):
            continue
        manifest = resolve(r.manifest_ref)
        problems += [
            f"{r.queued} queued and {r.running} running under {r.manifest_ref}, which can't retrieve: {p}"
            for p in retrieval_problems(manifest, load_services)  # admitted with --allow-incompatible
        ]
        checks = [(check_store, manifest.procedure_snapshot)]
        if has_retrieval(manifest) and check_chc_store is not None:
            checks.append((check_chc_store, manifest.chc_snapshot))
        for check, snapshot in checks:
            if snapshot is None:
                continue
            try:
                check(snapshot)
            except Exception as exc:  # noqa: BLE001 - reported, with what to do, not raised
                problems.append(f"{r.queued} queued and {r.running} running under {r.manifest_ref}: {exc}")
    return problems


def over_cap(releases: Sequence[QueuedRelease], max_queued: int | None) -> str | None:
    queued = sum(r.queued for r in releases)
    if max_queued is not None and queued > max_queued:
        return f"{queued} jobs queued, more than --max-queued {max_queued}"
    return None
