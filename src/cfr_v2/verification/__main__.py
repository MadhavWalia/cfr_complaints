"""C05 verification trial: verify a sample of routed cases, outside the workflow (verification-stage.md).

    python -m cfr_v2.verification --release cfr-v2-phase-g --sample 50 --seed v1 --out verification_trial

Reads each case's stored claim set (``c02.pass2``) and routing result (``c04.routing``) under the
release, as the evaluation export does (INTERNAL only, read-only), and verifies it as the stage
will (``verify_case``). Writes, to ``--out``: one ``VerificationSet`` per case (``sets/``) and
``verification.xlsx``, the review workbook the evaluation page scores (``python -m cfr_v2.evaluation
score verification verification.xlsx``). Prints the stats that need no review: points per claim,
services named, corrections, model calls, tokens and time. Both files hold case text: keep them local.

The knowledge document is the release's pinned one unless ``--verticals`` names another (a revised
copy, say); the procedure sections come from the snapshot each case was routed against.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median

from cfr_v2.contracts import (
    AuthorizationContext,
    ClaimSetRevision,
    Classification,
    RoutingResult,
    VerificationScope,
    VerificationSet,
    canonical_json,
)
from cfr_v2.routing.verticals import VerticalCatalog

from .program import VERIFY_VERSION

DEFAULT_SERVICES = "evidence-services-3"  # for a release that pins none; planning refuses a mismatch (LDR-0052)
_READER = AuthorizationContext(principal="c05.verification trial", purpose="baseline, verticals, procedures")


@dataclass
class Outcome:
    case_no: str
    case_run_id: str
    pass2: dict | None = None
    verification: VerificationSet | None = None
    repeat: VerificationSet | None = None  # a second run of the same case (--repeat, LDR-0052 §8)
    repeat_error: str | None = None  # the second run's failure: the first still counts
    seconds: float = 0.0
    error: str | None = None  # the exception type only: messages can quote the case


def p90(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, -(-9 * len(ordered) // 10) - 1)]


def describe(name: str, counts: Sequence[int]) -> str:
    if not counts:
        return f"{name}: none"
    return (
        f"{name}: {len(counts)}, mean {mean(counts):.2f}, median {median(counts):g}, "
        f"p90 {p90(counts):g}, max {max(counts)}"
    )


def summary(outcomes: Sequence[Outcome], registry, metered, elapsed: float) -> list[str]:
    done = [o.verification for o in outcomes if o.verification is not None]
    failed = Counter(o.error for o in outcomes if o.error)
    out = [f"{len(done)} cases verified, {sum(failed.values())} failed" + (f" ({dict(failed)})" if failed else "")]
    per_claim: dict[str, list[int]] = {}
    case_level: list[int] = []
    for vs in done:
        for c in vs.claims:
            if c.vertical_id:
                per_claim.setdefault(c.vertical_id, []).append(len(c.point_ids))
        if vs.case_level_items:
            case_level.append(sum(1 for p in vs.points if p.scope is VerificationScope.CASE))
    claims = [n for counts in per_claim.values() for n in counts]
    out.append(describe("points per routed claim", claims))
    out += ["  " + describe(v, per_claim[v]) for v in sorted(per_claim)]
    out.append(describe("points per case-level check", case_level))
    points = [p for vs in done for p in vs.points]
    named = Counter(s for p in points for s in p.services)
    if points:
        out.append("services named: " + ", ".join(f"{s} {n / len(points):.0%}" for s, n in named.most_common()))
        only = sum(1 for p in points if not any(registry.available(s) for s in p.services))
        out.append(f"points naming only services not connected yet: {only} of {len(points)} ({only / len(points):.0%})")
    findings = Counter(f.issue.value for vs in done for f in vs.findings)
    if claims:
        out.append(
            "corrections per 100 routed claims: "
            + (", ".join(f"{k} {100 * n / len(claims):.1f}" for k, n in findings.most_common()) or "none")
        )
    if metered.calls:
        out.append(
            f"model calls {metered.calls}: {metered.input_tokens / metered.calls:,.0f} input and "
            f"{metered.output_tokens / metered.calls:,.0f} output tokens per call"
        )
    checks = Counter((p.check_kind.value, p.answer_kind.value) for p in points if p.check_kind)
    if checks:
        out.append("checks: " + ", ".join(f"{k} ({a.lower()}) {n}" for (k, a), n in checks.most_common()))
        core = sum(1 for p in points if p.priority and p.priority.value == "CORE")
        out.append(f"CORE points: {core} of {len(points)} ({core / len(points):.0%})")
    calls = len(claims) + len(case_level)
    out.append(f"{elapsed:,.0f}s in all" + (f", {elapsed / calls:.1f}s per call (calls run at once)" if calls else ""))
    pairs = [(o.verification, o.repeat) for o in outcomes if o.verification is not None and o.repeat is not None]
    repeat_failed = Counter(o.repeat_error for o in outcomes if o.repeat_error)
    if repeat_failed:
        out.append(
            f"repeat runs failed: {sum(repeat_failed.values())} ({dict(repeat_failed)}); left out of the agreement"
        )
    if pairs:
        from .consistency import compare

        out += compare(pairs).lines()
    return out


def write_outputs(
    outcomes: Sequence[Outcome], out: Path, about: list[tuple[str, str]], services: Sequence[str]
) -> Path:
    from cfr_v2.evaluation.source import Run
    from cfr_v2.evaluation.verification import Verification, verification_rows
    from cfr_v2.evaluation.workbook import write

    sets = out / "sets"
    sets.mkdir(parents=True, exist_ok=True)
    for o in outcomes:
        if o.verification is not None:
            (sets / f"{o.case_no.replace('/', '_')}.json").write_bytes(canonical_json(o.verification))
        if o.repeat is not None:
            (sets / f"{o.case_no.replace('/', '_')}.repeat.json").write_bytes(canonical_json(o.repeat))
    stage = Verification()

    def rows():
        for o in outcomes:
            if o.verification is not None and o.pass2 is not None:
                run = Run(o.case_run_id, o.case_no, datetime.now(UTC))
                yield from verification_rows(run, o.pass2, o.verification.model_dump(mode="json"), f"{o.case_run_id} ")

    path = out / "verification.xlsx"
    write(path, stage.sheets({"services": tuple(services)}), rows(), lambda: about)
    return path


def run(args: argparse.Namespace) -> int:
    import os

    from cfr_v2.artifacts import S3ArtifactStore, S3Settings
    from cfr_v2.evaluation.source import Choice, Reader, select_runs
    from cfr_v2.llm import GatewayModelClient, GatewaySettings, model_loop
    from cfr_v2.llm.dspy_lm import gateway_lm
    from cfr_v2.procedures import corpus_passages
    from cfr_v2.registry import ReleaseRegistry
    from cfr_v2.registry.evidence_services import load_services
    from cfr_v2.routing.__main__ import Metered
    from cfr_v2.runtime.settings import RuntimeSettings
    from cfr_v2.state import Database

    from .handler import load_baseline
    from .inputs import section_texts
    from .run import VerificationContext, verify_case

    store = S3ArtifactStore(S3Settings.from_env(os.environ))
    manifest = ReleaseRegistry(Path("registry")).load(args.release)
    if args.verticals:
        catalog = VerticalCatalog.load(args.verticals)
    elif manifest.routing_verticals:
        raw = store.get(manifest.routing_verticals, classification=Classification.INTERNAL, authorization=_READER)
        catalog = VerticalCatalog.parse(raw.decode("utf-8"))
    else:
        print(f"error: {args.release} pins no knowledge document; give --verticals", file=sys.stderr)
        return 2
    missing = [v for v in catalog.ids if v not in catalog.parts]
    if missing:
        print(f"warning: no rules section for {', '.join(missing)}: their claims will fail", file=sys.stderr)
    registry = load_services(args.services or manifest.evidence_services or DEFAULT_SERVICES)

    db = Database(RuntimeSettings.from_env().state_database_url, max_connections=2)
    choice = Choice(args.sample, args.seed, tuple(args.case_no or ())).with_seed()
    try:
        selection = select_runs(db, task="c04.routing", release=args.release, start=None, end=None, choice=choice)
        reader = Reader(db, store)
        loaded = []
        for r in selection.runs:
            found = reader.results(r.case_run_id, ("c02.pass2", "c04.routing"))
            loaded.append((r, found))
    finally:
        db.close()
    print(
        f"{len(loaded)} cases under {args.release} ({choice.describe()}); {len(catalog.ids)} verticals "
        f"(sha256:{catalog.sha256[:12]}); services {registry.version}",
        file=sys.stderr,
    )

    settings = GatewaySettings.from_env()
    metered = Metered(GatewayModelClient(settings))
    lm = gateway_lm(metered, settings.model_id)
    texts: dict[str, dict] = {}
    gate = asyncio.Semaphore(args.concurrency)

    async def one(r, found) -> Outcome:
        outcome = Outcome(r.case_no, r.case_run_id)
        started = time.monotonic()
        try:
            if found is None or found.get("c02.pass2") is None or found.get("c04.routing") is None:
                raise LookupError("results not found")
            outcome.pass2 = found.get("c02.pass2")
            claim_set = ClaimSetRevision.model_validate(outcome.pass2)
            routing = RoutingResult.model_validate(found.get("c04.routing"))
            if routing.verticals_sha256 and routing.verticals_sha256 != catalog.sha256 and not args.verticals:
                print(f"note: {r.case_no} was routed with other vertical definitions", file=sys.stderr)
            ref = routing.procedures_ref or manifest.procedure_snapshot
            if ref not in texts:
                texts[ref] = section_texts(corpus_passages(store, ref)) if ref else {}
            context = VerificationContext(catalog, texts[ref], registry)
            baseline = load_baseline(
                lambda b: store.get(b, classification=Classification.INTERNAL, authorization=_READER), claim_set
            )
            async with gate:
                outcome.verification = await verify_case(
                    claim_set, routing, found.refs["c04.routing"], context, lm, baseline=baseline
                )
                if args.repeat:  # the same inputs again: the model is never cached (dspy_lm, cache=False)
                    try:
                        outcome.repeat = await verify_case(
                            claim_set, routing, found.refs["c04.routing"], context, lm, baseline=baseline
                        )
                    except Exception as exc:  # noqa: BLE001 - the first run stands; the repeat is recorded
                        outcome.repeat_error = type(exc).__name__
        except Exception as exc:  # noqa: BLE001 - one case's failure is recorded, the trial goes on
            outcome.error = type(exc).__name__
        outcome.seconds = time.monotonic() - started
        print(f"{outcome.case_no}: {outcome.error or 'ok'} ({outcome.seconds:.0f}s)", file=sys.stderr, flush=True)
        return outcome

    async def go() -> list[Outcome]:
        return list(await asyncio.gather(*(one(r, f) for r, f in loaded)))

    started = time.monotonic()
    outcomes = model_loop().run(go())
    lines = summary(outcomes, registry, metered, time.monotonic() - started)
    print("\n".join(lines))
    if args.out:
        about = [
            ("Stage", "Verification (C05)"),
            ("Release", args.release),
            ("Cases", f"{sum(o.verification is not None for o in outcomes)}: {choice.describe()}"),
            ("Seed", choice.seed or ""),
            ("Program version", VERIFY_VERSION),
            ("Repeat", "yes: each case verified twice; the second sets are *.repeat.json" if args.repeat else "no"),
            ("Services", registry.version),
            ("Verticals", f"sha256:{catalog.sha256[:12]}"),
            ("Failed", ", ".join(f"{o.case_no} ({o.error})" for o in outcomes if o.error)),
            ("Export", "trial"),
            ("Written", datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")),
            ("Keep it local", "It holds text from cases: claims, requests, statements and procedure titles"),
        ]
        path = write_outputs(outcomes, args.out, about, [s.service_id for s in registry.services])
        (args.out / "summary.txt").write_text("\n".join(lines) + "\n")
        print(f"{path} and {args.out / 'sets'} written: they hold case text, so keep them local")
    return 0 if all(o.error is None for o in outcomes) else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.verification", description=__doc__.splitlines()[0])
    parser.add_argument("--release", required=True, help="the release whose routed cases to verify")
    parser.add_argument("--sample", type=int, default=50, help="how many cases, at random (default 50)")
    parser.add_argument("--seed", help="the sample's seed, to repeat it (default: a new one, printed)")
    parser.add_argument("--case-no", action="append", help="a case to verify instead of a sample (repeatable)")
    parser.add_argument("--verticals", type=Path, help="a knowledge document to use instead of the pinned one")
    parser.add_argument(
        "--services", help=f"the evidence services version (default: the release's, else {DEFAULT_SERVICES})"
    )
    parser.add_argument("--concurrency", type=int, default=2, help="cases verified at once (default 2)")
    parser.add_argument("--out", type=Path, help="directory for the sets, verification.xlsx and summary.txt")
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="verify each case twice and report how much the runs agree (LDR-0052 §8); twice the model calls",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.case_no:
        args.sample = None

    from cfr_v2.llm import close_model_loop
    from cfr_v2.telemetry import init_telemetry, shutdown_telemetry

    init_telemetry(service_name="cfr-v2-verification")
    try:
        return run(args)
    finally:
        close_model_loop()
        shutdown_telemetry()


if __name__ == "__main__":
    sys.exit(main())
