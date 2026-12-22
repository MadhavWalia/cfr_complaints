"""C08's checks: its reading call against questions whose outcome is known, and how it judged a release's cases.

    python -m cfr_v2.coverage traps [--times 3]
    python -m cfr_v2.coverage summary --release <id>
    python -m cfr_v2.coverage again --release <id>

``summary`` reads the stored results, read-only, and prints counts only: safe to share. It calls no model. ``again``
reads them the same way and says why second searches answer what they do (``again_summary``).

Every section and question is invented (``traps``), so this sends nothing of a customer's or of American
Express's. It costs one model call each time, or two when an answer is asked for again. Run it after any
change to the prompt or the model. Exit 1: a wrong outcome.
"""

from __future__ import annotations

import argparse
import sys


def run_traps(times: int) -> int:
    from cfr_v2.llm import GatewayModelClient, GatewaySettings, Metered, model_loop
    from cfr_v2.llm.dspy_lm import gateway_lm

    from .program import COVER_VERSION
    from .reading import cover
    from .traps import SUBJECT, TRAPS, evidence

    settings = GatewaySettings.from_env()
    metered = Metered(GatewayModelClient(settings))
    lm = gateway_lm(metered, settings.model_id)
    wrong = 0
    for n in range(1, times + 1):
        covered = model_loop().run(cover(evidence(), SUBJECT, lm))
        print(f"{COVER_VERSION}, run {n} of {times}")
        for trap, got in zip(TRAPS, covered, strict=True):
            right = got.outcome in trap.expected
            wrong += not right
            wanted = " or ".join(trap.expected)
            why = f" ({got.reason})" if got.reason else ""
            print(
                f"  {'ok   ' if right else 'WRONG'} {trap.name}: {got.outcome}{why}{'' if right else f', not {wanted}'}"
            )
    print(f"{times * len(TRAPS) - wrong} of {times * len(TRAPS)} right, in {metered.sent} model calls")
    return int(wrong > 0)


class read_cases:
    """Each case's latest report under ``release`` and its claims' results, read as the console reads them:
    INTERNAL artifacts the run's own tasks wrote, and nothing else. ``unreadable`` counts the cases skipped."""

    def __init__(self, db, reader, release: str) -> None:
        self.db, self.reader, self.release, self.unreadable = db, reader, release, 0

    def __iter__(self):
        from botocore.exceptions import BotoCoreError, ClientError

        from cfr_v2.artifacts import ArtifactError
        from cfr_v2.contracts import CoverageReport, CoverageResult
        from cfr_v2.evaluation.source import Choice, select_runs
        from cfr_v2.results import NotShown, read_run

        chosen = select_runs(self.db, task="c08.coverage", release=self.release, start=None, end=None, choice=Choice())
        for run_id in (r.case_run_id for r in chosen.runs):
            run = read_run(self.db, run_id)
            try:
                if run is None:  # gone since it was chosen
                    raise LookupError(run_id)
                done = [s for s in run.stages if s.task == "c08.coverage" and s.status == "SUCCEEDED" and s.refs]
                report = CoverageReport.model_validate_json(self.reader.result(run, done[-1].refs[0]))
                results = [
                    CoverageResult.model_validate_json(self.reader.result(run, c.result_ref))
                    for c in report.claims
                    if c.result_ref
                ]
            except (NotShown, ValueError, IndexError, LookupError, ArtifactError, BotoCoreError, ClientError):
                self.unreadable += 1
                continue
            yield report, results


class read_searched(read_cases):
    """Each case's points searched again (LDR-0064), with their first reading, their first search and the sections
    each search found for them; an empty list for a case with no second search."""

    def __iter__(self):
        from botocore.exceptions import BotoCoreError, ClientError

        from cfr_v2.artifacts import ArtifactError
        from cfr_v2.results import NotShown

        for report, results in self._cases():
            if not report.plan_revision:
                yield []
                continue
            try:
                yield self._searched(report, results)
            except (NotShown, ValueError, LookupError, ArtifactError, BotoCoreError, ClientError):
                self.unreadable += 1  # as ``read_cases`` counts a case it can't read

    def _cases(self):
        yield from super().__iter__()

    def _searched(self, report, results) -> list:
        from cfr_v2.contracts import CoverageResult, RevisedPlan
        from cfr_v2.results import parse_result, read_run

        from .again_summary import Searched

        run = read_run(self.db, report.run_id)
        first: dict[tuple, object] = {}
        revised = None
        for node in run.nodes:  # oldest first: the latest of each kind wins
            if node.task.startswith("coverage.") and node.refs:
                result = CoverageResult.model_validate_json(self.reader.result(run, node.refs[0]))
                if result.plan_revision == 0:
                    first |= {(result.claim_id, p.point_id): p for p in result.points}
            elif node.task == "plan.revision" and node.refs:
                revised = RevisedPlan.model_validate_json(self.reader.result(run, node.refs[0]))
        if revised is None:
            raise LookupError("a second search with no committed plan revision")
        added = set(revised.revision.added_node_ids)
        index = parse_result(self.reader.result(run, report.index_ref))
        found = _sections(index, self.reader.evidence(run, index), added)
        queries = _first_searches(revised.plan, added)
        searched = []
        for result in results:
            for p in (p for p in result.points if p.searched_again):
                before = first.get((result.claim_id, p.point_id))
                if before is None:  # never shown as unchanged: the case can't be read
                    raise LookupError(f"no first reading of {p.point_id}")
                follow = before.follow_up.query if before.follow_up else ""
                searched.append(
                    Searched(before, p, queries.get(p.point_id, ""), follow,
                             frozenset(found.get((False, p.point_id), ())), frozenset(found.get((True, p.point_id), ())))
                )  # fmt: skip
        return searched


def _sections(index, evidence, added) -> dict[tuple[bool, str], set]:
    """The sections each search found for each point: (searched again?, point id) -> its sections."""
    from cfr_v2.contracts import EvidencePassage, SectionRef

    found: dict[tuple[bool, str], set] = {}
    for entry in index.get("entries") or ():
        if entry.get("status") == "NOT_AVAILABLE":  # not connected: nothing was asked of it
            continue
        found_by = evidence.get(entry.get("node_id"))
        readable = found_by if isinstance(found_by, dict) else None
        if readable is None:  # withheld or unreadable: "found nothing" would be a guess
            raise LookupError(f"the result of {entry.get('node_id')} can't be read")
        for passage in readable.get("passages") or ():
            ref = SectionRef.of(EvidencePassage.model_validate(passage))
            found.setdefault((entry.get("node_id") in added, passage.get("point_id")), set()).add(ref)
    return found


def _first_searches(plan, added) -> dict[str, str]:
    """Each point's first search, as its retrievals were asked it: the plan's first requests."""
    queries: dict[str, str] = {}
    for node in plan.nodes:
        if node.request is not None and node.node_id not in added:
            for asked in node.request.points:
                queries.setdefault(asked.point_id, asked.search.query if asked.search else asked.question)
    return queries


def run_again(release: str) -> int:
    import os

    from cfr_v2.artifacts import S3ArtifactStore, S3Settings
    from cfr_v2.results import ResultReader
    from cfr_v2.runtime.settings import RuntimeSettings
    from cfr_v2.state import Database

    from .again_summary import lines, tally

    db = Database(RuntimeSettings.from_env().state_database_url, max_connections=1)
    reader = ResultReader(
        db, S3ArtifactStore(S3Settings.from_env(os.environ)), principal="c08.summary", purpose="counts"
    )
    try:
        read = read_searched(db, reader, release)
        found = tally(read)
    finally:
        db.close()
    print(f"C08's second searches under {release}")
    print("\n".join(lines(found)))
    if read.unreadable:
        print(f"not read: {read.unreadable:,} cases whose results couldn't be read")
    return 0


def run_summary(release: str) -> int:
    import os

    from cfr_v2.artifacts import S3ArtifactStore, S3Settings
    from cfr_v2.results import ResultReader
    from cfr_v2.runtime.settings import RuntimeSettings
    from cfr_v2.state import Database

    from .summary import lines, tally

    db = Database(RuntimeSettings.from_env().state_database_url, max_connections=1)
    reader = ResultReader(
        db, S3ArtifactStore(S3Settings.from_env(os.environ)), principal="c08.summary", purpose="counts"
    )
    try:
        read = read_cases(db, reader, release)
        found = tally(read)
    finally:
        db.close()
    print(f"C08 under {release}")
    print("\n".join(lines(found)))
    if read.unreadable:
        print(f"not read: {read.unreadable:,} cases whose results couldn't be read")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.coverage", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    traps = sub.add_parser("traps", help="read invented guidance with the real model and check the outcomes")
    traps.add_argument(
        "--times", type=int, default=1, choices=range(1, 11), metavar="1-10", help="how often (default 1)"
    )
    summary = sub.add_parser("summary", help="how C08 judged a release's cases, in counts only")
    summary.add_argument("--release", required=True, help="the release, such as cfr-v2-phase-m")
    again = sub.add_parser("again", help="why second searches answer what they do, in counts only")
    again.add_argument("--release", required=True, help="a release with the second search, such as cfr-v2-phase-m")
    args = parser.parse_args(argv)
    if args.command == "summary":
        return run_summary(args.release)
    if args.command == "again":
        return run_again(args.release)

    from cfr_v2.llm import close_model_loop
    from cfr_v2.telemetry import init_telemetry, shutdown_telemetry

    init_telemetry(service_name="cfr-v2-coverage")
    try:
        return run_traps(args.times)
    finally:
        close_model_loop()
        shutdown_telemetry()


if __name__ == "__main__":
    sys.exit(main())
