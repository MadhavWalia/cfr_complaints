"""Check C08's reading call against questions whose outcome is known.

    python -m cfr_v2.coverage traps [--times 3]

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cfr_v2.coverage", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    traps = sub.add_parser("traps", help="read invented guidance with the real model and check the outcomes")
    traps.add_argument(
        "--times", type=int, default=1, choices=range(1, 11), metavar="1-10", help="how often (default 1)"
    )
    args = parser.parse_args(argv)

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
