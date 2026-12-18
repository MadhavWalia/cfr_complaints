"""How much new work a worker takes on (LDR-0056)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from cfr_v2.runtime.__main__ import wait_for_stop
from cfr_v2.runtime.limits import WorkLimit


def test_no_more_cases_are_claimed_than_allowed():
    limit = WorkLimit(max_cases=5)
    assert limit.reserve(3) == 3
    assert limit.reserve(4) == 2  # another lane, before the first has settled
    limit.settle(3, ["a"])  # only one was queued: the room comes back
    limit.settle(2, ["b", "c"])
    assert limit.reserve(9) == 2
    limit.settle(2, ["d", "e"])
    assert limit.reserve(1) == 0
    assert limit.reached() == "5 cases taken (--max-cases 5)"


def test_a_run_claimed_again_counts_once():
    limit = WorkLimit(max_cases=2)
    for _ in range(3):
        limit.settle(limit.reserve(1), ["a"])
    assert limit.reached() is None and limit.reserve(5) == 1


def test_it_isnt_reached_while_a_claim_is_under_way():
    """Or the worker could stop between claiming a case and starting it."""
    limit = WorkLimit(max_cases=1, max_calls=1, calls=lambda: 9)
    assert limit.reached() == "9 model calls made (--max-calls 1)"
    limit = WorkLimit(max_cases=1)
    reserved = limit.reserve(1)
    assert limit.reached() is None
    limit.settle(reserved, ["a"])
    assert limit.reached()


def test_calls_made_stop_new_cases():
    made = [0]
    limit = WorkLimit(max_calls=10, calls=lambda: made[0])
    assert limit.reserve(50) == 50
    limit.settle(50, ["a"])
    made[0] = 10
    assert limit.reserve(50) == 0 and limit.reached() == "10 model calls made (--max-calls 10)"


def test_the_worker_waits_for_its_running_cases_before_it_stops():
    busy = [True, True, False]
    limit = WorkLimit(max_cases=1)
    limit.settle(limit.reserve(1), ["a"])
    runtime = SimpleNamespace(limit=limit, runner=SimpleNamespace(idle=lambda: not busy.pop(0)))
    wait_for_stop(threading.Event(), runtime, poll_sec=0.001)
    assert busy == []


def test_without_a_limit_it_runs_until_told_to_stop():
    stop = threading.Event()
    threading.Timer(0.05, stop.set).start()
    wait_for_stop(stop, SimpleNamespace(limit=None, runner=None), poll_sec=0.01)
    assert stop.is_set()
