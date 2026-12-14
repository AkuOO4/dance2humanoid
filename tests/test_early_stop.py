"""Stop-early rule shared by the trainer (studio_runner.py) and the studio (pipeline.would_stop)."""

from __future__ import annotations

import pytest
from early_stop import FULL_EPISODE, SMOOTH, StopRule, first_stop

RULE = {"min_it": 0, "eplen_pct": 90.0, "body_cm": 6.0, "window": 200, "gain_pct": 2.0}


def flat_rows(n: int, eplen: float = FULL_EPISODE, body: float = 0.04, start: int = 0):
    return [(start + i, eplen, body) for i in range(n)]


def test_needs_a_full_window_of_history():
    r = StopRule(**RULE)
    rows = flat_rows(RULE["window"] + SMOOTH)
    reasons = [r.add(*row) for row in rows]
    assert all(x is None for x in reasons[:-1])
    assert reasons[-1] is not None  # stops on the first iteration with a full window


def test_stops_on_a_plateau():
    hit = first_stop(flat_rows(1000), **RULE)
    assert hit is not None
    it, why = hit
    assert it == RULE["window"] + SMOOTH - 1
    assert "body error 4.0 cm" in why


def test_still_improving_does_not_stop():
    # body error falls 10 % per window: more than the 2 % gain threshold
    rows = [(i, FULL_EPISODE, 0.05 * (0.9 ** (i / RULE["window"]))) for i in range(1500)]
    assert first_stop(rows, **RULE) is None


@pytest.mark.parametrize(("eplen", "body"), [(0.5 * FULL_EPISODE, 0.04), (FULL_EPISODE, 0.08)])
def test_quality_thresholds(eplen, body):
    # short episodes (falls) or a large body error keep training even on a plateau
    assert first_stop(flat_rows(1000, eplen=eplen, body=body), **RULE) is None


def test_min_iterations_count_from_start_it():
    rule = dict(RULE, min_it=800, start_it=5000)
    hit = first_stop(flat_rows(2000, start=5000), **rule)
    assert hit is not None
    assert hit[0] == 5000 + 800 - 1


def test_gaps_in_the_log_are_skipped():
    rows = flat_rows(400)
    rows[10] = (10, None, 0.04)
    rows[11] = (11, FULL_EPISODE, None)
    hit = first_stop(rows, **RULE)
    assert hit is not None and hit[0] == RULE["window"] + SMOOTH - 1 + 2
