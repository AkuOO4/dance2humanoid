"""Stop-early rule for tracking-policy training, shared by the trainer (studio_runner.py) and the G1 Dance Studio
(which checks the rule against the logs of earlier runs). Pure Python, no torch.

Training stops at an iteration when, with each training metric averaged over the last SMOOTH iterations:
  - at least `min_it` iterations of this run are done,
  - the mean episode length is at least `eplen_pct` % of the full episode (500 steps = 10 s),
  - the body position error is at most `body_cm`, and
  - the body position error improved by less than `gain_pct` % over the last `window` iterations.
Training metrics include the exploration noise and the pushes, so they are higher than the evaluation's.
"""

from __future__ import annotations

from collections import deque

SMOOTH = 100
FULL_EPISODE = 500


class StopRule:
    def __init__(self, min_it: int = 2000, eplen_pct: float = 90.0, body_cm: float = 6.0, window: int = 1000,
                 gain_pct: float = 2.0, start_it: int = 0):
        self.min_it, self.window, self.start_it = int(min_it), int(window), int(start_it)
        self.eplen = float(eplen_pct) / 100.0 * FULL_EPISODE
        self.body = float(body_cm) / 100.0
        self.gain = float(gain_pct) / 100.0
        self.hist: deque[tuple[float, float]] = deque(maxlen=self.window + SMOOTH)

    def add(self, it: int, eplen: float, body_err_m: float) -> str | None:
        """Record one iteration; return the reason to stop now, or None."""
        self.hist.append((float(eplen), float(body_err_m)))
        if it + 1 - self.start_it < self.min_it or len(self.hist) < self.hist.maxlen:
            return None
        h = list(self.hist)
        now, before = h[-SMOOTH:], h[:SMOOTH]
        ep = sum(e for e, _ in now) / SMOOTH
        body = sum(b for _, b in now) / SMOOTH
        body0 = sum(b for _, b in before) / SMOOTH
        gain = (body0 - body) / body0 if body0 > 0 else 0.0
        if ep >= self.eplen and body <= self.body and gain < self.gain:
            return (f"episodes {ep:.0f} of {FULL_EPISODE} steps, body error {body * 100:.1f} cm, "
                    f"{max(gain, 0.0) * 100:.1f}% better than {self.window} iterations earlier")
        return None


def first_stop(rows: list[tuple[int, float | None, float | None]], **rule) -> tuple[int, str] | None:
    """Where the rule would have stopped a finished run: rows of (iteration, episode length, body error in m)."""
    r = StopRule(**rule)
    for it, eplen, body in rows:
        if eplen is None or body is None:
            continue
        why = r.add(it, eplen, body)
        if why:
            return it, why
    return None
