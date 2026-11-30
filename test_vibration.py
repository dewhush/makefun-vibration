#!/usr/bin/env python3
"""Tests for main.py against the make.fun vibration brief.

Synthetic labelled cases (deterministic seed) for every label, plus
the insufficient-data rules A and B. Run: python3 test_vibration.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import classify


def series(days, fn, rng, sigma=0.05, step=1.0):
    ts, vs = [], []
    t = 0.0
    while t <= days:
        ts.append(round(t, 3))
        vs.append(max(0.01, fn(t) + rng.gauss(0, sigma)))
        t += step * rng.uniform(0.7, 1.3)
    return ts, vs


def main():
    rng = random.Random(7)
    cases = []

    ts, vs = series(90, lambda t: 2.0, rng)
    cases.append(("flat", ts, vs, "no_change", None))

    ts, vs = series(90, lambda t: 2.0 + (0.15 * (t - 40) if t > 40 else 0), rng)
    cases.append(("rise", ts, vs, "sustained_rise", 40))

    ts, vs = series(90, lambda t: 2.0 + (3.0 if t > 50 else 0), rng)
    cases.append(("step", ts, vs, "step_stable", 50))

    ts, vs = series(90, lambda t: 2.0 + (3.0 * min(1, max(0, (t - 50) / 10)) if t > 50 else 0), rng)
    cases.append(("ramp step", ts, vs, "step_stable", 50))

    ts, vs = series(90, lambda t: 2.0 + (4.0 if 40 < t < 55 else 0), rng)
    cases.append(("spike", ts, vs, "spike_recovery", 40))

    ts, vs = series(10, lambda t: 2.0 + 0.2 * t, rng)
    cases.append(("rule B short span", ts, vs, "insufficient_data", None))

    ts, vs = series(90, lambda t: 2.0, rng, step=8.0)
    cases.append(("rule A few readings", ts, vs, "insufficient_data", None))

    failed = 0
    for name, ts, vs, want_label, want_onset in cases:
        label, onset = classify(ts, vs)
        ok = label == want_label and (
            want_onset is None or (onset is not None and abs(onset - want_onset) <= 5))
        print(("PASS" if ok else "FAIL"), name, "->", label, onset,
              "(want", want_label, want_onset, ")")
        failed += 0 if ok else 1
    print("ALL PASS" if failed == 0 else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
