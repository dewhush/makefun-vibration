#!/usr/bin/env python3
"""Synthetic tests for main.py: generates labelled vibration-like series,
runs the classifier, and reports accuracy + onset error.

Classes: flat, rising, falling, oscillating, step_up, step_down, plus
onset variants (ramp after onset -> rising/falling, oscillation after
onset -> oscillating). Two noise levels. Deterministic seed.
"""

import json
import math
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import classify_series

N = 200


def gen(kind, rng, sigma):
    """Returns (values, expected_label, expected_onset_or_None)."""
    noise = [rng.gauss(0.0, sigma) for _ in range(N)]
    if kind == "flat":
        return [1.0 + e for e in noise], "flat", None
    if kind == "rising":
        return [3.0 * t / N + e for t, e in enumerate(noise)], "rising", 0
    if kind == "falling":
        return [3.0 - 3.0 * t / N + e for t, e in enumerate(noise)], "falling", 0
    if kind == "oscillating":
        period = rng.uniform(18, 40)
        amp = rng.uniform(1.2, 2.0)
        return [amp * math.sin(2 * math.pi * t / period) + e
                for t, e in enumerate(noise)], "oscillating", 0
    if kind == "step_up":
        k = rng.randint(40, 160)
        return [(0.0 if t < k else 2.5) + e for t, e in enumerate(noise)], "step_up", k
    if kind == "step_down":
        k = rng.randint(40, 160)
        return [(2.5 if t < k else 0.0) + e for t, e in enumerate(noise)], "step_down", k
    if kind == "ramp_up_onset":
        k = rng.randint(40, 140)
        return [(0.0 if t < k else 3.0 * (t - k) / (N - k)) + e
                for t, e in enumerate(noise)], "rising", k
    if kind == "ramp_down_onset":
        k = rng.randint(40, 140)
        return [(3.0 if t < k else 3.0 - 3.0 * (t - k) / (N - k)) + e
                for t, e in enumerate(noise)], "falling", k
    if kind == "osc_onset":
        k = rng.randint(40, 140)
        period = rng.uniform(18, 40)
        amp = rng.uniform(1.2, 2.0)
        return [((amp * math.sin(2 * math.pi * (t - k) / period)) if t >= k else 0.0) + e
                for t, e in enumerate(noise)], "oscillating", k
    raise ValueError(kind)


def main():
    rng = random.Random(20261130)
    kinds = ["flat", "rising", "falling", "oscillating", "step_up",
             "step_down", "ramp_up_onset", "ramp_down_onset", "osc_onset"]
    per_kind = 12
    sigmas = [0.3, 0.8]

    total = 0
    correct = 0
    onset_errors = []
    per_kind_stats = {}
    failures = []

    for sigma in sigmas:
        for kind in kinds:
            for _ in range(per_kind):
                values, exp_label, exp_onset = gen(kind, rng, sigma)
                label, onset = classify_series(values)
                total += 1
                ok = label == exp_label
                if ok:
                    correct += 1
                else:
                    failures.append((kind, sigma, exp_label, label, exp_onset, onset))
                st = per_kind_stats.setdefault(kind, [0, 0])
                st[1] += 1
                st[0] += 1 if ok else 0
                if exp_onset is not None and onset is not None:
                    onset_errors.append(abs(onset - exp_onset))

    print(f"classification accuracy: {correct}/{total} = {correct / total:.1%}")
    for kind in kinds:
        c, t = per_kind_stats[kind]
        print(f"  {kind:<18} {c}/{t}")
    if onset_errors:
        mae = sum(onset_errors) / len(onset_errors)
        within5 = sum(1 for e in onset_errors if e <= 5) / len(onset_errors)
        print(f"onset MAE: {mae:.2f} samples over {len(onset_errors)} series; "
              f"within +/-5: {within5:.1%}; max error {max(onset_errors)}")
    if failures:
        print(f"failures ({len(failures)}):")
        for kind, sigma, exp, got, eo, go in failures[:15]:
            print(f"  {kind} sigma={sigma}: expected {exp}@{eo}, got {got}@{go}")

    # End-to-end CLI check: write input.json, run main.py, read answers.json.
    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "input.json")
        out_path = os.path.join(td, "answers.json")
        rng2 = random.Random(7)
        sample = [gen(k, rng2, 0.3)[0] for k in kinds]
        with open(in_path, "w", encoding="utf-8") as f:
            json.dump({"series": sample}, f)
        run = subprocess.run(
            [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py"),
             in_path, out_path],
            capture_output=True, text=True, timeout=300,
        )
        assert run.returncode == 0, run.stderr
        with open(out_path, "r", encoding="utf-8") as f:
            answers = json.load(f)
        assert len(answers) == len(sample), "answers count mismatch"
        assert all("label" in a and "onset" in a for a in answers)
        print("CLI end-to-end (input.json -> answers.json): OK")

    assert correct / total >= 0.85, "accuracy below 85% threshold"
    print("ALL VIBRATION TESTS PASSED")


if __name__ == "__main__":
    main()
