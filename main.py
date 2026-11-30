#!/usr/bin/env python3
"""Vibration trend classification + onset estimation.

Reads a JSON file of vibration time series, classifies each series into
one of {flat, rising, falling, oscillating, step_up, step_down} and
estimates the onset index where the trend starts, then writes
answers.json.

ASSUMED I/O FORMAT (unverified against the hidden grader — see README):
  Input  (default: input.json, or argv[1]):
    one of
      {"series": [[v, v, ...], [v, v, ...]]}
      [{"id": <any>, "values": [v, v, ...]}, ...]
      [[v, v, ...], [v, v, ...]]
  Output (default: answers.json, or argv[2]):
      [{"index": 0, "id": <echoed if present>, "label": "rising",
        "onset": 42}, ...]
    "onset" is the 0-based index where the trend starts, or null for
    flat series. For trends present from the start, onset is 0.

Method (stdlib only):
  * Oscillation: linear detrend + smoothing, zero-crossing count and
    autocorrelation peak (period estimate) on the detrended series.
  * Trend/step/ramp: exhaustive piecewise least-squares search over the
    change point k, comparing flat / linear / step / flat-then-linear
    models by BIC.
  * Oscillation onset: two-segment Gaussian (mean+variance) change-point
    search (CUSUM-style likelihood), accepted only if it beats the
    single-segment model by a clear margin.

Usage: python3 main.py [input.json] [answers.json]
"""

import json
import math
import sys

LABELS = ("flat", "rising", "falling", "oscillating", "step_up", "step_down")


# ---------------------------------------------------------------------------
# Basic statistics helpers
# ---------------------------------------------------------------------------

def mean(xs):
    return sum(xs) / len(xs)


def sse_about_mean(xs):
    if not xs:
        return 0.0
    m = mean(xs)
    return sum((v - m) ** 2 for v in xs)


def linfit(xs):
    """Least-squares fit y = a + b*t for t = 0..n-1. Returns (a, b, sse)."""
    n = len(xs)
    if n < 2:
        return (xs[0] if xs else 0.0), 0.0, 0.0
    mt = (n - 1) / 2.0
    mx = mean(xs)
    num = sum((t - mt) * (xs[t] - mx) for t in range(n))
    den = sum((t - mt) ** 2 for t in range(n))
    b = num / den if den > 0 else 0.0
    a = mx - b * mt
    sse = sum((xs[t] - (a + b * t)) ** 2 for t in range(n))
    return a, b, sse


def detrend(xs):
    a, b, _ = linfit(xs)
    return [xs[t] - (a + b * t) for t in range(len(xs))]


def moving_average(xs, w):
    if w <= 1 or len(xs) < w:
        return list(xs)
    out = []
    half = w // 2
    for i in range(len(xs)):
        lo = max(0, i - half)
        hi = min(len(xs), i + half + 1)
        out.append(mean(xs[lo:hi]))
    return out


def zero_crossings(xs):
    m = mean(xs)
    signs = []
    for v in xs:
        if v > m:
            signs.append(1)
        elif v < m:
            signs.append(-1)
    return sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])


def autocorr_series(xs, max_lag):
    """Autocorrelation values for lags 0..max_lag."""
    n = len(xs)
    m = mean(xs)
    denom = sum((v - m) ** 2 for v in xs)
    if denom == 0:
        return [0.0] * (max_lag + 1)
    out = []
    for lag in range(max_lag + 1):
        num = sum((xs[t] - m) * (xs[t + lag] - m) for t in range(n - lag))
        out.append(num / denom)
    return out


def autocorr_peak(xs):
    """Period candidate from the autocorrelation shape: a true oscillation's
    autocorrelation starts at 1, crosses zero near a quarter period, troughs
    near half period and peaks again at the period. A step/ramp residual
    stays positively autocorrelated for a long stretch, so it either never
    crosses zero in range or peaks only at the boundary.
    Returns (lag, value, half_value); lag 0 means no period found."""
    n = len(xs)
    if n < 16:
        return 0, 0.0, 1.0
    acs = autocorr_series(xs, n // 2)
    # First zero crossing (quarter period).
    z = None
    for lag in range(2, n // 2 + 1):
        if acs[lag] <= 0.0:
            z = lag
            break
    if z is None:
        return 0, 0.0, 1.0
    # First local maximum after the crossing = period candidate.
    best_lag, best_val = 0, -1.0
    for lag in range(z + 1, n // 2 + 1):
        if acs[lag] > best_val:
            best_lag, best_val = lag, acs[lag]
        if lag > z + 1 and acs[lag] < acs[lag - 1] and best_val >= 0.3:
            best_lag, best_val = lag - 1, acs[lag - 1]
            break
    half_val = acs[best_lag // 2] if best_lag >= 2 else 1.0
    return best_lag, best_val, half_val


def bic(sse, n, params):
    if n == 0:
        return float("inf")
    sse = max(sse, 1e-12)
    return n * math.log(sse / n) + params * math.log(n)


# ---------------------------------------------------------------------------
# Change-point searches
# ---------------------------------------------------------------------------

def best_step(xs, min_seg=5):
    """Two-mean model. Returns (sse, k, mean_before, mean_after)."""
    n = len(xs)
    best = (float("inf"), None, 0.0, 0.0)
    for k in range(min_seg, n - min_seg + 1):
        s = sse_about_mean(xs[:k]) + sse_about_mean(xs[k:])
        if s < best[0]:
            best = (s, k, mean(xs[:k]), mean(xs[k:]))
    return best


def best_ramp(xs, min_seg=5):
    """Flat-then-linear model. Returns (sse, k, slope_after)."""
    n = len(xs)
    best = (float("inf"), None, 0.0)
    for k in range(min_seg, n - min_seg + 1):
        _, b, sse_tail = linfit(xs[k:])
        s = sse_about_mean(xs[:k]) + sse_tail
        if s < best[0]:
            best = (s, k, b)
    return best


def gaussian_nll(xs):
    """Negative log-likelihood (up to constants) of a Gaussian fit."""
    n = len(xs)
    if n < 2:
        return float("inf")
    var = sse_about_mean(xs) / n
    if var <= 0:
        return -1e18
    return 0.5 * n * math.log(var)


def best_variance_change(xs, min_seg=8):
    """Two-segment (mean+variance) model. Returns (nll, k)."""
    n = len(xs)
    best = (float("inf"), None)
    for k in range(min_seg, n - min_seg + 1):
        v = gaussian_nll(xs[:k]) + gaussian_nll(xs[k:])
        if v < best[0]:
            best = (v, k)
    return best


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def sine_fit_r2(xs):
    """Best R^2 of a sinusoid fit (A*sin + B*cos) to the detrended series,
    searching periods around 4x the autocorrelation's first zero crossing
    (quarter period). Returns (r2, period). Robust for segments holding
    only ~1.5-2 cycles, where crossing counts and autocorrelation peaks
    are weak."""
    n = len(xs)
    if n < 16:
        return 0.0, 0
    detr = detrend(xs)
    total = sse_about_mean(detr)
    if total <= 0:
        return 0.0, 0
    acs = autocorr_series(detr, n // 2)
    z = None
    for lag in range(2, n // 2 + 1):
        if acs[lag] <= 0.0:
            z = lag
            break
    if z is None:
        return 0.0, 0
    p0 = 4.0 * z
    lo = max(6.0, 0.6 * p0)
    hi = min(float(n), 1.7 * p0)
    if hi <= lo:
        return 0.0, 0
    steps = 40
    best_r2, best_p = 0.0, 0
    m = mean(detr)
    yc = [v - m for v in detr]
    for s in range(steps + 1):
        period = lo + (hi - lo) * s / steps
        w = 2.0 * math.pi / period
        ss = cc = sc = sy = cy = 0.0
        for t in range(n):
            sv = math.sin(w * t)
            cv = math.cos(w * t)
            ss += sv * sv
            cc += cv * cv
            sc += sv * cv
            sy += sv * yc[t]
            cy += cv * yc[t]
        det = ss * cc - sc * sc
        if abs(det) < 1e-12:
            continue
        a = (sy * cc - cy * sc) / det
        b = (cy * ss - sy * sc) / det
        explained = a * sy + b * cy
        r2 = explained / total if total > 0 else 0.0
        if r2 > best_r2:
            best_r2, best_p = r2, period
    return best_r2, best_p


def oscillation_evidence(xs):
    """Returns (is_oscillating, period, strength) for a series segment."""
    n = len(xs)
    if n < 16:
        return False, 0, 0.0
    detr = detrend(xs)
    smooth = moving_average(detr, 3)
    crossings = zero_crossings(smooth)
    lag, ac, ac_half = autocorr_peak(detr)
    detr_var = sse_about_mean(detr) / n
    total_var = sse_about_mean(xs) / n
    # Oscillation must carry a real share of the variance (not just noise
    # wiggles on a strong trend), show repeated crossings consistent with
    # the detected period (~2 crossings per period), a strong autocorrelation
    # peak at the period, and a dip at half period (rules out step/ramp
    # residuals, which stay positively autocorrelated at all lags).
    var_share = detr_var / total_var if total_var > 0 else 0.0
    expected_crossings = 2.0 * n / lag if lag > 0 else 0.0
    crossings_ok = (
        crossings >= 6
        and expected_crossings > 0
        and 0.4 * expected_crossings <= crossings <= 2.5 * expected_crossings
    )
    is_osc = crossings_ok and ac >= 0.35 and ac_half <= 0.15 and var_share >= 0.35
    if not is_osc:
        # Short segments may hold too few cycles for the crossing/peak
        # criteria; a strong sinusoid fit is independent evidence.
        r2, period = sine_fit_r2(xs)
        if r2 >= 0.55 and crossings >= 3 and ac_half <= 0.15 and var_share >= 0.35:
            is_osc = True
            lag = int(round(period)) if period else lag
            ac = max(ac, r2)
    strength = ac * min(1.0, crossings / 10.0) * var_share
    return is_osc, lag, strength


def classify_series(xs):
    """Returns (label, onset). Onset is None for flat."""
    n = len(xs)
    if n < 8:
        return "flat", None

    total_sse = sse_about_mean(xs)
    if total_sse <= 1e-12:
        return "flat", None

    # --- oscillation first (it can hide under a mild trend) ---
    is_osc, _period, _strength = oscillation_evidence(xs)
    if is_osc:
        # Onset: does a variance change point explain the series much
        # better than one segment? If yes, oscillation starts there.
        single_nll = gaussian_nll(xs)
        two_nll, k = best_variance_change(xs)
        onset = 0
        if k is not None and single_nll - two_nll > 12.0:
            # Confirm the tail really oscillates more than the head.
            head_osc, _, head_s = oscillation_evidence(xs[:k]) if k >= 16 else (False, 0, 0.0)
            tail_osc, _, tail_s = oscillation_evidence(xs[k:])
            if tail_osc and tail_s >= head_s:
                onset = k
        return "oscillating", onset

    # --- oscillation that only starts partway through ---
    # Whole-series evidence can miss a late-starting oscillation; test the
    # tail after the best variance change point.
    single_nll = gaussian_nll(xs)
    two_nll, k_var = best_variance_change(xs)
    if k_var is not None and single_nll - two_nll > 12.0 and n - k_var >= 24:
        tail_osc, _, tail_s = oscillation_evidence(xs[k_var:])
        head_osc, _, head_s = (
            oscillation_evidence(xs[:k_var]) if k_var >= 24 else (False, 0, 0.0)
        )
        if tail_osc and (not head_osc or tail_s > head_s):
            return "oscillating", k_var

    # --- piecewise model comparison by BIC ---
    _, slope, sse_lin = linfit(xs)
    sse_step, k_step, m_before, m_after = best_step(xs)
    sse_ramp, k_ramp, slope_after = best_ramp(xs)

    candidates = [
        (bic(total_sse, n, 2), "flat"),
        (bic(sse_lin, n, 3), "linear"),
        (bic(sse_step, n, 4), "step"),
        (bic(sse_ramp, n, 5), "ramp"),
    ]
    candidates.sort(key=lambda c: c[0])
    best_model = candidates[0][1]

    if best_model == "flat":
        return "flat", None
    if best_model == "linear":
        return ("rising" if slope > 0 else "falling"), 0
    if best_model == "step":
        return ("step_up" if m_after > m_before else "step_down"), k_step
    # ramp: flat, then trend from k_ramp
    return ("rising" if slope_after > 0 else "falling"), k_ramp


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_series(path):
    """Returns list of (id_or_None, [floats])."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = None
    if isinstance(data, dict):
        for key in ("series", "data", "signals", "values"):
            if key in data and isinstance(data[key], list):
                items = data[key]
                break
        if items is None:
            raise ValueError("input object has no recognised series list")
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("unrecognised input format")

    out = []
    for item in items:
        if isinstance(item, dict):
            values = None
            for key in ("values", "series", "data", "signal", "y"):
                if key in item and isinstance(item[key], list):
                    values = item[key]
                    break
            if values is None:
                raise ValueError("series object has no recognised values list")
            out.append((item.get("id"), [float(v) for v in values]))
        elif isinstance(item, list):
            out.append((None, [float(v) for v in item]))
        else:
            raise ValueError("unrecognised series entry")
    return out


def main(argv):
    in_path = argv[1] if len(argv) > 1 else "input.json"
    out_path = argv[2] if len(argv) > 2 else "answers.json"
    series = load_series(in_path)
    answers = []
    for i, (sid, values) in enumerate(series):
        label, onset = classify_series(values)
        entry = {"index": i, "label": label, "onset": onset}
        if sid is not None:
            entry["id"] = sid
        answers.append(entry)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2)
    print(f"classified {len(answers)} series -> {out_path}")


if __name__ == "__main__":
    main(sys.argv)
