#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun brief).

Contract: reads one UTF-8 JSON line from a .in file in MAKEFUN_INPUT_DIR
(default /input): {"timestamps": [...], "values": [...]} with equal-length
arrays. Writes one UTF-8 JSON line to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output), same stem:
{"label": <label>, "onset_time": <number|null>}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Onset is when the baseline first departs.

Method (stdlib only, deterministic):
  * Split off low inactive (floor) readings by the largest gap in
    log-value space when a distinct low cluster exists.
  * Apply insufficient-data rules A (<15 active readings) and
    B (active span < 14 days) before any shape analysis.
  * Median-smooth the active series (kills isolated glitches and
    restart transients), then compare early vs late levels against a
    robust noise scale; locate the departure with a piecewise
    change-point search; distinguish a plateau (step) from a rise
    that continues to the end, and a mid-series elevation that
    recovers (spike).
  * Rule C: a clear upward departure confined to the very end with
    2-5 elevated readings over < 7 days is insufficient_data.
"""

import json
import math
import os
import sys


# ---------------------------------------------------------------------------
# Robust helpers
# ---------------------------------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def quantile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    i = min(len(sorted_xs) - 1, max(0, int(q * len(sorted_xs))))
    return sorted_xs[i]


def rolling_median(xs, w):
    n = len(xs)
    if w <= 1 or n == 0:
        return list(xs)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(xs[lo:hi]))
    return out


def noise_scale(vals):
    """Robust per-reading noise from first differences."""
    if len(vals) < 3:
        return 0.0
    diffs = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
    return median(diffs) / 0.954  # MAD of diffs -> sigma of one reading


# ---------------------------------------------------------------------------
# Active / inactive split
# ---------------------------------------------------------------------------

def active_mask(vals):
    """Exclude a distinct low floor cluster, if one exists.

    Looks for the largest multiplicative gap between consecutive sorted
    values whose lower side holds at most 60% of the readings; a gap of
    at least 2.5x marks everything below it inactive. Otherwise every
    reading is active.
    """
    n = len(vals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: vals[i])
    best_gap, best_k = 0.0, None
    for k in range(n - 1):
        lo, hi = vals[order[k]], vals[order[k + 1]]
        if lo <= 0:
            continue
        gap = hi / lo
        if gap > best_gap and (k + 1) <= 0.6 * n:
            best_gap, best_k = gap, k
    mask = [True] * n
    if best_k is not None and best_gap >= 2.5:
        # Guard: a genuine low baseline before a big step is not a
        # floor. A floor cluster sits far below the overall median;
        # a pre-step baseline (even 3x below the new level) does not.
        low_med = median([vals[order[k]] for k in range(best_k + 1)])
        if low_med < 0.2 * median(vals):
            for k in range(best_k + 1):
                mask[order[k]] = False
    return mask


# ---------------------------------------------------------------------------
# Change-point search on the smoothed active series
# ---------------------------------------------------------------------------

def best_step_split(ts, ys):
    """Index k minimising SSE of two-constant model (split before k)."""
    n = len(ys)
    if n < 4:
        return None
    pre = [0.0] * (n + 1)
    pre2 = [0.0] * (n + 1)
    for i, y in enumerate(ys):
        pre[i + 1] = pre[i] + y
        pre2[i + 1] = pre2[i] + y * y

    def sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = pre[b] - pre[a]
        return (pre2[b] - pre2[a]) - s * s / m

    best_k, best = None, None
    for k in range(2, n - 1):
        v = sse(0, k) + sse(k, n)
        if best is None or v < best:
            best, best_k = v, k
    return best_k


def linfit_slope(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    den = sum((t - mt) ** 2 for t in ts)
    if den == 0:
        return 0.0
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / den


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def classify(ts_all, vs_all):
    if len(ts_all) != len(vs_all) or not ts_all:
        return "insufficient_data", None
    mask = active_mask(vs_all)
    ta = [t for t, m in zip(ts_all, mask) if m]
    va = [v for v, m in zip(vs_all, mask) if m]
    na = len(ta)

    # Rules A and B take precedence regardless of shape.
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None

    sm = rolling_median(va, 5 if na >= 25 else 3)
    sigma = noise_scale(va)
    # Level noise of a median over ~na/4 readings.
    seg = max(4, na // 4)
    early = median(sm[:seg])
    late = median(sm[-seg:])
    mid = sm[seg:-seg] if na > 2 * seg else sm
    mid_peak = max(mid) if mid else early
    lvl_sigma = sigma / math.sqrt(seg) if sigma > 0 else 0.0
    # A level shift must clear both noise and a relative floor.
    thresh = max(5.0 * lvl_sigma, 0.08 * max(early, 1e-9), 3.0 * sigma / math.sqrt(5))

    def confirmed(onset_idx):
        """Brief's confirmation: >=6 active before onset spanning >=10d,
        >=7 at/after spanning >=14d."""
        pre_t = ta[:onset_idx]
        post_t = ta[onset_idx:]
        return (len(pre_t) >= 6 and (pre_t[-1] - pre_t[0] >= 10 if pre_t else False)
                and len(post_t) >= 7 and post_t[-1] - post_t[0] >= 14)

    def rule_c():
        """Clear upward departure only at the very end: 2-5 elevated
        active readings (glitches excluded by smoothing), with
        last_active - midpoint(last pre-departure, first elevated) < 7d."""
        base = median(sm[: max(6, na - 6)])
        thr = base + max(thresh, 0.25 * max(base, 1e-9))
        k = na
        while k > 0 and sm[k - 1] > thr:
            k -= 1
        tail = na - k
        if 2 <= tail <= 5 and k >= 6:
            # A restart transient decays back toward base; a genuine
            # departure is still elevated at the last reading.
            tail_peak = max(sm[k:])
            if sm[-1] <= base + 0.5 * (tail_peak - base):
                return False
            mid_t = 0.5 * (ta[k - 1] + ta[k])
            if ta[-1] - mid_t < 7:
                return True
        return False

    rise = late - early

    def departure_idx(level_from, level_to, around):
        """First index near `around` where the smoothed series departs
        level_from toward level_to and stays departed."""
        delta = max(0.6 * thresh, 0.08 * abs(level_to - level_from))
        thr = level_from + delta if level_to > level_from else level_from - delta
        i = around
        if level_to > level_from:
            while i > 0 and sm[i - 1] > thr:
                i -= 1
            while i < na - 1 and sm[i] <= thr:
                i += 1
        return i

    # --- Mid-series spike that recovers -------------------------------------
    if mid_peak - early > max(thresh, 0.3 * max(early, 1e-9)):
        # Elevation must be multi-reading / multi-day and recover toward
        # the local pre-spike baseline (recurring operating levels can
        # make the global early level unrepresentative).
        pk = sm.index(mid_peak)
        half = early + 0.5 * (mid_peak - early)
        a = pk
        while a > 0 and sm[a - 1] > half:
            a -= 1
        b = pk
        while b < na - 1 and sm[b + 1] > half:
            b += 1
        # Recurring excursions to the same high level across the whole
        # series are operating levels, not one spike. A genuine spike's
        # excursions (noise may split them) cluster in one region.
        run_bounds = []
        above = False
        for i2, v in enumerate(sm):
            if v > half and not above:
                run_bounds.append([i2, i2])
                above = True
            elif v > half:
                run_bounds[-1][1] = i2
            else:
                above = False
        if len(run_bounds) >= 3 and (
            run_bounds[0][0] < 0.25 * na and run_bounds[-1][1] > 0.75 * na
            or len(run_bounds) >= 5
        ):
            a = b = -1  # not a spike; fall through to level analysis
        local_base = median(sm[max(0, a - 20):a]) if a >= 3 else early
        post_base = median(sm[b + 1:b + 21]) if b + 1 < na else late
        recovered = post_base - local_base <= 0.5 * (mid_peak - local_base)
        if b - a + 1 >= 3 and ta[b] - ta[a] >= 2 and recovered and b < na - 3:
            onset_idx = departure_idx(local_base, mid_peak, a)
            # Refine on raw readings (smoothing lags the departure).
            lvl = local_base + 0.25 * (mid_peak - local_base)
            for i in range(max(0, onset_idx - 4), min(na - 1, onset_idx + 4) + 1):
                if va[i] > lvl:
                    onset_idx = i
                    break
            if confirmed(onset_idx):
                return "spike_recovery", ta[onset_idx]
            return "no_change", None

    # --- No significant late elevation --------------------------------------
    if rise <= thresh:
        if rule_c():
            return "insufficient_data", None
        return "no_change", None

    # --- Recurring operating levels ------------------------------------------
    # If readings in the first 14 days already sit at the late level a
    # good part of the time, the "rise" is a recurring operating level,
    # not a baseline change (a genuine step's first 14 days are all at
    # the old level unless it starts too early to confirm anyway).
    early_win = [v for t, v in zip(ta, sm) if t <= ta[0] + 14]
    if len(early_win) >= 6:
        at_late = sum(1 for v in early_win if abs(v - late) <= thresh)
        if at_late >= 0.3 * len(early_win):
            return "no_change", None

    # --- Upward change: shape first, then onset ------------------------------
    k = best_step_split(ta, sm)
    if k is None:
        return "no_change", None
    pre_level = median(sm[:k]) if k >= 2 else early
    post_level = median(sm[k:]) if na - k >= 2 else late
    shift = post_level - pre_level

    # Step (plateau) vs sustained rise, judged on the group after the
    # split: a step's transition is over well before the middle of the
    # post group, so middle and end share a plateau; a sustained rise
    # keeps climbing to the end.
    post_t = ta[k:]
    post_v = sm[k:]
    m = len(post_v)
    mid_post = median(post_v[int(0.4 * m):int(0.65 * m) + 1])
    end_post = median(post_v[-max(3, m // 5):])
    slope2 = linfit_slope(post_t[m // 2:], post_v[m // 2:])
    span2 = post_t[-1] - post_t[m // 2]
    # Thirds of the post group: a genuine continuing rise climbs
    # through all three; oscillation between operating levels does not.
    t1 = median(post_v[: max(1, m // 3)])
    t2 = median(post_v[m // 3: max(m // 3 + 1, 2 * m // 3)])
    t3 = median(post_v[2 * m // 3:])
    climbing = t3 > t2 > t1 and (t3 - t1) > max(thresh, 0.2 * rise)
    still_rising = (
        (end_post - mid_post > max(thresh, 0.3 * rise)
         and slope2 * span2 > 0.4 * (end_post - mid_post))
        # A rise that slows but keeps climbing to the end.
        or (climbing and slope2 > 0
            and slope2 * span2 > 0.5 * (end_post - mid_post)
            and end_post - mid_post > max(thresh, 0.15 * rise))
    )

    sigma_sm = sigma / math.sqrt(5) if sigma > 0 else 0.0
    if still_rising:
        # Onset: first sustained departure from the pre level.
        thr = pre_level + max(2.5 * sigma_sm, 0.04 * (late - pre_level))
        onset_idx = k
        while onset_idx > 0 and sm[onset_idx - 1] > thr:
            onset_idx -= 1
        while onset_idx < na - 1 and sm[onset_idx] <= thr:
            onset_idx += 1
    else:
        # Step: onset is when the transition begins. Fit a
        # constant -> linear ramp -> constant model over candidate
        # (start, end) pairs around the split and take the best
        # start; an abrupt step fits a near-zero-length ramp at the
        # jump, a finite ramp fits its true start.
        def crossing(frac):
            thr = pre_level + frac * shift
            i = k
            while i > 0 and sm[i - 1] > thr:
                i -= 1
            while i < na - 1 and sm[i] <= thr:
                i += 1
            return i
        i05, i50, i95 = crossing(0.05), crossing(0.5), crossing(0.95)
        # Prefix sums for O(1) segment SSE (constant and linear).
        pt = [0.0] * (na + 1); py = [0.0] * (na + 1)
        ptt = [0.0] * (na + 1); pty = [0.0] * (na + 1); pyy = [0.0] * (na + 1)
        for i in range(na):
            pt[i + 1] = pt[i] + ta[i]; py[i + 1] = py[i] + sm[i]
            ptt[i + 1] = ptt[i] + ta[i] * ta[i]
            pty[i + 1] = pty[i] + ta[i] * sm[i]
            pyy[i + 1] = pyy[i] + sm[i] * sm[i]

        def sse_const(a, b):
            m = b - a
            if m <= 0:
                return 0.0
            s = py[b] - py[a]
            return (pyy[b] - pyy[a]) - s * s / m

        def sse_lin(a, b):
            m = b - a
            if m < 2:
                return 0.0
            st, sy = pt[b] - pt[a], py[b] - py[a]
            stt, sty, syy = ptt[b] - ptt[a], pty[b] - pty[a], pyy[b] - pyy[a]
            den = m * stt - st * st
            if den <= 0:
                return sse_const(a, b)
            slope = (m * sty - st * sy) / den
            inter = (sy - slope * st) / m
            return syy - 2 * inter * sy - 2 * slope * sty + m * inter * inter + 2 * inter * slope * st + slope * slope * stt

        def candidates(lo, hi):
            lo, hi = max(2, lo), min(na - 2, hi)
            if hi <= lo:
                return [lo]
            step = max(1, (hi - lo) // 40)
            return list(range(lo, hi + 1, step))

        best = None
        onset_idx, best_e = i50, i50
        for o in candidates(i05 - 2, i50):
            for e in candidates(i50, i95 + 2):
                if e < o:
                    continue
                v = sse_const(0, o) + sse_lin(o, e) + sse_const(e, na)
                if best is None or v < best:
                    best, onset_idx, best_e = v, o, e
        # If most of the shift happens in one short jump (an abrupt
        # step, possibly after drift or an operating-level change
        # that the ramp fit mistook for a ramp start), the onset is
        # that jump, not the fitted ramp start.
        jump_i, jump_v = None, 0.0
        for i in range(max(2, i05 - 2), min(na, i95 + 3)):
            dv = sm[i] - sm[i - 2]
            if dv > jump_v:
                jump_v, jump_i = dv, i
        if jump_i is not None and jump_v >= 0.4 * shift:
            onset_idx = jump_i - 2

    # Refine onset on the raw series: median smoothing lags the true
    # departure by a reading or two, which matters when readings are
    # sparse. Take the first raw reading near the smoothed onset that
    # is clearly above the pre level.
    if shift > 0:
        lvl = pre_level + 0.25 * shift
        lo_i = max(0, onset_idx - 4)
        hi_i = min(na - 1, onset_idx + 4)
        for i in range(lo_i, hi_i + 1):
            if va[i] > lvl:
                onset_idx = i
                break

    if not confirmed(onset_idx):
        if rule_c():
            return "insufficient_data", None
        # A change too close to the start/end to confirm counts as
        # no confirmed change (ambiguous 6-reading / 7-14d cases are
        # excluded by the brief, so do not claim a label for them).
        return "no_change", None

    onset_t = ta[onset_idx]
    if still_rising:
        return "sustained_rise", onset_t
    return "step_stable", onset_t


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not files and len(argv) > 1:
        files = [os.path.basename(argv[1])]
        in_dir = os.path.dirname(os.path.abspath(argv[1]))
    os.makedirs(out_dir, exist_ok=True)
    for name in files:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read().strip().splitlines()[0])
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        label, onset = classify(ts, vs)
        if onset is not None:
            onset = min(max(onset, ts[0]), ts[-1])
        out = {"label": label, "onset_time": onset}
        stem = name[:-3] if name.endswith(".in") else name
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main(sys.argv)
