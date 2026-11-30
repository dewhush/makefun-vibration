[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/dewhush/makefun-vibration/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/dewhush/makefun-vibration/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

# Vibration Trend Classification (make.fun bounty entry)

Python 3, standard library only. Classifies vibration time series into
trend labels and estimates the onset index where each trend starts.

## Run

```bash
python3 main.py [input.json] [answers.json]   # defaults: input.json, answers.json
```

## I/O format — ASSUMED (unverified)

The exact hidden-test format was not available. **Every item here is an
assumption to verify:**

- **Input** JSON, one of:
  - `{"series": [[v, v, ...], [v, v, ...]]}`
  - `[{"id": <any>, "values": [v, v, ...]}, ...]`
  - `[[v, v, ...], [v, v, ...]]`
  (a few alias keys — `data`, `signals`, `signal`, `y` — are also accepted)
- **Output** `answers.json`: a list of
  `{"index": i, "label": "...", "onset": k}` objects (plus `"id"` echoed
  when the input provided one), in input order.
- **Labels**: `flat`, `rising`, `falling`, `oscillating`, `step_up`,
  `step_down`. If the grader uses a different label set (e.g. a single
  `step` label, or `increasing`/`decreasing`), the mapping is a
  one-line change in `classify_series`.
- **Onset**: 0-based index where the trend starts; `0` for trends
  present from the start; `null` for flat series.

## Method

- **Oscillation**: linear detrend + smoothing; zero-crossing count
  checked against the period implied by the autocorrelation (first zero
  crossing → quarter period, first peak after it → period, half-period
  dip required — this rejects step/ramp residuals, which stay positively
  autocorrelated). A least-squares sinusoid fit (R²) around the
  autocorrelation-implied period provides independent evidence for
  short segments holding only ~1.5–2 cycles.
- **Trend / step / ramp**: exhaustive piecewise least-squares search
  over the change point comparing flat / linear / two-mean step /
  flat-then-linear ramp models, selected by BIC. The winning model's
  change point is the onset.
- **Oscillation onset**: two-segment Gaussian (mean+variance)
  change-point search; accepted only when it clearly beats the
  single-segment model and the tail oscillates more than the head.

## Tests

```bash
python3 test_vibration.py
```

Generates 216 synthetic series (9 classes × 12 × 2 noise levels,
n = 200, deterministic seed): flat, rising, falling, oscillating,
step_up, step_down, ramp-after-onset (→ rising/falling),
oscillation-after-onset (→ oscillating). Also runs the CLI end-to-end
(input.json → answers.json).

Latest results:

- Classification accuracy: **211/216 = 97.7%**
  (flat/rising/falling/oscillating/step_up/step_down/ramp_up 24/24 each,
  ramp_down 22/24, osc_onset 21/24)
- Onset MAE: **5.66 samples** over 191 series with an onset;
  72.3% within ±5 samples
- CLI end-to-end: OK

Known weak spots: oscillations that start late at high noise (few
cycles in the tail) can be missed; a ramp-down tail can occasionally
look sinusoidal. Both are rare in testing (5 failures / 216).

## Files

- `main.py` — classifier + CLI (the entry)
- `test_vibration.py` — synthetic test suite
- `README.md` — this file
