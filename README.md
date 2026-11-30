[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/dewhush/makefun-vibration/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/dewhush/makefun-vibration/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

# Vibration Trend Classification and Onset Estimation

Python 3, standard library only. Classifies a vibration amplitude
series into one of `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data` and estimates the onset time where
the baseline first departs.

## Run

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads each `<id>.in` (one UTF-8 JSON line:
`{"timestamps": [...], "values": [...]}`) and writes the matching
`<id>.out`: `{"label": "...", "onset_time": <number|null>}`.

## Method

- **Active/inactive split**: low floor readings are excluded when a
  distinct low cluster exists (largest multiplicative gap ≥ 2.5× in
  sorted values, lower side ≤ 60% of readings).
- **Insufficient-data rules** first: < 15 active readings (A) or
  active span < 14 days (B); rule C (clear departure only in the last
  2–5 readings over < 7 days) after shape analysis.
- **Shape**: median-smoothed active series (isolated glitches and
  restart transients suppressed); early vs late levels against a
  robust noise scale; a mid-series elevation that recovers toward its
  local baseline is a spike; otherwise a piecewise change-point split
  locates the change, and the post-change group decides step
  (middle ≈ end plateau) vs sustained rise (end clearly above middle
  with a continuing slope). Onset is the first sustained departure
  for a rise, and the transition start for a step (midpoint crossing
  when abrupt, low crossing when a multi-day ramp).

## Tests

```bash
python3 test_vibration.py
```

Synthetic labelled cases for every label plus rules A/B. The
classifier also passes all 8 public dev examples of the bounty kit
(label and onset within tolerance).

## Files

- `main.py` — classifier + CLI (the entry)
- `test_vibration.py` — synthetic test suite
- `README.md` — this file
