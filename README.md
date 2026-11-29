# Vibration Trend Classifier

[![Vibration Trend Classification and Onset Estimation](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rdpratama/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rdpratama/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A robust vibration trend classifier with onset estimation, built for the
make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` (Python 3.13, standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from a `.in` file in
`MAKEFUN_INPUT_DIR` and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR`.

## Method (all in log space — vibration amplitudes are multiplicative)

1. **Inactive floor readings** are split off: every distinct-value
   threshold is scored by the log-gap above it and the separation of the
   two clusters; the widest validated gap wins (validated when the low
   group is interleaved with active readings, very low, or the active
   level returns to the same value on both sides of the low block).
2. **Isolated glitches** are dropped for shape analysis, but still count
   as active readings for the data rules.
3. **Rules A/B**: fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
4. **Robust time-binned median levels** drive the classification. A
   **spike** is an elevated episode that rises to a peak and recovers
   toward the baseline; recurring similar episodes are normal operating
   levels. Otherwise abrupt jumps and linear trends are detected, and the
   post-onset shape decides between `step_stable` (climb concentrated in
   one jump, level flat afterwards) and `sustained_rise` (climb spread
   over many bins, still climbing at the end).
5. **Rule C**: a clear upward departure only at the very end, with 2–5
   elevated readings inside 7 days, is `insufficient_data`.
6. **Onset**: for a rise, the first time the 21-day forward median level
   exceeds the 21-day backward median by half its maximum near the
   change (cycles average out over 21 days); for a step or spike, the
   split maximising the before/after 5-reading median difference.
   Reported as the midpoint bracketing the change.

## Results

- Public dev examples: **8/8** (labels exact, onsets within 0.3 days
  except dev-1 at 1.8 days, all inside the 4-day tolerance).
- 24 self-built synthetic stress cases (two-stage and accelerating
  rises, ramp steps, small steps, steps across gaps, slow and gapped
  spikes, cycles, drift, recurring levels, restart transients, glitches,
  floor blocks, and rules A/B/C): **24/24**.
- Deterministic: two runs over the same inputs write identical bytes.
- Runtime: ~0.05 s per dev case; a 30,000-reading case runs in ~0.4 s
  (cap is 1.2 s).
