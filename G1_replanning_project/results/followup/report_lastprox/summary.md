# Results

## Per method and condition

| method | cond | n | success (95% CI) | lifted | drop | fall | timeout | recovered / pushed | recovery s (median) | jerk | switches/ep | queries/ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lastprox_T99 | nominal | 20 | 15/20 = 0.75 [0.53, 0.89] | 20 | 1 | 0 | 4 | 0/0 | nan | 0.0272 | 30.6 | 174 |
| lastprox_chunk | nominal | 20 | 18/20 = 0.90 [0.70, 0.97] | 20 | 0 | 0 | 2 | 0/0 | nan | 0.0213 | 0.0 | 46 |
| lastprox_keeponly | nominal | 20 | 16/20 = 0.80 [0.58, 0.92] | 20 | 2 | 0 | 2 | 0/0 | nan | 0.0260 | 27.1 | 158 |
| lastprox_T99 | push | 20 | 17/20 = 0.85 [0.64, 0.95] | 20 | 0 | 0 | 3 | 17/20 | 1.94 | 0.0259 | 29.1 | 184 |
| lastprox_chunk | push | 20 | 15/20 = 0.75 [0.53, 0.89] | 20 | 2 | 0 | 3 | 15/20 | 1.70 | 0.0229 | 0.0 | 60 |
| lastprox_keeponly | push | 20 | 16/20 = 0.80 [0.58, 0.92] | 20 | 2 | 0 | 2 | 16/20 | 1.97 | 0.0243 | 28.2 | 170 |

## Disturbance size (pushed episodes)

Box displacement from its position at onset: peak within 0.5 s, and residual 0.5 s / 1.0 s after onset (median [IQR], cm). Contact = first time the hands move the box (s after onset).

| method | cond | mode | pushed | peak | residual +0.5 s | residual +1.0 s | contact after onset, s |
|---|---|---|---|---|---|---|---|
| lastprox_T99 | push | teleport | 20 | 4.04 [4.00, 5.50] | 4.00 [4.00, 4.44] | 4.06 [4.00, 4.52] | 0.49 [0.28, 1.02] |
| lastprox_chunk | push | teleport | 20 | 4.00 [4.00, 4.27] | 4.00 [4.00, 4.17] | 4.04 [4.00, 4.72] | 0.71 [0.32, 1.30] |
| lastprox_keeponly | push | teleport | 20 | 4.14 [4.00, 4.76] | 4.00 [4.00, 4.32] | 4.00 [3.79, 4.11] | 0.37 [0.29, 0.71] |

## Paired success difference vs `lastprox_keeponly` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| lastprox_T99 | nominal | 20 | -0.050 [-0.350, +0.250] |
| lastprox_chunk | nominal | 20 | +0.100 [-0.150, +0.350] |
| lastprox_T99 | push | 20 | +0.050 [-0.200, +0.300] |
| lastprox_chunk | push | 20 | -0.050 [-0.250, +0.150] |

## Paired success difference vs `lastprox_chunk` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| lastprox_T99 | nominal | 20 | -0.150 [-0.350, +0.050] |
| lastprox_keeponly | nominal | 20 | -0.100 [-0.350, +0.150] |
| lastprox_T99 | push | 20 | +0.100 [-0.101, +0.350] |
| lastprox_keeponly | push | 20 | +0.050 [-0.150, +0.250] |

## Plan-change signal d_n as a push detector (methods: threshold, always)

- Positives: releases whose query image is 1–25 steps after a real push onset (n=123).
- Phase-matched negatives: same window after the *virtual* onset in nominal runs (n=125).
- **AUC (phase-matched): 0.540**; AUC vs all nominal releases: 0.661
- Detection (d_n > nominal p99 = 1.590): 37/40 pushed episodes; median latency 19500 ms after onset.
- Reference: the arm-tracking / finger / age features used in the previous design do not change before contact, so they carry no information in this window by construction.

### d_n push detection per method (phase-matched AUC, window 1–25 steps after onset)

| method | positives | negatives | AUC |
|---|---|---|---|
| lastprox_keeponly | 62 | 61 | 0.550 |
| lastprox_T99 | 61 | 64 | 0.525 |
