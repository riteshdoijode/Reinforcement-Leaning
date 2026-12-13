# Results

## Per method and condition

| method | cond | n | success (95% CI) | lifted | drop | fall | timeout | recovered / pushed | recovery s (median) | jerk | switches/ep | queries/ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chunk | nominal | 20 | 19/20 = 0.95 [0.76, 0.99] | 20 | 0 | 0 | 1 | 0/0 | nan | 0.0239 | 0.0 | 47 |
| threshold | nominal | 20 | 1/20 = 0.05 [0.01, 0.24] | 20 | 0 | 0 | 19 | 0/0 | nan | 0.0184 | 62.1 | 188 |
| dntrig_T90 | nominal | 20 | 3/20 = 0.15 [0.05, 0.36] | 20 | 1 | 0 | 16 | 0/0 | nan | 0.0226 | 57.4 | 189 |
| dntrig_T99 | nominal | 20 | 17/20 = 0.85 [0.64, 0.95] | 20 | 1 | 0 | 2 | 0/0 | nan | 0.0260 | 29.0 | 180 |
| keeponly | nominal | 20 | 20/20 = 1.00 [0.84, 1.00] | 20 | 0 | 0 | 0 | 0/0 | nan | 0.0267 | 28.6 | 165 |
| chunk | push | 20 | 14/20 = 0.70 [0.48, 0.85] | 20 | 3 | 0 | 3 | 14/20 | 1.72 | 0.0229 | 0.0 | 61 |
| threshold | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 20 | 0 | 0 | 20 | 0/20 | nan | 0.0211 | 63.9 | 188 |
| dntrig_T90 | push | 20 | 2/20 = 0.10 [0.03, 0.30] | 20 | 1 | 0 | 17 | 2/20 | 2.04 | 0.0258 | 48.2 | 189 |
| dntrig_T99 | push | 20 | 15/20 = 0.75 [0.53, 0.89] | 20 | 0 | 0 | 5 | 15/20 | 1.74 | 0.0231 | 29.9 | 172 |
| keeponly | push | 20 | 19/20 = 0.95 [0.76, 0.99] | 20 | 0 | 0 | 1 | 19/20 | 1.66 | 0.0248 | 27.4 | 166 |

## Disturbance size (pushed episodes)

Box displacement from its position at onset: peak within 0.5 s, and residual 0.5 s / 1.0 s after onset (median [IQR], cm). Contact = first time the hands move the box (s after onset).

| method | cond | mode | pushed | peak | residual +0.5 s | residual +1.0 s | contact after onset, s |
|---|---|---|---|---|---|---|---|
| chunk | push | velocity | 20 | 2.90 [1.70, 2.99] | – | – | – |
| threshold | push | velocity | 20 | 2.98 [2.73, 2.99] | – | – | – |
| dntrig_T90 | push | velocity | 20 | 2.98 [2.83, 3.05] | 0.12 [0.04, 0.82] | 0.42 [0.12, 1.02] | 0.02 [0.02, 0.02] |
| dntrig_T99 | push | velocity | 20 | 2.86 [1.48, 2.98] | 0.09 [0.04, 0.14] | 0.19 [0.07, 0.74] | 0.02 [0.02, 0.02] |
| keeponly | push | velocity | 20 | 2.67 [1.54, 2.98] | – | – | – |

## Paired success difference vs `keeponly` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| chunk | nominal | 20 | -0.050 [-0.150, +0.000] |
| threshold | nominal | 20 | -0.950 [-1.000, -0.850] |
| dntrig_T90 | nominal | 20 | -0.850 [-1.000, -0.650] |
| dntrig_T99 | nominal | 20 | -0.150 [-0.300, +0.000] |
| chunk | push | 20 | -0.250 [-0.450, -0.100] |
| threshold | push | 20 | -0.950 [-1.000, -0.850] |
| dntrig_T90 | push | 20 | -0.850 [-1.000, -0.700] |
| dntrig_T99 | push | 20 | -0.200 [-0.450, +0.000] |

## Paired success difference vs `chunk` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| threshold | nominal | 20 | -0.900 [-1.000, -0.750] |
| dntrig_T90 | nominal | 20 | -0.800 [-1.000, -0.550] |
| dntrig_T99 | nominal | 20 | -0.100 [-0.300, +0.100] |
| keeponly | nominal | 20 | +0.050 [+0.000, +0.150] |
| threshold | push | 20 | -0.700 [-0.900, -0.500] |
| dntrig_T90 | push | 20 | -0.600 [-0.850, -0.350] |
| dntrig_T99 | push | 20 | +0.050 [-0.150, +0.250] |
| keeponly | push | 20 | +0.250 [+0.100, +0.450] |

## Plan-change signal d_n as a push detector (methods: threshold, always)

- Positives: releases whose query image is 1–25 steps after a real push onset (n=255).
- Phase-matched negatives: same window after the *virtual* onset in nominal runs (n=252).
- **AUC (phase-matched): 0.507**; AUC vs all nominal releases: 0.697
- Detection (d_n > nominal p99 = 1.590): 48/80 pushed episodes; median latency 19050 ms after onset.
- Reference: the arm-tracking / finger / age features used in the previous design do not change before contact, so they carry no information in this window by construction.

### d_n push detection per method (phase-matched AUC, window 1–25 steps after onset)

| method | positives | negatives | AUC |
|---|---|---|---|
| keeponly | 63 | 62 | 0.449 |
| dntrig_T99 | 62 | 61 | 0.586 |
| dntrig_T90 | 63 | 65 | 0.458 |
| threshold | 67 | 64 | 0.544 |
