# Results

## Per method and condition

| method | cond | n | success (95% CI) | lifted | drop | fall | timeout | recovered / pushed | recovery s (median) | jerk | switches/ep | queries/ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chunk | nominal | 20 | 19/20 = 0.95 [0.76, 0.99] | 20 | 0 | 0 | 1 | 0/0 | nan | 0.0239 | 0.0 | 47 |
| always | nominal | 15 | 0/15 = 0.00 [0.00, 0.20] | 15 | 1 | 0 | 14 | 0/0 | nan | 0.0229 | 186.0 | 188 |
| crossfade | nominal | 20 | 0/20 = 0.00 [0.00, 0.16] | 20 | 0 | 0 | 20 | 0/0 | nan | 0.0076 | 186.0 | 188 |
| threshold | nominal | 20 | 1/20 = 0.05 [0.01, 0.24] | 20 | 0 | 0 | 19 | 0/0 | nan | 0.0184 | 62.1 | 188 |
| qgate_nodn | nominal | 20 | 2/20 = 0.10 [0.03, 0.30] | 20 | 0 | 0 | 18 | 0/0 | nan | 0.0198 | 57.7 | 188 |
| keeponly | nominal | 20 | 20/20 = 1.00 [0.84, 1.00] | 20 | 0 | 0 | 0 | 0/0 | nan | 0.0267 | 28.6 | 165 |
| qgate_B | nominal | 20 | 11/20 = 0.55 [0.34, 0.74] | 20 | 0 | 0 | 9 | 0/0 | nan | 0.0233 | 45.8 | 178 |
| qgate_A | nominal | 20 | 6/20 = 0.30 [0.15, 0.52] | 20 | 0 | 0 | 14 | 0/0 | nan | 0.0194 | 51.5 | 189 |
| chunk | push | 20 | 14/20 = 0.70 [0.48, 0.85] | 20 | 3 | 0 | 3 | 14/20 | 1.72 | 0.0229 | 0.0 | 61 |
| always | push | 10 | 1/10 = 0.10 [0.02, 0.40] | 10 | 0 | 0 | 9 | 1/10 | 0.30 | 0.0226 | 179.0 | 188 |
| crossfade | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 20 | 2 | 0 | 18 | 0/20 | nan | 0.0086 | 173.4 | 188 |
| threshold | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 20 | 0 | 0 | 20 | 0/20 | nan | 0.0211 | 63.9 | 188 |
| qgate_nodn | push | 20 | 2/20 = 0.10 [0.03, 0.30] | 20 | 0 | 0 | 18 | 2/20 | 1.93 | 0.0188 | 56.5 | 188 |
| keeponly | push | 20 | 19/20 = 0.95 [0.76, 0.99] | 20 | 0 | 0 | 1 | 19/20 | 1.66 | 0.0248 | 27.4 | 166 |
| qgate_B | push | 20 | 7/20 = 0.35 [0.18, 0.57] | 20 | 1 | 0 | 12 | 7/20 | 1.50 | 0.0196 | 48.9 | 189 |
| qgate_A | push | 20 | 11/20 = 0.55 [0.34, 0.74] | 20 | 0 | 0 | 9 | 11/20 | 1.98 | 0.0193 | 48.0 | 190 |

## Paired success difference vs `chunk` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| always | nominal | 15 | -0.933 [-1.000, -0.800] |
| crossfade | nominal | 20 | -0.950 [-1.000, -0.850] |
| threshold | nominal | 20 | -0.900 [-1.000, -0.750] |
| qgate_nodn | nominal | 20 | -0.850 [-1.000, -0.700] |
| keeponly | nominal | 20 | +0.050 [+0.000, +0.150] |
| qgate_B | nominal | 20 | -0.400 [-0.600, -0.200] |
| qgate_A | nominal | 20 | -0.650 [-0.850, -0.450] |
| always | push | 10 | -0.600 [-0.900, -0.300] |
| crossfade | push | 20 | -0.700 [-0.900, -0.500] |
| threshold | push | 20 | -0.700 [-0.900, -0.500] |
| qgate_nodn | push | 20 | -0.600 [-0.800, -0.400] |
| keeponly | push | 20 | +0.250 [+0.100, +0.450] |
| qgate_B | push | 20 | -0.350 [-0.650, -0.050] |
| qgate_A | push | 20 | -0.150 [-0.350, +0.050] |

## Plan-change signal d_n as a push detector (methods: always, crossfade, threshold)

- Positives: releases whose query image is 1–25 steps after a real push onset (n=243).
- Phase-matched negatives: same window after the *virtual* onset in nominal runs (n=233).
- **AUC (phase-matched): 0.499**; AUC vs all nominal releases: 0.730
- Detection (d_n > nominal p99 = 1.590): 27/75 pushed episodes; median latency 18840 ms after onset.
- Reference: the arm-tracking / finger / age features used in the previous design do not change before contact, so they carry no information in this window by construction.

### d_n push detection per method (phase-matched AUC, window 1–25 steps after onset)

| method | positives | negatives | AUC |
|---|---|---|---|
| always | 46 | 45 | 0.521 |
| crossfade | 67 | 62 | 0.490 |
| threshold | 67 | 64 | 0.544 |
| keeponly | 63 | 62 | 0.449 |
| qgate_A | 66 | 65 | 0.586 |
| qgate_B | 61 | 64 | 0.508 |
| qgate_nodn | 64 | 63 | 0.502 |
