# Results

## Per method and condition

| method | cond | n | success (95% CI) | lifted | drop | fall | timeout | recovered / pushed | recovery s (median) | jerk | switches/ep | queries/ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s15_T99 | nominal | 20 | 11/20 = 0.55 [0.34, 0.74] | 20 | 1 | 0 | 8 | 0/0 | nan | 0.0150 | 31.6 | 191 |
| s15_chunk | nominal | 20 | 12/20 = 0.60 [0.39, 0.78] | 20 | 0 | 0 | 8 | 0/0 | nan | 0.0144 | 0.0 | 46 |
| s15_keeponly | nominal | 20 | 10/20 = 0.50 [0.30, 0.70] | 20 | 0 | 0 | 10 | 0/0 | nan | 0.0150 | 33.1 | 190 |
| s15_old_qgate_A | nominal | 20 | 8/20 = 0.40 [0.22, 0.61] | 20 | 1 | 0 | 11 | 0/0 | nan | 0.0135 | 50.0 | 190 |
| s15_qgate_A | nominal | 20 | 10/20 = 0.50 [0.30, 0.70] | 19 | 0 | 0 | 10 | 0/0 | nan | 0.0158 | 37.5 | 190 |
| s15_qgate_B | nominal | 20 | 13/20 = 0.65 [0.43, 0.82] | 20 | 3 | 0 | 4 | 0/0 | nan | 0.0154 | 31.4 | 186 |
| s15_qgate_nodn | nominal | 20 | 6/20 = 0.30 [0.15, 0.52] | 20 | 1 | 0 | 13 | 0/0 | nan | 0.0134 | 35.5 | 190 |
| s15_T99 | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 19 | 6 | 0 | 14 | 0/20 | nan | 0.0211 | 28.0 | 190 |
| s15_chunk | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 19 | 16 | 0 | 4 | 0/20 | nan | 0.0161 | 0.0 | 90 |
| s15_keeponly | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 19 | 10 | 0 | 10 | 0/20 | nan | 0.0249 | 23.0 | 158 |
| s15_old_qgate_A | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 18 | 12 | 0 | 8 | 0/20 | nan | 0.0189 | 28.9 | 160 |
| s15_qgate_A | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 18 | 10 | 0 | 10 | 0/20 | nan | 0.0203 | 25.6 | 192 |
| s15_qgate_B | push | 20 | 1/20 = 0.05 [0.01, 0.24] | 19 | 11 | 0 | 8 | 1/20 | 6.88 | 0.0197 | 24.5 | 192 |
| s15_qgate_nodn | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 20 | 8 | 0 | 12 | 0/20 | nan | 0.0210 | 25.3 | 190 |

## Disturbance size (pushed episodes)

Box displacement from its position at onset: peak within 0.5 s, and residual 0.5 s / 1.0 s after onset (median [IQR], cm). Contact = first time the hands move the box (s after onset).

| method | cond | mode | pushed | peak | residual +0.5 s | residual +1.0 s | contact after onset, s |
|---|---|---|---|---|---|---|---|
| s15_T99 | push | teleport | 20 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.41 [1.40, 1.44] |
| s15_chunk | push | teleport | 20 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.42 [1.35, 1.44] |
| s15_keeponly | push | teleport | 20 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.40 [1.38, 1.44] |
| s15_old_qgate_A | push | teleport | 20 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.40 [1.36, 1.48] |
| s15_qgate_A | push | teleport | 20 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.44 [1.38, 1.46] |
| s15_qgate_B | push | teleport | 20 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.42 [1.40, 1.44] |
| s15_qgate_nodn | push | teleport | 20 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.39 [1.38, 1.42] |

## Paired success difference vs `s15_keeponly` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| s15_T99 | nominal | 20 | +0.050 [-0.200, +0.300] |
| s15_chunk | nominal | 20 | +0.100 [-0.100, +0.300] |
| s15_old_qgate_A | nominal | 20 | -0.100 [-0.400, +0.200] |
| s15_qgate_A | nominal | 20 | +0.000 [-0.251, +0.300] |
| s15_qgate_B | nominal | 20 | +0.150 [-0.200, +0.450] |
| s15_qgate_nodn | nominal | 20 | -0.200 [-0.500, +0.100] |
| s15_T99 | push | 20 | +0.000 [+0.000, +0.000] |
| s15_chunk | push | 20 | +0.000 [+0.000, +0.000] |
| s15_old_qgate_A | push | 20 | +0.000 [+0.000, +0.000] |
| s15_qgate_A | push | 20 | +0.000 [+0.000, +0.000] |
| s15_qgate_B | push | 20 | +0.050 [+0.000, +0.150] |
| s15_qgate_nodn | push | 20 | +0.000 [+0.000, +0.000] |

## Plan-change signal d_n as a push detector (methods: always)

- Positives: releases whose query image is 1–25 steps after a real push onset (n=0).
- Phase-matched negatives: same window after the *virtual* onset in nominal runs (n=0).
- **AUC (phase-matched): nan**; AUC vs all nominal releases: nan
- Reference: the arm-tracking / finger / age features used in the previous design do not change before contact, so they carry no information in this window by construction.

### d_n push detection per method (phase-matched AUC, window 1–25 steps after onset)

| method | positives | negatives | AUC |
|---|---|---|---|
| s15_keeponly | 60 | 60 | 0.492 |
| s15_old_qgate_A | 60 | 60 | 0.580 |
| s15_qgate_A | 60 | 60 | 0.502 |
| s15_qgate_B | 60 | 60 | 0.430 |
| s15_qgate_nodn | 60 | 60 | 0.439 |
| s15_T99 | 60 | 60 | 0.498 |
