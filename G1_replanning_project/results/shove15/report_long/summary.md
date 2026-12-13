# Results

## Per method and condition

| method | cond | n | success (95% CI) | lifted | drop | fall | timeout | recovered / pushed | recovery s (median) | jerk | switches/ep | queries/ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s15L_T99 | nominal | 50 | 31/50 = 0.62 [0.48, 0.74] | 49 | 3 | 0 | 16 | 0/0 | nan | 0.0148 | 32.0 | 187 |
| s15L_chunk | nominal | 50 | 39/50 = 0.78 [0.65, 0.87] | 49 | 5 | 0 | 6 | 0/0 | nan | 0.0162 | 0.0 | 54 |
| s15L_keeponly | nominal | 50 | 28/50 = 0.56 [0.42, 0.69] | 50 | 2 | 0 | 20 | 0/0 | nan | 0.0147 | 32.3 | 189 |
| s15L_old_qgate_A | nominal | 50 | 17/50 = 0.34 [0.22, 0.48] | 49 | 3 | 0 | 30 | 0/0 | nan | 0.0150 | 48.5 | 188 |
| s15L_qgate_A | nominal | 50 | 17/50 = 0.34 [0.22, 0.48] | 50 | 1 | 0 | 32 | 0/0 | nan | 0.0135 | 34.9 | 189 |
| s15L_qgate_B | nominal | 50 | 23/50 = 0.46 [0.33, 0.60] | 50 | 2 | 0 | 25 | 0/0 | nan | 0.0129 | 47.1 | 189 |
| s15L_qgate_nodn | nominal | 50 | 23/50 = 0.46 [0.33, 0.60] | 50 | 3 | 0 | 24 | 0/0 | nan | 0.0143 | 50.2 | 191 |
| s15L_T99 | push | 50 | 1/50 = 0.02 [0.00, 0.10] | 49 | 21 | 0 | 28 | 1/50 | 3.34 | 0.0203 | 24.6 | 191 |
| s15L_chunk | push | 50 | 0/50 = 0.00 [0.00, 0.07] | 47 | 28 | 0 | 22 | 0/50 | nan | 0.0172 | 0.0 | 82 |
| s15L_keeponly | push | 50 | 0/50 = 0.00 [0.00, 0.07] | 50 | 26 | 0 | 24 | 0/50 | nan | 0.0204 | 21.9 | 191 |
| s15L_old_qgate_A | push | 50 | 1/50 = 0.02 [0.00, 0.10] | 40 | 24 | 0 | 25 | 1/50 | 7.42 | 0.0208 | 33.8 | 191 |
| s15L_qgate_A | push | 50 | 3/50 = 0.06 [0.02, 0.16] | 48 | 22 | 0 | 25 | 2/50 | 3.95 | 0.0188 | 24.3 | 191 |
| s15L_qgate_B | push | 50 | 2/50 = 0.04 [0.01, 0.13] | 45 | 28 | 0 | 20 | 2/50 | 7.94 | 0.0187 | 28.2 | 190 |
| s15L_qgate_nodn | push | 50 | 3/50 = 0.06 [0.02, 0.16] | 50 | 24 | 0 | 23 | 3/50 | 5.16 | 0.0191 | 42.1 | 191 |

## Disturbance size (pushed episodes)

Box displacement from its position at onset: peak within 0.5 s, and residual 0.5 s / 1.0 s after onset (median [IQR], cm). Contact = first time the hands move the box (s after onset).

| method | cond | mode | pushed | peak | residual +0.5 s | residual +1.0 s | contact after onset, s |
|---|---|---|---|---|---|---|---|
| s15L_T99 | push | teleport | 50 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.42 [1.38, 1.46] |
| s15L_chunk | push | teleport | 50 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.40 [1.36, 1.44] |
| s15L_keeponly | push | teleport | 50 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.43 [1.38, 1.46] |
| s15L_old_qgate_A | push | teleport | 50 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.42 [1.40, 1.48] |
| s15L_qgate_A | push | teleport | 50 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.42 [1.38, 1.46] |
| s15L_qgate_B | push | teleport | 50 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.39 [1.34, 1.44] |
| s15L_qgate_nodn | push | teleport | 50 | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 15.00 [15.00, 15.00] | 1.43 [1.40, 1.46] |

## Paired success difference vs `s15L_keeponly` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| s15L_T99 | nominal | 50 | +0.060 [-0.100, +0.220] |
| s15L_chunk | nominal | 50 | +0.220 [+0.060, +0.380] |
| s15L_old_qgate_A | nominal | 50 | -0.220 [-0.400, -0.020] |
| s15L_qgate_A | nominal | 50 | -0.220 [-0.400, -0.040] |
| s15L_qgate_B | nominal | 50 | -0.100 [-0.300, +0.100] |
| s15L_qgate_nodn | nominal | 50 | -0.100 [-0.280, +0.080] |
| s15L_T99 | push | 50 | +0.020 [+0.000, +0.060] |
| s15L_chunk | push | 50 | +0.000 [+0.000, +0.000] |
| s15L_old_qgate_A | push | 50 | +0.020 [+0.000, +0.060] |
| s15L_qgate_A | push | 50 | +0.060 [+0.000, +0.140] |
| s15L_qgate_B | push | 50 | +0.040 [+0.000, +0.100] |
| s15L_qgate_nodn | push | 50 | +0.060 [+0.000, +0.140] |

## Plan-change signal d_n as a push detector (methods: always)

- Positives: releases whose query image is 1–25 steps after a real push onset (n=0).
- Phase-matched negatives: same window after the *virtual* onset in nominal runs (n=0).
- **AUC (phase-matched): nan**; AUC vs all nominal releases: nan
- Reference: the arm-tracking / finger / age features used in the previous design do not change before contact, so they carry no information in this window by construction.

### d_n push detection per method (phase-matched AUC, window 1–25 steps after onset)

| method | positives | negatives | AUC |
|---|---|---|---|
| s15L_keeponly | 150 | 150 | 0.503 |
| s15L_old_qgate_A | 150 | 150 | 0.437 |
| s15L_qgate_A | 150 | 150 | 0.470 |
| s15L_qgate_B | 150 | 150 | 0.503 |
| s15L_qgate_nodn | 150 | 150 | 0.489 |
| s15L_T99 | 150 | 150 | 0.538 |
