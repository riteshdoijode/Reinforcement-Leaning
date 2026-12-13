# Results

## Per method and condition

| method | cond | n | success (95% CI) | lifted | drop | fall | timeout | recovered / pushed | recovery s (median) | jerk | switches/ep | queries/ep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lasting_always | nominal | 20 | 1/20 = 0.05 [0.01, 0.24] | 20 | 1 | 0 | 18 | 0/0 | nan | 0.0228 | 174.6 | 188 |
| lasting_chunk | nominal | 20 | 19/20 = 0.95 [0.76, 0.99] | 20 | 0 | 0 | 1 | 0/0 | nan | 0.0266 | 0.0 | 40 |
| lasting_dntrig_T90 | nominal | 20 | 0/20 = 0.00 [0.00, 0.16] | 20 | 0 | 0 | 20 | 0/0 | nan | 0.0241 | 55.4 | 188 |
| lasting_dntrig_T99 | nominal | 20 | 19/20 = 0.95 [0.76, 0.99] | 20 | 1 | 0 | 0 | 0/0 | nan | 0.0259 | 28.2 | 165 |
| lasting_keeponly | nominal | 20 | 17/20 = 0.85 [0.64, 0.95] | 20 | 0 | 0 | 3 | 0/0 | nan | 0.0275 | 28.6 | 171 |
| lasting_always | push | 20 | 0/20 = 0.00 [0.00, 0.16] | 20 | 1 | 0 | 19 | 0/20 | nan | 0.0197 | 178.2 | 188 |
| lasting_chunk | push | 20 | 15/20 = 0.75 [0.53, 0.89] | 20 | 0 | 0 | 5 | 15/20 | 2.84 | 0.0235 | 0.0 | 56 |
| lasting_dntrig_T90 | push | 20 | 4/20 = 0.20 [0.08, 0.42] | 20 | 1 | 0 | 15 | 4/20 | 3.90 | 0.0223 | 43.7 | 189 |
| lasting_dntrig_T99 | push | 20 | 13/20 = 0.65 [0.43, 0.82] | 20 | 2 | 0 | 5 | 13/20 | 2.96 | 0.0231 | 27.1 | 192 |
| lasting_keeponly | push | 20 | 12/20 = 0.60 [0.39, 0.78] | 20 | 4 | 0 | 4 | 12/20 | 3.05 | 0.0224 | 25.1 | 188 |

## Disturbance size (pushed episodes)

Box displacement from its position at onset: peak within 0.5 s, and residual 0.5 s / 1.0 s after onset (median [IQR], cm). Contact = first time the hands move the box (s after onset).

| method | cond | mode | pushed | peak | residual +0.5 s | residual +1.0 s | contact after onset, s |
|---|---|---|---|---|---|---|---|
| lasting_always | push | teleport | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.06] | 1.06 [0.96, 1.52] |
| lasting_chunk | push | teleport | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 1.48 [1.46, 1.81] |
| lasting_dntrig_T90 | push | teleport | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 1.90 [1.60, 2.17] |
| lasting_dntrig_T99 | push | teleport | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 1.46 [1.42, 1.96] |
| lasting_keeponly | push | teleport | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 1.67 [1.44, 2.21] |

## Paired success difference vs `lasting_keeponly` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| lasting_always | nominal | 20 | -0.800 [-0.950, -0.600] |
| lasting_chunk | nominal | 20 | +0.100 [-0.100, +0.300] |
| lasting_dntrig_T90 | nominal | 20 | -0.850 [-1.000, -0.700] |
| lasting_dntrig_T99 | nominal | 20 | +0.100 [-0.100, +0.300] |
| lasting_always | push | 20 | -0.600 [-0.800, -0.400] |
| lasting_chunk | push | 20 | +0.150 [-0.100, +0.400] |
| lasting_dntrig_T90 | push | 20 | -0.400 [-0.700, -0.050] |
| lasting_dntrig_T99 | push | 20 | +0.050 [-0.200, +0.300] |

## Paired success difference vs `lasting_chunk` (same seed and env slot)

| method | cond | pairs | mean diff (95% bootstrap CI) |
|---|---|---|---|
| lasting_always | nominal | 20 | -0.900 [-1.000, -0.750] |
| lasting_dntrig_T90 | nominal | 20 | -0.950 [-1.000, -0.850] |
| lasting_dntrig_T99 | nominal | 20 | +0.000 [-0.150, +0.150] |
| lasting_keeponly | nominal | 20 | -0.100 [-0.300, +0.100] |
| lasting_always | push | 20 | -0.750 [-0.950, -0.550] |
| lasting_dntrig_T90 | push | 20 | -0.550 [-0.800, -0.300] |
| lasting_dntrig_T99 | push | 20 | -0.100 [-0.350, +0.150] |
| lasting_keeponly | push | 20 | -0.150 [-0.400, +0.100] |

## Plan-change signal d_n as a push detector (methods: threshold, always)

- Positives: releases whose query image is 1–25 steps after a real push onset (n=240).
- Phase-matched negatives: same window after the *virtual* onset in nominal runs (n=240).
- **AUC (phase-matched): 0.513**; AUC vs all nominal releases: 0.682
- Detection (d_n > nominal p99 = 1.590): 37/80 pushed episodes; median latency 19940 ms after onset.
- Reference: the arm-tracking / finger / age features used in the previous design do not change before contact, so they carry no information in this window by construction.

### d_n push detection per method (phase-matched AUC, window 1–25 steps after onset)

| method | positives | negatives | AUC |
|---|---|---|---|
| lasting_keeponly | 60 | 60 | 0.502 |
| lasting_dntrig_T99 | 60 | 60 | 0.512 |
| lasting_dntrig_T90 | 60 | 60 | 0.510 |
| lasting_always | 60 | 60 | 0.506 |
