## In plain words

**What we tested.** The professor's second point says the scheduler needs a signal that can "see" the scene, and suggests d_n: how much a fresh GR00T plan differs from the plan the robot is executing. Our first test found that d_n could not tell a pushed box from an unpushed one (AUC ≈ 0.5). That test had two weaknesses:
- the push was mostly short-lived, because the approaching hand pushed the box back;
- the threshold rule M4 also switched on plan age, so "switch only when d_n is high" was never tested on its own.

These follow-ups fix both.

1. **The new disturbance really lasts.** 0.5 s into the episode, while the hands are still about 0.45 m away, the box is moved ("teleported") 4 cm sideways. It stayed exactly 4.0 cm off in all 100 teleported episodes until the hands first touched it, 1.5–1.9 s later (median).
2. **It is a real problem for the robot.** The three controllers that normally work deliver the box less often after the teleport: shipped M1 goes from 19/20 to 15/20, keep-only K from 17/20 to 12/20, and T99 from 19/20 to 13/20. T90 and M2 fail almost always either way. The extra failures are mostly drops and boxes never placed.
3. **d_n still does not notice it.** Until the hands touch the box, fresh plans differ from the executing plan no more than they do in undisturbed episodes at the same moment.
   - Pooled AUC over the 0.5 s after the teleport: **0.51 (95% CI 0.47–0.56)**. 0.5 means chance.
   - It stays near 0.5 up to 1.5 s, the same as in a "placebo" window *before* the teleport.
   - d_n becomes somewhat larger only after the hands have reached the moved box (AUC 0.63 at 2–3 s). That is too late to warn the robot before contact, and part of it may simply reflect the episodes diverging after contact.
   - **Variant:** the same 4 cm move done later, when a wrist first comes within 0.40 m of the box (0.4–0.7 s before contact). The picture is the same: AUC 0.54 [0.47, 0.61] in the 0.5 s after the move, rising only after contact (0.65 at 1.0–1.5 s). In this variant M1, K and T99 deliver equally often (15–17/20).
   - **So the earlier null result was not only because the push was short-lived.**
4. **"Switch only when d_n is unusually high" does not help** (thresholds from keep-only's own nominal d_n):
   - **T99 (p99):** the trigger fires less than once per episode and never in the 0.5 s after a disturbance (0/20 episodes in both tests). It behaves like keep-only, and its success is not significantly different (lasting teleport: +0.05 [−0.20, +0.30] vs K; original push: −0.20 [−0.45, 0.00]).
   - **T90 (p90):** the trigger fires 20–30 times per episode, at moments unrelated to the disturbance. It fails like every other mid-plan switcher (0–20% success).
5. **A caveat on noise.** On the same test seeds and identical nominal settings, keep-only delivered 20/20 in the original run, 17/20 here and 16/20 in the proximity-variant run. GR00T samples its plans randomly, so differences of about 0.15 between separate runs are within noise. Under the lasting teleport, K and M1 are level: 12/20 vs 15/20, paired difference −0.15 [−0.40, +0.10].

**What this means for the professor's second point.** He is right that the old scheduler's inputs cannot see a pre-contact disturbance, and that a scene signal is needed. But plan disagreement d_n, as implemented here, does not carry that information for this GR00T checkpoint. While the hands are still approaching, a 4 cm box shift does not change GR00T's next ~0.3 s of planned actions measurably more than its normal plan-to-plan sampling noise does. A scene signal for this task probably has to be more direct. Two options to try:
- compare plans over a longer horizon, or compare their predicted hand targets;
- use the box position seen by the camera.

# Follow-up results: lasting disturbance and pure d_n trigger (2026-12-08)

Held-out test seeds 1000–1003, 5 envs per batch, 20 episodes per condition and method, paired by seed (same initial states and disturbance directions). Success = box delivered to the bin; 95% Wilson CIs. Δ = paired success difference under the disturbance (95% bootstrap CI). Voluntary switch = adopting a new plan mid-plan; forced = at plan end (keep-only behaviour).

Thresholds from keep-only's own nominal d_n: T90 = p90 = 0.7685, T99 = p99 = 2.8981 (calib scale/channels).

## Test 1: lasting disturbance (box teleported 4 cm sideways at 0.5 s, hands still ~0.35 m away)

### Success

| Method | Nominal | Teleport | Δ vs K (teleport) | Δ vs M1 (teleport) | Voluntary switches/ep (nom / dist) | Forced/ep |
|---|---|---|---|---|---|---|
| M1 shipped | 19/20 = 0.95 [0.76, 0.99] | 15/20 = 0.75 [0.53, 0.89] | +0.15 [-0.10, +0.40] | – | – | – |
| K keep-only | 17/20 = 0.85 [0.64, 0.95] | 12/20 = 0.60 [0.39, 0.78] | – | -0.15 [-0.40, +0.10] | 0.0 / 0.0 | 26.9 |
| T99 keep-only + d_n > p99 | 19/20 = 0.95 [0.76, 0.99] | 13/20 = 0.65 [0.43, 0.82] | +0.05 [-0.20, +0.30] | -0.10 [-0.35, +0.15] | 0.8 / 0.2 | 27.1 |
| T90 keep-only + d_n > p90 | 0/20 = 0.00 [0.00, 0.16] | 4/20 = 0.20 [0.08, 0.42] | -0.40 [-0.70, -0.05] | -0.55 [-0.80, -0.30] | 28.0 / 16.6 | 27.2 |
| M2 always-switch | 1/20 = 0.05 [0.01, 0.24] | 0/20 = 0.00 [0.00, 0.16] | -0.60 [-0.80, -0.40] | -0.75 [-0.95, -0.55] | 174.6 / 178.2 | 0.0 |

### Does the displacement last? (from the box position at onset)

| Method | pushed | peak, cm | residual +0.5 s, cm | residual +1.0 s, cm | hands touch the box, s after onset |
|---|---|---|---|---|---|
| M1 shipped | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 1.48 [1.46, 1.81] |
| K keep-only | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 1.67 [1.44, 2.21] |
| T99 keep-only + d_n > p99 | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 1.46 [1.42, 1.96] |
| T90 keep-only + d_n > p90 | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 1.90 [1.60, 2.17] |
| M2 always-switch | 20 | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.00] | 4.00 [4.00, 4.06] | 1.06 [0.96, 1.52] |

### Does d_n react? (pushed vs phase-matched nominal: same time trigger, box not moved)

**Pooled over all controllers that log plans: AUC 0.51 (95% CI [0.47, 0.56], cluster bootstrap over 80 teleported / 80 nominal episodes), queries 1–25 steps after onset. Placebo (queries 0–25 steps before onset): 0.56 [0.47, 0.65].** AUC 0.5 = no better than chance.

Queries happen every 8 steps, so 1–25 steps after onset = the 3 queries at +7, +15, +23 steps; under keep-only these compare the fresh plan against the plan computed before the disturbance.

| Method | AUC 1–25 steps (pos/neg) | AUC 1–50 steps (pos/neg) | Placebo AUC, queries 0–25 steps *before* onset | AUC per query time after onset (steps: AUC) | Episodes with a mid-plan switch 1–25 steps after onset (dist / nominal) |
|---|---|---|---|---|---|
| K keep-only | 0.50 (60/60) | 0.49 (120/120) | 0.56 (20/20) | +7: 0.46, +15: 0.51, +23: 0.53, +31: 0.46, +39: 0.49, +47: 0.39 | – |
| T99 keep-only + d_n > p99 | 0.51 (60/60) | 0.47 (120/120) | 0.46 (20/20) | +7: 0.48, +15: 0.62, +23: 0.40, +31: 0.40, +39: 0.42, +47: 0.39 | 0/20 / 0/20 |
| T90 keep-only + d_n > p90 | 0.51 (60/60) | 0.51 (120/120) | 0.66 (20/20) | +7: 0.53, +15: 0.47, +23: 0.49, +31: 0.52, +39: 0.55, +47: 0.46 | 2/20 / 1/20 |
| M2 always-switch | 0.51 (60/60) | 0.52 (120/120) | 0.59 (20/20) | +7: 0.35, +15: 0.70, +23: 0.47, +31: 0.45, +39: 0.47, +47: 0.66 | – |

**Pooled AUC by time window** (all controllers that log plans; first hand contact is a median 1.5–1.9 s after the teleport):

| Query time after onset | AUC [95% CI] |
|---|---|
| -500 to 0 ms (placebo: before onset) | 0.56 [0.48, 0.65] (80/80 episodes) |
| 20 to 500 ms | 0.51 [0.47, 0.55] (80/80 episodes) |
| 520 to 1000 ms | 0.48 [0.42, 0.54] (80/80 episodes) |
| 1020 to 1500 ms | 0.53 [0.48, 0.58] (80/80 episodes) |
| 1520 to 2000 ms | 0.58 [0.51, 0.65] (80/80 episodes) |
| 2020 to 3000 ms | 0.63 [0.56, 0.69] (79/80 episodes) |

## Test 1 variant: the same 4 cm teleport, triggered when a wrist comes within 0.40 m of the box

### Success

| Method | Nominal | Teleport | Δ vs K (teleport) | Δ vs M1 (teleport) | Voluntary switches/ep (nom / dist) | Forced/ep |
|---|---|---|---|---|---|---|
| M1 shipped | 18/20 = 0.90 [0.70, 0.97] | 15/20 = 0.75 [0.53, 0.89] | -0.05 [-0.25, +0.15] | – | – | – |
| K keep-only | 16/20 = 0.80 [0.58, 0.92] | 16/20 = 0.80 [0.58, 0.92] | – | +0.05 [-0.15, +0.25] | 0.0 / 0.0 | 27.6 |
| T99 keep-only + d_n > p99 | 15/20 = 0.75 [0.53, 0.89] | 17/20 = 0.85 [0.64, 0.95] | +0.05 [-0.20, +0.30] | +0.10 [-0.10, +0.35] | 0.7 / 0.3 | 29.4 |

### Does the displacement last?

| Method | pushed | peak, cm | residual +0.5 s, cm | residual +1.0 s, cm | hands touch the box, s after onset |
|---|---|---|---|---|---|
| M1 shipped | 20 | 4.00 [4.00, 4.27] | 4.00 [4.00, 4.17] | 4.04 [4.00, 4.72] | 0.71 [0.32, 1.30] |
| K keep-only | 20 | 4.14 [4.00, 4.76] | 4.00 [4.00, 4.32] | 4.00 [3.79, 4.11] | 0.37 [0.29, 0.71] |
| T99 keep-only + d_n > p99 | 20 | 4.04 [4.00, 5.50] | 4.00 [4.00, 4.44] | 4.06 [4.00, 4.52] | 0.49 [0.28, 1.02] |

### Does d_n react? (phase-matched: same proximity trigger, box not moved)

**Pooled: AUC 0.54 (95% CI [0.47, 0.61], 40 / 40 episodes).**

| Method | AUC 1–25 steps (pos/neg) | AUC 1–50 steps (pos/neg) | Placebo AUC, queries 0–25 steps *before* onset | AUC per query time after onset (steps: AUC) | Episodes with a mid-plan switch 1–25 steps after onset (dist / nominal) |
|---|---|---|---|---|---|
| K keep-only | 0.55 (62/61) | 0.53 (124/124) | 0.43 (18/19) | – (onsets vary) | – |
| T99 keep-only + d_n > p99 | 0.53 (61/64) | 0.55 (125/126) | 0.66 (19/16) | – (onsets vary) | 0/20 / 0/20 |

**Pooled AUC by time window:**

| Query time after onset | AUC [95% CI] |
|---|---|
| -500 to 0 ms (placebo: before onset) | 0.53 [0.39, 0.66] (37/35 episodes) |
| 20 to 500 ms | 0.54 [0.46, 0.61] (40/40 episodes) |
| 520 to 1000 ms | 0.53 [0.44, 0.63] (40/40 episodes) |
| 1020 to 1500 ms | 0.65 [0.55, 0.76] (40/40 episodes) |
| 1520 to 2000 ms | 0.61 [0.51, 0.70] (40/40 episodes) |
| 2020 to 3000 ms | 0.57 [0.50, 0.63] (40/40 episodes) |

## Test 2: pure d_n trigger under the original push (1.0 m/s sideways, wrist within 0.34 m)

### Success

| Method | Nominal | Push | Δ vs K (push) | Δ vs M1 (push) | Voluntary switches/ep (nom / dist) | Forced/ep |
|---|---|---|---|---|---|---|
| M1 shipped | 19/20 = 0.95 [0.76, 0.99] | 14/20 = 0.70 [0.48, 0.85] | -0.25 [-0.45, -0.10] | – | – | – |
| K keep-only | 20/20 = 1.00 [0.84, 1.00] | 19/20 = 0.95 [0.76, 0.99] | – | +0.25 [+0.10, +0.45] | 0.0 / 0.0 | 28.0 |
| T99 keep-only + d_n > p99 | 17/20 = 0.85 [0.64, 0.95] | 15/20 = 0.75 [0.53, 0.89] | -0.20 [-0.45, +0.00] | +0.05 [-0.15, +0.25] | 0.7 / 0.3 | 28.9 |
| T90 keep-only + d_n > p90 | 3/20 = 0.15 [0.05, 0.36] | 2/20 = 0.10 [0.03, 0.30] | -0.85 [-1.00, -0.70] | -0.60 [-0.85, -0.35] | 32.1 / 22.1 | 25.8 |
| M4 old threshold (d_n > p99 or age > 24) | 1/20 = 0.05 [0.01, 0.24] | 0/20 = 0.00 [0.00, 0.16] | -0.95 [-1.00, -0.85] | -0.70 [-0.90, -0.50] | 62.1 / 63.9 | 0.0 |

### d_n reaction

**Pooled: AUC 0.51 (95% CI [0.44, 0.57], 80 / 80 episodes).**

| Method | AUC 1–25 steps (pos/neg) | AUC 1–50 steps (pos/neg) | Placebo AUC, queries 0–25 steps *before* onset | AUC per query time after onset (steps: AUC) | Episodes with a mid-plan switch 1–25 steps after onset (dist / nominal) |
|---|---|---|---|---|---|
| K keep-only | 0.45 (63/62) | 0.51 (123/126) | 0.61 (17/18) | – (onsets vary) | – |
| T99 keep-only + d_n > p99 | 0.59 (62/61) | 0.52 (126/123) | 0.55 (18/19) | – (onsets vary) | 0/20 / 0/20 |
| T90 keep-only + d_n > p90 | 0.46 (63/65) | 0.51 (124/127) | 0.53 (17/15) | – (onsets vary) | 6/20 / 9/20 |
| M4 old threshold (d_n > p99 or age > 24) | 0.54 (67/64) | 0.57 (130/125) | 0.44 (13/16) | – (onsets vary) | – |

Full reports (per-condition outcome breakdown, every paired comparison, recovery times): `report_lasting/summary.md`, `report_lastprox/summary.md`, `report_push/summary.md`.
