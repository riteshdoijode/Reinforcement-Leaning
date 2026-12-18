# Baseline: SmolVLA LIBERO-Object, 256px (correct) vs 360px (earlier runs)
90 episodes per method (10 tasks x init 25-27 x {none, mild, moderate} push). Success % (queries/episode).
Delay: zero = 0; fixed d=4 (200 ms, edge-GPU assumption); measured = real A100 latency (sync/async ~370 ms -> d~8, RTC ~510 ms -> d~11).

| method | delay | 360px all | 256px all | 256 none | 256 mild | 256 moderate |
|---|---|---|---|---|---|---|
| sync h=50 | zero | 48.9 (4.5) | 51.1 (4.5) | 56.7 | 66.7 | 30.0 |
| sync h=8 | zero | 82.2 (21.3) | 81.1 (21.5) | 96.7 | 90.0 | 56.7 |
| sync h=50 | d=4 | 48.9 (4.5) | 55.6 (4.3) | 56.7 | 73.3 | 36.7 |
| sync h=8 | d=4 | 71.1 (19.4) | 66.7 (19.8) | 76.7 | 73.3 | 50.0 |
| async h=8 | d=4 | n/a | 80.0 (21.1) | 93.3 | 86.7 | 60.0 |
| RTC s=8 | d=4 | 63.3 (23.9) | 61.1 (24.0) | 70.0 | 73.3 | 40.0 |
| RTC s=d | d=4 | 65.6 (37.6) | 63.3 (37.6) | 73.3 | 76.7 | 40.0 |
| sync h=50 | measured | 50.0 (4.0) | 55.6 (3.9) | 56.7 | 73.3 | 36.7 |
| sync h=8 | measured | 45.6 (17.2) | 46.7 (17.2) | 53.3 | 50.0 | 36.7 |
| async h=8 | measured | 65.6 (21.5) | 62.2 (22.0) | 66.7 | 73.3 | 46.7 |
| RTC s=8 | measured | 40.0 (19.2) | 37.8 (19.5) | 40.0 | 43.3 | 30.0 |
| RTC s=d | measured | 42.2 (19.4) | 42.2 (20.3) | 43.3 | 50.0 | 33.3 |

SE for n=90 ~5 pp; for n=30 per condition ~9 pp.
All 256px logs verified "res": 256 (Dec 15 23:18 UTC). Source: $SCRATCH/rtc_eval/full256/summary.csv, full/summary.csv.

## RTC guidance weight (max_guidance_weight w; LeRobot default 10, must be >0) — 256px, RTC s=8
| setting | w | n | all | none | mild | moderate | q/ep | jump | div |
|---|---|---|---|---|---|---|---|---|---|
| d=4, none only | 0.01 | 30 | – | 96.7 | – | – | 18.0 | 0.119 | 0.280 |
| d=4, none only | 1 | 30 | – | 86.7 | – | – | 20.1 | 0.112 | 0.257 |
| d=4, none only | 3 | 30 | – | 86.7 | – | – | 19.5 | 0.092 | 0.146 |
| d=4 | 3 | 90 | 73.3 | 86.7 | 80.0 | 53.3 | 22.5 | 0.093 | 0.181 |
| d=4 | 10 | 90 | 61.1 | 70.0 | 73.3 | 40.0 | 24.0 | 0.077 | 0.076 |
| d=4 async h=8 (ref) | – | 90 | 80.0 | 93.3 | 86.7 | 60.0 | 21.1 | 0.143 | 0.385 |
| measured | 3 | 90 | 43.3 | 50.0 | 50.0 | 30.0 | 18.2 | 0.141 | 0.359 |
| measured | 10 | 90 | 37.8 | 40.0 | 43.3 | 30.0 | 19.5 | 0.098 | 0.136 |
| measured async h=8 (ref) | – | 90 | 62.2 | 66.7 | 73.3 | 46.7 | 22.0 | 0.233 | 0.604 |

- w=0.01 ≈ async (96.7 vs 93.3) -> RTC implementation OK; the loss comes from guidance strength.
- Larger w: smoother (jump↓), new plan sticks to old one (div↓), success↓. Tuned w=3 still below async (−6.7 pp at d=4, −18.9 pp measured; measured RTC also has d≈11 vs 8 from ~540 ms/query).
