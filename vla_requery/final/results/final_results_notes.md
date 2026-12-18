# final_results.txt part 1 (Dec 16 14:43 UTC) — key numbers (pushed-cond, paired 180 eps)
| setting | d | G_pred (90% CI) | bound | oracle obs paired | randtrig paired |
|---|---|---|---|---|---|
| d0_td3 | 0 | +1.7 [0,7.8] | 2.2 | -1.1 ±2.9 | - |
| d0_td4 | 0 | +0.0 [0,4.2] | 0.0 | +1.1 ±2.9 | - |
| d0_td5 | 0 | +0.0 [0,3.9] | 0.0 | +1.1 ±3.4 | - |
| d4_td4 | 4 | +4.0 [0,9.1] | 5.0 | -1.7 ±3.3 | - |
| d4_td5 | 4 | +3.9 [0,8.5]* | 5.5 | +3.9 ±3.3 | -1.1 ±3.2 |
| d4_td5b | 4 | +0.4 [0,4.2]* | 0.6 | +1.7 ±2.7 | +1.7 ±3.0 |
| d4_td6 | 4 | +3.6 [0,7.5] | 5.8 | +5.0 ±3.5 | - |
*fit included partial h5/h8 (12-16 eps); earlier h24-only pred for d4_td5 was +3.5 [0,8.5]. Re-run with h24-only fit for a-priori consistency.
Model params: d4_td5 S_ok .211 rho .603 pi .911; d4_td5b S_ok .133 rho .930; d4_td6 S_ok .159 rho .533 pi .972 F(4)=.13 F(8)=.56; d4_td4 S_ok .296 rho .575 pi .639.

# Full table (oracle tau=0 vs h24, paired, pushed-cond) — Dec 16 14:44 UTC
| setting | G_pred [90% CI] | bound | obs paired ±90% |
|---|---|---|---|
| d0_td3 | +1.7 [0,7.8] | 2.2 | -1.1 ±2.9 |
| d0_td4 | 0.0 [0,4.2] | 0.0 | +1.1 ±2.9 |
| d0_td5 | 0.0 [0,3.9] | 0.0 | +1.1 ±3.4 |
| d4_td4 | +4.0 [0,9.1] | 5.0 | -1.7 ±3.3 |
| d4_td5 | +3.9 [0,8.5] | 5.5 | +3.9 ±3.3 (rand -1.1 ±3.2) |
| d4_td5b | +0.4 [0,4.2] | 0.6 | +1.7 ±2.7 (rand +1.7 ±3.0) |
| d4_td6 | +3.6 [0,7.5] | 5.8 | +5.0 ±3.5 |
| d8_td5 | +3.5 [0,10.2] | 4.0 | -1.1 ±1.8 |
| d8_td6 | +1.2 [0,9.2] | 1.4 | -2.2 ±2.2 |
| spatial_d4_td5 | nan (S_ok=0: 51/55 late) | - | +1.1 ±3.4 |
| goal_d4_td5 | 0.0 [0,1.0] | 0.0 | +4.4 ±4.3 (36/180 no push: no movable object) |
| 8cm full256 (n60) | +0.3 [0,1.7] | 0.6 | -1.7 ±6.2 |
| strong full256 (n90) | +8.6 [5,12.6] (fit h8/h24/h45) | 10.1 | 0.0 ±2.6  -> rerun --fit_base |
corr(pred, obs) ~ 0. Pred>=3: mean pred 4.7, mean obs 1.2 (2/5 hit: d4_td5, d4_td6). Pred<3: mean obs 0.5.

# Sensors d4_td5 (paired gain, q/ep) ; base 11.4 q/ep 13.3%
oracle_t0 +3.9 (11.5q) | fa02 +4.4 (14.0) | m50 +1.7 (11.5) | t4 +1.1 | t8 +1.1 | t16 +7.2±3.7 (11.6, odd) | rand -1.1
pt_s05 +4.4 (12.1) | pt_s10 +1.1 (14.8) | pt_s15 +7.2 (23.0) | lidar_s003 +5.0 (17.0) | lidar_s010 +11.7 (23.3)
div_thr010 +12.7 (48.3) | div_thr022 +16.7 (34.6) | h8 +20±24 (33.4, n15 partial) | h5 +25±22 (50.8, n12 partial)
d4_td5b: oracle +1.7, t8 +1.1, rand +1.7, pt_s10 +8.3 (14.6q), lidar_s003 +7.8 (17.4q), div010 +18.3, div022 +16.7
