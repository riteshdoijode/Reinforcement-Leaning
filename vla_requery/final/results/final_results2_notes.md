# FINAL (Dec 16 16:05 UTC) — tc_rho --fit_base everywhere (model from h24 base only), oracle tau=0 vs h24, paired, pushed-cond
| setting | d | n | G_pred [90% CI] | bound | oracle obs (paired ±90%) | randtrig obs |
|---|---|---|---|---|---|---|
| d0_td3 | 0 | 180 | +1.7 [0,7.8] | 2.2 | -1.1 ±2.9 | |
| d0_td4 | 0 | 180 | 0.0 [0,4.2] | 0.0 | +1.1 ±2.9 | |
| d0_td5 | 0 | 180 | 0.0 [0,3.9] | 0.0 | +1.1 ±3.4 | |
| d4_td4 | 4 | 180 | +4.0 [0,9.1] | 5.0 | -1.7 ±3.3 | |
| d4_td5 (init 25-42) | 4 | 180 | +3.5 [0,8.5] | 5.0 | +3.9 ±3.3 | -1.1 ±3.2 |
| d4_td5b (43-60) | 4 | 180 | 0.0 [0,3.2] | 0.0 | +1.7 ±2.7 | +1.7 ±3.0 |
| d4_td5c (0-24) | 4 | 250 | +3.3 [0,7.5] | 4.5 | +1.6 ±3.2 | +3.6 ±3.1 |
| d4_td5 pooled a+b+c | 4 | 610 | +2.4 (n-weighted) | | +2.3 ±~1.8 | +1.7 ±~1.8 |
| d4_td6 | 4 | 180 | +3.6 [0,7.5] | 5.8 | +5.0 ±3.5 | |
| d8_td5 | 8 | 180 | +3.5 [0,10.2] | 4.0 | -1.1 ±1.8 | |
| d8_td6 | 8 | 180 | +1.2 [0,9.2] | 1.4 | -2.2 ±2.2 | |
| spatial_d4_td5 | 4 | 180 | undefined (S_ok from 4 on-time eps = 0) | | +1.1 ±3.4 | |
| goal_d4_td5 | 4 | 180 | 0.0 [0,1.0] | 0.0 | +4.4 ±4.3 (36 eps no push) | |
| 8cm full256 | 4 | 60 | ~0 (no late eps in base; all-fit +0.3) | | -1.7 ±6.2 | -1.7 ±6.2 |
| strong full256 | 4 | 90 | +6.3 [1.6,11.9] (S_ok from 6 on-time eps) | 7.2 | 0.0 ±2.6 | 0.0 ±5.2 |
Pred>=3 group (6): mean pred 4.0, mean obs 1.3. Pred<2 group (7): mean obs 0.5. corr ~0. Obs <= bound except goal (borderline, push bug).

# Query-matched frontier (paired gain vs h24, q/ep)
d4_td5:  h24 0 (11.4) | h8 +10.6±6.1 (32.0) | h5 +11.7±5.7 (51.0) | div022 +16.7±6.3 (34.6) | div010 +11.1±5.6 (48.6)
         lidar_s003 +5.0 (17.0) | lidar_s010 +11.7 (23.3) | pt_s15 +7.2 (23.0) | pt_s10 +1.1 (14.8) | pt_s05 +4.4 (12.1)
         oracle +3.9 (11.5) | fa02 +4.4 (14.0) | m50 +1.7 | t4 +1.1 | t8 +1.1 | t16 +7.2±3.7 (unexplained) | rand -1.1
d4_td5b: h24 0 (11.6) | h8 +16.1±5.8 (31.5) | h5 +17.8±5.8 (50.2) | div022 +16.7 (35.6) | div010 +19.4 (47.9)
         lidar_s003 +7.8 (17.4) | pt_s10 +8.3 (14.6) | oracle +1.7 | t8 +1.1 | rand +1.7
Divergence scheduler = fixed-h at matched queries (div010 vs h5: -0.6/+1.6; div022 vs h8: +6.1/+0.6). Frequency (h24->h8) +11..16 pp >> info-timed (<= ~4 pp).
