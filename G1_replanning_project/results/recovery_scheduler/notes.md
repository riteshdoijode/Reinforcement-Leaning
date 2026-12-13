# Recovery + trained Q-scheduler on the moved 1 kg box (2026-12-10, overnight)

**Status: DONE (all runs finished 04:06 cluster time). Every number here comes from a real simulator run.**

## Bottom line (plain words)
1. **The recovery step is what beats NVIDIA's default.** With the box moved 15 cm, NVIDIA's default GR00T delivered
   **0 of 40** boxes. With our recovery step in front of the same frozen GR00T, it delivered **66 of 80 (82%) within
   36 s**, or 57 of 80 (71%) within the standard 30 s. That is over two nights, 40 episodes each: 32/40 last night and
   34/40 tonight.
2. **The trained scheduler on top does not help. It makes things somewhat worse.** Six independently trained
   schedulers, each tested on the same 40 moved-box episodes, delivered **155 of 240 (65%) within 36 s** and 121 of
   240 (50%) within 30 s. Against default + recovery that is 65% vs 82% (Fisher exact p = 0.003). Not one of the six
   beat default + recovery: the best got 29/40.
3. **The training itself learned nothing useful.** With the same plan timing, simply never switching early ("whole
   plan", fixed period 50) got 30/40. The trained schedulers did no better (65% vs 75%, p = 0.21), and neither did
   fixed 16 (29/40) or fixed 8 (27/40).
4. **What to present:** "NVIDIA default vs NVIDIA default + our recovery" as the benchmark (0/40 → 66/80). The trained
   scheduler is an idea we tested that did not help, with the reasons below. That is an honest and useful finding.

See the [recovery and scheduler report](G1_recovery_scheduler_report.pdf) for the full results.

## Main table
Box moved 15 cm at 0.5 s (1 kg box). Held-out test seeds 1000–1007, 5 robots per seed. Success within the standard 30 s
/ within 36 s (the recovery costs about 3 s).

| System | Box moved 15 cm | Box not moved |
|---|---|---|
| NVIDIA default (shipped GR00T) | **0/40 (0%) / 0/40 (0%)** | 16/20 / 18/20 |
| NVIDIA default + recovery, both nights | **57/80 (71%) / 66/80 (82%)** | 15/20 / 19/20 |
| … last night | 28/40 / 32/40 | (as above) |
| … re-run tonight | 29/40 / 34/40 | not run |
| **Ours: recovery + trained scheduler** (6 schedulers × 40, pooled) | **121/240 (50%) / 155/240 (65%)** | 67/120 (56%) / 91/120 (76%) |

The NVIDIA default row and last night's default + recovery row are from `results/recovery/`: the same code, seeds and
time limit. Box-not-moved tests use seeds 1000–1003 (20 episodes per system, 20 per trained scheduler).

**Each trained scheduler, and fixed switching periods** (all with recovery; moved box, 40 episodes; within 30 s / 36 s):

| Scheduler | Moved: 30 s / 36 s | Moved: failures | Not moved: 30 s / 36 s | Training episodes |
|---|---|---|---|---|
| Trained A | 13/40 / 19/40 | drop 4, time-out 17 | 8/20 / 11/20 | 120 |
| Trained B | 24/40 / 27/40 | drop 8, time-out 5 | 12/20 / 18/20 | 120 |
| Trained C | 20/40 / 27/40 | drop 5, time-out 8 | 10/20 / 14/20 | 120 |
| Trained D | 20/40 / 24/40 | drop 4, time-out 12 | 11/20 / 14/20 | 120 |
| Trained E | 22/40 / 29/40 | drop 5, time-out 6 | 11/20 / 16/20 | 100 |
| Trained F | 22/40 / 29/40 | drop 3, time-out 8 | 15/20 / 18/20 | 100 |
| Fixed: whole plan (period 50) | 19/40 / 30/40 | drop 3, time-out 7 | 8/20 / 9/20 | – |
| Fixed: every 16 steps | 18/40 / 29/40 | drop 3, time-out 8 | not run | – |
| Fixed: every 8 steps | 12/40 / 27/40 | drop 2, time-out 11 | not run | – |
| *NVIDIA default + recovery, both nights* | *57/80 / 66/80* | *drop 4, time-out 10* | *15/20 / 19/20* | – |

Early checks (Q-tables after 40–50 training episodes, same 40 test episodes): A 20/40 / 23/40, B 16/40 / 30/40,
C 20/40 / 28/40.

## What the switching period (8 / 16 / 50) changes
"Period" = how many steps of each GR00T plan the robot uses before it switches to a fresh one. It applies only while
the robot approaches the box; after the lift all of these use whole plans. All runs use the recovery and the same
plan timing (each new plan arrives 6 steps late). Box moved 15 cm, test seeds 1000–1007, 40 episodes each.

**1. Fixed periods, no training: the clean comparison**

| Switch to a new plan… | Delivered within 30 s | within 36 s | Failures | Never lifted the box | Lift, after hand-back (median) | Delivery time (median) | Carry to bin (median) | Decisions before the lift (median) |
|---|---|---|---|---|---|---|---|---|
| only when the plan runs out (50) | 19/40 | 30/40 | drop 3, time-out 7 | 0 | 3.4 s | 27.7 s | 21.1 s | 6 |
| every 16 steps | 18/40 | 29/40 | drop 3, time-out 8 | 2 | 3.8 s | 28.8 s | 19.9 s | 15 |
| every 8 steps | 12/40 | 27/40 | drop 2, time-out 11 | 5 | 3.2 s | 31.0 s | 23.9 s | 24 |
| *reference: NVIDIA default + recovery (whole plans, no plan delay; 80 episodes)* | *57/80* | *66/80* | *drop 4, time-out 10* | *1* | *3.0 s* | *25.4 s* | *19.4 s* | – |

- **Switching more often never helped.** Going from 50 to 16 to 8, deliveries within 30 s fell from 19 to 18 to 12 of
  40, and within 36 s from 30 to 29 to 27.
  - The differences within 36 s are small, and none is statistically clear: 8 vs 50 gives Fisher p = 0.17 (30 s) and
    p = 0.62 (36 s); 16 vs 50 gives p = 1.0 for both.
- **Every 8 steps is the risky setting.** 5 of its 40 robots never lifted the box at all, all on seed 1003: they froze
  in front of the box, switching plans about 205 times each. It was also the slowest, with a median delivery of 31.0 s
  against 27.7 s for whole plans.
- **Every 16 steps behaved almost exactly like whole plans.**
- **The plan delay matters more than the period.** Using whole plans with no delay (NVIDIA's timing) is the fastest,
  with a median delivery of 25.4 s. Within 30 s it delivered 57/80 against 19/40 for whole plans with the delay
  (p = 0.016).
- Box-not-moved runs were done only for period 50 (9/20 within 36 s); 8 and 16 were not run. Testing them would need
  new GPU holds.

**2. What the trained schedulers' own choices show (all 240 of their test episodes)**

The trained schedulers mix the three periods, so their episodes can be grouped by what they chose after the hand-back:

| Episodes where the scheduler mostly chose… | Episodes | Delivered within 30 s | within 36 s | Never lifted |
|---|---|---|---|---|
| whole plans (50) | 177 | 100 (56%) | 122 (69%) | 7 |
| every 16 steps | 53 | 16 (30%) | 27 (51%) | 1 |
| every 8 steps | 10 | 5 (50%) | 6 (60%) | 2 |

| Episodes where "every 8 steps" was chosen… | Episodes | Delivered within 30 s | within 36 s | Never lifted |
|---|---|---|---|---|
| never | 156 | 86 (55%) | 110 (71%) | 1 |
| in under 30% of decisions | 54 | 24 (44%) | 29 (54%) | 5 |
| in 30% or more of decisions | 30 | 11 (37%) | 16 (53%) | 4 |

| Scheduler | Its mix of 8 / 16 / 50 after the hand-back | Delivered within 30 s | within 36 s | Never lifted |
|---|---|---|---|---|
| F | 3% / 10% / 87% | 22/40 | 29/40 | 2 |
| B | 10% / 7% / 84% | 24/40 | 27/40 | 0 |
| D | 13% / 32% / 55% | 20/40 | 24/40 | 4 |
| E | 17% / 41% / 42% | 22/40 | 29/40 | 0 |
| A | 24% / 38% / 38% | 13/40 | 19/40 | 3 |
| C | 25% / 36% / 39% | 20/40 | 27/40 | 1 |

- **Episodes that stuck to whole plans went best** (71% delivered within 36 s when 8 was never chosen, against 53%
  when it was chosen in 30% or more of decisions; p = 0.09).
- These groups show association, not cause. The schedulers chose short periods more often when the approach was
  dragging on (more than 3 s after the hand-back), which is already a bad sign. The fixed-period runs above are the
  fair comparison, and they point the same way: shorter periods never helped.

## Why the scheduler doesn't help
- **It has very little time to act.** The robot lifts the box a median **3.3 s** after the recovery hands back to
  GR00T. That is the only window where the scheduler chooses: a median of 7 decisions per episode (5–13 for 80% of
  episodes).
- **The failures happen where it isn't allowed to act.** 13 of the 14 failures of default + recovery came *after* the
  box was lifted: dropped while carrying, or out of time at the bin. After the lift the scheduler always uses whole plans,
  as specified, because constant switching during the carry stops delivery.
- **Its plan timing is more realistic, and that costs time.** In this simulator NVIDIA's default *pauses the world*
  while GR00T computes a plan, so it never pays the ~120 ms. A real robot cannot pause the world. Our scheduler's
  setting doesn't pause: every new plan arrives 6 steps (120 ms) late. Even when it never switches early (fixed 50),
  carrying the box to the bin takes a median **21.1 s vs 19.4 s**. That is why its within-30 s numbers are lower.
  With the box not moved, this timing often ends with the robot **at the bin but never letting go**. 9 of fixed-50's
  11 failures there were time-outs after carrying the box all the way to the bin (about 1.8 m); in 6 of them the box
  was still held up. Last night's keep-only + recovery, with the same timing, failed the same way (5 of 5).
- **Switching too often can freeze the robot.** With a switch every 8 steps, all 5 robots on test seed 1003 stood still
  after the recovery for the whole 36 s and never touched the box again (about 205 plan switches each). Scheduler A
  learned to pick "every 8 steps" for 47% of its decisions late in the approach (more than 3 s after the hand-back).
  It had the most time-outs (17/40) and the worst score (19/40). Across all six trained schedulers, 10 of the 85
  moved-box failures never lifted the box at all. Default + recovery had 1 such failure in 80.
- **The training signal is weak.** The six schedulers learned six different rules (their mix of 8 / 16 / 50 after
  the hand-back is in the table above). The one that switched most often late in the approach (A) did worst; the rest
  are within noise of each other (24–29/40). With ~100–120 training episodes, success varies far more from one
  episode to the next than any effect of the choice.

## What to keep in mind (limitations)
- **The recovery reads the box and robot positions straight from the simulator. A real robot would need a
  camera-based box tracker** (and its own odometry). "The box is lifted", which switches the scheduler to whole
  plans, is also read from the simulator.
- GR00T is never retrained. The scheduler only decides when to switch to a fresh GR00T plan.
- Training used only the 15 cm move at 0.5 s toward −y, the case NVIDIA default fails. It was tested on the same kind
  of move with different seeds, so this is not a test of other disturbances.
- 40 episodes per system gives about ±12 percentage points of uncertainty. That is why we pooled six schedulers
  (240 episodes) and re-ran the baseline.
- Training was cut at 24 batches (A–D) or 20 batches (E, F, slower node) to finish in time. The early checks after
  only 40–50 episodes were no different, so longer training is unlikely to change the conclusion.
- A possible next step, not tested: use the scheduler only before the lift, then go back to NVIDIA's normal plan
  timing for the carry and the release. Tuning it on these test seeds tonight would have made the numbers
  untrustworthy, so it was left for later.

## Videos
**Presentation video: `box_moved_three_way.mp4`** (56 s, 1920×1080), made with
`recovery_scheduler/make_sched_video.py`. Still frame for a slide: `box_moved_three_way_example1_end.png`.
1. Title card.
2. Example 1: seed 1000, robot 2. NVIDIA default drops the box at 6.0 s; default + recovery delivers at 22.8 s; ours
   delivers at 22.9 s.
3. Example 2: seed 1000, robot 0. Default + recovery delivers at 24.3 s; NVIDIA default and ours run out of time.
4. Results card, with the test numbers above.
5. "Why the scheduler didn't help" card.

Each example has three columns (one per system), with a close-up on top and the whole room below. It runs in real time
for 8 s, then 4× faster. Captions show the box move, the recovery steps and the scheduler's choices.

**Two-column video, `box_moved_default_vs_qgate.mp4`** (31 s), made with `recovery_scheduler/make_qgate_video.py`
(the user's naming). It shows NVIDIA default GR00T vs "GR00T + Q_Gate" on seed 1000, robot 0: last night's footage,
where the recovery delivers at 24.3 s and NVIDIA default runs out of time. This footage contains no learned gate. The
results card gives 0/40 vs
66/80 (82%), with 57/80 within 30 s, and 0/20 false alarms with the box not moved. At the user's request the line
"recovery step only · learned gate not trained yet" is no longer shown over the footage. It stays on the title card,
and the results card's small print says the Q_Gate shown is its hand-coded recovery step. Still frame:
`box_moved_default_vs_qgate_final_frame.png`.

Single clips in `videos/`:
Side view, seed 1000, the same robot (env) in every clip, real time, with labels, a clock and captions showing the
recovery steps and the scheduler's current choice:
- `compare3_cam_side_seed1000_env2.mp4`: **NVIDIA default | default + recovery | ours**. NVIDIA default drops the box
  (6.0 s); both of ours deliver (22.8 s and 22.9 s).
- `compare3_cam_side_seed1000_env0.mp4`: the same three, robot 0. NVIDIA default and ours run out of time; default +
  recovery delivers (24.3 s).
- `compare_cam_side_seed1000_env{2,0}.mp4`: two-way, NVIDIA default vs ours only.
- Scheduler A was chosen for filming before any results were in, and it turned out to be the weakest of the six. Its
  filmed batches delivered 3/5 (seed 1000) and 2/5 (seed 1001); default + recovery's filmed batches last night got
  4/5 and 5/5. Raw clips: `~/eval/replan_recovery_scheduler/video_qsA_video*/videos/`.
- For the presentation, the strongest clip is `compare3_..._env2.mp4`, or last night's
  `results/recovery/videos/compare_*` (NVIDIA default vs recovery).

## What was asked
Train our scheduler only on the case where NVIDIA's default GR00T fails: the 1 kg box is moved 15 cm while the robot
approaches it. Our system has a recovery step in front, and is compared with NVIDIA's default model.

## Our system, in plain words
1. **Recovery step** (built and tested last night, `results/recovery/`). It notices that the box moved, walks the robot
   so it lines up with the box again, then hands control back to GR00T with a fresh plan. GR00T itself is frozen.
2. **Trained Q-scheduler on top.** GR00T makes a 50-step plan (1 s); a new plan takes about 6 control steps
   (~120 ms) to compute. While the robot approaches the box, the scheduler decides how often to switch to a fresh plan:
   **every 8, 16 or 50 steps**. 50 means "use the whole plan" (in practice about 40 steps, because the first 6 steps of
   each plan have already passed by the time it arrives).
   - **Once the box is lifted it always uses 50.**
   - **While the recovery is driving, it neither decides nor learns.** The decision that was open when the box moved
     is thrown away, not learned from.
   - Periods of 1 and 4 steps were left out, because GR00T needs about 6 steps to compute a plan.
   - It sees only robot-side signals: how much the new plan differs from the running one (d_n), how fast GR00T is
     telling the robot to walk, and how long GR00T has been in control since the start or the hand-back. It never
     sees the box.

## How it was trained and tested
- **Training:** moved-box episodes only. The 1 kg box is teleported 15 cm toward −y at 0.5 s
  (`--push_mode teleport --teleport_dist 0.15 --push_direction=-y --trigger time --push_time_step 25 --box_mass 1.0`).
  Tabular semi-Markov Q-learning as in `qlearn.py`: 36 states × 3 periods, α = 0.1, γ = 0.9995 per step.
  - 6 independent runs, A–F, one GPU each, 5 robots per batch.
  - Training seeds 5000+, 6000+, … 10000+, never used in testing.
  - Exploration ε goes from 0.3 to 0.05 over the first 100 episodes.
  - Unvisited states default to 50.
- **Reward** (as in `run_rec.py`): +10 delivered, +2 when the box is lifted, −2 time-out, −3 dropped, −10 fall, −0.001
  per step, a small smoothness cost, and −0.05 per switch the scheduler chooses. The Q-gate used −0.3; it was lowered
  so that the cost of switching does not decide the answer on its own.
- **Testing:** the final Q-tables, used greedily (no exploration, no learning). Held-out seeds 1000–1007 with the box
  moved (40 episodes) and 1000–1003 with it not moved (20 episodes). 36 s time limit; success within 30 s is reported
  too.
- **Statistics:** two-sided Fisher exact tests on delivered/not delivered.
- Code: `recovery_scheduler/`, a copy of `recovery/`; nothing in `code/` or `recovery/` was edited.
  - New: `replan_gate/sched.py` (scheduler), `fake_sched_test.py` (offline timing check), `analyze_sched.py`
    (tables), `dump_q.py` (what each scheduler learned), `cut_training.sh`.
  - Changed: `run_rec.py` (hooks), `rec_exp.sh` (`ssmoke`, `strain`, `seval`, `svideo`), `rec_queue.sh` (`WAIT` / `CP`
    lines), `rec_videos.py` (3 labels, scheduler captions).
  - Cluster copy: `/gpfs/scratch/rd3761/rl/recovery_scheduler/`.

Reproduce the tables: `cd recovery_scheduler && python3 analyze_sched.py` (reads `~/eval/replan_recovery_scheduler`
and `~/eval/replan_recovery`).

## Progress log (cluster time)
- **01:17** Started: 6 training runs (A–F, 30-batch plan, one GPU each). On the other 3 GPUs: a real-simulator smoke
  test, then the fixed-period comparisons on the test seeds (recovery + switch every 8 / every 16 / only at the end of the
  plan before the lift, always 50 after). The other session's last 15 cm evaluation was still on GPU 30764671, so that
  GPU was left alone.
- **01:26** Smoke test passed: 1 training batch, 5 moved-box episodes. No scheduler decisions while the recovery was
  driving or after the lift, and 4/5 delivered (a training batch with exploration, not a test result). Offline check of
  the switching timing (`recovery_scheduler/fake_sched_test.py`): fixed 8 and 16 switch exactly every 8 and 16 steps
  before the lift.
- Training speed: 4–8 min per 5-robot batch (slower where two runs share a node), so 30 batches take about 2.5–3.5 h.
- Queued in tmux (`SCH_q*b` windows), so they run without anyone watching: each GPU tests its scheduler on seeds
  1000–1007 as soon as its training finishes. Box-not-moved tests and a 5-robot video follow. An early check of
  schedulers A, B and C after about half their training runs at ~02:00.
- **01:30** GPU 30764671 became free (the other session's chain finished at 01:13). It re-runs **NVIDIA default +
  recovery on the same test seeds tonight**, to show how much the baseline itself varies between nights. Then it films
  a second video example.
- **01:48** Training cut-off set to **24 batches = 120 training episodes per scheduler**, the size of the earlier
  trainings. That is 4 batches at the final ε after ε stops decreasing. The full 30 would have kept the slowest run
  (E, 7 min per batch on a shared node) busy until ~04:50. The watcher `recovery_scheduler/cut_training.sh` (tmux
  `SCH_cut`) stops each training process right after its 24th Q-table save; that run's test then starts.
- **02:30** Runs E and F share a node and run at 7–8 min per batch, so they would not have finished testing before
  ~05:30. **E and F are stopped at 20 batches (100 episodes)**, the point where ε reaches 0.05. A–D keep 24.
  Fixed-16 finished: 18/40 / 29/40. Early checks so far (half-trained tables, only 1–2 test batches): A 1/5, C 6/10
  within 36 s. Too few episodes to mean anything yet.
- **03:00–03:08** Training C, D and A stopped at 24 batches as planned; B finished its 24th batch at ~03:10.
- **03:10 Bug (mine), fixed 03:12.** The queued tests of the final Q-tables failed at start-up and ran nothing. Their
  Q-table path (`train_A/qtable.npz`) contains a `/`, which the queue script and `rec_inner.sh` used in log-file
  names. Both scripts now replace `/` in file names, and the tests were re-queued at 03:12 (tmux `SCH_q67*d`). Cost:
  about 5 minutes. No results were affected; the early-check tests had no `/` in their names and ran normally.
- **Early checks finished** (Q-table snapshots after ~8–10 training batches, i.e. 40–50 episodes; moved box, seeds
  1000–1007; within 30 s / 36 s): A 20/40 / 23/40, B 16/40 / 30/40, C 20/40 / 28/40. None better than fixed-50
  (19/40 / 30/40).
- **NVIDIA default + recovery re-run tonight: 29/40 / 34/40** (last night 28/40 / 32/40). The baseline is stable.
- **What the schedulers learned (120 training episodes each).** Share of approach-phase visits whose best period was
  8 / 16 / 50:
  - A: 12% / 53% / 35%;
  - B: 10% / 6% / 84%;
  - C: 16% / 43% / 41%;
  - D: 6% / 32% / 62%.

  The runs do not agree with each other, a sign that the reward signal for this choice is weak compared with the
  episode-to-episode noise.
- **03:17 / 03:36** F and E stopped at 20 batches (100 episodes).
- **04:06 All tests finished.** Cluster outputs: `/gpfs/scratch/rd3761/rl/recovery_scheduler/out/`; local mirror
  (CSVs, Q-tables, traces, side-view clips, cluster logs): `~/eval/replan_recovery_scheduler/`.
