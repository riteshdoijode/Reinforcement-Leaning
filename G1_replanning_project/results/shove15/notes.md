# 15 cm disturbance, run 1 (2026-12-09)

**Setup:**
- At step 25 (0.5 s, hands about 0.45 m away) the box is teleported **15 cm toward −y**. The **box is 1 kg** in every run, nominal included; the original runs used 0.1 kg.
- The Q-gates were retrained under this setup: 120 episodes each, seeds 5000/6000/7000, the same settings as the original training.
- Evals: seeds 1000–1003, 20 nominal + 20 teleported episodes per method.
- Raw data: `~/eval/replan_shove15/` (cluster: `/gpfs/scratch/rd3761/rl/eval_shove15/`).
- Report: `report/summary.md`. Per-episode CSVs: `episodes/`.

**Why a teleport and not a force:** six closed-loop force tries failed (see `PROJECT_LOG.md`, 2026-12-09).
- A force at the CoM tips the box.
- Static friction is about 2.8·m·g, so the box lurches 14–41 cm unpredictably.

| Method | Nominal | 15 cm teleport | Voluntary switches per episode (teleport) |
|---|---|---|---|
| K keep-only | 10/20 | 0/20 | 0 |
| M1 shipped | 12/20 | 0/20 | 0 |
| T99 d_n trigger | 11/20 | 0/20 | 0 |
| Q-gate A (retrained) | 10/20 | 0/20 | 7.0 |
| Q-gate B (retrained) | 13/20 | 1/20 | 10.1 |
| Q-gate no-d_n (retrained) | 6/20 | 0/20 | 0 |
| Q-gate A, original (not retrained) | 8/20 | 0/20 | 21.8 |

**In plain words:**
1. **A 15 cm move is beyond what GR00T can recover from.** Only 1 of 140 teleported episodes succeeded, whatever the gate did: half dropped the box, half timed out. The box was exactly 15.0 cm over in every episode, and the hands reached it about 1.4 s later.
2. **Retraining had nothing to learn from.** Teleported training episodes succeeded 1/60, 0/60 and 1/60 times. The retrained d_n gates learned to switch more (7–10 voluntary switches per episode), but it made no difference.
3. **d_n is still blind before contact, even at 15 cm.** AUC in the 0.5 s after the move: 0.43–0.50 for every method except the old Q-gate (0.58). So the 4 cm null result was not because the move was small.
4. **The 1 kg box alone costs success.** Nominal K is 10/20, against 16–20/20 with the 0.1 kg box. GR00T was trained on the light box.

# Run 2: longer (2026-12-09 18:58 to 2026-12-10 01:13)

**Setup:**
- Same 15 cm teleport toward −y, with the 1 kg box.
- **360 training episodes per gate** (3×), seeds 5000/6000/7000.
- **50 + 50 eval episodes per method**, seeds 1000–1009.
- Ran on the user's 10 `hold24` GPUs, which were left running as asked.
- Raw data: `~/eval/replan_shove15_long/`. Report: `report_long/summary.md`. Per-episode CSVs: `episodes_long/`.

| Method | Nominal | 15 cm teleport | Voluntary switches per episode (nominal / teleport) | d_n AUC (0.5 s after move) |
|---|---|---|---|---|
| K keep-only | 28/50 (56%) | 0/50 | 0 / 0 | 0.50 |
| M1 shipped | 39/50 (78%) | 0/50 | 0 / 0 | – |
| T99 d_n trigger | 31/50 (62%) | 1/50 | 0 / 0 | 0.54 |
| Q-gate A (retrained, 360 ep) | 17/50 (34%) | 3/50 | 0.4 / 1.1 | 0.47 |
| Q-gate B (retrained, 360 ep) | 23/50 (46%) | 2/50 | 33 / 18 | 0.50 |
| Q-gate no-d_n (retrained, 360 ep) | 23/50 (46%) | 3/50 | 21 / 25 | 0.49 |
| Q-gate A, original (not retrained) | 17/50 (34%) | 1/50 | 38 / 26 | 0.44 |

**Paired with K (same seed and env), teleport condition:**
- The retrained gates win 3, 2 and 3 episodes and lose 0. Sign test p = 0.25, 0.5, 0.25: **not significant**.
- M1 and T99 are no different from K.

**In plain words:**
1. **More training did not help.** Teleported training episodes still almost never succeed: 1/180 (A), 3/180 (B), 8/180 (no-d_n). With so few successes, the Q-tables have almost nothing to learn from. All methods together: 10/350 teleported successes.
2. **The retrained gates learned opposite habits from the same data.**
   - Gate A almost never switches.
   - Gates B and no-d_n switch 20–30 times per episode.

   Neither helps under the 15 cm move. Without the move, more switching does worse than M1: 46% against 78%.
3. **d_n is still blind:** AUC 0.44–0.54 for every method, as in run 1 and the 4 cm test.
4. **Without a move, the shipped M1 is best (78%).**
   - M1 beats K: 16 episodes better, 5 worse (p = 0.03).
   - Gate A and the old Q-gate A score below K: 34% against 56%, p = 0.035 and 0.05. Corrected for the 6 comparisons, that isn't significant.
   - Gate A rarely switches, so its gap to K is unexplained; check the qgate code path before relying on it.
5. **Conclusion:** with a 15 cm move and the 1 kg box, the limit is GR00T, not when to switch plans. Testing the gate needs a disturbance that GR00T can still recover from at least sometimes.
