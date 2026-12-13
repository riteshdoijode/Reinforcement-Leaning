# replan_gate: learning when to switch GR00T plans (G1, Isaac Lab Arena 0.3.1)

GR00T N1.6 is queried every `k` steps, as the professor's Real-Time Chunking argument allows. Each new plan is released `d` steps later, which simulates inference latency. At each release, a gate decides whether to **KEEP** the executing plan or **SWITCH** to the new one. Its main input is **d_n**, the disagreement between the new plan and the executing plan over the same future steps.

| File | What it does |
|---|---|
| `replan_gate/gate_scheduler.py` | Drop-in replacement for Arena's `ActionChunkScheduler`. Modes: `chunk` (shipped), `always`, `crossfade`, `threshold`, `qgate`. Pure torch. |
| `replan_gate/gated_policy.py` | Arena's `Gr00tRemoteClosedloopPolicy` with the scheduler swapped. Finds arm, hand and nav channels by joint name. |
| `replan_gate/push.py` | Pre-contact sideways force pulse on the box. Also records a "virtual" trigger in nominal runs, for phase-matched analysis. |
| `replan_gate/qlearn.py` | 72-state × 2-action tabular Q-learning, ε-greedy, discount γ^k per decision. |
| `replan_gate/run.py` | Episode runner: envs, push, rewards, Q-updates, CSV/npz logs. Episodes are paired by seed across methods. |
| `replan_gate/analyze.py` | `calibrate` (d_n scale and bins, hand range, trigger distance, latency → delay, push force) and `report` (success with Wilson CIs, paired diffs, d_n AUC, plots). |
| `scripts/*.sh` | Host setup, GR00T server, container shell, and the experiment driver (`exp.sh`, run inside the container). |
| `tests/` | Unit tests plus a fake-env end-to-end test. Run: `uv run --no-project --with pytest --with numpy --with torch --with matplotlib python -m pytest -q tests` |

## Run order (local RTX 5090)

```bash
# 0. free the GPU (other jobs were holding ~24 GB), then one-time setup (~1-2 h, mostly the Docker build)
bash code/scripts/setup_local.sh

# 1. terminal A (host): GR00T server — leave running
bash code/scripts/run_server.sh

# 2. terminal B (host): open the Arena container, then inside it:
bash code/scripts/container.sh
bash replan_gate/exp.sh smoke          # 1 env; check /eval/replan/smoke_*/episodes.csv (VIZ=kit to watch)
bash replan_gate/exp.sh pilot          # force sweep + always/chunk on nominal & push (seeds 100+)
bash replan_gate/exp.sh calibrate      # -> /eval/replan/calib.json
bash replan_gate/exp.sh train          # Q-gate, seeds 5000+ (TRAIN_BATCHES=10 -> 100 episodes with 5 envs)
bash replan_gate/exp.sh eval           # M1-M5 on held-out seeds 1000+ (EVAL_BATCHES=4 -> 20 per condition)
bash replan_gate/exp.sh report         # -> /eval/replan/report/summary.md, success.png, dn_vs_onset.png
```
`/eval` inside the container is `~/eval` on the host.

## Go/no-go checks after `pilot`
- **Force sweep.** `pilot_force/episodes.csv`, column `push_disp_m`: at least one force must move the box 2–4 cm.
- **Shipped policy, nominal.** `pilot_chunk` nominal success must be well above 0. If GR00T can't do the task at all, stop and check the setup.
- **Recovery is possible.** In `pilot_always`, some pushed episodes must still succeed. If none recover at any setting, lower the force: no gate can help.
- **Latency.** Check `fetch_ms_mean`. `calibrate` sets `delay = ceil(latency / 20 ms)` (capped at `k`).

## If time runs short (cut in this order)
1. Drop `qgate_nodn`.
2. `EVAL_BATCHES=3`.
3. Drop `crossfade`.
4. `TRAIN_BATCHES=6`.

Never drop `chunk`, `always`, `threshold`, or the d_n AUC: they carry the answer to the professor.
