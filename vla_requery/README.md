# When should a VLA re-query? Latency-realistic RTC vs fixed-h evaluation on LIBERO

Code for the ROB-GY 6323 (Optimal Control / RL) final project, Project 13.
All final results come from SmolVLA on LIBERO (MuJoCo) under a latency-realistic loop:
the simulator keeps running while the policy is computing (inference delay d steps).

## Layout
```
final/                 final experiments (used for the final report)
  rtc_eval.py          main evaluation loop: sync / async / RTC, fixed h, push perturbations,
                       plan-divergence scheduler (--adapt_thr), Q-learning scheduler (--q_mode),
                       oracle re-query (--oracle_tau), random re-query control (--rand_trigger),
                       miss / false-alarm signals, noisy object tracker (--pt_*), planar LiDAR (--lidar_*)
  fix_oracle.py        patch for the oracle tau=0 bug (already applied to the files here; kept as a record)
  slurm/               Slurm jobs that produced each result set (see table below)
  analysis/            log -> numbers (CPU); run_final_analysis.sh = order used for the report numbers
  figures/             figure scripts (some have numbers hard-coded from the analysis output)
  tools/               status checks and resubmission helpers for the NYU HPC burst cluster
  results/             short result summaries (markdown)
earlier/               earlier stages (midterm presentation)
  libero_sweep_pi05/   pi0.5 synchronous h sweep
  qlearn_pi05/         tabular Q-learning h-scheduler on pi0.5
docs/                  ISSUES_LOG.md (problems hit and how they were fixed), CODE_GUIDE_ko.md (file guide, Korean)
```

## Environment
- LeRobot commit `56d1c5b1829bb3f06e719f1bd80441bb117de77d`, Python 3.12 via `uv`,
  `pip install -e ".[libero,pi,smolvla]"`, `MUJOCO_GL=egl`
- Model `lerobot/smolvla_libero`, revision `a24f1f380461b665158d52acd140152c79e8b36d`;
  always pass `--policy.compile_model=false`
- Camera 256x256 (`--res 256`, the checkpoint's training resolution; LeRobot's default 360 lowers success)
- GPU: NYU HPC Burst, A100-SXM4-40GB. Paths in the scripts (`/scratch/<netid>/...`, Slurm account)
  are from that cluster; edit them for another machine.

## Which job made which result
| Slurm script | Experiment |
|---|---|
| `run.sbatch full256` | 12 baselines (sync h50/h8, async h8, RTC h8, RTC s=d; measured / fixed 200 ms / zero delay) + adaptive RTC (idx 12, 13) |
| `res256.sbatch` | 256 px resolution check (zero delay, no push, h=1/10/50) |
| `hsweep.sbatch` | async fixed-h sweep h=5/12/16/32/45 (d=4) |
| `rtcw.sbatch` | RTC guidance weight |
| `q.sbatch`, `qwatch.*` | Q-learning scheduler on RTC, lambda sweep |
| `strong.sbatch` | strong push (4-8 cm) |
| `pilot.sbatch` | search for settings where timing matters (trigger distance x delay) |
| `verify.sbatch` | paired h24 base vs oracle tau=0, 180 episodes per setting |
| `sensor.sbatch` | information-quality sweep (oracle tau, misses, false alarms, random, tracker, LiDAR) |
| `divsched.sbatch` | plan-divergence scheduler on the positive settings |
| `hctl.sbatch` | query-matched fixed-h controls (h5, h8) |
| `oracle.sbatch` | 8 cm push oracle sweep (tau=0 results there are from the buggy version, superseded) |
| `check_baseline.sbatch`, `check_init.sbatch` | diagnostics (stock lerobot-eval vs our loop) |

Results are written to `$SCRATCH/rtc_eval/<root>/<suite>/<method>/eval_log.jsonl` (one JSON line per episode).
