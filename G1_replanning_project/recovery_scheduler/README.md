# Recovery + trained Q-scheduler (2026-12-10)

A copy of `../recovery/` with a Q-scheduler on top. Nothing in `code/` or `recovery/` was edited.
Cluster copy: `/gpfs/scratch/rd3761/rl/recovery_scheduler/` (`out/`, `logs/`). Results and write-up:
`../results/recovery_scheduler/notes.md`.

While the robot approaches the box, the scheduler picks how often to switch to a fresh GR00T plan: every 8, 16 or 50
steps (50 = the whole plan). Once the box is lifted it always uses 50; while the recovery drives, it neither decides
nor learns. Plans are requested every 8 steps and arrive 6 steps late (GateScheduler `qgate` mode).
**Result: it did not beat NVIDIA default + recovery** (65% vs 82% delivered within 36 s, moved box); see the notes.

| File | What |
|---|---|
| `replan_gate/sched.py` | the scheduler: states, semi-Markov Q-learning, `SchedContext` (GateScheduler `decide_fn`) |
| `replan_gate/run_rec.py` | hooks: methods `qsched`, `fixsched8/16/50`; `sched.csv` decision log; `sched_n*` columns |
| `replan_gate/rec_exp.sh` | `ssmoke`, `strain <tag> <seed0>`, `seval <method> <tag> [qtable]`, `svideo <tag> <qtable>` |
| `rec_inner.sh`, `rec_hold.sh`, `rec_queue.sh` | as in `recovery/`, tmux windows `SCH_*`; queue files also take `WAIT <log glob>` and `CP <src> <dst>` lines |
| `cut_training.sh` | stops a training run after N saved batches (its queued test then starts) |
| `fake_sched_test.py` | offline check of the switching timing with a fake GR00T (needs torch) |
| `analyze_sched.py` | results tables + Fisher tests (plain Python) |
| `dump_q.py` | what each Q-table learned (needs numpy) |
| `make_sched_video.py` | the 56 s presentation video (title, two three-way examples, results and "why" cards) |
| `make_qgate_video.py` | 31 s two-column video, NVIDIA default vs "GR00T + Q_Gate" (recovery step only), copy of `recovery/make_presentation_video.py` with new labels and both nights' results |
| `rec_videos.py` | labelled clips; `--base_root/--base_name/--rec_name/--total`, scheduler captions |
| `queues/` | the queue files actually run (`*c.txt` were re-run as the `d` queues after the 03:10 fix) |

Run (cluster login node, tmux session `replan`, from this folder):

    PORT=6481 TRAIN_BATCHES=30 bash rec_hold.sh 30764670 trainA strain A 5000
    PORT=6487 CONDS=push EVAL_BATCHES=8 SEED0=1000 bash rec_hold.sh 30764677 fix8 seval fixsched8 fix8
    bash rec_queue.sh 30764670 6481 queues/q670c.txt
    /gpfs/scratch/rd3761/rl/IsaacLab-Arena/submodules/Isaac-GR00T/.venv/bin/python -I dump_q.py out/train_A/qtable.npz

Locally:

    python3 analyze_sched.py     # reads ~/eval/replan_recovery_scheduler and ~/eval/replan_recovery
    python3 rec_videos.py --root ~/eval/replan_recovery_scheduler --rec qsA_video --rec_name "Ours" \
        --base base_videoA --base_root ~/eval/replan_recovery --seed 1000 --env 2 --view cam_side --width 640 \
        --total 37.5 --out ../results/recovery_scheduler/videos
