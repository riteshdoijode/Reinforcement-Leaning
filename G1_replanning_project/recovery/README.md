# Box-moved recovery (2026-12-09)

A separate copy of `code/`. Nothing in `code/` or in the cluster's `IsaacLab-Arena/replan_gate` was edited.
Cluster copy: `/gpfs/scratch/rd3761/rl/recovery/`. Outputs are in `out/` and logs in `logs/` there.

What it does, in plain words. The user's idea was "the robot moves back, then decides a new path and then executes
that path":

1. **Notice.** The box has moved more than 5 cm from where it was at 0.4 s, while both wrists are still more than 36 cm from where it was (so the robot's own grasp never counts).
   The box position is read straight from the simulator; a real robot would need a camera-based box tracker.
2. **Back up**, if the robot had already walked toward the shelf. At 0.5 s it has not; the late-move test (box moved at ~1.7 s) exercises this step.
3. **Step sideways** by as much as the box moved, using the robot's own walking controller (the velocity command it
   already takes from GR00T). The arms go back to GR00T's starting posture.
4. **Stand still** for 0.5 s.
5. **Hand back** to the frozen GR00T (not retrained) with a fresh plan: the buffered action chunk is dropped and a new
   one is requested from the current camera image. From GR00T's point of view the box is where it usually is.

| File | What |
|---|---|
| `replan_gate/recovery.py` | the recovery state machine (detect, back, side, settle, hand back) |
| `replan_gate/run_rec.py` | copy of `run.py` plus `--recovery`, `--episode_s`, extra CSV/trace columns |
| `replan_gate/rec_exp.sh` | experiment commands: `smoke`, `eval`, `base`, `video`, `videobase` |
| `rec_inner.sh`, `rec_hold.sh` | copies of `hpc/replan_inner.sh` and `hpc/in_hold.sh`. They use a fixed port (6471–6479, outside the other runs' 5600–5899) checked to be free, bind this `replan_gate` over the container's, and use tmux windows `REC_*` |
| `rec_queue.sh`, `queues/` | run several experiments back to back on one GPU in one tmux window `REC_q<job>` (optionally waiting for the run already on it) |
| `analyze_rec.py` | results table from `out/*/episodes.csv` |
| `rec_videos.py` | labelled side-by-side video (no recovery vs recovery) from two `video_*` runs |
| `make_presentation_video.py` | the 31 s presentation video (title card, 2×2 grid, 4× speed-up, results card) → `../results/box_moved_15cm_recovery/` |
| `fake_rec_test*.py` | offline check of the state machine with a fake robot (no simulator) |

Run (from the cluster login node, inside tmux session `replan`):

    cd /gpfs/scratch/rd3761/rl/recovery
    PORT=6471 bash rec_hold.sh 30764677 smoke smoke
    PORT=6473 EVAL_BATCHES=4 bash rec_hold.sh 30764679 evalC eval chunk rec_chunk
    PORT=6472 EVAL_BATCHES=4 bash rec_hold.sh 30764678 base36 base chunk base36_chunk
    # videos: run them in the same 5-env batch as the evals and film every env (1-env runs behave differently)
    PORT=6471 VIDEO_ENVS=5 FILM_ENVS=0,1,2,3,4 VIDEO_BATCHES=2 bash rec_hold.sh 30764677 video video rec_videoA
    # several runs back to back on one GPU (queue file lines: "ENV=VAL ... <rec_inner.sh args>")
    bash rec_queue.sh 30764679 6473 queues/q679b.txt
    # late move (when a wrist first comes within 0.38 m, ~1.7 s): exercises the back-up step
    PORT=6473 PUSH_T=prox0.38 SMOKE_SUFFIX=_late2 bash rec_hold.sh 30764679 late smoke

Locally:

    python3 analyze_rec.py ~/eval/replan_recovery
    python3 rec_videos.py --root ~/eval/replan_recovery --base base_videoA --rec rec_videoA --seed 1000 --env 0 \
        --view cam_pick --out ../results/recovery/videos

Results and write-up: `../results/recovery/`.
