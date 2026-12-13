# Box-moved recovery (2026-12-09, evening)

**The idea (the user's):** "the robot moves back, then decides a new path and then executes that path."
When the box is moved, don't try to save GR00T's current plan. Put the robot back where it would have been relative to
the box, then let GR00T start again from scratch.

**What the robot does** (code: `../../recovery/replan_gate/recovery.py`):
1. **Notices that the box moved:** the box is more than 5 cm from where it was at 0.4 s, and both hands are still more
   than 36 cm from that spot, so its own grasp never counts. **The box position is read straight from the simulator.
   A real robot would need a camera-based box tracker for this step.** The robot's own position is also read from the
   simulator; a real robot would use its odometry.
2. **Backs up**, if it has already walked toward the shelf (more than 3 cm past its start line).
3. **Steps sideways** (and corrects forward/back and heading) until it stands where it started, shifted by as much as
   the box moved. It walks with the robot's own walking controller, sending the same velocity command GR00T normally
   sends (`navigate_cmd`: forward speed, sideways speed, turn rate). The arms go back to GR00T's posture at the start.
4. **Stands still** for 0.5 s.
5. **Hands back to GR00T** (frozen, not retrained) with a **fresh plan**: the buffered chunk of actions is dropped and a
   new one is requested from the current camera image. From GR00T's point of view the box is where it usually is, as at
   the start of an episode.

**Test:** the same disturbance as the baseline table. The 1 kg box is teleported **15 cm toward −y at 0.5 s**
(`--push_mode teleport --teleport_dist 0.15 --push_direction=-y --trigger time --push_time_step 25 --box_mass 1.0`).
- Seeds 1000–1003: 20 episodes with the box moved and 20 without, the same seeds as the table.
- Shipped GR00T (`chunk` mode) underneath.
- Recovery costs about 3 s, so the time limit was raised from 30 s to 36 s. Success is reported **both within the
  standard 30 s and within 36 s**.
- The policies without recovery were re-run **tonight** with the same 36 s limit, because no-move success varies a lot
  between runs (earlier: 12/20; tonight: 16/20).

## Results

**Main table** (seeds 1000–1003, 20 episodes per cell; success within 30 s / within 36 s):

| Policy | Box not moved | Box moved 15 cm |
|---|---|---|
| Shipped GR00T, earlier table | 12/20 (30 s) | 0/20 (30 s) |
| Keep-only, earlier table | 10/20 (30 s) | 0/20 (30 s) |
| Shipped GR00T, tonight | 16/20 / 18/20 | **0/20 / 0/20** |
| **Shipped GR00T + recovery** | 15/20 / 19/20 | **13/20 / 16/20** |
| Keep-only, tonight | 13/20 / 16/20 | 0/20 / 0/20 |
| **Keep-only + recovery** | 12/20 / 15/20 | **13/20 / 16/20** |

(The 5 no-move failures of keep-only + recovery are all on seed 1002, where recovery never triggered. Keep-only on its
own got 0/5 on that seed in the earlier table and 4/5 tonight, so this is run-to-run variation, not the recovery.)

**More episodes, same setup** (box moved 15 cm at 0.5 s; within 30 s / within 36 s):

| Run | Without recovery | With recovery |
|---|---|---|
| New seeds 1004–1007 (20 episodes) | 0/20 / 0/20 | 15/20 / 16/20 |
| Video runs, seeds 1000–1001 (10 episodes, filmed) | 0/10 / 0/10 | 7/10 / 9/10 |
| First test run, seed 1000 (5 episodes) | – | 4/5 / 5/5 |
| Interrupted video run, seed 1000 (5 episodes) | – | 4/5 / 4/5 |

Across every 5-robot run with this move, shipped GR00T underneath: **with recovery, 50 of 60 episodes delivered the
box (43 within 30 s); without recovery, 0 of 50.** With keep-only underneath it is 16/20 against 0/20.

**How well it lines up** (main table, 20 moved-box episodes):
- Before recovery the box is 15.0 cm to the side of where the robot expects it.
- After recovery, the box's position in the robot's own frame differs from the start by:
  - sideways: median 1.4 cm (max 4.8 cm);
  - forward: median 1.3 cm (max 2.4 cm);
  - heading: median 0.9° (max 2.6°).
- For scale, the box's starting spot is randomised by ±2.5 cm in every episode, so GR00T has seen offsets this size.
- It takes **2.6–3.3 s** from the move to the hand-back (median 2.85 s): about 2.4 s walking and 0.5 s standing.
  No walk had to be cut short.
- After the hand-back GR00T behaves as at the start: it walks in, lifts the box (median 6.5 s into the episode,
  against 4.0 s with no move) and carries it to the bin.

**In plain words:**
1. **It works.** Moving the box 15 cm made the shipped policy fail every time: 0/20 earlier, and 0/20 again tonight
   even with the longer time limit. With the recovery step the robot finishes the task in 16/20 episodes (13/20 within
   the normal 30 s). A similar rate held on new seeds, in the filmed runs and with keep-only underneath (also 16/20).
2. **It doesn't hurt when nothing happens.** With the box left alone, recovery never triggered (0/20 false triggers
   in the final version), and success is the same as the shipped policy's within run-to-run noise.
3. **The failures are GR00T's usual ones, not bad alignment.** Of the 4 failed moved-box episodes in the main table,
   3 dropped the box while carrying it (at 13.8, 15.2 and 19.0 s) and 1 ran out of time at the bin. In those episodes
   the robot was lined up as well as in the successes (sideways error 0.4–3.1 cm). The shipped policy fails the same
   ways with the 1 kg box when nothing is moved: it drops the box, or reaches the bin and never lets go. (GR00T was
   trained on a 0.1 kg box.)
4. **It costs about 3 seconds.** That is why 3 of the 16 successes finish after the normal 30 s limit.

## Back-up step (box moved later, when the robot is already walking in)

At 0.5 s the robot has not moved yet, so the main test never needed step 2. To test it, the box was moved instead at
the first moment a wrist came within 38 cm of it. That is about 1.7 s in, after the robot had walked 1.5–5 cm
toward the shelf.

| Run | Episodes | Recovery triggered | Backed up first | Delivered (≤30 s / ≤36 s) |
|---|---|---|---|---|
| Version 1 of the hands-far check | 5 | 1 | 1 | 0 / 0 |
| Final version, first try (seed 1000) | 5 | 5 | 3 | 2/5 / 3/5 |
| Final version, seeds 1001–1002 | 10 | 10 | 8 | 5/10 / 6/10 |
| **Final version, total** | **15** | **15** | **11** | **7/15 / 9/15** |
| No recovery, seeds 1000–1002 | 15 | – | – | **0/15 / 0/15** |

- **Version 1 missed 4 of 5 late moves.** Moving the box 15 cm toward −y brings it about 3 cm *closer* to the right
  hand: the wrist distance jumped from 0.38 to 0.35 m in that one step. That is under the 36 cm "hands near the box"
  cutoff, so detection switched itself off. The fix measures the hands' distance to **where the box was**, not where
  it is now. For the main test this changes nothing: with either version, recovery triggered at 0.5 s in every
  moved-box episode, and it triggers only once per episode.
- **With the fix, the back-up step works.** The box moved at 1.6–1.8 s, when the robot was 1.5–5.0 cm past its start
  line.
  - The 11 robots more than 3 cm forward walked back to their start line first, then sideways.
  - The other 4 went straight to the sidestep.
  - Hand-back came 1.9–3.7 s after the move, lined up to within 2.9 cm sideways (median 1.5 cm).
  - 9/15 then delivered the box, against 0/15 without recovery.
  - The rate is lower than for the early move (16/20). Why was not investigated. The failures were again drops and
    time-outs at the bin, and the robot was lined up as well as in the successes.

## What did not work / caveats

- **First detection setting gave a false alarm.** With a 25 cm "hands still far away" cutoff, one no-move episode
  triggered at 4.2 s: the robot's own hands had nudged the box 5 cm into the shelf. Earlier runs showed first hand
  contact at wrist distances of 0.21–0.34 m, so the cutoff was raised to 36 cm and the evaluation restarted. Since then
  there have been no false triggers. The discarded partial run is `episodes/old_eval_rec_chunk_hc025_partial.csv`.
- **Single-robot runs behave differently.** The first videos used 1 robot per simulation, as the project's earlier
  videos did. All 3 lined up almost perfectly (sideways error ≤ 0.3 cm), picked the box up, carried it to the bin, and
  then never let go (0/3). The same seeds succeed in the 5-robot runs. So videos were re-recorded in the same 5-robot
  setup as the evaluation (`episodes/video_rec_video_1env.csv`).
- **The box is always moved the same way** (15 cm toward −y). Other distances and directions were not tested.
- **Simulator state is used for detection and for the walk** (box and robot positions). On a real G1 this needs a box
  tracker on the head camera and the robot's odometry. The walking controller itself is the real one.
- **Code fixes during the evening that do not affect the numbers above:**
  - The hands-far check now measures to the box's original spot. It gives the same result when the box moves at 0.5 s.
  - A variable-name clash crashed the keep-only runs, which use plan switching. Shipped `chunk` mode never touches
    that code path.

## Video (`videos/`)

**For the slides use `../box_moved_15cm_recovery/box_moved_15cm_recovery.mp4`** (31 s, 1080p, title card,
side by side, results card; see the README there). The clips below are the raw labelled pieces.


- **`compare_cam_pick_seed1000_env0.mp4`** (and `compare_cam_side_…`): side by side, the same seed and the same 15 cm
  move.
  - Left: shipped GR00T grabs the box off-centre, loses it back onto the shelf, walks off empty-handed and runs
    out of time.
  - Right: with recovery the robot steps sideways, GR00T takes over, picks the box up at ~6 s and **delivers it at
    24.3 s**.
  - Captions mark the move, each recovery step, and the result. `cam_pick` shows the box jump best; `cam_side` shows
    the whole walk to the bin.
- `cam_side_rec_videoA_seed1000_env0.mp4`, `cam_pick_rec_videoA_seed1000_env0.mp4`: the recovery clip alone.
- `cam_side_rec_videoA_seed1000_env3.mp4`: an honest failure. Recovery and pickup work, then GR00T stands at the bin
  holding the box until time runs out.
- The other filmed robots (9/10 delivered with recovery, 0/10 without) are raw clips in
  `~/eval/replan_recovery/video_rec_videoA/videos/` and `video_base_videoA/videos/`. Make a labelled one with
  `python3 ../../recovery/rec_videos.py --root ~/eval/replan_recovery --base base_videoA --rec rec_videoA --seed 1001 --env 2 --view cam_side --out videos`.

## Files

- `episodes/`: per-episode CSVs, one per run (columns `success_30s`, `success`, `rec_*`).
- `videos/`: labelled clips.
- Raw outputs and logs: `~/eval/replan_recovery/` (cluster: `/gpfs/scratch/rd3761/rl/recovery/out/` and `logs/`).
- Code and how to run: `../../recovery/README.md`.
- Ran on hold24 jobs 30764677/78/79 only, ports 6471–6473. Nothing in `code/` or the cluster's `replan_gate` was edited.
