# Results: figures and videos for the report and presentation

All runs use held-out **test seeds**. Every figure exists as a PNG (300 dpi, for slides) and a PDF (vector, for the LaTeX report).

## Figures (`figures/`)

| File | Use it to show | Data |
|---|---|---|
| `fig1_success` | **Main result.** Delivery success of all 8 controllers, no push vs push, with 95% CIs | 20 test episodes per bar |
| `fig2b_episode_timeline_seed1001` | **How each controller behaves over a whole episode.** Box height: lift → carry → drop into the bin. Always-switch lifts and carries the box but never releases it. Tick marks are plan switches (grey = at plan end, red = mid-plan). | Same rollouts as the seed-1001 videos |
| `fig2a_push_reaction_seed1001` | **Zoom on the push.** The box's sideways shift from 0.5 s before to 3 s after the push, with plan switches. The push is short-lived: the box bounces back within about 0.25 s. | Same rollouts as the seed-1001 videos |
| `fig3_switching_vs_success` | **Why switching hurts.** Success drops from 86% to 0% as mid-plan switches per episode increase. | All 360 training episodes |
| `fig4_training_curves` | **RL training.** Success and voluntary switches per 10 episodes for P1, P2 and P3, against the keep-only and shipped test-seed results. | Training logs |
| `fig5_dn_around_push` | **The professor's d_n signal.** Pushed vs unpushed episodes at the same task phase; the curves overlap (AUC 0.51). | All gated evaluations |
| `fig6_qtables` | **What the learner learned.** Q(SWITCH) − Q(KEEP) per state. P3, without d_n, only ever sees 6 phase × age states, so it can only learn a fixed "phase schedule". | Final Q-tables |
| `fig2a/2b_*_seed1000` | The same plots from the first filming run. They match `videos/compare_headcam_seed1000.mp4`. | Run 1 |
| `fig7_dn_lasting_push` | **Follow-up: d_n around a lasting disturbance.** The box is moved 4 cm sideways at 0.5 s and stays there. d_n is the same as without the disturbance until the hands reach the box (AUC 0.51 in the 0.5 s after); it differs only weakly after contact. | Follow-up runs `eval_lasting_*` (see `followup/`) |

## Follow-up experiments (`followup/`, 2026-12-08)
- `followup/summary.md`: plain-language summary, then the tables for both follow-ups.
  - **Test 1:** a lasting 4 cm box displacement, triggered at 0.5 s and, as a variant, at a wrist distance of 0.40 m.
  - **Test 2:** a pure d_n trigger (keep-only plus a mid-plan switch only when d_n > the p90 / p99 of keep-only's own nominal d_n).
  - Each test gets success with CIs, paired differences vs K and M1, d_n AUC per method and per time window, residual displacement, and switches per episode.
- `followup/report_*/summary.md`: the full `analyze report` output for each test.
- `followup/episodes/*.csv`: per-episode results of every follow-up run.

## Videos (`videos/`, H.264 MP4, 50 fps)
Every tile shows:
- the controller's name and a clock;
- a red **PUSH** banner at the push;
- a flash at every plan switch (grey "new plan (current plan finished)", red "MID-PLAN SWITCH");
- the result at the end (**DELIVERED at … s** / **FAILED**).

All clips are padded to the same length.

| File | What it shows |
|---|---|
| **`compare_cam_side_seed1001.mp4`** (1920×1080) | **Best overview for slides.** Shelf → walk → bin for shipped, keep-only, the P1 learned gate and always-switch, side by side. At the end three robots have put the box in the blue bin; always-switch is still holding it. |
| `compare_cam_pick_seed1001.mp4` (1920×1080) | Close-up of the reach, push and grasp from Arena's default viewing angle |
| `compare_headcam_seed1001.mp4` (1280×960) | What GR00T sees: the robot's head camera |
| `cam_side_*`, `cam_pick_*`, `headcam_*` `_seed1001.mp4` | The individual labelled clips, if you want one controller per slide |
| `*_seed1000.mp4` | Head-camera clips from the first filming run (always-switch fails there too) |

The `.ass` files are the subtitle overlays used to burn in the labels; they aren't needed for viewing.

## Regenerating
```bash
cd code
uv run --no-project --with numpy --with matplotlib python -m replan_gate.figures --results ../results --eval ~/eval/replan --videos ~/eval/replan --seed 1001
uv run --no-project --with numpy --with matplotlib python -m replan_gate.figures --results ../results --eval ~/eval/replan --only fig7
uv run --no-project --with numpy --with matplotlib python -m replan_gate.followup --eval ~/eval/replan --out ../results/followup
python3 -m replan_gate.make_videos --root ~/eval/replan --out ../results/videos --seed 1001 --view cam_side   # or cam_pick / headcam
```
The raw recordings come from `bash replan_gate/exp.sh video <chunk|keeponly|always|qgate qgate_A>` on the cluster. Each run records 1 env and 3 pushed test seeds, and saves a per-step `trace.csv`, head-camera MP4s, and `cam_pick` / `cam_side` MP4s.
