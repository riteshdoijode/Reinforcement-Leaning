# Test: box moved 15 cm, with and without recovery (presentation video)

**`box_moved_15cm_recovery.mp4`**: 31 s, 1920×1080, 30 fps, H.264 (MP4) with no sound. It plays in PowerPoint and
Google Slides.

| Time in video | What is shown |
|---|---|
| 0–4.5 s | title card: the test, and which side is which |
| 4.5–14.5 s | real time. At 0.5 s the 1 kg box jumps 15 cm sideways. **Left** (shipped GR00T): grabs the box off-centre, puts it back down, leaves without it. **Right** (with recovery): steps sideways to line up (0.5–2.9 s), stands still, GR00T takes over with a fresh plan (3.4 s) and picks the box up. |
| 14.5–21 s | 4× speed: the right robot carries the box to the bin and **delivers it at 24.3 s**; the left robot runs **out of time at 36 s** |
| 21–24 s | hold on both results |
| 24–31 s | results card (20 attempts each): shipped 0/20, with recovery 16/20 (13/20 within the normal 30 s) |

- **Top row**: close-up of the shelf. **Bottom row**: the whole room with the bin.
- The clock shows simulation time.
- Both sides use the same simulation seed (1000) and the same robot (env 0).

`box_moved_15cm_recovery_final_frame.png` is a still of both results, in case the video won't play.

**Possible slide caption:** "When the box is moved 15 cm, the shipped GR00T policy never recovers (0/20). Our recovery
step notices the move, walks the robot back in line with the box, and restarts GR00T with a fresh plan: 16/20 delivered.
Box position is read from the simulator (a real robot would need a camera tracker)."

Source clips: `~/eval/replan_recovery/video_base_videoA` and `video_rec_videoA` (seed 1000, env 0).
Made with `../../recovery/make_presentation_video.py` (re-run it to change the seed, speed-up or captions).
Full results: `../recovery/notes.md`.
