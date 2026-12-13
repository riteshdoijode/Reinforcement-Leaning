"""(Copy of recovery/make_presentation_video.py, 2026-12-10: labels for the user's naming, NVIDIA default vs
GR00T + Q_Gate, where the footage shows the Q_Gate's recovery step only; results from both nights.)
Presentation video for the box-moved-15-cm recovery test (needs ffmpeg with libass).

  python3 make_presentation_video.py --root ~/eval/replan_recovery --seed 1000 --env 0 \
      --out ../results/box_moved_15cm_recovery/box_moved_15cm_recovery.mp4

Layout (1920x1080, 30 fps):
  title card -> 2x2 grid (columns: no recovery | with recovery; rows: close-up of the shelf | whole room), real time
  until --fast_from seconds, then --speed x faster with a badge, then a hold on both results -> results card.
Captions come from the per-step traces and episode CSVs of the two filmed runs (same seed, same env).
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import tempfile

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FPS_IN = 50
W, H = 1920, 1080

# Test results, box moved 15 cm, held-out seeds 1000-1007 (results/recovery_scheduler/notes.md): NVIDIA default 0/40;
# recovery 66/80 within 36 s and 57/80 within 30 s (last night 32/40 + re-run 34/40); box not moved: 0/20 triggers.
RESULTS = {"base": "0/40", "rec": "66/80 (82%)", "rec30": "57/80 (71%)", "false": "0/20"}
LEFT, RIGHT = "NVIDIA default GR00T", "GR00T + Q_Gate"
RIGHT_SUB = "recovery step only · learned gate not trained yet"


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def ts(sec):
    sec = max(0.0, sec)
    return f"{int(sec // 3600):d}:{int(sec % 3600 // 60):02d}:{sec % 60:05.2f}"


def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise SystemExit(f"ffmpeg failed: {' '.join(cmd[:8])} ...")


def duration(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", p],
                         capture_output=True, text=True).stdout
    return float(out.strip())


ASS_HEAD = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Head,DejaVu Sans,44,&H00FFFFFF,&H00FFFFFF,&H00000000,&H50000000,1,0,0,0,100,100,0,0,3,10,0,8,0,0,0,1
Style: Banner,DejaVu Sans,58,&H00FFFFFF,&H00FFFFFF,&H002A2ADC,&H002A2ADC,1,0,0,0,100,100,0,0,3,14,0,8,0,0,0,1
Style: Sub,DejaVu Sans,28,&H00D0D0D0,&H00FFFFFF,&H00000000,&H50000000,0,0,0,0,100,100,0,0,3,8,0,8,0,0,0,1
Style: Step,DejaVu Sans,36,&H0000D7FF,&H00FFFFFF,&H00000000,&H40000000,1,0,0,0,100,100,0,0,3,10,0,2,0,0,0,1
Style: Note,DejaVu Sans,34,&H00FFFFFF,&H00FFFFFF,&H00000000,&H40000000,0,0,0,0,100,100,0,0,3,10,0,2,0,0,0,1
Style: Good,DejaVu Sans,60,&H00FFFFFF,&H00FFFFFF,&H0023A00A,&H0023A00A,1,0,0,0,100,100,0,0,3,18,0,5,0,0,0,1
Style: Bad,DejaVu Sans,60,&H00FFFFFF,&H00FFFFFF,&H002A2ADC,&H002A2ADC,1,0,0,0,100,100,0,0,3,18,0,5,0,0,0,1
Style: CardTitle,DejaVu Sans,68,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: Card,DejaVu Sans,42,&H00E6E6E6,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: CardSmall,DejaVu Sans,30,&H00A0A0A0,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ev(style, a, b, text, x, y, an, layer=0):
    return f"Dialogue: {layer},{ts(a)},{ts(b)},{style},,0,0,0,,{{\\an{an}\\pos({x},{y})}}{text}"


def phase_runs(trace, t_end):
    runs, cur, t0 = [], None, 0
    for r in trace:
        t = int(r["t"])
        if t > t_end:
            break
        ph = r.get("rec_phase", "idle")
        if ph != cur:
            if cur is not None:
                runs.append((cur, t0 / FPS_IN, t / FPS_IN))
            cur, t0 = ph, t
    if cur is not None:
        runs.append((cur, t0 / FPS_IN, t_end / FPS_IN))
    return runs


def lift_spans(trace, t_end, dz=0.02):
    """(start_s, end_s) spans where the box is more than dz above its resting height (first 0.6 s = reference)."""
    z0 = float(trace[min(30, len(trace) - 1)]["box_z"])
    spans, start = [], None
    for r in trace:
        t = int(r["t"])
        if t > t_end:
            break
        up = float(r["box_z"]) - z0 > dz
        if up and start is None:
            start = t
        elif not up and start is not None:
            spans.append((start / FPS_IN, t / FPS_IN))
            start = None
    if start is not None:
        spans.append((start / FPS_IN, t_end / FPS_IN))
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--base", default="base_videoA")
    ap.add_argument("--rec", default="rec_videoA")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--env", type=int, default=0)
    ap.add_argument("--fast_from", type=float, default=10.0, help="s of sim time after which the video runs faster")
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    clips, eps, trs = {}, {}, {}
    for key, tag in (("base", a.base), ("rec", a.rec)):
        d = os.path.join(a.root, f"video_{tag}")
        ep = [e for e in read_csv(os.path.join(d, "episodes.csv")) if int(e["seed"]) == a.seed and int(e["env"]) == a.env][0]
        sfx = "" if a.env == 0 else f"_env{a.env}"
        for v in ("cam_pick", "cam_side"):
            clips[(key, v)] = os.path.join(d, "videos", f"{ep['method']}_{v}_push_seed{a.seed}{sfx}.mp4")
            assert os.path.exists(clips[(key, v)]), clips[(key, v)]
        eps[key] = ep
        trs[key] = [r for r in read_csv(os.path.join(d, "trace.csv")) if int(r["seed"]) == a.seed and int(r["env"]) == a.env]
    assert eps["base"]["outcome"] != "success" and eps["rec"]["outcome"] == "success", "pick a seed/env where only recovery succeeds"
    t_end = {k: int(eps[k]["t_end"]) / FPS_IN for k in eps}
    onset = int(eps["rec"]["onset"]) / FPS_IN
    D = max(duration(p) for p in clips.values())
    D = max(D, max(t_end.values()) + 0.5)

    tmp = tempfile.mkdtemp(prefix="presvid_")
    print("work dir", tmp)

    # ---------------- overlay captions for the grid (sim time) ----------------
    L, R = W // 4, 3 * W // 4
    e = []
    e.append(ev("Head", 0, D, LEFT, L, 12, 8))
    e.append(ev("Head", 0, D, RIGHT, R, 12, 8))
    for x in (L, R):
        e.append(ev("Banner", onset, onset + 1.8, "BOX MOVED 15 cm", x, 90, 8, 2))

    # right column: recovery steps from the trace, then what GR00T does next
    names = {"back": "backing away from the shelf", "side": "stepping sideways to line up with the box",
             "settle": "standing still"}
    hand_back = None
    for ph, s, t in phase_runs(trs["rec"], int(eps["rec"]["t_end"])):
        if ph in names:
            e.append(ev("Step", s, t, f"Q_Gate recovery: {names[ph]}", R, H - 14, 2, 1))
        elif ph == "done" and hand_back is None:
            hand_back = s
    rec_lifts = [sp for sp in lift_spans(trs["rec"], int(eps["rec"]["t_end"])) if sp[0] >= (hand_back or 0)]
    if hand_back is not None:
        first_lift = rec_lifts[0][0] if rec_lifts else hand_back + 2.0
        e.append(ev("Step", hand_back, first_lift, "GR00T takes over with a fresh plan", R, H - 14, 2, 1))
        if rec_lifts:
            e.append(ev("Step", first_lift, t_end["rec"], "GR00T picks up the box and carries it to the bin", R, H - 14, 2, 1))
    e.append(ev("Good", t_end["rec"], D + 60, f"DELIVERED at {t_end['rec']:.1f} s", R, H // 2, 5, 3))

    # left column: what the shipped policy does with the moved box
    base_lifts = lift_spans(trs["base"], int(eps["base"]["t_end"]))
    if base_lifts:
        s0, s1 = base_lifts[0]
        e.append(ev("Note", s0, s1, "grabs the box off-centre…", L, H - 14, 2, 1))
        e.append(ev("Note", s1, s1 + 4.0, "…puts it back down", L, H - 14, 2, 1))
        e.append(ev("Note", s1 + 4.0, t_end["base"], "leaves without the box", L, H - 14, 2, 1))
    why = {"timeout": "out of time", "drop": "box dropped"}.get(eps["base"]["outcome"], eps["base"]["outcome"])
    e.append(ev("Bad", t_end["base"], D + 60, f"FAILED ({why})", L, H // 2, 5, 3))
    grid_ass = os.path.join(tmp, "grid.ass")
    with open(grid_ass, "w") as f:
        f.write(ASS_HEAD + "\n".join(e) + "\n")

    # ---------------- 1) real-time 2x2 grid with captions and clock ----------------
    grid = os.path.join(tmp, "grid_rt.mp4")
    order = [("base", "cam_pick"), ("rec", "cam_pick"), ("base", "cam_side"), ("rec", "cam_side")]
    inputs, fc = [], []
    for i, k in enumerate(order):
        inputs += ["-i", clips[k]]
        pad = max(0.0, D - duration(clips[k])) + 0.1
        fc.append(f"[{i}:v]scale=960:540,setsar=1,fps={FPS_IN},tpad=stop_mode=clone:stop_duration={pad:.2f}[t{i}]")
    tmax = round(max(t_end.values()), 1)  # the clock stops when the last episode ends (frames after it are a held still)
    clock = (f"drawtext=fontfile={FONT_B}:fontsize=34:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10:"
             f"x=(w-tw)/2:y=14:text='t = %{{eif\\:min(t\\,{tmax:.2f})\\:d}}."
             f"%{{eif\\:mod(min(t\\,{tmax:.2f})*10\\,10)\\:d}} s'")
    fc.append("[t0][t1][t2][t3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,"
              "drawbox=x=957:y=0:w=6:h=ih:color=white@0.95:t=fill,drawbox=x=0:y=537:w=iw:h=6:color=white@0.95:t=fill,"
              f"ass={grid_ass},{clock}[v]")
    run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(fc), "-map", "[v]", "-t", f"{D:.2f}",
         "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", grid])

    # ---------------- 2) speed-up after fast_from, hold the end ----------------
    T1 = a.fast_from
    fast_len = (min(D, max(t_end.values()) + 0.1) - T1) / a.speed
    badge = (f"drawtext=fontfile={FONT_B}:fontsize=40:fontcolor=white:box=1:boxcolor=0x1E6FD9@0.9:boxborderw=12:"
             f"x=(w-tw)/2:y=72:text='{a.speed:g}× speed':enable='lt(t\\,{fast_len:.2f})'")
    main = os.path.join(tmp, "main.mp4")
    fc2 = (f"[0:v]split[a][b];[a]trim=0:{T1},setpts=PTS-STARTPTS,fps=30[s1];"
           f"[b]trim={T1}:{min(D, max(t_end.values()) + 0.1):.2f},setpts=(PTS-STARTPTS)/{a.speed},fps=30,"
           f"tpad=stop_mode=clone:stop_duration={a.hold},{badge}[s2];[s1][s2]concat=n=2:v=1:a=0[v]")
    run(["ffmpeg", "-y", "-i", grid, "-filter_complex", fc2, "-map", "[v]", "-c:v", "libx264", "-preset", "medium",
         "-crf", "18", "-pix_fmt", "yuv420p", main])

    # ---------------- 3) title and results cards ----------------
    def card(name, dur, lines):
        ass = os.path.join(tmp, f"{name}.ass")
        with open(ass, "w") as f:
            f.write(ASS_HEAD + "\n".join(ev(st, 0, dur, txt, W // 2, y, 5) for st, txt, y in lines) + "\n")
        out = os.path.join(tmp, f"{name}.mp4")
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=0x10151c:s={W}x{H}:r=30:d={dur}", "-vf",
             f"ass={ass},fade=t=in:st=0:d=0.4,fade=t=out:st={dur - 0.4}:d=0.4", "-c:v", "libx264", "-crf", "18",
             "-pix_fmt", "yuv420p", out])
        return out

    title = card("title", 4.5, [
        ("CardTitle", "When the box is moved", 330),
        ("Card", "Test: the 1 kg box is moved 15 cm sideways, 0.5 s into the task", 470),
        ("Card", f"Left: {LEFT}        Right: {RIGHT}", 560),
        ("Card", "Same simulation, same random seed", 640),
        ("CardSmall", f"Q_Gate shown here: {RIGHT_SUB}", 760),
        ("CardSmall", "Unitree G1 + GR00T in Isaac Lab Arena (simulation)", 820),
    ])
    end = card("results", 7.0, [
        ("CardTitle", "Box moved 15 cm: test results", 240),
        ("Card", f"{LEFT}:  {RESULTS['base']} delivered", 380),
        ("Card", f"{RIGHT}:  {RESULTS['rec']} delivered  ({RESULTS['rec30']} within the normal 30 s limit)", 460),
        ("Card", f"Box not moved: the recovery never triggered ({RESULTS['false']} false alarms)", 540),
        ("Card", "Q_Gate recovery (≈3 s): notice the move → back up / step sideways to line up", 680),
        ("Card", "→ GR00T starts again with a fresh plan (not retrained)", 740),
        ("CardSmall", f"Q_Gate here = its hand-coded recovery step; the learned gate is trained next.", 860),
        ("CardSmall", "The box position is read from the simulator; a real robot would need a camera-based box tracker.", 910),
    ])

    # ---------------- 4) concatenate ----------------
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run(["ffmpeg", "-y", "-i", title, "-i", main, "-i", end, "-filter_complex",
         "[0:v]setsar=1[a];[1:v]setsar=1[b];[2:v]setsar=1[c];[a][b][c]concat=n=3:v=1:a=0[v]", "-map", "[v]",
         "-r", "30", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
         "-profile:v", "high", "-level", "4.1", "-movflags", "+faststart", a.out])
    # still frame (both results visible) for the slide, in case video playback fails
    poster = os.path.splitext(a.out)[0] + "_final_frame.png"
    t_poster = 4.5 + duration(main) - a.hold / 2
    run(["ffmpeg", "-y", "-ss", f"{t_poster:.2f}", "-i", a.out, "-frames:v", "1", poster])
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {a.out} ({duration(a.out):.1f} s) and {poster}")


if __name__ == "__main__":
    main()
