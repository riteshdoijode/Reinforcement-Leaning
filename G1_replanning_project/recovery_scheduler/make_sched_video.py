"""Presentation video of the box-moved tests: NVIDIA default | default + recovery | recovery + trained scheduler.

  python3 make_sched_video.py --out ../results/recovery_scheduler/box_moved_three_way.mp4

Layout (1920x1080, 30 fps): title card -> example 1 -> example 2 -> results card -> why card.
Each example is three columns (one per system, same seed and same robot), close-up of the shelf on top, whole room
below. Real time until --fast_from s, then --speed x faster, then a hold. Captions come from the per-step traces,
episode CSVs and the scheduler's decision log of the filmed runs; the numbers on the results card come from the test
runs (results/recovery_scheduler/notes.md), passed in RESULTS below.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import tempfile

FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FPS_IN = 50
W, H = 1920, 1080
CW, CH = 640, 360          # one camera tile
TOP = 150                  # header band height
GRID_H = 2 * CH            # two camera rows
BG = "0x10151c"

# Test results (held-out seeds 1000-1007, box moved 15 cm; from analyze_sched.py, 2026-12-10)
RESULTS = {
    "default": "0/40", "rec36": "66/80 (82%)", "rec30": "57/80 (71%)",
    "ours36": "155/240 (65%)", "ours30": "121/240 (50%)",
    "fix50": "30/40", "fix16": "29/40", "fix8": "27/40", "best": "29/40",
}

SYSTEMS = [  # key, run root, run tag, column title
    ("base", "~/eval/replan_recovery", "base_videoA", "NVIDIA default"),
    ("rec", "~/eval/replan_recovery", "rec_videoA", "NVIDIA default + recovery"),
    ("ours", "~/eval/replan_recovery_scheduler", "qsA_video", "Recovery + trained scheduler"),
]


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
Style: Head,DejaVu Sans,34,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1
Style: Label,DejaVu Sans,26,&H00B0B0B0,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Banner,DejaVu Sans,36,&H00FFFFFF,&H00FFFFFF,&H002A2ADC,&H002A2ADC,1,0,0,0,100,100,0,0,3,10,0,8,0,0,0,1
Style: Step,DejaVu Sans,27,&H0000D7FF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1
Style: Sched,DejaVu Sans,27,&H00FFD27A,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1
Style: Note,DejaVu Sans,27,&H00E6E6E6,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1
Style: Good,DejaVu Sans,42,&H00FFFFFF,&H00FFFFFF,&H0023A00A,&H0023A00A,1,0,0,0,100,100,0,0,3,14,0,5,0,0,0,1
Style: Bad,DejaVu Sans,42,&H00FFFFFF,&H00FFFFFF,&H002A2ADC,&H002A2ADC,1,0,0,0,100,100,0,0,3,14,0,5,0,0,0,1
Style: CardTitle,DejaVu Sans,62,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: Card,DejaVu Sans,38,&H00E6E6E6,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: CardBold,DejaVu Sans,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: CardSmall,DejaVu Sans,28,&H00A0A0A0,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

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


def load(seed, env):
    clips, eps, trs, sch = {}, {}, {}, None
    for key, root, tag, _ in SYSTEMS:
        d = os.path.join(os.path.expanduser(root), f"video_{tag}")
        ep = [e for e in read_csv(os.path.join(d, "episodes.csv")) if int(e["seed"]) == seed and int(e["env"]) == env][0]
        sfx = "" if env == 0 else f"_env{env}"
        for v in ("cam_pick", "cam_side"):
            p = os.path.join(d, "videos", f"{ep['method']}_{v}_push_seed{seed}{sfx}.mp4")
            assert os.path.exists(p), p
            clips[(key, v)] = p
        eps[key] = ep
        trs[key] = [r for r in read_csv(os.path.join(d, "trace.csv")) if int(r["seed"]) == seed and int(r["env"]) == env]
        sp = os.path.join(d, "sched.csv")
        if key == "ours" and os.path.exists(sp):
            sch = [r for r in read_csv(sp) if int(r["seed"]) == seed and int(r["env"]) == env and r["cond"] == "push"]
    return clips, eps, trs, sch


def example(tmp, name, label, seed, env, fast_from, speed, hold):
    clips, eps, trs, sch = load(seed, env)
    t_end = {k: int(eps[k]["t_end"]) / FPS_IN for k in eps}
    onset = int(eps["rec"]["onset"]) / FPS_IN
    D = max(max(duration(p) for p in clips.values()), max(t_end.values()) + 0.5)
    xs = {"base": CW // 2, "rec": CW + CW // 2, "ours": 2 * CW + CW // 2}
    y_res = TOP + CH
    y_row1, y_row2 = H - 92, H - 34

    e = [ev("Label", 0, D + 60, label, 24, 14, 7)]
    for key, _, _, title in SYSTEMS:
        e.append(ev("Head", 0, D + 60, title, xs[key], 92, 8))
        e.append(ev("Banner", onset, onset + 1.8, "BOX MOVED 15 cm", xs[key], TOP + 12, 8, 2))
    # recovery steps (default + recovery, ours)
    names = {"back": "recovery: backing away", "side": "recovery: stepping sideways", "settle": "recovery: standing still"}
    for key in ("rec", "ours"):
        hand_back = None
        for ph, s, t in phase_runs(trs[key], int(eps[key]["t_end"])):
            if ph in names:
                e.append(ev("Step", s, t, names[ph], xs[key], y_row1, 2, 1))
            elif ph == "done" and hand_back is None:
                hand_back = s
        lifts = [sp for sp in lift_spans(trs[key], int(eps[key]["t_end"])) if hand_back is None or sp[0] >= hand_back]
        if hand_back is not None:
            first = lifts[0][0] if lifts else t_end[key]
            e.append(ev("Step", hand_back, first, "GR00T takes over with a fresh plan", xs[key], y_row1, 2, 1))
            if lifts:
                e.append(ev("Step", first, t_end[key], "carrying the box to the bin", xs[key], y_row1, 2, 1))
    # scheduler choices (ours), until the lift
    if sch:
        lift = int(eps["ours"]["lift_t"])
        trig = int(eps["ours"].get("rec_trig_t", -1))
        stop = lift if lift >= 0 else int(eps["ours"]["t_end"])
        dec = sorted((int(x["t"]), int(x["period"])) for x in sch if int(x["t"]) < stop)
        for i, (t0, per) in enumerate(dec):
            t1 = dec[i + 1][0] if i + 1 < len(dec) else stop
            if 0 <= trig and t0 < trig < t1:
                t1 = trig
            txt = "scheduler: use the whole plan" if per == 50 else f"scheduler: new plan every {per} steps"
            e.append(ev("Sched", t0 / FPS_IN, t1 / FPS_IN, txt, xs["ours"], y_row2, 2, 1))
        if lift >= 0:
            e.append(ev("Sched", lift / FPS_IN, t_end["ours"], "box lifted: whole plans from now on", xs["ours"], y_row2, 2, 1))
    for key in ("rec",):
        e.append(ev("Note", onset + 1.8, t_end[key], "(no scheduler: whole plans)", xs[key], y_row2, 2, 1))
    # NVIDIA default: only what the trace shows (box in the air), then the result
    for s0, s1 in lift_spans(trs["base"], int(eps["base"]["t_end"])):
        e.append(ev("Note", s0, s1, "box in its hands", xs["base"], y_row1, 2, 1))
    e.append(ev("Note", onset + 1.8, t_end["base"], "no recovery", xs["base"], y_row2, 2, 1))
    for key in xs:
        if eps[key]["outcome"] == "success":
            e.append(ev("Good", t_end[key], D + 60, f"DELIVERED at {t_end[key]:.1f} s", xs[key], y_res, 5, 3))
        else:
            why = {"timeout": "out of time", "drop": "box dropped"}.get(eps[key]["outcome"], eps[key]["outcome"])
            e.append(ev("Bad", t_end[key], D + 60, f"FAILED: {why}", xs[key], y_res, 5, 3))
    ass = os.path.join(tmp, f"{name}.ass")
    with open(ass, "w") as f:
        f.write(ASS_HEAD + "\n".join(e) + "\n")

    grid = os.path.join(tmp, f"{name}_rt.mp4")
    order = [("base", "cam_pick"), ("rec", "cam_pick"), ("ours", "cam_pick"),
             ("base", "cam_side"), ("rec", "cam_side"), ("ours", "cam_side")]
    inputs, fc = [], []
    for i, k in enumerate(order):
        inputs += ["-i", clips[k]]
        pad = max(0.0, D - duration(clips[k])) + 0.1
        fc.append(f"[{i}:v]scale={CW}:{CH},setsar=1,fps={FPS_IN},tpad=stop_mode=clone:stop_duration={pad:.2f}[t{i}]")
    tmax = round(max(t_end.values()), 1)
    clock = (f"drawtext=fontfile={FONT_B}:fontsize=32:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:"
             f"x=w-tw-24:y=14:text='t = %{{eif\\:min(t\\,{tmax:.2f})\\:d}}."
             f"%{{eif\\:mod(min(t\\,{tmax:.2f})*10\\,10)\\:d}} s'")
    fc.append("[t0][t1][t2][t3][t4][t5]xstack=inputs=6:layout=0_0|w0_0|w0+w1_0|0_h0|w0_h0|w0+w1_h0,"
              f"pad={W}:{H}:0:{TOP}:color={BG},"
              f"drawbox=x={CW - 3}:y={TOP}:w=6:h={GRID_H}:color=white@0.95:t=fill,"
              f"drawbox=x={2 * CW - 3}:y={TOP}:w=6:h={GRID_H}:color=white@0.95:t=fill,"
              f"ass={ass},{clock}[v]")
    run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(fc), "-map", "[v]", "-t", f"{D:.2f}",
         "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", grid])

    end = min(D, max(t_end.values()) + 0.1)
    fast_len = (end - fast_from) / speed
    badge = (f"drawtext=fontfile={FONT_B}:fontsize=34:fontcolor=white:box=1:boxcolor=0x1E6FD9@0.9:boxborderw=10:"
             f"x=(w-tw)/2:y=14:text='{speed:g}× speed':enable='lt(t\\,{fast_len:.2f})'")
    out = os.path.join(tmp, f"{name}.mp4")
    fc2 = (f"[0:v]split[a][b];[a]trim=0:{fast_from},setpts=PTS-STARTPTS,fps=30[s1];"
           f"[b]trim={fast_from}:{end:.2f},setpts=(PTS-STARTPTS)/{speed},fps=30,"
           f"tpad=stop_mode=clone:stop_duration={hold},{badge}[s2];[s1][s2]concat=n=2:v=1:a=0[v]")
    run(["ffmpeg", "-y", "-i", grid, "-filter_complex", fc2, "-map", "[v]", "-c:v", "libx264", "-preset", "medium",
         "-crf", "18", "-pix_fmt", "yuv420p", out])
    print(f"  {name}: " + ", ".join(f"{k} {eps[k]['outcome']} at {t_end[k]:.1f} s" for k in eps))
    return out


def card(tmp, name, dur, lines):
    ass = os.path.join(tmp, f"{name}.ass")
    with open(ass, "w") as f:
        f.write(ASS_HEAD + "\n".join(ev(st, 0, dur, txt, W // 2, y, 5) for st, txt, y in lines) + "\n")
    out = os.path.join(tmp, f"{name}.mp4")
    run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={BG}:s={W}x{H}:r=30:d={dur}", "-vf",
         f"ass={ass},fade=t=in:st=0:d=0.4,fade=t=out:st={dur - 0.4}:d=0.4", "-c:v", "libx264", "-crf", "18",
         "-pix_fmt", "yuv420p", out])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--env1", type=int, default=2, help="example 1: a robot where ours delivers")
    ap.add_argument("--env2", type=int, default=0, help="example 2: a robot where ours fails")
    ap.add_argument("--fast_from", type=float, default=8.0)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="schedvid_")
    print("work dir", tmp)

    title = card(tmp, "title", 6.0, [
        ("CardTitle", "When the box is moved", 300),
        ("Card", "Test: the 1 kg box is moved 15 cm sideways, 0.5 s into the task", 440),
        ("Card", "NVIDIA default   |   default + our recovery   |   recovery + our trained scheduler", 530),
        ("Card", "Same simulation and random seed in all three; top: close-up, bottom: whole room", 610),
        ("CardSmall", "Unitree G1 + frozen GR00T in Isaac Lab Arena (simulation). Two examples from one filmed test batch.", 790),
    ])
    ex1 = example(tmp, "ex1", f"Example 1 of 2  ·  seed {a.seed}, robot {a.env1}", a.seed, a.env1, a.fast_from, a.speed, a.hold)
    ex2 = example(tmp, "ex2", f"Example 2 of 2  ·  seed {a.seed}, robot {a.env2}", a.seed, a.env2, a.fast_from, a.speed, a.hold)
    res = card(tmp, "results", 9.0, [
        ("CardTitle", "Box moved 15 cm: test results", 190),
        ("CardSmall", "held-out seeds, 5 robots each; delivered within 36 s  (within the normal 30 s)", 270),
        ("Card", f"NVIDIA default:   {RESULTS['default']}", 380),
        ("CardBold", f"NVIDIA default + our recovery:   {RESULTS['rec36']}   ({RESULTS['rec30']})", 460),
        ("Card", f"Recovery + trained scheduler, 6 trained:   {RESULTS['ours36']}   ({RESULTS['ours30']})", 540),
        ("Card", f"Fixed switching, no training:   whole plan {RESULTS['fix50']},  every 16 steps {RESULTS['fix16']},  every 8 steps {RESULTS['fix8']}", 620),
        ("CardBold", "The recovery is what fixes the moved box. The trained scheduler did not help.", 740),
        ("CardSmall", "The recovery reads the box position from the simulator; a real robot would need a camera-based box tracker.", 880),
    ])
    why = card(tmp, "why", 8.0, [
        ("CardTitle", "Why the scheduler didn't help", 230),
        ("Card", "It can only act for ~3 s: between the hand-back and the lift", 380),
        ("Card", "Most failures happen later: while carrying the box or at the bin", 460),
        ("Card", "Switching every 8 steps can freeze the robot in front of the box", 540),
        ("Card", "Six training runs learned six different rules: the signal is weak", 620),
        ("CardSmall", f"Best single trained scheduler: {RESULTS['best']}.  Full write-up: results/recovery_scheduler/notes.md", 780),
    ])

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    parts = [title, ex1, ex2, res, why]
    inputs, fc = [], []
    for i, p in enumerate(parts):
        inputs += ["-i", p]
        fc.append(f"[{i}:v]setsar=1,fps=30[p{i}]")
    fc.append("".join(f"[p{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[v]")
    run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(fc), "-map", "[v]", "-r", "30", "-c:v", "libx264",
         "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
         "-movflags", "+faststart", a.out])
    # still of example 1's end (all three results visible), for a slide
    poster = os.path.splitext(a.out)[0] + "_example1_end.png"
    t_poster = duration(title) + duration(ex1) - a.hold / 2
    run(["ffmpeg", "-y", "-ss", f"{t_poster:.2f}", "-i", a.out, "-frames:v", "1", poster])
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {a.out} ({duration(a.out):.1f} s) and {poster}")


if __name__ == "__main__":
    main()
