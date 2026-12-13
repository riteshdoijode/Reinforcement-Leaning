"""(Scheduler copy: --base_root/--base_name/--rec_name added.) Labelled side-by-side video: shipped GR00T vs GR00T + box-moved recovery, same seed and camera (needs ffmpeg + libass).

  python3 rec_videos.py --root ~/eval/replan_recovery --base base_video5 --rec rec_video5 --seed 1000 --view cam_side \
      --out ../results/recovery/videos

Burns in: a title, a running clock, a red 'BOX MOVED 15 cm' banner at the move, the recovery steps (walking to line
up, standing still, GR00T takes over with a fresh plan) and the final result; then stacks the two clips side by side.
Only env 0 of a run is filmed.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess

FPS = 50


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def ts(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600); m = int(sec % 3600 // 60); s = sec % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def make_ass(path, w, h, title, trace, ep, total_s, sched=None):
    fs = max(14, int(h / 22))
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,DejaVu Sans,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,3,4,0,7,10,10,8,1
Style: Push,DejaVu Sans,{int(fs*1.4)},&H004747EC,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,3,5,0,8,10,10,{int(h*0.12)},1
Style: Step,DejaVu Sans,{fs},&H0000D7FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,3,4,0,1,10,10,10,1
Style: Good,DejaVu Sans,{int(fs*1.3)},&H0023AC0A,&H00FFFFFF,&H00000000,&HB0000000,1,0,0,0,100,100,0,0,3,5,0,5,10,10,10,1
Style: Sched,DejaVu Sans,{fs},&H00FFD27A,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,3,4,0,3,10,10,10,1
Style: Bad,DejaVu Sans,{int(fs*1.3)},&H004747EC,&H00FFFFFF,&H00000000,&HB0000000,1,0,0,0,100,100,0,0,3,5,0,5,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = [f"Dialogue: 0,{ts(0)},{ts(total_s)},Title,,0,0,0,,{title}"]
    onset = int(ep.get("onset", -1))
    if onset >= 0:
        ev.append(f"Dialogue: 1,{ts(onset / FPS)},{ts(onset / FPS + 1.5)},Push,,0,0,0,,BOX MOVED 15 cm")
    # recovery phases from the trace: contiguous runs of the same phase
    runs, cur, t0 = [], None, 0
    for r in trace:
        ph = r.get("rec_phase", "idle")
        t = int(r["t"])
        if ph != cur:
            if cur is not None:
                runs.append((cur, t0, t))
            cur, t0 = ph, t
    if cur is not None and trace:
        runs.append((cur, t0, int(trace[-1]["t"]) + 1))
    text = {"back": "recovery: backing away from the shelf", "side": "recovery: stepping sideways to line up with the box",
            "settle": "recovery: standing still"}
    for ph, a, b in runs:
        if ph in text:
            ev.append(f"Dialogue: 2,{ts(a / FPS)},{ts(b / FPS)},Step,,0,0,0,,{text[ph]}")
        elif ph == "done":
            ev.append(f"Dialogue: 2,{ts(a / FPS)},{ts(a / FPS + 2.0)},Step,,0,0,0,,GR00T takes over with a fresh plan")
    end = int(ep.get("t_end", 0)) / FPS
    if sched is not None:  # scheduler decisions: period chosen, shown until the next decision / the lift
        lift = int(ep.get("lift_t", -1))
        stop_t = lift if lift >= 0 else int(ep.get("t_end", 0))
        dec = sorted((int(x["t"]), int(x["period"])) for x in sched)
        dec = [d for d in dec if d[0] < stop_t]
        trig = int(ep.get("rec_trig_t", -1))
        for i, (t0, per) in enumerate(dec):
            t1 = dec[i + 1][0] if i + 1 < len(dec) else stop_t
            if 0 <= trig and t0 < trig < t1:  # the recovery takes over: the scheduler is idle until the hand-back
                t1 = trig
            txt = "scheduler: whole plan (50)" if per == 50 else f"scheduler: new plan every {per} steps"
            ev.append(f"Dialogue: 2,{ts(t0 / FPS)},{ts(t1 / FPS)},Sched,,0,0,0,,{txt}")
        if lift >= 0:
            ev.append(f"Dialogue: 2,{ts(lift / FPS)},{ts(min(end, lift / FPS + 3.0))},Sched,,0,0,0,,box lifted: whole plans from now on")
    if ep.get("outcome") == "success":
        ev.append(f"Dialogue: 3,{ts(end)},{ts(total_s)},Good,,0,0,0,,DELIVERED at {end:.1f} s")
    else:
        why = {"drop": "box dropped", "timeout": "out of time"}.get(ep.get("outcome"), ep.get("outcome"))
        ev.append(f"Dialogue: 3,{ts(end)},{ts(total_s)},Bad,,0,0,0,,FAILED ({why})")
    with open(path, "w") as f:
        f.write(head + "\n".join(ev) + "\n")


def run(cmd):
    print(" ".join(cmd[:6]), "...")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def probe(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:format=duration", "-of", "default=nw=1", src],
                         capture_output=True, text=True).stdout
    kv = dict(line.split("=") for line in out.split() if "=" in line)
    return int(kv["width"]), int(kv["height"]), float(kv["duration"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="", help="tag of the no-recovery video run (video_<tag>); empty = recovery only")
    ap.add_argument("--rec", required=True, help="tag of the recovery video run (video_<tag>)")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--view", default="cam_side")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--env", type=int, default=0, help="which filmed env (run with FILM_ENVS)")
    ap.add_argument("--base_env", type=int, default=-1, help="env for the no-recovery clip (default: --env)")
    ap.add_argument("--base_root", default="", help="folder of the --base run (default: --root)")
    ap.add_argument("--total", type=float, default=0.0, help="pad every clip to at least this many seconds")
    ap.add_argument("--base_name", default="Shipped GR00T (no recovery)")
    ap.add_argument("--rec_name", default="GR00T + box-moved recovery")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    clips = []
    for tag, name, env, root in ((a.base, a.base_name, a.env if a.base_env < 0 else a.base_env, a.base_root or a.root),
                                 (a.rec, a.rec_name, a.env, a.root)):
        if not tag:
            continue
        d = os.path.join(root, f"video_{tag}")
        eps = [e for e in read_csv(os.path.join(d, "episodes.csv")) if int(e["seed"]) == a.seed and int(e["env"]) == env]
        sfx = "" if env == 0 else f"_env{env}"
        lab_ = eps[0]["method"] if eps else tag  # clip files are named after the run label
        src = os.path.join(d, "videos", f"{lab_}_{a.view}_push_seed{a.seed}{sfx}.mp4")
        if not eps or not os.path.exists(src):
            raise SystemExit(f"missing episode or clip for {tag} seed {a.seed} env {env}: {src}")
        tr = [r for r in read_csv(os.path.join(d, "trace.csv")) if int(r["seed"]) == a.seed and int(r["env"]) == env]
        w, h, dur = probe(src)
        sp = os.path.join(d, "sched.csv")
        sc = ([r for r in read_csv(sp) if int(r["seed"]) == a.seed and int(r["env"]) == env and r["cond"] == "push"]
              if os.path.exists(sp) else None)
        clips.append((tag, name, eps[0], src, tr, w, h, dur, env, sc))
    total = max(c[7] for c in clips) + 1.5
    if a.total:
        total = max(total, a.total)
    tw = a.width or clips[0][5]
    th = int(round(tw * clips[0][6] / clips[0][5] / 2) * 2)
    tiles = []
    for tag, name, ep, src, tr, w, h, dur, env, sc in clips:
        ass = os.path.join(a.out, f"{a.view}_{tag}_seed{a.seed}_env{env}.ass")
        make_ass(ass, tw, th, name, tr, ep, total, sched=sc)
        lab = os.path.join(a.out, f"{a.view}_{tag}_seed{a.seed}_env{env}.mp4")
        vf = (f"scale={tw}:{th},tpad=stop_mode=clone:stop_duration={total - dur:.2f},ass={ass},"
              f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:fontsize={max(14, th // 24)}:"
              f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6:x=w-tw-10:y=10:"
              f"text='t = %{{eif\\:t\\:d}}.%{{eif\\:mod(t*10\\,10)\\:d}} s'")
        run(["ffmpeg", "-y", "-i", src, "-vf", vf, "-t", f"{total:.2f}", "-r", str(FPS), "-c:v", "libx264",
             "-crf", "20", "-pix_fmt", "yuv420p", "-an", lab])
        tiles.append(lab)
        print(f"  {tag}: {ep['outcome']} at {int(ep['t_end']) / FPS:.1f} s -> {lab}")
    if len(tiles) == 2:
        sbs = os.path.join(a.out, f"compare_{a.view}_seed{a.seed}_env{a.env}.mp4")
        run(["ffmpeg", "-y", "-i", tiles[0], "-i", tiles[1], "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]",
             "-map", "[v]", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", sbs])
        print("side by side ->", sbs)


if __name__ == "__main__":
    main()
