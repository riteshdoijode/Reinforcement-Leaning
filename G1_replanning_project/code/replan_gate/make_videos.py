"""Labelled comparison videos from the recorded runs (needs ffmpeg with libass).

  python -m replan_gate.make_videos --root ~/eval/replan --out ../results/videos --seed 1000 --view headcam
  python -m replan_gate.make_videos --root ~/eval/replan --out ../results/videos --seed 1000 --view cam_side

For each controller it burns in: name + outcome, a running clock, a red PUSH banner at the push,
a flash at every plan switch (grey = new plan at plan end, red = mid-plan switch), and the final result.
Then it stacks the four controllers in a 2x2 grid (all clips padded to the same length).
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import subprocess

FPS = 50
RUNS = [("chunk", "M1 shipped GR00T"), ("keeponly", "K keep-only (switch at plan end)"),
        ("qgate_A", "P1 learned gate + d_n"), ("always", "M2 always-switch")]


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def ts(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600); m = int(sec % 3600 // 60); s = sec % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def make_ass(path, w, h, title, trace, ep, total_s):
    fs = max(14, int(h / 22))
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,DejaVu Sans,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,3,4,0,7,10,10,8,1
Style: Push,DejaVu Sans,{int(fs*1.6)},&H004747EC,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,3,5,0,8,10,10,{int(h*0.12)},1
Style: Mid,DejaVu Sans,{fs},&H004747EC,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,3,4,0,1,10,10,10,1
Style: Plan,DejaVu Sans,{fs},&H00C2C2C2,&H00FFFFFF,&H00000000,&H90000000,0,0,0,0,100,100,0,0,3,4,0,1,10,10,10,1
Style: Good,DejaVu Sans,{int(fs*1.3)},&H0023AC0A,&H00FFFFFF,&H00000000,&HB0000000,1,0,0,0,100,100,0,0,3,5,0,5,10,10,10,1
Style: Bad,DejaVu Sans,{int(fs*1.3)},&H004747EC,&H00FFFFFF,&H00000000,&HB0000000,1,0,0,0,100,100,0,0,3,5,0,5,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = [f"Dialogue: 0,{ts(0)},{ts(total_s)},Title,,0,0,0,,{title}"]
    onset = int(ep.get("onset", -1))
    if onset >= 0:
        ev.append(f"Dialogue: 1,{ts(onset / FPS)},{ts(onset / FPS + 1.2)},Push,,0,0,0,,PUSH  →  box shoved sideways")
    for r in trace:
        if r["release"] == "1" and r["switched"] == "1":
            t0 = int(r["t"]) / FPS
            if r["forced"] == "1":
                ev.append(f"Dialogue: 2,{ts(t0)},{ts(t0 + 0.14)},Plan,,0,0,0,,new plan (current plan finished)")
            else:
                ev.append(f"Dialogue: 2,{ts(t0)},{ts(t0 + 0.14)},Mid,,0,0,0,,MID-PLAN SWITCH")
    end = int(ep.get("t_end", 0)) / FPS
    if ep.get("outcome") == "success":
        ev.append(f"Dialogue: 3,{ts(end)},{ts(total_s)},Good,,0,0,0,,DELIVERED at {end:.1f} s")
    else:
        ev.append(f"Dialogue: 3,{ts(end)},{ts(total_s)},Bad,,0,0,0,,FAILED ({ep.get('outcome')}) - box never released")
    with open(path, "w") as f:
        f.write(head + "\n".join(ev) + "\n")


def find_clip(root, m, view, seed, batch):
    d = os.path.join(root, f"video_{m}", "videos")
    if view == "headcam":
        cands = sorted(glob.glob(os.path.join(d, "robot-cam-env0-*episode-*.mp4")),
                       key=lambda p: int(p.rsplit("-", 1)[1].split(".")[0]))
        return cands[batch] if batch < len(cands) else None
    p = os.path.join(d, f"video_{m}_{view}_push_seed{seed}.mp4")
    return p if os.path.exists(p) else None


def run(cmd):
    print(" ".join(cmd[:6]), "...")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--view", default="headcam", help="headcam | cam_pick | cam_side | ...")
    ap.add_argument("--width", type=int, default=0, help="per-tile width (default: source width)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tiles, lens = [], []
    clips = []
    for m, name in RUNS:
        eps = read_csv(os.path.join(a.root, f"video_{m}", "episodes.csv"))
        batch = [i for i, e in enumerate(eps) if int(e["seed"]) == a.seed]
        if not batch:
            continue
        b = batch[0]
        ep = eps[b]
        src = find_clip(a.root, m, a.view, a.seed, b)
        if not src:
            print("missing clip for", m, a.view)
            continue
        tr = [r for r in read_csv(os.path.join(a.root, f"video_{m}", "trace.csv")) if int(r["seed"]) == a.seed and r["env"] == "0"]
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height:format=duration", "-of", "default=nw=1", src],
                               capture_output=True, text=True).stdout
        kv = dict(l.split("=") for l in probe.split() if "=" in l)
        w, h, dur = int(kv["width"]), int(kv["height"]), float(kv["duration"])
        clips.append((m, name, ep, src, tr, w, h, dur))
    if not clips:
        raise SystemExit("no clips found")
    total = max(c[7] for c in clips) + 1.5
    tw = a.width or clips[0][5]
    th = int(round(tw * clips[0][6] / clips[0][5] / 2) * 2)
    for m, name, ep, src, tr, w, h, dur in clips:
        ass = os.path.join(a.out, f"{a.view}_{m}_seed{a.seed}.ass")
        outcome = "delivered" if ep["outcome"] == "success" else ep["outcome"]
        make_ass(ass, tw, th, f"{name}", tr, ep, total)
        lab = os.path.join(a.out, f"{a.view}_{m}_seed{a.seed}.mp4")
        vf = (f"scale={tw}:{th},tpad=stop_mode=clone:stop_duration={total - dur:.2f},"
              f"ass={ass},"
              f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:fontsize={max(14, th // 24)}:"
              f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6:x=w-tw-10:y=10:"
              f"text='t = %{{eif\\:t\\:d}}.%{{eif\\:mod(t*10\\,10)\\:d}} s'")
        run(["ffmpeg", "-y", "-i", src, "-vf", vf, "-t", f"{total:.2f}", "-r", str(FPS), "-c:v", "libx264",
             "-crf", "20", "-pix_fmt", "yuv420p", "-an", lab])
        tiles.append(lab)
        print(f"  {m}: {outcome}, {dur:.1f}s -> {lab}")
    if len(tiles) == 4:
        grid = os.path.join(a.out, f"compare_{a.view}_seed{a.seed}.mp4")
        inputs = []
        for t in tiles:
            inputs += ["-i", t]
        run(["ffmpeg", "-y", *inputs, "-filter_complex",
             "[0:v][1:v][2:v][3:v]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]", "-map", "[v]",
             "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", grid])
        print("grid ->", grid)


if __name__ == "__main__":
    main()
