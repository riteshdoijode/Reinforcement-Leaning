"""Summarise the box-moved recovery runs (plain Python, no numpy needed).

  python3 analyze_rec.py <out_dir> [more out dirs...]   -> prints a markdown table + per-episode recovery details

Reads every eval_*/episodes.csv and video_*/episodes.csv under the given folders.
"""

from __future__ import annotations

import csv
import glob
import math
import os
import statistics as st
import sys


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(dirs):
    runs = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*", "episodes.csv"))):
            rows = list(csv.DictReader(open(p)))
            if rows:
                runs[os.path.basename(os.path.dirname(p))] = rows
    return runs


def summarise(name, rows):
    out = []
    for cond in ("nominal", "push"):
        r = [x for x in rows if x["cond"] == cond]
        if not r:
            continue
        n = len(r)
        s36 = sum(int(x["success"]) for x in r)
        s30 = sum(int(x.get("success_30s", x["success"])) for x in r)
        oc = {}
        for x in r:
            oc[x["outcome"]] = oc.get(x["outcome"], 0) + 1
        trig = [x for x in r if x.get("rec_triggered") == "1"]
        lifted = sum(int(x["lifted"]) for x in r)
        t_succ = [int(x["t_end"]) / 50 for x in r if x["success"] == "1"]
        line = {
            "run": name, "cond": "box moved" if cond == "push" else "box not moved", "n": n,
            "succ_30s": s30, "succ_36s": s36, "lifted": lifted,
            "outcomes": ", ".join(f"{k} {v}" for k, v in sorted(oc.items())),
            "triggered": len(trig),
            "t_succ_med_s": f"{st.median(t_succ):.1f}" if t_succ else "-",
        }
        if trig:
            steps = [int(x["rec_steps"]) / 50 for x in trig if int(x["rec_steps"]) >= 0]
            lat = [f(x["rec_box_rel_left_after_m"]) for x in trig]
            fwd = [f(x["rec_box_rel_fwd_after_m"]) for x in trig]
            lat = [abs(v) * 100 for v in lat if v is not None]
            fwd = [abs(v) * 100 for v in fwd if v is not None]
            line["rec_time_s"] = f"{st.median(steps):.1f} ({min(steps):.1f}-{max(steps):.1f})" if steps else "-"
            line["lat_err_cm"] = f"{st.median(lat):.1f} (max {max(lat):.1f})" if lat else "-"
            line["fwd_err_cm"] = f"{st.median(fwd):.1f} (max {max(fwd):.1f})" if fwd else "-"
            line["aborted"] = sum(int(x["rec_aborted"]) for x in trig)
            line["backed_up"] = sum(int(x["rec_backed_up"]) for x in trig)
        out.append(line)
    return out


def main():
    dirs = sys.argv[1:] or ["."]
    runs = load(dirs)
    lines = []
    for name, rows in runs.items():
        lines += summarise(name, rows)
    cols = ["run", "cond", "n", "succ_30s", "succ_36s", "lifted", "outcomes", "triggered", "t_succ_med_s",
            "rec_time_s", "lat_err_cm", "fwd_err_cm", "aborted", "backed_up"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for ln in lines:
        print("| " + " | ".join(str(ln.get(c, "")) for c in cols) + " |")
    print()
    for name, rows in runs.items():
        trig = [x for x in rows if x.get("rec_triggered") == "1"]
        if not trig:
            continue
        print(f"## {name}: per-episode recovery")
        print("| cond | seed | env | outcome | t_end s | trig t | handoff t | box vs start, robot frame (fwd, left) cm | heading deg |")
        print("|---|---|---|---|---|---|---|---|---|")
        for x in trig:
            fa, la = f(x["rec_box_rel_fwd_after_m"]), f(x["rec_box_rel_left_after_m"])
            hd = f(x["rec_heading_after_deg"])
            print(f"| {x['cond']} | {x['seed']} | {x['env']} | {x['outcome']} | {int(x['t_end']) / 50:.1f} | "
                  f"{x['rec_trig_t']} | {x['rec_handoff_t']} | "
                  f"{'' if fa is None else f'{fa * 100:+.1f}'}, {'' if la is None else f'{la * 100:+.1f}'} | "
                  f"{'' if hd is None else f'{hd:+.1f}'} |")
        print()


if __name__ == "__main__":
    main()
