"""Summarize rtc_eval results:  python summarize.py [ROOT]   (default $SCRATCH/rtc_eval/full)"""
import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars("$SCRATCH/rtc_eval/full")
rows = []
for f in sorted(glob.glob(f"{root}/*/*/eval_log.jsonl")):
    task, name = f.split("/")[-3], f.split("/")[-2]
    recs = [json.loads(x) for x in open(f) if x.strip()]
    for cond in ["all", "none", "mild", "moderate"]:
        R = [r for r in recs if cond == "all" or r["cond"] == cond]
        if not R:
            continue
        m = lambda k: np.mean([r[k] for r in R if r.get(k) is not None]) if any(r.get(k) is not None for r in R) else float("nan")  # noqa: E731
        rows.append([task, name, cond, len(R), 100 * np.mean([r["success"] for r in R]), m("n_queries"),
                     m("gpu_ms_total") / 1000, m("ms_mean"), m("d_mean"), m("hold_steps"), m("starve_steps"),
                     m("jump_mean"), m("dact_mean"), m("div_mean"), m("steps")])
hdr = ["suite", "method", "cond", "n", "succ%", "q/ep", "GPU-s/ep", "ms/q", "d", "hold", "starve",
       "jump", "|da|", "div", "steps"]
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
for r in rows:
    print("| " + " | ".join(r[:3] + [str(r[3])] + [f"{x:.1f}" if i < 7 else f"{x:.3f}" if i < 10 else f"{x:.0f}"
                                                   for i, x in enumerate(r[4:])]) + " |")
os.makedirs(root, exist_ok=True)
with open(f"{root}/summary.csv", "w") as fo:
    fo.write(",".join(hdr) + "\n")
    for r in rows:
        fo.write(",".join(str(x) for x in r) + "\n")
print(f"\nsaved {root}/summary.csv")
