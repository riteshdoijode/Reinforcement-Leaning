"""Per-query plan-divergence quantiles from finished runs: python div_quantiles.py [ROOT]"""
import glob, json, os, sys
import numpy as np
root = sys.argv[1] if len(sys.argv) > 1 else "/scratch/tl5060/rtc_eval/full"
for f in sorted(glob.glob(f"{root}/*/*/eval_log.jsonl")):
    R = [json.loads(x) for x in open(f) if x.strip()]
    d = [v for r in R for v in r.get("divs", [])]
    if not d: continue
    q = np.percentile(d, [25, 50, 75, 90])
    byc = {c: np.mean([v for r in R if r["cond"] == c for v in r.get("divs", [])] or [np.nan]) for c in ["none", "mild", "moderate"]}
    print(f"{f.split('/')[-2]:22s} n_eps={len(R):3d} n_q={len(d):5d} p25/50/75/90={q.round(3)} mean by cond={ {k: round(v, 3) for k, v in byc.items()} }")
