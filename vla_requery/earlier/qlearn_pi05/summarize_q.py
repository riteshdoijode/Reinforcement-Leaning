"""Usage: python summarize_q.py   (reads $SCRATCH/qlearn)"""
import glob, json, os, statistics as st
from collections import Counter
R = os.path.expandvars("$SCRATCH/qlearn")
def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

print("== TRAINING (per seed, blocks of 25 episodes): succ% | queries/ep | GPU-s/ep | return | h share")
for d in sorted(glob.glob(f"{R}/*/seed*")):
    rs = load(f"{d}/train_log.jsonl")
    if not rs: continue
    print(f"-- {d.replace(R + '/', '')}  ({len(rs)} eps, div_thresh={rs[-1]['div_thresh']})")
    for i in range(0, len(rs), 25):
        b = rs[i:i + 25]; hc = Counter()
        for r in b: hc.update({k: v for k, v in r["h_hist"].items()})
        tot = sum(hc.values()) or 1
        share = " ".join(f"h{k}:{100*v/tot:.0f}%" for k, v in sorted(hc.items(), key=lambda x: int(x[0])))
        print(f"  ep {i:3d}-{i+len(b)-1:3d}  {100*st.mean(r['success'] for r in b):5.1f}  "
              f"{st.mean(r['n_queries'] for r in b):6.1f}  {st.mean(r['query_ms_total'] for r in b)/1000:6.2f}  "
              f"{st.mean(r['return'] for r in b):7.3f}  {share}")
    perr = [r["perturb"]["err"] for r in rs if r["perturb"].get("err")]
    if perr: print(f"  !! perturbation errors: {len(perr)} e.g. {perr[0]}")

print("\n== TEST (held-out init states): succ% per condition | queries/ep | GPU-s/ep")
print(f"{'method':>7} {'none':>6} {'mild':>6} {'moder':>6} {'all':>6} {'q/ep':>6} {'GPU-s':>6} {'eps':>4}")
for d in sorted(glob.glob(f"{R}/eval/*")):
    rs = load(f"{d}/eval_log.jsonl")
    if not rs: continue
    sc = lambda c: 100 * st.mean(r["success"] for r in rs if r["cond"] == c) if any(r["cond"] == c for r in rs) else float("nan")
    print(f"{os.path.basename(d):>7} {sc('none'):6.1f} {sc('mild'):6.1f} {sc('moderate'):6.1f} "
          f"{100*st.mean(r['success'] for r in rs):6.1f} {st.mean(r['n_queries'] for r in rs):6.1f} "
          f"{st.mean(r['query_ms_total'] for r in rs)/1000:6.2f} {len(rs):4d}")
