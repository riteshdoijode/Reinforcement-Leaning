#!/usr/bin/env python3
"""Check the 'value of information' bound on existing eval logs (CPU only, numpy only).

Usage: python analyze_info.py /scratch/tl5060/rtc_eval/full256/libero_object

Part 1  episode level: Z = push condition. Oracle gain of picking the best fixed
        method per condition:  G_cond = mean_z max_a S(a,z) - max_a mean_z S(a,z).
Part 2  query level (fixed-interval async/rtc runs only): Z_k = 1 if the push
        happened between query k-1 and query k (new plan has seen it, old plan not).
        O_k = plan-divergence bin. Report H(Z), I(Z;O) (plug-in, Miller-Madow
        corrected, permutation null), AUC of div for Z, and the bound
        G <= sqrt(I/2)  (I in nats, R in [0,1]).
Query times are exact for fixed delay (d=4); for measured delay they are
approximated with s = max(h, round(d_mean))  -> marked 'approx'.
"""
import glob, json, math, os, re, sys
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
BINS_B = [0.08, 0.2]           # same edges as the Q scheduler
rng = np.random.default_rng(0)


def load(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def delay_of(name):
    for k in ("measured", "fixed4", "zero"):
        if k in name:
            return k
    return "other"


def mi_nats(z, o):
    """plug-in MI and Miller-Madow corrected MI, in nats."""
    z = np.asarray(z); o = np.asarray(o); n = len(z)
    zs, os_ = np.unique(z), np.unique(o)
    joint = np.array([[np.sum((z == a) & (o == b)) for b in os_] for a in zs], float) / n
    pz, po = joint.sum(1), joint.sum(0)
    nz = joint > 0
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / np.outer(pz, po)[nz])))
    k_joint, k_z, k_o = nz.sum(), (pz > 0).sum(), (po > 0).sum()
    mm = mi - (k_joint - k_z - k_o + 1) / (2 * n)   # Miller-Madow bias term
    return mi, max(mm, 0.0)


def entropy_nats(z):
    _, c = np.unique(z, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def auc(score, label):
    score = np.asarray(score, float); label = np.asarray(label, int)
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ---------------- Part 1: episode-level oracle gain ----------------
logs = {}
for p in sorted(glob.glob(os.path.join(ROOT, "*", "eval_log.jsonl"))):
    recs = load(p)
    if recs:
        logs[os.path.basename(os.path.dirname(p))] = recs

print(f"# root: {ROOT}  ({len(logs)} methods)\n")
print("## Part 1: episode-level oracle (Z = push condition)")
conds = ["none", "mild", "moderate"]
groups = {}
for name, recs in logs.items():
    if len(recs) < 60 or "rtcq" in name:          # skip partial runs and per-seed Q evals
        continue
    s = {c: np.mean([r["success"] for r in recs if r["cond"] == c]) for c in conds
         if any(r["cond"] == c for r in recs)}
    if len(s) == 3:
        groups.setdefault(delay_of(name), {})[name] = s
for dl, meths in groups.items():
    if len(meths) < 2:
        continue
    best_fixed = max(meths, key=lambda m: np.mean(list(meths[m].values())))
    oracle = np.mean([max(meths[m][c] for m in meths) for c in conds])
    fixed = np.mean(list(meths[best_fixed].values()))
    per_c = {c: max(meths, key=lambda m: meths[m][c]) for c in conds}
    print(f"- delay={dl}: methods={len(meths)}  best fixed={best_fixed} {100*fixed:.1f}%  "
          f"oracle-by-condition {100*oracle:.1f}%  G_cond={100*(oracle-fixed):.1f} pp")
    for c in conds:
        print(f"    {c:9s} best={per_c[c]} {100*meths[per_c[c]][c]:.1f}%")
print()

# ---------------- Part 2: query-level information ----------------
print("## Part 2: query-level I(Z;O), Z = push between previous and this query")
print("| method | timing | n_q | P(Z=1) | H(Z) nats | I plug-in | I MM | perm p95 | bound sqrt(I/2) | AUC(div) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, recs in logs.items():
    if not (name.startswith("async") or name.startswith("rtc_h")) or "rtcq" in name or "adapt" in name:
        continue
    m = re.search(r"_h(\d+)", name)
    h = int(m.group(1)) if m else 0
    Z, D = [], []
    approx = "fixed4" not in name
    for r in recs:
        divs = r.get("divs") or []
        pert = r.get("perturb") or {}
        if not divs or r.get("cond") is None:
            continue
        d = 4 if not approx else int(round(r.get("d_mean") or 0))
        s = h if h > d else d + 1   # a new query is blocked while the last chunk is pending (rtc s=d -> period d+1)
        pt = pert.get("t") if r["cond"] != "none" else None
        for j, dv in enumerate(divs):           # div j <-> query k=j+1 at time (j+1)*s
            tk, tprev = (j + 1) * s, j * s
            Z.append(int(pt is not None and tprev < pt <= tk))
            D.append(dv)
    if len(Z) < 50 or sum(Z) == 0:
        continue
    Z, D = np.array(Z), np.array(D)
    O = np.digitize(D, BINS_B)
    mi, mm = mi_nats(Z, O)
    null = [mi_nats(rng.permutation(Z), O)[0] for _ in range(200)]
    p95 = float(np.quantile(null, 0.95))
    print(f"| {name} | {'approx' if approx else 'exact'} | {len(Z)} | {Z.mean():.3f} | {entropy_nats(Z):.3f} | "
          f"{mi:.4f} | {mm:.4f} | {p95:.4f} | {math.sqrt(mm/2):.3f} | {auc(D, Z):.2f} |")
print("\nNotes: I in nats (bits = nats/ln2). 'bound' = max success gain (fraction) of any scheduler that"
      " sees only the 3 div bins, one-decision model. perm p95 = 95th pct of I under shuffled Z"
      " (I below it = indistinguishable from no information). AUC 0.5 = div cannot tell push queries apart.")
