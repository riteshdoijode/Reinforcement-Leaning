"""Information quality vs scheduler gain on one verify root (CPU, numpy only).
Usage: python sensor_eval.py verify/d4_td5 [--d 4] [--h 24]
Base = async_h<h>_* run in ROOT. For every other run (same task/init/push draws):
  observed paired gain on pushed-cond episodes, extra queries/ep,
  reaction time r = first logged query q > push p (obs at p predates the push) + d - p,
  detection quality of the trigger: hit = extra trigger within (p, p+10], false alarms/ep, P(hit),
  PREDICTED gain from the base-run deadline model and the run's own r distribution:
    G_pred = pi * S_ok * (1-rho) * ( mean F(r_base) - mean F(r_run) )
  (only timing of the run is used, not its success outcomes)."""
import json, os, re, sys
import numpy as np
ROOT = sys.argv[1]
arg = lambda k, v: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else v
D, H = arg("--d", 4), arg("--h", 24)
rng = np.random.default_rng(0)

def load(n):
    f = os.path.join(ROOT, n, "eval_log.jsonl")
    out = []
    if os.path.exists(f):
        for l in open(f):
            try: out.append(json.loads(l))
            except Exception: pass
    return out

def qgrid(h, steps, trig=None):  # replay of the rtc_eval.py loop for logs without q_times
    qs, nxt, fired = [], 0, False
    for t in range(steps):
        tn = trig is not None and not fired and t >= trig
        if (t >= nxt or tn) and not (qs and t <= qs[-1] + D):
            fired = fired or tn
            qs.append(t); nxt = t + max(h, D, 1)
    return qs

def rows(recs, h):
    out = []
    for r in recs:
        if r.get("cond") == "none": continue
        pe = r.get("perturb") or {}
        p, tc = pe.get("t"), pe.get("t_close")
        x = {"key": (r.get("task"), r.get("init")), "s": float(r["success"]), "hap": p is not None, "q": r.get("n_queries", 0),
             "n_extra": r.get("n_extra", 0)}
        if p is not None:
            qs = r.get("q_times") or qgrid(h, r["steps"], r.get("trig_fired"))
            nq = [q for q in qs if q > p]
            x["r"] = (nq[0] + D - p) if nq else r["steps"] - p
            x["tc"] = (tc - p) if tc is not None else None
            x["late"] = x["tc"] is not None and x["tc"] < x["r"]
            fires = list(r.get("fd_fire") or [])
            if r.get("trig_fired") is not None: fires.append(r["trig_fired"])
            x["hit"] = any(p < f <= p + 10 for f in fires)
            x["fa"] = sum(1 for f in fires if not (p < f <= p + 10))
        out.append(x)
    return out

def km(ev):
    ev = sorted(ev); n = len(ev); S = 1.0; st = []; i = 0
    while i < n:
        t = ev[i][0]; d = sum(1 for e in ev[i:] if e[0] == t and e[1]); k = sum(1 for e in ev[i:] if e[0] == t)
        S *= 1 - d / (n - i); st.append((t, 1 - S)); i += k
    return lambda x: max([f for t, f in st if t <= x], default=0.0)

def model(base):
    hap = [x for x in base if x["hap"]]
    late = [x for x in hap if x["late"]]; ok = [x for x in hap if not x["late"]]
    S_ok = np.mean([x["s"] for x in ok]); S_late = np.mean([x["s"] for x in late])
    rho = min(1.0, S_late / S_ok) if S_ok > 0 else 1.0
    F = km([(x["tc"] if x["late"] else x["r"], x["late"]) for x in hap])
    pi = np.mean([x["hap"] for x in base])
    return pi * S_ok * (1 - rho), F, dict(S_ok=S_ok, S_late=S_late, rho=rho, pi=pi)

runs = sorted(n for n in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, n)) and "stalebug" not in n)
BASE = [n for n in runs if re.match(rf"async_h{H}_", n)][0]
B = rows(load(BASE), H)
k, F, info = model(B)
rb = [x["r"] for x in B if x["hap"]]
print(f"# info quality vs gain  root={ROOT}  d={D}  base={BASE} (n={len(B)})")
print(f"- base model: S_ok={info['S_ok']:.3f} S_late={info['S_late']:.3f} rho={info['rho']:.3f} pi={info['pi']:.3f}  "
      f"k=pi*S_ok*(1-rho)={k:.3f}  mean F(r_base)={np.mean([F(r) for r in rb]):.3f}")
print("| run | n | succ% | paired gain pp (90%) | G_pred pp (90%) | q/ep | extra q/ep | P(hit) | false alarms/ep | mean r |")
print("|---|---|---|---|---|---|---|---|---|---|")
bk = {x["key"]: x for x in B}
for n in runs:
    X = rows(load(n), H)
    if not X: continue
    hp = [x for x in X if x["hap"]]
    pd = [x["s"] - bk[x["key"]]["s"] for x in X if x["key"] in bk]
    g = np.mean(pd) if pd else float("nan"); ci = 1.645 * np.std(pd, ddof=1) / np.sqrt(len(pd)) if len(pd) > 1 else float("nan")
    rr = [x["r"] for x in hp]
    G = k * (np.mean([F(r) for r in rb]) - np.mean([F(r) for r in rr])) if rr else float("nan")
    gb = []
    for _ in range(300):
        bb = [B[i] for i in rng.integers(0, len(B), len(B))]
        try:
            kb, Fb, _ = model(bb)
        except Exception:
            continue
        rbb = [x["r"] for x in bb if x["hap"]]
        gb.append(kb * (np.mean([Fb(r) for r in rbb]) - np.mean([Fb(r) for r in rr])))
    lo, hi = (np.nanpercentile(gb, 5), np.nanpercentile(gb, 95)) if gb else (float("nan"),) * 2
    print(f"| {n} | {len(X)} | {100*np.mean([x['s'] for x in X]):.1f} | {100*g:+.1f} ± {100*ci:.1f} | {100*G:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] | "
          f"{np.mean([x['q'] for x in X]):.1f} | {np.mean([x['n_extra'] for x in X]):.2f} | "
          f"{np.mean([x['hit'] for x in hp]) if hp else float('nan'):.2f} | {np.mean([x['fa'] for x in hp]) if hp else float('nan'):.2f} | "
          f"{np.mean(rr) if rr else float('nan'):.1f} |")
