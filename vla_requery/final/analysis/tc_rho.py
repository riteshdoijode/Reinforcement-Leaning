#!/usr/bin/env python3
"""A-priori 'deadline' prediction of the oracle gain from fixed-h runs only (strong-push test).
Usage: python tc_rho.py ROOT [--d 4] [--h 24]     (ROOT holds async_h<H>_* fixed-h runs, optional oracle_t0 / randtrig)
Deadline model:  S(r) ~ S_ok [1 - (1-rho) F(r)],  F(x) = P(T_c <= x)
  T_c = steps from push to first gripper close after the push (perturb.t_close - perturb.t)
  r   = reaction time = first query >= push + d - push  (query grid replayed as in fit_sr.py)
An episode is 'late' if the gripper closed before the new plan arrived (T_c < r): T_c observed.
Otherwise T_c >= r (right-censored) -> F estimated with Kaplan-Meier on the fixed-h runs.
Prediction (pushed-cond episodes, oracle tau=0 on the h24 grid vs h24 base):
  G_pred = pi * S_ok * (1-rho) * ( mean_i F(r_i^h24) - F(d) )
  bound  = pi * S_ok * (1-rho) * ( F(d+h-1) - F(d) )
Fit runs: async_h{8,24,45}_fixed4 only. Verification runs: oracle_t0, randtrig (observed only)."""
import json, os, re, sys
import numpy as np
ROOT = sys.argv[1]
arg = lambda k, v: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else v
D, H = arg("--d", 4), arg("--h", 24)
FIT = sorted([n for n in os.listdir(ROOT) if re.match(r"async_h\d+_", n)], key=lambda n: int(re.match(r"async_h(\d+)_", n).group(1)))
HS = {n: int(re.match(r"async_h(\d+)_", n).group(1)) for n in FIT}
HS.update({"oracle_t0": H, "randtrig": H})
BASE = [n for n in FIT if HS[n] == H][0]
FITUSE = [BASE] if "--fit_base" in sys.argv else FIT  # --fit_base: model from the h24 base run only (a-priori, same as verify settings)
rng = np.random.default_rng(0)

def load(n):
    f = os.path.join(ROOT, n, "eval_log.jsonl")
    if not os.path.exists(f): return []
    out = []
    for l in open(f):
        try: out.append(json.loads(l))
        except Exception: pass
    return out

def query_times(h, steps, trig=None):
    qs, nxt, fired = [], 0, False
    for t in range(steps):
        tn = trig is not None and not fired and t >= trig
        if (t >= nxt or tn) and not (qs and t <= qs[-1] + D):
            fired = fired or tn
            qs.append(t); nxt = t + max(h, D, 1)
    return qs

def rows(n):
    out = []
    if n not in HS: return out
    for r in load(n):
        if r.get("cond") == "none": continue
        pe = r.get("perturb") or {}
        p, tc = pe.get("t"), pe.get("t_close")
        row = {"key": (r.get("task"), r.get("init"), r.get("cond")), "s": float(r["success"]), "hap": p is not None, "nclose": pe.get("n_close", 0)}
        if p is not None:
            qs = query_times(HS[n], r["steps"], r.get("trig_fired") if n in ("oracle_t0", "randtrig") else None)
            nq = [q for q in qs if q > p]  # query at p sees pre-push obs
            row["r"] = (nq[0] + D - p) if nq else r["steps"] - p
            row["tc"] = (tc - p) if tc is not None else None
            row["late"] = row["tc"] is not None and row["tc"] < row["r"]
        out.append(row)
    return out

def km(ev):  # ev: list of (time, event) -> F(x) function
    ev = sorted(ev); n = len(ev); S = 1.0; steps = []
    i = 0
    while i < n:
        t = ev[i][0]; d = sum(1 for x in ev[i:] if x[0] == t and x[1]); k = sum(1 for x in ev[i:] if x[0] == t)
        S *= 1 - d / (n - i); steps.append((t, 1 - S)); i += k
    def F(x):
        v = 0.0
        for t, f in steps:
            if t <= x: v = f
        return v
    return F

def predict(fit_rows, base_rows):
    hap = [x for x in fit_rows if x["hap"]]
    if not hap: return None
    late = [x for x in hap if x["late"]]; ok = [x for x in hap if not x["late"]]
    S_ok = np.mean([x["s"] for x in ok]) if ok else float("nan")
    S_late = np.mean([x["s"] for x in late]) if late else float("nan")
    rho = min(1.0, S_late / S_ok) if ok and late and S_ok > 0 else float("nan")
    F = km([(x["tc"] if x["late"] else x["r"], x["late"]) for x in hap])
    pi = np.mean([x["hap"] for x in base_rows]) if base_rows else float("nan")
    rb = [x["r"] for x in base_rows if x["hap"]]
    mF = np.mean([F(r) for r in rb]) if rb else np.mean([F(r) for r in range(D, D + H)])
    k = pi * S_ok * (1 - rho)
    return dict(S_ok=S_ok, S_late=S_late, rho=rho, pi=pi, Fd=F(D), Fmean=mF, Fwin=F(D + H - 1) - F(D),
                G=k * (mF - F(D)), bound=k * (F(D + H - 1) - F(D)), F=F, nlate=len(late), nhap=len(hap))

R = {n: rows(n) for n in FIT + ["oracle_t0", "randtrig"]}
print(f"# deadline model  root={ROOT}  d={D}  base={BASE}  fit runs={FITUSE}")
print("| run | n | push happened | succ all pushed | succ (happened) | late (T_c<r) | median T_c (late) | mean grasp attempts |")
print("|---|---|---|---|---|---|---|---|")
for n, X in R.items():
    if not X: print(f"| {n} | 0 | - | - | - | - | - | - |"); continue
    h = [x for x in X if x["hap"]]; lt = [x["tc"] for x in h if x["late"]]
    pc = lambda v: f"{100*np.mean(v):.1f}%" if len(v) else "-"
    print(f"| {n} | {len(X)} | {len(h)} | {pc([x['s'] for x in X])} | {pc([x['s'] for x in h])} | {len(lt)}/{len(h)} | "
          f"{np.median(lt) if lt else '-'} | {np.mean([x['nclose'] for x in X]):.2f} |")
fit = [x for n in FITUSE for x in R[n]]
P = predict(fit, R[BASE])
if P is None: sys.exit("no pushed episodes yet")
print(f"\n## measured from fixed-h runs only ({P['nhap']} push-happened eps, {P['nlate']} late)")
print(f"- S_ok = {P['S_ok']:.3f}   S_late = {P['S_late']:.3f}   rho = S_late/S_ok = {P['rho']:.3f}   pi (push happened, h24) = {P['pi']:.3f}")
print("- F(x)=P(T_c<=x) (Kaplan-Meier): " + "  ".join(f"F({x})={P['F'](x):.2f}" for x in sorted({0, 2, D, D + 4, D + 8, D + 12, D + H // 2, D + H - 1, D + 40})))
print(f"- window mass F(d+h-1)-F(d) = {P['Fwin']:.3f}   mean F(r) on h24 grid = {P['Fmean']:.3f}")
B = []
for _ in range(300):
    fb = [fit[i] for i in rng.integers(0, len(fit), len(fit))]
    bb = [R[BASE][i] for i in rng.integers(0, len(R[BASE]), len(R[BASE]))]
    q = predict(fb, bb)
    if q and np.isfinite(q["G"]): B.append((q["G"], q["bound"]))
B = np.array(B) if B else np.zeros((1, 2)) * np.nan
print(f"\n## PREDICTION (before looking at oracle) for oracle tau=0 vs {BASE}, pushed-cond eps")
print(f"- G_pred = {100*P['G']:+.1f} pp   90% CI [{100*np.nanpercentile(B[:,0],5):+.1f}, {100*np.nanpercentile(B[:,0],95):+.1f}]")
print(f"- upper bound pi*S_ok*(1-rho)*P(d<=T_c<d+h) = {100*P['bound']:.1f} pp   90% CI [{100*np.nanpercentile(B[:,1],5):.1f}, {100*np.nanpercentile(B[:,1],95):.1f}]")
print("\n## VERIFICATION (observed, pushed-cond eps)")
base = [x["s"] for x in R[BASE]]
for n in ["oracle_t0", "randtrig"]:
    o = [x["s"] for x in R[n]]
    if not o or not base: print(f"- {n}: no data"); continue
    g = np.mean(o) - np.mean(base); se = np.sqrt(np.var(o) / len(o) + np.var(base) / len(base))
    print(f"- {n}: {100*np.mean(o):.1f}% vs base {100*np.mean(base):.1f}%  -> observed gain {100*g:+.1f} pp  (±{100*1.645*se:.1f} pp 90%)  n={len(o)}/{len(base)}")
    bk = {x["key"]: x["s"] for x in R[BASE]}
    pd = [x["s"] - bk[x["key"]] for x in R[n] if x["key"] in bk]
    if len(pd) > 1 and R[n][0]["key"][0] is not None:
        print(f"  paired (same task/init): gain {100*np.mean(pd):+.1f} pp  (±{100*1.645*np.std(pd, ddof=1)/np.sqrt(len(pd)):.1f} pp 90%)  n={len(pd)}")
