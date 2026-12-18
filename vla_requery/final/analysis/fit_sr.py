#!/usr/bin/env python3
"""Reaction-time model S(r) from fixed-delay (d=4) eval logs, and predictions for the
oracle signal-quality sweep (CPU only, numpy only).

Usage: python fit_sr.py /scratch/tl5060/rtc_eval/full256/libero_object [--json out.json] [--tmax T]
  --tmax T : post-hoc shorter time limit. Episodes stop at success, so `steps` of a success is its
             success time; success counts only if steps <= T, pushes at t >= T are dropped.
             The policy does not see the remaining time, so this equals running with max_steps=T.

Reaction time r of a pushed episode = (first query time q > push time p; obs at p predates the push) + d - p,
i.e. steps from the push until a plan that has SEEN the push starts executing.
Query times are reconstructed exactly from the loop rules of rtc_eval.py
(fixed d=4, a new query is blocked while a chunk is pending):
    async / rtc : period P = h if h > d else d + 1        (rtc s=d -> P = 5)
    sync        : period P = h + d
    oracle / rand: async h24 grid, plus one forced query at trig_fired, grid restarts there.
Check: reconstructed #queries vs logged n_queries is printed per method.

Within one method, the push lands at a random phase of the query grid, so r varies
for reasons unrelated to the episode -> the slope of success vs r is identified
within method (natural experiment). Model (pushed episodes only):
    logit P(success) = a_method + c * [moderate] + b * f(r),   f(r) = r   or  log r
Predictions for the oracle sweep use the intercept of async_h8_fixed4 (same async
loop, no guidance) and the empirical push times of that run. The GAIN over the
h24 base is what the model really predicts; the absolute level depends on that
intercept assumption.
"""
import glob, json, math, os, re, sys
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
D = 4
H_BASE = 24
TMAX = int(sys.argv[sys.argv.index("--tmax") + 1]) if "--tmax" in sys.argv else 10**9
JSON_OUT = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else os.path.join(
    ROOT, "..", "sr_fit.json" if TMAX >= 10**9 else f"sr_fit_tmax{TMAX}.json")
RAND_LO, RAND_HI = 10, 150
TAUS = [0, 8, 16]
NBOOT = 300
rng = np.random.default_rng(0)


def load(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def spec_of(name):
    """-> (kind, h) or None. kind in sync/async/oracle/rand. Only fixed d=4 runs."""
    if "adapt" in name or "rtcq" in name:
        return None
    if name.startswith("oracle_t"):
        return ("oracle", H_BASE)
    if name.startswith("randtrig"):
        return ("rand", H_BASE)
    if "fixed4" not in name:
        return None
    m = re.match(r"(sync|async|rtc)_h(\d+)", name)
    if not m:
        return None
    return ("sync" if m.group(1) == "sync" else "async", int(m.group(2)))


def query_times(kind, h, steps, trig=None):
    """Query start times in [0, steps), replaying the rtc_eval.py loop rules (fixed d=D):
    query if (t >= next_q or forced trigger due) and no chunk is pending; a chunk queried
    at q is pending through step q+D (activation happens after the query check)."""
    qs, next_q, fired = [], 0, False
    for t in range(steps):
        trig_now = trig is not None and not fired and t >= trig
        blocked = bool(qs) and t <= qs[-1] + D
        if (t >= next_q or trig_now) and not blocked:
            if trig_now:
                fired = True
            qs.append(t)
            next_q = t + (h + D if kind == "sync" else max(h, D, 1))
    return qs


def reaction(qs, p):
    nxt = [q for q in qs if q > p]  # query at p sees pre-push obs
    return (nxt[0] + D - p) if nxt else None


# ---------------- load
data = {}   # name -> list of (success, moderate, r, p)
qcheck = {}
for path in sorted(glob.glob(os.path.join(ROOT, "*", "eval_log.jsonl"))):
    name = os.path.basename(os.path.dirname(path))
    sp = spec_of(name)
    if sp is None:
        continue
    kind, h = sp
    recs = load(path)
    rows, ok, tot = [], 0, 0
    for r in recs:
        trig = r.get("trig_fired") if kind in ("oracle", "rand") else None
        qs = query_times(kind, h, r["steps"], trig)
        tot += 1
        ok += int(len(qs) == r.get("n_queries"))
        pert = r.get("perturb") or {}
        p = pert.get("t")
        if r.get("cond") == "none" or p is None or p >= TMAX:
            continue
        rt = reaction(qs, p)
        if rt is None:
            continue
        rows.append((float(bool(r["success"]) and r["steps"] <= TMAX), float(r["cond"] == "moderate"), float(rt), float(p)))
    if rows:
        data[name] = rows
        qcheck[name] = (ok, tot)

FIT_NAMES = [n for n in data if spec_of(n)[0] in ("sync", "async") and len(data[n]) >= 30]
if "async_h8_fixed4" not in FIT_NAMES:
    sys.exit("need async_h8_fixed4 in " + ROOT)
print(f"# root {ROOT}  tmax={TMAX if TMAX < 10**9 else 'off'}\n## query-time reconstruction check (episodes where #queries matches the log)")
for n in data:
    o, t = qcheck[n]
    print(f"- {n}: {o}/{t}  pushed eps={len(data[n])}  r range {min(x[2] for x in data[n]):.0f}-{max(x[2] for x in data[n]):.0f}")


# ---------------- logistic fit (IRLS, tiny ridge)
def design(names, rows_by, f):
    X, y = [], []
    for i, n in enumerate(names):
        for s, mod, r, _ in rows_by[n]:
            row = np.zeros(len(names) + 2)
            row[i] = 1.0
            row[-2] = mod
            row[-1] = f(r)
            X.append(row)
            y.append(s)
    return np.array(X), np.array(y)


def logit_fit(X, y, ridge=1e-3, it=50):
    w = np.zeros(X.shape[1])
    for _ in range(it):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        W = p * (1 - p) + 1e-9
        g = X.T @ (y - p) - ridge * w
        Hm = (X * W[:, None]).T @ X + ridge * np.eye(len(w))
        step = np.linalg.solve(Hm, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-(X @ w)))
    ll = float(np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
    return w, ll


FEATS = {"linear r": lambda r: r / 10.0, "log r": lambda r: math.log(r)}
sig = lambda z: 1 / (1 + np.exp(-z))
i_async = FIT_NAMES.index("async_h8_fixed4")
P_PUSH = [x[3] for x in data["async_h8_fixed4"]]
MOD = [x[1] for x in data["async_h8_fixed4"]]


def r_targets(p, kind, h=H_BASE, tau=None, trig=None):
    steps = int(p) + 200
    if kind == "oracle":
        trig = p + max(tau, 1)
    qs = query_times("async", h, steps, None) if kind == "fixed" else query_times("oracle", h, steps, trig)
    return reaction(qs, p)


rr = np.random.default_rng(1)
# push phase relative to the query grid differs between runs, so average over all phases:
# shift every empirical push time by j = 0..47 (48 = lcm of 8, 16, 24)
PJ = [(p + j, m) for p, m in zip(P_PUSH, MOD) for j in range(48)]
TARGETS = {"async h8 (check)": [r_targets(p, "fixed", h=8) for p, _ in PJ],
           "async h16": [r_targets(p, "fixed", h=16) for p, _ in PJ],
           "async h24 base": [r_targets(p, "fixed") for p, _ in PJ]}
for tau in TAUS:
    TARGETS[f"oracle tau={tau}"] = [r_targets(p, "oracle", tau=tau) for p, _ in PJ]
TARGETS["random trigger"] = [r_targets(p, "rand", trig=int(rr.integers(RAND_LO, RAND_HI + 1))) for p, _ in PJ]
TARGETS = {k: np.array(v, float) for k, v in TARGETS.items()}
MODV = np.array([m for _, m in PJ], float)


def predict(w, f, key):
    fr = np.array([f(r) for r in TARGETS[key]])
    return float(np.mean(sig(w[i_async] + w[-2] * MODV + w[-1] * fr)))


out = {"fit_methods": FIT_NAMES, "models": {}}
print(f"\n## fit on pushed episodes of {len(FIT_NAMES)} methods: {', '.join(FIT_NAMES)}")
for fname, f in FEATS.items():
    X, y = design(FIT_NAMES, data, f)
    w, ll = logit_fit(X, y)
    k = X.shape[1]
    boots = []
    for _ in range(NBOOT):
        bs = {n: [data[n][j] for j in rng.integers(0, len(data[n]), len(data[n]))] for n in FIT_NAMES}
        Xb, yb = design(FIT_NAMES, bs, f)
        wb, _ = logit_fit(Xb, yb)
        boots.append(wb)
    boots = np.array(boots)
    lo, hi = np.percentile(boots[:, -1], [5, 95])
    print(f"\n### model: logit = a_m + c*moderate + b*{fname}{'/10' if fname == 'linear r' else ''}   "
          f"(AIC {2 * k - 2 * ll:.1f}, n={len(y)})")
    print(f"- slope b = {w[-1]:+.3f}  90% CI [{lo:+.3f}, {hi:+.3f}]   moderate c = {w[-2]:+.2f}")
    print("- S(r) for async intercept, mild / moderate:  " + "  ".join(
        f"r={r}: {100 * sig(w[i_async] + w[-1] * f(r)):.0f}/{100 * sig(w[i_async] + w[-2] + w[-1] * f(r)):.0f}"
        for r in (4, 8, 12, 16, 20, 28, 40)))
    print("| target (d=4, pushed eps) | mean r | pred success % | 90% CI | gain vs h24 base pp | 90% CI |")
    print("|---|---|---|---|---|---|")
    mres = {"slope": float(w[-1]), "slope_ci": [float(lo), float(hi)], "aic": 2 * k - 2 * ll,
            "w": w.tolist(), "curve": {}, "pred": {}}
    for r in range(4, 61):
        mres["curve"][r] = [float(sig(w[i_async] + w[-1] * f(r))), float(sig(w[i_async] + w[-2] + w[-1] * f(r)))]
    for key in TARGETS:
        pv = predict(w, f, key)
        pb = np.array([predict(wb, f, key) for wb in boots])
        gb = pb - np.array([predict(wb, f, "async h24 base") for wb in boots])
        g = pv - predict(w, f, "async h24 base")
        print(f"| {key} | {np.mean(TARGETS[key]):.1f} | {100 * pv:.1f} | {100 * np.percentile(pb, 5):.1f}-{100 * np.percentile(pb, 95):.1f} "
              f"| {100 * g:+.1f} | {100 * np.percentile(gb, 5):+.1f} to {100 * np.percentile(gb, 95):+.1f} |")
        mres["pred"][key] = {"mean_r": float(np.mean(TARGETS[key])), "succ": pv, "ci": [float(np.percentile(pb, 5)), float(np.percentile(pb, 95))],
                             "gain": g, "gain_ci": [float(np.percentile(gb, 5)), float(np.percentile(gb, 95))]}
    out["models"][fname] = mres

# ---------------- within-method raw check: success vs r (below / above median r)
print("\n## raw check: pushed-episode success by r (within method, split at median r)")
print("| method | n | median r | succ% r<=med | succ% r>med |")
print("|---|---|---|---|---|")
out["raw"] = {}
for n in data:
    rs = np.array([x[2] for x in data[n]]); ss = np.array([x[0] for x in data[n]])
    med = float(np.median(rs))
    a, b = ss[rs <= med], ss[rs > med]
    print(f"| {n} | {len(rs)} | {med:.0f} | {100 * a.mean():.1f} (n={len(a)}) | "
          f"{(100 * b.mean()) if len(b) else float('nan'):.1f} (n={len(b)}) |")
    out["raw"][n] = {"n": len(rs), "succ": float(ss.mean()), "mean_r": float(rs.mean()),
                     "rs": rs.tolist(), "ss": ss.tolist(), "mod": [x[1] for x in data[n]]}

# ---------------- observed oracle-sweep results (if already run)
obs = [n for n in data if spec_of(n)[0] in ("oracle", "rand") or n == "async_h24_fixed4"]
if obs:
    print("\n## observed oracle sweep (pushed eps only)")
    for n in obs:
        rs = [x[2] for x in data[n]]
        print(f"- {n}: succ {100 * np.mean([x[0] for x in data[n]]):.1f}% (n={len(rs)}), mean r {np.mean(rs):.1f}")
json.dump(out, open(JSON_OUT, "w"))
print(f"\nwrote {os.path.abspath(JSON_OUT)}")
