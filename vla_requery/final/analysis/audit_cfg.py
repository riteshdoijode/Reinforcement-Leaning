"""Config audit of every result dir (CPU, a few seconds). Does each run's logged config match its name/tag,
are episodes complete without duplicates, are paired runs really paired (same task/init/cond per ep AND
same push draw), does the oracle fire when it should, and is the camera 256 px everywhere.
Usage: python audit_cfg.py [ROOT=$SCRATCH/rtc_eval]   -> prints a compact report (only problems + one line per dir)."""
import glob, json, os, re, sys
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/tl5060/rtc_eval"


def ids(s):
    out = []
    for p in str(s).split(","):
        if "-" in p:
            a, b = p.split("-"); out += range(int(a), int(b) + 1)
        elif p:
            out.append(int(p))
    return out


def load(d):
    recs = []
    f = os.path.join(d, "eval_log.jsonl")
    if os.path.exists(f):
        for l in open(f):
            if l.strip():
                try:
                    recs.append(json.loads(l))
                except Exception:
                    recs.append({"_bad": 1})
    meta = {}
    m = os.path.join(d, "meta.json")
    if os.path.exists(m):
        meta = json.load(open(m))
    return recs, meta


DEF = dict(oracle_tau=-1, rand_trigger=0, oracle_miss=0.0, fa_rate=0.0, pt_sigma=0.0, lidar_sigma=0.0,
           adapt_thr=0.0, run_seed=777)


def expect_verify(tag, run):
    e = dict(DEF, conditions="strong", method="async", h=24, res=256)
    suite = "libero_object"
    t = tag
    for s in ("spatial", "goal"):
        if t.startswith(s + "_"):
            suite, t = "libero_" + s, t[len(s) + 1:]
    m = re.match(r"d(\d+)_td(\d+)([bc]?)$", t)
    if m is None:
        return None, suite
    dn, td, rep = m.groups()
    e["delay"] = "zero" if dn == "0" else f"fixed:{dn}"
    e["trigger_dist"] = int(td) / 100.0
    e["init_states"] = {"": "25-42", "b": "43-60", "c": "0-24"}[rep]
    mh = re.match(r"async_h(\d+)_", run)
    if mh:
        e["h"] = int(mh.group(1))
    mo = re.match(r"oracle_t(\d+)", run)
    if mo:
        e["oracle_tau"] = int(mo.group(1))
    if "_m50" in run: e["oracle_miss"] = 0.5
    if "_fa02" in run: e["fa_rate"] = 0.02
    if run == "randtrig": e["rand_trigger"] = 1
    mp = re.match(r"pt_s(\d+)", run)
    if mp: e["pt_sigma"] = int(mp.group(1)) / 1000.0
    ml = re.match(r"lidar_s(\d+)", run)
    if ml: e["lidar_sigma"] = int(ml.group(1)) / 1000.0
    md = re.match(r"div_thr(\d+)", run)
    if md: e.update(adapt_thr=int(md.group(1)) / 100.0, s_slow=24, s_fast=0)
    return e, suite


def expect_named(root, run):
    e = {"res": 256}
    m = re.match(r"(sync|async|rtc)_h(\d+)_(measured|fixed\d+|zero)", run)
    if m or run.startswith("oracle_t") or run == "randtrig":
        e.update(DEF)
    if m:
        e["method"], e["h"] = m.group(1), int(m.group(2))
        dl = m.group(3)
        e["delay"] = dl if dl in ("measured", "zero") else "fixed:" + dl[5:]
    mo = re.match(r"oracle_t(\d+)$", run)
    if mo: e.update(method="async", h=24, delay="fixed:4", oracle_tau=int(mo.group(1)))
    if run == "randtrig": e.update(method="async", h=24, delay="fixed:4", rand_trigger=1)
    mw = re.search(r"_w([\d.]+)", run)
    if mw: e["rtc_max_w"] = float(mw.group(1))
    if "strong" in root:
        e.update(conditions="strong", trigger_dist=0.03, init_states="25-33")
    else:
        e.setdefault("trigger_dist", 0.08)
        e.setdefault("init_states", "25,26,27")
    return e


def check(d, e, suite):
    recs, meta = load(d)
    a = meta.get("args", {})
    probs = []
    if not meta:
        probs.append("NO meta.json")
    for k, v in e.items():
        if k == "res":
            continue
        got = a.get(k)
        if got is None:
            continue
        if isinstance(v, float):
            ok = got is not None and abs(float(got) - v) < 1e-9
        elif k == "init_states":
            ok = ids(got) == ids(v)
        else:
            ok = str(got) == str(v)
        if not ok:
            probs.append(f"{k}={got} (expect {v})")
    if meta and meta.get("suite") not in (None, suite) and suite:
        probs.append(f"suite={meta.get('suite')}")
    mres = meta.get("res")
    if mres and not list(mres) == [256, 256]:
        probs.append(f"meta res={mres}")
    rs = sorted({r.get("res", 360) for r in recs if "_bad" not in r})
    if rs and not rs == [256]:
        probs.append(f"log res={rs}")
    bad = sum(1 for r in recs if "_bad" in r)
    if bad: probs.append(f"{bad} broken lines")
    recs = [r for r in recs if "_bad" not in r]
    eps = [r["ep"] for r in recs]
    dup = len(eps) - len(set(eps))
    if dup: probs.append(f"{dup} DUPLICATE eps")
    conds = (a.get("conditions") or "none,mild,moderate").split(",")
    n_exp = len(conds) * len(ids(a.get("init_states", "25,26,27"))) * 10
    if a.get("q_mode") == "train":
        n_exp = a.get("q_eps", 200)
    if len(set(eps)) < n_exp:
        probs.append(f"INCOMPLETE {len(set(eps))}/{n_exp}")
    # the logged (task, init, cond) must be what the ep index implies (same order as rtc_eval.py)
    if a.get("q_mode") in (None, "", "eval"):
        inits = ids(a.get("init_states", "25,26,27")); tasks = sorted({r["task"] for r in recs})
        if len(tasks) == 10:
            order = [(c, t, i) for c in conds for t in tasks for i in inits]
            wrong = sum(1 for r in recs if r["ep"] >= len(order) or not order[r["ep"]] == (r["cond"], r["task"], r["init"]))
            if wrong: probs.append(f"{wrong} eps with unexpected task/init/cond")
    errs = [r["perturb"].get("err") for r in recs if (r.get("perturb") or {}).get("err")]
    pushed = [r for r in recs if not r.get("cond") == "none"]
    hap = [r for r in pushed if (r.get("perturb") or {}).get("t") is not None]
    dm = sorted({r.get("d_mean") for r in recs if r.get("d_mean") is not None})
    dl = a.get("delay", "")
    if dl.startswith("fixed:") and dm and (min(dm) < int(dl[6:]) - 1e-6 or max(dm) > int(dl[6:]) + 1e-6):
        probs.append(f"d_mean {min(dm)}..{max(dm)} vs {dl}")
    if dl == "zero" and dm and max(dm) > 0:
        probs.append(f"d_mean>0 with zero delay")
    s = 100 * np.mean([r["success"] for r in recs]) if recs else float("nan")
    q = np.mean([r["n_queries"] for r in recs]) if recs else float("nan")
    info = (f"n={len(set(eps))} succ={s:.1f}% q/ep={q:.1f} push={len(hap)}/{len(pushed)}"
            + (f" err={len(errs)}({sorted(set(e[:40] for e in errs))[:2]})" if errs else "")
            + (f" d~{dm[0]:.1f}-{dm[-1]:.1f}" if dl == "measured" and dm else ""))
    return recs, probs, info, a


def pairing(base, other):
    bk = {r["ep"]: r for r in base}
    same_key = bad_key = same_draw = diff_draw = 0
    for r in other:
        b = bk.get(r["ep"])
        if b is None:
            continue
        if (b["task"], b["init"], b["cond"]) == (r["task"], r["init"], r["cond"]):
            same_key += 1
        else:
            bad_key += 1
        d1, d2 = (b.get("perturb") or {}).get("dist"), (r.get("perturb") or {}).get("dist")
        if d1 and d2:
            if abs(d1 - d2) < 1e-6:
                same_draw += 1
            else:
                diff_draw += 1
    return same_key, bad_key, same_draw, diff_draw


def oracle_timing(recs, tau):
    lag, nofire = [], 0
    for r in recs:
        p = (r.get("perturb") or {}).get("t")
        if p is None or (r.get("perturb") or {}).get("missed"):
            continue
        if r.get("trig_fired") is None:
            nofire += 1
        else:
            lag.append(r["trig_fired"] - p)
    if not lag:
        return f"oracle tau={tau}: no fires (nofire={nofire})"
    bad = sum(1 for x in lag if x < max(tau, 1))
    return (f"oracle tau={tau}: fire-push lag min={min(lag)} med={int(np.median(lag))} max={max(lag)}"
            f" | fired before p+max(tau,1): {bad} | pushed but no fire: {nofire}")


print(f"# CONFIG AUDIT  root={ROOT}")
nprob = 0
# ---------------- verify/<tag>/<run>
for tagdir in sorted(glob.glob(f"{ROOT}/verify/*")):
    tag = os.path.basename(tagdir)
    runs = sorted(n for n in os.listdir(tagdir) if os.path.isdir(os.path.join(tagdir, n)))
    print(f"\n## verify/{tag}")
    data = {}
    for run in runs:
        e, suite = expect_verify(tag, run)
        if e is None:
            print(f"- {run}: tag not parsed"); continue
        recs, probs, info, a = check(os.path.join(tagdir, run), e, suite)
        data[run] = (recs, a)
        flag = "OK " if not probs else "XX "
        if "stalebug" in run:
            flag = "-- (excluded) "
        elif probs:
            nprob += 1
        print(f"- {flag}{run}: {info}" + (" | " + "; ".join(probs) if probs else ""))
        if run.startswith("oracle_t") and "stalebug" not in run:
            print("    " + oracle_timing(recs, int(re.match(r"oracle_t(\d+)", run).group(1))))
    base = [r for r in data if re.match(r"async_h24_", r)]
    if base:
        B = data[base[0]][0]
        for run, (recs, a) in data.items():
            if run == base[0] or "stalebug" in run:
                continue
            sk, bk_, sd, dd = pairing(B, recs)
            if bk_ or dd:
                nprob += 1
                print(f"    XX pairing {run} vs {base[0]}: key mismatch {bk_}, push-draw mismatch {dd} (same {sd})")
        print(f"    pairing vs {base[0]}: checked {len(data) - 1} runs (only mismatches are printed)")
# ---------------- full256 / full256_strong
for sub in ("full256/libero_object", "full256_strong/libero_object"):
    rd = f"{ROOT}/{sub}"
    if not os.path.isdir(rd):
        continue
    print(f"\n## {sub}")
    data = {}
    for run in sorted(os.listdir(rd)):
        if not os.path.isdir(os.path.join(rd, run)):
            continue
        e = expect_named(sub, run)
        recs, probs, info, a = check(os.path.join(rd, run), e, "libero_object")
        data[run] = recs
        flag = "OK " if not probs else "XX "
        if "stalebug" in run:
            flag = "-- (excluded) "
        elif probs:
            nprob += 1
        extra = " ".join(f"{k}={a.get(k)}" for k in ("adapt_thr", "rtc_max_w", "oracle_tau", "rand_trigger", "q_mode") if a.get(k) not in (None, 0, 0.0, -1, "", 10.0))
        print(f"- {flag}{run}: {info} [{a.get('method')} h={a.get('h')} {a.get('delay')} td={a.get('trigger_dist')} {a.get('conditions')} init={a.get('init_states')} {extra}]"
              + (" | " + "; ".join(probs) if probs else ""))
        if run.startswith("oracle_t") and "stalebug" not in run:
            print("    " + oracle_timing(recs, int(re.match(r"oracle_t(\d+)", run).group(1))))
    ref = [r for r in data if r.startswith("async_h24_fixed4")] or [r for r in data if r.startswith("sync_h50_measured")]
    if ref:
        for run, recs in data.items():
            if run == ref[0] or "stalebug" in run:
                continue
            sk, bk_, sd, dd = pairing(data[ref[0]], recs)
            if bk_ or dd:
                print(f"    XX pairing {run} vs {ref[0]}: key mismatch {bk_}, push-draw mismatch {dd} (same {sd})")
        print(f"    pairing vs {ref[0]}: done (only mismatches printed)")

# ---------------- LIBERO init-state count (inits >= N wrap around: init % N)
print("\n## LIBERO init states per task")
try:
    from libero.libero import benchmark
    bd = benchmark.get_benchmark_dict()
    for s in ("libero_object", "libero_spatial", "libero_goal"):
        su = bd[s]()
        print(f"- {s}: {len(su.get_task_init_states(0))} init states (task 0)")
except Exception as ex:
    print(f"- could not load LIBERO: {repr(ex)}")
print(f"\n# dirs with problems: {nprob}")
