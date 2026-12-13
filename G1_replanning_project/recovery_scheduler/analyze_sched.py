"""Results table for the recovery + Q-scheduler runs (plain Python, no numpy).

  python3 analyze_sched.py [--sched ~/eval/replan_recovery_scheduler] [--rec ~/eval/replan_recovery]

Baselines come from last night's recovery runs (same code, same held-out seeds 1000-1007, 36 s limit):
  NVIDIA default           = eval_base36_chunk (+ _s1004)   shipped GR00T, no recovery
  NVIDIA default + recovery = eval_rec_chunk (+ _s1004)
Tonight (scheduler code): eval_fix8/16/50 (fixed period before the lift, 50 after) and eval_qs<X>[_nom|_early].
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import Counter, defaultdict


def rows_of(*paths):
    out = []
    for p in paths:
        f = os.path.join(p, "episodes.csv")
        if os.path.exists(f):
            out += list(csv.DictReader(open(f)))
    return out


def cell(rows, cond):
    r = [x for x in rows if x["cond"] == cond]
    if not r:
        return None
    n = len(r)
    s36 = sum(int(x["success"]) for x in r)
    s30 = sum(int(x.get("success_30s", x["success"])) for x in r)
    oc = Counter(x["outcome"] for x in r)
    seeds = sorted({int(x["seed"]) for x in r})
    return {"n": n, "s30": s30, "s36": s36, "oc": oc, "seeds": f"{seeds[0]}-{seeds[-1]}" if seeds else ""}


def fmt(c):
    return "-" if c is None else f"{c['s30']}/{c['n']} / {c['s36']}/{c['n']}"


def fails(c):
    if c is None:
        return "-"
    return ", ".join(f"{k} {v}" for k, v in sorted(c["oc"].items()) if k != "success") or "none"


def fisher_two_sided(a, b, c, d):
    """2x2 table [[a, b], [c, d]]; two-sided Fisher exact p-value."""
    n1, n2, k = a + b, c + d, a + c
    tot = math.comb(n1 + n2, k)

    def p(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / tot

    p0 = p(a)
    lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-9)))


def decisions(paths, cond="push"):
    cnt = Counter()
    by_t = defaultdict(Counter)
    for p in paths:
        f = os.path.join(p, "sched.csv")
        if not os.path.exists(f):
            continue
        for x in csv.DictReader(open(f)):
            if x["cond"] != cond:
                continue
            per = int(x["period"])
            cnt[per] += 1
            ts = int(x["tsince"])
            by_t["<1 s" if ts < 50 else ("1-3 s" if ts < 150 else ">3 s")][per] += 1
    return cnt, by_t


def pct(c):
    n = sum(c.values())
    return "-" if not n else " / ".join(f"{100 * c[p] / n:.0f}%" for p in (8, 16, 50)) + f" (n={n})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sched", default=os.path.expanduser("~/eval/replan_recovery_scheduler"))
    ap.add_argument("--rec", default=os.path.expanduser("~/eval/replan_recovery"))
    a = ap.parse_args()
    S = lambda n: os.path.join(a.sched, n)  # noqa: E731
    R = lambda n: os.path.join(a.rec, n)  # noqa: E731

    systems = [
        ("NVIDIA default (shipped GR00T), last night", rows_of(R("eval_base36_chunk"), R("eval_base36_chunk_s1004"))),
        ("NVIDIA default + recovery, last night", rows_of(R("eval_rec_chunk"), R("eval_rec_chunk_s1004"))),
        ("NVIDIA default + recovery, re-run tonight", rows_of(S("eval_rerun_rec_chunk"))),
        ("Recovery + fixed period 50 (scheduler code, never switches early)", rows_of(S("eval_fix50"), S("eval_fix50_nom"))),
        ("Recovery + fixed period 16 before the lift", rows_of(S("eval_fix16"))),
        ("Recovery + fixed period 8 before the lift", rows_of(S("eval_fix8"))),
    ]
    tags = sorted({os.path.basename(p)[len("eval_qs"):] for p in glob.glob(S("eval_qs?"))})
    ours_all = []
    for t in tags:
        r = rows_of(S(f"eval_qs{t}"), S(f"eval_qs{t}_s1004"), S(f"eval_qs{t}_nom"))
        ours_all += r
        systems.append((f"Ours: recovery + trained scheduler {t}", r))
    if len(tags) > 1:
        systems.append((f"**Ours, all {len(tags)} trained schedulers pooled**", ours_all))
    for t in sorted({os.path.basename(p)[len("eval_qs"):-len("_early")] for p in glob.glob(S("eval_qs?_early"))}):
        systems.append((f"Ours, scheduler {t} after ~half its training (early check)", rows_of(S(f"eval_qs{t}_early"))))

    print("| System | Box moved 15 cm: within 30 s / 36 s | moved: failures | Box not moved: within 30 s / 36 s |")
    print("|---|---|---|---|")
    for name, rows in systems:
        if not rows:
            continue
        m, nm = cell(rows, "push"), cell(rows, "nominal")
        print(f"| {name} | {fmt(m)} | {fails(m)} | {fmt(nm)} |")
    print()

    base = cell(systems[1][1], "push")
    print("Moved box, 36 s, two-sided Fisher exact test against NVIDIA default + recovery "
          f"({base['s36']}/{base['n']}):" if base else "")
    for name, rows in systems[2:]:
        if name.startswith("NVIDIA"):
            continue
        m = cell(rows, "push")
        if m and base:
            p = fisher_two_sided(m["s36"], m["n"] - m["s36"], base["s36"], base["n"] - base["s36"])
            print(f"- {name}: {m['s36']}/{m['n']} ({100 * m['s36'] / m['n']:.0f}% vs {100 * base['s36'] / base['n']:.0f}%), p = {p:.2f}")
    print()

    print("Periods chosen before the lift on the moved-box test episodes (8 / 16 / 50):")
    for t in tags:
        c, bt = decisions([S(f"eval_qs{t}"), S(f"eval_qs{t}_s1004")])
        print(f"- scheduler {t}: {pct(c)}; by time since GR00T took over: "
              + "; ".join(f"{k}: {pct(bt[k])}" for k in ("<1 s", "1-3 s", ">3 s") if k in bt))
    for t in tags:
        c, _ = decisions([S(f"train_{t}")])
        if c:
            print(f"- training run {t} (with exploration): {pct(c)}")


if __name__ == "__main__":
    main()
