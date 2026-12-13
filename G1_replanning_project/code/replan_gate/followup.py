"""Follow-up analysis (2026-12-08): Test 1 lasting disturbance, Test 2 pure d_n trigger.

  python -m replan_gate.followup --eval ~/eval/replan --out ../results/followup

Writes <out>/report_lasting/ and <out>/report_push/ (full `analyze report` output for each test) and
<out>/summary.md (headline tables + d_n reaction analysis). If <out>/notes.md exists, its text (the
plain-language summary) is put at the top of summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from replan_gate.analyze import auc_mann_whitney, bootstrap_mean_ci, cmd_report, load_run, num, recompute_dn, wilson

# (run dir under --eval, CSV label, display name)
LASTING = [
    ("eval_lasting_chunk", "lasting_chunk", "M1 shipped"),
    ("eval_lasting_keeponly", "lasting_keeponly", "K keep-only"),
    ("eval_lasting_dntrig_T99", "lasting_dntrig_T99", "T99 keep-only + d_n > p99"),
    ("eval_lasting_dntrig_T90", "lasting_dntrig_T90", "T90 keep-only + d_n > p90"),
    ("eval_lasting_always", "lasting_always", "M2 always-switch"),
]
LASTPROX = [
    ("eval_lastprox_chunk", "lastprox_chunk", "M1 shipped"),
    ("eval_lastprox_keeponly", "lastprox_keeponly", "K keep-only"),
    ("eval_lastprox_T99", "lastprox_T99", "T99 keep-only + d_n > p99"),
]
PUSH = [
    ("eval_chunk", "chunk", "M1 shipped"),
    ("eval_keeponly", "keeponly", "K keep-only"),
    ("eval_dntrig_T99", "dntrig_T99", "T99 keep-only + d_n > p99"),
    ("eval_dntrig_T90", "dntrig_T90", "T90 keep-only + d_n > p90"),
    ("eval_threshold", "threshold", "M4 old threshold (d_n > p99 or age > 24)"),
]


def _present(evald, spec):
    return [(d, lab, name) for d, lab, name in spec if os.path.isfile(os.path.join(evald, d, "episodes.csv"))]


def _frac(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {p:.2f} [{lo:.2f}, {hi:.2f}]" if n else "–"


def headline(evald, spec, base_k, base_m1, push_name):
    """Success per condition, paired differences vs K and M1, switches per episode."""
    rows = []
    eps_by = {}
    for d, lab, name in spec:
        E = [e for e in load_run(os.path.join(evald, d))["episodes"] if e["method"] == lab]
        eps_by[lab] = E
    key = lambda e: (e["cond"], e["seed"], e["env"])  # noqa: E731
    out = [f"| Method | Nominal | {push_name} | Δ vs K ({push_name.lower()}) | Δ vs M1 ({push_name.lower()}) | "
           "Voluntary switches/ep (nom / dist) | Forced/ep |",
           "|---|---|---|---|---|---|---|"]
    for d, lab, name in spec:
        E = eps_by[lab]
        cells = []
        for c in ("nominal", "push"):
            C = [e for e in E if e["cond"] == c]
            cells.append(_frac(sum(int(e["success"]) for e in C), len(C)))
        diffs = []
        for base in (base_k, base_m1):
            bm = {key(e): int(e["success"]) for e in eps_by.get(base, [])}
            dd = np.array([int(e["success"]) - bm[key(e)] for e in E if e["cond"] == "push" and key(e) in bm], float)
            if lab == base or not len(dd):
                diffs.append("–")
            else:
                mu, lo, hi = bootstrap_mean_ci(dd)
                diffs.append(f"{mu:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        vol = [np.mean([num(e["n_switch"]) - num(e["n_forced"]) for e in E if e["cond"] == c] or [np.nan])
               for c in ("nominal", "push")]
        forced = np.mean([num(e["n_forced"]) for e in E]) if E else np.nan
        vol_s = "–" if lab.endswith("chunk") else f"{vol[0]:.1f} / {vol[1]:.1f}"
        forced_s = "–" if lab.endswith("chunk") else f"{forced:.1f}"
        out.append(f"| {name} | {cells[0]} | {cells[1]} | {diffs[0]} | {diffs[1]} | {vol_s} | {forced_s} |")
        rows.append(dict(label=lab, name=name))
    return out


def dn_reaction(evald, spec, calib, window=25):
    """d_n around the (virtual) onset: AUC per query time and pooled; and for d_n triggers, how often a voluntary
    switch happened in the window after onset (pushed vs nominal)."""
    scale = np.asarray(calib["dn_scale"])
    ch = calib["dn_channels"]
    lines = [f"| Method | AUC 1–{window} steps (pos/neg) | AUC 1–50 steps (pos/neg) | Placebo AUC, queries 0–25 steps "
             "*before* onset | AUC per query time after onset (steps: AUC) | Episodes with a mid-plan switch 1–25 steps "
             "after onset (dist / nominal) |",
             "|---|---|---|---|---|---|"]
    per_time_all = {}
    for d, lab, name in spec:
        r = load_run(os.path.join(evald, d))
        if not r["releases"]:
            continue
        dn = recompute_dn(r, scale, ch)
        pos, neg, pos50, neg50, pre_p, pre_n = [], [], [], [], [], []
        by_t = defaultdict(lambda: ([], []))
        vol_ep = {"push": set(), "nominal": set()}
        eps_ids = {"push": set(), "nominal": set()}
        for row, v in zip(r["releases"], dn):
            if not int(row["alive"]) or int(row["onset"]) < 0:
                continue
            c = "push" if int(row["push_applied"]) else "nominal"
            eid = (row["batch"], row["env"])
            eps_ids[c].add(eid)
            rel = int(row["t_query"]) - int(row["onset"])
            if int(row["switched"]) and not int(row["forced"]) and 1 <= rel <= 25:
                vol_ep[c].add(eid)
            if int(row["K"]) == 0:
                continue
            if 1 <= rel <= window:
                (pos if c == "push" else neg).append(v)
            if 1 <= rel <= 50:
                (pos50 if c == "push" else neg50).append(v)
            if -25 <= rel <= 0:  # before the disturbance: any difference here is chance (placebo check)
                (pre_p if c == "push" else pre_n).append(v)
            if -50 <= rel <= 100:
                by_t[rel][0 if c == "push" else 1].append(v)
        per_t = {t: auc_mann_whitney(np.array(p), np.array(n_)) for t, (p, n_) in sorted(by_t.items()) if p and n_}
        per_time_all[lab] = by_t
        ts = [t for t in per_t if 0 < t <= 50]
        # per-query-time AUC only when every episode has the same onset (time trigger): queries then share times
        pt = ", ".join(f"+{t}: {per_t[t]:.2f}" for t in ts) if len(ts) <= 8 else "– (onsets vary)"
        trig = "–"
        if "dntrig" in lab or lab.endswith(("_T90", "_T99")):
            trig = f"{len(vol_ep['push'])}/{len(eps_ids['push'])} / {len(vol_ep['nominal'])}/{len(eps_ids['nominal'])}"
        lines.append(f"| {name} | {auc_mann_whitney(np.array(pos), np.array(neg)):.2f} ({len(pos)}/{len(neg)}) | "
                     f"{auc_mann_whitney(np.array(pos50), np.array(neg50)):.2f} ({len(pos50)}/{len(neg50)}) | "
                     f"{auc_mann_whitney(np.array(pre_p), np.array(pre_n)):.2f} ({len(pre_p)}/{len(pre_n)}) | {pt} | {trig} |")
    return lines, per_time_all


def pooled_auc_ci(evald, spec, calib, lo=1, hi=25, n_boot=2000, seed=0):
    """Phase-matched AUC pooled over every run in `spec` that logs plan releases, with a 95% CI from a cluster
    bootstrap over episodes (releases of one episode are correlated)."""
    scale = np.asarray(calib["dn_scale"])
    ch = calib["dn_channels"]
    eps = {"push": defaultdict(list), "nominal": defaultdict(list)}
    for d, lab, _ in spec:
        r = load_run(os.path.join(evald, d))
        if not r["releases"]:
            continue
        dn = recompute_dn(r, scale, ch)
        for row, v in zip(r["releases"], dn):
            if int(row["K"]) == 0 or not int(row["alive"]) or int(row["onset"]) < 0:
                continue
            if lo <= int(row["t_query"]) - int(row["onset"]) <= hi:
                c = "push" if int(row["push_applied"]) else "nominal"
                eps[c][(lab, row["batch"], row["env"])].append(v)
    P, N = list(eps["push"].values()), list(eps["nominal"].values())
    if not P or not N:
        return float("nan"), float("nan"), float("nan"), 0, 0
    auc = auc_mann_whitney(np.concatenate(P), np.concatenate(N))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        bp = np.concatenate([P[i] for i in rng.integers(0, len(P), len(P))])
        bn = np.concatenate([N[i] for i in rng.integers(0, len(N), len(N))])
        boots.append(auc_mann_whitney(bp, bn))
    return auc, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(P), len(N)


def auc_by_window(evald, spec, calib, title):
    """Pooled AUC (with cluster-bootstrap CI) in successive windows of query time relative to onset."""
    rows = [f"| Query time after onset | {title} |", "|---|---|"]
    for lo, hi in ((-25, 0), (1, 25), (26, 50), (51, 75), (76, 100), (101, 150)):
        a, l, h, n1, n2 = pooled_auc_ci(evald, spec, calib, lo, hi, n_boot=1000)
        lab = f"{lo * 20} to {hi * 20} ms" + (" (placebo: before onset)" if hi <= 0 else "")
        rows.append(f"| {lab} | {a:.2f} [{l:.2f}, {h:.2f}] ({n1}/{n2} episodes) |")
    return rows


def disturbance(evald, spec):
    lines = ["| Method | pushed | peak, cm | residual +0.5 s, cm | residual +1.0 s, cm | hands touch the box, s after onset |",
             "|---|---|---|---|---|---|"]
    allp = []
    for d, lab, name in spec:
        P = [e for e in load_run(os.path.join(evald, d))["episodes"] if e["method"] == lab and e["cond"] == "push"
             and int(e["pushed"])]
        allp += P

        def q(v):
            v = np.asarray([x for x in v if np.isfinite(x)])
            if not len(v):
                return "–"
            a, b, c = np.percentile(v, [25, 50, 75])
            return f"{b:.2f} [{a:.2f}, {c:.2f}]"

        ct = [(num(e.get("contact_t", -1)) - num(e["onset"])) / 50 for e in P if num(e.get("contact_t", -1)) >= 0]
        lines.append(f"| {name} | {len(P)} | {q([100 * num(e['push_disp_m']) for e in P])} | "
                     f"{q([100 * num(e.get('resid_disp_25_m')) for e in P])} | {q([100 * num(e.get('resid_disp_50_m')) for e in P])} | "
                     f"{q(ct)} |")
    return lines, allp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="dir with eval_* runs and calib.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default=None)
    a = ap.parse_args()
    calib_p = a.calib or os.path.join(a.eval, "calib.json")
    calib = json.load(open(calib_p))
    os.makedirs(a.out, exist_ok=True)
    lasting = _present(a.eval, LASTING)
    lastprox = _present(a.eval, LASTPROX)
    push = _present(a.eval, PUSH)

    for spec, sub, bases in ((lasting, "report_lasting", ["lasting_keeponly", "lasting_chunk"]),
                             (lastprox, "report_lastprox", ["lastprox_keeponly", "lastprox_chunk"]),
                             (push, "report_push", ["keeponly", "chunk"])):
        if spec:
            cmd_report(SimpleNamespace(runs=[os.path.join(a.eval, d) for d, _, _ in spec], out=os.path.join(a.out, sub),
                                       baseline=bases, calib=calib_p, window=25, auc_methods=["threshold", "always"]))

    L = []
    notes = os.path.join(a.out, "notes.md")
    if os.path.exists(notes):
        L += [open(notes).read().rstrip(), ""]
    L += ["# Follow-up results: lasting disturbance and pure d_n trigger (2026-12-08)", "",
          "Held-out test seeds 1000–1003, 5 envs per batch, 20 episodes per condition and method, paired by seed "
          "(same initial states and disturbance directions). Success = box delivered to the bin; 95% Wilson CIs. "
          "Δ = paired success difference under the disturbance (95% bootstrap CI). Voluntary switch = adopting a new "
          "plan mid-plan; forced = at plan end (keep-only behaviour).", "",
          f"Thresholds from keep-only's own nominal d_n: T90 = p90 = 0.7685, T99 = p99 = 2.8981 (calib scale/channels).", ""]
    if lasting:
        L += ["## Test 1: lasting disturbance (box teleported 4 cm sideways at 0.5 s, hands still ~0.35 m away)", "",
              "### Success", ""] + headline(a.eval, lasting, "lasting_keeponly", "lasting_chunk", "Teleport")
        dl, _ = disturbance(a.eval, lasting)
        L += ["", "### Does the displacement last? (from the box position at onset)", ""] + dl
        rl, _ = dn_reaction(a.eval, lasting, calib)
        rl += ["", "**Pooled AUC by time window** (all controllers that log plans; first hand contact is a median "
               "1.5–1.9 s after the teleport):", ""] + auc_by_window(a.eval, lasting, calib, "AUC [95% CI]")
        au, al, ah, npe, nne = pooled_auc_ci(a.eval, lasting, calib)
        pu, pl, ph, _, _ = pooled_auc_ci(a.eval, lasting, calib, lo=-25, hi=0)
        L += ["", "### Does d_n react? (pushed vs phase-matched nominal: same time trigger, box not moved)", "",
              f"**Pooled over all controllers that log plans: AUC {au:.2f} (95% CI [{al:.2f}, {ah:.2f}], cluster bootstrap "
              f"over {npe} teleported / {nne} nominal episodes), queries 1–25 steps after onset. Placebo (queries 0–25 "
              f"steps before onset): {pu:.2f} [{pl:.2f}, {ph:.2f}].** AUC 0.5 = no better than chance.", "",
              "Queries happen every 8 steps, so 1–25 steps after onset = the 3 queries at +7, +15, +23 steps; under "
              "keep-only these compare the fresh plan against the plan computed before the disturbance.", ""] + rl
    if lastprox:
        L += ["", "## Test 1 variant: the same 4 cm teleport, triggered when a wrist comes within 0.40 m of the box", "",
              "### Success", ""] + headline(a.eval, lastprox, "lastprox_keeponly", "lastprox_chunk", "Teleport")
        dl, _ = disturbance(a.eval, lastprox)
        L += ["", "### Does the displacement last?", ""] + dl
        rl, _ = dn_reaction(a.eval, lastprox, calib)
        rl += ["", "**Pooled AUC by time window:**", ""] + auc_by_window(a.eval, lastprox, calib, "AUC [95% CI]")
        au, al, ah, npe, nne = pooled_auc_ci(a.eval, lastprox, calib)
        L += ["", "### Does d_n react? (phase-matched: same proximity trigger, box not moved)", "",
              f"**Pooled: AUC {au:.2f} (95% CI [{al:.2f}, {ah:.2f}], {npe} / {nne} episodes).**", ""] + rl
    if push:
        L += ["", "## Test 2: pure d_n trigger under the original push (1.0 m/s sideways, wrist within 0.34 m)", "",
              "### Success", ""] + headline(a.eval, push, "keeponly", "chunk", "Push")
        rl, _ = dn_reaction(a.eval, push, calib)
        au, al, ah, npe, nne = pooled_auc_ci(a.eval, push, calib)
        L += ["", "### d_n reaction", "",
              f"**Pooled: AUC {au:.2f} (95% CI [{al:.2f}, {ah:.2f}], {npe} / {nne} episodes).**", ""] + rl
    L += ["", "Full reports (per-condition outcome breakdown, every paired comparison, recovery times): "
          "`report_lasting/summary.md`, `report_lastprox/summary.md`, `report_push/summary.md`.", ""]
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
