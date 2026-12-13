"""Calibration and reporting for replan_gate runs. Needs numpy (+ matplotlib for plots); no Isaac Sim.

  python -m replan_gate.analyze calibrate --runs RUN_DIR [RUN_DIR ...] [--force_runs DIR ...] --out calib.json
  python -m replan_gate.analyze report    --runs RUN_DIR [RUN_DIR ...] --out REPORT_DIR [--baseline always]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np


# --------------------------------------------------------------------------- io
def read_csv(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def num(x, default=float("nan")) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def load_run(d: str) -> dict:
    meta_p = os.path.join(d, "run_meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    rel = read_csv(os.path.join(d, "releases.csv"))
    ms_p = os.path.join(d, "releases_ms.npy")
    ms = np.load(ms_p) if os.path.exists(ms_p) else None
    if ms is not None and len(ms) != len(rel):
        print(f"[analyze] WARNING {d}: {len(rel)} release rows vs {len(ms)} ms rows; dropping ms")
        ms = None
    st_p = os.path.join(d, "run_stats.npz")
    stats = dict(np.load(st_p)) if os.path.exists(st_p) else {}
    return {"dir": d, "meta": meta, "episodes": read_csv(os.path.join(d, "episodes.csv")), "releases": rel, "ms": ms, "stats": stats}


def recompute_dn(run: dict, scale_new: np.ndarray | None, channels: list[int] | None) -> np.ndarray:
    """d_n for every release of a run, re-normalised with a new per-channel scale."""
    rel = run["releases"]
    if run["ms"] is None or scale_new is None:
        return np.array([num(r["dn"]) for r in rel])
    scale_used = run["stats"].get("dn_scale_used")
    ms = run["ms"].astype(np.float64)
    if scale_used is not None:
        ms = ms * (np.asarray(scale_used) ** 2)  # back to raw squared differences
    ms = ms / (np.asarray(scale_new) ** 2)
    ch = channels if channels is not None else run["meta"].get("gate_cfg", {}).get("dn_channels")
    ch = list(range(ms.shape[1])) if ch is None else ch
    return np.sqrt(ms[:, ch].mean(axis=1))


# --------------------------------------------------------------------------- stats
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def auc_mann_whitney(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    vals, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# --------------------------------------------------------------------------- calibrate
def cmd_calibrate(args):
    runs = [load_run(d) for d in args.runs]
    # 1) per-channel action std from nominal executed actions
    s = sum((r["stats"].get("act_sum", 0) for r in runs), 0)
    sq = sum((r["stats"].get("act_sq", 0) for r in runs), 0)
    n = sum((float(r["stats"].get("act_n", 0)) for r in runs), 0.0)
    calib: dict = {}
    if n > 0:
        mean = s / n
        std = np.sqrt(np.maximum(sq / n - mean**2, 0.0))
        std = np.where(std < 1e-3, 1.0, std)  # constant channels (e.g. zero torso cmd) -> neutral scale
        calib["dn_scale"] = std.tolist()
    scale = np.asarray(calib["dn_scale"]) if "dn_scale" in calib else None
    channels = [int(c) for c in args.dn_channels.split(",")] if args.dn_channels else None
    for r in runs:
        channels = channels or r["meta"].get("gate_cfg", {}).get("dn_channels")
    if channels is not None:
        calib["dn_channels"] = channels

    # 2) d_n percentiles on nominal releases (with the new scale)
    dn_nom = []
    for r in runs:
        dn = recompute_dn(r, scale, channels)
        for row, v in zip(r["releases"], dn):
            if row["cond"] == "nominal" and int(row["alive"]) and int(row["K"]) > 0:
                dn_nom.append(v)
    dn_nom = np.asarray(dn_nom)
    if len(dn_nom):
        p50, p90, p99 = np.percentile(dn_nom, [50, 90, 99]).tolist()
        calib.update(dn_edges=[p50, p90, p99], dn_high=p90, dn_nominal_n=int(len(dn_nom)))
    # 3) hand closure range
    hs = np.concatenate([r["stats"]["hand_samples"] for r in runs if "hand_samples" in r["stats"]] or [np.zeros(0)])
    if len(hs):
        calib["hand_lo"], calib["hand_hi"] = np.percentile(hs, [5, 95]).tolist()
    # 4) trigger distance from first-contact wrist distance in nominal episodes
    cd = [num(e["contact_dist_m"]) for r in runs for e in r["episodes"] if e["cond"] == "nominal"]
    cd = np.asarray([c for c in cd if np.isfinite(c)])
    if len(cd):
        calib["contact_dist_median"] = float(np.median(cd))
        calib["trigger_dist"] = float(np.median(cd) + args.trigger_margin)
    # 5) simulated latency from measured fetch time
    fm = np.concatenate([r["stats"]["fetch_ms"] for r in runs if "fetch_ms" in r["stats"]] or [np.zeros(0)])
    if len(fm):
        calib["fetch_ms_median"] = float(np.median(fm))
        calib["delay"] = int(min(args.k, max(1, math.ceil(np.median(fm) / 20.0))))
    # 6) push force from a calib_force sweep
    if args.force_runs:
        by_f = defaultdict(list)
        for d in args.force_runs:
            for e in read_csv(os.path.join(d, "episodes.csv")):
                if int(e["pushed"]):
                    by_f[num(e["push_force_n"])].append(num(e["push_disp_m"]))
        table = {f: float(np.nanmedian(v)) for f, v in sorted(by_f.items())}
        calib["force_sweep_median_disp_m"] = {str(k): v for k, v in table.items()}
        lo, hi = args.target_disp
        ok = [f for f, dsp in table.items() if lo <= dsp <= hi]
        if ok:
            calib["push_force"] = float(min(ok))
        elif table:
            fs = np.array(list(table.keys()))
            ds = np.array(list(table.values()))
            calib["push_force"] = float(np.interp((lo + hi) / 2, ds, fs)) if np.all(np.diff(ds) > 0) else float(fs[np.argmin(abs(ds - (lo + hi) / 2))])
        print("[calibrate] force -> median displacement (m):", table)

    for kv in args.set:  # manual overrides, e.g. --set trigger_dist=0.34 push_mode=velocity
        k, v = kv.split("=", 1)
        try:
            calib[k] = json.loads(v)
        except json.JSONDecodeError:
            calib[k] = v
    calib["source_runs"] = args.runs
    with open(args.out, "w") as f:
        json.dump(calib, f, indent=2)
    print(json.dumps({k: v for k, v in calib.items() if k not in ("dn_scale", "dn_channels")}, indent=2))
    print(f"[calibrate] wrote {args.out}")


# --------------------------------------------------------------------------- report
def cmd_report(args):
    os.makedirs(args.out, exist_ok=True)
    runs = [load_run(d) for d in args.runs]
    eps = [e for r in runs for e in r["episodes"]]
    known = ["chunk", "always", "crossfade", "threshold", "qgate", "qgate_nodn"]
    methods = sorted({e["method"] for e in eps}, key=lambda m: (known.index(m) if m in known else 99, m))
    conds = sorted({e["cond"] for e in eps})
    lines = ["# Results\n"]
    summary_rows = []

    lines.append("## Per method and condition\n")
    lines.append("| method | cond | n | success (95% CI) | lifted | drop | fall | timeout | recovered / pushed | recovery s (median) | jerk | switches/ep | queries/ep |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in conds:
        for m in methods:
            E = [e for e in eps if e["method"] == m and e["cond"] == c]
            if not E:
                continue
            n = len(E)
            k = sum(int(e["success"]) for e in E)
            p, lo, hi = wilson(k, n)
            pushed = [e for e in E if int(e["pushed"])]
            rec = sum(int(e["recovered"]) for e in pushed)
            rs = [num(e["recovery_s"]) for e in pushed if int(e["recovered"])]
            cnt = defaultdict(int)
            for e in E:
                cnt[e["outcome"]] += 1
            jerk = np.nanmean([num(e["jerk_mean"]) for e in E])
            sw = np.mean([num(e["n_switch"]) for e in E])
            # queries per episode ~ fetch calls per batch (batched over envs)
            q = np.mean([num(e["n_fetch"]) for e in E])
            row = dict(method=m, cond=c, n=n, success=k, p=p, lo=lo, hi=hi, lifted=sum(int(e["lifted"]) for e in E),
                       drop=cnt["drop"], fall=cnt["fall"], timeout=cnt["timeout"], pushed=len(pushed), recovered=rec,
                       recovery_median_s=float(np.median(rs)) if rs else float("nan"), jerk=jerk, switches=sw, queries=q)
            summary_rows.append(row)
            lines.append(
                f"| {m} | {c} | {n} | {k}/{n} = {p:.2f} [{lo:.2f}, {hi:.2f}] | {row['lifted']} | {cnt['drop']} | {cnt['fall']} | "
                f"{cnt['timeout']} | {rec}/{len(pushed)} | {row['recovery_median_s']:.2f} | {jerk:.4f} | {sw:.1f} | {q:.0f} |"
            )

    # disturbance size: peak and residual displacement (does it last?), time to first hand contact
    if any("resid_disp_25_m" in e for e in eps):
        lines.append("\n## Disturbance size (pushed episodes)\n")
        lines.append("Box displacement from its position at onset: peak within 0.5 s, and residual 0.5 s / 1.0 s after "
                     "onset (median [IQR], cm). Contact = first time the hands move the box (s after onset).\n")
        lines.append("| method | cond | mode | pushed | peak | residual +0.5 s | residual +1.0 s | contact after onset, s |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for c in conds:
            for m in methods:
                P = [e for e in eps if e["method"] == m and e["cond"] == c and int(e["pushed"])]
                if not P:
                    continue

                def q(vals):
                    v = np.asarray([x for x in vals if np.isfinite(x)])
                    if not len(v):
                        return "–"
                    a, b, cc = np.percentile(v, [25, 50, 75])
                    return f"{b:.2f} [{a:.2f}, {cc:.2f}]"

                ct = [(num(e.get("contact_t", -1)) - num(e["onset"])) / 50.0 for e in P if num(e.get("contact_t", -1)) >= 0]
                lines.append(
                    f"| {m} | {c} | {P[0].get('push_mode', '?')} | {len(P)} | {q([100 * num(e['push_disp_m']) for e in P])} | "
                    f"{q([100 * num(e.get('resid_disp_25_m')) for e in P])} | {q([100 * num(e.get('resid_disp_50_m')) for e in P])} | "
                    f"{q(ct)} |"
                )

    # paired differences vs baseline(s)
    key = lambda e: (e["cond"], e["seed"], e["env"])  # noqa: E731
    for base in args.baseline:
        lines.append(f"\n## Paired success difference vs `{base}` (same seed and env slot)\n")
        lines.append("| method | cond | pairs | mean diff (95% bootstrap CI) |")
        lines.append("|---|---|---|---|")
        base_map = {key(e): int(e["success"]) for e in eps if e["method"] == base}
        for c in conds:
            for m in methods:
                if m == base:
                    continue
                d = np.array([int(e["success"]) - base_map[key(e)] for e in eps if e["method"] == m and e["cond"] == c and key(e) in base_map], dtype=float)
                if len(d):
                    mu, lo, hi = bootstrap_mean_ci(d)
                    lines.append(f"| {m} | {c} | {len(d)} | {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] |")

    # d_n detection analysis
    calib = json.load(open(args.calib)) if args.calib and os.path.exists(args.calib) else {}
    scale = np.asarray(calib["dn_scale"]) if "dn_scale" in calib else None
    chans = calib.get("dn_channels")
    W = args.window
    pos, neg_phase, neg_all = [], [], []
    curves = {"push": defaultdict(list), "nominal": defaultdict(list)}
    first_det = []
    thr = calib.get("dn_edges", [None, None, None])[-1]
    for r in runs:
        if r["meta"].get("own_args", {}).get("method") not in args.auc_methods:
            continue
        dn = recompute_dn(r, scale, chans)
        delay = int(r["meta"].get("gate_cfg", {}).get("delay", 0))
        per_ep = defaultdict(list)
        for row, v in zip(r["releases"], dn):
            if int(row["K"]) == 0 or not int(row["alive"]):
                continue
            onset, tq = int(row["onset"]), int(row["t_query"])
            rel_t = tq - onset if onset >= 0 else None
            if row["cond"] == "nominal":
                neg_all.append(v)
            if onset >= 0 and rel_t is not None and -50 <= rel_t <= 75:
                curves["push" if int(row["push_applied"]) else "nominal"][rel_t // 4 * 4].append(v)
            if onset >= 0 and 1 <= rel_t <= W:
                (pos if int(row["push_applied"]) else neg_phase).append(v)
            if int(row["push_applied"]) and onset >= 0 and rel_t is not None and rel_t >= 1:
                per_ep[(row["batch"], row["env"])].append((rel_t + delay, v))  # usable only after release
        if thr is not None:
            for _, seq in per_ep.items():
                hits = [rt for rt, v in sorted(seq) if v > thr]
                first_det.append(hits[0] if hits else np.inf)
    lines.append(f"\n## Plan-change signal d_n as a push detector (methods: {', '.join(args.auc_methods)})\n")
    lines.append(f"- Positives: releases whose query image is 1–{W} steps after a real push onset (n={len(pos)}).")
    lines.append(f"- Phase-matched negatives: same window after the *virtual* onset in nominal runs (n={len(neg_phase)}).")
    lines.append(f"- **AUC (phase-matched): {auc_mann_whitney(np.array(pos), np.array(neg_phase)):.3f}**; "
                 f"AUC vs all nominal releases: {auc_mann_whitney(np.array(pos), np.array(neg_all)):.3f}")
    if first_det:
        fd = np.array(first_det, dtype=float)
        det = fd[np.isfinite(fd)]
        lines.append(f"- Detection (d_n > nominal p99 = {thr:.3f}): {len(det)}/{len(fd)} pushed episodes; "
                     f"median latency {np.median(det) * 20 if len(det) else float('nan'):.0f} ms after onset.")
    lines.append("- Reference: the arm-tracking / finger / age features used in the previous design do not change before contact, "
                 "so they carry no information in this window by construction.")

    # per-method d_n detection table (every method that logs plan releases)
    lines.append("\n### d_n push detection per method (phase-matched AUC, window 1–%d steps after onset)\n" % W)
    lines.append("| method | positives | negatives | AUC |")
    lines.append("|---|---|---|---|")
    by_method = defaultdict(lambda: ([], []))
    for r in runs:
        label = r["episodes"][0]["method"] if r["episodes"] else r["meta"].get("own_args", {}).get("method", "?")
        dn = recompute_dn(r, scale, chans)
        for row, v in zip(r["releases"], dn):
            if int(row["K"]) == 0 or not int(row["alive"]):
                continue
            onset, tq = int(row["onset"]), int(row["t_query"])
            if onset >= 0 and 1 <= tq - onset <= W:
                by_method[label][0 if int(row["push_applied"]) else 1].append(v)
    for label, (p_, n_) in by_method.items():
        lines.append(f"| {label} | {len(p_)} | {len(n_)} | {auc_mann_whitney(np.array(p_), np.array(n_)):.3f} |")

    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    if summary_rows:
        with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    print("\n".join(lines))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[report] matplotlib not installed; skipping plots")
        return
    # success bars
    fig, axes = plt.subplots(1, max(1, len(conds)), figsize=(5 * max(1, len(conds)), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, conds):
        R = [r for r in summary_rows if r["cond"] == c]
        x = np.arange(len(R))
        ax.bar(x, [r["p"] for r in R], color="#4C72B0")
        ax.errorbar(x, [r["p"] for r in R], yerr=[[r["p"] - r["lo"] for r in R], [r["hi"] - r["p"] for r in R]], fmt="none", ecolor="k", capsize=3)
        ax.set_xticks(x, [r["method"] for r in R], rotation=30, ha="right")
        ax.set_title(f"{c}")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("delivery success (95% CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "success.png"), dpi=150)
    # d_n aligned to onset
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for lab, col in (("nominal", "#999999"), ("push", "#C44E52")):
        ks = sorted(curves[lab])
        if ks:
            med = [np.median(curves[lab][k]) for k in ks]
            q1 = [np.percentile(curves[lab][k], 25) for k in ks]
            q3 = [np.percentile(curves[lab][k], 75) for k in ks]
            t_ms = np.array(ks) * 20
            ax.plot(t_ms, med, color=col, label=f"{lab} (median)")
            ax.fill_between(t_ms, q1, q3, color=col, alpha=0.2)
    if thr is not None:
        ax.axhline(thr, ls="--", color="k", lw=0.8, label="nominal p99")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("query time relative to push onset (ms)")
    ax.set_ylabel("d_n (normalised)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "dn_vs_onset.png"), dpi=150)
    print(f"[report] wrote {args.out}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--force_runs", nargs="*", default=[])
    c.add_argument("--out", required=True)
    c.add_argument("--k", type=int, default=4)
    c.add_argument("--trigger_margin", type=float, default=0.08)
    c.add_argument("--target_disp", type=float, nargs=2, default=(0.02, 0.04))
    c.add_argument("--dn_channels", default=None, help="comma list of action channels for d_n (overrides the runs' meta)")
    c.add_argument("--set", nargs="*", default=[], help="key=value overrides written into calib.json")
    c.set_defaults(fn=cmd_calibrate)
    r = sub.add_parser("report")
    r.add_argument("--runs", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--baseline", nargs="+", default=["always"], help="one or more method labels to pair against")
    r.add_argument("--calib", default=None)
    r.add_argument("--window", type=int, default=25, help="steps after onset counted as 'post-push' for the AUC")
    r.add_argument("--auc_methods", nargs="+", default=["always"])
    r.set_defaults(fn=cmd_report)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
