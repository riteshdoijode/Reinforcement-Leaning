"""Report / presentation figures (PNG 300 dpi + PDF) from the saved results.

  python -m replan_gate.figures --results ../results --eval ~/eval/replan [--videos ~/eval/replan]

Palette: the dataviz reference palette (light mode), categorical slots in fixed order,
blue<->red diverging pair with a gray midpoint, recessive grid and axes.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

# ----------------------------------------------------------------------------- style
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"  # categorical slots 1-4 (fixed order)
DIV_NEG, DIV_MID, DIV_POS = "#257de0", "#efefef", "#ec4647"  # diverging blue <-> red, gray midpoint
NAMES = {
    "chunk": "M1 shipped",
    "keeponly": "K keep-only",
    "qgate_A": "P1 gate + d_n (A)",
    "qgate_B": "P2 gate + d_n (B)",
    "qgate_nodn": "P3 gate, no d_n",
    "threshold": "M4 d_n threshold",
    "crossfade": "M3 crossfade",
    "always": "M2 always-switch",
}
ORDER = ["chunk", "keeponly", "qgate_A", "qgate_B", "qgate_nodn", "threshold", "crossfade", "always"]


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2.0,
    })
    return plt


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    print("wrote", os.path.join(out, name + ".png"))


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0, c - h), min(1, c + h)


# ----------------------------------------------------------------------------- F1 success
def fig_success(plt, res, out):
    eps = {m: read_csv(os.path.join(res, "episodes", f"eval_{m}.csv")) for m in ORDER
           if os.path.exists(os.path.join(res, "episodes", f"eval_{m}.csv"))}
    methods = [m for m in ORDER if m in eps]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(methods))
    w = 0.38
    for j, (cond, col, lab) in enumerate((("nominal", S1, "No push"), ("push", S2, "Pre-contact push"))):
        ps, lo, hi, ns = [], [], [], []
        for m in methods:
            E = [e for e in eps[m] if e["cond"] == cond]
            k = sum(int(e["success"]) for e in E)
            p, l, h = wilson(k, len(E))
            ps.append(p); lo.append(p - l); hi.append(h - p); ns.append((k, len(E)))
        xs = x + (j - 0.5) * w
        ax.bar(xs, ps, w - 0.04, color=col, label=lab, edgecolor=SURF, linewidth=1.5, zorder=2)
        ax.errorbar(xs, ps, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=2.5, zorder=3)
        for xi, (k, n), p in zip(xs, ns, ps):
            ax.text(xi, -0.07, f"{k}/{n}", ha="center", va="top", fontsize=7, color=INK2)
    ax.set_xticks(x, [NAMES[m] for m in methods], rotation=18, ha="right")
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(-0.12, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.axvline(1.5, color=GRID, linewidth=1, linestyle="--")
    ax.axvline(4.5, color=GRID, linewidth=1, linestyle="--")
    ax.set_ylabel("Box delivered (95% Wilson CI)")
    ax.set_title("Delivery success on held-out test seeds (20 episodes per bar)", loc="left")
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig1_success")
    plt.close(fig)


# ----------------------------------------------------------------------------- F3 switching vs success
def fig_switch_vs_success(plt, res, out):
    rows = []
    for t in ("train_qgate_A", "train_qgate_B", "train_qgate_nodn"):
        rows += read_csv(os.path.join(res, "episodes", f"{t}.csv"))
    bins = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 200)]
    labels, rates, ns = [], [], []
    for lo, hi in bins:
        g = [r for r in rows if lo <= int(r["n_switch"]) - int(r["n_forced"]) < hi]
        if not g:
            continue
        labels.append(f"{lo}–{hi - 1}" if hi < 200 else f"≥{lo}")
        rates.append(sum(r["outcome"] == "success" for r in g) / len(g))
        ns.append(len(g))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(labels))
    ax.bar(x, rates, 0.6, color=S1, edgecolor=SURF, linewidth=1.5, zorder=2)
    for xi, n in zip(x, ns):
        ax.text(xi, -0.04, f"n={n}", ha="center", va="top", fontsize=8, color=INK2)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", pad=13)
    ax.set_ylim(-0.08, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Voluntary (mid-plan) switches per episode")
    ax.set_ylabel("Box delivered")
    ax.set_title("More mid-plan switching, fewer deliveries\n(all 360 training episodes of P1–P3)", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig3_switching_vs_success")
    plt.close(fig)


# ----------------------------------------------------------------------------- F4 training curves
def fig_training(plt, res, out):
    series = [("train_qgate_A", "P1 gate + d_n (seed A)", S1), ("train_qgate_B", "P2 gate + d_n (seed B)", S2),
              ("train_qgate_nodn", "P3 gate, no d_n", S3)]
    ref = {}
    for m in ("chunk", "keeponly"):
        p = os.path.join(res, "episodes", f"eval_{m}.csv")
        if os.path.exists(p):
            E = read_csv(p)
            ref[m] = sum(int(e["success"]) for e in E) / len(E)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True, gridspec_kw={"hspace": 0.18})
    for t, lab, col in series:
        R = read_csv(os.path.join(res, "episodes", f"{t}.csv"))
        succ = np.array([r["outcome"] == "success" for r in R], float)
        vol = np.array([int(r["n_switch"]) - int(r["n_forced"]) for r in R], float)
        k = 10  # one batch pair (nominal + push) = 10 episodes
        nb = len(R) // k
        xs = (np.arange(nb) + 1) * k
        a1.plot(xs, succ[: nb * k].reshape(nb, k).mean(1), color=col, marker="o", markersize=4, label=lab)
        a2.plot(xs, vol[: nb * k].reshape(nb, k).mean(1), color=col, marker="o", markersize=4, label=lab)
    for m, ls in (("keeponly", "--"), ("chunk", ":")):
        if m in ref:
            a1.axhline(ref[m], color=INK2, linewidth=1, linestyle=ls)
            a1.text(149, ref[m] + 0.015, f"{NAMES[m]} (test-seed eval)", ha="right", va="bottom", fontsize=8,
                    color=INK2, bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
    a1.set_ylim(0, 1.12)
    a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    a1.set_ylabel("Delivered\n(per 10 episodes)")
    a1.set_title("Q-gate training (ε-greedy, ε 0.05 → 0.01)", loc="left")
    a1.legend(loc="lower left", ncol=3, fontsize=8)
    a2.set_ylabel("Voluntary switches\nper episode")
    a2.set_xlabel("Training episodes")
    a2.set_ylim(bottom=0)
    a2.set_xlim(0, 150)
    save(fig, out, "fig4_training_curves")
    plt.close(fig)


# ----------------------------------------------------------------------------- F5 d_n around the push
def fig_dn(plt, evald, out):
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from replan_gate.analyze import auc_mann_whitney, load_run, recompute_dn

    calib = json.load(open(os.path.join(evald, "calib.json")))
    scale = np.asarray(calib["dn_scale"]); ch = calib["dn_channels"]
    curves = {"nominal": defaultdict(list), "push": defaultdict(list)}
    pos, neg = [], []
    for m in ("always", "crossfade", "threshold", "keeponly", "qgate_A", "qgate_B", "qgate_nodn"):
        d = os.path.join(evald, f"eval_{m}")
        if not os.path.isdir(d):
            continue
        r = load_run(d)
        dn = recompute_dn(r, scale, ch)
        for row, v in zip(r["releases"], dn):
            if int(row["K"]) == 0 or not int(row["alive"]) or int(row["onset"]) < 0:
                continue
            rel = int(row["t_query"]) - int(row["onset"])
            key = "push" if int(row["push_applied"]) else "nominal"
            if -50 <= rel <= 100:
                curves[key][rel // 8 * 8].append(v)
            if 1 <= rel <= 25:
                (pos if key == "push" else neg).append(v)
    auc = auc_mann_whitney(np.array(pos), np.array(neg))
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    for key, col, lab in (("nominal", S1, "No push (same trigger, no force)"), ("push", S2, "Pushed")):
        ks = sorted(curves[key])
        t = np.array(ks) * 20
        med = [np.median(curves[key][k]) for k in ks]
        q1 = [np.percentile(curves[key][k], 25) for k in ks]
        q3 = [np.percentile(curves[key][k], 75) for k in ks]
        ax.fill_between(t, q1, q3, color=col, alpha=0.18, linewidth=0)
        ax.plot(t, med, color=col, label=lab)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.text(15, ax.get_ylim()[0] + 0.02, "push onset", fontsize=8, color=INK2, va="bottom",
            bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
    ax.set_xlabel("Time of the GR00T query relative to the push (ms)")
    ax.set_ylabel("Plan change d_n (median, IQR)")
    ax.set_title(f"d_n does not rise after the push\n(phase-matched AUC = {auc:.2f}, pooled over the 7 controllers that log plan releases)",
                 loc="left")
    ax.legend(loc="upper right")
    save(fig, out, "fig5_dn_around_push")
    plt.close(fig)


# ----------------------------------------------------------------------------- F7 d_n around a lasting disturbance
def fig_dn_lasting(plt, evald, out, groups=None):
    """Like fig5, for the lasting (teleport) disturbance: d_n per GR00T query time, teleported vs nominal with the
    same time trigger. All onsets are at step 25, so queries share exact times (no binning)."""
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from replan_gate.analyze import auc_mann_whitney, load_run, recompute_dn

    calib = json.load(open(os.path.join(evald, "calib.json")))
    scale = np.asarray(calib["dn_scale"]); ch = calib["dn_channels"]
    if groups is None:
        groups = [
            ("New plan vs the plan being executed\n(K keep-only, T99, T90 pooled)",
             ["eval_lasting_keeponly", "eval_lasting_dntrig_T99", "eval_lasting_dntrig_T90"]),
            ("New plan vs the previous plan\n(M2 always-switch)", ["eval_lasting_always"]),
        ]
    groups = [(t, [d for d in ds if os.path.isdir(os.path.join(evald, d))]) for t, ds in groups]
    groups = [(t, ds) for t, ds in groups if ds]
    contact = []
    fig, axes = plt.subplots(1, len(groups), figsize=(6.2 * len(groups), 3.6), sharey=True, squeeze=False)
    for ax, (title, dirs) in zip(axes[0], groups):
        curves = {"nominal": defaultdict(list), "push": defaultdict(list)}
        pos, neg, late_p, late_n = [], [], [], []
        for d in dirs:
            r = load_run(os.path.join(evald, d))
            for e in r["episodes"]:
                if e["cond"] == "push" and int(e["pushed"]) and int(e.get("contact_t", -1)) >= 0:
                    contact.append((int(e["contact_t"]) - int(e["onset"])) * 20)
            dn = recompute_dn(r, scale, ch)
            for row, v in zip(r["releases"], dn):
                if int(row["K"]) == 0 or not int(row["alive"]) or int(row["onset"]) < 0:
                    continue
                rel = int(row["t_query"]) - int(row["onset"])
                key = "push" if int(row["push_applied"]) else "nominal"
                if -30 <= rel <= 150:
                    curves[key][rel].append(v)
                if 1 <= rel <= 25:
                    (pos if key == "push" else neg).append(v)
                if 101 <= rel <= 150:
                    (late_p if key == "push" else late_n).append(v)
        auc = auc_mann_whitney(np.array(pos), np.array(neg))
        auc_late = auc_mann_whitney(np.array(late_p), np.array(late_n))
        for key, col, lab in (("nominal", S1, "No disturbance (same time, box not moved)"),
                              ("push", S2, "Box teleported 4 cm sideways")):
            ks = sorted(curves[key])
            t = np.array(ks) * 20
            med = [np.median(curves[key][k]) for k in ks]
            q1 = [np.percentile(curves[key][k], 25) for k in ks]
            q3 = [np.percentile(curves[key][k], 75) for k in ks]
            ax.fill_between(t, q1, q3, color=col, alpha=0.18, linewidth=0)
            ax.plot(t, med, color=col, marker="o", markersize=3.5, label=lab)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.axvspan(0, 25 * 20, color=GRID, alpha=0.5, linewidth=0, zorder=0)
        ax.set_title(f"{title}\nAUC 0–0.5 s after = {auc:.2f};  2–3 s after = {auc_late:.2f}", loc="left", fontsize=10)
        ax.set_xlabel("Time of the GR00T query relative to the teleport (ms)")
    axes[0][0].set_ylabel("Plan change d_n (median, IQR)")
    if contact:
        cm = float(np.median(contact))
        for ax in axes[0]:
            ax.axvline(cm, color=INK2, linewidth=1, linestyle="--")
            ax.text(cm + 15, ax.get_ylim()[1] * 0.97, "hands reach\nthe box\n(median)", fontsize=7.5, color=INK2,
                    va="top", bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
    for ax in axes[0]:
        ax.text(10, ax.get_ylim()[1] * 0.97, "teleport", fontsize=8, color=INK2, va="top",
                bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
    from matplotlib.patches import Patch

    h, l = axes[0][0].get_legend_handles_labels()
    h.append(Patch(facecolor=GRID, alpha=0.5, edgecolor="none"))
    l.append("0–0.5 s after the teleport (AUC window)")
    axes[0][0].legend(h, l, loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=3)
    fig.suptitle("d_n does not rise after a lasting 4 cm box displacement; it differs only weakly once the hands "
                 "reach the box", x=0.06, ha="left", y=1.16, fontsize=11, fontweight="bold")
    save(fig, out, "fig7_dn_lasting_push")
    plt.close(fig)


# ----------------------------------------------------------------------------- F6 learned Q-tables
def fig_qtables(plt, res, out):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])
    cmap.set_bad("#ffffff")
    tags = [("qgate_A", "P1 gate + d_n"), ("qgate_nodn", "P3 gate, no d_n")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"wspace": 0.35})
    for ax, (tag, title) in zip(axes, tags):
        d = np.load(os.path.join(res, f"qtable_{tag}.npz"))
        Q, N = d["Q"], d["N"]
        diff = Q[:, 1] - Q[:, 0]
        visited = N.sum(1) > 0
        diff = np.where(visited, diff, np.nan)
        # state = ((dn*2 + prev)*3 + phase)*3 + age  -> rows (dn, prev) 8, cols (phase, age) 9
        grid = diff.reshape(4, 2, 3, 3).reshape(8, 9)
        lim = np.nanmax(np.abs(grid)) if np.isfinite(grid).any() else 1
        im = ax.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(8):
            for j in range(9):
                if not np.isfinite(grid[i, j]):
                    ax.text(j, i, "·", ha="center", va="center", color=AXIS, fontsize=9)
                elif grid[i, j] > 0:
                    ax.text(j, i, "S", ha="center", va="center", color=INK, fontsize=8, fontweight="bold")
        ax.set_xticks(range(9), [f"{a}" for _ in range(3) for a in ("≤8", "9–24", ">24")], fontsize=7)
        for k, ph in enumerate(("standing", "slow", "walking")):
            ax.text(3 * k + 1, 8.15, ph, ha="center", va="top", fontsize=8, color=INK2)
        ax.set_yticks(range(8), [f"d_n bin {b}{'  prev high' if p else ''}" for b in range(4) for p in (0, 1)], fontsize=7)
        ax.set_xlabel("plan age (steps), grouped by locomotion phase", labelpad=16)
        ax.grid(False)
        ax.set_title(f"{title}: {int(visited.sum())} states visited", loc="left")
        for x in (2.5, 5.5):
            ax.axvline(x, color=SURF, linewidth=2)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Q(SWITCH) − Q(KEEP)   (blue = keep, red = switch)")
    cb.outline.set_visible(False)
    fig.suptitle("Learned Q-tables  (S = greedy choice is SWITCH, · = never visited)", x=0.08, ha="left",
                 fontsize=11, fontweight="bold")
    save(fig, out, "fig6_qtables")
    plt.close(fig)


# ----------------------------------------------------------------------------- F2 reaction timelines (needs traces)
VIDEO_RUNS = [("chunk", "video_chunk"), ("keeponly", "video_keeponly"), ("qgate_A", "video_qgate_A"), ("always", "video_always")]


def _load_traces(videos_root, seed):
    out = {}
    for m, d in VIDEO_RUNS:
        p = os.path.join(videos_root, d, "trace.csv")
        if not os.path.exists(p):
            continue
        R = [r for r in read_csv(p) if int(r["seed"]) == seed and r["env"] == "0"]
        ep = [e for e in read_csv(os.path.join(videos_root, d, "episodes.csv")) if int(e["seed"]) == seed and e["env"] == "0"]
        if R:
            out[m] = (R, ep[0] if ep else {})
    return out


def _switch_ticks(ax, R, t0, y, size=9):
    forced = [int(r["t"]) * 0.02 - t0 for r in R if r["release"] == "1" and r["switched"] == "1" and r["forced"] == "1"]
    vol = [int(r["t"]) * 0.02 - t0 for r in R if r["release"] == "1" and r["switched"] == "1" and r["forced"] == "0"]
    ax.plot(forced, [y] * len(forced), linestyle="none", marker="|", markersize=size, markeredgewidth=1.6, color=INK2,
            label="switch to new plan at plan end")
    ax.plot(vol, [y] * len(vol), linestyle="none", marker="|", markersize=size, markeredgewidth=1.6, color="#ec4647",
            label="mid-plan (voluntary) switch")


def fig_reaction(plt, videos_root, out, seed=1000):
    T = _load_traces(videos_root, seed)
    if not T:
        print("no traces; skipping fig2")
        return None
    methods = [m for m, _ in VIDEO_RUNS if m in T]
    # (a) zoom on the push: box sideways shift relative to its resting position
    fig, axes = plt.subplots(len(methods), 1, figsize=(7.5, 1.6 * len(methods) + 0.8), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.45})
    for ax, m in zip(np.atleast_1d(axes), methods):
        R, ep = T[m]
        onset = int(ep.get("onset", -1))
        t0 = onset * 0.02
        t = np.array([int(r["t"]) for r in R]) * 0.02 - t0
        rest = R[25]
        dy = (np.array([float(r["box_y"]) for r in R]) - float(rest["box_y"])) * 100
        dy *= np.sign(dy[np.argmax(np.abs(dy[(t > 0) & (t < 0.5)])) + np.argmax(t > 0)] or 1)  # push direction positive
        win = (t >= -0.5) & (t <= 3.0)
        ax.plot(t[win], dy[win], color=S2, label="box sideways shift (cm)")
        ax.axvline(0, color=INK, linewidth=1)
        lift = int(ep.get("lift_t", -1))
        if lift > 0 and -0.5 <= lift * 0.02 - t0 <= 3.0:
            ax.axvline(lift * 0.02 - t0, color=S1, linewidth=1, linestyle="--", label="box lifted")
        _switch_ticks(ax, [r for r in R if -0.5 <= int(r["t"]) * 0.02 - t0 <= 3.0], t0, -4.0)
        disp = float(ep.get("push_disp_m", "nan")) * 100
        ax.set_title(f"{NAMES[m]}  —  push moved the box {disp:.1f} cm  —  {ep.get('outcome', '?')}", loc="left", fontsize=9.5)
        ax.set_ylabel("cm")
    axes[0].set_ylim(-5, 6.5)
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    axes[-1].set_xlabel("time since the push (s)")
    fig.suptitle(f"Reaction to the pre-contact push (test seed {seed})", x=0.1, ha="left", y=1.06, fontsize=11,
                 fontweight="bold")
    save(fig, out, f"fig2a_push_reaction_seed{seed}")
    plt.close(fig)

    # (b) whole episode: box height above its resting height
    fig, axes = plt.subplots(len(methods), 1, figsize=(9, 1.6 * len(methods) + 0.8), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.5})
    for ax, m in zip(np.atleast_1d(axes), methods):
        R, ep = T[m]
        t = np.array([int(r["t"]) for r in R]) * 0.02
        z = (np.array([float(r["box_z"]) for r in R]) - float(R[25]["box_z"])) * 100
        ax.plot(t, z, color=S1, label="box height above the shelf (cm)")
        onset = int(ep.get("onset", -1))
        if onset >= 0:
            ax.axvline(onset * 0.02, color=INK, linewidth=1)
        _switch_ticks(ax, R, 0.0, -27, size=7)
        oc = ep.get("outcome", "?")
        end = int(ep.get("t_end", len(R))) * 0.02
        note = "box placed in the bin" if oc == "success" else "box still held, never released"
        ax.set_title(f"{NAMES[m]}  —  {oc} at {end:.1f} s ({note})", loc="left", fontsize=9.5)
        ax.set_ylabel("cm")
    axes[0].set_ylim(-30, 25)
    axes[0].set_xlim(0, 30)
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    axes[-1].set_xlabel("time (s)   —   black line = push onset")
    fig.suptitle(f"Whole episode: lift → carry → release into the bin (test seed {seed})", x=0.08, ha="left", y=1.06,
                 fontsize=11, fontweight="bold")
    save(fig, out, f"fig2b_episode_timeline_seed{seed}")
    plt.close(fig)
    return seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--eval", required=True, help="dir with eval_*/ (releases) and calib.json")
    p.add_argument("--videos", default=None, help="dir with video_*/trace.csv")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--only", default=None, help="comma list of figures to make, e.g. fig7 (default: fig1-6 [+fig2])")
    a = p.parse_args()
    plt = setup_mpl()
    out = os.path.join(a.results, "figures")
    if a.only:
        for name in a.only.split(","):
            if name == "fig7":
                fig_dn_lasting(plt, a.eval, out)
            else:
                raise SystemExit(f"--only supports: fig7 (got {name})")
        return
    fig_success(plt, a.results, out)
    fig_switch_vs_success(plt, a.results, out)
    fig_training(plt, a.results, out)
    fig_dn(plt, a.eval, out)
    fig_qtables(plt, a.results, out)
    if a.videos:
        fig_reaction(plt, a.videos, out, a.seed)


if __name__ == "__main__":
    main()
