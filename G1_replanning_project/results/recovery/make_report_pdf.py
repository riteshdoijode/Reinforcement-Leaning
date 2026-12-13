"""Build the shareable PDF: NVIDIA default GR00T vs GR00T + box-moved recovery (styled like share.pdf).

Every number is computed here from the episode CSVs (needs reportlab + matplotlib):
    python make_report_pdf.py [--rec ~/eval/replan_recovery] [--sched ~/eval/replan_recovery_scheduler] \
        [--out ~/Documents/rl/gr00t_recovery_results.pdf]
Run 1 (2026-12-09) is in --rec; run 2 of default + recovery (2026-12-10, eval_rerun_rec_chunk) is in --sched.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics as st
from decimal import ROUND_HALF_UP, Decimal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

FPS = 50
BLUE = colors.HexColor("#1F3864")
HEAD_BG = colors.HexColor("#D9E2F3")
GRID = colors.HexColor("#A6A6A6")


# ----------------------------------------------------------------------------------------------- data
def rows(*paths):
    out = []
    for p in paths:
        f = os.path.join(p, "episodes.csv")
        with open(f) as fh:
            out += list(csv.DictReader(fh))
    return out


def pct(k, n):
    return float(Decimal(100 * k / n).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)) if n else None


def fpct(k, n):
    v = pct(k, n)
    return "–" if v is None else (f"{v:.1f}" if v != 100 else "100")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


def fisher(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    tot = math.comb(n1 + n2, k)
    p = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / tot  # noqa: E731
    p0 = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= p0 * (1 + 1e-9)))


def cond(r, c):
    return [x for x in r if x["cond"] == c]


def count(r, key):
    return sum(x[key] == "1" for x in r)


# ----------------------------------------------------------------------------------------------- figures
def fig_success(path, base, rec):
    groups = [("Box not moved", cond(base, "nominal"), cond(rec["run1"], "nominal")),
              ("Box moved 15 cm", cond(base, "push"), cond(rec["both"], "push"))]
    series = [("NVIDIA default, ≤30 s", 0, "success_30s", "#BDBDBD"), ("NVIDIA default, ≤36 s", 0, "success", "#7F7F7F"),
              ("+ recovery, ≤30 s", 1, "success_30s", "#6BAED6"), ("+ recovery, ≤36 s", 1, "success", "#08519C")]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=200)
    w = 0.19
    for gi, (gname, b, r) in enumerate(groups):
        for si, (lab, m, key, col) in enumerate(series):
            data = (b, r)[m]
            k, n = count(data, key), len(data)
            v = 100 * k / n
            lo, hi = wilson(k, n)
            x = gi + (si - 1.5) * w
            ax.bar(x, v, w * 0.92, color=col, label=lab if gi == 0 else None, zorder=2)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333333", elinewidth=0.8, capsize=2.5, zorder=3)
            ax.text(x, hi + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=6.5, color="#222222")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Test success rate (%)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.yaxis.grid(True, color="#E0E0E0", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    ax.set_title("Success rate by condition (labels: delivered / episodes)", fontsize=9, pad=22)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_cdf(path, base, rec):
    curves = [("NVIDIA default, box not moved (n=20)", cond(base, "nominal"), "#7F7F7F", "--"),
              ("+ recovery, box not moved (n=20)", cond(rec["run1"], "nominal"), "#6BAED6", "--"),
              ("NVIDIA default, box moved 15 cm (n=40)", cond(base, "push"), "#7F7F7F", "-"),
              ("+ recovery, box moved 15 cm (n=80)", cond(rec["both"], "push"), "#08519C", "-")]
    fig, ax = plt.subplots(figsize=(7.2, 3.1), dpi=200)
    ts = [i / 10 for i in range(0, 361)]
    for lab, r, col, ls in curves:
        done = sorted(int(x["t_end"]) / FPS for x in r if x["success"] == "1")
        ys = [100 * sum(d <= t for d in done) / len(r) for t in ts]
        ax.plot(ts, ys, color=col, ls=ls, lw=1.6, label=lab)
    for t, lab in ((30, "standard limit 30 s"), (36, "36 s")):
        ax.axvline(t, color="#B0B0B0", lw=0.8, ls=":")
        ax.text(t - 0.3, 3, lab, rotation=90, ha="right", va="bottom", fontsize=6.5, color="#666666")
    ax.set_xlim(0, 36.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Time since episode start (s)", fontsize=8)
    ax.set_ylabel("Boxes delivered so far (%)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.grid(True, color="#EEEEEE")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_title("When boxes are delivered (cumulative share of test episodes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_interval(path, hx, ref):
    """(a) success by re-planning interval with Wilson intervals, (b) cumulative deliveries."""
    items = [("h8", hx[8], "#FDAE6B", "#E6550D"), ("h16", hx[16], "#A1D99B", "#31A354"), ("h50", hx[50], "#BCBDDC", "#756BB1"),
             ("Reference:\nNVIDIA default\n+ recovery", ref, "#6BAED6", "#08519C")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]})
    w = 0.38
    for i, (lab, r, c30, c36) in enumerate(items):
        for j, (key, col, nm) in enumerate((("success_30s", c30, "≤30 s"), ("success", c36, "≤36 s"))):
            k, n = count(r, key), len(r)
            v = 100 * k / n
            lo, hi = wilson(k, n)
            x = i + (j - 0.5) * w
            ax.bar(x, v, w * 0.92, color=col, zorder=2)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333333", elinewidth=0.8, capsize=2.5, zorder=3)
            ax.text(x, hi + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=6, color="#222222")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([it[0] for it in items], fontsize=7.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Box moved: success rate (%)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.yaxis.grid(True, color="#E0E0E0", zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("(a) Light bar: within 30 s, dark bar: within 36 s", fontsize=8)
    ts = [i / 10 for i in range(0, 361)]
    for lab, r, c30, c36 in items:
        done = sorted(int(x["t_end"]) / FPS for x in r if x["success"] == "1")
        ys = [100 * sum(d <= t for d in done) / len(r) for t in ts]
        bx.plot(ts, ys, color=c36, lw=1.5, label=lab.replace("\n", " "))
    for t in (30, 36):
        bx.axvline(t, color="#B0B0B0", lw=0.8, ls=":")
    bx.set_xlim(15, 36.5)
    bx.set_ylim(0, 100)
    bx.set_xlabel("Time since episode start (s)", fontsize=8)
    bx.set_ylabel("Delivered so far (%)", fontsize=8)
    bx.tick_params(labelsize=7.5)
    bx.grid(True, color="#EEEEEE")
    bx.legend(fontsize=6.3, loc="upper left", frameon=False)
    bx.set_title("(b) When boxes are delivered (box moved)", fontsize=8)
    for a_ in (ax, bx):
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_timeline(path, trace_csv, seed="1000", env="2", t_max=6.2):
    with open(trace_csv) as fh:
        tr = [x for x in csv.DictReader(fh) if x["seed"] == seed and x["env"] == env and int(x["t"]) <= t_max * FPS]
    t = [int(x["t"]) / FPS for x in tr]
    by0, py0, bz0 = float(tr[0]["box_y"]), float(tr[0]["pelvis_y"]), float(tr[0]["box_z"])
    box_y = [100 * (float(x["box_y"]) - by0) for x in tr]
    pel_y = [100 * (float(x["pelvis_y"]) - py0) for x in tr]
    box_z = [100 * (float(x["box_z"]) - bz0) for x in tr]
    phases = []
    cur, t0 = None, 0.0
    for x in tr:
        ph = x["rec_phase"]
        if ph != cur:
            if cur is not None:
                phases.append((cur, t0, int(x["t"]) / FPS))
            cur, t0 = ph, int(x["t"]) / FPS
    phases.append((cur, t0, t[-1]))
    shade = {"side": ("#FDE9C9", "recovery: step sideways"), "back": ("#FDD9B5", "recovery: back up"),
             "settle": ("#E5E5E5", "stand still")}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 3.6), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    for ax in (a1, a2):
        used = set()
        for ph, s, e in phases:
            if ph in shade:
                col, lab = shade[ph]
                ax.axvspan(s, e, color=col, lw=0, label=lab if (ax is a1 and ph not in used) else None)
                used.add(ph)
        ax.axvline(0.5, color="#C00000", lw=0.9, ls="--")
        ax.grid(True, color="#EEEEEE")
        ax.tick_params(labelsize=7.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    hand = next((s for ph, s, e in phases if ph == "done"), None)
    a1.plot(t, box_y, color="#C00000", lw=1.6, label="box")
    a1.plot(t, pel_y, color="#08519C", lw=1.6, label="robot (pelvis)")
    a1.set_ylabel("Sideways position\nvs start (cm)", fontsize=7.5)
    a1.text(0.6, -17, "box moved 15 cm", color="#C00000", fontsize=6.5, va="top")
    if hand is not None:
        a1.annotate("GR00T takes over\nwith a fresh plan", xy=(hand, -14), xytext=(hand + 0.6, -8), fontsize=6.5,
                    arrowprops=dict(arrowstyle="->", lw=0.7, color="#333333"))
    a1.legend(fontsize=6.5, loc="upper right", frameon=False, ncol=2)
    a2.plot(t, box_z, color="#C00000", lw=1.6)
    a2.set_ylabel("Box height\nvs start (cm)", fontsize=7.5)
    a2.set_xlabel("Time since episode start (s)", fontsize=8)
    lift = next((tt for tt, z in zip(t, box_z) if z > 2.0), None)
    if lift is not None:
        a2.annotate("box lifted", xy=(lift, 2), xytext=(lift - 1.4, 6), fontsize=6.5,
                    arrowprops=dict(arrowstyle="->", lw=0.7, color="#333333"))
    a1.set_title(f"One recovery, step by step (seed {seed}, robot {env}; delivered in this episode)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- pdf
def styles():
    for name, f in (("LS", "LiberationSans-Regular.ttf"), ("LS-B", "LiberationSans-Bold.ttf"),
                    ("LS-I", "LiberationSans-Italic.ttf"), ("LS-BI", "LiberationSans-BoldItalic.ttf")):
        pdfmetrics.registerFont(TTFont(name, os.path.join("/usr/share/fonts/truetype/liberation", f)))
    pdfmetrics.registerFontFamily("LS", normal="LS", bold="LS-B", italic="LS-I", boldItalic="LS-BI")
    S = {
        "title": ParagraphStyle("title", fontName="LS-B", fontSize=17, leading=21, spaceAfter=8),
        "body": ParagraphStyle("body", fontName="LS", fontSize=9.8, leading=13, spaceAfter=4, alignment=TA_LEFT),
        "h1": ParagraphStyle("h1", fontName="LS-B", fontSize=14, leading=18, textColor=BLUE, spaceBefore=12, spaceAfter=5, keepWithNext=1),
        "h2": ParagraphStyle("h2", fontName="LS-B", fontSize=11, leading=14, spaceBefore=7, spaceAfter=3, keepWithNext=1),
        "cap_t": ParagraphStyle("cap_t", fontName="LS-B", fontSize=9.8, leading=12.5, spaceBefore=6, spaceAfter=4, keepWithNext=1),
        "cap_f": ParagraphStyle("cap_f", fontName="LS-I", fontSize=8.3, leading=10.5, spaceBefore=2, spaceAfter=8),
        "foot": ParagraphStyle("foot", fontName="LS-I", fontSize=8, leading=10, spaceBefore=1, spaceAfter=6),
        "cell": ParagraphStyle("cell", fontName="LS", fontSize=8.6, leading=10.5),
        "cellb": ParagraphStyle("cellb", fontName="LS-B", fontSize=8.6, leading=10.5),
        "celln": ParagraphStyle("celln", fontName="LS", fontSize=8.6, leading=10.5, alignment=2),
        "cellnb": ParagraphStyle("cellnb", fontName="LS-B", fontSize=8.6, leading=10.5, alignment=2),
        "bullet": ParagraphStyle("bullet", fontName="LS", fontSize=9.8, leading=12.8),
    }
    return S


def bullets(items, S):
    return ListFlowable([ListItem(Paragraph(t, S["bullet"]), leftIndent=12, bulletColor=colors.black) for t in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontName="LS", bulletFontSize=9.8,
                        bulletOffsetY=0, spaceAfter=4)


def numbered(items, S):
    return ListFlowable([ListItem(Paragraph(t, S["bullet"]), leftIndent=19) for t in items],
                        bulletType="1", bulletFormat="%s.", leftIndent=19, bulletFontName="LS", bulletFontSize=9.8,
                        spaceAfter=4)


def table(data, S, widths, num_cols=(), bold_rows=(), bold_cells=()):
    out = []
    for ri, row in enumerate(data):
        r = []
        for ci, v in enumerate(row):
            if ri == 0:
                st_ = "cellnb" if ci in num_cols else "cellb"
            else:
                b = ri in bold_rows or (ri, ci) in bold_cells
                st_ = ("cellnb" if b else "celln") if ci in num_cols else ("cellb" if b else "cell")
            r.append(Paragraph(str(v), S[st_]))
        out.append(r)
    t = Table(out, colWidths=widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=os.path.expanduser("~/eval/replan_recovery"))
    ap.add_argument("--sched", default=os.path.expanduser("~/eval/replan_recovery_scheduler"))
    ap.add_argument("--out", default=os.path.expanduser("~/Documents/rl/gr00t_recovery_results.pdf"))
    ap.add_argument("--figdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_figs"))
    a = ap.parse_args()
    R = lambda n: os.path.join(a.rec, n)  # noqa: E731
    os.makedirs(a.figdir, exist_ok=True)

    base = rows(R("eval_base36_chunk"), R("eval_base36_chunk_s1004"))
    run1 = rows(R("eval_rec_chunk"), R("eval_rec_chunk_s1004"))
    run2 = rows(os.path.join(a.sched, "eval_rerun_rec_chunk"))
    rec = {"run1": run1, "run2": run2, "both": run1 + run2}
    late_b = cond(rows(R("eval_base_late")), "push")
    late_r = cond(rows(R("eval_rec_smoke_late2"), R("eval_rec_late_s1001")), "push")
    Sd = lambda n: os.path.join(a.sched, n)  # noqa: E731
    hx = {h: cond(rows(Sd(f"eval_fix{h}")), "push") for h in (8, 16, 50)}
    h50n = cond(rows(Sd("eval_fix50_nom")), "nominal")

    QS = "ABCDEF"
    qsm = {t: cond(rows(*[Sd(d) for d in (f"eval_qs{t}", f"eval_qs{t}_s1004") if os.path.exists(Sd(d))]), "push") for t in QS}
    qsn = {t: cond(rows(Sd(f"eval_qs{t}_nom")), "nominal") for t in QS}
    qs_all_m = [x for t in QS for x in qsm[t]]
    qs_all_n = [x for t in QS for x in qsn[t]]

    def qs_decisions(t):
        """Scheduler decisions after the hand-back, moved-box test episodes: list of (state, period)."""
        out = []
        for d in (f"eval_qs{t}", f"eval_qs{t}_s1004"):
            f = os.path.join(Sd(d), "sched.csv")
            if os.path.exists(f):
                with open(f) as fh:
                    out += [(int(x["state"]), int(x["period"])) for x in csv.DictReader(fh) if x["cond"] == "push" and int(x["t"]) >= 25]
        return out

    qtab = {t: np.load(Sd(f"train_{t}/qtable.npz")) for t in QS}

    def replans(h):
        """Plan switches between the hand-back and the lift (or the episode end), per episode."""
        with open(os.path.join(Sd(f"eval_fix{h}"), "sched.csv")) as fh:
            sc = [x for x in csv.DictReader(fh) if x["cond"] == "push" and x["switched"] == "1"]
        out = []
        for e in hx[h]:
            t0 = int(e["rec_handoff_t"])
            t1 = int(e["lift_t"]) if int(e["lift_t"]) >= 0 else int(e["t_end"])
            out.append(sum(1 for x in sc if x["seed"] == e["seed"] and x["env"] == e["env"] and t0 <= int(x["t"]) < t1))
        return out

    bm, bn = cond(base, "push"), cond(base, "nominal")
    r1m, r1n, r2m, rbm = cond(run1, "push"), cond(run1, "nominal"), cond(run2, "push"), cond(rec["both"], "push")
    s30 = lambda r: count(r, "success_30s")  # noqa: E731
    s36 = lambda r: count(r, "success")  # noqa: E731
    oc = lambda r, o: sum(x["outcome"] == o for x in r)  # noqa: E731
    med_deliv = lambda r: st.median(int(x["t_end"]) / FPS for x in r if x["success"] == "1")  # noqa: E731
    trig = [x for x in rbm if x["rec_triggered"] == "1"]
    dur = [int(x["rec_steps"]) / FPS for x in trig if int(x["rec_steps"]) >= 0]
    ab = lambda k: [abs(float(x[k])) for x in trig if x[k] not in ("", "nan")]  # noqa: E731
    lat_b, lat_a, fwd_a, hd_a = ab("rec_box_rel_left_before_m"), ab("rec_box_rel_left_after_m"), ab("rec_box_rel_fwd_after_m"), ab("rec_heading_after_deg")
    false_trig = sum(x["rec_triggered"] == "1" for x in r1n)
    lo30, hi30 = wilson(s30(rbm), len(rbm))
    lo36, hi36 = wilson(s36(rbm), len(rbm))
    blo, bhi = wilson(0, len(bm))
    nm_lo, nm_hi = wilson(s36(bn), len(bn))

    f1, f2, f3, f4 = (os.path.join(a.figdir, n) for n in ("fig1_success.png", "fig2_delivery_time.png", "fig3_timeline.png",
                                                       "fig4_replan_interval.png"))
    fig_success(f1, base, rec)
    fig_cdf(f2, base, rec)
    fig_timeline(f3, R("video_rec_videoA/trace.csv"))
    fig_interval(f4, hx, rbm)

    S = styles()
    story = []
    P = lambda t, s="body": story.append(Paragraph(t, S[s]))  # noqa: E731

    P("Box-Moved Recovery for a Frozen VLA (GR00T N1.6): Isaac Lab Arena G1 Simulation Results", "title")
    P(f"<b>Summary.</b> When the 1 kg box is moved 15 cm sideways while the G1 robot walks up to it, NVIDIA's default "
      f"GR00T N1.6 policy delivers it in <b>{s36(bm)} of {len(bm)}</b> test episodes. Adding our box-moved recovery step "
      f"(notice the move, walk to line up with the box again, hand back to the frozen VLA with a fresh plan) raises this "
      f"to <b>{fpct(s36(rbm), len(rbm))}%</b> ({s36(rbm)}/{len(rbm)} within 36 s; {fpct(s30(rbm), len(rbm))}% within "
      f"the standard 30 s), close to the {fpct(s36(bn), len(bn))}% the default policy reaches when the box is not moved. "
      f"The recovery costs about {st.median(dur):.1f} s, never triggered when the box was not moved ({false_trig}/{len(r1n)}), "
      f"and gave the same result on two separate nights ({s36(r1m)}/{len(r1m)} and {s36(r2m)}/{len(r2m)}). "
      f"Re-planning more often during the approach did not help: switching to a fresh plan every 8 or 16 steps "
      f"delivered {s36(hx[8])}/{len(hx[8])} and {s36(hx[16])}/{len(hx[16])} within 36 s, against "
      f"{s36(hx[50])}/{len(hx[50])} for using the whole plan in the same setting. A Q-learning scheduler trained to "
      f"choose the interval from the robot's state did not help either ({s36(qs_all_m)}/{len(qs_all_m)} = "
      f"{fpct(s36(qs_all_m), len(qs_all_m))}% within 36 s over six trained schedulers).")

    story.append(Paragraph("1. Simulation Setup", S["h1"]))
    story.append(Paragraph("1.1 Environment, robot and policy", S["h2"]))
    story.append(bullets([
        "<b>Simulator:</b> NVIDIA Isaac Lab Arena release/0.3.1 (Isaac Sim 6.x, Isaac Lab 3.0); physics 200 Hz, control 50 Hz",
        "<b>Robot:</b> Unitree G1 humanoid with its whole-body controller (embodiment g1_wbc_joint). The policy outputs arm "
        "and hand joint targets plus a walking command (forward speed, sideways speed, turn rate) and base height",
        "<b>Task:</b> galileo_g1_locomanip_pick_and_place with brown_box: walk to a shelf, pick up the box, carry it to a "
        "bin. Success = Arena's own success term (box in the bin). The box's start pose is randomized by ±2.5 cm",
        "<b>Box mass:</b> set to 1 kg in every run (the asset's default is 0.1 kg)",
        "<b>VLA policy:</b> GR00T N1.6 3B, nvidia/GN1x-Tuned-Arena-G1-Loco-Manipulation@gn1_6 (frozen, never retrained), "
        "served over ZMQ by run_gr00t_server.py",
        "<b>NVIDIA default behaviour:</b> each query returns a 50-step action chunk (1 s); the robot executes the whole "
        "chunk, then queries again. The simulation waits while GR00T computes",
        "<b>Batching:</b> 5 robots per simulation, one seed per batch",
        "<b>Computing resources:</b> NYU Langone UltraViolet cluster, 1× NVIDIA L40S (46 GB) per run (gl40s partition), "
        "Singularity container; the GR00T server runs on the same GPU",
        "<b>Query latency:</b> about 0.1 s per GR00T query on an L40S (median 101 ms when the node is not shared)",
        "<b>Episode length:</b> the standard limit is 30 s (1500 steps). The tests here allow 36 s because the recovery "
        "takes about 3 s; success within 30 s and within 36 s is reported throughout",
    ], S))
    story.append(Paragraph("1.2 What the recovery does", S["h2"]))
    story.append(bullets([
        "<b>Notice:</b> the box is more than 5 cm from where it was at 0.4 s, while both wrists are still more than 36 cm "
        "from that spot (so the robot's own grasp never counts). The box position is read from the simulator",
        "<b>Back up:</b> if the robot has already walked more than 3 cm toward the shelf, it first walks back to its start line",
        "<b>Step sideways:</b> it walks until it stands at its start pose shifted by as much as the box moved "
        "(proportional control of the walking command, gain 1.5/s, at most 0.25 m/s, heading held). The arms blend to "
        "GR00T's posture at the start",
        "<b>Settle:</b> stand still for 0.5 s",
        "<b>Hand back:</b> drop the buffered action chunk and query GR00T from the current camera image. From GR00T's "
        "point of view the box is where it usually is, as at the start of an episode",
        "<b>Safety cap:</b> the walk is cut short after 6 s (300 steps); this never happened",
    ], S))
    story.append(Paragraph("1.3 Perturbation", S["h2"]))
    story.append(bullets([
        "<b>Main test:</b> the box is teleported 15 cm sideways (toward −y) at control step 25 (0.5 s), once per episode "
        "(--push_mode teleport --teleport_dist 0.15 --push_direction=-y --trigger time --push_time_step 25 --box_mass 1.0)",
        "<b>Reference test (late move):</b> the same move, triggered when a wrist first comes within 38 cm of the box "
        "(about 1.7 s, when the robot is already walking in)",
    ], S))
    story.append(Paragraph("1.4 Test protocol", S["h2"]))
    story.append(bullets([
        f"<b>Box moved:</b> held-out seeds 1000–1007 × 5 robots = {len(bm)} episodes per run",
        f"<b>Box not moved:</b> seeds 1000–1003 × 5 robots = {len(bn)} episodes",
        "<b>Methods compared:</b> NVIDIA default (no recovery) and NVIDIA default + recovery (same frozen GR00T, same "
        "chunking). Default + recovery was run on two separate nights (Dec 9 and Dec 10) to check repeatability",
        "<b>Outcomes:</b> delivered (Arena success term), dropped (Arena object_dropped term) or timed out",
    ], S))
    story.append(Paragraph("1.5 Re-planning interval h = 8 / 16 / 50 steps (with recovery)", S["h2"]))
    story.append(bullets([
        "<b>Question:</b> after the recovery hands back to GR00T, does switching to a fresh plan more often during the "
        "approach help?",
        "<b>Timing:</b> GR00T is queried every 8 control steps and each new plan arrives 6 steps (about 120 ms) late, "
        "as on a real robot, where the world does not pause while the policy computes",
        "<b>Action:</b> before the box is lifted, the robot switches to the newest plan every h steps: <b>h8</b>, "
        "<b>h16</b>, or <b>h50</b> = only when the current plan runs out (in practice about 40 steps, since the first "
        "6 steps of each plan have already passed when it arrives). After the lift every variant uses whole plans",
        f"<b>Test:</b> the same recovery, box move and held-out seeds 1000–1007 ({len(hx[8])} episodes per h). With the "
        f"box not moved, only h50 was run ({len(h50n)} episodes)",
        "<b>Reference:</b> NVIDIA default + recovery executes whole 50-step chunks and the simulation pauses during "
        "each query, so its plans never arrive late",
    ], S))
    story.append(Paragraph("1.6 Learned scheduler (Q-learning) on top of the recovery", S["h2"]))
    story.append(bullets([
        "<b>Algorithm:</b> semi-Markov tabular Q-learning: Q(s,a) ← Q(s,a) + α·(R_seg + γ^τ·max_a′ Q(s′,a′) − Q(s,a)), "
        "where τ = number of control steps until the next decision and R_seg = discounted reward collected in between",
        "<b>Action:</b> h = 8, 16 or 50 steps, the re-planning interval for the plan that runs next (same timing as 1.5)",
        "<b>Decision points:</b> the first plan release after GR00T takes control (episode start or recovery hand-back), "
        "then every plan switch. Once the box is lifted the scheduler stops deciding (always h50); the open decision "
        "keeps collecting reward until the episode ends. While the recovery drives, it neither decides nor learns: the "
        "decision open when the box moved is discarded",
        "<b>States:</b> 36 = 4 (plan difference d_n) × 3 (walking speed) × 3 (time since GR00T took control). Only "
        "robot-side signals: the scheduler never sees the box",
        "<b>Plan difference d_n:</b> how much the newly arrived plan disagrees with the plan being executed, over the "
        "future steps they share (up to 16). Root-mean-square difference of 18 action channels (14 arm joints, the 3 "
        "walking commands, base height), each divided by its standard deviation in no-move runs. Bins at the 50th / "
        "90th / 99th percentiles of d_n in 1,705 no-move plan releases (0.33 / 0.91 / 1.59): low / medium / high / very high",
        "<b>Walking speed:</b> GR00T's last walking command, √(v_x² + v_y² + (0.5·ω_z)²) divided by 0.3 m/s and clipped "
        "to 0–1; bins standing (&lt; 0.3), slow (0.3–0.7), walking (&gt; 0.7)",
        "<b>Time since GR00T took control:</b> &lt; 1 s, 1–3 s, &gt; 3 s (counted from the episode start, or from the "
        "hand-back after a recovery)",
        "<b>Reward:</b> +10 delivered, +2 when the box is first lifted, −2 time-out, −3 dropped, −10 fall (pelvis 0.45 m "
        "below standing height); every step −0.001 and −0.01 × action jerk (mean squared normalized change of the arm, "
        "walking and base-height commands); −0.05 per switch the scheduler chooses",
        "<b>Hyperparameters:</b> α = 0.1, γ = 0.9995 per control step, ε-greedy 0.3 → 0.05 (linear over 100 episodes); "
        "Q-values start at 0; unvisited states and ties choose h50",
        "<b>Training:</b> moved-box episodes only (15 cm at 0.5 s), 6 independent runs A–F with training seeds 5000+, "
        "6000+, …, 10000+ (never used in testing); 120 episodes for A–D and 100 for E–F (stopped early to finish in time)",
        "<b>Test:</b> greedy policy, no learning, the same held-out seeds as above (40 moved-box and 20 no-move episodes "
        "per trained scheduler)",
    ], S))

    story.append(Paragraph("2. Raw Results", S["h1"]))
    story.append(Paragraph("Table 1. Test success rate (%): box not moved and box moved 15 cm at 0.5 s", S["cap_t"]))
    t1 = [["Method", "Not moved ≤30 s", "Not moved ≤36 s", "Moved ≤30 s", "Moved ≤36 s", "Moved: episodes"],
          ["NVIDIA default (no recovery)", fpct(s30(bn), len(bn)), fpct(s36(bn), len(bn)), fpct(s30(bm), len(bm)), fpct(s36(bm), len(bm)), len(bm)],
          ["NVIDIA default + recovery, run 1 (Dec 9)", fpct(s30(r1n), len(r1n)), fpct(s36(r1n), len(r1n)), fpct(s30(r1m), len(r1m)), fpct(s36(r1m), len(r1m)), len(r1m)],
          ["NVIDIA default + recovery, run 2 (Dec 10)", "–", "–", fpct(s30(r2m), len(r2m)), fpct(s36(r2m), len(r2m)), len(r2m)],
          ["NVIDIA default + recovery, both runs*", fpct(s30(r1n), len(r1n)), fpct(s36(r1n), len(r1n)), fpct(s30(rbm), len(rbm)), fpct(s36(rbm), len(rbm)), len(rbm)]]
    story.append(table(t1, S, [5.6 * cm, 2.2 * cm, 2.2 * cm, 2.1 * cm, 2.1 * cm, 2.2 * cm], num_cols=(1, 2, 3, 4, 5),
                       bold_rows=(4,)))
    P(f"* Episodes of both runs pooled (box moved: {len(rbm)}). Box not moved: {len(bn)} episodes per method, run 1 only. "
      f"95% Wilson intervals, box moved: default + recovery {lo30:.0f}–{hi30:.0f}% (≤30 s) and {lo36:.0f}–{hi36:.0f}% "
      f"(≤36 s); NVIDIA default {blo:.0f}–{bhi:.0f}%.", "foot")

    story.append(Paragraph("Table 2. What happened in each episode (outcomes and timing)", S["cap_t"]))
    t2 = [["Method / condition", "Episodes", "Delivered", "Dropped", "Timed out", "Median delivery time (s)"],
          ["NVIDIA default, box moved", len(bm), s36(bm), oc(bm, "drop"), oc(bm, "timeout"), "–"],
          ["NVIDIA default + recovery, box moved", len(rbm), s36(rbm), oc(rbm, "drop"), oc(rbm, "timeout"), f"{med_deliv(rbm):.1f}"],
          ["(reference) NVIDIA default, box not moved", len(bn), s36(bn), oc(bn, "drop"), oc(bn, "timeout"), f"{med_deliv(bn):.1f}"],
          ["(reference) + recovery, box not moved", len(r1n), s36(r1n), oc(r1n, "drop"), oc(r1n, "timeout"), f"{med_deliv(r1n):.1f}"]]
    story.append(table(t2, S, [6.0 * cm, 1.7 * cm, 1.8 * cm, 1.7 * cm, 1.8 * cm, 3.4 * cm], num_cols=(1, 2, 3, 4, 5)))
    P("Within 36 s. Delivery time is measured from the start of the episode, for delivered episodes only.", "foot")

    story.append(Paragraph(f"Table 3. The recovery step itself ({len(trig)} moved-box episodes, both runs)", S["cap_t"]))
    t3 = [["Measure", "Value"],
          ["Recovery triggered", f"{len(trig)}/{len(rbm)} (always at 0.5 s, the step the box moved)"],
          ["False triggers with the box not moved", f"{false_trig}/{len(r1n)}"],
          ["Time from the move to the hand-back", f"median {st.median(dur):.2f} s (range {min(dur):.2f}–{max(dur):.2f} s)"],
          ["Walks cut short by the safety cap", str(sum(x['rec_aborted'] == '1' for x in trig))],
          ["Box offset seen by the robot before recovery (sideways)", f"median {100 * st.median(lat_b):.1f} cm"],
          ["Box offset after recovery: sideways", f"median {100 * st.median(lat_a):.1f} cm (max {100 * max(lat_a):.1f} cm)"],
          ["Box offset after recovery: forward", f"median {100 * st.median(fwd_a):.1f} cm (max {100 * max(fwd_a):.1f} cm)"],
          ["Heading error after recovery", f"median {st.median(hd_a):.1f}° (max {max(hd_a):.1f}°)"]]
    story.append(table(t3, S, [8.0 * cm, 8.4 * cm]))
    P("Offsets are the box's position in the robot's own frame compared with the start of the episode. For scale, the "
      "box's start pose is randomized by ±2.5 cm in every episode, so GR00T has seen offsets of this size.", "foot")

    story.append(Paragraph("Table 4. (Reference) Box moved later, when the robot is already walking in (about 1.7 s; "
                           "seeds 1000–1002, 15 episodes)", S["cap_t"]))
    t4 = [["Method", "Recovery triggered", "Backed up first", "Delivered ≤30 s", "Delivered ≤36 s"],
          ["NVIDIA default (no recovery)", "–", "–", f"{s30(late_b)}/{len(late_b)}", f"{s36(late_b)}/{len(late_b)}"],
          ["NVIDIA default + recovery", f"{count(late_r, 'rec_triggered')}/{len(late_r)}", f"{count(late_r, 'rec_backed_up')}/{len(late_r)}",
           f"{s30(late_r)}/{len(late_r)}", f"{s36(late_r)}/{len(late_r)}"]]
    story.append(table(t4, S, [5.6 * cm, 2.8 * cm, 2.6 * cm, 2.7 * cm, 2.7 * cm], num_cols=(1, 2, 3, 4)))

    hrows = [("h8 (every 8 steps)", hx[8]), ("h16 (every 16 steps)", hx[16]),
             ("h50 (whole plan, arrives late)", hx[50]),
             ("Reference: NVIDIA default + recovery (whole plan, no delay)", rbm)]
    never = lambda r: sum(int(x["lift_t"]) < 0 for x in r)  # noqa: E731
    story.append(Paragraph("Table 5. Success by re-planning interval h (box moved 15 cm, recovery on; 95% CI for ≤36 s)", S["cap_t"]))
    t5 = [["Re-planning interval", "Episodes", "≤30 s (%)", "≤36 s (%)", "95% CI", "Dropped", "Timed out", "Never lifted"]]
    for lab, r in hrows:
        lo, hi = wilson(s36(r), len(r))
        t5.append([lab, len(r), fpct(s30(r), len(r)), fpct(s36(r), len(r)), f"{lo:.0f}–{hi:.0f}", oc(r, "drop"),
                   oc(r, "timeout"), never(r)])
    story.append(table(t5, S, [4.5 * cm, 1.75 * cm, 1.7 * cm, 1.7 * cm, 1.95 * cm, 1.75 * cm, 1.75 * cm, 1.75 * cm],
                       num_cols=(1, 2, 3, 4, 5, 6, 7), bold_rows=(4,)))
    p = lambda x, y, k: fisher(count(x, k), len(x) - count(x, k), count(y, k), len(y) - count(y, k))  # noqa: E731
    h50n_bin = [x for x in h50n if x["outcome"] == "timeout" and float(x["box_travel_m"]) > 1.5]
    h50n_held = sum(1 for x in h50n_bin if float(x["box_end_z"]) > 0.04)
    P(f"Two-sided Fisher exact tests: h8 vs h50 p = {p(hx[8], hx[50], 'success_30s'):.2f} (≤30 s) and "
      f"{p(hx[8], hx[50], 'success'):.2f} (≤36 s); h16 vs h50 p = {p(hx[16], hx[50], 'success_30s'):.2f} and "
      f"{p(hx[16], hx[50], 'success'):.2f}; h50 vs reference p = {p(hx[50], rbm, 'success_30s'):.3f} (≤30 s) and "
      f"{p(hx[50], rbm, 'success'):.2f} (≤36 s). Box not moved, h50: {s30(h50n)}/{len(h50n)} (≤30 s) and "
      f"{s36(h50n)}/{len(h50n)} (≤36 s); {len(h50n_bin)} of its {len(h50n) - s36(h50n)} failures were time-outs after "
      f"the box had been carried to the bin (in {h50n_held} the robot was still holding it up). h8 and h16 were not "
      "run with the box not moved.", "foot")

    story.append(Paragraph("Table 6. Timing by re-planning interval h (box moved; medians)", S["cap_t"]))
    t6 = [["Re-planning interval", "Plan switches, hand-back to lift", "Lift, after hand-back (s)",
           "Delivery time (s)", "Carry: lift to bin (s)"]]
    for lab, r in hrows:
        lift = [(int(x["lift_t"]) - int(x["rec_handoff_t"])) / FPS for x in r if int(x["lift_t"]) >= 0 and int(x["rec_handoff_t"]) >= 0]
        carry = [(int(x["t_end"]) - int(x["lift_t"])) / FPS for x in r if x["success"] == "1"]
        h = {id(hx[8]): 8, id(hx[16]): 16, id(hx[50]): 50}.get(id(r))
        sw = f"{st.median(replans(h)):.0f}" if h else "–"
        t6.append([lab, sw, f"{st.median(lift):.1f}", f"{med_deliv(r):.1f}", f"{st.median(carry):.1f}"])
    story.append(table(t6, S, [4.5 * cm, 3.6 * cm, 3.0 * cm, 2.7 * cm, 3.0 * cm], num_cols=(1, 2, 3, 4), bold_rows=(4,)))
    P("Delivery and carry times are for delivered episodes only. The reference row does not switch plans before the "
      "plan runs out (one new plan every 50 steps).", "foot")

    seeds = sorted({x["seed"] for x in hx[8]})
    story.append(Paragraph("Table 7. Boxes delivered per test seed (out of 5 robots, within 36 s; box moved)", S["cap_t"]))
    t7 = [["Re-planning interval"] + seeds + ["Total"]]
    for lab, r in hrows:
        reps = 2 if r is rbm else 1
        row = [lab.split(" (")[0] if r is not rbm else "Reference (2 runs, out of 10)"]
        row += [sum(x["success"] == "1" for x in r if x["seed"] == sd) for sd in seeds]
        row.append(f"{s36(r)}/{len(r)}")
        t7.append(row)
    story.append(table(t7, S, [4.6 * cm] + [1.25 * cm] * len(seeds) + [1.8 * cm], num_cols=tuple(range(1, len(seeds) + 2)),
                       bold_cells=((1, 1 + seeds.index("1003")),)))
    frozen = [x for x in hx[8] if int(x["lift_t"]) < 0]
    P(f"With h8 on seed 1003, all 5 robots stood in front of the box after the recovery and never lifted it "
      f"({min(int(x['n_switch']) for x in frozen if x['seed'] == '1003')}–"
      f"{max(int(x['n_switch']) for x in frozen if x['seed'] == '1003')} plan switches each in 36 s)."
      if any(x["seed"] == "1003" for x in frozen) else "", "foot")

    def mix(dec):
        n = len(dec) or 1
        return " / ".join(f"{100 * sum(p_ == h for _, p_ in dec) / n:.0f}" for h in (8, 16, 50))

    story.append(Paragraph("Table 8. Trained Q-learning schedulers (recovery on; 40 moved-box and 20 no-move test "
                           "episodes each)", S["cap_t"]))
    t8 = [["Scheduler", "Training episodes", "Visited states (of 36)", "Moved, ≤30 s (%)", "Moved, ≤36 s (%)",
           "Not moved, ≤36 s (%)", "Choices h8 / h16 / h50 (%)"]]
    for t in QS:
        z = qtab[t]
        t8.append([f"Q {t}", int(z["episodes"]), int((z["N"].sum(1) > 0).sum()), fpct(s30(qsm[t]), len(qsm[t])),
                   fpct(s36(qsm[t]), len(qsm[t])), fpct(s36(qsn[t]), len(qsn[t])), mix(qs_decisions(t))])
    alld = [d for t in QS for d in qs_decisions(t)]
    t8.append(["Q, all 6 pooled", sum(int(qtab[t]["episodes"]) for t in QS), "–", fpct(s30(qs_all_m), len(qs_all_m)),
               fpct(s36(qs_all_m), len(qs_all_m)), fpct(s36(qs_all_n), len(qs_all_n)), mix(alld)])
    t8.append(["h50 (whole plan, arrives late)", "–", "–", fpct(s30(hx[50]), len(hx[50])), fpct(s36(hx[50]), len(hx[50])),
               fpct(s36(h50n), len(h50n)), "0 / 0 / 100"])
    t8.append(["Reference: NVIDIA default + recovery", "–", "–", fpct(s30(rbm), len(rbm)), fpct(s36(rbm), len(rbm)),
               fpct(s36(r1n), len(r1n)), "whole plans"])
    story.append(table(t8, S, [3.9 * cm, 1.9 * cm, 2.0 * cm, 2.05 * cm, 2.05 * cm, 2.1 * cm, 2.8 * cm],
                       num_cols=(1, 2, 3, 4, 5, 6), bold_rows=(7,)))
    qlo, qhi = wilson(s36(qs_all_m), len(qs_all_m))
    P(f"Choices are the share of the scheduler's decisions after the hand-back on the moved-box test episodes. Pooled "
      f"≤36 s: 95% interval {qlo:.0f}–{qhi:.0f}%; vs h50 p = {p(qs_all_m, hx[50], 'success'):.2f}, vs the reference "
      f"p = {p(qs_all_m, rbm, 'success'):.3f} (two-sided Fisher exact).", "foot")

    DN = ["low (below p50)", "medium (p50–p90)", "high (p90–p99)", "very high (above p99)"]
    WK = ["standing (< 0.3)", "slow (0.3–0.7)", "walking (> 0.7)"]
    TM = ["under 1 s", "1–3 s", "over 3 s"]
    story.append(Paragraph("Table 9. What the trained schedulers chose in each kind of state (all 6 pooled; decisions "
                           "after the hand-back on the moved-box test episodes)", S["cap_t"]))
    t9 = [["State feature", "Value", "Decisions (share)", "h8 (%)", "h16 (%)", "h50 (%)"]]
    feats = (("Plan difference d_n", DN, lambda s_: s_ // 9), ("Walking speed", WK, lambda s_: (s_ % 9) // 3),
             ("Time since GR00T took control", TM, lambda s_: s_ % 3))
    for fname, vals, fn in feats:
        for i, v in enumerate(vals):
            d = [p_ for s_, p_ in alld if fn(s_) == i]
            n = len(d)
            t9.append([fname if i == 0 else "", v, f"{n} ({100 * n / len(alld):.0f}%)",
                       *(f"{100 * d.count(h) / n:.0f}" if n else "–" for h in (8, 16, 50))])
    t9.append(["All", "", f"{len(alld)} (100%)", *(f"{100 * [p_ for _, p_ in alld].count(h) / len(alld):.0f}" for h in (8, 16, 50))])
    story.append(table(t9, S, [4.6 * cm, 3.6 * cm, 2.9 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm], num_cols=(2, 3, 4, 5),
                       bold_rows=(len(t9) - 1,)))
    P("The walking-speed and time values are the bins of 1.6. Decisions pile up in long approaches (a robot that "
      "stands in front of the box keeps deciding), so the 'over 3 s' row is weighted toward episodes that were "
      "already going badly.", "foot")

    w = A4[0] - 2 * 1.9 * cm
    def figure(path, ratio, caption, head=None):
        parts = ([Paragraph(head, S["h1"])] if head else []) + [Image(path, width=w, height=w * ratio),
                                                                 Paragraph(caption, S["cap_f"])]
        story.append(KeepTogether(parts))

    figure(f1, 3.3 / 7.2, head="3. Comparison with the Baseline", caption="Figure 1. Success rate by condition (box not moved: 20 episodes per method; box moved: 40 for NVIDIA default, "
      "80 for default + recovery over two runs). Error bars are 95% Wilson intervals.")
    figure(f2, 3.1 / 7.2, "Figure 2. Share of test episodes delivered by each moment of the episode. With the box moved, NVIDIA default "
      "never delivers; with recovery the curve follows the no-move curves, a few seconds later.")
    figure(f3, 3.6 / 7.2, "Figure 3. One moved-box episode with recovery (seed 1000, robot 2, from the filmed run of Dec 9). The box jumps "
      "15 cm at 0.5 s (red dashed line); the robot steps sideways by the same amount, stands still for 0.5 s, then "
      "GR00T takes over and lifts the box a few seconds later.")
    figure(f4, 3.2 / 7.2, "Figure 4. Re-planning interval h with recovery, box moved (40 episodes per h; reference: NVIDIA default + "
      "recovery, 80 episodes). (a) Success rate with 95% Wilson intervals. (b) Share of episodes delivered by each "
      "moment of the episode: the shorter the interval, the later the deliveries.")

    story.append(Paragraph("4. Interpretation", S["h1"]))
    story.append(numbered([
        f"<b>Moving the box breaks NVIDIA's default policy.</b> With the box moved 15 cm it delivered {s36(bm)} of "
        f"{len(bm)} boxes: {oc(bm, 'drop')} episodes ended with the box dropped and {oc(bm, 'timeout')} ran out of time. "
        "GR00T keeps reaching for where the box used to be and grabs it off-centre.",
        f"<b>The recovery step brings it back.</b> {s36(rbm)}/{len(rbm)} delivered within 36 s ({fpct(s36(rbm), len(rbm))}%) "
        f"and {s30(rbm)}/{len(rbm)} within 30 s ({fpct(s30(rbm), len(rbm))}%), against "
        f"{fpct(s36(bn), len(bn))}% for the default policy when nothing is moved (95% interval {nm_lo:.0f}–{nm_hi:.0f}%). "
        "GR00T itself is unchanged: the recovery only puts the robot back where GR00T expects to be.",
        f"<b>It costs about {st.median(dur):.1f} s.</b> The median delivery comes at {med_deliv(rbm):.1f} s against "
        f"{med_deliv(bn):.1f} s with no move, so some deliveries finish after the standard 30 s limit. That is why both "
        "limits are reported.",
        f"<b>It does not get in the way when nothing happens.</b> No false triggers in {len(r1n)} no-move episodes, and "
        f"no-move success was {s36(r1n)}/{len(r1n)} with recovery against {s36(bn)}/{len(bn)} without (within 36 s).",
        f"<b>The remaining failures are GR00T's usual ones, not bad alignment.</b> Of the {len(rbm) - s36(rbm)} "
        f"moved-box failures with recovery, {oc(rbm, 'drop')} dropped the box while carrying it and "
        f"{oc(rbm, 'timeout')} ran out of time ({sum(x['outcome'] == 'timeout' and int(x['lift_t']) >= 0 for x in rbm)} "
        f"of them after lifting the box). They were lined up as well as the deliveries (median sideways offset "
        f"{100 * st.median(abs(float(x['rec_box_rel_left_after_m'])) for x in rbm if x['success'] == '0'):.1f} cm "
        f"against {100 * st.median(abs(float(x['rec_box_rel_left_after_m'])) for x in rbm if x['success'] == '1'):.1f} cm). "
        "The default policy fails in the same ways with the 1 kg box when nothing is moved.",
        f"<b>It also works when the robot is already walking.</b> With the box moved at about 1.7 s, "
        f"{count(late_r, 'rec_backed_up')} of {len(late_r)} robots first backed up, then sidestepped; "
        f"{s36(late_r)}/{len(late_r)} delivered against {s36(late_b)}/{len(late_b)} without recovery (Table 4).",
        f"<b>The result repeats.</b> Two runs on different nights gave {s36(r1m)}/{len(r1m)} and {s36(r2m)}/{len(r2m)} "
        "within 36 s.",
        f"<b>Re-planning more often did not help.</b> Going from h50 to h16 to h8, deliveries within 36 s went "
        f"{s36(hx[50])} → {s36(hx[16])} → {s36(hx[8])} of 40, and within 30 s {s30(hx[50])} → {s30(hx[16])} → "
        f"{s30(hx[8])}. None of these differences is statistically clear (Table 5), but none favours shorter intervals.",
        f"<b>h8 is the risky setting.</b> {never(hx[8])} of its 40 robots never lifted the box: on seed 1003 all 5 "
        "froze in front of it, switching plans every 8 steps for the whole episode. It was also the slowest "
        f"(median delivery {med_deliv(hx[8]):.1f} s against {med_deliv(hx[50]):.1f} s for h50). h16 behaved almost "
        "exactly like h50.",
        f"<b>Plan delay matters more than the interval.</b> NVIDIA's own timing (whole plans, simulation paused while "
        f"GR00T computes) delivered {s30(rbm)}/{len(rbm)} within 30 s against {s30(hx[50])}/{len(hx[50])} for whole "
        f"plans that arrive 120 ms late (p = {p(hx[50], rbm, 'success_30s'):.3f}). Within 36 s the gap closes "
        f"({fpct(s36(rbm), len(rbm))}% vs {fpct(s36(hx[50]), len(hx[50]))}%, p = {p(hx[50], rbm, 'success'):.2f}): the "
        "late plans mainly make the robot slower.",
        f"<b>The learned scheduler did not beat simply using whole plans.</b> Pooled over six trained schedulers it "
        f"delivered {s36(qs_all_m)}/{len(qs_all_m)} ({fpct(s36(qs_all_m), len(qs_all_m))}%) within 36 s, against "
        f"{fpct(s36(hx[50]), len(hx[50]))}% for h50 (p = {p(qs_all_m, hx[50], 'success'):.2f}) and "
        f"{fpct(s36(rbm), len(rbm))}% for the reference (p = {p(qs_all_m, rbm, 'success'):.3f}). No single scheduler "
        f"beat the reference (best {max(s36(qsm[t]) for t in QS)}/40).",
        "<b>What it learned from the states.</b> Its choices depend mainly on two state features. By time since GR00T "
        "took control: h8 in "
        f"{100 * sum(1 for s_, p_ in alld if s_ % 3 == 2 and p_ == 8) / max(1, sum(1 for s_, _ in alld if s_ % 3 == 2)):.0f}% "
        "of decisions after 3 s, against "
        f"{100 * sum(1 for s_, p_ in alld if s_ % 3 < 2 and p_ == 8) / max(1, sum(1 for s_, _ in alld if s_ % 3 < 2)):.0f}% "
        "earlier, i.e. it switches faster when the approach drags on, which is when h8 can freeze the robot. By plan "
        "difference: h8 in "
        f"{100 * sum(1 for s_, p_ in alld if s_ // 9 == 0 and p_ == 8) / max(1, sum(1 for s_, _ in alld if s_ // 9 == 0)):.0f}% "
        "of decisions when the new plan agreed closely with the old one (low d_n), against "
        f"{100 * sum(1 for s_, p_ in alld if s_ // 9 == 1 and p_ == 8) / max(1, sum(1 for s_, _ in alld if s_ // 9 == 1)):.0f}% "
        "at medium d_n, the opposite of switching when the plan changes. The six "
        f"runs learned different rules and visited only {min(int((qtab[t]['N'].sum(1) > 0).sum()) for t in QS)}–"
        f"{max(int((qtab[t]['N'].sum(1) > 0).sum()) for t in QS)} of the 36 states with "
        f"{min(int(qtab[t]['N'].sum()) for t in QS)}–{max(int(qtab[t]['N'].sum()) for t in QS)} updates each: with "
        "100–120 noisy training episodes, the effect of the interval is small next to episode-to-episode luck.",
    ], S))

    story.append(Paragraph("Limitations", S["h2"]))
    story.append(bullets([
        "<b>Simulator state is used</b> to notice the move and to steer the walk (box and robot positions). A real G1 "
        "would need a camera-based box tracker and its own odometry; the walking controller itself is the real one.",
        "<b>One disturbance:</b> always 15 cm toward −y, at 0.5 s (or about 1.7 s in the reference test). Other "
        "distances, directions and real contact pushes were not tested.",
        f"<b>Sample size:</b> {len(bm)}–{len(rbm)} episodes per moved-box cell and {len(bn)} per no-move cell give 95% "
        "intervals of roughly ±8–20 points (Table 1 footnote).",
        "<b>Heavier box than GR00T's training data:</b> the 1 kg box (default 0.1 kg) causes some drops and "
        "never-released boxes even without any move.",
        "<b>Re-planning interval:</b> h8 and h16 were tested only with the box moved (40 episodes each). Their "
        "timing (plans arriving 120 ms late) differs from NVIDIA's default, so compare them with h50, not directly "
        "with the reference row.",
        "<b>Learned scheduler:</b> it never sees the box, but the switch to whole plans after the lift uses the box "
        "height from the simulator; a real robot would need a grasp or wrist-load signal for that.",
        "<b>Run setup matters:</b> single-robot simulations behaved differently from the 5-robot batches used here "
        "(in 3 filmed single-robot runs the robot never let go of the box at the bin), so all results and videos use "
        "5-robot batches.",
    ], S))

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("LS", 7.5)
        canvas.setFillColor(colors.HexColor("#808080"))
        canvas.drawRightString(A4[0] - 1.9 * cm, 1.1 * cm, f"{doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(a.out, pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm, topMargin=1.7 * cm,
                            bottomMargin=1.7 * cm, title="Box-Moved Recovery for a Frozen VLA (GR00T N1.6)",
                            author="G1 replanning project")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
