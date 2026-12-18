"""Plots for the RTC vs fixed-h eval.  python make_plots_rtc.py SUMMARY [OUTDIR]
SUMMARY = summary.csv (from summarize.py) OR a text file with the markdown table that check.sh prints."""
import csv, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(src))
os.makedirs(out, exist_ok=True)
rows = []
txt = open(src).read()
if txt.lstrip().startswith("|"):
    lines = [l for l in txt.splitlines() if l.startswith("|") and "---" not in l]
    hdr = [c.strip() for c in lines[0].strip("|").split("|")]
    for l in lines[1:]:
        rows.append(dict(zip(hdr, [c.strip() for c in l.strip("|").split("|")])))
else:
    rows = list(csv.DictReader(open(src)))
for r in rows:
    for k in r:
        if k not in ("suite", "method", "cond"):
            try: r[k] = float(r[k])
            except ValueError: r[k] = float("nan")

LABEL = {"sync_h50": "sync h=50", "sync_h8": "sync h=8", "async_h8": "async h=8",
         "rtc_h8": "RTC s=8", "rtc_h0": "RTC s=d (max rate)"}
ORDER = ["sync_h50", "sync_h8", "async_h8", "rtc_h8", "rtc_h0"]
DELAYS = [("measured", "measured delay (A100, d≈8)"), ("fixed4", "fixed delay d=4 (200 ms)"), ("zero", "zero delay (sim paused)")]
CONDS = ["none", "mild", "moderate"]
for r in rows:
    m = r["method"].rsplit("_", 1)[0]
    if m.startswith("rtcadapt") and m not in ORDER:
        ORDER.append(m); LABEL[m] = f"RTC adaptive (thr {m[8:]})"
    if m.startswith("rtcq") and m not in ORDER:
        ORDER.append(m); LABEL[m] = f"RTC + Q sched (seed {m[4:]})"
COL = {"none": "#4C78A8", "mild": "#F2A541", "moderate": "#D1495B"}

def get(m, c):
    return next((r for r in rows if r["method"] == m and r["cond"] == c), None)

def wilson(p, n, z=1.96):
    if n == 0: return 0, 0
    p /= 100; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (p - (c - h)), 100 * ((c + h) - p)

# Fig 1: success by condition, one panel per delay model
pres = [(dk, dl) for dk, dl in DELAYS if any(r["method"].endswith(dk) for r in rows)]
fig, axes = plt.subplots(1, len(pres), figsize=(5 * len(pres), 4), sharey=True, squeeze=False)
for ax, (dk, dl) in zip(axes[0], pres):
    ms = [m for m in ORDER if get(f"{m}_{dk}", "all")]
    w = 0.26
    for j, c in enumerate(CONDS):
        xs, ys, es = [], [], [[], []]
        for i, m in enumerate(ms):
            r = get(f"{m}_{dk}", c)
            if not r: continue
            lo, hi = wilson(r["succ%"], int(r["n"]))
            xs.append(i + (j - 1) * w); ys.append(r["succ%"]); es[0].append(lo); es[1].append(hi)
        ax.bar(xs, ys, w, yerr=es, capsize=2, color=COL[c], error_kw={"lw": 0.8})
    ax.set_xlim(-0.6, len(ms) - 0.4); ax.set_xticks(range(len(ms))); ax.set_xticklabels([LABEL[m] for m in ms], rotation=20, ha="right")
    ax.set_title(dl, fontsize=10); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=0.3)
axes[0][0].set_ylabel("success rate (%)  [95% Wilson CI]")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=COL[c], label=c) for c in CONDS], title="object push", loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f"{out}/fig_rtc_success_by_cond.png", dpi=200); plt.close(fig)

# Fig 2: success (all conds) vs GPU-seconds per episode
fig, ax = plt.subplots(figsize=(5.5, 4))
MK = {"measured": "o", "fixed4": "s", "zero": "^"}
for r in rows:
    if r["cond"] != "all": continue
    m, dk = r["method"].rsplit("_", 1)
    ax.scatter(r["GPU-s/ep"], r["succ%"], marker=MK.get(dk, "x"), s=50)
    ax.annotate(f"{LABEL.get(m, m)} ({dk})", (r["GPU-s/ep"], r["succ%"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("GPU-seconds per episode (log)"); ax.set_ylabel("success rate, all pushes (%)")
ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(f"{out}/fig_rtc_success_vs_compute.png", dpi=200); plt.close(fig)

# Table for the report (markdown)
with open(f"{out}/table_rtc.md", "w") as f:
    f.write("| method | delay | none | mild | moderate | all | q/ep | GPU-s/ep | ms/q | hold | jump |\n|" + "---|" * 11 + "\n")
    for dk, _ in DELAYS:
        for m in ORDER:
            a = get(f"{m}_{dk}", "all")
            if not a: continue
            s = [f"{get(f'{m}_{dk}', c)['succ%']:.1f}" if get(f"{m}_{dk}", c) else "-" for c in CONDS]
            f.write(f"| {LABEL[m]} | {dk} | " + " | ".join(s) + f" | {a['succ%']:.1f} (n={int(a['n'])}) | {a['q/ep']:.1f} | "
                    f"{a['GPU-s/ep']:.1f} | {a['ms/q']:.0f} | {a['hold']:.1f} | {a['jump']:.3f} |\n")
print("saved", out)
