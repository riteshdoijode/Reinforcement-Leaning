"""Draft-report figures (256px, libero_object, 90 eps/method, d=4 unless noted).
fig_baseline_frontier.png : success vs queries/episode, async fixed-h curve vs sync/RTC/A/B
fig_hsweep_cond.png       : async h sweep success by push condition (none/mild/moderate)
Numbers from all_results.txt (Dec 16 05:26 UTC) and B_results_256.md."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
H = [5, 8, 12, 16, 24, 32, 45]
Q = [34.3, 21.1, 15.2, 12.0, 8.4, 6.3, 5.2]
ALL = [78.9, 80.0, 72.2, 66.7, 62.2, 61.1, 50.0]
NONE = [96.7, 93.3, 83.3, 80.0, 70.0, 66.7, 53.3]
MILD = [83.3, 86.7, 80.0, 76.7, 73.3, 80.0, 56.7]
MOD = [56.7, 60.0, 53.3, 43.3, 43.3, 36.7, 40.0]

# --- fig 1: frontier
fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
ax.plot(Q, ALL, "-o", color=INK, lw=2, ms=4, zorder=3, label="async fixed h (5-45)")
for h, q, s in zip(H, Q, ALL):
    if h in (5, 8, 24, 45): ax.annotate(f"h{h}", (q, s), xytext=(0, -12), textcoords="offset points", fontsize=7, color=INK2, ha="center")
P = [("sync h50", 4.3, 55.6, "sync"), ("sync h8", 19.8, 66.7, "sync"),
     ("RTC s=8 (w=10)", 24.0, 61.1, "rtc"), ("RTC s=8 (w=3)", 22.5, 73.3, "rtc"), ("RTC s=d", 37.6, 63.3, "rtc"),
     ("A thr .10", 21.2, 53.3, "sch"), ("A thr .22", 16.0, 51.1, "sch"), ("B Q-learn", 15.9, 53.0, "sch")]
ST = {"sync": (GRAY, "s"), "rtc": (BLUE, "^"), "sch": (ORANGE, "D")}
OFF = {"sync h50": (-7, -3, "right"), "sync h8": (-7, -3, "right"), "RTC s=8 (w=10)": (7, -3, "left"),
       "RTC s=8 (w=3)": (7, -3, "left"), "RTC s=d": (0, 8, "center"), "A thr .10": (0, -14, "center"),
       "A thr .22": (-7, -9, "right"), "B Q-learn": (-7, 3, "right")}
for name, q, s, k in P:
    c, m = ST[k]
    ax.plot(q, s, m, color=c, ms=7, mec="white", mew=1, zorder=4)
    o = OFF[name]; ax.annotate(name, (q, s), xytext=o[:2], textcoords="offset points", fontsize=7, color=INK, ha=o[2])
ax.plot(21.5, 81.1, "*", color=AQUA, ms=11, mec="white", mew=0.8, zorder=5)
ax.annotate("zero-delay sync h8 (ideal)", (21.5, 81.1), xytext=(8, 4), textcoords="offset points", fontsize=7, color=INK)
for lab, (c, m) in [("sync (hold during inference)", ST["sync"]), ("RTC", ST["rtc"]), ("scheduler on RTC (A, B)", ST["sch"])]:
    ax.plot([], [], m, color=c, ms=6, label=lab)
ax.legend(fontsize=7, frameon=False, loc="lower right")
ax.set_xlabel("queries per episode (GPU cost)"); ax.set_ylabel("success rate (%), 90 eps")
ax.set_ylim(40, 90); ax.set_xlim(0, 42)
ax.set_title("SmolVLA on LIBERO-Object, inference delay d = 4 steps", fontsize=9, color=INK, loc="left")
fig.tight_layout(); fig.savefig("fig_baseline_frontier.png"); plt.close(fig)

# --- fig 2: h sweep by condition
fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200)
for ys, c, lab in [(NONE, BLUE, "no push"), (MILD, AQUA, "mild push (1-2 cm)"), (MOD, ORANGE, "moderate push (2-4 cm)")]:
    ax.plot(H, ys, "-o", color=c, lw=2, ms=4, mec="white", mew=0.8)
    ax.text(46, ys[-1], lab, fontsize=7, color=INK, va="center")
ax.set_xlabel("execution horizon h (steps before re-query)"); ax.set_ylabel("success rate (%), 30 eps each")
ax.set_xticks(H); ax.set_xlim(3, 62); ax.set_ylim(30, 100)
ax.set_title("Async, d = 4: long h hurts even without push", fontsize=9, color=INK, loc="left")
fig.tight_layout(); fig.savefig("fig_hsweep_cond.png"); plt.close(fig)
