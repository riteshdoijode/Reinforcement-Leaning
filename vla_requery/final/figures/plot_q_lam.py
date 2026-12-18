# Success vs queries/episode for the Q-scheduler λ sweep (measured delay, libero_object, 90 eps per point).
# Numbers copied from check.sh "| all |" rows (Dec 15 20:51 UTC). Q points = mean over 3 seeds, bars = seed min/max.
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
base = {"sync h=50": (4.0, 50.0), "async h=8": (21.5, 65.6), "RTC s=d": (19.4, 42.2), "RTC h=8": (19.2, 40.0),
        "RTC rule thr=0.1": (17.5, 38.9), "RTC rule thr=0.22": (16.3, 38.9)}
q = {0.03: ([15.3, 14.1, 15.3], [18.9, 37.8, 32.2]), 0.1: ([13.2, 15.1, 17.1], [40.0, 36.7, 16.7]),
     0.3: ([14.8, 14.9, 15.9], [17.8, 25.6, 35.6]), 1.0: ([14.3, 14.0, 14.7], [17.8, 38.9, 17.8])}
fig, ax = plt.subplots(figsize=(6.4, 4.2))
off = {"RTC s=d": (6, 6), "RTC h=8": (6, -12), "RTC rule thr=0.1": (-20, 10), "RTC rule thr=0.22": (-70, -14)}
for k, (x, y) in base.items():
    ax.scatter(x, y, color="0.45", marker="s", zorder=3)
    ax.annotate(k, (x, y), xytext=off.get(k, (4, 4)), textcoords="offset points", fontsize=8)
for lam, (xs, ys) in q.items():
    x, y = np.mean(xs), np.mean(ys)
    ax.errorbar(x, y, yerr=[[y - min(ys)], [max(ys) - y]], fmt="o", color="C0", capsize=3, zorder=4)
    ax.annotate(f"Q λ={lam}", (x, y), xytext={0.03: (-62, -3), 0.1: (8, 4), 0.3: (8, -8), 1.0: (-58, -3)}[lam], textcoords="offset points", fontsize=8, color="C0")
ax.set_xlabel("queries per episode"); ax.set_ylabel("success rate (%)"); ax.set_ylim(0, 75)
ax.set_title("LIBERO-Object, SmolVLA, measured delay (d≈11 steps)"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("plots/q_lambda_sweep.png", dpi=150)
