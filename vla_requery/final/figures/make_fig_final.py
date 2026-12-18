"""Final-report figures (numbers from sim_env/rtc_eval/results/final_results2_notes.md, Dec 16).
fig_pred_vs_obs.png : predicted (deadline model, h24 base only) vs observed paired oracle gain
fig_query_frontier.png : paired gain vs queries/episode, fixed-h curve vs schedulers/sensors (d4_td5, d4_td5b)"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
# setting: (pred, predlo, predhi, obs, obs90)
S = {"d0_td3": (1.7, 0, 7.8, -1.1, 2.9), "d0_td4": (0, 0, 4.2, 1.1, 2.9), "d0_td5": (0, 0, 3.9, 1.1, 3.4),
     "d4_td4": (4.0, 0, 9.1, -1.7, 3.3), "d4_td5a": (3.5, 0, 8.5, 3.9, 3.3), "d4_td5b": (0, 0, 3.2, 1.7, 2.7),
     "d4_td5c": (3.3, 0, 7.5, 1.6, 3.2), "d4_td6": (3.6, 0, 7.5, 5.0, 3.5), "d8_td5": (3.5, 0, 10.2, -1.1, 1.8),
     "d8_td6": (1.2, 0, 9.2, -2.2, 2.2), "goal_d4_td5": (0, 0, 1.0, 4.4, 4.3), "strong": (6.3, 1.6, 11.9, 0.0, 2.6)}
fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=200)
ax.plot([-4, 13], [-4, 13], color=GRAY, lw=1, ls="--", zorder=1); ax.text(8.6, 9.2, "obs = pred", color=INK2, fontsize=7, rotation=0)
ax.axhline(0, color="#e0e0e0", lw=0.8, zorder=0)
for k, (p, lo, hi, o, e) in S.items():
    ax.errorbar(p, o, xerr=[[p - lo], [hi - p]], yerr=e, fmt="o", ms=5, color=BLUE, ecolor=BLUE, elinewidth=0.6, alpha=0.75,
                capsize=0, zorder=3, mec="white", mew=1)
    OFF = {"d0_td4": (-0.15, -0.75, "right"), "d0_td5": (None, None, None), "d4_td5b": (0.2, 0.3, "left"),
           "d4_td5c": (0.2, -0.8, "left"), "d8_td5": (-0.2, -0.75, "right"), "d4_td4": (0.2, -0.75, "left"),
           "d8_td6": (-0.2, -0.75, "right"), "goal_d4_td5": (0.2, 0.3, "left")}
    dx, dy, ha = OFF.get(k, (0.25, 0.25, "left"))
    if dx is None: continue
    ax.text(p + dx, o + dy, "d0_td4, d0_td5" if k == "d0_td4" else k, fontsize=6.5, color=INK, ha=ha)
ax.errorbar(2.4, 2.3, yerr=1.8, fmt="D", ms=6, color=ORANGE, elinewidth=1.2, capsize=0, zorder=4, mec="white", mew=1)
ax.text(2.7, 2.6, "d4_td5 pooled (n=610)", fontsize=6.5, color=INK)
ax.set_xlabel("predicted oracle gain (pp), h24 base only"); ax.set_ylabel("observed paired gain (pp), 90% CI")
ax.set_xlim(-2.2, 13); ax.set_ylim(-5, 10)
ax.set_title("Deadline model: predicted vs observed", fontsize=9, color=INK, loc="left")
fig.tight_layout(); fig.savefig("fig_pred_vs_obs.png"); plt.close(fig)

# frontier: name -> (q/ep, gain, ci, kind)
F = {"d4_td5 (init 25-42)": {"h24": (11.4, 0, 0, "fix"), "h8": (32.0, 10.6, 6.1, "fix"), "h5": (51.0, 11.7, 5.7, "fix"),
        "div .22": (34.6, 16.7, 6.3, "div"), "div .10": (48.6, 11.1, 5.6, "div"),
        "LiDAR 3mm": (17.0, 5.0, 4.5, "sen"), "LiDAR 1cm": (23.3, 11.7, 6.0, "sen"), "tracker 0.5cm": (12.1, 4.4, 3.4, "sen"),
        "tracker 1cm": (14.8, 1.1, 4.3, "sen"), "tracker 1.5cm": (23.0, 7.2, 5.8, "sen"),
        "oracle": (11.5, 3.9, 3.3, "ora"), "random": (11.9, -1.1, 3.2, "rnd")},
     "d4_td5b (init 43-60)": {"h24": (11.6, 0, 0, "fix"), "h8": (31.5, 16.1, 5.8, "fix"), "h5": (50.2, 17.8, 5.8, "fix"),
        "div .22": (35.6, 16.7, 5.3, "div"), "div .10": (47.9, 19.4, 5.8, "div"),
        "LiDAR 3mm": (17.4, 7.8, 4.6, "sen"), "tracker 1cm": (14.6, 8.3, 4.3, "sen"),
        "oracle": (11.8, 1.7, 2.7, "ora"), "random": (12.1, 1.7, 3.0, "rnd")}}
ST = {"div": (ORANGE, "s", "divergence scheduler"), "sen": (AQUA, "^", "realistic sensor"), "ora": (BLUE, "o", "oracle trigger"),
      "rnd": (GRAY, "o", "random trigger")}
fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.6), dpi=200, sharey=True)
for ax, (title, D) in zip(axs, F.items()):
    fx = sorted([v for v in D.values() if v[3] == "fix"])
    ax.plot([v[0] for v in fx], [v[1] for v in fx], color=INK, lw=2, zorder=2, label="fixed h (24, 8, 5)")
    ax.fill_between([v[0] for v in fx], [v[1] - v[2] for v in fx], [v[1] + v[2] for v in fx], color="#e6e6e6", zorder=1, lw=0)
    for n, v in zip(["h24", "h8", "h5"], fx): ax.text(v[0] + (0 if n != "h24" else -0.5), v[1] - 3.0, n, fontsize=7, color=INK2, ha="center")
    seen = set()
    for n, (q, g, e, k) in D.items():
        if k == "fix": continue
        c, m, lab = ST[k]
        ax.errorbar(q, g, yerr=e, fmt=m, ms=6, color=c, elinewidth=0.8, capsize=0, zorder=3, mec="white", mew=1,
                    label=None if k in seen else lab); seen.add(k)
        OFF = {"oracle": (-0.8, 0.0, "right"), "random": (0.8, -2.2, "left"), "tracker 0.5cm": (0.6, 2.4, "left"),
               "tracker 1cm": (0.8, -1.2, "left"), "LiDAR 3mm": (0.8, -0.2, "left"), "tracker 1.5cm": (0.8, -1.6, "left"),
               "LiDAR 1cm": (0.8, 0.6, "left"), "div .22": (0.8, 0.6, "left"), "div .10": (-0.8, 1.2, "right")}
        if title.startswith("d4_td5b"): OFF.update({"tracker 1cm": (-0.8, 0.8, "right"), "LiDAR 3mm": (0.8, -1.0, "left"),
                                                   "oracle": (-0.8, 1.2, "right"), "random": (0.8, -1.6, "left")})
        dx, dy, ha = OFF.get(n, (0.8, 0.6, "left"))
        ax.text(q + dx, g + dy, n, fontsize=6.5, color=INK, ha=ha)
    ax.axhline(0, color="#e0e0e0", lw=0.8, zorder=0)
    ax.set_xlim(5, 53); ax.set_title(title, fontsize=9, color=INK, loc="left"); ax.set_xlabel("queries per episode")
axs[0].set_ylabel("paired success gain vs h24 (pp)")
axs[1].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig("fig_query_frontier.png"); plt.close(fig)
