"""A (rule-based adaptive RTC) vs baselines, 256px, libero_object, 90 eps each. Numbers from check.sh full256 (Dec 16 01:31 UTC)."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = {  # method: {delay: (success %, queries/ep)}
 "sync h50":  {"fixed4": (55.6, 4.3),  "measured": (55.6, 3.9)},
 "sync h8":   {"fixed4": (66.7, 19.8), "measured": (46.7, 17.2)},
 "async h8":  {"fixed4": (80.0, 21.1), "measured": (62.2, 22.0)},
 "RTC h8":    {"fixed4": (61.1, 24.0), "measured": (37.8, 19.5)},
 "RTC s=d":   {"fixed4": (63.3, 37.6), "measured": (42.2, 20.3)},
 "A thr 0.1": {"fixed4": (53.3, 21.2), "measured": (40.0, 17.3)},
 "A thr 0.22":{"fixed4": (51.1, 16.0), "measured": (37.8, 16.2)},
}
mk = {"sync h50":"s","sync h8":"s","async h8":"^","RTC h8":"o","RTC s=d":"o","A thr 0.1":"*","A thr 0.22":"*"}
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4), sharey=True)
for ax, dl, title in zip(axs, ["fixed4", "measured"], ["fixed delay d=4 (200 ms)", "measured delay (d≈8-11)"]):
    for i, (m, v) in enumerate(D.items()):
        s, q = v[dl]; ax.errorbar(q, s, yerr=1.96*(s*(100-s)/90)**.5, marker=mk[m], ms=10 if "A" in m else 7, capsize=3, ls="none", label=m, color=f"C{i}")
    ax.set_title(title); ax.set_xlabel("queries / episode"); ax.grid(alpha=.3)
axs[0].set_ylabel("success % (95% CI)"); axs[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.suptitle("SmolVLA LIBERO-Object, 256px, 90 eps/method"); fig.tight_layout()
fig.savefig("plots/a_vs_baseline_256.png", dpi=150); print("ok")
