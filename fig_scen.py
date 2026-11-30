import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.path.join(ROOT, "out")
SC = json.load(open(f"{OUT}/results_scenarios.json"))["scenarios"]; SW = json.load(open(f"{OUT}/results_sweep.json"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"], "font.size": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "legend.frameon": False})
C = {"Ban only (MHRSD 12:00-15:00)": "#8a8a8a", "Ban + ISO 7243 work-rest": "#257de0", "Ban + HeatGuard alerts": "#00b894", "Stricter ban 11:00-16:00 (hypothetical)": "#f47230"}
LAB = {"Ban only (MHRSD 12:00-15:00)": "Ban only", "Ban + ISO 7243 work-rest": "Ban + ISO rule", "Ban + HeatGuard alerts": "Ban + HeatGuard", "Stricter ban 11:00-16:00 (hypothetical)": "Stricter ban"}
scen = [("A_typical_30pct_unaccl", "Typical\ndays"), ("B_hottest_30pct_unaccl", "Hottest\ndays"), ("C_hottest_70pct_unaccl", "Hottest, 70%\nunacclimat.")]
fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
w = 0.2; x = np.arange(3)
for j, (k, col) in enumerate(C.items()):
    ax[0].bar(x + (j - 1.5) * w, [SC[s][k]["strain_min_per_worker_day"] for s, _ in scen], w * 0.92, color=col, label=LAB[k])
    ax[1].bar(x + (j - 1.5) * w, [SC[s][k]["work_hours_per_worker_day"] for s, _ in scen], w * 0.92, color=col)
for a, t, yl in [(ax[0], "(a) High strain (PSI ≥ 7)", "Minutes per worker-day"), (ax[1], "(b) Productive work", "Hours per worker-day")]:
    a.set_xticks(x); a.set_xticklabels([l for _, l in scen], fontsize=7); a.set_title(t, fontsize=8.5, loc="left"); a.set_ylabel(yl); a.grid(axis="y", color="#eeeeee", lw=0.6)
ax[1].set_ylim(4.5, 7.3)
ax[0].legend(fontsize=6.8, loc="upper left")
# trade-off on typical days
pts = {k: v for k, v in SW.items()}
hg = sorted([(float(k.split("_")[1]), v) for k, v in pts.items() if k.startswith("hg_")])
ax[2].plot([v["work_hours_per_worker_day"] for _, v in hg], [v["strain_min_per_worker_day"] for _, v in hg], "-o", color=C["Ban + HeatGuard alerts"], ms=5, lw=1.5, label="HeatGuard (threshold sweep)")
for t, v in hg:
    if t in (0.041, 0.15, 0.4): ax[2].annotate(f"θ={t:g}", (v["work_hours_per_worker_day"], v["strain_min_per_worker_day"]), xytext=(-6, 7), ha="right", textcoords="offset points", fontsize=6.5, color="#333333")
for k, key in [("iso", "Ban + ISO 7243 work-rest"), ("strict", "Stricter ban 11:00-16:00 (hypothetical)"), ("ban", "Ban only (MHRSD 12:00-15:00)")]:
    v = pts[k]; ax[2].plot(v["work_hours_per_worker_day"], v["strain_min_per_worker_day"], "s", color=C[key], ms=6, label=LAB[key])
ax[2].set_xlabel("Productive hours per worker-day"); ax[2].set_ylabel("High-strain min per worker-day"); ax[2].grid(color="#eeeeee", lw=0.6)
ax[2].set_title("(c) Trade-off, typical days", fontsize=8.5, loc="left"); ax[2].legend(fontsize=6.3, loc="center left", bbox_to_anchor=(0.0, 0.62))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_scenarios.png", dpi=300, bbox_inches="tight"); print("ok")
