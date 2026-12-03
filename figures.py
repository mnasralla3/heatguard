import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = os.path.join(ROOT, "out")
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; GRAY = "#8a8a8a"; INK = "#222222"
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
                     "legend.frameon": False, "savefig.dpi": 300})
r = json.load(open(f"{OUT}/results2.json")); f = np.load(f"{OUT}/fig2.npz"); roc = json.load(open(f"{OUT}/roc20.json"))
hh = f["minutes"] / 60

# ---- Fig 1 architecture
fig, ax = plt.subplots(figsize=(7.0, 3.3)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 48)
def box(x, y, w, h, title, lines, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col + "1f", ec=col, lw=1.2))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=9, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 7.2, "\n".join(lines), ha="center", va="top", fontsize=7.4, color="#333333", linespacing=1.35)
def arrow(x1, y1, x2, y2, t=""):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.1))
    if t: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, t, ha="center", fontsize=6.8, color="#555555")
ax.text(13, 46.5, "Sensing tier", ha="center", fontsize=8, color="#666666", style="italic")
ax.text(50, 46.5, "Edge tier", ha="center", fontsize=8, color="#666666", style="italic")
ax.text(86, 46.5, "City / cloud tier", ha="center", fontsize=8, color="#666666", style="italic")
box(1, 25, 24, 19, "Street nodes", ["Ta, RH, solar, wind", "black-globe / MRT", "WBGT every 1 min", "LoRaWAN / Wi-Fi"], C[0])
box(1, 2, 24, 19, "Wearable", ["HR (PPG), skin temp.", "accelerometer", "risk-tiered reports", "+ send-on-delta (BLE)"], C[1])
box(36, 6, 28, 36, "Edge node (MEC)", ["5G MEC server or Jetson", "site-matched WBGT +", "ISO 7243 limit", "Kalman core-temp. (HR)", "feature builder", "fused risk model", "(80 trees, ~15 KB)", "risk tier -> sampling", "alerts in < 1 ms"], C[2])
box(75, 25, 24, 19, "City dashboard", ["heat-risk map", "15-min summaries", "no raw physiology"], C[3])
box(75, 2, 24, 19, "Response", ["worker / supervisor", "alert (rest, shade,", "hydrate), EMS link"], C[4])
arrow(25.5, 34, 35.5, 30, "WBGT"); arrow(25.5, 15, 35.5, 19, "")
ax.text(30.5, 21.2, "HR, Tsk, act.", ha="center", fontsize=6.8, color="#555555")
arrow(35.5, 12, 25.5, 8, "")
ax.text(30.5, 3.2, "sampling\nperiod", ha="center", fontsize=6.8, color="#555555")
arrow(64.5, 30, 74.5, 34, "")
ax.text(69.5, 35.5, "summaries", ha="center", fontsize=6.8, color="#555555"); arrow(64.5, 16, 74.5, 12, "alerts")
fig.savefig(f"{OUT}/fig1_architecture.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 2 microclimate
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
lab = {"open_asphalt": "Open asphalt", "street_canyon": "Street canyon", "shaded_arcade": "Shaded arcade"}
for i, (k, l) in enumerate(lab.items()):
    sm = np.convolve(f[f"wbgt_{k}"], np.ones(10) / 10, mode="same"); sm[:5] = f[f"wbgt_{k}"][:5]; sm[-5:] = f[f"wbgt_{k}"][-5:]
    ax[0].plot(hh, sm, color=C[i], ls=["-", "--", ":"][i], label=l)
ax[0].axvspan(12, 15, color="#bbbbbb", alpha=0.25, lw=0); ax[0].text(13.5, 31.6, "midday ban", ha="center", fontsize=7, color="#555555")
for M, ls in [(300, "-"), (415, "--")]:
    lim = 56.7 - 11.5 * np.log10(M); ax[0].axhline(lim, color=GRAY, lw=0.9, ls=ls)
    ax[0].text(6.1, lim + (0.25 if M == 300 else -0.75), f"ISO limit {M} W", fontsize=6.8, color="#555555")
ax[0].set_xlabel("Local time (h)"); ax[0].set_ylabel("WBGT (°C)"); ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_xlim(6, 18)
ax[0].set_ylim(20.5, 32.4); ax[0].set_title("(a) WBGT at three street-node sites (10-min mean)", fontsize=9, loc="left")
ax[1].plot(hh, f["Ta"], color=C[1], label="Air temperature (°C)")
ax2 = ax[1]
ax[1].set_xlabel("Local time (h)"); ax[1].set_ylabel("Air temperature (°C)"); ax[1].set_xlim(6, 18)
ax[1].set_title("(b) Air temperature (simulated day 1)", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_microclimate.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 3 example worker
fig, ax = plt.subplots(3, 1, figsize=(7.0, 5.0), sharex=True)
on = f["on"].astype(bool)
def mask(x): y = x.astype(float).copy(); y[~on] = np.nan; return y
ax[0].plot(hh, mask(f["ct"]), color=C[0], label="True core temp.")
ax[0].plot(hh, mask(f["ctest"]), color=C[1], ls="--", label="Kalman estimate from HR")
ax[0].set_ylabel("Core temp. (°C)"); ax[0].legend(fontsize=7, loc="upper left", ncol=2)
ax[1].plot(hh, mask(f["psi"]), color=C[2], label="PSI (ground truth)"); ax[1].axhline(7, color=GRAY, ls="--", lw=0.9)
ax[1].text(17.9, 7.15, "high strain (PSI ≥ 7)", ha="right", fontsize=7, color="#555555"); ax[1].set_ylabel("PSI (0–10)")
ax[2].plot(hh, mask(f["score"]), color=C[3], label="HeatGuard risk (20-min ahead)")
ax[2].axhline(float(f["thr"]), color=GRAY, ls="--", lw=0.9); ax[2].text(17.9, float(f["thr"]) + 0.02, "alert threshold", ha="right", fontsize=7, color="#555555")
ax[2].set_ylabel("Predicted risk"); ax[2].set_xlabel("Local time (h)"); ax[2].legend(fontsize=7, loc="upper left")
for a in ax: a.axvspan(12, 15, color="#bbbbbb", alpha=0.25, lw=0); a.set_xlim(6, 18)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_worker.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 4 ROC H=20
fig, ax = plt.subplots(figsize=(3.5, 3.2))
names = ["ENV_rule (ISO 7243)", "PSI_reactive", "ENV_ML", "PHY_ML", "HeatGuard (fused)"]
disp = ["ISO 7243 rule", "Reactive PSI", "Environment-only ML", "Physiology-only ML", "HeatGuard (fused)"]
sty = [":", "-.", "--", "--", "-"]
for i, (k, d) in enumerate(zip(names, disp)):
    a = r["E1"]["20"][k]["AUROC"]
    ax.plot(roc[k][0], roc[k][1], color=C[i], ls=sty[i], lw=1.8 if i == 4 else 1.3, label=f"{d} ({a:.3f})")
ax.plot([0, 1], [0, 1], color="#cccccc", lw=0.8)
ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.legend(fontsize=6.6, loc="lower right", title="AUROC", title_fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_roc.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 5 policy trade-off (recall with worker-bootstrap 95% CI)
fig, ax = plt.subplots(figsize=(3.8, 3.1))
E3 = r["E3"]; pts = [("1", "1 min"), ("3", "3 min"), ("5", "5 min"), ("10", "10 min")]
def yerr(k): v = E3[k]; return [[100 * (v["recall"] - v["ci"]["recall"][0])], [100 * (v["ci"]["recall"][1] - v["recall"])]]
xs = [E3[k]["reports_per_hour"] for k, _ in pts]; ys = [100 * E3[k]["recall"] for k, _ in pts]
ax.plot(xs, ys, color=GRAY, lw=1, ls="--", zorder=1)
for (k, l), x, y in zip(pts, xs, ys):
    ax.errorbar(x, y, yerr=yerr(k), fmt="o", ms=5, color=GRAY, capsize=1.5, zorder=2, label="Fixed period" if k == "1" else None)
    ax.annotate(l, (x, y), xytext=(4, -10), textcoords="offset points", fontsize=6.5)
for k, l, mk, col in [("dc_fixed", "Duty-cycle-limited fixed", "s", C[3]), ("sod_only", "Send-on-delta + 10-min heartbeat", "^", C[4]),
                      ("adaptive_nosod", "Adaptive, no send-on-delta", "v", C[2]), ("adaptive_fixedlo", "Adaptive, θ_lo = 0.08", "P", C[1]),
                      ("adaptive", "Risk-adaptive (HeatGuard)", "D", C[0])]:
    if k in E3: ax.errorbar(E3[k]["reports_per_hour"], 100 * E3[k]["recall"], yerr=yerr(k), fmt=mk, ms=6 if k != "adaptive" else 7.5, color=col, capsize=1.5, label=l, zorder=3)
ax.set_xlabel("Wearable reports per worker-hour"); ax.set_ylabel("Recall at fold threshold (%)"); ax.legend(fontsize=6, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_policy.png", bbox_inches="tight"); plt.close(fig)
print("ok")
