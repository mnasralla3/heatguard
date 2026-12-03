import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Figure: packet-level LoRaWAN simulation (delivery vs load, loss causes, alert-delivery delay)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
OUT = os.path.join(ROOT, "out")
R = json.load(open(os.path.join(OUT, "results_netsim.json"))); CDF = json.load(open(os.path.join(OUT, "netsim_cdf.json")))
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"], "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "legend.frameon": False})
POL = [("1min", "Fixed 1 min", "#c0392b"), ("5min", "Fixed 5 min", "#7f8c8d"), ("adaptive", "Risk-adaptive (HeatGuard)", "#16a085")]
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.1), gridspec_kw={"width_ratios": [1.1, 1.0, 1.1]})
# (a) delivery vs load
for k, lab, c in POL:
    N = sorted(int(n) for n in R["pdr"][k]); y = [R["pdr"][k][str(n)]["pdr"] for n in N]; e = [R["pdr"][k][str(n)]["pdr_sd"] for n in N]
    ax[0].errorbar(N, y, yerr=e, fmt="-o", color=c, ms=3.5, lw=1.5, capsize=2, label=lab)
ax[0].axhline(0.9, ls="--", color="#555555", lw=0.8)
_ad = [(int(n), v["pdr"]) for n, v in sorted(R["pdr"]["adaptive"].items(), key=lambda kv: int(kv[0]))]
for (n1, p1), (n2, p2) in zip(_ad, _ad[1:]):
    if p1 >= 0.9 > p2:
        xc = float(np.exp(np.log(n1) + (p1 - 0.9) / (p1 - p2) * (np.log(n2) - np.log(n1))))
        ax[0].plot([xc], [0.9], marker="v", color="#16a085", ms=6, zorder=5); ax[0].annotate(f"≈{int(round(xc, -1)):,}", (xc, 0.9), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=6.5, color="#16a085")
ax[0].axhline(0.9, ls="--", color="#555555", lw=0.0); ax[0].text(5200, 0.905, "90%", fontsize=7, ha="right", va="bottom", color="#555555")
ax[0].set_xscale("log"); ax[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax[0].set_xticks([250, 500, 1000, 2000, 5000]); ax[0].set_xticklabels(["250", "500", "1k", "2k", "5k"])
ax[0].set_xlabel("Workers per gateway"); ax[0].set_ylabel("Report delivery ratio"); ax[0].set_ylim(0, 1.02)
ax[0].set_title("(a) Delivery vs. load", fontsize=8.5, loc="left"); ax[0].grid(color="#eeeeee", lw=0.6); ax[0].legend(fontsize=6.8, loc="lower left")
# (b) loss causes at N = 1000
cats = [("suppressed_duty", "Blocked by 1% duty cycle", "#f5b041"), ("loss_coverage", "Below sensitivity", "#aab7b8"),
        ("loss_demod", "Gateway demodulators busy", "#5d6d7e"), ("loss_collision", "Same-SF collision", "#c0392b")]
x = np.arange(3); bottom = np.zeros(3)
for key, lab, c in cats:
    v = np.array([R["pdr"][k]["1000"][key] for k, _, _ in POL]) * 100
    ax[1].bar(x, v, 0.6, bottom=bottom, color=c, label=lab); bottom += v
for i, b in enumerate(bottom): ax[1].text(i, b + 0.8, f"{b:.1f}%", ha="center", fontsize=7)
ax[1].set_xticks(x); ax[1].set_xticklabels(["Fixed\n1 min", "Fixed\n5 min", "Risk-\nadaptive"], fontsize=7.5)
ax[1].set_ylabel("Reports not delivered (%)"); ax[1].set_title("(b) Loss causes, 1000 workers", fontsize=8.5, loc="left")
ax[1].legend(fontsize=6.5, loc="upper right"); ax[1].grid(axis="y", color="#eeeeee", lw=0.6); ax[1].set_ylim(0, max(bottom) * 1.25)
# (c) CDF of network-added alert delay at N = 1000
for k, lab, c in POL:
    lab2 = ("Risk-adaptive, at-risk tier" if k == "adaptive" else lab)
    ax[2].plot(CDF[k]["x"], CDF[k]["y"], color=c, lw=1.6, label=lab2)
ax[2].axvline(1200, ls="--", color="#555555", lw=0.8); ax[2].text(1100, 0.62, "20-min\nhorizon", fontsize=6.8, ha="right", color="#555555")
ax[2].set_xscale("log"); ax[2].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax[2].set_xlim(0.3, 3000); ax[2].set_ylim(0, 1.01)
ax[2].set_xticks([1, 10, 60, 300, 1200]); ax[2].set_xticklabels(["1 s", "10 s", "1 min", "5 min", "20 min"])
ax[2].set_xlabel("Network-added alert delay"); ax[2].set_ylabel("Cumulative fraction of reports")
ax[2].set_title("(c) Alert-delivery delay, 1000 workers", fontsize=8.5, loc="left"); ax[2].grid(color="#eeeeee", lw=0.6); ax[2].legend(fontsize=6.8, loc="lower right", bbox_to_anchor=(0.98, 0.04))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_netsim.png"), dpi=300, bbox_inches="tight")
