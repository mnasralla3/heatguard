import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon
OUT = os.path.join(ROOT, "out")
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"], "font.size": 8})
C = dict(sense="#257de0", edge="#00b894", city="#f2a600", resp="#ee7fac", data="#8a8a8a", heat="#f47230", ink="#222222")
fig, ax = plt.subplots(figsize=(7.4, 4.9)); ax.axis("off"); ax.set_xlim(0, 120); ax.set_ylim(0, 76)

def panel(x, y, w, h, col, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=col + "14", ec=col, lw=1.1))
    ax.text(x + 1.5, y + h - 1.6, title, fontsize=8.6, weight="bold", va="top", color=C["ink"])

def chip(x, y, w, h, col, title, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc="white", ec=col, lw=1))
    ax.text(x + w / 2, y + h - 1.3 if sub else y + h / 2, title, ha="center", va="top" if sub else "center", fontsize=7.0, weight="bold", color=C["ink"])
    if sub: ax.text(x + w / 2, y + h - 3.9, sub, ha="center", va="top", fontsize=6.0, color="#444444", linespacing=1.25)

def arrow(x1, y1, x2, y2, lab="", col="#555555", ls="-", off=(0, 1.2)):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, ls=ls, shrinkA=1, shrinkB=1))
    if lab: ax.text((x1 + x2) / 2 + off[0], (y1 + y2) / 2 + off[1], lab, ha="center", fontsize=6.3, color="#444444")

# ---- tiers
panel(1, 17, 33, 57, C["sense"], "Sensing tier")
panel(41, 17, 38, 57, C["edge"], "Edge tier (MEC server or Jetson)")
panel(86, 17, 33, 57, C["city"], "City tier")

# street node icon
ax.add_patch(Rectangle((4, 50), 1.0, 13, fc="#666666")); ax.add_patch(Circle((4.5, 64.2), 1.8, fc="#333333"))
ax.add_patch(Rectangle((5.4, 56), 3.6, 3, fc="white", ec=C["sense"], lw=1))
chip(10.5, 49, 22.5, 17.5, C["sense"], "Street nodes (3 site types)", "air temp., RH, solar,\nwind, 150 mm black globe\nWBGT every 1 min\nLoRaWAN / Wi-Fi / 5G")
# wearable icon
ax.add_patch(FancyBboxPatch((3.6, 30.5), 4.0, 6, boxstyle="round,pad=0.2,rounding_size=1.2", fc="#333333"))
ax.add_patch(Rectangle((4.8, 27), 1.6, 3.5, fc="#777777")); ax.add_patch(Rectangle((4.8, 36.6), 1.6, 3.5, fc="#777777"))
ax.add_patch(FancyBboxPatch((4.2, 31.8), 2.8, 3.6, boxstyle="round,pad=0.1,rounding_size=0.6", fc=C["heat"]))
chip(10.5, 24, 22.5, 17.5, C["sense"], "Wearable (per worker)", "PPG heart rate, skin temp.,\naccelerometer (activity)\nrisk-tiered reports +\nsend-on-delta over BLE")
ax.text(17.5, 19.0, "Real input: Riyadh ERA5 weather", ha="center", fontsize=6.2, color="#444444", style="italic")

# edge pipeline
steps = [("1  Site-matched WBGT", "Stull wet bulb + ISO 7726 globe;\nISO 7243 limit for workload"),
         ("2  Core temperature", "Kalman filter from HR\n(Buller et al.)"),
         ("3  12 features", "environment · physiology · activity"),
         ("4  Fused risk model", "80 trees, ~15 KB, < 1 ms;\nP(PSI ≥ 7 in 10–30 min)"),
         ("5  Reporting policy", "risk tier → 1 / 3 / 10 min")]
y = 67.0
for i, (t, s) in enumerate(steps):
    chip(43, y - 8.0, 34, 8.0, C["edge"], t, s)
    if i < len(steps) - 1: arrow(60, y - 8.1, 60, y - 9.5)
    y -= 9.7

# city tier
chip(89, 50, 27, 16.5, C["city"], "Heat-risk dashboard", "district WBGT map\n15-min risk summaries\npseudonymous, no raw\nphysiology")
chip(89, 25, 27, 16.5, C["resp"], "Response", "worker and supervisor alert\n(rest, shade, hydrate)\nescalation to EMS\nif strain persists")

# flows
arrow(33.3, 60, 42.7, 62, "WBGT", C["sense"], off=(0, 1.6))
arrow(33.3, 36, 42.7, 52, "", C["sense"])
ax.text(37.6, 32.5, "HR, Tsk,\nactivity", ha="center", fontsize=6.0, color="#444444")
arrow(42.7, 26, 33.3, 28, "", C["edge"], ls="--")
ax.text(37.6, 22.0, "reporting\nperiod", ha="center", fontsize=6.0, color="#444444")
arrow(77.3, 58, 88.7, 58, "", C["edge"])
ax.text(83, 59.5, "summaries", ha="center", fontsize=6.0, color="#444444")
arrow(77.3, 33, 88.7, 33, "", C["edge"])
ax.text(83, 34.5, "alerts", ha="center", fontsize=6.0, color="#444444")

# evaluation strip
ax.add_patch(FancyBboxPatch((1, 1), 118, 12.5, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#f4f4f4", ec="#bbbbbb", lw=0.8))
ax.text(2.5, 11.6, "Evaluation data", fontsize=8.2, weight="bold", va="top")
ev = [("Real weather", "Open-Meteo / ERA5, Riyadh,\n1 Jul – 31 Aug 2025", C["sense"]),
      ("Real physiology", "PROSPIE: 154 heat trials, 40 people,\nrectal temp., HR, skin temp.", C["heat"]),
      ("Simulated cohort", "40 workers × 20 real-weather\ndays, 7,200 worker-hours", C["data"])]
for i, (t, s, col) in enumerate(ev):
    x = 20 + i * 34
    ax.add_patch(Circle((x, 6.5), 1.4, fc=col)); ax.text(x + 2.5, 9.2, t, fontsize=7.4, weight="bold", va="top")
    ax.text(x + 2.5, 6.4, s, fontsize=6.3, va="top", color="#444444", linespacing=1.2)
fig.savefig(f"{OUT}/fig1_system.png", dpi=300, bbox_inches="tight"); print("ok")
