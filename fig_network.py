import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Network system model figure: devices, access links, edge services, backhaul, city platform,
with message types, sizes and rates as implemented in the simulator."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = os.path.join(ROOT, "out")
E3 = json.load(open(f"{OUT}/results2.json"))["E3"]; NW = json.load(open(f"{OUT}/results_network.json"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"], "font.size": 7.5})
C = dict(dev="#257de0", acc="#6c8ebf", edge="#00b894", back="#8a8a8a", city="#f2a600", ink="#222222")
fig, ax = plt.subplots(figsize=(7.4, 5.4)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 92)

def box(x, y, w, h, col, t, s=None, fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", fc=col + "1c", ec=col, lw=1))
    ax.text(x + w / 2, y + h - 1.0, t, ha="center", va="top", fontsize=fs, weight="bold", color=C["ink"])
    if s: ax.text(x + w / 2, y + h - 3.6, s, ha="center", va="top", fontsize=6.1, color="#333333", linespacing=1.2)

def link(x1, y1, x2, y2, lab, col="#555555", ls="-", dx=0, dy=0, ha="center"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="<|-|>", color=col, lw=1.0, ls=ls, shrinkA=0, shrinkB=0))
    ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, lab, ha=ha, va="center", fontsize=6.1, color="#333333",
            bbox=dict(fc="white", ec="none", pad=0.6))

# layer labels
for y, t in [(86, "Devices"), (66, "Access"), (45, "Edge (MEC)"), (24, "Backhaul"), (9.5, "City")]:
    ax.text(0.5, y, t, fontsize=7.4, weight="bold", color="#666666", rotation=90, va="center")
# devices
box(5, 81, 26, 9.5, C["dev"], "Street nodes (×3 site types)", "temp., RH, sun, wind, globe → WBGT\nreport every 1 min, 12 B")
box(36, 81, 28, 9.5, C["dev"], "Worker wearables", "HR, skin temp., activity, 7 B\n1 / 3 / 10 min by risk tier + send-on-delta")
box(69, 81, 27, 9.5, C["dev"], "Supervisor / worker phone", "receives alerts\n(push, 64 B)")
# access
box(5, 62, 26, 9, C["acc"], "LoRaWAN gateway", "8 uplink channels, 125 kHz\nSF7–SF12")
box(36, 62, 28, 9, C["acc"], "BLE gateway / LoRaWAN / 5G", "wearable uplink; downlink\ncarries next reporting period")
box(69, 62, 27, 9, C["acc"], "5G / Wi-Fi", "alert delivery")
# edge
box(5, 34, 91, 19, C["edge"], "Edge node: MEC server or Jetson AGX Orin", None)
svc = [("Message broker", "MQTT topics per\nnode / wearable"), ("WBGT + site match", "Eqs. (1)–(3)"), ("Kalman core temp.", "Eq. (4)"),
       ("Fused risk model", "80 trees, < 1 ms"), ("Reporting policy", "Algorithm 1"), ("Alert + summary", "debounce 5 min;\n15-min summaries")]
for i, (t, s) in enumerate(svc):
    box(7 + i * 14.7, 36, 13.2, 11, C["edge"], t, s, fs=6.0)
    if i < 5: ax.annotate("", (7 + (i + 1) * 14.7, 41.5), (7 + i * 14.7 + 13.2, 41.5), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.9))
# backhaul + city
box(30, 20, 40, 8, C["back"], "Fibre / 5G backhaul", "alerts + summaries only: ~0.3 kB per worker-hour")
box(5, 4, 43, 10, C["city"], "City heat-risk dashboard", "district WBGT map, risk summaries,\npseudonymous IDs, no raw physiology")
box(53, 4, 43, 10, C["city"], "Response services", "employer / safety officer, MHRSD\nreporting channel, EMS escalation")
# links
link(18, 81, 18, 71.4, "LoRaWAN uplink", dx=1, ha="left")
link(50, 81, 50, 71.4, "BLE (or LoRaWAN)", dx=1, ha="left")
link(82.5, 81, 82.5, 71.4, "push", dx=1, ha="left")
link(18, 62, 18, 53.4, "IP")
link(50, 62, 50, 53.4, "IP")
link(82.5, 62, 82.5, 53.4, "IP")
link(50, 34, 50, 28.4, "")
link(40, 20, 26.5, 14.4, ""); link(60, 20, 74.5, 14.4, "")
fig.savefig(f"{OUT}/fig_network.png", dpi=300, bbox_inches="tight"); print("ok")
