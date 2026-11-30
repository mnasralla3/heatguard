import json, numpy as np, matplotlib, datetime
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sim
OUT = sim.OUT
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; GRAY = "#8a8a8a"; INK = "#222222"
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "legend.frameon": False, "savefig.dpi": 300})

# ---- Fig 2: real-weather WBGT heat map (days x hours) for open asphalt + site profile on hottest day
R = sim.real_days(); nd = R["temperature_2m"].shape[0]
hours = np.arange(6, 19)
Wmap = np.zeros((nd, hours.size))
for d in range(nd):
    Ta, RH, S, v = sim.day_weather_real(d)
    w = sim.site_wbgt(Ta, RH, S, v, "open_asphalt")[3]
    Wmap[d] = [w[(h - 6) * 60 if h < 18 else -1] for h in hours]
dates = [datetime.datetime.utcfromtimestamp(int(t) + 3 * 3600) for t in R["t0"]]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
im = ax[0].imshow(Wmap, aspect="auto", cmap="YlOrRd", vmin=20, vmax=30, extent=[5.5, 18.5, nd - 0.5, -0.5])
ax[0].axvline(12, color="white", lw=0.8, ls="--"); ax[0].axvline(15, color="white", lw=0.8, ls="--")
ax[0].text(13.5, 1.5, "midday\nban", ha="center", va="top", fontsize=7, color="white")
tk = [i for i, d in enumerate(dates) if d.day in (1, 15)]
ax[0].set_yticks(tk); ax[0].set_yticklabels([dates[i].strftime("%d %b") for i in tk]); ax[0].set_xticks([6, 9, 12, 15, 18])
ax[0].set_xlabel("Local time (h)"); ax[0].set_title("(a) Open-asphalt WBGT, Riyadh 2025", fontsize=9, loc="left")
cb = fig.colorbar(im, ax=ax[0], fraction=0.05, pad=0.02); cb.set_label("WBGT (°C)")
hot = int(np.argmax(R["temperature_2m"].max(1)))
Ta, RH, S, v = sim.day_weather_real(hot); hh = sim.MINUTES / 60
for i, (k, l) in enumerate({"open_asphalt": "Open asphalt", "street_canyon": "Street canyon", "shaded_arcade": "Shaded arcade"}.items()):
    w = sim.site_wbgt(Ta, RH, S, v, k)[3]; ax[1].plot(hh, w, color=C[i], ls=["-", "--", ":"][i], lw=1.6, label=l)
for M, ls in [(300, "-"), (415, "--")]:
    lim = 56.7 - 11.5 * np.log10(M); ax[1].axhline(lim, color=GRAY, lw=0.8, ls=ls); ax[1].text(6.2, lim + 0.15, f"ISO limit {M} W", ha="left", fontsize=6.8, color="#555555")
ax[1].axvspan(12, 15, color="#bbbbbb", alpha=0.25, lw=0); ax[1].set_xlim(6, 18); ax[1].set_xticks([6, 9, 12, 15, 18]); ax[1].grid(color="#eeeeee", lw=0.6)
ax[1].set_xlabel("Local time (h)"); ax[1].set_ylabel("WBGT (°C)"); ax[1].legend(fontsize=7, loc="lower center")
ax[1].set_title(f"(b) Site WBGT, hottest day ({dates[hot].strftime('%d %b')})", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_heatmap.png", bbox_inches="tight"); plt.close(fig)
json.dump(dict(hottest=dates[hot].strftime("%d %b"), ta_max=float(R["temperature_2m"].max()), wbgt_open_max=float(Wmap.max()),
               wbgt_open_mean_shift=float(Wmap[:, [0, 1, 2, 3, 4, 5, 9, 10, 11]].mean()), rh_range=[float(R["relative_humidity_2m"].min()), float(R["relative_humidity_2m"].max())]),
          open(f"{OUT}/weather_stats.json", "w"), indent=1)

# ---- Fig 7: PROSPIE real data
P = json.load(open(f"{OUT}/results_prospie.json")); ex = np.load(f"{OUT}/prospie_example.npz"); err = np.load(f"{OUT}/prospie_err.npy")
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.25]))
t = ex["t"]; ax[0].plot(t, ex["tre"], color=C[1], lw=1.6, label="Rectal (measured)"); ax[0].plot(t, ex["est"], color=INK, ls="--", lw=1.3, label="Kalman from HR")
wk = ex["work"] == 1
for s0 in np.where(np.diff(np.r_[0, wk.astype(int), 0]) != 0)[0].reshape(-1, 2): ax[0].axvspan(t[s0[0]], t[min(s0[1], len(t) - 1)], color="#bbbbbb", alpha=0.25, lw=0)
ax[0].set_xlabel("Trial time (min)"); ax[0].set_ylabel("Core temp. (°C)"); ax[0].legend(fontsize=6.6, loc="upper left"); ax[0].grid(color="#eeeeee", lw=0.6)
ax[0].set_title(f"(a) Example trial (cond. {int(ex['cond'])})", fontsize=8.5, loc="left")
ax[1].hist(err, bins=np.arange(-1.5, 1.55, 0.1), color=C[0], edgecolor="white", lw=0.4)
ax[1].set_xlabel("Estimate − rectal (°C)"); ax[1].set_ylabel("Minutes"); ax[1].set_title(f"(b) RMSE {P['R1']['rmse']:.2f} °C", fontsize=8.5, loc="left")
meths = ["ISO 7243 rule", "Reactive PSI", "Environment-only ML", "Physiology-only ML", "HeatGuard (fused)"]
lab = ["ISO rule", "Reactive PSI", "Env.-only ML", "Phys.-only ML", "HeatGuard"]
for j, (key, mk, nm) in enumerate([("tre38.5_H20", "o", "Tre ≥ 38.5 °C"), ("psi7_H20", "s", "PSI ≥ 7")]):
    vals = [P["R2"][key][m]["AUROC"] for m in meths]
    ax[2].scatter(vals, np.arange(5) + (j - 0.5) * 0.22, marker=mk, s=28, color=[GRAY, GRAY, C[2], C[3], C[4]] if True else None, edgecolor=INK if j else "none", lw=0.6, label=nm, zorder=3)
ax[2].set_yticks(range(5)); ax[2].set_yticklabels(lab); ax[2].invert_yaxis(); ax[2].set_xlim(0.55, 0.95); ax[2].set_xlabel("AUROC (20-min ahead)")
ax[2].grid(axis="x", color="#eeeeee", lw=0.6); ax[2].legend(fontsize=6.6, loc="lower left", handletextpad=0.3)
ax[2].set_title("(c) Early warning, real trials", fontsize=8.5, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_prospie.png", bbox_inches="tight"); plt.close(fig); print("ok")
