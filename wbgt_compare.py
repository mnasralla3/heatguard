import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Compares the simplified site WBGT (psychrometric wet bulb + parametric MRT) with the reference Liljegren et al.
(2008) model (natural wet bulb and globe from solar irradiance), for every minute, site type and real day."""
import json, datetime, numpy as np
import sim, liljegren_py


def site_wbgt_simplified(Ta, RH, S, v, site):
    """Original simplified method: psychrometric wet bulb (Stull 2011) + parametric MRT and ISO 7726 globe."""
    sun, dT, wf = sim.SITES[site]
    ta = Ta + dT * (S / 1000); vv = v * wf
    tmrt = ta + 0.022 * S * sun + 1.5
    tg = np.array([sim.globe_from_mrt(a, m, w) for a, m, w in zip(ta, tmrt, vv)])
    tw = sim.stull_wet_bulb(ta, RH)
    return ta, tg, tw, 0.7 * tw + 0.2 * tg + 0.1 * ta


R = sim.real_days(); out = {}
rows = []
for d in range(len(R["t0"])):
    dt = (datetime.datetime.utcfromtimestamp(int(R["t0"][d]) + 3 * 3600)).date()
    Ta, RH, S, v = sim.day_weather_real(d)
    for site, (sun, dT, wf) in sim.SITES.items():
        ta, tg, tw, wb = site_wbgt_simplified(Ta, RH, S, v, site)
        L = np.array(liljegren_py.wbgt(dt.timetuple().tm_yday, sim.MINUTES, ta, RH, S * sun, v * wf))[[0, 1, 2, 3]]
        rows.append((site, d, wb, L))
for site in sim.SITES:
    cur = np.concatenate([r[2] for r in rows if r[0] == site]); lil = np.concatenate([r[3][3] for r in rows if r[0] == site])
    tn = np.concatenate([r[3][1] for r in rows if r[0] == site]); tp = np.concatenate([r[3][2] for r in rows if r[0] == site])
    m = ~np.isnan(lil)
    cpk = np.array([r[2].max() for r in rows if r[0] == site]); lpk = np.array([np.nanmax(r[3][3]) for r in rows if r[0] == site])
    out[site] = dict(failed=int((~m).sum()), bias_mean=float(np.mean(lil[m] - cur[m])), bias_sd=float(np.std(lil[m] - cur[m])),
                     bias_p95=float(np.percentile(lil[m] - cur[m], 95)), peak_current=float(cpk.mean()), peak_liljegren=float(lpk.mean()),
                     peak_liljegren_max=float(lpk.max()), tnw_minus_tpsy_mean=float(np.nanmean(tn - tp)), tnw_minus_tpsy_max=float(np.nanmax(tn - tp)))
    print(site, {k: round(v, 2) for k, v in out[site].items()})
json.dump(out, open(os.path.join(ROOT, "out", "results_wbgt_compare.json"), "w"), indent=1)
