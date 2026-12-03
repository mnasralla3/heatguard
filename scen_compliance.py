import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Sensitivity of the closed-loop scenarios to worker behaviour: share of alerts acted on (compliance)
and delay between an alert and the start of the cooling break. Typical days, 30% unacclimatized."""
import json, numpy as np, sim
import scenarios as sc

OUT = os.path.join(ROOT, "out")
BAN = (12, 15)
R = sim.real_days(); typical = np.linspace(0, 61, 12).round().astype(int)
VAR = {"Ban only": ("none", None, 1.0, 0)}
for c in [1.0, 0.9, 0.7, 0.5]:
    VAR[f"ISO, comply {int(c*100)}%"] = ("iso", None, c, 0)
    VAR[f"HeatGuard, comply {int(c*100)}%"] = ("heatguard", sc.THR, c, 0)
for c0, kap in [(0.9, 0.3), (0.9, 0.6)]:
    VAR[f"ISO, fatigue {c0}/{kap}"] = ("iso", None, 1.0, 0, (c0, kap))
    VAR[f"HeatGuard, fatigue {c0}/{kap}"] = ("heatguard", sc.THR, 1.0, 0, (c0, kap))
for dl in [5, 10]:
    VAR[f"ISO, delay {dl} min"] = ("iso", None, 1.0, dl)
    VAR[f"HeatGuard, delay {dl} min"] = ("heatguard", sc.THR, 1.0, dl)
r = np.random.default_rng(5)
profs = sim.make_profiles(40, r)
for p in profs:
    p["acclimatized"] = bool(r.random() >= 0.30)
    p["sens"] = float(np.clip(r.normal(1.0 if p["acclimatized"] else 1.35, 0.18), 0.6, 1.9))
res = {k: dict(strain=0, work=0, breaks=0, ignored=0) for k in VAR}
for d in typical:
    wx = sim.day_weather_real(int(d)); cache = {s: sim.site_wbgt(*wx, s) for s in sim.SITES}
    for wi, p in enumerate(profs):
        plan = sc.plan_day(r, p)
        noise = dict(ct=r.normal(0, 0.004, sc.n), hr=r.normal(0, sim.PHYS["hr_noise"], sc.n), tsk=r.normal(0, 0.25, sc.n), act=r.normal(0, 0.05, sc.n))
        for k, v in VAR.items():
            pol, thr, c, dl = v[:4]; fat = v[4] if len(v) > 4 else None
            crng = np.random.default_rng(1000 * int(d) + wi)          # same compliance draws for every policy
            o = sc.run_day(p, plan, noise, cache, wx, pol, thr, BAN, comply=c, delay=dl, crng=crng, fatigue=fat)
            for f in res[k]: res[k][f] += o[f]
    print("day", d, flush=True)
wd = len(typical) * 40; base = res["Ban only"]
out = {k: dict(strain_min_per_worker_day=v["strain"] / wd, work_hours_per_worker_day=v["work"] / 60 / wd,
               breaks_per_worker_day=v["breaks"] / wd, ignored_per_worker_day=v["ignored"] / wd,
               strain_reduction_vs_ban_only=1 - v["strain"] / max(1, base["strain"])) for k, v in res.items()}
for k, v in out.items(): print(k, {a: round(b, 3) for a, b in v.items()})
json.dump(out, open(os.path.join(OUT, "results_compliance.json"), "w"), indent=1)
