import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Export the trained fused model and the real Riyadh weather for the interactive simulator page."""
import json, numpy as np, sim, experiments as ex
from experiments import RNG
H = 20
from sim import MINUTES

profs, days, _ = ex.gen()
n = MINUTES.size
Xa, Ya = [], []
for k, d in enumerate(days):
    per = int(RNG.choice([1, 3, 10]))
    F, _, _ = sim.features(ex.resample(d, ex.fixed_idx(n, per)), 1)
    m = d["on"].copy(); m[-max(ex.HZ):] = False
    Xa.append(F[m]); Ya.append(ex.label_h(d, H)[m])
Xa, Ya = np.vstack(Xa), np.concatenate(Ya)
clf = ex.model().fit(Xa, Ya)
trees = []
for p in clf._predictors:
    nd = p[0].nodes
    trees.append(dict(f=nd["feature_idx"].tolist(), th=[round(float(x), 6) for x in nd["num_threshold"]],
                      l=nd["left"].tolist(), r=nd["right"].tolist(), leaf=nd["is_leaf"].astype(int).tolist(),
                      v=[round(float(x), 6) for x in nd["value"]]))
base = float(np.ravel(clf._baseline_prediction)[0])
# parity check against sklearn
def pj(x):
    raw = base
    for t in trees:
        i = 0
        while not t["leaf"][i]: i = t["l"][i] if x[t["f"][i]] <= t["th"][i] else t["r"][i]
        raw += t["v"][i]
    return 1 / (1 + np.exp(-raw))
idx = np.random.default_rng(0).choice(len(Xa), 500, replace=False)
diff = np.max(np.abs(np.array([pj(Xa[i]) for i in idx]) - clf.predict_proba(Xa[idx])[:, 1]))
res = json.load(open(f"{sim.OUT}/results2.json"))
thr = res["E1"]["20"]["HeatGuard (fused)"]["threshold"]
model = dict(base=base, trees=trees, threshold=round(float(thr), 3))
R = sim.real_days(); import datetime
days_js = []
for i in range(R["temperature_2m"].shape[0]):
    dt = datetime.datetime.utcfromtimestamp(int(R["t0"][i]) + 3 * 3600)
    days_js.append(dict(date=dt.strftime("%d %b"), t=R["temperature_2m"][i].round(1).tolist(), rh=R["relative_humidity_2m"][i].round(0).tolist(),
                        s=R["shortwave_radiation"][i].round(0).tolist(), w=R["wind_speed_10m"][i].round(2).tolist()))
    wxi = sim.day_weather_real(i)
    days_js[-1]["wb"] = {st: sim.site_wbgt(*wxi, st)[3][::5].round(2).tolist() for st in sim.SITES}
hottest = int(np.argmax(R["temperature_2m"].max(1)))
wx = dict(days=days_js, hottest=hottest)
html = open(os.path.join(ROOT, "sim_app/template.html")).read()
html = html.replace("/*WEATHER*/null", json.dumps(wx, separators=(",", ":"))).replace("/*MODEL*/null", json.dumps(model, separators=(",", ":")))
open(os.path.join(ROOT, "sim_app/index.html"), "w").write(html)
print("parity max diff", diff, "threshold", thr, "nodes", sum(len(t["f"]) for t in trees), "size KB", len(html) / 1024)
