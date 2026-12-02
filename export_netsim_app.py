import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Builds sim_app/network.html: embeds the replayed worker traffic traces and the paper's results."""
import json, datetime, numpy as np, itertools
import sim, experiments as ex
OUT = os.path.join(ROOT, "out")
T = dict(np.load(os.path.join(OUT, "netsim_traces.npz")))
R = json.load(open(os.path.join(OUT, "results_netsim.json"))); C = json.load(open(os.path.join(OUT, "netsim_cdf.json")))
def b36(v):
    s = np.base_repr(int(v), 36).lower(); return s.rjust(2, "0")
traces = []
for k in range(T["day"].size):
    m = T["a_t"][T["a_off"][k]:T["a_off"][k + 1]]; tr = T["a_tier"][T["a_off"][k]:T["a_off"][k + 1]]
    traces.append("".join(b36(a) + ("a" if b == 10 else str(b)) for a, b in zip(m, tr)))
on = T["on"][0]; runs = []; i = 0
for v, g in itertools.groupby(on):
    n = len(list(g))
    if v: runs.append([i, i + n])
    i += n
dates, tmax = [], []
for dd in ex.REAL_DAYS:
    d = datetime.date(2025, 7, 1) + datetime.timedelta(days=int(dd))
    wx = sim.day_weather_real(int(dd)); tmax.append(float(np.max(wx[0])))
    dates.append(f"{d.day} {d.strftime('%b')} (max {tmax[-1]:.1f} °C)")
ref_pdr = {k: {n: v["pdr"] for n, v in R["pdr"][k].items()} for k in R["pdr"]}
ref_cdf = {k: {"x": [round(x, 3) for x in C[k]["x"][::2]], "y": [round(y, 4) for y in C[k]["y"][::2]]} for k in C}
data = dict(traces=traces, day=T["day"].tolist(), on=runs, dates=dates, hot_day=int(np.argmax(tmax)), ref_pdr=ref_pdr, ref_cdf=ref_cdf)
tpl = open(os.path.join(ROOT, "sim_app", "network_template.html")).read()
open(os.path.join(ROOT, "sim_app", "network.html"), "w").write(tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
print("network.html written", os.path.getsize(os.path.join(ROOT, "sim_app", "network.html")) // 1024, "kB")
