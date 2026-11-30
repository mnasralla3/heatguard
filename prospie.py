import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Real-data validation on the PROSPIE dataset (Havenith et al., Loughborough University, CC BY-NC 4.0,
doi:10.17028/rd.lboro.26076577.v1): minute-level rectal temperature, HR, 11-site skin temperature,
chamber temperature/RH, solar load and work/rest, 136 trials in 25-40 C.
R1: Kalman core-temperature estimation from HR vs rectal temperature.
R2: 10/20-min-ahead early warning of high strain on real trials (participant-wise CV)."""
import json, numpy as np, pandas as pd, openpyxl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
import sim

X0 = os.path.join(ROOT, "data/prospie.xlsx")
OUT = os.path.join(ROOT, "out")

wb = openpyxl.load_workbook(X0, read_only=True, data_only=True)
rows = list(wb["Data"].iter_rows(min_row=3, values_only=True))
cols = dict(cond=0, time=1, pid=3, sex=4, age=5, accl=10, clo=12, rh=13, ta=14, wind=15, work=20, speed=22, grad=23,
            solar=24, solarW=25, tre=29, chest=33, uparm=40, thigh=39, calf=32, hr=45)
recs = []
for r in rows:
    if r[0] is None or r[1] is None: continue
    t = r[1]
    try: mins = t.hour * 60 + t.minute + t.second / 60
    except AttributeError: continue
    d = {k: r[i] for k, i in cols.items()}; d["min"] = mins
    for k, v in d.items():
        if isinstance(v, (int, float)) and v == 9999: d[k] = np.nan
        elif k not in ("time",) and isinstance(v, str): d[k] = np.nan
    recs.append(d)
df = pd.DataFrame(recs).drop(columns=["time"])
for c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
# trial id: new trial whenever time resets or condition/participant changes
new = (df["min"].diff() <= 0) | (df["cond"] != df["cond"].shift()) | (df["pid"] != df["pid"].shift())
df["trial"] = new.cumsum()
df["tsk"] = 0.3 * df.chest + 0.3 * df.uparm + 0.2 * df.thigh + 0.2 * df.calf  # Ramanathan 4-site mean skin temp
df = df[df.groupby("trial")["min"].transform("count") >= 40].copy()
for c in ["hr", "tre", "tsk", "ta", "rh", "solarW", "speed", "grad", "work"]:
    df[c] = df.groupby("trial")[c].transform(lambda s: s.interpolate(limit_direction="both"))
df = df.dropna(subset=["hr", "tre"])
print("trials", df.trial.nunique(), "participants", df.pid.nunique(), "minutes", len(df))

# environment: chamber WBGT (indoor, globe ~ air + solar term)
tw = sim.stull_wet_bulb(df.ta.values, df.rh.values)
df["wbgt"] = 0.7 * tw + 0.3 * df.ta.values
# metabolic rate estimate from treadmill (Pandolf-like simplification): rest 120 W, walking 200 W + 40 W per km/h + 20 W per % grade
df["M"] = np.where(df.work == 1, 200 + 40 * df.speed.fillna(4) + 20 * df.grad.fillna(0), 120).clip(105, 520)
unacc = df.accl.fillna(1) == 1
df["lim"] = np.where(unacc, 59.9 - 14.1 * np.log10(df.M), 56.7 - 11.5 * np.log10(df.M))
df["solarW"] = df.solarW.fillna(0)

# ---------- R1: Kalman core temperature from HR (minute HR, as in Buller 2013)
err = []; per = []
for tid, g in df.groupby("trial"):
    est = sim.buller_kf(g.hr.values, ct0=37.1)
    e = est - g.tre.values; err.append(e); per.append(np.sqrt(np.mean(e ** 2)))
    df.loc[g.index, "ct_est"] = est
e = np.concatenate(err)
R1 = dict(trials=int(df.trial.nunique()), participants=int(df.pid.nunique()), minutes=int(len(df)),
          bias=float(e.mean()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
          trial_rmse_median=float(np.median(per)), tre_max=float(df.tre.max()), hr_max=float(df.hr.max()),
          conditions=sorted(int(c) for c in df.cond.unique()))
print("R1", R1)

# ---------- R2: early warning on real trials
def feats(g):
    n = len(g); hr = g.hr.values; ct = g.ct_est.values; tsk = g.tsk.values; wb = g.wbgt.values
    def lag(x, k): return x - np.concatenate([np.full(k, x[0]), x[:-k]])
    def rmean(x, k):
        c = np.cumsum(np.insert(x, 0, 0)); i = np.arange(n); j = np.maximum(0, i - k + 1); return (c[i + 1] - c[j]) / (i + 1 - j)
    hr5 = rmean(hr, 5); hr0 = np.median(hr[:5]); ct0 = 37.0
    psi_est = 5 * (ct - ct0) / 2.5 + 5 * (hr5 - hr0) / (180 - hr0)
    act = (g.M.values - 105) / 330
    F = np.column_stack([wb, lag(wb, 10), wb - g.lim.values, np.cumsum(np.clip(wb - 26, 0, None)) / 60,   # env (as in HeatGuard)
                         hr5, lag(hr5, 10), tsk, ct, lag(ct, 10), act, rmean(act, 15), psi_est,           # physiology (as in HeatGuard)
                         g.solarW.values, g.clo.values])                                                    # extra context (solar, PPE)
    psi = 5 * (g.tre.values - g.tre.values[0]) / (39.5 - g.tre.values[0]) + 5 * (hr - hr0) / (180 - hr0)
    return F, psi

ENV = [0, 1, 2, 3, 9, 10, 12, 13]; PHY = [4, 5, 6, 7, 8, 9, 10, 11]; ALL = list(range(14))
R2 = {}
for H, target in [(10, "tre38.5"), (20, "tre38.5"), (10, "psi7"), (20, "psi7")]:
    Xs, Ys, Gs, Ds = [], [], [], []
    for tid, g in df.groupby("trial"):
        F, psi = feats(g); n = len(g)
        y_now = (g.tre.values >= 38.5) if target == "tre38.5" else (psi >= 7)
        y = np.zeros(n, bool); y[:-H] = y_now[H:]
        m = np.arange(n) < n - H
        Xs.append(F[m]); Ys.append(y[m]); Gs.append(np.full(m.sum(), g.pid.iloc[0])); Ds.append(np.full(m.sum(), tid))
    X, Y, G, D = np.vstack(Xs), np.concatenate(Ys), np.concatenate(Gs), np.concatenate(Ds)
    res = {"prevalence": float(Y.mean()), "n": int(Y.size), "positive_trials": int(len(set(D[Y])))}
    sc = {"ISO 7243 rule": X[:, 2], "Reactive PSI": X[:, 11]}
    for name, idx in [("Environment-only ML", ENV), ("Physiology-only ML", PHY), ("HeatGuard (fused)", ALL)]:
        s = np.zeros(Y.size)
        for tr, te in GroupKFold(5).split(X, Y, G):
            s[te] = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.1, random_state=0).fit(X[tr][:, idx], Y[tr]).predict_proba(X[te][:, idx])[:, 1]
        sc[name] = s
    for k, s in sc.items():
        s = np.nan_to_num(s, nan=np.nanmin(s))
        fpr, tpr, thr = roc_curve(Y, s); th = thr[np.argmax(tpr >= 0.9)]; pred = s >= th
        p, r, f, _ = precision_recall_fscore_support(Y, pred, average="binary", zero_division=0)
        # trial-level lead time: first alert before first positive label
        leads = []
        for tid in np.unique(D):
            mm = D == tid; yy = Y[mm]; pp = pred[mm]
            if yy.any():
                on = np.argmax(yy); fa = np.argmax(pp) if pp.any() else None
                leads.append((on - fa + H) if fa is not None and fa <= on else (0 if fa is not None else -1))
        L = [l for l in leads if l >= 0]
        res[k] = dict(AUROC=float(roc_auc_score(Y, s)), AUPRC=float(average_precision_score(Y, s)), precision=float(p), recall=float(r),
                      median_warning_min=float(np.median(L)) if L else 0.0, warned_trials=f"{sum(l > 0 for l in L)}/{len(leads)}")
    R2[f"{target}_H{H}"] = res
    print(target, H, {k: (round(v["AUROC"], 3), round(v["precision"], 3)) if isinstance(v, dict) else v for k, v in res.items()})

json.dump(dict(R1=R1, R2=R2), open(f"{OUT}/results_prospie.json", "w"), indent=1)
# figure data: example trial with the highest Tre
g = df[df.trial == df.groupby("trial").tre.max().idxmax()]
np.savez(f"{OUT}/prospie_example.npz", t=g["min"].values, tre=g.tre.values, est=g.ct_est.values, hr=g.hr.values, work=g.work.values,
         cond=int(g.cond.iloc[0]))
np.save(f"{OUT}/prospie_err.npy", e)
