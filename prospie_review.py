import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Additional real-data analyses on PROSPIE (participant-wise CV), requested in review:
(a) cohort description: participants, trials per condition, chamber conditions;
(b) does the 'environment' gain come from the environment or from elapsed time / clothing / radiant context?
    (ablation: physiology + elapsed time, + clothing and radiant load, + both, versus fused);
(c) WBGT for radiant trials recomputed with a globe and natural wet-bulb balance (Liljegren-type) instead of the
    indoor formula, and the fused model refitted;
(d) alert thresholds chosen inside the training folds (nested) rather than on pooled out-of-fold scores;
(e) participant-level bootstrap 95% CIs of AUROC and AUPRC for every method, with Holm-adjusted fusion tests;
(f) event-level lead time (onset of high strain, alerts in the preceding 60 min);
(g) right-censoring at trial termination: sensitivity with end-of-trial labels carried forward;
(h) Kalman core-temperature error by rectal-temperature band and Bland-Altman limits of agreement."""
import json, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from sklearn.model_selection import GroupKFold
import liljegren_py
src = open(os.path.join(ROOT, "prospie.py")).read()
exec(src.split("ENV = [0, 1, 2, 3")[0])          # loads df, feats(), R1 (same preprocessing as prospie.py)
import openpyxl as _ox
B = 1000
ENV = [0, 1, 2, 3, 9, 10, 12, 13]; PHY = [4, 5, 6, 7, 8, 9, 10, 11]; ALL = list(range(14)); EL = 14
def mdl(): return HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.1, random_state=0)
out = {}

# ---------------- (a) cohort
wbk = _ox.load_workbook(X0, read_only=True, data_only=True)
first = {}
for r in wbk["Data"].iter_rows(min_row=3, values_only=True):
    if r[3] is None or r[3] in first: continue
    first[r[3]] = dict(sex=r[4], age=r[5], mass=r[6], height=r[7], fat=r[8], vo2=r[9], accl=r[10], train=r[11])
pids = set(df.pid.unique())
P = [v for k, v in first.items() if k in pids]
num = lambda k: np.array([p[k] for p in P if isinstance(p[k], (int, float)) and p[k] != 9999], float)
desc = {k: dict(mean=float(num(k).mean()), sd=float(num(k).std(ddof=1)), n=int(num(k).size)) for k in ["age", "mass", "height", "fat", "vo2"]}
desc["sex_counts"] = {str(k): int(sum(1 for p in P if p["sex"] == k)) for k in set(p["sex"] for p in P)}
desc["accl_counts"] = {str(k): int(sum(1 for p in P if p["accl"] == k)) for k in set(p["accl"] for p in P)}
cond = df.groupby("cond").agg(trials=("trial", "nunique"), participants=("pid", "nunique"), ta=("ta", "mean"), rh=("rh", "mean"),
                              solar=("solarW", "max"), clo=("clo", "mean"), minutes=("min", "count"))
desc["conditions"] = {int(k): {c: float(v) for c, v in row.items()} for k, row in cond.iterrows()}
desc["trial_minutes_median"] = float(df.groupby("trial")["min"].count().median())
out["cohort"] = desc
print("cohort", {k: v for k, v in desc.items() if k != "conditions"}, flush=True)

# ---------------- (c) radiant-corrected WBGT
df["wbgt_indoor"] = df["wbgt"].values
tg, tnw, wr = liljegren_py.wbgt_indoor_radiant(df.ta.values, df.rh.values, df.wind.fillna(0.3).clip(lower=0.3).values, df.solarW.values)
df["wbgt_rad"] = wr
rad = df.solarW > 0
out["radiant_wbgt"] = dict(trials_with_radiant=int(df[rad].trial.nunique()),
                           mean_shift_radiant_trials=float((df.wbgt_rad - df.wbgt_indoor)[rad].mean()),
                           mean_shift_other=float((df.wbgt_rad - df.wbgt_indoor)[~rad].mean()))
print("radiant", out["radiant_wbgt"], flush=True)


def build(H, target, wcol="wbgt_indoor", carry=False):
    Xs, Ys, Gs, Ds, Es, Ons = [], [], [], [], [], {}
    for tid, g in df.groupby("trial"):
        g = g.copy(); g["wbgt"] = g[wcol]
        F, psi = feats(g); nn = len(g)
        y_now = (g.tre.values >= 38.5) if target == "tre38.5" else (psi >= 7)
        el = (g["min"].values - g["min"].values[0])
        if carry and y_now[-1]:
            yy = np.concatenate([y_now, np.ones(H, bool)]); y = yy[H:]; m = np.ones(nn, bool)
        else:
            y = np.zeros(nn, bool); y[:-H] = y_now[H:]; m = np.arange(nn) < nn - H
        Xs.append(np.column_stack([F, el])[m]); Ys.append(y[m]); Gs.append(np.full(m.sum(), g.pid.iloc[0]))
        Ds.append(np.full(m.sum(), tid)); Es.append(el[m])
        Ons[tid] = (int(np.argmax(y_now)) if y_now.any() else None, nn, bool(y_now[-1]))
    return np.vstack(Xs), np.concatenate(Ys), np.concatenate(Gs), np.concatenate(Ds), np.concatenate(Es), Ons


def thr90(y, s): fpr, tpr, thr = roc_curve(y, s); return thr[np.argmax(tpr >= 0.9)]


def cv(X, Y, G, idx, nested=True):
    s = np.zeros(Y.size); th = np.zeros(Y.size)
    for tr, te in GroupKFold(5).split(X, Y, G):
        s[te] = mdl().fit(X[tr][:, idx], Y[tr]).predict_proba(X[te][:, idx])[:, 1]
        if nested:
            inner = np.zeros(tr.size)
            for a, b in GroupKFold(4).split(X[tr], Y[tr], G[tr]):
                inner[b] = mdl().fit(X[tr][a][:, idx], Y[tr][a]).predict_proba(X[tr][b][:, idx])[:, 1]
            th[te] = thr90(Y[tr], inner)
    return s, th


def rule_nested(s, Y, G):
    th = np.zeros(Y.size)
    for tr, te in GroupKFold(5).split(s, Y, G): th[te] = thr90(Y[tr], s[tr])
    return s, th


def boot(Y, G, s, seed=1):
    rng = np.random.default_rng(seed); p = np.unique(G); by = {k: np.flatnonzero(G == k) for k in p}; a, b = [], []
    for _ in range(B):
        i = np.concatenate([by[k] for k in rng.choice(p, p.size, replace=True)])
        if Y[i].all() or not Y[i].any(): continue
        a.append(roc_auc_score(Y[i], s[i])); b.append(average_precision_score(Y[i], s[i]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return q(a), q(b)


def gain(Y, G, sa, sb, seed=3):
    rng = np.random.default_rng(seed); p = np.unique(G); by = {k: np.flatnonzero(G == k) for k in p}; g = []
    for _ in range(B):
        i = np.concatenate([by[k] for k in rng.choice(p, p.size, replace=True)])
        if Y[i].all() or not Y[i].any(): continue
        g.append(roc_auc_score(Y[i], sa[i]) - roc_auc_score(Y[i], sb[i]))
    g = np.array(g)
    return dict(mean=float(g.mean()), ci=[float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
                p_two_sided=float(min(1.0, 2 * min((g <= 0).mean(), (g >= 0).mean()))))


def events(pred, D, Ons, H, window=60):
    """Onset = first minute of high strain in a trial (current state). Warned if any alert in the 60 min before onset;
    lead = onset minus the first alert in that window. Rows index minute i of each trial (labels refer to i+H)."""
    leads = []; early_onset = 0
    for tid, (on, nn, _e) in Ons.items():
        if on is None: continue
        mm = D == tid
        if not mm.any(): continue
        p = pred[mm]
        if on < 5: early_onset += 1
        lo = max(0, on - window); pa = p[lo:min(on, p.size)]
        leads.append(int(on - (lo + np.flatnonzero(pa)[0])) if pa.any() else -1)
    L = np.array(leads); w = L[L > 0]
    return dict(events=int(L.size), onset_in_first_5min=int(early_onset), warned=float((L > 0).mean()),
                warned_10min=float((L >= 10).mean()), median_lead=float(np.median(w)) if w.size else 0.0,
                lead_iqr=[float(np.percentile(w, 25)), float(np.percentile(w, 75))] if w.size else [0, 0])


def fa_rate(pred, Y, D):
    fa = 0
    for t in np.unique(D):
        m = D == t; p = pred[m] & ~Y[m]; fa += int(np.sum(np.diff(np.concatenate([[0], p.astype(int)])) == 1))
    return fa / (Y.size / 60)


res = {}
gains_for_holm = []
for target in ["psi7", "tre38.5"]:
    for H in [10, 20]:
        key = f"{target}_H{H}"
        X, Y, G, D, E, Ons = build(H, target)
        r = dict(prevalence=float(Y.mean()), n=int(Y.size), positive_trials=int(len(set(D[Y]))), trials=int(len(Ons)))
        sc = {"ISO 7243 rule": rule_nested(X[:, 2], Y, G), "Reactive PSI": rule_nested(X[:, 11], Y, G),
              "Environment-only ML": cv(X, Y, G, ENV), "Physiology-only ML": cv(X, Y, G, PHY),
              "Physiology + elapsed time": cv(X, Y, G, PHY + [EL]),
              "Physiology + clothing, radiant": cv(X, Y, G, PHY + [12, 13]),
              "Physiology + elapsed, clothing, radiant": cv(X, Y, G, PHY + [12, 13, EL]),
              "HeatGuard (fused)": cv(X, Y, G, ALL)}
        Xr, Yr, Gr, Dr, _, _ = build(H, target, "wbgt_rad")
        sc_rad = cv(Xr, Yr, Gr, ALL)
        for k, (s, th) in sc.items():
            s = np.nan_to_num(s, nan=np.nanmin(s)); pred = s >= th
            ci_auc, ci_ap = boot(Y, G, s)
            r[k] = dict(AUROC=float(roc_auc_score(Y, s)), AUROC_ci=ci_auc, AUPRC=float(average_precision_score(Y, s)), AUPRC_ci=ci_ap,
                        precision=float((pred & Y).sum() / max(1, pred.sum())), recall=float((pred & Y).sum() / max(1, Y.sum())),
                        false_alarm_episodes_per_trial_hour=fa_rate(pred, Y, D), events=events(pred, D, Ons, H))
        r["HeatGuard (fused), radiant WBGT"] = dict(AUROC=float(roc_auc_score(Yr, sc_rad[0])), AUPRC=float(average_precision_score(Yr, sc_rad[0])))
        sp = sc["Physiology-only ML"][0]
        for k in ["Physiology + elapsed time", "Physiology + clothing, radiant", "Physiology + elapsed, clothing, radiant", "HeatGuard (fused)"]:
            r[k]["gain_vs_physiology"] = gain(Y, G, sc[k][0], sp)
        r["fused_vs_phys_elapsed_context"] = gain(Y, G, sc["HeatGuard (fused)"][0], sc["Physiology + elapsed, clothing, radiant"][0])
        gains_for_holm.append((key, r["HeatGuard (fused)"]["gain_vs_physiology"]["p_two_sided"]))
        # (g) censoring sensitivity
        Xc, Yc, Gc, Dc, _, _ = build(H, target, carry=True)
        sfc, _ = cv(Xc, Yc, Gc, ALL, nested=False); spc, _ = cv(Xc, Yc, Gc, PHY, nested=False)
        r["censoring"] = dict(trials_ending_in_high_strain=int(sum(v[2] for v in Ons.values())),
                              rows_added=int(Yc.size - Y.size), AUROC_fused=float(roc_auc_score(Yc, sfc)), AUROC_phys=float(roc_auc_score(Yc, spc)))
        res[key] = r
        print(key, {k: (round(v["AUROC"], 3), round(v.get("precision", 0), 3), round(v.get("false_alarm_episodes_per_trial_hour", 0), 3))
                    for k, v in r.items() if isinstance(v, dict) and "AUROC" in v}, flush=True)
# Holm adjustment over the four fused-vs-physiology tests
order = sorted(range(len(gains_for_holm)), key=lambda i: gains_for_holm[i][1]); m = len(order); adj = {}; run = 0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * gains_for_holm[i][1])); adj[gains_for_holm[i][0]] = run
out["holm_fused_vs_phys"] = adj
out["R2"] = res

# ---------------- (h) Kalman error by Tre band, Bland-Altman
e = df.ct_est.values - df.tre.values; t = df.tre.values
bands = [(-1, 37.5), (37.5, 38.0), (38.0, 38.5), (38.5, 45)]
out["kalman_bands"] = {f"{a}-{b}": dict(n=int(((t >= a) & (t < b)).sum()), bias=float(e[(t >= a) & (t < b)].mean()),
                                        rmse=float(np.sqrt((e[(t >= a) & (t < b)] ** 2).mean()))) for a, b in bands if ((t >= a) & (t < b)).any()}
sd = e.std(ddof=1)
tm = df.assign(e=e).groupby("trial").agg(e=("e", "mean"))
out["bland_altman"] = dict(bias=float(e.mean()), loa=[float(e.mean() - 1.96 * sd), float(e.mean() + 1.96 * sd)],
                           trial_mean_bias=float(tm.e.mean()), trial_mean_loa=[float(tm.e.mean() - 1.96 * tm.e.std(ddof=1)),
                                                                              float(tm.e.mean() + 1.96 * tm.e.std(ddof=1))],
                           slope_err_vs_mean=float(np.polyfit((df.ct_est.values + t) / 2, e, 1)[0]))
print("kalman", out["kalman_bands"], out["bland_altman"], flush=True)
np.savez(os.path.join(OUT, "prospie_ba.npz"), mean=(df.ct_est.values + t) / 2, diff=e)
json.dump(out, open(os.path.join(OUT, "results_prospie_review.json"), "w"), indent=1, default=float)
print("done")
