import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Extra real-data validation on PROSPIE: (1) participant-level bootstrap 95% CIs for AUROC and for the
fusion gain; (2) transfer test: train on trials below 38 C ambient, test on the hottest (40 C) trials, the
conditions closest to Riyadh summer."""
import json, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
src = open(os.path.join(ROOT, "prospie.py")).read()
exec(src.split("ENV = [0, 1, 2, 3")[0])          # preprocessing, Kalman, feats()
ENV = [0, 1, 2, 3, 9, 10, 12, 13]; PHY = [4, 5, 6, 7, 8, 9, 10, 11]; ALL = list(range(14))
def mdl(): return HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.1, random_state=0)
H = 20; B = 1000; rng = np.random.default_rng(1)
out = {}
for target in ["psi7", "tre38.5"]:
    Xs, Ys, Gs, Ts = [], [], [], []
    for tid, g in df.groupby("trial"):
        F, psi = feats(g); nn = len(g)
        y_now = (g.tre.values >= 38.5) if target == "tre38.5" else (psi >= 7)
        y = np.zeros(nn, bool); y[:-H] = y_now[H:]; m = np.arange(nn) < nn - H
        Xs.append(F[m]); Ys.append(y[m]); Gs.append(np.full(m.sum(), g.pid.iloc[0])); Ts.append(np.full(m.sum(), np.nanmedian(g.ta.values)))
    X, Y, G, TA = np.vstack(Xs), np.concatenate(Ys), np.concatenate(Gs), np.concatenate(Ts)
    S = {"ISO 7243 rule": X[:, 2]}
    for name, idx in [("Physiology-only ML", PHY), ("HeatGuard (fused)", ALL)]:
        s = np.zeros(Y.size)
        for tr, te in GroupKFold(5).split(X, Y, G): s[te] = mdl().fit(X[tr][:, idx], Y[tr]).predict_proba(X[te][:, idx])[:, 1]
        S[name] = s
    pids = np.unique(G); idx_by = {p: np.where(G == p)[0] for p in pids}
    boots = {k: [] for k in S}; gain = []
    for b in range(B):
        samp = np.concatenate([idx_by[p] for p in rng.choice(pids, pids.size, replace=True)])
        if Y[samp].all() or not Y[samp].any(): continue
        a = {k: roc_auc_score(Y[samp], v[samp]) for k, v in S.items()}
        for k in S: boots[k].append(a[k])
        gain.append(a["HeatGuard (fused)"] - a["Physiology-only ML"])
    res = {k: dict(AUROC=float(roc_auc_score(Y, v)), ci=[float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))]) for k, v in S.items()}
    res["fusion_gain"] = dict(mean=float(np.mean(gain)), ci=[float(np.percentile(gain, 2.5)), float(np.percentile(gain, 97.5))], p_le_0=float(np.mean(np.array(gain) <= 0)))
    # transfer: train < 38 C, test >= 38 C (40 C trials)
    tr, te = TA < 38, TA >= 38
    tres = {"n_test_trials": None, "test_prevalence": float(Y[te].mean())}
    for name, idx in [("Physiology-only ML", PHY), ("HeatGuard (fused)", ALL)]:
        s = mdl().fit(X[tr][:, idx], Y[tr]).predict_proba(X[te][:, idx])[:, 1]; tres[name] = float(roc_auc_score(Y[te], s))
    tres["ISO 7243 rule"] = float(roc_auc_score(Y[te], X[te][:, 2]))
    res["transfer_to_40C"] = tres
    out[target] = res
    print(target, json.dumps(res))
hot = df.groupby("trial").ta.median()
out["n_trials_40C"] = int((hot >= 38).sum()); out["n_trials_cooler"] = int((hot < 38).sum())
json.dump(out, open(f"{OUT}/results_prospie_extra.json", "w"), indent=1)
