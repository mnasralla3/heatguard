import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Where does environmental fusion help on real trials? Pre-specified analyses on PROSPIE (participant-wise CV):
(1) fusion gain versus warning horizon (10, 20, 30 min); (2) gain in the first 30 min of exposure, before
heart rate has risen, versus later; (3) false alarms per trial-hour and precision at 90% recall.
95% CIs from a participant-level bootstrap (1000 resamples)."""
import json, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
src = open(os.path.join(ROOT, "prospie.py")).read()
exec(src.split("ENV = [0, 1, 2, 3")[0])
PHY = [4, 5, 6, 7, 8, 9, 10, 11]; ALL = list(range(14))
def mdl(): return HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.1, random_state=0)
B = 1000

def build(H, target):
    Xs, Ys, Gs, Es, Ds = [], [], [], [], []
    for tid, g in df.groupby("trial"):
        F, psi = feats(g); nn = len(g)
        y_now = (g.tre.values >= 38.5) if target == "tre38.5" else (psi >= 7)
        y = np.zeros(nn, bool); y[:-H] = y_now[H:]; m = np.arange(nn) < nn - H
        Xs.append(F[m]); Ys.append(y[m]); Gs.append(np.full(m.sum(), g.pid.iloc[0]))
        Es.append((g["min"].values - g["min"].values[0])[m]); Ds.append(np.full(m.sum(), tid))
    return np.vstack(Xs), np.concatenate(Ys), np.concatenate(Gs), np.concatenate(Es), np.concatenate(Ds)

def cv(X, Y, G, idx):
    s = np.zeros(Y.size)
    for tr, te in GroupKFold(5).split(X, Y, G): s[te] = mdl().fit(X[tr][:, idx], Y[tr]).predict_proba(X[te][:, idx])[:, 1]
    return s

def boot_gain(Y, G, a, b, mask=None, seed=1):
    rng = np.random.default_rng(seed); pids = np.unique(G); idx_by = {p: np.where(G == p)[0] for p in pids}; gains = []
    for _ in range(B):
        s = np.concatenate([idx_by[p] for p in rng.choice(pids, pids.size, replace=True)])
        if mask is not None: s = s[mask[s]]
        if Y[s].all() or not Y[s].any(): continue
        gains.append(roc_auc_score(Y[s], a[s]) - roc_auc_score(Y[s], b[s]))
    g = np.array(gains); return dict(mean=float(g.mean()), ci=[float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))], p_le_0=float((g <= 0).mean()))

def op(Y, s, D):
    fpr, tpr, thr = roc_curve(Y, s); th = thr[np.argmax(tpr >= 0.9)]; pred = s >= th
    # false-alarm episodes: rising edges of alerts while no high strain within the horizon
    fa = 0
    for t in np.unique(D):
        m = D == t; p = pred[m] & ~Y[m]; fa += int(np.sum(np.diff(np.concatenate([[0], p.astype(int)])) == 1))
    hours = Y.size / 60
    return dict(precision=float((pred & Y).sum() / max(1, pred.sum())), false_alarm_episodes_per_trial_hour=fa / hours)

out = {}
for target in ["psi7", "tre38.5"]:
    out[target] = {}
    for H in [10, 20, 30]:
        X, Y, G, E, D = build(H, target)
        sp, sf = cv(X, Y, G, PHY), cv(X, Y, G, ALL)
        r = dict(prevalence=float(Y.mean()), auroc_phys=float(roc_auc_score(Y, sp)), auroc_fused=float(roc_auc_score(Y, sf)),
                 gain=boot_gain(Y, G, sf, sp), op_phys=op(Y, sp, D), op_fused=op(Y, sf, D))
        early = E < 30
        if Y[early].any() and not Y[early].all():
            r["early30"] = dict(n_pos=int(Y[early].sum()), auroc_phys=float(roc_auc_score(Y[early], sp[early])),
                                auroc_fused=float(roc_auc_score(Y[early], sf[early])), gain=boot_gain(Y, G, sf, sp, early, 2))
        late = ~early
        r["late"] = dict(auroc_phys=float(roc_auc_score(Y[late], sp[late])), auroc_fused=float(roc_auc_score(Y[late], sf[late])))
        out[target][f"H{H}"] = r
        print(target, H, json.dumps({k: (v if not isinstance(v, dict) else {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}) for k, v in r.items()}), flush=True)
json.dump(out, open(os.path.join(OUT, "results_fusion.json"), "w"), indent=1)
