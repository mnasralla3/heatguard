"""E4: robustness to wearable data loss; E5: adaptive-policy design sweep. Same seed/days as experiments.py."""
import json, numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import sim, experiments as ex
from sim import MINUTES, ENV_IDX, PHY_IDX

profs, days, env_ex = ex.gen()
n = MINUTES.size; H = 20
R = np.random.default_rng(7)
out = {}

def dropout_idx(d, frac):
    alive = np.ones(n, bool)
    target = frac * d["on"].sum(); lost = 0
    while lost < target:
        s = R.integers(0, n); L = R.integers(10, 41)
        seg = slice(s, min(n, s + L)); lost += (~(~alive[seg]) & d["on"][seg]).sum(); alive[seg] = False
    idx = np.zeros(n, int); last = 0
    for i in range(n):
        if alive[i]: last = i
        idx[i] = last
    return idx

for frac in [0.0, 0.25, 0.5]:
    X, Y, G, D = [], [], [], []
    for k, d in enumerate(days):
        idx = dropout_idx(d, frac) if frac > 0 else np.arange(n)
        F, _, _ = sim.features(ex.resample(d, idx), 1)
        stale = (np.arange(n) - idx)[:, None].astype(float)
        F = np.hstack([F, stale])
        m = d["on"].copy(); m[-max(ex.HZ):] = False
        X.append(F[m]); Y.append(ex.label_h(d, H)[m]); G.append(np.full(m.sum(), d["wid"])); D.append(np.full(m.sum(), k))
    X, Y, G, D = np.vstack(X), np.concatenate(Y), np.concatenate(G), np.concatenate(D)
    S = 12
    res = {}
    for name, cols in [("ENV_ML", ENV_IDX), ("PHY_ML", PHY_IDX + [S]), ("HeatGuard (fused)", list(range(13)))]:
        res[name] = ex.evaluate(ex.cv_scores(X, Y, G, cols), Y, D, H)[0]
    out[f"dropout_{frac}"] = res
    print(frac, {k: (round(v["AUROC"], 3), round(v["precision"], 3), round(v["false_alarm_episodes_per_hour"], 3)) for k, v in res.items()})

json.dump(out, open(f"{sim.OUT}/results_e4.json", "w"), indent=1, default=float)
