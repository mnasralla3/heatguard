"""HeatGuard experiments E1-E3 (subject-wise cross-validation, no leakage). Imports the simulator from sim.py."""
import json, time, pickle, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
import sim
from sim import SITES, MINUTES, PSI_HIGH, ENV_IDX, PHY_IDX

RNG = np.random.default_rng(2027)
OUT = sim.OUT
N_W, N_D = 40, 20
REAL_DAYS = np.linspace(0, 61, N_D).round().astype(int)  # 20 days spread over 1 Jul - 31 Aug 2025
HZ = [10, 20, 30]


def gen():
    profs = sim.make_profiles(N_W, RNG)
    days, env_ex = [], None
    for dd in range(N_D):
        wx = sim.day_weather_real(int(REAL_DAYS[dd]))
        cache = {s: sim.site_wbgt(*wx, s) for s in SITES}
        if dd == 0:
            env_ex = dict({s: cache[s][3] for s in SITES}, Ta=wx[0], S=wx[2], RH=wx[1])
        for w in range(N_W):
            days.append(sim.simulate_worker_day(RNG, w, dd, wx, cache, profs[w]))
    return profs, days, env_ex


def label_h(d, H):
    P = d["psi"]; y = np.zeros(P.size, bool); y[:-H] = P[H:] >= PSI_HIGH; return y


def resample(d, idx):
    dd = dict(d); dd["hr_meas"] = d["hr_meas"][idx]; dd["tsk"] = d["tsk"][idx]; dd["act"] = d["act"][idx]; return dd


def fixed_idx(n, per): return (np.arange(n) // per) * per


def build(days, idx_fn, H):
    X, Y, G, D, M = [], [], [], [], []
    for k, d in enumerate(days):
        idx = idx_fn(d)
        F, pe, lim = sim.features(resample(d, idx), 1)
        m = d["on"].copy(); m[-max(HZ):] = False
        X.append(F[m]); Y.append(label_h(d, H)[m]); G.append(np.full(m.sum(), d["wid"])); D.append(np.full(m.sum(), k))
    return np.vstack(X), np.concatenate(Y), np.concatenate(G), np.concatenate(D)


def model(): return HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.1, random_state=0)


def cv_scores(X, Y, G, cols):
    s = np.zeros(Y.size)
    for tr, te in GroupKFold(5).split(X, Y, G):
        s[te] = model().fit(X[tr][:, cols], Y[tr]).predict_proba(X[te][:, cols])[:, 1]
    return s


def episodes(pred, y, dayid, H, gap=5):
    """Debounced alert episodes: runs of alerts merged if <gap min apart. False episode = no true label within run (+H)."""
    fa = tp = 0
    for k in np.unique(dayid):
        p = pred[dayid == k]; t = y[dayid == k]
        i, n = 0, p.size
        while i < n:
            if p[i]:
                j = i
                while j + 1 < n and (p[j + 1] or (j + gap < n and p[j + 1:j + gap].any())): j += 1
                if t[i:min(n, j + 1)].any(): tp += 1
                else: fa += 1
                i = j + 1
            else: i += 1
    return tp, fa


def evaluate(s, Y, D, H, target_recall=0.90):
    fpr, tpr, thr = roc_curve(Y, s)
    th = thr[np.argmax(tpr >= target_recall)]
    pred = s >= th
    p, r, f, _ = precision_recall_fscore_support(Y, pred, average="binary", zero_division=0)
    tp, fa = episodes(pred, Y, D, H)
    hours = Y.size / 60
    return dict(AUROC=roc_auc_score(Y, s), AUPRC=average_precision_score(Y, s), precision=p, recall=r, F1=f,
                false_alarm_episodes_per_hour=fa / hours, threshold=float(th)), (fpr, tpr)


def main():
    t0 = time.time()
    profs, days, env_ex = gen()
    n = MINUTES.size
    ALL = list(range(len(sim.FEAT_NAMES)))
    out = {}
    # cohort stats
    on = np.concatenate([d["on"] for d in days]); hs = np.concatenate([d["psi"] >= PSI_HIGH for d in days])
    morn = np.concatenate([MINUTES < 720 for d in days])
    out["cohort"] = dict(workers=N_W, days=N_D, worker_hours=float(on.sum() / 60),
                         acclimatized=int(sum(p["acclimatized"] for p in profs)),
                         frac_work_time_high_strain=float(hs[on].mean()),
                         share_high_strain_in_morning_shift=float((hs & morn & on).sum() / (hs & on).sum()),
                         peak_ct=float(max(d["ct"].max() for d in days)),
                         wbgt_day0={s: dict(peak=float(env_ex[s].max()),
                                            mean_shift=float(env_ex[s][days[0]["on"]].mean())) for s in SITES},
                         ta_peak=float(env_ex["Ta"].max()), rh_min=float(env_ex["RH"].min()))
    # ---------------- E1: horizons, 1-min sampling
    E1, ROC = {}, {}
    for H in HZ:
        X, Y, G, D = build(days, lambda d: np.arange(n), H)
        sc = {"ENV_rule (ISO 7243)": X[:, 2], "PSI_reactive": X[:, 11],
              "ENV_ML": cv_scores(X, Y, G, ENV_IDX), "PHY_ML": cv_scores(X, Y, G, PHY_IDX), "HeatGuard (fused)": cv_scores(X, Y, G, ALL)}
        E1[H] = {}
        for k, s in sc.items():
            m, roc = evaluate(s, Y, D, H); E1[H][k] = m
            if H == 20: ROC[k] = [roc[0][::max(1, len(roc[0]) // 300)].tolist(), roc[1][::max(1, len(roc[1]) // 300)].tolist()]
        E1[H]["prevalence"] = float(Y.mean())
        print("E1 H", H, {k: round(v["AUROC"], 3) for k, v in E1[H].items() if k != "prevalence"})
    out["E1"] = E1
    H = 20  # main horizon
    # ---------------- E2: sparse wearable sampling (train+test under same sampling)
    E2 = {}
    for per in [1, 5, 10]:
        X, Y, G, D = build(days, lambda d, per=per: fixed_idx(n, per), H)
        E2[per] = {"PHY_ML": evaluate(cv_scores(X, Y, G, PHY_IDX), Y, D, H)[0],
                   "HeatGuard (fused)": evaluate(cv_scores(X, Y, G, ALL), Y, D, H)[0]}
        print("E2 per", per, {k: round(v["AUROC"], 3) for k, v in E2[per].items()})
    out["E2"] = E2
    # ---------------- E3: risk-adaptive sensing (C3), subject-wise CV
    # model trained on augmented sampling (period drawn per day from {1,3,10}) so it is valid for any policy
    aug_per = {k: int(RNG.choice([1, 3, 10])) for k in range(len(days))}
    Xa, Ya, Ga, Da = [], [], [], []
    for k, d in enumerate(days):
        F, _, _ = sim.features(resample(d, fixed_idx(n, aug_per[k])), 1)
        m = d["on"].copy(); m[-max(HZ):] = False
        Xa.append(F[m]); Ya.append(label_h(d, H)[m]); Ga.append(np.full(m.sum(), d["wid"]))
    Xa = np.vstack(Xa); Ya = np.concatenate(Ya); Ga = np.concatenate(Ga)
    folds = list(GroupKFold(5).split(Xa, Ya, Ga))
    fold_models, worker_fold = [], {}
    for fi, (tr, te) in enumerate(folds):
        fold_models.append(model().fit(Xa[tr], Ya[tr]))
        for w in np.unique(Ga[te]): worker_fold[int(w)] = fi

    def adaptive_idx(d, clf, hi=0.30, lo=0.08, p_hi=1, p_mid=3, p_lo=10, delta=12.0):
        """Edge decides each report: period from current risk tier, plus send-on-delta on HR (event trigger)."""
        idx = np.zeros(n, int); last = 0; tx = 0
        # risk estimated from the data actually received so far (causal): recompute features on held signal
        hr_hold = d["hr_meas"][0]; period = p_lo
        for i in range(n):
            send = (i == 0) or (i - last >= period) or (abs(d["hr_meas"][i] - hr_hold) >= delta)
            if send:
                last = i; hr_hold = d["hr_meas"][i]; tx += int(d["on"][i])
                # update risk tier using features built from received samples up to i
                idx[i] = i
                tmp = idx.copy(); tmp[i:] = i
                Fi, _, _ = sim.features(resample(d, tmp), 1)
                p = clf.predict_proba(Fi[i:i + 1])[0, 1]
                period = p_hi if p >= hi else (p_mid if p >= lo else p_lo)
            idx[i] = last
        return idx, tx

    def run(policy):
        Ys, Ss, Ds, tx_tot, mins = [], [], [], 0, 0
        for k, d in enumerate(days):
            clf = fold_models[worker_fold[d["wid"]]]
            if policy == "adaptive":
                idx, tx = adaptive_idx(d, clf)
            else:
                idx = fixed_idx(n, policy); tx = int(np.ceil(d["on"].sum() / policy))
            F, _, _ = sim.features(resample(d, idx), 1)
            m = d["on"].copy(); m[-max(HZ):] = False
            Ys.append(label_h(d, H)[m]); Ss.append(clf.predict_proba(F[m])[:, 1]); Ds.append(np.full(m.sum(), k))
            tx_tot += tx; mins += d["on"].sum()
        Ys, Ss, Ds = map(np.concatenate, (Ys, Ss, Ds))
        return Ys, Ss, Ds, tx_tot / (mins / 60)

    E3 = {}
    ref_th = None
    for pol in [1, 5, 10, "adaptive"]:
        Ys, Ss, Ds, rph = run(pol)
        if ref_th is None:
            m, _ = evaluate(Ss, Ys, Ds, H); ref_th = m["threshold"]
        pred = Ss >= ref_th
        p, r, f, _ = precision_recall_fscore_support(Ys, pred, average="binary", zero_division=0)
        tp, fa = episodes(pred, Ys, Ds, H)
        E3[str(pol)] = dict(reports_per_hour=rph, AUROC=roc_auc_score(Ys, Ss), recall=r, precision=p,
                            false_alarm_episodes_per_hour=fa / (Ys.size / 60))
        print("E3", pol, {k: round(v, 3) for k, v in E3[str(pol)].items()})
    # energy model: E = reports*e_tx + minutes*e_base ; radio-share sensitivity
    for share in [0.5, 1.0, 2.0]:
        base = 60 * 1.0  # baseline energy per hour (units) ; e_tx = share units per report
        ref = 60 * share + base
        for k in E3: E3[k][f"energy_rel_share{share}"] = (E3[k]["reports_per_hour"] * share + base) / ref
    out["E3"] = E3
    # ---------------- footprint & timing of final fused model (trained on augmented data)
    final = model().fit(Xa, Ya)
    xs = Xa[:3000]
    t1 = time.perf_counter(); [final.predict_proba(xs) for _ in range(5)]
    batch_us = (time.perf_counter() - t1) / (5 * len(xs)) * 1e6
    t1 = time.perf_counter(); [final.predict_proba(xs[i:i + 1]) for i in range(300)]
    single_ms = (time.perf_counter() - t1) / 300 * 1e3
    nodes = sum(len(p[0].nodes) for p in final._predictors)
    # compact export size: per node (feature u8, threshold f32, left/right u16, value f32) ~ 13 bytes
    out["footprint"] = dict(trees=len(final._predictors), nodes=int(nodes), compact_bytes=int(nodes * 13),
                            pickle_kb=len(pickle.dumps(final)) / 1024, batch_us=batch_us, single_ms=single_ms)
    # ---------------- bandwidth / data minimisation
    raw = 3600 * 12
    fa_h = E1[H]["HeatGuard (fused)"]["false_alarm_episodes_per_hour"]
    true_ep_h = out["cohort"]["frac_work_time_high_strain"] * 60 / 15
    edge = (4 + fa_h + true_ep_h) * 64
    out["bandwidth"] = dict(raw_bytes_h=raw, edge_bytes_h=edge, reduction=1 - edge / raw)
    out["runtime_s"] = time.time() - t0
    json.dump(out, open(f"{OUT}/results2.json", "w"), indent=1, default=float)
    json.dump(ROC, open(f"{OUT}/roc20.json", "w"))
    # example worker for figure
    e = max([d for d in days if d["day"] == 0], key=lambda d: d["psi"].max())
    F, _, _ = sim.features(e, 1)
    np.savez(f"{OUT}/fig2.npz", minutes=MINUTES, **{f"wbgt_{s}": env_ex[s] for s in SITES}, Ta=env_ex["Ta"], S=env_ex["S"],
             ct=e["ct"], ctest=sim.buller_kf(e["hr_meas"]), hr=e["hr_meas"], psi=e["psi"],
             score=fold_models[worker_fold[e["wid"]]].predict_proba(F)[:, 1], on=e["on"], M=e["M"], thr=ref_th,
             wbgt_worker=e["wbgt"])
    print("done", out["runtime_s"])


if __name__ == "__main__":
    main()
