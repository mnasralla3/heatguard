"""HeatGuard city-scale experiments (simulated workers, real Riyadh weather, worker-wise cross-validation).

E1  early warning at 10/20/30 min; alert thresholds chosen inside the training folds (nested) for 90% recall;
    minute-level metrics, worker-level bootstrap 95% CIs and event-level lead times.
E2  sparse wearable sampling (1/5/10 min).
E3  wearable reporting policies, including fair baselines (3-min, duty-cycle-limited fixed period, send-on-delta only,
    adaptive without send-on-delta) and tiers tied to the alert threshold.
E5  error in matching a worker to the street node of their site.
Plus model footprint, edge-pipeline timing and data volumes.
The ISO 7243 baseline uses each worker's own acclimatization status."""
import os
import json, time, pickle, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
import sim
from sim import SITES, MINUTES, PSI_HIGH, ENV_IDX, PHY_IDX

SEED = int(os.environ.get("HG_SEED", "2027"))
RNG = np.random.default_rng(SEED)
OUT = sim.OUT
N_W, N_D = 40, 20
REAL_DAYS = np.linspace(0, 61, N_D).round().astype(int)  # 20 days spread over 1 Jul - 31 Aug 2025
HZ = [10, 20, 30]
TARGET_RECALL = 0.90
B = 500                                                    # bootstrap resamples (workers)
CACHE = {}


def gen():
    profs = sim.make_profiles(N_W, RNG)
    days, env_ex = [], None
    for dd in range(N_D):
        wx = sim.day_weather_real(int(REAL_DAYS[dd]))
        cache = {s: sim.site_wbgt(*wx, s) for s in SITES}
        CACHE[dd] = cache
        if dd == 0:
            env_ex = dict({s: cache[s][3] for s in SITES}, Ta=wx[0], S=wx[2], RH=wx[1])
        for w in range(N_W):
            days.append(sim.simulate_worker_day(RNG, w, dd, wx, cache, profs[w]))
    return profs, days, env_ex


def label_h(d, H):
    P = d["psi"]; y = np.zeros(P.size, bool); y[:-H] = P[H:] >= PSI_HIGH; return y


def resample(d, idx):
    dd = dict(d); dd["hr_meas"] = d["hr_meas"][idx]; dd["tsk"] = d["tsk"][idx]; dd["act"] = d["act"][idx]; return dd


def fixed_idx(n, per, phase=0): return np.maximum(0, ((np.arange(n) - phase) // per) * per + phase)


def iso_score(d, F):
    """ISO 7243 rule: WBGT minus the reference value for the estimated metabolic rate and the worker's acclimatization."""
    M = np.clip(105 + 330 * F[:, 9], 105, 520)
    return F[:, 0] - sim.iso7243_limit(M, d["acclimatized"])


def build(days, idx_fn, H):
    X, Y, G, D, ISO = [], [], [], [], []
    for k, d in enumerate(days):
        idx = idx_fn(d)
        F, pe, lim = sim.features(resample(d, idx), 1)
        m = d["on"].copy(); m[-max(HZ):] = False
        X.append(F[m]); Y.append(label_h(d, H)[m]); G.append(np.full(m.sum(), d["wid"])); D.append(np.full(m.sum(), k))
        ISO.append(iso_score(d, F)[m])
    return np.vstack(X), np.concatenate(Y), np.concatenate(G), np.concatenate(D), np.concatenate(ISO)


def model(): return HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.1, random_state=0)


def thr_at_recall(y, s, r=TARGET_RECALL):
    fpr, tpr, thr = roc_curve(y, s); return float(thr[np.argmax(tpr >= r)])


def cv_nested(X, Y, G, cols):
    """Outer worker-wise 5-fold CV. For each outer fold, the alert threshold is set to 90% recall on inner
    (4-fold, worker-wise) out-of-fold scores of the training workers, so no test data touch the threshold."""
    s = np.zeros(Y.size); th = np.zeros(Y.size)
    for tr, te in GroupKFold(5).split(X, Y, G):
        s[te] = model().fit(X[tr][:, cols], Y[tr]).predict_proba(X[te][:, cols])[:, 1]
        inner = np.zeros(tr.size)
        for itr, ite in GroupKFold(4).split(X[tr], Y[tr], G[tr]):
            inner[ite] = model().fit(X[tr][itr][:, cols], Y[tr][itr]).predict_proba(X[tr][ite][:, cols])[:, 1]
        th[te] = thr_at_recall(Y[tr], inner)
    return s, th


def rule_nested(score, Y, G):
    th = np.zeros(Y.size)
    for tr, te in GroupKFold(5).split(score, Y, G): th[te] = thr_at_recall(Y[tr], score[tr])
    return score, th


def episodes(pred, y, dayid, gap=5):
    """Debounced alert episodes: runs of alerts merged if <gap min apart. False episode = no true label within run."""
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


def strain_events(days, pred_by_day, H, window=60):
    """Event-level analysis: a high-strain episode starts when PSI first reaches 7 during work after >= 15 min below.
    Warned if an alert occurred in the `window` minutes before onset; lead = onset - first alert of the last
    continuous alert run (gaps < 5 min) before onset."""
    leads = []; n_ev = 0
    for k, d in enumerate(days):
        if k not in pred_by_day: continue
        hi = d["psi"] >= PSI_HIGH; on = d["on"]; p = pred_by_day[k]
        below = 15
        for t in range(hi.size):
            if hi[t] and on[t] and below >= 15:
                n_ev += 1
                lo = max(0, t - window); pa = p[lo:t]
                if pa.any():
                    last = lo + np.flatnonzero(pa)[-1]; first = last
                    while first - 1 >= lo and p[max(lo, first - 5):first].any():
                        first = max(lo, first - 5) + np.flatnonzero(p[max(lo, first - 5):first])[0]
                    leads.append(t - first)
                else:
                    leads.append(-1)
            below = 0 if hi[t] else below + 1
    L = np.array(leads)
    w = L[L > 0]
    return dict(events=int(n_ev), warned=float((L > 0).mean()) if n_ev else 0.0,
                warned_10min=float((L >= 10).mean()) if n_ev else 0.0, median_lead_min=float(np.median(w)) if w.size else 0.0,
                lead_p25=float(np.percentile(w, 25)) if w.size else 0.0, lead_p75=float(np.percentile(w, 75)) if w.size else 0.0)


def metrics(s, th, Y, D):
    pred = s >= th
    p, r, f, _ = precision_recall_fscore_support(Y, pred, average="binary", zero_division=0)
    tp, fa = episodes(pred, Y, D)
    return dict(AUROC=float(roc_auc_score(Y, s)), AUPRC=float(average_precision_score(Y, s)), precision=float(p),
                recall=float(r), F1=float(f), false_alarm_episodes_per_hour=fa / (Y.size / 60),
                episode_precision=tp / max(1, tp + fa), threshold=float(np.median(th)))


def boot_ci(s, th, Y, D, G, seed=1):
    """Worker-level bootstrap 95% CIs. Episode counts are computed once per worker-day and resampled with the workers."""
    rng = np.random.default_rng(seed); w = np.unique(G)
    pred = s >= th
    day_fa = {}; day_rows = {}
    for k in np.unique(D):
        mm = D == k; tp, fa = episodes(pred[mm], Y[mm], np.zeros(mm.sum())); day_fa[k] = fa; day_rows[k] = mm.sum()
    by = {g: np.flatnonzero(G == g) for g in w}
    days_of = {g: np.unique(D[by[g]]) for g in w}
    vals = {k: [] for k in ["AUROC", "AUPRC", "precision", "recall", "false_alarm_episodes_per_hour"]}
    for b in range(B):
        pick = rng.choice(w, w.size, replace=True)
        idx = np.concatenate([by[g] for g in pick])
        ys, pp = Y[idx], pred[idx]
        if ys.all() or not ys.any(): continue
        if b < 200:
            vals["AUROC"].append(roc_auc_score(ys, s[idx])); vals["AUPRC"].append(average_precision_score(ys, s[idx]))
        tp = (ys & pp).sum(); vals["precision"].append(tp / max(1, pp.sum())); vals["recall"].append(tp / ys.sum())
        fa = sum(day_fa[k] for g in pick for k in days_of[g]); rows = sum(day_rows[k] for g in pick for k in days_of[g])
        vals["false_alarm_episodes_per_hour"].append(fa / (rows / 60))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def boot_diff(a, b, G, seed=2):
    """95% CI of mean(a) - mean(b) over workers (a, b per-row values)."""
    rng = np.random.default_rng(seed); w = np.unique(G); by = {g: np.flatnonzero(G == g) for g in w}; out = []
    for _ in range(B):
        idx = np.concatenate([by[g] for g in rng.choice(w, w.size, replace=True)]); out.append(a[idx].mean() - b[idx].mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    t0 = time.time()
    profs, days, env_ex = gen()
    n = MINUTES.size
    ALL = list(range(len(sim.FEAT_NAMES)))
    out = {"seed": SEED}
    on = np.concatenate([d["on"] for d in days]); hs = np.concatenate([d["psi"] >= PSI_HIGH for d in days])
    morn = np.concatenate([MINUTES < 720 for d in days])
    out["cohort"] = dict(workers=N_W, days=N_D, worker_hours=float(on.sum() / 60),
                         acclimatized=int(sum(p["acclimatized"] for p in profs)),
                         frac_work_time_high_strain=float(hs[on].mean()),
                         share_high_strain_in_morning_shift=float((hs & morn & on).sum() / max(1, (hs & on).sum())),
                         peak_ct=float(max(d["ct"].max() for d in days)),
                         wbgt_day0={s: dict(peak=float(env_ex[s].max()),
                                            mean_shift=float(env_ex[s][days[0]["on"]].mean())) for s in SITES},
                         ta_peak=float(env_ex["Ta"].max()), rh_min=float(env_ex["RH"].min()))
    print("cohort", {k: v for k, v in out["cohort"].items() if not isinstance(v, dict)}, flush=True)
    # ---------------- E1
    E1, ROC = {}, {}
    for H in HZ:
        X, Y, G, D, ISO = build(days, lambda d: np.arange(n), H)
        sc = {"ENV_rule (ISO 7243)": rule_nested(ISO, Y, G), "PSI_reactive": rule_nested(X[:, 11], Y, G),
              "ENV_ML": cv_nested(X, Y, G, ENV_IDX), "PHY_ML": cv_nested(X, Y, G, PHY_IDX), "HeatGuard (fused)": cv_nested(X, Y, G, ALL)}
        E1[H] = {"prevalence": float(Y.mean())}
        for k, (s, th) in sc.items():
            m = metrics(s, th, Y, D)
            if H == 20:
                m["ci"] = boot_ci(s, th, Y, D, G)
                m["pooled_threshold"] = metrics(s, np.full(Y.size, thr_at_recall(Y, s)), Y, D)
                pred_by_day = {}
                for kk in np.unique(D):
                    mm = D == kk; full = np.zeros(n, bool); full[np.flatnonzero(days[kk]["on"] & (np.arange(n) < n - max(HZ)))] = (s[mm] >= th[mm])
                    pred_by_day[int(kk)] = full
                m["events"] = strain_events(days, pred_by_day, H)
                fpr, tpr, _ = roc_curve(Y, s); ROC[k] = [fpr[::max(1, len(fpr) // 300)].tolist(), tpr[::max(1, len(tpr) // 300)].tolist()]
            E1[H][k] = m
        if H == 20:
            s_f, s_p = sc["HeatGuard (fused)"][0], sc["PHY_ML"][0]
            th_f, th_p = sc["HeatGuard (fused)"][1], sc["PHY_ML"][1]
            fa_rows = lambda s, th: ((s >= th) & ~Y).astype(float)
            E1[H]["fusion_gain_falsealarm_minutes_ci"] = boot_diff(fa_rows(s_f, th_f), fa_rows(s_p, th_p), G)
        print("E1 H", H, {k: (round(v["AUROC"], 3), round(v["precision"], 3), round(v["recall"], 3), round(v["false_alarm_episodes_per_hour"], 3)) for k, v in E1[H].items() if isinstance(v, dict) and "AUROC" in v}, flush=True)
    out["E1"] = E1
    H = 20
    # ---------------- E2: sparse wearable sampling
    E2 = {}
    for per in [1, 5, 10]:
        X, Y, G, D, _ = build(days, lambda d, per=per: fixed_idx(n, per), H)
        E2[per] = {k: metrics(*cv_nested(X, Y, G, c), Y, D) for k, c in [("PHY_ML", PHY_IDX), ("HeatGuard (fused)", ALL)]}
        print("E2 per", per, {k: round(v["AUROC"], 3) for k, v in E2[per].items()}, flush=True)
    out["E2"] = E2
    # ---------------- E3: reporting policies
    aug_per = {k: int(RNG.choice([1, 3, 10])) for k in range(len(days))}
    Xa, Ya, Ga = [], [], []
    for k, d in enumerate(days):
        F, _, _ = sim.features(resample(d, fixed_idx(n, aug_per[k])), 1)
        m = d["on"].copy(); m[-max(HZ):] = False
        Xa.append(F[m]); Ya.append(label_h(d, H)[m]); Ga.append(np.full(m.sum(), d["wid"]))
    Xa = np.vstack(Xa); Ya = np.concatenate(Ya); Ga = np.concatenate(Ga)
    folds = list(GroupKFold(5).split(Xa, Ya, Ga))
    fold_models, worker_fold, fold_thr = [], {}, []
    for fi, (tr, te) in enumerate(folds):
        fold_models.append(model().fit(Xa[tr], Ya[tr]))
        inner = np.zeros(tr.size)
        for itr, ite in GroupKFold(4).split(Xa[tr], Ya[tr], Ga[tr]):
            inner[ite] = model().fit(Xa[tr][itr], Ya[tr][itr]).predict_proba(Xa[tr][ite])[:, 1]
        fold_thr.append(thr_at_recall(Ya[tr], inner))
        for w in np.unique(Ga[te]): worker_fold[int(w)] = fi
    alert_thr = float(np.median(fold_thr))

    def adaptive_idx(d, clf, hi=0.30, lo=0.08, p_hi=1, p_mid=3, p_lo=10, delta=12.0, periodic=True):
        """Edge decides each report: period from current risk tier, plus send-on-delta on HR (event trigger).
        periodic=False with p_* = 10 gives send-on-delta with a 10-min heartbeat."""
        idx = np.zeros(n, int); last = 0; tx = 0
        hr_hold = d["hr_meas"][0]; period = p_lo
        for i in range(n):
            send = (i == 0) or (i - last >= period) or (delta is not None and abs(d["hr_meas"][i] - hr_hold) >= delta)
            if send:
                last = i; hr_hold = d["hr_meas"][i]; tx += int(d["on"][i])
                idx[i] = i
                if periodic:
                    tmp = idx.copy(); tmp[i:] = i
                    Fi, _, _ = sim.features(resample(d, tmp), 1)
                    p = clf.predict_proba(Fi[i:i + 1])[0, 1]
                    period = p_hi if p >= hi else (p_mid if p >= lo else p_lo)
            idx[i] = last
        return idx, tx

    sf_share = json.load(open(os.path.join(OUT, "results_netsim.json")))["sf_share"]
    sfs = np.array([int(k) for k in sf_share]); sfp = np.array(list(sf_share.values())); sfp = sfp / sfp.sum()
    DC_PERIOD = {7: 1, 8: 1, 9: 1, 10: 1, 11: 2, 12: 3}         # minutes: smallest whole-minute period within 1% duty cycle

    def run(policy):
        Ys, Ss, Ts, Ds, Gs, tx_tot, mins = [], [], [], [], [], 0, 0
        prng = np.random.default_rng(77)
        for k, d in enumerate(days):
            fi = worker_fold[d["wid"]]; clf = fold_models[fi]
            if policy == "adaptive": idx, tx = adaptive_idx(d, clf)
            elif policy == "adaptive_tied": idx, tx = adaptive_idx(d, clf, lo=fold_thr[fi])
            elif policy == "adaptive_nosod": idx, tx = adaptive_idx(d, clf, delta=None)
            elif policy == "sod_only": idx, tx = adaptive_idx(d, clf, p_hi=10, p_mid=10, p_lo=10, periodic=False)
            elif policy == "dc_fixed":
                per = DC_PERIOD[int(prng.choice(sfs, p=sfp))]; ph = int(prng.integers(per))
                idx = fixed_idx(n, per, ph); tx = int(np.ceil(d["on"].sum() / per))
            else:
                idx = fixed_idx(n, policy); tx = int(np.ceil(d["on"].sum() / policy))
            F, _, _ = sim.features(resample(d, idx), 1)
            m = d["on"].copy(); m[-max(HZ):] = False
            Ys.append(label_h(d, H)[m]); Ss.append(clf.predict_proba(F[m])[:, 1]); Ts.append(np.full(m.sum(), fold_thr[fi]))
            Ds.append(np.full(m.sum(), k)); Gs.append(np.full(m.sum(), d["wid"]))
            tx_tot += tx; mins += d["on"].sum()
        Ys, Ss, Ts, Ds, Gs = map(np.concatenate, (Ys, Ss, Ts, Ds, Gs))
        return Ys, Ss, Ts, Ds, Gs, tx_tot / (mins / 60)

    E3, rows = {}, {}
    for pol in [1, 3, 5, 10, "dc_fixed", "sod_only", "adaptive_nosod", "adaptive", "adaptive_tied"]:
        Ys, Ss, Ts, Ds, Gs, rph = run(pol)
        m = metrics(Ss, Ts, Ys, Ds); m["reports_per_hour"] = rph; m["ci"] = boot_ci(Ss, Ts, Ys, Ds, Gs)
        E3[str(pol)] = m; rows[str(pol)] = (Ys, Ss >= Ts, Gs)
        print("E3", pol, {k: round(v, 3) for k, v in m.items() if isinstance(v, float)}, flush=True)
    yA, pA, gA = rows["adaptive"]; y5, p5, _ = rows["5"]
    rec = lambda y, p: np.where(y, p.astype(float), np.nan)
    a, b = rec(yA, pA), rec(y5, p5)
    rng = np.random.default_rng(3); w = np.unique(gA); by = {g: np.flatnonzero(gA == g) for g in w}; diffs = []
    for _ in range(B):
        idx = np.concatenate([by[g] for g in rng.choice(w, w.size, replace=True)]); diffs.append(np.nanmean(a[idx]) - np.nanmean(b[idx]))
    E3["adaptive_vs_5min_recall_diff_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    E3["alert_threshold_median"] = alert_thr; E3["fold_thresholds"] = fold_thr
    for share in [0.5, 1.0, 2.0]:
        base = 60 * 1.0; ref = 60 * share + base
        for k in list(E3):
            if isinstance(E3[k], dict): E3[k][f"energy_rel_share{share}"] = (E3[k]["reports_per_hour"] * share + base) / ref
    out["E3"] = E3
    # ---------------- E5: site-matching error
    E5 = {}
    others = {s: [o for o in SITES if o != s] for s in SITES}
    for p_err in [0.0, 0.1, 0.25, 0.5]:
        mrng = np.random.default_rng(5)
        mod = []
        for d in days:
            dd = dict(d); wb = d["wbgt"].copy(); site = d["site"]
            starts = np.flatnonzero(np.r_[True, site[1:] != site[:-1]])
            ends = np.r_[starts[1:], site.size]
            for a_, b_ in zip(starts, ends):
                if mrng.random() < p_err:
                    wrong = others[site[a_]][int(mrng.integers(2))]
                    wb[a_:b_] = CACHE[d["day"]][wrong][3][a_:b_]
            dd["wbgt"] = wb; mod.append(dd)
        X, Y, G, D, _ = build(mod, lambda d: np.arange(n), H)
        E5[str(p_err)] = {k: metrics(*cv_nested(X, Y, G, c), Y, D) for k, c in [("ENV_ML", ENV_IDX), ("HeatGuard (fused)", ALL)]}
        print("E5", p_err, {k: (round(v["AUROC"], 3), round(v["false_alarm_episodes_per_hour"], 3)) for k, v in E5[str(p_err)].items()}, flush=True)
    out["E5"] = E5
    # ---------------- footprint, edge timing
    final = model().fit(Xa, Ya)
    xs = Xa[:3000]
    t1 = time.perf_counter(); [final.predict_proba(xs) for _ in range(5)]
    batch_us = (time.perf_counter() - t1) / (5 * len(xs)) * 1e6
    t1 = time.perf_counter(); [final.predict_proba(xs[i:i + 1]) for i in range(300)]
    single_ms = (time.perf_counter() - t1) / 300 * 1e3
    nodes = sum(len(p[0].nodes) for p in final._predictors)
    # full edge pipeline per worker-day (Kalman filter + 12 features + model, all 720 minutes)
    t1 = time.perf_counter()
    for d in days[:50]:
        F, _, _ = sim.features(d, 1); final.predict_proba(F)
    pipe_us_per_min = (time.perf_counter() - t1) / (50 * n) * 1e6
    depth = max(int(p[0].nodes["depth"].max()) for p in final._predictors)
    out["footprint"] = dict(trees=len(final._predictors), nodes=int(nodes), compact_bytes=int(nodes * 13), max_depth=depth,
                            comparisons_per_inference=int(len(final._predictors) * depth),
                            pickle_kb=len(pickle.dumps(final)) / 1024, batch_us=batch_us, single_ms=single_ms,
                            pipeline_us_per_worker_minute=pipe_us_per_min)
    # ---------------- bandwidth / data minimisation
    raw = 3600 * 12
    fa_h = E1[H]["HeatGuard (fused)"]["false_alarm_episodes_per_hour"]
    true_ep_h = out["cohort"]["frac_work_time_high_strain"] * 60 / 15
    edge = (4 + fa_h + true_ep_h) * 64
    per_min = 60 * 12
    out["bandwidth"] = dict(raw_bytes_h=raw, edge_bytes_h=edge, reduction=1 - edge / raw, per_minute_forward_bytes_h=per_min,
                            reduction_vs_per_minute=1 - edge / per_min)
    out["runtime_s"] = time.time() - t0
    json.dump(out, open(f"{OUT}/results2.json" if SEED == 2027 else f"{OUT}/results2_seed{SEED}.json", "w"), indent=1, default=float)
    if SEED != 2027:
        print("done", out["runtime_s"]); return
    json.dump(ROC, open(f"{OUT}/roc20.json", "w"))
    e = max([d for d in days if d["day"] == 0], key=lambda d: d["psi"].max())
    F, _, _ = sim.features(e, 1)
    np.savez(f"{OUT}/fig2.npz", minutes=MINUTES, **{f"wbgt_{s}": env_ex[s] for s in SITES}, Ta=env_ex["Ta"], S=env_ex["S"],
             ct=e["ct"], ctest=sim.buller_kf(e["hr_meas"]), hr=e["hr_meas"], psi=e["psi"],
             score=fold_models[worker_fold[e["wid"]]].predict_proba(F)[:, 1], on=e["on"], M=e["M"], thr=alert_thr,
             wbgt_worker=e["wbgt"])
    print("done", out["runtime_s"])


if __name__ == "__main__":
    main()
