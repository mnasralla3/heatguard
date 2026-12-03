import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""
HeatGuard reproducible simulation study.
Riyadh-like summer microclimate -> WBGT (Stull wet bulb + globe from MRT, ISO 7726),
synthetic outdoor-worker cohort physiology, Buller (2013) Kalman-filter core-temperature
estimation from HR, PSI (Moran 1998) labels, environment-only / physiology-only / fused
predictors, and risk-adaptive sensing & offloading policies.

All numbers produced here are SIMULATION outputs. Seed fixed for reproducibility.
"""
import json, time, pickle, numpy as np
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_fscore_support, average_precision_score
from sklearn.model_selection import GroupKFold

RNG = np.random.default_rng(2027)
OUT = os.path.join(ROOT, "out")
import os; os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- environment
SITES = {  # sun exposure factor, air-temp offset (C), wind factor
    "open_asphalt": (1.00, 1.5, 0.8),
    "street_canyon": (0.50, 0.5, 0.6),
    "shaded_arcade": (0.15, -1.0, 0.5),
}
MINUTES = np.arange(6 * 60, 18 * 60)  # 06:00-18:00 local, 1-min resolution


def stull_wet_bulb(T, RH):
    return (T * np.arctan(0.151977 * np.sqrt(RH + 8.313659)) + np.arctan(T + RH)
            - np.arctan(RH - 1.676331) + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH) - 4.686035)


def globe_from_mrt(Ta, Tmrt, v):
    # ISO 7726 forced convection, 150 mm globe, emissivity 0.95: (Tmrt+273)^4 = (Tg+273)^4 + 2.5e8 v^0.6 (Tg-Ta)
    f = lambda Tg: (Tg + 273.15) ** 4 + 2.5e8 * max(v, 0.1) ** 0.6 * (Tg - Ta) - (Tmrt + 273.15) ** 4
    return brentq(f, Ta - 5, Tmrt + 5)


def day_weather(rng):
    tmax = rng.normal(44.0, 1.5); tmin = rng.normal(30.5, 1.2)
    h = MINUTES / 60.0
    # diurnal temperature: min ~06:00, max ~15:00
    Ta = tmin + (tmax - tmin) * np.clip(np.sin(np.pi * (h - 6) / 18) ** 1.3, 0, None)
    Ta += np.cumsum(rng.normal(0, 0.03, h.size)); Ta -= np.linspace(0, Ta[-1] - Ta[0] - (Ta[-1] - Ta[0]), h.size) * 0
    RH = np.clip(28 - 0.9 * (Ta - tmin) + rng.normal(0, 1.0, h.size), 6, 40)
    elev = np.clip(np.sin(np.pi * (h - 5.6) / 13.2), 0, None)  # sunrise ~05:40, sunset ~18:50 (July)
    S = 1020 * elev ** 1.15 * rng.uniform(0.92, 1.0)  # global horizontal irradiance W/m2 (clear sky, dust-attenuated)
    v = np.clip(rng.normal(3.2, 0.6) + 0.8 * np.sin(np.pi * (h - 9) / 12) + rng.normal(0, 0.4, h.size), 0.5, 8)
    return Ta, RH, S, v


# ---------------------------------------------------------------- real weather (Open-Meteo / ERA5, Riyadh, Jul-Aug 2025)
_REAL = None
def real_days():
    global _REAL
    if _REAL is None:
        j = json.load(open(os.path.join(ROOT, "data/riyadh_openmeteo_2025_JulAug.json")))["hourly"]
        n_days = len(j["time"]) // 24
        _REAL = {k: np.array(j[k], float).reshape(n_days, 24) for k in j if k != "time"}
        _REAL["t0"] = np.array(j["time"]).reshape(n_days, 24)[:, 0]
    return _REAL


LAST_DOY = 200   # day of year of the most recent day_weather_real() call (used by site_wbgt)


def day_weather_real(d):
    """Minute-resolution weather for real day index d (06:00-18:00 local), linear interpolation of hourly values.
    Hourly radiation in ERA5 is the mean of the preceding hour, so it is centred at hh-0.5."""
    global LAST_DOY
    R = real_days(); h = MINUTES / 60.0; hrs = np.arange(24.0)
    LAST_DOY = int(np.datetime64(int(R["t0"][d]) + 3 * 3600, "s").astype("datetime64[D]").astype(object).timetuple().tm_yday)
    Ta = np.interp(h, hrs, R["temperature_2m"][d]); RH = np.interp(h, hrs, R["relative_humidity_2m"][d])
    S = np.clip(np.interp(h, hrs - 0.5, R["shortwave_radiation"][d]), 0, None)
    v10 = np.interp(h, hrs, R["wind_speed_10m"][d])
    v = np.clip(v10 * np.log(2 / 0.1) / np.log(10 / 0.1), 0.3, None)  # log-law 10 m -> 2 m, z0 = 0.1 m
    return Ta, RH, S, v


def site_wbgt(Ta, RH, S, v, site, doy=None):
    """WBGT at a site type with the Liljegren et al. (2008) model (natural wet-bulb and 150-mm globe from solar
    irradiance, wind and humidity). Site types scale the irradiance reaching the sensor (sun), add an air-temperature
    excess proportional to irradiance (dT per 1000 W/m2) and scale the wind (wf)."""
    import liljegren_py
    sun, dT, wf = SITES[site]
    ta = Ta + dT * (S / 1000)
    vv = v * wf
    tg, tnw, tpsy, wbgt = liljegren_py.wbgt(LAST_DOY if doy is None else doy, MINUTES, ta, RH, S * sun, vv)
    return ta, tg, tnw, wbgt


# ---------------------------------------------------------------- workers
def iso7243_limit(M, acclimatized=True):  # reference WBGT (ISO 7243:2017), M in W
    return 56.7 - 11.5 * np.log10(M) if acclimatized else 59.9 - 14.1 * np.log10(M)


def buller_kf(hr, ct0=37.1):
    """Buller et al. 2013 extended Kalman filter, minute-by-minute HR -> core temperature."""
    a, gamma = 1.0, 0.022 ** 2
    b0, b1, b2, sigma = -7887.1, 384.4286, -4.5714, 18.88
    x, v = ct0, 0.0
    out = np.empty(hr.size)
    for i, z in enumerate(hr):
        xp, vp = a * x, a * a * v + gamma
        c = 2 * b2 * xp + b1
        k = vp * c / (c * c * vp + sigma ** 2)
        x = xp + k * (z - (b2 * xp ** 2 + b1 * xp + b0))
        v = (1 - k * c) * vp
        out[i] = x
    return out


def psi(ct, hr, ct0, hr0):
    return 5 * (ct - ct0) / (39.5 - ct0) + 5 * (hr - hr0) / (180 - hr0)


PHYS = dict(ct_load=0.0026, ct_heat=0.115, tau_up=22.0, tau_down=28.0, hr_load=0.125, hr_ct=31.0, hr_drift=0.02,
            hr_tau=2.5, hr_noise=4.0)   # simulator physiology parameters (Appendix A); varied in robustness tests


def simulate_worker_day(rng, wid, day, weather, site_cache, prof):
    n = MINUTES.size
    h = MINUTES / 60
    on = ((h >= 6) & (h < 12)) | ((h >= 15) & (h < 18))  # Saudi summer midday outdoor work ban 12:00-15:00
    # task schedule: blocks of 45 min work / 15 min rest; work site depends on task
    M = np.full(n, 105.0); site = np.array(["shaded_arcade"] * n, dtype=object)
    t = 0
    while t < n:
        if on[t]:
            blk = rng.integers(30, 61)
            task = rng.choice(["heavy", "moderate", "light"], p=prof["task_p"])
            m = {"heavy": rng.normal(415, 25), "moderate": rng.normal(300, 20), "light": rng.normal(200, 15)}[task]
            s = rng.choice(list(SITES), p=prof["site_p"])
            M[t:t + blk] = m; site[t:t + blk] = s
            t += blk
            rest = rng.integers(8, 20)
            M[t:t + rest] = 120; site[t:t + rest] = "shaded_arcade"; t += rest
        else:
            t += 1
    wbgt = np.array([site_cache[s][3][i] for i, s in enumerate(site)])
    ta = np.array([site_cache[s][0][i] for i, s in enumerate(site)])
    # ground-truth core temperature: first-order approach to load-dependent equilibrium
    ct = np.empty(n); hr = np.empty(n); x = prof["ct0"]; hrl = prof["hr0"]
    for i in range(n):
        heat = max(0.0, wbgt[i] - prof["wbgt_neutral"])
        eq = prof["ct0"] + PHYS["ct_load"] * (M[i] - 105) + prof["sens"] * PHYS["ct_heat"] * heat * (M[i] / 300)
        tau = PHYS["tau_up"] if eq > x else PHYS["tau_down"]
        x += (eq - x) / tau + rng.normal(0, 0.004)
        ct[i] = x
        hr_t = prof["hr0"] + PHYS["hr_load"] * (M[i] - 105) + PHYS["hr_ct"] * (x - prof["ct0"]) + PHYS["hr_drift"] * i * (M[i] > 150)
        hrl += (hr_t - hrl) / PHYS["hr_tau"]
        hr[i] = hrl
    hr_meas = hr + rng.normal(0, PHYS["hr_noise"], n)          # wrist PPG HR noise
    tsk = 33.0 + 0.18 * (ta - 33) + 0.35 * (ct - 37) + 0.004 * site_cache["open_asphalt"][2][0] * 0 \
        + np.array([SITES[s][0] for s in site]) * 0.8 + rng.normal(0, 0.25, n)
    act = np.clip((M - 105) / 330 + rng.normal(0, 0.05, n), 0, 1.2)  # accelerometer activity index
    P = psi(ct, hr, prof["ct0"], prof["hr0"])
    return dict(wid=wid, day=day, acclimatized=prof["acclimatized"], M=M, site=site, wbgt=wbgt, ta=ta, ct=ct, hr=hr, hr_meas=hr_meas,
                tsk=tsk, act=act, psi=P, on=on)


def make_profiles(n_workers, rng):
    profs = []
    for w in range(n_workers):
        accl = rng.random() < 0.7
        profs.append(dict(
            ct0=rng.normal(37.0, 0.15), hr0=rng.normal(72, 7),
            sens=np.clip(rng.normal(1.0 if accl else 1.35, 0.18), 0.6, 1.9),
            wbgt_neutral=rng.normal(23.0, 1.0),
            task_p=rng.dirichlet([3, 4, 3]), site_p=rng.dirichlet([4, 3, 2]), acclimatized=bool(accl)))
    return profs


# ---------------------------------------------------------------- features
H = 10          # prediction horizon (min)
PSI_HIGH = 7.0  # "high strain" (Moran 1998 scale 0-10)


def features(d, sample_period=1):
    """Edge features at each minute using HR samples taken every `sample_period` minutes (sample-and-hold)."""
    n = d["hr"].size
    idx = (np.arange(n) // sample_period) * sample_period
    hr_s = d["hr_meas"][idx]; tsk_s = d["tsk"][idx]; act_s = d["act"][idx]
    ct_est = buller_kf(hr_s)
    def lagdiff(x, k): return x - np.concatenate([np.full(k, x[0]), x[:-k]])
    def rmean(x, k):
        c = np.cumsum(np.insert(x, 0, 0)); i = np.arange(n); j = np.maximum(0, i - k + 1)
        return (c[i + 1] - c[j]) / (i + 1 - j)
    hr_m5 = rmean(hr_s, 5)
    hr0_est = np.percentile(d["hr_meas"][:30], 20)
    psi_est = 5 * (ct_est - 37.0) / 2.5 + 5 * (hr_m5 - hr0_est) / (180 - hr0_est)
    expo = np.cumsum(np.clip(d["wbgt"] - 26, 0, None)) / 60.0
    lim = iso7243_limit(np.clip(105 + 330 * act_s, 105, 520))
    F = np.column_stack([
        d["wbgt"], lagdiff(d["wbgt"], 10), d["wbgt"] - lim,              # environment (street node at worker's site)
        expo,
        hr_m5, lagdiff(hr_m5, 10), tsk_s, ct_est, lagdiff(ct_est, 10),  # physiology
        act_s, rmean(act_s, 15), psi_est])
    return F, psi_est, lim


FEAT_NAMES = ["WBGT", "dWBGT_10", "WBGT_minus_limit", "heat_dose",
              "HR_5min", "dHR_10", "Tsk", "CT_est", "dCT_10", "activity", "activity_15", "PSI_est"]
ENV_IDX = [0, 1, 2, 3, 9, 10]
PHY_IDX = [4, 5, 6, 7, 8, 9, 10, 11]


def labels(d):
    P = d["psi"]; y = np.zeros(P.size, bool)
    y[:-H] = P[H:] >= PSI_HIGH
    return y


# ---------------------------------------------------------------- run
def main():
    t0 = time.time()
    N_W, N_D = 40, 10
    profs = make_profiles(N_W, RNG)
    days = []
    env_example = None
    for dday in range(N_D):
        wx = day_weather(RNG)
        cache = {s: site_wbgt(*wx, s) for s in SITES}
        if dday == 0:
            env_example = {s: cache[s][3].tolist() for s in SITES}
            env_example["Ta"] = wx[0].tolist(); env_example["S"] = wx[2].tolist()
        for w in range(N_W):
            days.append(simulate_worker_day(RNG, w, dday, wx, cache, profs[w]))
    # dataset
    X, Y, G, ON, PSIEST, LIM = [], [], [], [], [], []
    for d in days:
        F, pe, lim = features(d); y = labels(d)
        m = d["on"].copy(); m[-H:] = False
        X.append(F[m]); Y.append(y[m]); G.append(np.full(m.sum(), d["wid"])); PSIEST.append(pe[m]); LIM.append(lim[m])
    X = np.vstack(X); Y = np.concatenate(Y); G = np.concatenate(G); PSIEST = np.concatenate(PSIEST)
    prev = Y.mean()
    # descriptive stats
    allpsi = np.concatenate([d["psi"][d["on"]] for d in days])
    hrs = np.concatenate([(d["psi"] >= PSI_HIGH)[d["on"]] for d in days])
    morning = np.concatenate([((d["psi"] >= PSI_HIGH) & (MINUTES < 12 * 60))[d["on"]] for d in days])
    stats = dict(n_workers=N_W, n_days=N_D, n_samples=int(Y.size), prevalence=float(prev),
                 frac_time_high_strain=float(hrs.mean()),
                 share_high_strain_before_noon=float(morning.sum() / max(1, hrs.sum())),
                 max_ct=float(max(d["ct"].max() for d in days)),
                 wbgt_peak={s: float(np.max(env_example[s])) for s in SITES},
                 wbgt_mean_work={s: float(np.mean(np.array(env_example[s])[((MINUTES>=360)&(MINUTES<720))|((MINUTES>=900)&(MINUTES<1080))])) for s in SITES})
    # ---- models with subject-wise 5-fold CV
    gkf = GroupKFold(n_splits=5)
    scores = {k: np.zeros(Y.size) for k in ["ENV_rule", "PSI_reactive", "ENV_ML", "PHY_ML", "FUSED"]}
    # ENV rule: WBGT minus ISO limit (continuous score)
    scores["ENV_rule"] = X[:, 2]
    scores["PSI_reactive"] = PSIEST
    for tr, te in gkf.split(X, Y, G):
        for name, idx in [("ENV_ML", ENV_IDX), ("PHY_ML", PHY_IDX), ("FUSED", list(range(X.shape[1])))]:
            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.1, random_state=0)
            clf.fit(X[tr][:, idx], Y[tr]); scores[name][te] = clf.predict_proba(X[te][:, idx])[:, 1]
    res = {}
    rocs = {}
    for k, s in scores.items():
        auc = roc_auc_score(Y, s); ap = average_precision_score(Y, s)
        # operating point: threshold giving >= 90% recall (safety-first)
        fpr, tpr, thr = roc_curve(Y, s)
        j = np.argmax(tpr >= 0.90); th = thr[j]
        pred = s >= th
        p, r, f, _ = precision_recall_fscore_support(Y, pred, average="binary", zero_division=0)
        # false alarms per worker-hour
        fa_h = float(((pred) & (~Y)).sum() / (Y.size / 60))
        res[k] = dict(AUROC=float(auc), AUPRC=float(ap), precision=float(p), recall=float(r), F1=float(f),
                      false_alarms_per_hour=fa_h, threshold=float(th))
        sel = np.linspace(0, len(fpr) - 1, 200).astype(int)
        rocs[k] = (fpr[sel].tolist(), tpr[sel].tolist())
    # ---- lead time: per high-strain episode, minutes between first alert and onset (FUSED vs reactive)
    def lead_times(name, th):
        leads = []; missed = 0; off = 0
        for d in days:
            F, pe, _ = features(d)
            m = d["on"].copy(); m[-H:] = False
            n_on = m.sum(); s = scores[name][off:off + n_on]; off += n_on
            full = np.full(d["psi"].size, -np.inf); full[np.where(m)[0]] = s
            hs = d["psi"] >= PSI_HIGH
            onsets = np.where(hs & ~np.concatenate([[False], hs[:-1]]))[0]
            for o in onsets:
                win = full[max(0, o - 30):o + 1]
                hit = np.where(win >= th)[0]
                if hit.size: leads.append(len(win) - 1 - hit[0])
                else: missed += 1
        return leads, missed
    lt = {}
    for k in ["ENV_rule", "PSI_reactive", "FUSED"]:
        L, miss = lead_times(k, res[k]["threshold"])
        lt[k] = dict(median_lead_min=float(np.median(L)) if L else 0.0, iqr=[float(np.percentile(L, 25)), float(np.percentile(L, 75))] if L else [0, 0],
                     episodes=len(L) + miss, detected=len(L), missed=miss)
    # ---- final fused model (all data) -> footprint + inference time
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.1, random_state=0).fit(X, Y)
    size_kb = len(pickle.dumps(clf)) / 1024
    n_nodes = sum(len(p[0].nodes) for p in clf._predictors)
    xs = X[:2000]
    t1 = time.perf_counter()
    for _ in range(5): clf.predict_proba(xs)
    inf_us = (time.perf_counter() - t1) / (5 * len(xs)) * 1e6
    t1 = time.perf_counter()
    for i in range(300): clf.predict_proba(xs[i:i + 1])
    single_ms = (time.perf_counter() - t1) / 300 * 1e3
    # ---- C3: risk-adaptive sensing and offloading
    # Assumed parameters (typical values; sensitivity analysed): per HR transmission (BLE notify + PPG burst)
    E_TX_WEAR = 1.0      # relative energy units per wearable report
    E_BASE_WEAR_PER_MIN = 0.6  # baseline wearable consumption per minute (MCU sleep + display + IMU), same units
    POLICIES = {"fixed_1min": lambda p: 1, "fixed_5min": lambda p: 5, "fixed_10min": lambda p: 10,
                "adaptive": None}
    def run_policy(name):
        tx_total = 0; minutes_total = 0; Yp, Sp = [], []
        for d in days:
            F1, _, _ = features(d, 1)
            n = d["psi"].size
            if name != "adaptive":
                per = POLICIES[name](0)
                F, _, _ = features(d, per); tx = np.ceil(d["on"].sum() / per)
            else:
                # risk-tiered period: low risk -> 10 min, medium -> 3 min, high -> 1 min; decided at edge each minute
                p_now = clf.predict_proba(F1)[:, 1]
                period = np.where(p_now >= 0.30, 1, np.where(p_now >= 0.08, 3, 10))
                hr_idx = np.zeros(n, int); last = 0; tx = 0
                for i in range(n):
                    if i - last >= period[last] or i == 0:
                        last = i; tx += d["on"][i]
                    hr_idx[i] = last
                dd = dict(d); dd["hr_meas"] = d["hr_meas"][hr_idx]; dd["tsk"] = d["tsk"][hr_idx]; dd["act"] = d["act"][hr_idx]
                F, _, _ = features(dd, 1)
            m = d["on"].copy(); m[-H:] = False
            Yp.append(labels(d)[m]); Sp.append(clf.predict_proba(F[m])[:, 1])
            tx_total += tx; minutes_total += d["on"].sum()
        Yp = np.concatenate(Yp); Sp = np.concatenate(Sp)
        pred = Sp >= res["FUSED"]["threshold"]
        p, r, f, _ = precision_recall_fscore_support(Yp, pred, average="binary", zero_division=0)
        energy = tx_total * E_TX_WEAR + minutes_total * E_BASE_WEAR_PER_MIN
        return dict(reports_per_hour=float(tx_total / (minutes_total / 60)), recall=float(r), precision=float(p),
                    AUROC=float(roc_auc_score(Yp, Sp)), energy_units=float(energy))
    pol = {k: run_policy(k) for k in POLICIES}
    ref = pol["fixed_1min"]["energy_units"]
    for k in pol: pol[k]["energy_rel"] = pol[k]["energy_units"] / ref
    # sensitivity: radio share of energy +-50%
    sens = {}
    for share in [0.5, 1.0, 1.5]:
        e = {k: (pol[k]["reports_per_hour"] * share + 60 * E_BASE_WEAR_PER_MIN) for k in pol}
        sens[str(share)] = {k: e[k] / e["fixed_1min"] for k in e}
    # ---- bandwidth / privacy: bytes leaving the edge per worker-hour
    RAW_BYTES = 12   # HR+Tsk+activity+timestamp per sample, 1 Hz raw stream to cloud
    ALERT_BYTES = 64 # alert/summary message
    cloud_raw = 3600 * RAW_BYTES
    alerts_per_hour = res["FUSED"]["recall"] * stats["prevalence"] * 60 / 5 + res["FUSED"]["false_alarms_per_hour"] / 5
    edge = 60 / 15 * ALERT_BYTES + alerts_per_hour * ALERT_BYTES  # 15-min summaries + alerts (debounced 5 min)
    bw = dict(cloud_raw_bytes_per_hour=cloud_raw, edge_bytes_per_hour=float(edge), reduction=float(1 - edge / cloud_raw))
    # feature importance proxy: drop-group AUROC already in ENV/PHY; save
    out = dict(stats=stats, detection=res, lead_time=lt, footprint=dict(size_kb=size_kb, tree_nodes=int(n_nodes),
               batch_inference_us_per_sample=inf_us, single_inference_ms=single_ms),
               policies=pol, sensitivity=sens, bandwidth=bw, runtime_s=time.time() - t0)
    json.dump(out, open(f"{OUT}/results.json", "w"), indent=2)
    # save for figures
    ex = [d for d in days if d["day"] == 0]
    # pick worker with highest psi on day 0
    e = max(ex, key=lambda d: d["psi"].max())
    F, pe, _ = features(e)
    e_score = clf.predict_proba(F)[:, 1]
    np.savez(f"{OUT}/figdata.npz", minutes=MINUTES, **{f"wbgt_{s}": np.array(env_example[s]) for s in SITES},
             Ta=np.array(env_example["Ta"]), S=np.array(env_example["S"]),
             ex_ct=e["ct"], ex_ctest=buller_kf(e["hr_meas"]), ex_hr=e["hr_meas"], ex_psi=e["psi"], ex_score=e_score,
             ex_on=e["on"], ex_M=e["M"], thr=res["FUSED"]["threshold"])
    json.dump(rocs, open(f"{OUT}/rocs.json", "w"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
