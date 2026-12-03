"""Closed-loop impact scenarios: what happens to workers' heat strain and productive time when alerts trigger
a 15-min cooling break in shade. Policies: ban only; ban + ISO 7243 work-rest rule; ban + HeatGuard alerts;
stricter hypothetical ban (11:00-16:00). Real Riyadh weather (Jul-Aug 2025), simulated workers.
Same task plans and noise across policies (common random numbers) so differences are due to the policy only."""
import json, numpy as np, sim, experiments as ex
from sim import MINUTES, SITES

OUT = sim.OUT
H = 20; BREAK = 15; GAP = 10
rng = np.random.default_rng(99)

# ---- fused model (same recipe as export_app: trained on open-loop cohort with mixed reporting)
profs0, days0, _ = ex.gen()
n = MINUTES.size; Xa, Ya = [], []
RA = np.random.default_rng(2027)
for d in days0:
    per = int(RA.choice([1, 3, 10]))
    F, _, _ = sim.features(ex.resample(d, ex.fixed_idx(n, per)), 1)
    m = d["on"].copy(); m[-30:] = False
    Xa.append(F[m]); Ya.append(ex.label_h(d, H)[m])
clf = ex.model().fit(np.vstack(Xa), np.concatenate(Ya))
def _fast(clf):
    """Exact single-row predict_proba for the fitted HistGradientBoosting model (walks its 80 trees directly)."""
    trees = [p[0].nodes for p in clf._predictors]; base = float(np.ravel(clf._baseline_prediction)[0])
    tr = [(t["feature_idx"].tolist(), t["num_threshold"].tolist(), t["left"].tolist(), t["right"].tolist(),
           t["is_leaf"].tolist(), t["value"].tolist(), t["missing_go_to_left"].tolist()) for t in trees]
    def prob(x):
        raw = base
        for fi, th, le, ri, leaf, val, mg in tr:
            k = 0
            while not leaf[k]:
                v = x[fi[k]]
                k = (le[k] if mg[k] else ri[k]) if v != v else (le[k] if v <= th[k] else ri[k])
            raw += val[k]
        return 1.0 / (1.0 + np.exp(-raw))
    return prob
PROB = _fast(clf)
THR = json.load(open(f"{OUT}/results2.json"))["E1"]["20"]["HeatGuard (fused)"]["threshold"]
B0, B1, B2, SG = -7887.1, 384.4286, -4.5714, 18.88


def plan_day(rng, prof):
    """Sequence of (minutes, M, site) work blocks with rests, independent of shift windows."""
    blocks = []
    for _ in range(40):
        task = rng.choice(["heavy", "moderate", "light"], p=prof["task_p"])
        m = {"heavy": rng.normal(415, 25), "moderate": rng.normal(300, 20), "light": rng.normal(200, 15)}[task]
        blocks.append((int(rng.integers(30, 61)), float(m), str(rng.choice(list(SITES), p=prof["site_p"]))))
        blocks.append((int(rng.integers(8, 20)), 120.0, "shaded_arcade"))
    return blocks


def run_day(prof, plan, noise, cache, wx, policy, thr, ban, comply=1.0, delay=0, crng=None, fatigue=None):
    """comply: probability that a worker acts on an alert; delay: minutes between alert and the start of the break.
    fatigue = (c0, kappa): alert-fatigue model; the worker acts on an alert with probability c0 * exp(-kappa * u),
    where u is the number of earlier alerts that day that came while the worker felt fine (true PSI < 5)."""
    u_fa = 0
    h = MINUTES / 60
    on = ((h >= 6) & (h < ban[0])) | ((h >= ban[1]) & (h < 18))
    bi, left = 0, plan[0][0]
    x, hrl = prof["ct0"], prof["hr0"]
    kfx, kfv = 37.1, 0.0
    hist_wb, hist_hr, hist_ct, hist_act = [], [], [], []
    expo = 0.0; brk = 0; last_brk = -99; hr0e_buf = []; pend = -1
    out = dict(strain=0, ct385=0, work=0, onmin=0, breaks=0, ctmax=0.0, ignored=0)
    for i in range(n):
        if pend == i:
            brk = BREAK if on[i] else 0; pend = -1
        if on[i]:
            if brk > 0:
                M, site = 120.0, "shaded_arcade"; brk -= 1
            else:
                M, site = plan[bi][1], plan[bi][2]
                left -= 1
                if left <= 0 and bi + 1 < len(plan): bi += 1; left = plan[bi][0]
        else:
            M, site = 105.0, "shaded_arcade"
        wb = cache[site][3][i]; ta = cache[site][0][i]
        heat = max(0.0, wb - prof["wbgt_neutral"])
        P = sim.PHYS
        eq = prof["ct0"] + P["ct_load"] * (M - 105) + prof["sens"] * P["ct_heat"] * heat * (M / 300)
        x += (eq - x) / (P["tau_up"] if eq > x else P["tau_down"]) + noise["ct"][i]
        hr_t = prof["hr0"] + P["hr_load"] * (M - 105) + P["hr_ct"] * (x - prof["ct0"]) + P["hr_drift"] * i * (M > 150)
        hrl += (hr_t - hrl) / P["hr_tau"]
        hrm = hrl + noise["hr"][i]
        tsk = 33.0 + 0.18 * (ta - 33) + 0.35 * (x - 37) + SITES[site][0] * 0.8 + noise["tsk"][i]
        act = min(1.2, max(0.0, (M - 105) / 330 + noise["act"][i]))
        psi = 5 * (x - prof["ct0"]) / (39.5 - prof["ct0"]) + 5 * (hrl - prof["hr0"]) / (180 - prof["hr0"])
        # edge: Kalman + features (1-min reporting)
        xp, vp = kfx, kfv + 0.022 ** 2; c = 2 * B2 * xp + B1; k = vp * c / (c * c * vp + SG ** 2)
        kfx = xp + k * (hrm - (B2 * xp * xp + B1 * xp + B0)); kfv = (1 - k * c) * vp
        hist_wb.append(wb); hist_hr.append(hrm); hist_ct.append(kfx); hist_act.append(act)
        expo += max(0.0, wb - 26) / 60
        if len(hr0e_buf) < 30: hr0e_buf.append(hrm)
        hr0e = np.percentile(hr0e_buf, 20)
        hr5 = np.mean(hist_hr[-5:]); hr5b = np.mean(hist_hr[max(0, len(hist_hr) - 15):max(1, len(hist_hr) - 10)])
        lim = sim.iso7243_limit(min(520, max(105, 105 + 330 * act)), prof["acclimatized"])
        alert = False
        if on[i] and brk == 0 and pend < 0 and i - last_brk >= BREAK + GAP:
            if policy == "iso":
                alert = wb - lim > 0 and M > 130
            elif policy == "heatguard":
                feat = [wb, wb - hist_wb[max(0, len(hist_wb) - 11)], wb - lim, expo, hr5, hr5 - hr5b, tsk, kfx,
                        kfx - hist_ct[max(0, len(hist_ct) - 11)], act, np.mean(hist_act[-15:]),
                        5 * (kfx - 37.0) / 2.5 + 5 * (hr5 - hr0e) / (180 - hr0e)]
                alert = PROB(feat) >= thr and M > 130
        if alert:
            if fatigue is not None:
                comply = fatigue[0] * np.exp(-fatigue[1] * u_fa)
                u_fa += int(psi < 5)
            if crng is not None and crng.random() >= comply:
                out["ignored"] += 1; last_brk = i - BREAK      # alert ignored: may fire again after GAP minutes
            elif delay > 0:
                pend = i + delay; last_brk = i + delay; out["breaks"] += 1
            else:
                brk = BREAK; last_brk = i; out["breaks"] += 1
        if on[i]:
            out["onmin"] += 1; out["work"] += int(M > 130 and brk == 0)
            out["strain"] += int(psi >= 7); out["ct385"] += int(x >= 38.5)
        out["ctmax"] = max(out["ctmax"], x)
    return out


def scenario(name, days_idx, unaccl_share, policies, seed=5):
    r = np.random.default_rng(seed)
    profs = sim.make_profiles(40, r)
    for p in profs:  # re-draw acclimatization to the requested share
        p["acclimatized"] = bool(r.random() >= unaccl_share)
        p["sens"] = float(np.clip(r.normal(1.0 if p["acclimatized"] else 1.35, 0.18), 0.6, 1.9))
    res = {k: dict(strain=0, ct385=0, work=0, onmin=0, breaks=0, ctmax=[]) for k in policies}
    for d in days_idx:
        wx = sim.day_weather_real(int(d)); cache = {s: sim.site_wbgt(*wx, s) for s in SITES}
        for p in profs:
            plan = plan_day(r, p)
            noise = dict(ct=r.normal(0, 0.004, n), hr=r.normal(0, sim.PHYS["hr_noise"], n), tsk=r.normal(0, 0.25, n), act=r.normal(0, 0.05, n))
            for k, (pol, thr, ban) in policies.items():
                o = run_day(p, plan, noise, cache, wx, pol, thr, ban)
                for f in ["strain", "ct385", "work", "onmin", "breaks"]: res[k][f] += o[f]
                res[k]["ctmax"].append(o["ctmax"])
    summ = {}
    base = res[list(policies)[0]]
    wd = len(days_idx) * 40
    for k, v in res.items():
        summ[k] = dict(strain_min_per_worker_day=v["strain"] / wd, ct385_min_per_worker_day=v["ct385"] / wd,
                       work_hours_per_worker_day=v["work"] / 60 / wd, breaks_per_worker_day=v["breaks"] / wd,
                       p95_peak_ct=float(np.percentile(v["ctmax"], 95)),
                       strain_reduction_vs_ban_only=1 - v["strain"] / max(1, base["strain"]),
                       work_change_vs_ban_only=v["work"] / max(1, base["work"]) - 1)
    print(name, json.dumps({k: {a: round(b, 3) for a, b in s.items()} for k, s in summ.items()}))
    return summ


if __name__ == "__main__":
    R = sim.real_days(); tmax = R["temperature_2m"].max(1)
    typical = np.linspace(0, 61, 12).round().astype(int)
    hottest = np.argsort(tmax)[-8:]
    BAN = (12, 15); STRICT = (11, 16)
    POL = {"Ban only (MHRSD 12:00-15:00)": ("none", None, BAN),
           "Ban + ISO 7243 work-rest": ("iso", None, BAN),
           "Ban + HeatGuard alerts": ("heatguard", THR, BAN),
           "Stricter ban 11:00-16:00 (hypothetical)": ("none", None, STRICT)}
    out = dict(threshold=THR, break_min=BREAK, scenarios={})
    out["scenarios"]["A_typical_30pct_unaccl"] = scenario("A", typical, 0.30, POL)
    out["scenarios"]["B_hottest_30pct_unaccl"] = scenario("B", hottest, 0.30, POL)
    out["scenarios"]["C_hottest_70pct_unaccl"] = scenario("C", hottest, 0.70, POL)
    out["days"] = dict(typical=typical.tolist(), hottest=sorted(hottest.tolist()))
    json.dump(out, open(f"{OUT}/results_scenarios.json", "w"), indent=1)
