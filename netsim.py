"""Packet-level LoRaWAN simulation for HeatGuard.

Step 1 replays the transmission decisions of the simulated workers (Section 5): fixed 1-min, fixed 5-min and
risk-adaptive reporting, with the risk tier of each adaptive report.
Step 2 places the workers in a gateway cell and simulates every uplink: Okumura-Hata urban path loss with
log-normal shadowing, per-packet fading, spreading-factor allocation with a 10 dB link margin, 8 uplink channels,
1% duty cycle per device, an 8-path gateway demodulator, and same-SF collisions with a 6 dB capture threshold
(different SFs treated as orthogonal).
Step 3 computes the end-to-end alert-delivery delay: waiting for the next delivered report after a loss or
duty-cycle deferral, plus airtime, backhaul, network-server de-duplication, edge inference and the push alert.
"""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import json, math, time, numpy as np
import sim
import experiments as ex
from sklearn.model_selection import GroupKFold

OUT = os.path.join(ROOT, "out")
TRACE = os.path.join(OUT, "netsim_traces.npz")

# ---------------------------------------------------------------- radio parameters
F_MHZ, H_GW, H_DEV = 868.0, 30.0, 1.5        # carrier, gateway and device antenna heights (m)
P_TX = 14.0                                   # dBm, EU868 maximum EIRP class
SHADOW_SD, FADE_SD = 6.0, 3.0                 # dB: static shadowing per device, per-packet fading
MARGIN = 10.0                                 # dB link margin used for SF allocation (ADR-style)
SENS = {7: -123.0, 8: -126.0, 9: -129.0, 10: -132.0, 11: -134.5, 12: -137.0}  # SX1276, 125 kHz
CAPTURE_DB, CHANNELS, DEMODS, DUTY = 6.0, 8, 8, 0.01
CELL_R = 2.0                                  # km, radius of the area served by one gateway
MAC = 13
PAY_W, PAY_S = 7, 12                          # wearable and street-node payloads (bytes)
# ---------------------------------------------------------------- latency components (s)
BACKHAUL = (0.002, 0.020)                     # gateway -> network server -> edge, uniform
DEDUP = 0.200                                 # network-server de-duplication window
PUSH_MED, PUSH_P95 = 0.5, 2.0                 # push alert to phone over 5G (log-normal)
H_MIN = 20                                    # warning horizon (min)


def toa(pl, sf, bw=125e3, cr=1, npre=8, ih=0, crc=1):
    de = 1 if (sf >= 11 and bw == 125e3) else 0
    ts = (2 ** sf) / bw
    n = 8 + max(math.ceil((8 * pl - 4 * sf + 28 + 16 * crc - 20 * ih) / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (npre + 4.25) * ts + n * ts


def hata_urban(d_km):
    lf = math.log10(F_MHZ)
    a = (1.1 * lf - 0.7) * H_DEV - (1.56 * lf - 0.8)
    return 69.55 + 26.16 * lf - 13.82 * math.log10(H_GW) - a + (44.9 - 6.55 * math.log10(H_GW)) * np.log10(d_km)


# ================================================================ step 1: traffic traces
def adaptive_trace(d, clf, hi=0.30, lo=0.08, p_hi=1, p_mid=3, p_lo=10, delta=12.0):
    """Same decision rule as experiments.py (E3); returns send minutes and the period in force after each send."""
    n = d["hr_meas"].size
    idx = np.zeros(n, int); last = 0; hr_hold = d["hr_meas"][0]; period = p_lo
    sends, tiers = [], []
    for i in range(n):
        send = (i == 0) or (i - last >= period) or (abs(d["hr_meas"][i] - hr_hold) >= delta)
        if send:
            last = i; hr_hold = d["hr_meas"][i]; idx[i] = i
            tmp = idx.copy(); tmp[i:] = i
            Fi, _, _ = sim.features(ex.resample(d, tmp), 1)
            p = clf.predict_proba(Fi[i:i + 1])[0, 1]
            period = p_hi if p >= hi else (p_mid if p >= lo else p_lo)
            if d["on"][i]:
                sends.append(i); tiers.append(period)
        idx[i] = last
    return np.array(sends, int), np.array(tiers, int)


def build_traces():
    t0 = time.time()
    profs, days, _ = ex.gen()
    n = days[0]["hr_meas"].size
    aug_per = {k: int(ex.RNG.choice([1, 3, 10])) for k in range(len(days))}
    Xa, Ya, Ga = [], [], []
    for k, d in enumerate(days):
        F, _, _ = sim.features(ex.resample(d, ex.fixed_idx(n, aug_per[k])), 1)
        m = d["on"].copy(); m[-max(ex.HZ):] = False
        Xa.append(F[m]); Ya.append(ex.label_h(d, 20)[m]); Ga.append(np.full(m.sum(), d["wid"]))
    Xa = np.vstack(Xa); Ya = np.concatenate(Ya); Ga = np.concatenate(Ga)
    models, wf = [], {}
    for fi, (tr, te) in enumerate(GroupKFold(5).split(Xa, Ya, Ga)):
        models.append(ex.model().fit(Xa[tr], Ya[tr]))
        for w in np.unique(Ga[te]): wf[int(w)] = fi
    rec = {"day": [], "on": [], "a_t": [], "a_tier": [], "a_off": []}
    at, atier, off = [], [], [0]
    # tiers tied to the alert threshold (theta_lo = fold threshold from experiments.py, same folds)
    fold_thr = json.load(open(os.path.join(OUT, "results2.json")))["E3"]["fold_thresholds"]
    for d in days:
        s, tr = adaptive_trace(d, models[wf[d["wid"]]], lo=fold_thr[wf[d["wid"]]])
        at.append(s); atier.append(tr); off.append(off[-1] + s.size)
        rec["day"].append(d["day"]); rec["on"].append(d["on"])
    np.savez_compressed(TRACE, day=np.array(rec["day"]), on=np.array(rec["on"]), a_t=np.concatenate(at),
                        a_tier=np.concatenate(atier), a_off=np.array(off))
    print(f"traces built in {time.time() - t0:.0f} s")


# ================================================================ step 2: packet-level channel simulation
def simulate(n_workers, policy, T, rng, n_street=None):
    """Simulate one working day (06:00-18:00) for n_workers wearables of one gateway cell.
    Returns per-packet arrays for wearable packets."""
    on, days, a_t, a_tier, a_off = T["on"], T["day"], T["a_t"], T["a_tier"], T["a_off"]
    cal = rng.integers(days.max() + 1)                       # one real calendar day for the whole cell
    pool = np.flatnonzero(days == cal)
    pick = rng.choice(pool, n_workers, replace=True)
    if n_street is None: n_street = max(10, n_workers // 25)
    # device placement and SF allocation (uniform in a disc)
    nd = n_workers + n_street
    r = CELL_R * np.sqrt(rng.random(nd)); r = np.maximum(r, 0.05)
    shadow = rng.normal(0, SHADOW_SD, nd)
    prx_mean = P_TX - hata_urban(r) + shadow
    sf = np.full(nd, 0)
    for s in sorted(SENS):
        sf[(sf == 0) & (prx_mean >= SENS[s] + MARGIN)] = s
    sf[sf == 0] = 12                                         # beyond margin at SF12: still try SF12
    # schedule (seconds from 06:00); a minute index m means the report is made during that minute
    starts, dev, tier, intended = [], [], [], []
    for j, k in enumerate(pick):
        jitter = rng.random() * 60.0                         # device clock phase within the minute
        if policy == "adaptive":
            m = a_t[a_off[k]:a_off[k + 1]]; tr = a_tier[a_off[k]:a_off[k + 1]]
        else:
            per = 1 if policy == "1min" else 5
            ph = rng.integers(per)
            m = np.flatnonzero(on[k] & ((np.arange(on[k].size) - ph) % per == 0)); tr = np.full(m.size, per)
        t = m * 60.0 + jitter
        starts.append(t); dev.append(np.full(t.size, j)); tier.append(tr); intended.append(t)
    for j in range(n_workers, nd):                           # street nodes every minute, all day
        t = np.arange(720) * 60.0 + rng.random() * 60.0
        starts.append(t); dev.append(np.full(t.size, j)); tier.append(np.zeros(t.size, int)); intended.append(t)
    st = np.concatenate(starts); dv = np.concatenate(dev); tr = np.concatenate(tier); it = st.copy()
    is_w = dv < n_workers
    # 1% duty cycle: after a frame of airtime a the device stays silent for 99a; a report that falls in the
    # silent period is not sent (the next frame carries the newer reading)
    tx = np.ones(st.size, bool)
    o = np.lexsort((st, dv))
    gap_dev = np.array([toa((PAY_W if j < n_workers else PAY_S) + MAC, int(sf[j])) / DUTY for j in range(nd)])
    sd, dd = st[o], dv[o]
    viol = np.flatnonzero((dd[1:] == dd[:-1]) & (np.diff(sd) < gap_dev[dd[1:]]))
    if viol.size:
        for j in np.unique(dd[viol + 1]):
            ii = o[dd == j]; last = -1e18
            for i in ii:
                if st[i] < last + gap_dev[j]: tx[i] = False
                else: last = st[i]
    psf_all = sf[dv]
    X = np.flatnonzero(tx)                                   # frames actually transmitted
    s_, d_, w_ = st[X], dv[X], is_w[X]; psf = psf_all[X]
    air_tab_w = {s: toa(PAY_W + MAC, s) for s in SENS}; air_tab_s = {s: toa(PAY_S + MAC, s) for s in SENS}
    air = np.where(w_, np.vectorize(air_tab_w.get)(psf), np.vectorize(air_tab_s.get)(psf))
    en = s_ + air
    ch = rng.integers(CHANNELS, size=s_.size)
    prx = prx_mean[d_] + rng.normal(0, FADE_SD, s_.size)
    ok = prx >= np.vectorize(SENS.get)(psf)                  # above sensitivity
    # gateway demodulators: a frame is lost if 8 others are already being received when it starts
    o = np.argsort(s_); so, eo = s_[o], np.sort(en)
    busy = np.arange(s_.size) - np.searchsorted(eo, so, side="right")
    demod_ok = np.empty(s_.size, bool); demod_ok[o] = busy < DEMODS
    # same-SF, same-channel interference with capture
    interf = np.zeros(s_.size)
    p_lin = 10 ** (prx / 10)
    key = psf * 100 + ch
    order = np.lexsort((s_, key)); ks, ss, es = key[order], s_[order], en[order]
    for off in range(1, 10000):
        if off >= ss.size: break
        ov = (ks[off:] == ks[:-off]) & (ss[off:] < es[:-off])  # later frame starts before earlier ends
        if not ov.any(): break
        a_i, b_i = order[:-off][ov], order[off:][ov]
        np.add.at(interf, a_i, p_lin[b_i]); np.add.at(interf, b_i, p_lin[a_i])
    sir_ok = (interf == 0) | (10 * np.log10(p_lin / np.maximum(interf, 1e-30)) >= CAPTURE_DB)
    # map back to all intended reports
    n_all = st.size
    succ = np.zeros(n_all, bool); succ[X] = ok & demod_ok & sir_ok
    cov = np.ones(n_all, bool); cov[X] = ok
    dem = np.ones(n_all, bool); dem[X] = demod_ok
    sir = np.ones(n_all, bool); sir[X] = sir_ok
    airf = np.zeros(n_all); airf[X] = air
    w = is_w
    return dict(succ=succ[w], st=st[w], it=it[w], dev=dv[w], tier=tr[w], sf=psf_all[w], air=airf[w],
                suppressed=~tx[w], covered=cov[w], demod=dem[w], sir=sir[w])


def alert_delay(res, rng, only_tier=None):
    """Network-added delay for each report: time from when the report was meant to be sent until a report of
    the same device is delivered (later frames carry the newer reading), plus airtime, backhaul, de-dup,
    edge inference and push."""
    st, it, dv, sc, air, tr = res["st"], res["it"], res["dev"], res["succ"], res["air"], res["tier"]
    o = np.lexsort((st, dv)); st, it, dv, sc, air, tr = st[o], it[o], dv[o], sc[o], air[o], tr[o]
    # index of next successful frame of the same device (at or after i)
    nxt = np.full(st.size, -1)
    last = -1
    for i in range(st.size - 1, -1, -1):
        if i + 1 < st.size and dv[i + 1] != dv[i]: last = -1
        if sc[i]: last = i
        nxt[i] = last
    sel = (nxt >= 0) & (np.arange(st.size) >= 0)
    if only_tier is not None: sel &= np.isin(tr, only_tier)
    j = nxt[sel]
    sigma = (math.log(PUSH_P95) - math.log(PUSH_MED)) / 1.645
    fixed = rng.uniform(*BACKHAUL, j.size) + DEDUP + EDGE_S + np.exp(rng.normal(math.log(PUSH_MED), sigma, j.size))
    d = (st[j] - it[sel]) + air[j] + fixed
    return d


EDGE_S = json.load(open(os.path.join(OUT, "results2.json")))["footprint"]["single_ms"] / 1000


def main():
    if not os.path.exists(TRACE): build_traces()
    T = dict(np.load(TRACE))
    rng = np.random.default_rng(2027)
    on_min = T["on"].sum()
    rph = {"adaptive": T["a_t"].size / (on_min / 60)}
    print("adaptive reports per worker-hour from traces:", round(rph["adaptive"], 2))
    out = dict(params=dict(f_MHz=F_MHZ, h_gw=H_GW, p_tx=P_TX, shadow_sd=SHADOW_SD, fade_sd=FADE_SD, margin=MARGIN,
                           cell_km=CELL_R, capture_db=CAPTURE_DB, channels=CHANNELS, demods=DEMODS, duty=DUTY,
                           dedup_s=DEDUP, push_med_s=PUSH_MED, push_p95_s=PUSH_P95, edge_ms=EDGE_S * 1000),
               reports_per_hour_adaptive=rph["adaptive"],
               range_km={s: float(10 ** ((P_TX - SENS[s] - MARGIN - hata_urban(1.0)) / (44.9 - 6.55 * math.log10(H_GW)))) for s in SENS},
               toa_ms={s: toa(PAY_W + MAC, s) * 1e3 for s in SENS})
    NS = [250, 500, 1000, 2000, 3000, 5000]
    REPS = 3
    pdr = {p: {} for p in ["1min", "5min", "adaptive"]}
    keep = {}
    for p in pdr:
        for N in NS:
            vals, defer, sfmix, cov, dem, sir = [], [], [], [], [], []
            for rep in range(REPS):
                res = simulate(N, p, T, rng)
                vals.append(res["succ"].mean()); defer.append(res["suppressed"].mean())
                # exclusive attribution of each undelivered report: duty cycle, then sensitivity, demodulators, collision
                sup = res["suppressed"]; c1 = ~sup & ~res["covered"]; c2 = ~sup & res["covered"] & ~res["demod"]
                c3 = ~sup & res["covered"] & res["demod"] & ~res["sir"]
                cov.append(c1.mean()); dem.append(c2.mean()); sir.append(c3.mean())
                if rep == 0 and N == 1000: keep[p] = res
            pdr[p][N] = dict(pdr=float(np.mean(vals)), pdr_sd=float(np.std(vals)), suppressed_duty=float(np.mean(defer)),
                             loss_coverage=float(np.mean(cov)), loss_demod=float(np.mean(dem)), loss_collision=float(np.mean(sir)))
            print(p, N, {k: round(v, 4) for k, v in pdr[p][N].items()})
    out["pdr"] = pdr
    # PDR by SF at N=1000
    out["pdr_by_sf"] = {p: {int(s): float(keep[p]["succ"][keep[p]["sf"] == s].mean()) for s in SENS if (keep[p]["sf"] == s).any()} for p in keep}
    out["sf_share"] = {int(s): float((keep["adaptive"]["sf"] == s).mean()) for s in SENS}
    # alert-delivery delay at N=1000 (at-risk reports: adaptive tier 1 min; all reports for fixed policies)
    lat = {}
    cdf = {}
    for p, tiers in [("1min", None), ("5min", None), ("adaptive", [1])]:
        d = alert_delay(keep[p], rng, tiers)
        lat[p] = dict(n=int(d.size), median_s=float(np.median(d)), p95_s=float(np.percentile(d, 95)),
                      p99_s=float(np.percentile(d, 99)), within_60s=float((d <= 60).mean()),
                      within_5min=float((d <= 300).mean()), share_of_horizon_p99=float(np.percentile(d, 99) / (H_MIN * 60)))
        xs = np.logspace(-1, 3.5, 200); cdf[p] = dict(x=xs.tolist(), y=[float((d <= x).mean()) for x in xs])
        print("delay", p, {k: round(v, 3) for k, v in lat[p].items()})
    out["delay_N1000"] = lat
    # latency budget for one delivered at-risk report (no loss), by SF
    sigma = (math.log(PUSH_P95) - math.log(PUSH_MED)) / 1.645
    out["budget"] = dict(airtime_sf7_ms=toa(PAY_W + MAC, 7) * 1e3, airtime_sf12_ms=toa(PAY_W + MAC, 12) * 1e3,
                         backhaul_ms=[BACKHAUL[0] * 1e3, BACKHAUL[1] * 1e3], dedup_ms=DEDUP * 1e3, edge_ms=EDGE_S * 1e3,
                         push_median_ms=PUSH_MED * 1e3, push_p95_ms=PUSH_P95 * 1e3)
    json.dump(out, open(os.path.join(OUT, "results_netsim.json"), "w"), indent=1)
    json.dump(cdf, open(os.path.join(OUT, "netsim_cdf.json"), "w"))


if __name__ == "__main__":
    main()
