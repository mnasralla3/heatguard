"""Extended packet-level LoRaWAN simulation: robustness of the network results and the duty-cycle-aware
reporting method (DC-aware adaptive reporting).

Extensions over netsim.py:
  * several gateways with macro-diversity (a frame is delivered if any gateway decodes it);
  * alternative path-loss conditions (Hata suburban, dense urban +6 dB, shadowing 4-10 dB);
  * imperfect spreading-factor orthogonality with the SIR threshold matrix of Croce et al. (2018);
  * only frames above a gateway's sensitivity occupy its demodulators;
  * latency sensitivity (cellular backhaul, slower push alerts);
  * DC-aware adaptive reporting: a report that falls in the device's duty-cycle silent period is not skipped
    but sent at the earliest allowed instant, carrying the newest reading (older pending readings are coalesced).
Traffic is replayed from the same traces as netsim.py (out/netsim_traces.npz)."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import json, math, time, numpy as np
from netsim import toa, SENS, P_TX, CHANNELS, DEMODS, DUTY, MAC, PAY_W, PAY_S, H_GW, H_DEV, F_MHZ

OUT = os.path.join(ROOT, "out")
SFS = [7, 8, 9, 10, 11, 12]
# Croce et al. (2018) SIR thresholds (dB): rows desired SF7..12, columns interferer SF7..12
CROCE = np.array([[1, -8, -9, -9, -9, -9], [-11, 1, -11, -12, -13, -13], [-15, -13, 1, -13, -14, -15],
                  [-19, -18, -17, 1, -17, -18], [-22, -22, -21, -20, 1, -20], [-25, -25, -25, -24, -23, 1]], float)
AIR_W = {s: toa(PAY_W + MAC, s) for s in SFS}; AIR_S = {s: toa(PAY_S + MAC, s) for s in SFS}
EDGE_S = json.load(open(os.path.join(OUT, "results2.json")))["footprint"]["single_ms"] / 1000


def hata(d_km, env="urban"):
    lf = math.log10(F_MHZ); a = (1.1 * lf - 0.7) * H_DEV - (1.56 * lf - 0.8)
    L = 69.55 + 26.16 * lf - 13.82 * math.log10(H_GW) - a + (44.9 - 6.55 * math.log10(H_GW)) * np.log10(d_km)
    if env == "suburban": L = L - 2 * (math.log10(F_MHZ / 28)) ** 2 - 5.4
    if env == "dense": L = L + 6.0
    return L


def gateways(k, R):
    if k == 1: return np.array([[0.0, 0.0]])
    if k == 2: return np.array([[-R / 2, 0], [R / 2, 0]])
    if k == 4: return np.array([[-R / 2, -R / 2], [R / 2, -R / 2], [-R / 2, R / 2], [R / 2, R / 2]])
    raise ValueError


def simulate(N, policy, T, rng, R=2.0, n_gw=1, env="urban", shadow=6.0, fade=3.0, margin=10.0, inter_sf=False,
             co_sf_db=6.0, dc_aware=False, cal=None):
    on, days, a_t, a_tier, a_off = T["on"], T["day"], T["a_t"], T["a_tier"], T["a_off"]
    cal = rng.integers(days.max() + 1) if cal is None else cal; pool = np.flatnonzero(days == cal); pick = rng.choice(pool, N, replace=True)
    NS = max(10, N // 25); ND = N + NS
    r = R * np.sqrt(rng.random(ND)); th = rng.random(ND) * 2 * np.pi
    xy = np.column_stack([r * np.cos(th), r * np.sin(th)])
    G = gateways(n_gw, R)
    d = np.maximum(0.05, np.linalg.norm(xy[:, None, :] - G[None, :, :], axis=2))          # ND x n_gw
    pm = P_TX - hata(d, env) + rng.normal(0, shadow, d.shape)                               # mean received power
    best = pm.max(1)
    sf = np.full(ND, 12)
    for s in reversed(SFS): sf[best >= SENS[s] + margin] = s
    # ---- intended reports and transmissions (per device, time-ordered)
    I_t, I_d, I_tier, X_t, X_d = [], [], [], [], []
    for j in range(ND):
        isW = j < N; gap = (AIR_W if isW else AIR_S)[sf[j]] / DUTY
        if not isW: m = np.arange(720); tr = np.zeros(720, int)
        elif policy.startswith("adaptive"):
            k = pick[j]; m = a_t[a_off[k]:a_off[k + 1]]; tr = a_tier[a_off[k]:a_off[k + 1]]
        else:
            per = 1 if policy == "1min" else 5; ph = rng.integers(per); k = pick[j]
            m = np.flatnonzero(on[k] & ((np.arange(720) - ph) % per == 0)); tr = np.full(m.size, per)
        t = m * 60.0 + rng.random() * 60.0
        I_t.append(t); I_d.append(np.full(t.size, j)); I_tier.append(tr)
        sends, last, pending = [], -1e18, None
        for x in t:
            if pending is not None and pending <= x:            # the deferred frame goes out before this report
                sends.append(pending); last = pending; pending = None
            if x >= last + gap: sends.append(x); last = x
            elif dc_aware: pending = last + gap                 # coalesce: one pending frame with the newest reading
        if pending is not None: sends.append(pending)
        X_t.append(np.array(sends)); X_d.append(np.full(len(sends), j))
    It, Id, Itier = np.concatenate(I_t), np.concatenate(I_d), np.concatenate(I_tier)
    st, dv = np.concatenate(X_t), np.concatenate(X_d)
    keep = st < 12 * 3600; st, dv = st[keep], dv[keep]
    s_ = sf[dv]; isw = dv < N
    air = np.where(isw, np.vectorize(AIR_W.get)(s_), np.vectorize(AIR_S.get)(s_)); en = st + air
    ch = rng.integers(CHANNELS, size=st.size)
    ok_any = np.zeros(st.size, bool)
    sens = np.vectorize(SENS.get)(s_)
    for g in range(n_gw):
        prx = pm[dv, g] + rng.normal(0, fade, st.size)
        aud = prx >= sens
        # demodulators: only audible frames lock a demodulator
        A = np.flatnonzero(aud); o = A[np.argsort(st[A])]; so = st[o]; eo = np.sort(en[A])
        busy = np.arange(o.size) - np.searchsorted(eo, so, side="right")
        dem = np.zeros(st.size, bool); dem[o] = busy < DEMODS
        # interference on the same channel, per interfering SF
        p = 10 ** (prx / 10); I = np.zeros((st.size, 6))
        order = np.lexsort((st, ch)); cs, ss, es = ch[order], st[order], en[order]
        for off in range(1, 100000):
            if off >= ss.size: break
            ov = (cs[off:] == cs[:-off]) & (ss[off:] < es[:-off])
            if not ov.any(): break
            a_i, b_i = order[:-off][ov], order[off:][ov]
            if not inter_sf:
                same = s_[a_i] == s_[b_i]; a_i, b_i = a_i[same], b_i[same]
            np.add.at(I, (a_i, s_[b_i] - 7), p[b_i]); np.add.at(I, (b_i, s_[a_i] - 7), p[a_i])
        thr = CROCE[s_ - 7].copy()
        thr[np.arange(st.size), s_ - 7] = co_sf_db
        with np.errstate(divide="ignore"):
            sir = 10 * np.log10(p[:, None] / np.where(I > 0, I, np.nan))
        sir_ok = np.all(np.isnan(sir) | (sir >= thr), axis=1)
        ok_any |= aud & dem & sir_ok
    # ---- per-report delivery and alert delay (a report is covered by the first delivered frame at or after it)
    W = Id < N
    It, Id, Itier = It[W], Id[W], Itier[W]
    S_ok = np.flatnonzero(ok_any & isw)
    order = np.lexsort((st[S_ok], dv[S_ok])); S_ok = S_ok[order]
    dly = np.full(It.size, np.nan); delivered = np.zeros(It.size, bool)
    starts = np.searchsorted(dv[S_ok], np.arange(N)); ends = np.searchsorted(dv[S_ok], np.arange(N), side="right")
    oI = np.lexsort((It, Id)); It, Id, Itier = It[oI], Id[oI], Itier[oI]
    bounds = np.searchsorted(Id, np.arange(N + 1))
    for j in range(N):
        a, b = bounds[j], bounds[j + 1]
        if a == b: continue
        sj = S_ok[starts[j]:ends[j]]
        if sj.size == 0: continue
        k = np.searchsorted(st[sj], It[a:b] - 1e-9)
        good = k < sj.size
        idx = sj[np.minimum(k, sj.size - 1)]
        dly[a:b] = np.where(good, st[idx] - It[a:b] + air[idx], np.nan)
        # "delivered" = a frame sent for this report (at its time, or deferred) got through before the next report
        nxt = np.append(It[a + 1:b], np.inf)
        delivered[a:b] = good & (st[idx] < nxt)
    return dict(delivered=delivered, delay=dly, tier=Itier, sf=sf[Id], n_tx=int(isw.sum()), n_rep=int(It.size))


def latency_tail(dly, rng, backhaul=(0.002, 0.020), push_med=0.5, push_p95=2.0):
    x = dly[~np.isnan(dly)]
    sig = (math.log(push_p95) - math.log(push_med)) / 1.645
    return x + rng.uniform(*backhaul, x.size) + 0.2 + EDGE_S + np.exp(rng.normal(math.log(push_med), sig, x.size))


def run(cfg, T, seed=11, lat=None, days=None):
    """Simulate every real calendar day (one per run) and pool the reports."""
    days = range(int(T["day"].max()) + 1) if days is None else days
    dl, dv, at = [], [], []
    for c in days:
        res = simulate(T=T, rng=np.random.default_rng(seed + 31 * int(c)), cal=int(c), **cfg)
        a = res["tier"] == 1 if cfg["policy"].startswith("adaptive") else np.ones(res["tier"].size, bool)
        dl.append(res["delay"][a]); dv.append(res["delivered"]); at.append(a.sum())
    d = np.concatenate(dl); lost = float(np.isnan(d).mean())
    d = latency_tail(d, np.random.default_rng(seed), **(lat or {}))
    return dict(pdr=float(np.concatenate(dv).mean()), at_risk_n=int(sum(at)), median_s=float(np.median(d)),
                p95_s=float(np.percentile(d, 95)), p99_s=float(np.percentile(d, 99)), within_60s=float((d <= 60).mean()),
                within_2min=float((d <= 120).mean()), within_5min=float((d <= 300).mean()), never_delivered=lost)


if __name__ == "__main__":
    T = dict(np.load(os.path.join(OUT, "netsim_traces.npz")))
    out = {}
    t0 = time.time()
    # 1. DC-aware adaptive reporting vs the original rule
    out["dc_aware"] = {}
    for N in [500, 1000, 2000, 3000]:
        for name, cfg in [("adaptive", dict(policy="adaptive")), ("adaptive_dc", dict(policy="adaptive", dc_aware=True)),
                          ("5min", dict(policy="5min")), ("1min", dict(policy="1min"))]:
            if name == "1min" and N > 2000: continue
            out["dc_aware"][f"{name}_{N}"] = r = run(dict(N=N, **cfg), T)
            print("dc", name, N, {k: round(v, 3) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
    # 2. robustness at 1000 workers (both adaptive rules)
    out["robust"] = {}
    cases = [("baseline", {}), ("inter-SF interference (Croce)", dict(inter_sf=True)),
             ("Croce matrix incl. 1 dB co-SF", dict(inter_sf=True, co_sf_db=1.0)),
             ("Hata suburban", dict(env="suburban")), ("Dense urban (+6 dB)", dict(env="dense")),
             ("Shadowing 4 dB", dict(shadow=4.0)), ("Shadowing 10 dB", dict(shadow=10.0)),
             ("Margin 5 dB", dict(margin=5.0)), ("2 gateways", dict(n_gw=2)), ("4 gateways", dict(n_gw=4)),
             ("Cell radius 3 km", dict(R=3.0))]
    for name, extra in cases:
        for pol, base in [("adaptive", dict(policy="adaptive")), ("adaptive_dc", dict(policy="adaptive", dc_aware=True))]:
            out["robust"][f"{name}|{pol}"] = r = run(dict(N=1000, **base, **extra), T)
            print("rob", name, pol, {k: round(v, 3) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
    # 3. gateways for a large district (3000 workers)
    out["gateways"] = {}
    for g in [1, 2, 4]:
        for pol, base in [("adaptive_dc", dict(policy="adaptive", dc_aware=True)), ("1min", dict(policy="1min"))]:
            out["gateways"][f"{g}|{pol}"] = r = run(dict(N=3000, n_gw=g, **base), T)
            print("gw", g, pol, {k: round(v, 3) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
    # 4. latency sensitivity (1000 workers, DC-aware)
    out["latency"] = {}
    for name, lat in [("baseline", {}), ("cellular backhaul 50-200 ms", dict(backhaul=(0.05, 0.2))),
                      ("push median 2 s (p95 8 s)", dict(push_med=2.0, push_p95=8.0)),
                      ("push median 5 s (p95 20 s)", dict(push_med=5.0, push_p95=20.0))]:
        out["latency"][name] = r = run(dict(N=1000, policy="adaptive", dc_aware=True), T, lat=lat)
        print("lat", name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    json.dump(out, open(os.path.join(OUT, "results_netsim2.json"), "w"), indent=1)
