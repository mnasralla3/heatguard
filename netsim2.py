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
  * wrist-worn devices: on-body loss and higher per-packet fading from mobility;
  * downlinks: the edge sends a 1-byte tier update only when a worker's risk tier changes, in RX1 (same SF, 868.0-
    868.6 MHz, gateway duty cycle 1%) or else RX2 (869.525 MHz, 10%, SF12); the gateway is half-duplex, so uplinks
    overlapping its downlink are lost at that gateway (two-pass approximation);
  * the device duty cycle as a parameter (1% in 868.0-868.6 MHz; 2.5% for end devices with adaptive power control in
    870-874.4 MHz under CITC technical specification RI114, Saudi Arabia).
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
             co_sf_db=6.0, dc_aware=False, cal=None, body_db=0.0, fade_w=None, duty=DUTY, downlink=False, rx2_sf=12):
    on, days, a_t, a_tier, a_off = T["on"], T["day"], T["a_t"], T["a_tier"], T["a_off"]
    cal = rng.integers(days.max() + 1) if cal is None else cal; pool = np.flatnonzero(days == cal); pick = rng.choice(pool, N, replace=True)
    NS = max(10, N // 25); ND = N + NS
    r = R * np.sqrt(rng.random(ND)); th = rng.random(ND) * 2 * np.pi
    xy = np.column_stack([r * np.cos(th), r * np.sin(th)])
    G = gateways(n_gw, R)
    d = np.maximum(0.05, np.linalg.norm(xy[:, None, :] - G[None, :, :], axis=2))          # ND x n_gw
    pm = P_TX - hata(d, env) + rng.normal(0, shadow, d.shape)                               # mean received power
    pm[:N] -= body_db                                                                        # on-body loss (wearables)
    best = pm.max(1)
    sf = np.full(ND, 12)
    for s in reversed(SFS): sf[best >= SENS[s] + margin] = s
    # ---- intended reports and transmissions (per device, time-ordered)
    I_t, I_d, I_tier, X_t, X_d = [], [], [], [], []
    for j in range(ND):
        isW = j < N; gap = (AIR_W if isW else AIR_S)[sf[j]] / duty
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
    fsd = np.where(isw, fade if fade_w is None else fade_w, fade)
    OKG = np.zeros((n_gw, st.size), bool)
    for g in range(n_gw):
        prx = pm[dv, g] + rng.normal(0, 1, st.size) * fsd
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
        OKG[g] = aud & dem & sir_ok
    dl = dict(n=0, updates=0, delivered=0, delay=[])
    if downlink and policy.startswith("adaptive"):
        # tier carried by each send = tier of the latest intended report at or before it
        tier_s = np.zeros(st.size, int)
        Ir_t = np.concatenate(I_t[:N]); Ir_d = np.concatenate(I_d[:N]); Ir_tr = np.concatenate(I_tier[:N])
        o = np.lexsort((Ir_t, Ir_d)); Ir_t, Ir_d, Ir_tr = Ir_t[o], Ir_d[o], Ir_tr[o]
        bI = np.searchsorted(Ir_d, np.arange(N + 1))
        for j in range(N):
            sel = np.flatnonzero(dv == j)
            if sel.size == 0 or bI[j] == bI[j + 1]: continue
            k = np.searchsorted(Ir_t[bI[j]:bI[j + 1]], st[sel], side="right") - 1
            tier_s[sel] = Ir_tr[bI[j]:bI[j + 1]][np.clip(k, 0, None)]
        okc = OKG.any(0)
        best_g = np.argmax(np.where(OKG, pm[dv, :].T, -1e9), axis=0)
        nxt1 = np.zeros(n_gw); nxt2 = np.zeros(n_gw); blank = [[] for _ in range(n_gw)]
        sent_tier = {}; pend = {}
        for i in np.argsort(st):
            j = dv[i]
            if j >= N: continue
            if sent_tier.get(j, tier_s[i]) != tier_s[i] and j not in pend: pend[j] = st[i]; dl["updates"] += 1
            sent_tier.setdefault(j, tier_s[i])
            if j in pend and okc[i]:
                g = best_g[i]; t1 = en[i] + 1.0; a1 = toa(14, s_[i])
                t2 = en[i] + 2.0; a2 = toa(14, rx2_sf)
                if t1 >= nxt1[g]: ts, a = t1, a1; nxt1[g] = t1 + a1 / 0.01
                elif t2 >= nxt2[g]: ts, a = t2, a2; nxt2[g] = t2 + a2 / 0.10
                else: continue
                blank[g].append((ts, ts + a)); dl["n"] += 1; dl["delivered"] += 1; dl["delay"].append(ts + a - pend.pop(j))
                sent_tier[j] = tier_s[i]
        for g in range(n_gw):
            if not blank[g]: continue
            B = np.array(blank[g]); B = B[np.argsort(B[:, 0])]
            k = np.searchsorted(B[:, 0], en, side="left") - 1          # last downlink starting before frame end
            hit = (k >= 0) & (B[np.clip(k, 0, None), 1] > st)
            OKG[g] &= ~hit
            dl.setdefault("uplinks_blanked", 0); dl["uplinks_blanked"] += int(hit.sum())
    ok_any = OKG.any(0)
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
    return dict(delivered=delivered, delay=dly, tier=Itier, sf=sf[Id], n_tx=int(isw.sum()), n_rep=int(It.size), dl=dl, n_gw=n_gw)


def latency_tail(dly, rng, backhaul=(0.002, 0.020), push_med=0.5, push_p95=2.0):
    x = dly[~np.isnan(dly)]
    sig = (math.log(push_p95) - math.log(push_med)) / 1.645
    return x + rng.uniform(*backhaul, x.size) + 0.2 + EDGE_S + np.exp(rng.normal(math.log(push_med), sig, x.size))


def run(cfg, T, seed=11, lat=None, days=None):
    """Simulate every real calendar day (one per run) and pool the reports. 95% CIs: bootstrap over the 20 days."""
    days = range(int(T["day"].max()) + 1) if days is None else days
    dl, dv, at, sfa, per_day, DL = [], [], [], [], [], dict(n=0, updates=0, delivered=0, delay=[], uplinks_blanked=0)
    for c in days:
        res = simulate(T=T, rng=np.random.default_rng(seed + 31 * int(c)), cal=int(c), **cfg)
        a = res["tier"] == 1 if cfg["policy"].startswith("adaptive") else np.ones(res["tier"].size, bool)
        dl.append(res["delay"][a]); dv.append(res["delivered"]); at.append(a.sum()); sfa.append(res["sf"][a])
        per_day.append((res["delivered"].mean(), res["delay"][a]))
        for k in ["n", "updates", "delivered", "uplinks_blanked"]: DL[k] += res["dl"].get(k, 0)
        DL["delay"] += res["dl"]["delay"]
    d_raw = np.concatenate(dl); sfv = np.concatenate(sfa); lost = float(np.isnan(d_raw).mean())
    d = latency_tail(d_raw, np.random.default_rng(seed), **(lat or {}))
    sfk = sfv[~np.isnan(d_raw)]
    by_sf = {int(s): dict(n=int((sfk == s).sum()), median_s=float(np.median(d[sfk == s])), p95_s=float(np.percentile(d[sfk == s], 95)),
                          p99_s=float(np.percentile(d[sfk == s], 99))) for s in SFS if (sfk == s).sum() > 20}
    rng = np.random.default_rng(seed + 7); P, Q = [], []
    for _ in range(500):
        pick = rng.integers(len(per_day), size=len(per_day))
        P.append(np.mean([per_day[k][0] for k in pick]))
        x = np.concatenate([per_day[k][1] for k in pick]); x = x[~np.isnan(x)]
        if x.size: Q.append(np.percentile(x, 99))
    out = dict(pdr=float(np.concatenate(dv).mean()), pdr_ci=[float(np.percentile(P, 2.5)), float(np.percentile(P, 97.5))],
               at_risk_n=int(sum(at)), median_s=float(np.median(d)), p95_s=float(np.percentile(d, 95)), p99_s=float(np.percentile(d, 99)),
               p99_air_ci_s=[float(np.percentile(Q, 2.5)), float(np.percentile(Q, 97.5))],
               within_60s=float((d <= 60).mean()), within_2min=float((d <= 120).mean()), within_5min=float((d <= 300).mean()),
               never_delivered=lost, by_sf=by_sf)
    if cfg.get("downlink"):
        hours = 12 * len(list(days)) * cfg.get("n_gw", 1)
        out["downlink"] = dict(per_gw_hour=DL["n"] / hours, tier_updates=DL["updates"], delivered_frac=DL["delivered"] / max(1, DL["updates"]),
                               median_update_delay_s=float(np.median(DL["delay"])) if DL["delay"] else None,
                               p95_update_delay_s=float(np.percentile(DL["delay"], 95)) if DL["delay"] else None,
                               uplinks_blanked=DL["uplinks_blanked"])
    return out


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
            print("dc", name, N, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, f"{time.time() - t0:.0f}s", flush=True)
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
            print("rob", name, pol, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, f"{time.time() - t0:.0f}s", flush=True)
    # 3. gateways for a large district (3000 workers)
    out["gateways"] = {}
    for g in [1, 2, 4]:
        for pol, base in [("adaptive_dc", dict(policy="adaptive", dc_aware=True)), ("1min", dict(policy="1min"))]:
            out["gateways"][f"{g}|{pol}"] = r = run(dict(N=3000, n_gw=g, **base), T)
            print("gw", g, pol, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, f"{time.time() - t0:.0f}s", flush=True)
    # 4. latency sensitivity (1000 workers, DC-aware)
    out["latency"] = {}
    for name, lat in [("baseline", {}), ("cellular backhaul 50-200 ms", dict(backhaul=(0.05, 0.2))),
                      ("push median 2 s (p95 8 s)", dict(push_med=2.0, push_p95=8.0)),
                      ("push median 5 s (p95 20 s)", dict(push_med=5.0, push_p95=20.0))]:
        out["latency"][name] = r = run(dict(N=1000, policy="adaptive", dc_aware=True), T, lat=lat)
        print("lat", name, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    # 5. review extensions (1000 workers, DC-aware adaptive): downlink, body loss/mobility, duty-cycle regime
    out["review"] = {}
    for name, extra in [("baseline", {}), ("tier downlinks (half-duplex, RX1/RX2 duty cycle)", dict(downlink=True)),
                        ("tier downlinks, 2 gateways", dict(downlink=True, n_gw=2)),
                        ("on-body loss 6 dB", dict(body_db=6.0)), ("on-body loss 10 dB + mobility fading 6 dB", dict(body_db=10.0, fade_w=6.0)),
                        ("all of the above (10 dB, 6 dB, downlinks)", dict(body_db=10.0, fade_w=6.0, downlink=True)),
                        ("2.5% duty cycle (870-874.4 MHz, CITC RI114)", dict(duty=0.025))]:
        out["review"][name] = r = run(dict(N=1000, policy="adaptive", dc_aware=True, **extra), T)
        print("rev", name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "by_sf"}, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(os.path.join(OUT, "results_netsim2.json"), "w"), indent=1)
