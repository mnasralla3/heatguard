"""Sensitivity of the city-scale results to the simulator's physiology (review point: results may follow from the
generative model). Each run perturbs one group of sim.PHYS parameters (or all, at random) by a factor, regenerates
the cohort on the same weather, and repeats E1 at H = 20 min for the ISO rule, physiology-only and fused models
(worker-wise CV; each fold's threshold set on the other folds' out-of-fold scores). The Kalman filter keeps its published parameters throughout."""
import os, json, numpy as np
import sim
import experiments as ex

BASE = dict(sim.PHYS)
CASES = [("nominal", {}),
         ("heat gain -25%", dict(ct_heat=0.75)), ("heat gain +25%", dict(ct_heat=1.25)),
         ("time constants -25%", dict(tau_up=0.75, tau_down=0.75)), ("time constants +25%", dict(tau_up=1.25, tau_down=1.25)),
         ("HR-core coupling -25%", dict(hr_ct=0.75)), ("HR-core coupling +25%", dict(hr_ct=1.25)),
         ("HR noise x2", dict(hr_noise=2.0))]
for k in range(2):
    r = np.random.default_rng(100 + k)
    CASES.append((f"all parameters random ±25% (draw {k + 1})", {p: float(r.uniform(0.75, 1.25)) for p in BASE if p != "hr_noise"}))

out = {}
H = 20
for name, fac in CASES:
    sim.PHYS.clear(); sim.PHYS.update({p: BASE[p] * fac.get(p, 1.0) for p in BASE})
    ex.RNG = np.random.default_rng(ex.SEED); ex.CACHE.clear()
    profs, days, _ = ex.gen()
    X, Y, G, D, ISO = ex.build(days, lambda d: np.arange(sim.MINUTES.size), H)
    res = {"prevalence": float(Y.mean())}
    def cv_cross(cols):
        """Plain worker-wise CV scores; each fold's threshold is set on the other folds' out-of-fold scores."""
        sc_ = np.zeros(Y.size)
        for tr, te in ex.GroupKFold(5).split(X, Y, G): sc_[te] = ex.model().fit(X[tr][:, cols], Y[tr]).predict_proba(X[te][:, cols])[:, 1]
        return ex.rule_nested(sc_, Y, G)
    for k, sc in [("ISO 7243 rule", ex.rule_nested(ISO, Y, G)), ("Physiology-only ML", cv_cross(sim.PHY_IDX)),
                  ("HeatGuard (fused)", cv_cross(list(range(len(sim.FEAT_NAMES)))))]:
        m = ex.metrics(*sc, Y, D); res[k] = {a: m[a] for a in ["AUROC", "AUPRC", "precision", "false_alarm_episodes_per_hour"]}
    out[name] = res
    print(name, round(res["prevalence"], 3), {k: (round(v["AUROC"], 3), round(v["false_alarm_episodes_per_hour"], 3)) for k, v in res.items() if isinstance(v, dict)}, flush=True)
    json.dump(out, open(os.path.join(sim.OUT, "results_perturb.json"), "w"), indent=1)
sim.PHYS.clear(); sim.PHYS.update(BASE)
