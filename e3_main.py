"""Makes the threshold-tied adaptive policy (Algorithm 1) the main 'adaptive' entry of results2.json E3, keeps the
earlier fixed theta_lo = 0.08 variant as 'adaptive_fixedlo', and recomputes the worker-bootstrap CI of the recall
difference against fixed 5-min reporting for the main policy (same folds, models and thresholds as experiments.py)."""
import os, json, numpy as np
import experiments as ex

OUT = ex.OUT
path = os.path.join(OUT, "results2.json")
R = json.load(open(path))
E3 = R["E3"]
if "adaptive_fixedlo" not in E3:
    E3["adaptive_fixedlo"] = E3.pop("adaptive")
    E3["adaptive"] = E3.pop("adaptive_tied")
    E3["adaptive_fixedlo_vs_5min_recall_diff_ci"] = E3.pop("adaptive_vs_5min_recall_diff_ci")
# rebuild E3 state exactly as in experiments.main()
profs, days, _ = ex.gen()
n = ex.MINUTES.size; H = 20
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.py")).read()
_ = ex.RNG.random(0)  # RNG position after gen(); E1/E2 do not draw from RNG
block = src[src.index("    aug_per = {k: int(RNG.choice"):src.index("    E3, rows = {}, {}")]
g = dict(vars(ex)); g.update(days=days, n=n, H=H, np=np)
exec("\n".join(l[4:] for l in block.splitlines()), g)
rows = {}
for pol in ["5", "adaptive_tied"]:
    Ys, Ss, Ts, Ds, Gs, rph = g["run"](int(pol) if pol.isdigit() else pol)
    rows[pol] = (Ys, Ss >= Ts, Gs)
    print(pol, "reports/h", round(rph, 2), "recall", round(float((Ss >= Ts)[Ys].mean()), 4), flush=True)
yA, pA, gA = rows["adaptive_tied"]; y5, p5, _ = rows["5"]
rec = lambda y, p: np.where(y, p.astype(float), np.nan)
a, b = rec(yA, pA), rec(y5, p5)
rng = np.random.default_rng(3); w = np.unique(gA); by = {k: np.flatnonzero(gA == k) for k in w}; diffs = []
for _ in range(ex.B):
    idx = np.concatenate([by[k] for k in rng.choice(w, w.size, replace=True)]); diffs.append(np.nanmean(a[idx]) - np.nanmean(b[idx]))
E3["adaptive_vs_5min_recall_diff_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
print("diff CI", E3["adaptive_vs_5min_recall_diff_ci"], "check reports/h", E3["adaptive"]["reports_per_hour"])
json.dump(R, open(path, "w"), indent=1, default=float)
