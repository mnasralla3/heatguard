import os
ROOT = os.path.dirname(os.path.abspath(__file__))
"""Trade-off sweep on typical days: high-strain minutes vs productive work-hours for HeatGuard alert thresholds,
the ISO 7243 work-rest rule, ban only and a stricter ban."""
import json, numpy as np
src = open(os.path.join(ROOT, "scenarios.py")).read()
exec(src.split('if __name__ == "__main__":')[0])
R = sim.real_days(); typical = np.linspace(0, 61, 12).round().astype(int)
BAN = (12, 15)
POL = {"ban": ("none", None, BAN), "iso": ("iso", None, BAN), "strict": ("none", None, (11, 16))}
for t in sorted({round(THR, 3), 0.08, 0.15, 0.25, 0.4}): POL[f"hg_{t}"] = ("heatguard", t, BAN)
res = scenario("sweep", typical, 0.30, POL)
json.dump(res, open(f"{OUT}/results_sweep.json", "w"), indent=1)
