# HeatGuard — IoT–edge heat-strain early warning (code for the MDPI Smart Cities paper)

Author: Moustafa M. Nasralla, Smart Systems Engineering Lab, Prince Sultan University.
Funded by RDIA, grant 13292-psu-2023-PSNU-R-3-1-EF-.

**Live simulators:** heat-strain early warning https://mnasralla3.github.io/heatguard/sim_app/ · LoRaWAN network https://mnasralla3.github.io/heatguard/sim_app/network.html

![HeatGuard architecture](figures_src/architecture.png)

## Data
- `data/riyadh_openmeteo_2025_JulAug.json` — hourly ERA5 weather for Riyadh, 1 Jul–31 Aug 2025, from the Open-Meteo archive API (CC BY 4.0).
- PROSPIE dataset (CC BY-NC 4.0, not redistributed here): download `Prospie dataset_open access V3.xlsx` from
  https://doi.org/10.17028/rd.lboro.26076577.v1 and save it as `data/prospie.xlsx`.

## Run
Python 3.10+. Install the dependencies with `pip install -r requirements.txt`, then run from the repository folder.

**Everything, in order:**
1. `python experiments.py` — city-scale simulation on real weather: early warning at 10/20/30 min with nested worker-wise thresholds, bootstrap CIs and event-level lead times (E1), sparse reporting (E2), reporting policies incl. fair baselines (E3), site-matching errors (E5), footprint, edge timing, bandwidth → `out/results2.json`
2. `python e4.py` — wearable data-loss robustness → `out/results_e4.json`
3. `bash run_all.sh` — every downstream result, figure and both interactive simulators (policy finalisation, figures, network capacity, packet-level network simulations, energy, closed-loop scenarios)

**Independent analyses:**
- `python prospie.py`, `python prospie_extra.py`, `python prospie_fusion.py` — real-data validation on PROSPIE trials
- `python prospie_review.py` — elapsed-time/context ablation, radiant-corrected chamber WBGT, nested thresholds, participant-bootstrap CIs with Holm adjustment, event-level lead times, censoring sensitivity, Kalman error by rectal-temperature band and Bland–Altman → `out/results_prospie_review.json`
- `python perturb.py` — sensitivity of the city-scale results to the simulator's physiology (±25%) → `out/results_perturb.json`
- `python wbgt_compare.py` — Liljegren WBGT vs the earlier simplified method → `out/results_wbgt_compare.json`

All random seeds are fixed (2027); results are reproducible. Main settings: HistGradientBoosting (80 trees, depth 3, learning rate 0.1, random_state 0), scikit-learn 1.9.

## Models and equations
- WBGT: Liljegren et al. (2008) natural wet-bulb and globe model, pure-Python port in `liljegren_py.py`; site types in `sim.SITES`.
- Simulated worker physiology: parameters in `sim.PHYS`; equations in Appendix A of the paper.
- Network: `netsim.py` (single gateway, replayed traffic) and `netsim2.py` (multi-gateway, path-loss and shadowing variants, inter-SF interference, duty-cycle-aware scheduling, tier downlinks with gateway half-duplex, on-body loss and mobility, 1% and 2.5% duty cycle).
- Energy: datasheet-based estimate in `energy.py`.

## Repository contents
- `sim.py` — simulator core (weather, WBGT, worker physiology, Kalman filter, features)
- `liljegren_py.py` — natural wet-bulb, globe and WBGT model
- `out/` — result files used for the tables and figures in the paper
- `sim_app/index.html` — interactive simulator (also hosted at the link above); `sim_app/template.html` is its source before model export
- `figures_src/architecture.html` — source of the architecture figure (open in a browser to render)

## Licence
Code: MIT (see `LICENSE`). Weather data: CC BY 4.0 (Open-Meteo / ERA5). The PROSPIE dataset keeps its own CC BY-NC 4.0 licence.

## Citation
M. M. Nasralla, "HeatGuard: IoT–edge early warning of occupational heat strain for sustainable smart cities," *Smart Cities* (under review), 2027. A versioned release with a DOI will be archived on Zenodo.
