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
Python 3.10+. Install the dependencies with `pip install -r requirements.txt`, then run from the repository folder:
1. `python experiments.py` — city-scale simulation on real weather (E1 horizons, E2 sparse reporting, E3 adaptive policy, footprint, bandwidth) → `out/results2.json`
2. `python e4.py` — wearable data-loss robustness → `out/results_e4.json`
3. `python prospie.py` — real-data validation: Kalman core temperature and early warning on PROSPIE trials → `out/results_prospie.json`
4. `python figures.py && python figures2.py && python fig_system.py` — all figures
5. `python prospie_extra.py` — bootstrap CIs and 40 °C transfer test → `out/results_prospie_extra.json`
6. `python network_capacity.py` — LoRaWAN airtime and gateway capacity → `out/results_network.json`
7. `python scenarios.py && python scen_sweep.py` — closed-loop city scenarios under the MHRSD midday ban → `out/results_scenarios.json`, `out/results_sweep.json`
8. `python fig_network.py && python fig_scen.py` — network model and scenario figures
9. `python netsim.py && python fig_netsim.py` — packet-level LoRaWAN simulation with replayed traffic traces (delivery ratio, loss causes, alert-delivery delay) → `out/results_netsim.json`
10. `python export_netsim_app.py` — rebuilds the interactive network simulator `sim_app/network.html` from the traffic traces
11. `python export_app.py` — exports the trained model and weather into `sim_app/index.html` (interactive simulator; open in a browser)

All random seeds are fixed (2027); results are reproducible.

### Additional analyses (robustness and new method)
- `python prospie_fusion.py` — where fusion helps on the real trials: gain by horizon (10/20/30 min), early exposure, false alarms at 90% recall, participant-level bootstrap CIs → `out/results_fusion.json`
- `python netsim2.py` — extended network simulation over all 20 real days: duty-cycle-aware reporting, 1/2/4 gateways, path-loss and shadowing variants, inter-SF interference (Croce et al. 2018 SIR matrix), latency sensitivity → `out/results_netsim2.json`
- `python scen_compliance.py` — closed-loop scenarios with partial compliance (50–100%) and delayed breaks (5–10 min) → `out/results_compliance.json`

## Repository contents
- `sim.py` — simulator core (weather, WBGT, worker physiology, Kalman filter, features)
- `out/` — result files used for the tables and figures in the paper
- `sim_app/index.html` — interactive simulator (also hosted at the link above); `sim_app/template.html` is its source before model export
- `figures_src/architecture.html` — source of the architecture figure (open in a browser to render)

## Licence
Code: MIT (see `LICENSE`). Weather data: CC BY 4.0 (Open-Meteo / ERA5). The PROSPIE dataset keeps its own CC BY-NC 4.0 licence.

## Citation
M. M. Nasralla, "HeatGuard: IoT–edge early warning of occupational heat strain for sustainable smart cities," *Smart Cities* (under review), 2027.
