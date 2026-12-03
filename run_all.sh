#!/bin/bash
# Reproduces every result and figure after experiments.py (results2.json) and e4.py have run;
# the PROSPIE analyses (prospie.py, prospie_extra.py, prospie_review.py) and perturb.py are independent.
# Usage: bash run_all.sh   (from the repository root; PROSPIE file in data/prospie.xlsx)
set -e
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
step() { echo "== $1"; python3 "$1" > "out/log_$(basename "$1" .py).txt" 2>&1 || { echo "FAILED: $1"; tail -20 "out/log_$(basename "$1" .py).txt"; exit 1; }; }
step e3_main.py
step figures.py
step figures2.py
step network_capacity.py
step fig_network.py
rm -f out/netsim_traces.npz
step netsim.py
step netsim2.py
step fig_netsim.py
step energy.py
step scenarios.py
step scen_sweep.py
step scen_compliance.py
step fig_scen.py
step export_app.py
step export_netsim_app.py
echo "== done"
