#!/usr/bin/env bash
# Reproduce every number and figure in the paper (about 1.5 h on 2 CPU cores).
set -euo pipefail
python -m oceanho.model                         # gradient check
python tests/test_core.py                       # unit tests
python run_experiments.py --seeds 0 1 2 --out results
# per-buoy outcomes and paired Wilcoxon tests (Table 5 of the manuscript)
for s in 0 1 2; do STATS=1 python run_experiments.py --seeds $s --out results/perbuoy_run_$s; cp results/perbuoy_run_$s/perbuoy_seed$s.npz results/perbuoy/; done
python stats_tests.py results/perbuoy/perbuoy_seed0.npz results/perbuoy/perbuoy_seed1.npz results/perbuoy/perbuoy_seed2.npz --out results/stats_wilcoxon.json
python sensitivity.py
python make_system_figs.py
python make_result_figs.py results/results.json
echo "Done: see results/tables.md and figures/"
