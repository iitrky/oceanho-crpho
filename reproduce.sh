#!/usr/bin/env bash
# Reproduce every number and figure in the paper (about 1.5 h on 2 CPU cores).
set -euo pipefail
python -m oceanho.model                         # gradient check
python tests/test_core.py                       # unit tests
python run_experiments.py --seeds 0 1 2 --out results
python sensitivity.py
python make_system_figs.py
python make_result_figs.py results/results.json
echo "Done: see results/tables.md and figures/"
