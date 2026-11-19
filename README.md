# OceanHO: Risk-Controlled Predictive Handover for 5G Ocean IoT Buoys

Official code for the paper **"Conformal Risk Controlled Predictive Handover for Energy Efficient 5G Ocean IoT Buoys"** (submitted to *IETE Technical Review*).

OceanHO is a pure-NumPy sandbox for 5G NR mobility at sea. It simulates drifting and moored buoys, wave-induced heave, tilt and crest diffraction, rough-sea two-ray propagation and the 3GPP connected-mode procedures (L3 filtering, A3, CHO, RLM/RLF, RRM relaxation) with an energy model. On top of it, **CR-PHO** adds:

* a two-head temporal attention predictor (next serving cell, and the probability that a handover will be needed within 30 s);
* Learn-then-Test risk gating of handover and stay decisions, with a finite-sample error bound;
* Mondrian-conformal control of neighbour-measurement relaxation;
* fallback to standard conditional handover (CHO) whenever the model is not certified.

## Key results (3 seeds, 60 test buoys each, simulation)

| Scheme | HO/h | HOF+RLF/h | Outage s/h | Energy J/h |
| --- | --- | --- | --- | --- |
| A3 (3 dB / 320 ms) | 77.6 | 4.78 | 6.15 | 59.0 |
| CHO | 82.4 | 0.19 | 2.62 | 59.3 |
| A3-Robust + edge relaxation | 7.9 | 2.18 | 1.98 | 22.6 |
| HGB predictor (uncalibrated) | 61.6 | 11.37 | 10.94 | 60.2 |
| **CR-PHO (proposed)** | **18.2** | **0.49** | **0.94** | **24.4** |

The full tables are in `results/tables.md`. Every number in the paper can be regenerated with `reproduce.sh`.

## Repository layout

```
oceanho/                 core package
  channel.py             deployment, Pierson-Moskowitz waves, two-ray, tilt gain, knife-edge, shadowing
  traces.py              drift kinematics and per-buoy RSRP traces (0.2 s step)
  engine.py              vectorised NR mobility engine, labels, features, energy accounting
  model.py               temporal attention network with manual backprop (+ gradient check)
  conformal.py           Learn-then-Test, Mondrian conformal threshold, ECE
run_experiments.py       full pipeline: data, training, calibration, baselines, ablations, robustness, OOD
sensitivity.py           sensitivity to alpha_HO and delta_r
make_system_figs.py      Figures 1-3 (system model views)
make_result_figs.py      Tables 4-7 and Figures 4-6 from results/results.json
reproduce.sh             one-command reproduction
tests/test_core.py       unit tests
docs/IMPLEMENTATION.md   module-by-module implementation guide mapped to the paper's equations
figures/                 the six paper figures (300 dpi)
results/                 results.json, tables.md, sensitivity.json, run logs
```

Start with [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) for a full walk-through of the code.

## Installation

Python 3.10 or newer. No GPU is needed.

```bash
git clone https://github.com/<your-account>/oceanho-crpho.git
cd oceanho-crpho
pip install -r requirements.txt
```

## Quick start

```bash
python -m oceanho.model          # gradient check (expect errors below 1e-6)
python tests/test_core.py        # unit tests
QUICK=1 python run_experiments.py --seeds 0 --out results_quick   # few-minute smoke test
```

## Full reproduction

```bash
bash reproduce.sh                # about 1 h on 2 CPU cores
```

## Using the sandbox in your own work

```python
from oceanho.channel import Deployment
from oceanho.traces import make_set
from oceanho.engine import run, Policy

dep = Deployment()
fleet = make_set(dep, n_buoys=20, seed=1, T=3600.0)      # 20 buoys, 1 h each
res = run(fleet, dep, Policy("cho", hom=3.0, ttt=0.32))
print(res["ho"].mean(), res["energy"].mean())             # handovers/h, J/h
```

## Notes

* All results are from simulation. Energy constants are modelling assumptions in the spirit of 3GPP TR 38.840, not chipset measurements.
* If no threshold passes the Learn-then-Test test, CR-PHO falls back to standard CHO by design.

## Citation

See `CITATION.cff`. The citation will be updated once the paper is published.

## License

MIT
