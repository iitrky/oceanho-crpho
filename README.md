# OceanHO: Risk Controlled Handover Abstention and Measurement Relaxation for Energy Efficient 5G Ocean IoT Buoys

Official code for the paper **"Risk Controlled Handover Abstention and Measurement Relaxation for Energy Efficient 5G Ocean IoT Buoys"** by G. Arul Dalton and S. Marisargunam (submitted to *IEEE Internet of Things Journal*).

OceanHO is a pure-NumPy sandbox for 5G NR mobility at sea. It simulates drifting and moored buoys, wave-induced heave, tilt and crest diffraction, rough-sea two-ray propagation and the 3GPP connected-mode procedures (L3 filtering, A3, CHO, RLM/RLF, RRM relaxation) with an energy model. On top of it, **CR-PHO+** adds:

* a two-head temporal attention predictor (next serving cell, and the probability that a handover will be needed within 30 s);
* sea-state-conditional Learn-then-Test certification of stay and handover decisions (calm / moderate / rough bins from the buoy's IMU);
* conformal candidate sets that limit CHO preparation, with guaranteed coverage of the true target;
* Mondrian-conformal control of neighbour-measurement relaxation;
* an online risk-control loop driven by delayed self-labels from the buoy's own measurements, with a long-run error bound valid under any sea-state sequence;
* fallback to standard CHO whenever a decision is not certified.

## Key results (3 seeds, 60 test buoys each, simulation)

| Scheme | HO/h | Prep/h | HOF+RLF/h | Outage s/h | Energy J/h |
| --- | --- | --- | --- | --- | --- |
| A3 (3 dB / 320 ms) | 77.6 | 0 | 4.78 | 6.15 | 59.0 |
| CHO | 82.4 | 229 | 0.19 | 2.62 | 59.3 |
| A3-Robust + edge relaxation | 7.9 | 0 | 2.18 | 1.98 | 22.6 |
| HGB predictor (uncalibrated) | 61.6 | 271 | 11.37 | 10.94 | 60.2 |
| CR-PHO (offline calibration) | 18.2 | 195 | 0.49 | 0.94 | 24.4 |
| **CR-PHO+ (proposed)** | **8.6** | **44** | **0.60** | **0.74** | **26.1** |

Under four shifted conditions (U = 15 m/s, 2.6 m/s tides, unseen layout, 5 to 15 m/s storm), only CR-PHO+ kept all three audited error rates (stay error, relaxation miss, CHO-set coverage) on target. CHO keeps fewer radio link failures; see the paper for the full trade-off.

The full tables are in `results/tables.md`. Every number in the paper can be regenerated with `reproduce.sh`.

### Statistical significance

`stats_tests.py` runs two-sided paired Wilcoxon signed-rank tests on per-buoy outcomes
(180 paired test buoys from three seeds), Holm-corrected within each metric. Against CHO, the
reductions in handovers, preparations, outage and energy are significant (p < 1e-22); the
difference in failures is not (p = 0.28). Per-buoy arrays are in `results/perbuoy/`, test
results in `results/stats_wilcoxon.json`. Regenerate them with `STATS=1 python run_experiments.py --seeds <s>`.

Note on proactive handover: the Learn-then-Test gate certified early handovers in only 3 of 9
seed/sea-state pairs, so about 5 % of CR-PHO+ handovers are proactive. The gains come from
certified stays (abstention), conformal CHO candidate sets and certified measurement relaxation.

## Paper-to-code map

| Paper (IoT-J manuscript) | Code |
|---|---|
| Drift, wave motion, two-ray loss, tilt, crest diffraction, RSRP and SINR, Eqs. (1)-(5) | `oceanho/channel.py`, `oceanho/traces.py` |
| L3 filter, A3, CHO, RLM/RLF, relaxation, energy model, Eq. (6) | `oceanho/engine.py` (`run`, energy constants) |
| Labels $y_t$, $z_t$, Eq. (7) | `oceanho/engine.py` (`epoch_targets`) |
| Input features and prior, Eq. (9) | `oceanho/engine.py` (`build_features`) |
| Two-head temporal attention network, Eqs. (10)-(11) | `oceanho/model.py` (`TemporalAttentionNet`) |
| Learn-then-Test, Eq. (12), Proposition 1 | `oceanho/conformal.py` (`ltt_threshold`), `run_experiments.py` (`calibrate_bins`) |
| Conformal CHO sets, Eq. (13), Proposition 2 | `run_experiments.py` (`conformal_set_q`), `oceanho/engine.py` (allowed-cell mask) |
| Mondrian relaxation threshold | `oceanho/conformal.py` (`mondrian_lower`) |
| Online offsets with delayed self-labels, Eq. (14), Proposition 3 | `oceanho/engine.py` (`Policy(online=True)`), `tests/test_core.py` (`test_online_bound_adversarial`) |
| Baselines, ablations, OOD fleets, Tables IV-VII | `run_experiments.py` |
| Paired Wilcoxon tests, Table V | `stats_tests.py`, `results/stats_wilcoxon.json`, `results/perbuoy/` |
| Figures 1-7 | `make_system_figs.py`, `make_result_figs.py` |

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
tests/test_core.py       unit tests (incl. numerical check of the online bound)
docs/IMPLEMENTATION.md   module-by-module implementation guide mapped to the paper's equations
figures/                 the six paper figures (300 dpi)
results/                 results.json, tables.md, sensitivity.json, run logs
```

Start with [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) for a full walk-through of the code.

## Installation

Python 3.10 or newer. No GPU is needed.

```bash
git clone https://github.com/iitrky/oceanho-crpho.git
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
bash reproduce.sh                # about 1.5 h on 2 CPU cores (8 GB RAM: run seeds one or two at a time)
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
