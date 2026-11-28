# OceanHO and CR-PHO: implementation guide

This guide documents every module of the repository, how each part maps to the equations of the paper, and how to reproduce each table and figure. Equation numbers refer to the manuscript *Sea State Adaptive Conformal Handover Control for Energy Efficient 5G Ocean IoT Buoys*.

## 1. Overview

The repository has two layers.

1. **OceanHO sandbox** (`oceanho/channel.py`, `oceanho/traces.py`, `oceanho/engine.py`). It generates buoy traces at a 0.2 s step and replays them through a vectorised 5G NR connected-mode mobility engine with an energy model.
2. **CR-PHO+ method** (`oceanho/model.py`, `oceanho/conformal.py`, the calibration functions in `run_experiments.py` and the policy logic in `engine.py`). It contains the two-head temporal attention predictor, temperature scaling, sea-state-conditional Learn-then-Test (LTT) thresholds, conformal CHO candidate sets, the Mondrian relaxation threshold and the online self-feedback loop.

`run_experiments.py` ties them together: data generation, training, calibration, the eight baselines, the ablations, robustness and out-of-distribution (OOD) tests. Everything is pure NumPy, SciPy, scikit-learn and Matplotlib on CPU. No GPU or deep-learning framework is needed.

```
traces.make_set ──> engine.run(record=True) ──> (X, y, z) ──> model.TemporalAttentionNet.fit
                                                         │
calibration fleet ──> engine.run(record=True) ──> fit_temperature, conformal.ltt_threshold, conformal.mondrian_lower
                                                         │
test fleet ──> engine.run(Policy(...)) for every scheme ──> summarize ──> results/results.json ──> make_result_figs.py
```

## 2. Repository layout

```
oceanho/
  __init__.py
  channel.py       deployment, waves, propagation, diffraction, shadowing
  traces.py        drift kinematics, per-buoy trace synthesis
  engine.py        NR mobility engine, labels, features, energy
  model.py         temporal attention network, manual backprop, Adam, temperature scaling
  conformal.py     LTT, Mondrian conformal, ECE, reliability
run_experiments.py main pipeline (3 seeds)
sensitivity.py     alpha_HO and delta_r sweeps
make_system_figs.py  Figures 1-3
make_result_figs.py  Tables 4-7 and Figures 4-6
reproduce.sh       one-command reproduction
tests/test_core.py unit tests (gradient check, conformal guarantees, engine smoke test)
figures/           all six figures as used in the paper (300 dpi PNG)
results/           results.json, tables.md, sensitivity.json, run logs
docs/IMPLEMENTATION.md  this file
```

## 3. Module reference

### 3.1 `oceanho/channel.py`: deployment and sea-surface channel

| Object | Purpose | Paper |
| --- | --- | --- |
| `Deployment(layout)` | Holds gNB coordinates, heights, carrier 3.5 GHz, 18 dBm per RE, antenna gains, noise per RE, load 0.7, area 20 km x 12 km. `layout="default"` has 5 shore and 7 platform gNBs; `"shifted"` is the unseen OOD layout (4 shore, 8 platforms). | Fig. 1, Table 3 |
| `two_ray_pl(D, ht, hr, lam, sigma_h)` | Rough-surface two-ray path loss with reflection coefficient -1 and roughness factor rho_s. | Eq. (6), (7) |
| `ShadowField(dep, rng, sigma=3, dcorr=150)` | Spatially correlated log-normal shadowing per gNB on a 150 m grid with bilinear interpolation. | X_c in Eq. (10) |
| `pm_waves(U, t, rng, n_comp=24)` | Pierson-Moskowitz spectrum, heave eta(t), two tilt components, H_s and the spectral components. | Eq. (3)-(5) |
| `crest_heights(t, comp, az)` | Sea-surface height half a dominant wavelength from the buoy toward each gNB. | eta_c^obs in Eq. (9) |
| `knife_edge_db(h_excess, d1, lam)` | ITU-R P.526 single knife-edge loss J(nu). | Eq. (9) |
| `tilt_gain_db(...)` | Reference implementation of the tilt gain loss (the same expression is inlined in `traces.py`). | Eq. (8) |

### 3.2 `oceanho/traces.py`: buoy traces

| Function | Purpose | Paper |
| --- | --- | --- |
| `drift_velocity(n, rng, U, tide_amp, wind_dir)` | Tidal M2 current + 4 % wind drift + Ornstein-Uhlenbeck residual (tau 300 s, sigma 0.08 m/s). | Eq. (1) |
| `make_buoy(dep, rng, shadow, T, U, tide_amp, moored)` | One buoy. Free buoys integrate the drift with reflection at the area edge. Moored buoys are anchored where the two strongest mean RSRPs differ by less than 3 dB and move on a 40-150 m watch circle. Returns instantaneous RSRP `rsrp` (B,N,C), genie large-scale RSRP `rsrp_ls`, noisy GNSS position and velocity, IMU heave and tilt. | Eq. (2), (10) |
| `make_set(dep, n_buoys, seed, T, **kw)` | A fleet with its own shadowing map. `U`, `tide_amp`, `moored` can be forced for OOD tests. | Section 5.2 |

Constants: `DT = 0.2` s simulation step, `EPOCH = 5` steps (1 s decision epoch).

### 3.3 `oceanho/engine.py`: NR mobility engine

Protocol and energy constants (top of file) map one to one to Table 3: `Q_OUT=-8` dB, `T310=1` s, `T_REEST=1` s, `T_INT=0.03` s, `T_PP=5` s, `L3_A=0.5`, `MEAS_STEPS=2` (0.4 s), `RELAX_FACTOR=8`, `SIG_MEAS=1.5` dB, energy per event `E_CELL`, `E_RLM`, `E_REPORT`, `E_HO`, `E_REEST`, `E_INFER`, and the uplink model `UL_*`. Learning constants: `H1=3`, `TD=20`, `H2=30`, `W=16` epochs.

| Object | Purpose | Paper |
| --- | --- | --- |
| `epoch_targets(rsrp_ls)` | Epoch means of the genie RSRP, forward dwell means for the target label, and the 30 s imminence label for every possible serving cell. | Eq. (15), (16) |
| `Policy(mode, hom, ttt, prep_off, relax, predictor, lam_ho, lam_stay, t_relax)` | Scheme definition. `mode`: `a3`, `cho`, `kf`, `pred`. `relax`: `none`, `rel16`, `edge`, `always`, `random`, `pred`. | Section 5.3, Eq. (27) |
| `run(tr, dep, pol, seed, record, ...)` | Replays a fleet through the policy. Per step: L1 sampling and L3 filtering (Eq. 12), SINR (Eq. 11), RLM/RLF, A3 or CHO timers, handover execution with HOF checks, ping-pong detection, energy (Eq. 13-14). Per epoch: feature history, candidate list, relaxation decision, model inference, stay gate, proactive trigger. With `record=True` it also returns (X, y, z) samples. Options `sig_meas` and `gnss_off` drive the robustness tests. | Sections 3.5, 4.4 |
| `build_features(hist, cand, ftype)` | Gathers the 16 x 27 input segment over the candidate list: relative L3 RSRP, slopes, geometric prior and its predicted change, radial velocity, log-distance, three IMU/speed globals. `ftype="rsrp"` returns the 8 RSRP-only columns. | Eq. (18), (19) |

Output of `run`: per-buoy rates per hour (`ho`, `pp`, `hof`, `rlf`, `out`, `lowsinr`, `energy`, `e_meas`, `e_sig`, `e_ul`, `prep`, `ml_ho`, `stayacc`, `abst`), relaxed share `relax`, spectral efficiency `se`, plus `moored` and `U` for slicing.

### 3.4 `oceanho/model.py`: temporal attention predictor

`TemporalAttentionNet(F, W, d=32, n_cls=4, attention=True)` implements Eq. (20)-(23) with hand-written gradients:

* `forward(X)`: embedding with learned positions, query from the last epoch, scaled dot-product attention, fusion layer, target logits and imminence logit. With `attention=False` the attention weights are uniform (the mean-pooling ablation).
* `loss_grad(X, y, z, cw, lam=0.5)`: class-weighted cross-entropy + weighted BCE and all parameter gradients.
* `step(g)`: Adam with weight decay 1e-5. `fit(...)`: mini-batch training with cosine learning-rate decay and square-root inverse-frequency class weights.
* `fit_temperature(Xc, yc)`: grid search of T in [0.5, 4] minimising calibration NLL (Eq. 24).
* `predict(X)`: returns calibrated class probabilities, imminence probabilities and attention weights.
* `grad_check()`: finite-difference check of every parameter tensor for both encoders (`python -m oceanho.model`). Expected maximum relative error below 1e-6.

Parameter count with F = 27, W = 16, d = 32: 6,725. Multiply-accumulates per inference: about 51 k.

### 3.5 `oceanho/conformal.py`: distribution-free calibration

| Function | Purpose | Paper |
| --- | --- | --- |
| `ltt_threshold(conf, err, alpha, delta, grid)` | Fixed-sequence Learn-then-Test with binomial-tail p-values. Returns the most permissive threshold whose selective risk is certified at level alpha with probability 1-delta, or 1.01 (never accept) if none passes. | Eq. (25), (26) |
| `mondrian_lower(scores_pos, delta_r)` | Class-conditional conformal lower threshold for the imminence score. | Eq. (28) |
| `cp_upper(k, n, delta)` | Clopper-Pearson upper bound (diagnostics). | |
| `ece(P, y)`, `reliability(P, y)` | Expected calibration error and reliability-diagram bins. | Table 5, Fig. 6 |

### 3.6 CR-PHO+ additions (paper Sections 4.3-4.6)

| Element | Where | Paper |
| --- | --- | --- |
| Sea-state bin from IMU heave std (bins at 4*sigma = 1 m and 2 m) | `engine.HS_BINS`, `run_experiments.sea_bin` | Eq. (26) |
| Per-bin LTT, Mondrian and set thresholds (pooled fallback below 300 epochs) | `run_experiments.calibrate_bins` | Eq. (25)-(30), Prop. 1 |
| Split-conformal CHO candidate set threshold | `run_experiments.conformal_set_q`; applied via `Policy(q_set=...)` | Eq. (28), Prop. 2 |
| CHO preparation limited to the set; uncertified targets need HOM + 3 dB for 1.4 s | `engine.run` (CHO branch, `UNPREP_*`) | Section 4.4 |
| Online offsets theta, phi, psi updated from delayed self-labels (23 s / 50 s) built from stored L3 | `engine.run` (`Policy(online=True)`; `d_st`, `d_r`, `d_q`) | Eq. (31), Prop. 3 |
| Genie audit of stay error, relaxation miss, set coverage | `engine.run` counters, `run_experiments.audit` | Table 6 |
| Non-stationary storm traces (wind ramp) | `traces.make_buoy(storm=(U0, U1))` | Section 5.2 |

## 4. Pipeline (`run_experiments.py`)

For each seed:

1. **Training data**: 120 buoys x 2 h, recorded every epoch under A3 with random relaxation segments; all handover/imminence epochs plus 20 % of stay epochs (about 198 k segments).
2. **Calibration and test data**: 40 and 60 buoys x 2 h, recorded every 4 s with natural label frequencies.
3. **Models**: CR-PHO predictor, mean-pooling ablation, RSRP-only ablation (12 epochs each); DNN-PHO (scikit-learn MLP 64-64 on RSRP features); HGB-PHO (histogram gradient boosting on all features of the last 8 s).
4. **Calibration**: temperature scaling; pooled thresholds for the offline baseline; `calibrate_bins` for CR-PHO+ (LTT with delta/6 per bin and decision type, Mondrian relaxation threshold, conformal set threshold with alpha_set 0.05).
5. **Policies**: the 9 baselines (including CR-PHO offline), CR-PHO+ and 8 ablations on the same test fleet; CHO-set sweep on seed 0.
6. **Robustness**: 3 dB L1 error and lost GNSS velocity.
7. **OOD**: U = 15 m/s, tidal amplitude 2.6 m/s, the shifted layout and a 5 to 15 m/s storm (30 buoys each).

Thresholds used: alpha_HO = 0.10, alpha_st = 0.02, delta = 0.05, delta_r = 0.05 (constants at the top of the file). `QUICK=1` shrinks every fleet for a fast smoke test.

## 5. Reproducing the paper

| Paper item | Command | Output |
| --- | --- | --- |
| Gradient check | `python -m oceanho.model` | console |
| Unit tests | `python -m pytest -q tests` (or `python tests/test_core.py`) | console |
| Tables 4-8, Figs. 4-7 | `python run_experiments.py --seeds 0 1 2 --out results` then `python make_result_figs.py results/results.json` | `results/results.json`, `results/tables.md`, `figures/fig4-7*.png` |
| Offline alpha_HO sensitivity (Section 6.5) | `python sensitivity.py` | `results/sensitivity_offline_alphaHO.json` |
| Figs. 1-3 | `python make_system_figs.py` | `figures/fig1-3*.png` |
| Everything | `bash reproduce.sh` | all of the above |

Measured run time on 2 CPU cores: about 15-30 min per seed for `run_experiments.py`, 4.5 min for `sensitivity.py`. Peak memory is about 3 GB per seed, so on an 8 GB machine run at most two seeds in parallel. Results are deterministic for a given seed and library version; small numerical differences can appear across NumPy or scikit-learn versions.

## 6. Extending the sandbox

* **New deployment**: add a branch in `Deployment.__init__` with gNB coordinates and heights.
* **New baseline**: add a `mode` branch in `engine.run` or reuse `mode="pred"` with any object exposing `ftype` and `proba(X) -> (P, q)`.
* **Different risk targets**: change `ALPHA_HO`, `ALPHA_STAY`, `DELTA`, `DELTA_R`, `ALPHA_SET`, `EPS_ST` in `run_experiments.py`, and the step sizes in `Policy`.
* **Field data**: replace `traces.make_set` with loaders that fill the same arrays (`rsrp`, `rsrp_ls` or long-window drive-test averages, `pos`, `vel`, `heave`, `tilt`).

## 7. Assumptions and limitations

All results are simulation-based. Energy constants are assumptions consistent with a RedCap-class modem in the spirit of 3GPP TR 38.840, not chipset measurements. Labels use a genie large-scale RSRP. The offline LTT and conformal guarantees assume exchangeable calibration and deployment data; the online loop gives long-run guarantees on self-labels without that assumption. CHO retains fewer radio link failures than CR-PHO+.
