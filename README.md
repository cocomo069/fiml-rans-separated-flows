# Field inversion and machine learning for RANS closure in separated flows

Field inversion and machine learning (FIML) for the Spalart-Allmaras model in two-dimensional incompressible separated flows, built on OpenFOAM v2412 and PyTorch with no adjoint solver. Ensemble Kalman inversion infers a multiplicative correction `beta(x)` on the production term from reference velocity data, a small neural network regresses `log beta` on seven local flow features, and the network is injected back into the solver and tested a posteriori on flows it was not trained on.

**Result: the learned closure recovers about half of the velocity-error headroom on the training hills (48 to 53 percent frozen) and 46 percent on an interpolation hill, but it makes the steepest hill worse when coupled, it is worse than the baseline on the backward-facing step, and the inferred correction is not unique.**

| Learned correction on the five hills | A posteriori results, case by case | Three inversions of one hill |
|---|---|---|
| ![Inferred beta fields](figures/png/F04_corrections.png) | ![A posteriori recovery](figures/png/F10_aposteriori.png) | ![Non-uniqueness](figures/png/F07_nonuniqueness.png) |

Reference data in the figures (periodic-hill DNS and LES, backward-facing-step experiment) is plotted for comparison only and belongs to its original authors; see `data/README.md`.

## Results

Periodic hills at a nominal Re of 5600 (alpha from 0.5 to 1.5 stretches the hill, so PH-a05 is the steepest and PH-a15 the gentlest), plus the same geometry at Re = 10595 and the NASA TMR backward-facing step. `E_U` is the whole-field mean-velocity error against the reference. "Headroom share" is the part of `E_base - E_inv` that the learned closure recovers, `(E_base - E_ml) / (E_base - E_inv)`, where `E_inv` is the error of the frozen inverted field itself. "Plain" is the ordinary reduction `(E_base - E_ml) / E_base`. Frozen means the network is held fixed after iteration 300; coupled means it is evaluated every outer iteration. Variant B, trained on PH-a08, PH-a10 and PH-a15.

| Case | Role | E_U baseline | E_U inverted | E_U frozen | E_U coupled | Headroom share, frozen / coupled | Plain, frozen |
|---|---|---|---|---|---|---|---|
| PH-a08 | train | 0.0791 | 0.0369 | 0.0566 | 0.0512 | 53.2 / 66.0 percent | 28.4 percent |
| PH-a10 | train | 0.0964 | 0.0379 | 0.0661 | 0.0583 | 51.7 / 65.1 percent | 31.4 percent |
| PH-a15 | train | 0.1518 | 0.0408 | 0.0981 | 0.0800 | 48.4 / 64.7 percent | 35.4 percent |
| PH-a12 | held out, slope interpolation | 0.1232 | 0.0407 | 0.0854 | 0.0770 | 45.8 / 56.1 percent | 30.6 percent |
| PH-a05 | held out, slope extrapolation | 0.0565 | 0.0393 | 0.0497 | 0.0932 | 39.3 / -213.7 percent | 12.0 percent |
| PH-Re10595 | held out, Reynolds number | 0.1175 | 0.0415 | 0.0708 | 0.0720 | 61.5 / 59.9 percent | 39.8 percent |
| BFS | held out, geometry | 0.0667 | 0.0502 | 0.1619 | 0.1302 | not quoted | worse |

On the step the metric is the profile error against the experimental profiles (not the whole field). Its headroom (0.0667 to 0.0502) is below the resolution of the metric, so no percentage is quoted, but both learned runs are clearly above the baseline error and the reattachment length drops from 6.01 H to 3.41 H (frozen) and 3.87 H (coupled), against 6.26 H in the experiment (H is the step height).

Where the numbers come from: `results/generalization_table.csv` (the table above), `results/inversion_table.csv`, `results/baseline_table.csv`, `results/comparison_table.csv`, `results/nonuniqueness_table.csv`, `results/verification_*.json`. The table is regenerated from the shipped `experiments/aposteriori/aposteriori_results.json` by `scripts/make_generalization_table.py` and matches the stored file.

What the numbers were checked against:

- **Baseline solver.** Flat-plate Cf is within 0.03 percent of the NASA TMR FUN3D Spalart-Allmaras value on the same grid. The step reattaches at 6.01 H against 6.07 H (CFL3D) and 6.26 H (experiment). Details in `docs/verification.md`.
- **Library at beta = 1.** The custom `SpalartAllmarasBeta` library gives `U`, `p` and `nuTilda` identical to stock `SpalartAllmaras`, bit for bit, on the `pitzDaily` tutorial (100 iterations restarted from iteration 300). The same shell test (`tests/test_beta_equivalence.sh`) runs on any case.
- **Inversion ceiling.** Inverting each hill on its own recovers 30 percent (PH-a05) to 73 percent (PH-a15) of the whole-field baseline error (`results/inversion_table.csv`), so the learned closure is bounded by what the inversion itself achieves.

Other findings:

- **Non-uniqueness.** Three seeds of the PH-a10 inversion fit the data to the same misfit level but give different corrections: pairwise rms differences in `log beta` of 0.52 to 0.68 over all cells, and reattachment at 7.56 h, 5.48 h and 5.80 h (reference 4.68 h, baseline 7.75 h; h is the hill height). Across 13 variants of seed, noise level, length scale, ensemble size, mode count and observation set, `E_U` stays between 0.035 and 0.043 while the recovered reattachment ranges from 5.38 h to 7.60 h (`results/nonuniqueness_table.csv`). Velocity-field fit does not pin down the correction.
- **Reattachment improves clearly on one hill only, in frozen mode.** The frozen closure recovers 57.8 percent of the available reattachment gain on PH-a15, but 5.1 percent on PH-a12 and 7.8 percent on PH-Re10595. On PH-a05, PH-a08 and PH-a10 even the inverted field leaves reattachment within the metric's resolution of the baseline, so no reattachment gain is quoted there; the learned closure moves PH-a10 reattachment only from 7.75 h to 7.63 h (frozen).
- **Adding the step to the training set (variant A) costs accuracy on the hills**: the frozen headroom share falls by 22 to 30 points on PH-a08, PH-a10, PH-a12, PH-a15 and PH-Re10595 (for example 51.7 to 29.0 percent on PH-a10). PH-a05 is the exception, slightly better in both modes, and the coupled PH-Re10595 run also improves (59.9 to 65.4 percent). `results/generalization_table.csv`.
- **Comparison with other closures** (`results/comparison_table.csv`). SpaRTA M(1) (Schmelzer et al.), run at the published coefficients with the anisotropy correction scaled by 0.1 because the unscaled model diverged, has the lowest whole-field `E_U` of the closures compared on 5 of the 6 hill cases; On PH-a08 and PH-a10 it is even below the error of this study's own inverted fields. PH-a05 is the exception, where the frozen FIML closure is lower. A tensor-basis network (Ling et al.) trained here is worse than plain k-omega SST wherever it ran frozen, and the coupled runs diverged on every case they were run on.

Limits, stated plainly:

- Seeds matter as much as cases. The closure was trained on one inversion per hill (the first seed), which is a single draw from a wide distribution. Seeds 2 and 3 exist for every hill in `experiments/nonuniqueness/`, but the learned closure was not retrained on them.
- Error bars are the spread over the last 8 snapshots of one run (`experiments/aposteriori/steadiness_results.json`), not over independent runs.
- The coupled closure on PH-a05 is worse than the baseline whole-field error (0.0932 against 0.0565). The frozen one is slightly better in the whole field (0.0497) but worse in the recirculation region (`results/generalization_table.csv`, `E_U recirculation`).
- Two-dimensional, steady, incompressible, one turbulence model, one family of geometries, and a regression with seven inputs. Nothing here says anything about three-dimensional or unsteady separation.
- The OpenFOAM cases and reference data are not in the repository, so most solver-dependent tests skip (see below). The step and Reynolds-number cases rely on the NASA TMR data and the TMR LES field.

## How to run

The Python and OpenFOAM requirements are installed separately. OpenFOAM v2412 (ESI, OpenCFD) is expected at `/usr/lib/openfoam/openfoam2412`, or set `OPENFOAM_BASHRC` to its `etc/bashrc`. The shell scripts need Linux (they were run in WSL2, Ubuntu 24.04).

Python environment and tests, from the repository root:

```bash
pip install -r requirements.txt
python -m pytest tests
```

Without the OpenFOAM cases, 54 tests pass, 80 skip (they need a built case) and 1 is an expected failure. The 54 that pass use synthetic data.

Build the four OpenFOAM libraries into `build/lib` and check that `beta = 1` reproduces stock Spalart-Allmaras on a case of your own (the tutorial `incompressible/simpleFoam/pitzDaily` switched to `SpalartAllmaras`, with `nuTilda` fields, works):

```bash
source env/activate.sh
for m in SpalartAllmarasBeta SpalartAllmarasBetaML kOmegaSSTSpaRTA kOmegaSSTTBNN; do (cd src/openfoam/$m && wmake libso); done
bash tests/test_beta_equivalence.sh <case dir> <restart time>
```

The full pipeline needs downloaded data and hours of solver time (one inversion per case took 1.7 to 8.4 hours of wall clock with six parallel workers, `results/inversion_table.csv`):

1. Download the databases listed in `data/README.md` into `data/raw/` and check `data/sha256sums.txt`.
2. Build the cases: `python scripts/build_hill_cases.py --dataset <para-database dir> --out cases/periodic_hills`, `python scripts/build_re10595_case.py`, `bash scripts/build_bfs_case.sh`.
3. Baselines and inversions: `bash scripts/run_baselines.sh`, `bash scripts/run_campaign.sh`.
4. Training and a posteriori runs: `source env/activate_ml.sh`, `python -u src/fiml/train.py`, `bash scripts/run_aposteriori.sh`.
5. Tables and figures: the `scripts/make_*_table.py` scripts and `python figures/make_all.py`.

Without the case data, the tables `scripts/make_generalization_table.py`, `scripts/make_comparison_table.py` and `scripts/make_variantA_vs_variantB.py` and the figures F03, F10, F13, F14 and A7 regenerate from the shipped result files (after `source env/activate_ml.sh` so that `src/` is on the path). The generalization table and the five figures reproduce the stored files; the other tables regenerate with new timestamps and without the iteration-level drift diagnostics, which need the case directories. The other figures need the cases and are not regenerated here. Do not run `scripts/make_tbnn_table.py` or `scripts/make_baseline_table.py` without the cases: the first overwrites the stored TBNN scoring files with empty tables, the second stops with an error.

## Layout

| Path | Contents |
|---|---|
| `src/fiml/` | Inversion, KL basis, features, training, metrics, OpenFOAM IO and drivers |
| `src/openfoam/` | Four OpenFOAM turbulence-model libraries: `SpalartAllmarasBeta`, `SpalartAllmarasBetaML`, `kOmegaSSTSpaRTA`, `kOmegaSSTTBNN` (GPL-3.0-or-later, own `LICENSE`) |
| `scripts/` | Case builders, run queues, scoring and table scripts |
| `experiments/` | Drivers and result records: twin experiment, inversion campaign, non-uniqueness study, a posteriori runs for variants A and B and two feature ablations |
| `cases/` | `case.json` per case (geometry, viscosity, source dataset). No mesh or fields |
| `results/` | Tables, inverted `beta` fields (`beta_inv/`), network weights, scoring files |
| `figures/` | Figure scripts and styles, `png/` final figures, `cache/` feature caches for F13 |
| `tests/` | pytest suite and the shell-level equivalence tests |
| `docs/` | Method, feature definitions, verification |
| `data/` | Provenance and checksums for the external reference data. No data |
| `env/` | Activation scripts for OpenFOAM and the Python environment |

## Tools

OpenFOAM v2412 (ESI), Python 3.12, PyTorch 2.6, NumPy, SciPy, pandas, scikit-learn, PyYAML, Matplotlib, pytest 8. Libraries built with GCC 13 on Ubuntu 24.04 (no compiler warnings). The Python tests and table scripts also run on Windows.

## License

The Python code, scripts, figures and documentation are MIT licensed (`LICENSE`). The four OpenFOAM libraries in `src/openfoam/` are derived from OpenFOAM v2412 (OpenCFD Ltd) and are released under GPL-3.0-or-later (`src/openfoam/LICENSE`). `kOmegaSSTSpaRTA` implements the model forms and coefficients of Schmelzer, Dwight and Cinnella (2020), Flow, Turbulence and Combustion 104, 579-603 (arXiv:1905.07510). `kOmegaSSTTBNN` and `src/fiml/tbnn.py` follow the architecture and training defaults of the tensor basis neural network of Ling, Kurzawski and Templeton (2016), Journal of Fluid Mechanics 807, 155-166, and of the `sandialabs/tbnn` code. The reference datasets are not redistributed and keep their own terms (`data/README.md`).
