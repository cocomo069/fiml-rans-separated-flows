# Method notes

Short reference for the pieces the code implements. The code and its docstrings
are the full record; this page is a map.

## Correction field

The Spalart-Allmaras production term is multiplied by a field `beta(x)`. With
`beta = 1` the model is the stock `SpalartAllmaras` model of OpenFOAM v2412;
`tests/test_beta_equivalence.sh` checks that the custom library reproduces the stock
model to machine precision at `beta = 1`.

## Inversion (ensemble Kalman inversion)

- Unknown: `log beta` on every cell, parametrised by a Karhunen-Loeve basis (40 modes)
  built per case from a squared-exponential covariance (length scales 0.5 h
  streamwise and 0.25 h wall-normal, prior standard deviation 0.5 in log beta). The
  40 modes capture 0.67 of the prior variance on PH-a10
  (`experiments/campaign/PH-a10_results.json`).
- Ensemble of 36 members, each a serial `simpleFoam` solve warm-started from the
  converged baseline. A run of 7 iterations costs 252 forward solves.
- Data: both mean velocity components on every cell (29 502 values on the hills),
  reference interpolated on the RANS mesh by the source database. Noise level 2 percent
  of the crest bulk velocity.
- Stopping: discrepancy principle, with a Woodbury form of the update so the cost
  does not grow with the number of observations. Where the iteration stalls before the
  discrepancy level, the run stops on stagnation (PH-a05 and PH-Re10595).
- Implemented in `src/fiml/eki.py` and `src/fiml/kl.py`, driven by
  `experiments/campaign/run_inversion.py <case>`.

## Learned closure

- Inputs: seven local Galilean-invariant features, `eta1` to `eta7` (`docs/features.md`).
- Target: `log beta` from the inversion. Network: 7-32-32-32-1, tanh, zero-initialised
  output layer, exported as plain text (`results/weights/mlp_all7.txt`) and evaluated
  inside the solver by `SpalartAllmarasBetaML`.
- Variant B (primary) trains on the inverted fields of PH-a08, PH-a10 and PH-a15.
  Variant A also includes the backward-facing step window.
- Training features are taken from the frozen-beta solution, because the network sees
  the features of its own corrected solution at run time. Gradients are read back from
  OpenFOAM (`scripts/write_frozen_gradients.sh`), never recomputed in Python.

## A posteriori test

Two injection modes, both scored without access to reference data during the run:

- frozen: the network is evaluated until iteration 300, then `beta` is held fixed.
- coupled: the network is evaluated every outer iteration, ramped over 200 iterations
  and under-relaxed (0.3).

The reported gain is the share of the baseline-to-inversion headroom that the learned
closure recovers, `(E_base - E_ml) / (E_base - E_inv)`, where `E_inv` is the error
of the frozen inverted field. It is quoted only when the headroom is positive and
larger than the resolution of the metric; reattachment gains are quoted only when the
headroom is at least 0.5 hill heights. The plain error reduction `(E_base - E_ml) / E_base`
is given beside it in the main README.
