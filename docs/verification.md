# Verification of the baseline solver

All numbers are in `results/verification_*.json`. The reference data is downloaded
(see `data/README.md`); only the comparison numbers are stored here.

| Case | Check | Result |
|---|---|---|
| Flat plate, 137 x 97 grid | Cf at x = 0.97 against the NASA TMR FUN3D incompressible Spalart-Allmaras value on the same grid | 0.002727 against 0.0027266, difference 0.03 percent (gate: 2 percent) |
| Backward-facing step, level-3 grid, Re_H 36 000 | Reattachment length against CFL3D Spalart-Allmaras | 6.009 H against 6.066 H, difference -0.94 percent (gate: 5 percent) |
| Same | Against the experiment (6.26 H, uncertainty 0.1 H) | -4.0 percent |
| Same | Wall-shear and near-wall-velocity reattachment indicators | agree to 4e-6 |
| Backward-facing step, level-2 grid | As above | 5.995 H, -1.16 percent against CFL3D |

Periodic hills: the converged Spalart-Allmaras baseline overpredicts the bubble. On
PH-a10 it reattaches at 7.75 h against 4.68 h (h is the hill height, H the step height) in the reference (`results/baseline_table.csv`).
That is the model error the inversion is meant to find.

Equivalence of the custom library with the stock model at `beta = 1` is the shell test
`tests/test_beta_equivalence.sh`. On the OpenFOAM `pitzDaily` tutorial switched to
Spalart-Allmaras (12 225 cells, 100 iterations restarted from iteration 300) the fields
`U`, `p` and `nuTilda` of the two runs were identical bit for bit.
