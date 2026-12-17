# A posteriori steadiness: error bars measured inside the runs

Peak-to-peak spread across the last snapshots of one uninterrupted run,
expressed both in the raw metric and as percentage points of the gain
fraction that the a posteriori table quotes.

Determinism gate passed: every re-run reproduces its scored
counterpart to within 1e-6 relative on all three quantities.

| case | mode | snapshots | E_U whole | pts | E_U recirc | pts | reattachment (h) | pts | monotone |
|---|---|---|---|---|---|---|---|---|---|
| PH-a05 | coupled | 8 | 2.73e-06 | 0.02 | 1.21e-05 | 0.02 | 1.28e-05 | 0.03 | yes |
| PH-a05 | frozen300 | 8 | 1.02e-06 | 0.01 | 1.43e-06 | 0.00 | 3.11e-07 | 0.00 | yes |
| PH-a08 | coupled | 8 | 5.78e-06 | 0.01 | 2.72e-06 | 0.00 | 2.18e-05 | 0.02 | yes |
| PH-a08 | frozen300 | 8 | 5.26e-06 | 0.01 | 2.25e-05 | 0.02 | 3.14e-05 | 0.02 | yes |
| PH-a10 | coupled | 8 | 2.59e-05 | 0.04 | 9.04e-05 | 0.03 | 1.37e-04 | 0.07 | yes |
| PH-a10 | frozen300 | 8 | 1.44e-05 | 0.02 | 1.19e-04 | 0.04 | 9.61e-05 | 0.05 | yes |
| PH-a12 | coupled | 8 | 3.06e-06 | 0.00 | 8.00e-05 | 0.02 | 6.51e-05 | 0.00 | no |
| PH-a12 | frozen300 | 8 | 1.58e-05 | 0.02 | 2.02e-04 | 0.06 | 1.43e-04 | 0.00 | yes |
| PH-a15 | coupled | 8 | 2.24e-05 | 0.02 | 1.34e-04 | 0.03 | 3.95e-05 | 0.00 | yes |
| PH-a15 | frozen300 | 8 | 1.92e-05 | 0.02 | 4.79e-04 | 0.11 | 2.54e-04 | 0.01 | yes |
| PH-Re10595 | coupled | 8 | 1.47e-04 | 0.19 | 8.51e-04 | 0.27 | 2.65e-03 | 0.10 | yes |
| PH-Re10595 | frozen300 | 8 | 1.26e-05 | 0.02 | 4.27e-04 | 0.14 | 8.51e-05 | 0.00 | yes |

Largest band anywhere in the matrix: PH-Re10595/coupled, 0.27 percentage points of gain fraction.

A monotone column means the tail is still creeping toward a
fixed point rather than oscillating around one, so the spread
is residual convergence, not a limit cycle.
