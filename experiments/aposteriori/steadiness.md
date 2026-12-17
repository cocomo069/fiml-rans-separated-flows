# A posteriori steadiness: error bars measured inside the runs

Peak-to-peak spread across the last snapshots of one uninterrupted run,
expressed both in the raw metric and as percentage points of the gain
fraction that the a posteriori table quotes.

Determinism gate passed: every re-run reproduces its scored
counterpart to within 1e-6 relative on all three quantities.

| case | mode | snapshots | E_U whole | pts | E_U recirc | pts | reattachment (h) | pts | monotone |
|---|---|---|---|---|---|---|---|---|---|
| PH-a05 | coupled | 8 | 1.45e-04 | 0.84 | 1.84e-03 | 2.48 | 1.12e-03 | 2.38 | yes |
| PH-a05 | frozen300 | 8 | 4.45e-07 | 0.00 | 2.24e-05 | 0.03 | 2.21e-05 | 0.05 | yes |
| PH-a08 | coupled | 8 | 6.52e-05 | 0.15 | 3.27e-05 | 0.03 | 4.87e-04 | 0.34 | no |
| PH-a08 | frozen300 | 8 | 6.00e-06 | 0.01 | 4.46e-05 | 0.04 | 3.74e-05 | 0.03 | yes |
| PH-a10 | coupled | 8 | 2.07e-04 | 0.35 | 4.29e-04 | 0.15 | 4.81e-04 | 0.25 | yes |
| PH-a10 | frozen300 | 8 | 1.02e-05 | 0.02 | 1.64e-04 | 0.06 | 6.60e-05 | 0.03 | yes |
| PH-a12 | coupled | 8 | 2.90e-04 | 0.35 | 4.60e-04 | 0.13 | 6.24e-04 | 0.02 | yes |
| PH-a12 | frozen300 | 8 | 1.26e-05 | 0.02 | 2.90e-04 | 0.08 | 1.01e-04 | 0.00 | yes |
| PH-a15 | coupled | 8 | 4.69e-03 | 4.22 | 6.09e-03 | 1.36 | 4.93e-02 | 1.19 | yes |
| PH-a15 | frozen300 | 8 | 1.77e-05 | 0.02 | 7.02e-04 | 0.16 | 2.52e-03 | 0.06 | yes |
| PH-Re10595 | coupled | 8 | 1.19e-04 | 0.16 | 1.44e-03 | 0.47 | 6.59e-03 | 0.26 | yes |
| PH-Re10595 | frozen300 | 8 | 1.71e-05 | 0.02 | 2.92e-04 | 0.09 | 1.45e-04 | 0.01 | yes |

Largest band anywhere in the matrix: PH-a15/coupled, 4.22 percentage points of gain fraction.

A monotone column means the tail is still creeping toward a
fixed point rather than oscillating around one, so the spread
is residual convergence, not a limit cycle.

## Backward-facing step

| case | mode | snapshots | E_prof | pts | E_prof,low | pts | E_Cf | pts | x_r error (H) | pts | monotone x_r | extend ITERS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BFS | coupled | 8 | 8.95e-07 | 0.01 | 1.14e-06 | 0.00 | 3.16e-06 | 0.01 | 2.14e-05 | -2.71 | no | no |
| BFS | frozen300 | 8 | 2.81e-07 | 0.00 | 4.91e-07 | 0.00 | 1.34e-06 | 0.00 | 4.40e-06 | -0.56 | no | no |

The extend column applies the plan section 7 rule only to metrics whose gain is
quotable at all (headroom above the metric's resolution), plus the absolute
0.01 H rule on the reattachment position. Each row records which metrics were
considered and which were skipped.

