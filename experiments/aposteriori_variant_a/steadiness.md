# A posteriori steadiness: error bars measured inside the runs

Peak-to-peak spread across the last snapshots of one uninterrupted run,
expressed both in the raw metric and as percentage points of the gain
fraction that the a posteriori table quotes.

Determinism gate passed: every re-run reproduces its scored
counterpart to within 1e-6 relative on all three quantities.

| case | mode | snapshots | E_U whole | pts | E_U recirc | pts | reattachment (h) | pts | monotone |
|---|---|---|---|---|---|---|---|---|---|
| PH-a05 | coupled | 8 | 5.55e-03 | 32.26 | 6.08e-02 | 81.92 | 9.73e-03 | 20.64 | no |
| PH-a05 | frozen300 | 8 | 8.63e-07 | 0.01 | 1.09e-06 | 0.00 | 1.01e-07 | 0.00 | no |
| PH-a08 | coupled | 8 | 1.81e-04 | 0.43 | 3.49e-05 | 0.03 | 2.83e-04 | 0.20 | yes |
| PH-a08 | frozen300 | 8 | 4.83e-06 | 0.01 | 3.23e-05 | 0.03 | 1.84e-05 | 0.01 | yes |
| PH-a10 | coupled | 8 | 1.72e-05 | 0.03 | 1.20e-04 | 0.04 | 4.86e-05 | 0.03 | yes |
| PH-a10 | frozen300 | 8 | 8.28e-06 | 0.01 | 7.72e-05 | 0.03 | 4.60e-05 | 0.02 | yes |
| PH-a12 | coupled | 8 | 5.27e-05 | 0.06 | 4.21e-04 | 0.12 | 2.87e-05 | 0.00 | yes |
| PH-a12 | frozen300 | 8 | 7.22e-06 | 0.01 | 1.06e-04 | 0.03 | 6.48e-05 | 0.00 | yes |
| PH-a15 | coupled | 8 | 2.27e-04 | 0.20 | 5.94e-04 | 0.13 | 5.32e-04 | 0.01 | yes |
| PH-a15 | frozen300 | 8 | 1.13e-05 | 0.01 | 1.79e-04 | 0.04 | 1.32e-04 | 0.00 | yes |
| PH-Re10595 | coupled | 8 | 9.89e-04 | 1.30 | 1.01e-03 | 0.33 | 3.31e-02 | 1.30 | no |
| PH-Re10595 | frozen300 | 8 | 9.14e-06 | 0.01 | 2.26e-04 | 0.07 | 7.91e-05 | 0.00 | yes |

Largest band anywhere in the matrix: PH-a05/coupled, 81.92 percentage points of gain fraction.

A monotone column means the tail is still creeping toward a
fixed point rather than oscillating around one, so the spread
is residual convergence, not a limit cycle.

## Backward-facing step

| case | mode | snapshots | E_prof | pts | E_prof,low | pts | E_Cf | pts | x_r error (H) | pts | monotone x_r | extend ITERS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BFS | coupled | 8 | 5.97e-06 | 0.04 | 8.69e-06 | 0.03 | 1.99e-04 | 0.33 | 5.56e-03 | -704.88 | no | yes |
| BFS | frozen300 | 8 | 7.92e-08 | 0.00 | 6.84e-09 | 0.00 | 4.84e-08 | 0.00 | 5.50e-08 | -0.01 | no | no |

The extend column applies the plan section 7 rule only to metrics whose gain is
quotable at all (headroom above the metric's resolution), plus the absolute
0.01 H rule on the reattachment position. Each row records which metrics were
considered and which were skipped.

