# A posteriori steadiness: error bars measured inside the runs

Peak-to-peak spread across the last snapshots of one uninterrupted run,
expressed both in the raw metric and as percentage points of the gain
fraction that the a posteriori table quotes.

Determinism gate passed: every re-run reproduces its scored
counterpart to within 1e-6 relative on all three quantities.

| case | mode | snapshots | E_U whole | pts | E_U recirc | pts | reattachment (h) | pts | monotone |
|---|---|---|---|---|---|---|---|---|---|
| PH-a05 | coupled | 8 | 1.17e-06 | 0.01 | 1.80e-05 | 0.02 | 2.58e-06 | 0.01 | no |
| PH-a05 | frozen300 | 8 | 1.47e-06 | 0.01 | 2.29e-05 | 0.03 | 5.64e-06 | 0.01 | yes |
| PH-a08 | coupled | 8 | 2.29e-05 | 0.05 | 6.51e-05 | 0.06 | 3.63e-05 | 0.03 | yes |
| PH-a08 | frozen300 | 8 | 6.99e-06 | 0.02 | 5.84e-05 | 0.06 | 2.71e-05 | 0.02 | yes |
| PH-a10 | coupled | 8 | 5.40e-05 | 0.09 | 7.10e-04 | 0.25 | 1.50e-03 | 0.78 | yes |
| PH-a10 | frozen300 | 8 | 1.45e-05 | 0.02 | 1.70e-05 | 0.01 | 2.37e-05 | 0.01 | no |
| PH-a12 | coupled | 8 | 3.23e-05 | 0.04 | 1.70e-04 | 0.05 | 2.03e-03 | 0.07 | no |
| PH-a12 | frozen300 | 8 | 2.59e-05 | 0.03 | 1.73e-04 | 0.05 | 3.94e-05 | 0.00 | no |
| PH-a15 | coupled | 8 | 1.89e-04 | 0.17 | 2.01e-04 | 0.04 | 3.11e-03 | 0.08 | yes |
| PH-a15 | frozen300 | 8 | 7.50e-06 | 0.01 | 6.22e-05 | 0.01 | 7.98e-04 | 0.02 | yes |
| PH-Re10595 | coupled | 8 | 4.68e-04 | 0.62 | 3.24e-03 | 1.04 | 2.96e-04 | 0.01 | no |
| PH-Re10595 | frozen300 | 8 | 1.42e-05 | 0.02 | 9.36e-05 | 0.03 | 8.23e-05 | 0.00 | no |

Largest band anywhere in the matrix: PH-Re10595/coupled, 1.04 percentage points of gain fraction.

A monotone column means the tail is still creeping toward a
fixed point rather than oscillating around one, so the spread
is residual convergence, not a limit cycle.
