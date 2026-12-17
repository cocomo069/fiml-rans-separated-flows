# A posteriori steadiness: error bars measured inside the runs

Peak-to-peak spread across the last snapshots of one uninterrupted run,
expressed both in the raw metric and as percentage points of the gain
fraction that the a posteriori table quotes.

Determinism gate passed: every re-run reproduces its scored
counterpart to within 1e-6 relative on all three quantities.

| case | mode | snapshots | E_U whole | pts | E_U recirc | pts | reattachment (h) | pts | monotone |
|---|---|---|---|---|---|---|---|---|---|
| PH-a05 | coupled | 8 | 2.97e-04 | 1.73 | 3.01e-03 | 4.05 | 3.09e-04 | 0.66 | yes |
| PH-a05 | frozen300 | 8 | 4.31e-08 | 0.00 | 2.04e-08 | 0.00 | 9.69e-08 | 0.00 | no |

Largest band anywhere in the matrix: PH-a05/coupled, 4.05 percentage points of gain fraction.

A monotone column means the tail is still creeping toward a
fixed point rather than oscillating around one, so the spread
is residual convergence, not a limit cycle.
