# A posteriori matrix

Learned closure evaluated inside simpleFoam. Gain fraction is
`(E_base - E_ml) / (E_base - E_inv)`: 1.0 matches the inversion,
0.0 is no better than baseline SA, negative is worse.

Baseline and inversion numbers recomputed here agree with the
campaign JSON to within 1e-9 on all five cases.


## Whole-field E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0565 | 0.0393 | 0.0932 | -213.7 % | 0.0497 | 39.3 % |
| PH-a08 | 0.0791 | 0.0369 | 0.0512 | 66.0 % | 0.0566 | 53.2 % |
| PH-a10 | 0.0964 | 0.0379 | 0.0583 | 65.1 % | 0.0661 | 51.7 % |
| PH-a12 | 0.1232 | 0.0407 | 0.0770 | 56.1 % | 0.0854 | 45.8 % |
| PH-a15 | 0.1518 | 0.0408 | 0.0800 | 64.7 % | 0.0981 | 48.4 % |
| PH-Re10595 | 0.1175 | 0.0415 | 0.0720 | 59.9 % | 0.0708 | 61.5 % |

## Recirculation-only E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.3186 | 0.2444 | 0.8112 | -663.8 % | 0.3845 | -88.7 % |
| PH-a08 | 0.3841 | 0.2791 | 0.2494 | 128.3 % | 0.2727 | 106.1 % |
| PH-a10 | 0.5455 | 0.2667 | 0.3309 | 77.0 % | 0.3895 | 56.0 % |
| PH-a12 | 0.6423 | 0.2978 | 0.4117 | 66.9 % | 0.4708 | 49.8 % |
| PH-a15 | 0.8316 | 0.3834 | 0.4863 | 77.1 % | 0.5843 | 55.2 % |
| PH-Re10595 | 0.4756 | 0.1651 | 0.5185 | -13.8 % | 0.3167 | 51.2 % |

## Reattachment error (h)

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0818 | 0.0347 | 0.0338 | 102.0 % | 0.0270 | 116.3 % |
| PH-a08 | 2.1216 | 1.9798 | 2.0112 | 77.9 % | 2.0403 | 57.3 % |
| PH-a10 | 3.0633 | 2.8709 | 2.9142 | 77.5 % | 2.9490 | 59.4 % |
| PH-a12 | 3.6280 | 0.6230 | 3.4508 | 5.9 % | 3.4734 | 5.1 % |
| PH-a15 | 4.5308 | 0.3894 | 1.5483 | 72.0 % | 2.1389 | 57.8 % |
| PH-Re10595 | 2.9621 | 0.4226 | 0.0092 | 116.3 % | 2.7646 | 7.8 % |

## Separation topology and run status

| case | ref regions | base regions | inv regions | coupled regions | coupled iters | converged | frozen300 regions |
|---|---|---|---|---|---|---|---|
| PH-a05 | 2 | 3 | 3 | 2 | 3000 | False | 3 |
| PH-a08 | 2 | 2 | 1 | 2 | 3000 | False | 2 |
| PH-a10 | 2 | 1 | 1 | 1 | 3000 | False | 1 |
| PH-a12 | 1 | 1 | 2 | 1 | 3000 | False | 1 |
| PH-a15 | 1 | 1 | 2 | 2 | 3000 | False | 2 |
| PH-Re10595 | 1 | 1 | 2 | 2 | 3000 | False | 1 |

## Backward-facing step (BFS): section 3 metrics

Gain quoted only when the headroom exceeds the resolution (noise floor, 0.10 H, Cf error bar). Points: 112 profile, 68 at y/H <= 1.5, 12 with u_exp < 0, 13 Cf; window 9406 cells.

| metric | baseline | inversion | headroom | resolution | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|---|---|
| E_prof | 0.0667 | 0.0502 | 0.0165 | 0.0376 | 0.1302 | not meaningful (headroom below resolution) | 0.1619 | not meaningful (headroom below resolution) |
| E_prof_low | 0.1036 | 0.0732 | 0.0304 | 0.0488 | 0.2105 | not meaningful (headroom below resolution) | 0.2611 | not meaningful (headroom below resolution) |
| x_r_error | 0.2511 | 0.2519 | -0.0008 | 0.1000 | 2.3853 | not meaningful (headroom below resolution) | 2.8499 | not meaningful (headroom below resolution) |
| E_cf | 0.2734 | 0.2131 | 0.0603 | 0.0582 | 0.4814 | -345.0 % | 0.5745 | -499.5 % |

| run | x_r/H | inside 6.16 to 6.36 | regions | D_U window | own U_ref |
|---|---|---|---|---|---|
| baseline | 6.0089 | False | 1 | 0.0199 | 1.064904 |
| inversion | 6.0081 | False | 1 | 0.0000 | 1.064945 |
| ML coupled | 3.8747 | False | 1 | 0.0677 | 1.062385 |
| ML frozen300 | 3.4101 | False | 1 | 0.0877 | 1.061624 |
