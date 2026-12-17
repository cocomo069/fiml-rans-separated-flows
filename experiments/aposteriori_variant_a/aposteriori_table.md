# A posteriori matrix

Learned closure evaluated inside simpleFoam. Gain fraction is
`(E_base - E_ml) / (E_base - E_inv)`: 1.0 matches the inversion,
0.0 is no better than baseline SA, negative is worse.

Baseline and inversion numbers recomputed here agree with the
campaign JSON to within 1e-9 on all five cases.


## Whole-field E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0565 | 0.0393 | 0.0624 | -34.3 % | 0.0495 | 40.6 % |
| PH-a08 | 0.0791 | 0.0369 | 0.0578 | 50.5 % | 0.0662 | 30.6 % |
| PH-a10 | 0.0964 | 0.0379 | 0.0743 | 37.8 % | 0.0794 | 29.0 % |
| PH-a12 | 0.1232 | 0.0407 | 0.0966 | 32.2 % | 0.1038 | 23.5 % |
| PH-a15 | 0.1518 | 0.0408 | 0.1226 | 26.3 % | 0.1312 | 18.5 % |
| PH-Re10595 | 0.1175 | 0.0415 | 0.0678 | 65.4 % | 0.0902 | 36.0 % |

## Recirculation-only E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.3186 | 0.2444 | 0.5416 | -300.6 % | 0.3137 | 6.7 % |
| PH-a08 | 0.3841 | 0.2791 | 0.3330 | 48.6 % | 0.3441 | 38.0 % |
| PH-a10 | 0.5455 | 0.2667 | 0.4566 | 31.9 % | 0.4600 | 30.7 % |
| PH-a12 | 0.6423 | 0.2978 | 0.5174 | 36.2 % | 0.5237 | 34.4 % |
| PH-a15 | 0.8316 | 0.3834 | 0.6951 | 30.5 % | 0.6795 | 33.9 % |
| PH-Re10595 | 0.4756 | 0.1651 | 0.4555 | 6.5 % | 0.4415 | 11.0 % |

## Reattachment error (h)

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0818 | 0.0347 | 0.0025 | 168.2 % | 0.0646 | 36.6 % |
| PH-a08 | 2.1216 | 1.9798 | 2.0673 | 38.3 % | 2.0881 | 23.6 % |
| PH-a10 | 3.0633 | 2.8709 | 3.0041 | 30.8 % | 3.0166 | 24.3 % |
| PH-a12 | 3.6280 | 0.6230 | 3.5533 | 2.5 % | 3.5716 | 1.9 % |
| PH-a15 | 4.5308 | 0.3894 | 4.4534 | 1.9 % | 4.4812 | 1.2 % |
| PH-Re10595 | 2.9621 | 0.4226 | 0.1004 | 112.7 % | 2.8643 | 3.9 % |

## Separation topology and run status

| case | ref regions | base regions | inv regions | coupled regions | coupled iters | converged | frozen300 regions |
|---|---|---|---|---|---|---|---|
| PH-a05 | 2 | 3 | 3 | 3 | 3000 | False | 3 |
| PH-a08 | 2 | 2 | 1 | 2 | 3000 | False | 2 |
| PH-a10 | 2 | 1 | 1 | 1 | 3000 | False | 1 |
| PH-a12 | 1 | 1 | 2 | 1 | 3000 | False | 1 |
| PH-a15 | 1 | 1 | 2 | 1 | 3000 | False | 1 |
| PH-Re10595 | 1 | 1 | 2 | 2 | 3000 | False | 1 |

## Backward-facing step (BFS): section 3 metrics

Gain quoted only when the headroom exceeds the resolution (noise floor, 0.10 H, Cf error bar). Points: 112 profile, 68 at y/H <= 1.5, 12 with u_exp < 0, 13 Cf; window 9406 cells.

| metric | baseline | inversion | headroom | resolution | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|---|---|
| E_prof | 0.0667 | 0.0502 | 0.0165 | 0.0376 | 0.1558 | not meaningful (headroom below resolution) | 0.0722 | not meaningful (headroom below resolution) |
| E_prof_low | 0.1036 | 0.0732 | 0.0304 | 0.0488 | 0.2547 | not meaningful (headroom below resolution) | 0.1148 | not meaningful (headroom below resolution) |
| x_r_error | 0.2511 | 0.2519 | -0.0008 | 0.1000 | 3.0082 | not meaningful (headroom below resolution) | 1.0837 | not meaningful (headroom below resolution) |
| E_cf | 0.2734 | 0.2131 | 0.0603 | 0.0582 | 0.4632 | -314.9 % | 0.2946 | -35.2 % |

| run | x_r/H | inside 6.16 to 6.36 | regions | D_U window | own U_ref |
|---|---|---|---|---|---|
| baseline | 6.0089 | False | 1 | 0.0199 | 1.064904 |
| inversion | 6.0081 | False | 1 | 0.0000 | 1.064945 |
| ML coupled | 3.2518 | False | 1 | 0.0791 | 1.057055 |
| ML frozen300 | 5.1763 | False | 1 | 0.0283 | 1.057776 |
