# A posteriori matrix

Learned closure evaluated inside simpleFoam. Gain fraction is
`(E_base - E_ml) / (E_base - E_inv)`: 1.0 matches the inversion,
0.0 is no better than baseline SA, negative is worse.

Baseline and inversion numbers recomputed here agree with the
campaign JSON to within 1e-9 on all five cases.


## Whole-field E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0565 | 0.0393 | 0.0577 | -7.1 % | 0.0582 | -9.8 % |
| PH-a08 | 0.0791 | 0.0369 | 0.0446 | 81.8 % | 0.0446 | 81.8 % |
| PH-a10 | 0.0964 | 0.0379 | 0.0456 | 86.7 % | 0.0447 | 88.3 % |
| PH-a12 | 0.1232 | 0.0407 | 0.0548 | 82.9 % | 0.0536 | 84.5 % |
| PH-a15 | 0.1518 | 0.0408 | 0.0760 | 68.3 % | 0.0728 | 71.1 % |
| PH-Re10595 | 0.1175 | 0.0415 | 0.0705 | 61.8 % | 0.0699 | 62.6 % |

## Recirculation-only E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.3186 | 0.2444 | 0.4916 | -233.1 % | 0.5003 | -244.9 % |
| PH-a08 | 0.3841 | 0.2791 | 0.3237 | 57.5 % | 0.2950 | 84.9 % |
| PH-a10 | 0.5455 | 0.2667 | 0.3087 | 84.9 % | 0.2951 | 89.8 % |
| PH-a12 | 0.6423 | 0.2978 | 0.3311 | 90.3 % | 0.3970 | 71.2 % |
| PH-a15 | 0.8316 | 0.3834 | 0.4028 | 95.7 % | 0.3159 | 115.1 % |
| PH-Re10595 | 0.4756 | 0.1651 | 0.4135 | 20.0 % | 0.3932 | 26.5 % |

## Reattachment error (h)

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0818 | 0.0347 | 0.0058 | 161.4 % | 0.0101 | 152.1 % |
| PH-a08 | 2.1216 | 1.9798 | 1.9958 | 88.8 % | 2.0059 | 81.6 % |
| PH-a10 | 3.0633 | 2.8709 | 2.8882 | 91.0 % | 2.9120 | 78.6 % |
| PH-a12 | 3.6280 | 0.6230 | 1.3116 | 77.1 % | 3.4354 | 6.4 % |
| PH-a15 | 4.5308 | 0.3894 | 1.7200 | 67.9 % | 1.4556 | 74.3 % |
| PH-Re10595 | 2.9621 | 0.4226 | 2.7615 | 7.9 % | 2.7938 | 6.6 % |

## Separation topology and run status

| case | ref regions | base regions | inv regions | coupled regions | coupled iters | converged | frozen300 regions |
|---|---|---|---|---|---|---|---|
| PH-a05 | 2 | 3 | 3 | 3 | 3000 | False | 3 |
| PH-a08 | 2 | 2 | 1 | 1 | 3000 | False | 1 |
| PH-a10 | 2 | 1 | 1 | 1 | 3000 | False | 1 |
| PH-a12 | 1 | 1 | 2 | 2 | 3000 | False | 1 |
| PH-a15 | 1 | 1 | 2 | 2 | 3000 | False | 2 |
| PH-Re10595 | 1 | 1 | 2 | 1 | 3000 | False | 1 |
