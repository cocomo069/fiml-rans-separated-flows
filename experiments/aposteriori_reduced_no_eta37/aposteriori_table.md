# A posteriori matrix

Learned closure evaluated inside simpleFoam. Gain fraction is
`(E_base - E_ml) / (E_base - E_inv)`: 1.0 matches the inversion,
0.0 is no better than baseline SA, negative is worse.

Baseline and inversion numbers recomputed here agree with the
campaign JSON to within 1e-9 on all five cases.


## Whole-field E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0565 | 0.0393 | 0.0509 | 32.2 % | 0.0492 | 42.4 % |
| PH-a08 | 0.0791 | 0.0369 | 0.0656 | 31.9 % | 0.0627 | 38.9 % |
| PH-a10 | 0.0964 | 0.0379 | 0.0746 | 37.1 % | 0.0732 | 39.6 % |
| PH-a12 | 0.1232 | 0.0407 | 0.0942 | 35.1 % | 0.0961 | 32.9 % |
| PH-a15 | 0.1518 | 0.0408 | 0.1124 | 35.5 % | 0.1147 | 33.4 % |
| PH-Re10595 | 0.1175 | 0.0415 | 0.0842 | 43.8 % | 0.0695 | 63.1 % |

## Recirculation-only E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.3186 | 0.2444 | 0.3756 | -76.9 % | 0.3646 | -62.0 % |
| PH-a08 | 0.3841 | 0.2791 | 0.2699 | 108.8 % | 0.2638 | 114.5 % |
| PH-a10 | 0.5455 | 0.2667 | 0.3362 | 75.1 % | 0.3690 | 63.3 % |
| PH-a12 | 0.6423 | 0.2978 | 0.3952 | 71.7 % | 0.4559 | 54.1 % |
| PH-a15 | 0.8316 | 0.3834 | 0.5338 | 66.5 % | 0.6145 | 48.4 % |
| PH-Re10595 | 0.4756 | 0.1651 | 0.7221 | -79.4 % | 0.4118 | 20.5 % |

## Reattachment error (h)

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0818 | 0.0347 | 0.0819 | -0.2 % | 0.0768 | 10.6 % |
| PH-a08 | 2.1216 | 1.9798 | 2.1329 | -8.0 % | 2.1258 | -3.0 % |
| PH-a10 | 3.0633 | 2.8709 | 3.0506 | 6.6 % | 3.0510 | 6.4 % |
| PH-a12 | 3.6280 | 0.6230 | 3.5935 | 1.1 % | 3.6004 | 0.9 % |
| PH-a15 | 4.5308 | 0.3894 | 4.4585 | 1.7 % | 4.4509 | 1.9 % |
| PH-Re10595 | 2.9621 | 0.4226 | 0.4826 | 97.6 % | 2.7665 | 7.7 % |

## Separation topology and run status

| case | ref regions | base regions | inv regions | coupled regions | coupled iters | converged | frozen300 regions |
|---|---|---|---|---|---|---|---|
| PH-a05 | 2 | 3 | 3 | 3 | 3000 | False | 3 |
| PH-a08 | 2 | 2 | 1 | 2 | 3000 | False | 2 |
| PH-a10 | 2 | 1 | 1 | 1 | 3000 | False | 1 |
| PH-a12 | 1 | 1 | 2 | 1 | 3000 | False | 1 |
| PH-a15 | 1 | 1 | 2 | 1 | 3000 | False | 1 |
| PH-Re10595 | 1 | 1 | 2 | 2 | 3000 | False | 1 |
