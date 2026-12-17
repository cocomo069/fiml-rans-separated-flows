# A posteriori matrix

Learned closure evaluated inside simpleFoam. Gain fraction is
`(E_base - E_ml) / (E_base - E_inv)`: 1.0 matches the inversion,
0.0 is no better than baseline SA, negative is worse.

Baseline and inversion numbers recomputed here agree with the
campaign JSON to within 1e-9 on all five cases.


## Whole-field E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0565 | 0.0393 | 0.0811 | -143.4 % | 0.0495 | 40.6 % |

## Recirculation-only E_U

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.3186 | 0.2444 | 0.7303 | -554.8 % | 0.3137 | 6.7 % |

## Reattachment error (h)

| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |
|---|---|---|---|---|---|---|
| PH-a05 | 0.0818 | 0.0347 | 0.0276 | 115.0 % | 0.0646 | 36.6 % |

## Separation topology and run status

| case | ref regions | base regions | inv regions | coupled regions | coupled iters | converged | frozen300 regions |
|---|---|---|---|---|---|---|---|
| PH-a05 | 2 | 3 | 3 | 2 | 6000 | False | 3 |
