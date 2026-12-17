# Features

The seven features are ratios `eta = q / (|q| + |q*| + 1e-30)`, so each lies in
[-1, 1]. The single source is `src/openfoam/common/betaFeatures.H`;
`src/fiml/features.py` reimplements them in Python as a cross-check (tests in
`tests/test_features.py`).

With `S` and `Omega` the symmetric and skew parts of `grad U`, `y` the wall distance
(OpenFOAM's `yWall`) and `Stilda`, `fw` the standard Spalart-Allmaras functions:

| Feature | q | q* |
|---|---|---|
| eta1 | 0.5 (abs(Omega)^2 - abs(S)^2) | abs(S)^2 |
| eta2 | nuTilda | 100 nu |
| eta3 | sqrt(kProxy) y / nu, kProxy = nut magS / 0.31 | 50 |
| eta4 | Cb1 Stilda nuTilda (production) | Cw1 fw (nuTilda / y)^2 (destruction) |
| eta5 | U . grad p | abs(grad p) abs(U) |
| eta6 | U . (grad U . U) | abs(U)^2 magS |
| eta7 | abs(grad nuTilda) y / nuTilda | 1 |

Gradients of `U`, `p` and `nuTilda` are the ones OpenFOAM writes, so the Python and
C++ pipelines share one discrete operator. An approximate wall distance from a KD-tree
exists only as a flagged fallback; the training and deployment paths use `yWall`.

Feature ranges are checked on any run with `writeFeatures true` by
`tests/feature_range_check.py`.
