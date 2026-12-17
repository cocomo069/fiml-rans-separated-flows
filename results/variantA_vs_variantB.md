# Variant A against variant B, a posteriori

Gains in percentage points; bands are the last-8-snapshot spreads in points.

Reattachment gains on the hills follow the project's single quotability rule (fiml.metrics.REATT_GAIN_MIN_HEADROOM, 0.5 h of headroom), the same rule the comparison and generalization tables apply, so a figure built from any of the three agrees with the others.

Rows read from a longer variant-A rerun, because the standard run is not steady at its stopping point:

- PH-a05 coupled: variant A at 6000 iterations (experiments/aposteriori_variant_a_ph-a05_6000/aposteriori_results.json), not 3000.

| case | mode | metric | B gain | B band | A gain | A band | A - B | B iters | A iters |
|---|---|---|---|---|---|---|---|---|---|
| PH-a05 | coupled | E_U whole | -213.7 | 0.84 | -143.4 | 1.73 | 70.4 | 3000 | 6000 |
| PH-a05 | coupled | E_U recirc | -663.8 | 2.48 | -554.8 | 4.05 | 109.0 | 3000 | 6000 |
| PH-a05 | coupled | reattachment | not quotable (reattachment headroom below 0.5 h) | 2.38 | not quotable (reattachment headroom below 0.5 h) | 0.66 | n/a | 3000 | 6000 |
| PH-a05 | frozen300 | E_U whole | 39.3 | 0.00 | 40.6 | 0.01 | 1.3 | 3000 | 3000 |
| PH-a05 | frozen300 | E_U recirc | -88.7 | 0.03 | 6.7 | 0.00 | 95.4 | 3000 | 3000 |
| PH-a05 | frozen300 | reattachment | not quotable (reattachment headroom below 0.5 h) | 0.05 | not quotable (reattachment headroom below 0.5 h) | 0.00 | n/a | 3000 | 3000 |
| PH-a08 | coupled | E_U whole | 66.0 | 0.15 | 50.5 | 0.43 | -15.6 | 3000 | 3000 |
| PH-a08 | coupled | E_U recirc | 128.3 | 0.03 | 48.6 | 0.03 | -79.6 | 3000 | 3000 |
| PH-a08 | coupled | reattachment | not quotable (reattachment headroom below 0.5 h) | 0.34 | not quotable (reattachment headroom below 0.5 h) | 0.20 | n/a | 3000 | 3000 |
| PH-a08 | frozen300 | E_U whole | 53.2 | 0.01 | 30.6 | 0.01 | -22.6 FLAG | 3000 | 3000 |
| PH-a08 | frozen300 | E_U recirc | 106.1 | 0.04 | 38.0 | 0.03 | -68.0 | 3000 | 3000 |
| PH-a08 | frozen300 | reattachment | not quotable (reattachment headroom below 0.5 h) | 0.03 | not quotable (reattachment headroom below 0.5 h) | 0.01 | n/a | 3000 | 3000 |
| PH-a10 | coupled | E_U whole | 65.1 | 0.35 | 37.8 | 0.03 | -27.4 | 3000 | 3000 |
| PH-a10 | coupled | E_U recirc | 77.0 | 0.15 | 31.9 | 0.04 | -45.1 | 3000 | 3000 |
| PH-a10 | coupled | reattachment | not quotable (reattachment headroom below 0.5 h) | 0.25 | not quotable (reattachment headroom below 0.5 h) | 0.03 | n/a | 3000 | 3000 |
| PH-a10 | frozen300 | E_U whole | 51.7 | 0.02 | 29.0 | 0.01 | -22.8 FLAG | 3000 | 3000 |
| PH-a10 | frozen300 | E_U recirc | 56.0 | 0.06 | 30.7 | 0.03 | -25.3 | 3000 | 3000 |
| PH-a10 | frozen300 | reattachment | not quotable (reattachment headroom below 0.5 h) | 0.03 | not quotable (reattachment headroom below 0.5 h) | 0.02 | n/a | 3000 | 3000 |
| PH-a12 | coupled | E_U whole | 56.1 | 0.35 | 32.2 | 0.06 | -23.9 | 3000 | 3000 |
| PH-a12 | coupled | E_U recirc | 66.9 | 0.13 | 36.2 | 0.12 | -30.7 | 3000 | 3000 |
| PH-a12 | coupled | reattachment | 5.9 | 0.02 | 2.5 | 0.00 | -3.4 | 3000 | 3000 |
| PH-a12 | frozen300 | E_U whole | 45.8 | 0.02 | 23.5 | 0.01 | -22.3 FLAG | 3000 | 3000 |
| PH-a12 | frozen300 | E_U recirc | 49.8 | 0.08 | 34.4 | 0.03 | -15.3 | 3000 | 3000 |
| PH-a12 | frozen300 | reattachment | 5.1 | 0.00 | 1.9 | 0.00 | -3.3 | 3000 | 3000 |
| PH-a15 | coupled | E_U whole | 64.7 | 4.22 | 26.3 | 0.20 | -38.4 | 3000 | 3000 |
| PH-a15 | coupled | E_U recirc | 77.1 | 1.36 | 30.5 | 0.13 | -46.6 | 3000 | 3000 |
| PH-a15 | coupled | reattachment | 72.0 | 1.19 | 1.9 | 0.01 | -70.1 | 3000 | 3000 |
| PH-a15 | frozen300 | E_U whole | 48.4 | 0.02 | 18.5 | 0.01 | -29.8 FLAG | 3000 | 3000 |
| PH-a15 | frozen300 | E_U recirc | 55.2 | 0.16 | 33.9 | 0.04 | -21.2 | 3000 | 3000 |
| PH-a15 | frozen300 | reattachment | 57.8 | 0.06 | 1.2 | 0.00 | -56.6 | 3000 | 3000 |
| PH-Re10595 | coupled | E_U whole | 59.9 | 0.16 | 65.4 | 1.30 | 5.5 | 3000 | 3000 |
| PH-Re10595 | coupled | E_U recirc | -13.8 | 0.47 | 6.5 | 0.33 | 20.3 | 3000 | 3000 |
| PH-Re10595 | coupled | reattachment | 116.3 | 0.26 | 112.7 | 1.30 | -3.6 | 3000 | 3000 |
| PH-Re10595 | frozen300 | E_U whole | 61.5 | 0.02 | 36.0 | 0.01 | -25.5 FLAG | 3000 | 3000 |
| PH-Re10595 | frozen300 | E_U recirc | 51.2 | 0.09 | 11.0 | 0.07 | -40.2 | 3000 | 3000 |
| PH-Re10595 | frozen300 | reattachment | 7.8 | 0.01 | 3.9 | 0.00 | -3.9 | 3000 | 3000 |
| BFS | coupled | E_prof | not meaningful (headroom below resolution) | 0.01 | not meaningful (headroom below resolution) | 0.04 | n/a | 6000 | 9000 |
| BFS | coupled | E_prof_low | not meaningful (headroom below resolution) | 0.00 | not meaningful (headroom below resolution) | 0.03 | n/a | 6000 | 9000 |
| BFS | coupled | x_r_error | not meaningful (headroom below resolution) | -2.71 | not meaningful (headroom below resolution) | -704.88 | n/a | 6000 | 9000 |
| BFS | coupled | E_cf | -345.0 % | 0.01 | -314.9 % | 0.33 | 30.1 | 6000 | 9000 |
| BFS | frozen300 | E_prof | not meaningful (headroom below resolution) | 0.00 | not meaningful (headroom below resolution) | 0.00 | n/a | 6000 | 9000 |
| BFS | frozen300 | E_prof_low | not meaningful (headroom below resolution) | 0.00 | not meaningful (headroom below resolution) | 0.00 | n/a | 6000 | 9000 |
| BFS | frozen300 | x_r_error | not meaningful (headroom below resolution) | -0.56 | not meaningful (headroom below resolution) | -0.01 | n/a | 6000 | 9000 |
| BFS | frozen300 | E_cf | -499.5 % | 0.00 | -35.2 % | 0.00 | 464.3 | 6000 | 9000 |

Flagged hills (frozen300 whole-field gain drop above 5 points): ['PH-Re10595', 'PH-a08', 'PH-a10', 'PH-a12', 'PH-a15']

