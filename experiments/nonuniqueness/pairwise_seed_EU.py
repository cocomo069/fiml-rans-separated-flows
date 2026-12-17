#!/usr/bin/env python
"""nonuniqueness/pairwise_seed_EU.py -- the measurement that turns "the
recovered fields differ" into "the fields differ while the flows they
produce do not". Computes E_U between the three seeds' own
frozen-beta velocity solutions, pairwise, whole field and recirculation-
restricted, using the SAME normalized-RMS form as fiml.metrics.E_U but with
one seed's solved field standing in for the reference instead of DNS.

Seed 1 is the campaign's own PH-a10 inversion (results/beta_inv/PH-a10,
frozen U at experiments/campaign/runs/PH-a10/frozen/2000/U). Seeds 2 and
3 are the nonuniqueness runs (results/beta_inv_variants/seed2,3/U).

Run once both seed2 and seed3 have completed.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

FIML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FIML_ROOT / "src"))

from fiml.io import read_field, read_cell_volumes, latest_time  # noqa: E402

CASE_DIR = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"
RESULTS_DIR = FIML_ROOT / "results"

SEED_U_PATHS = {
    1: FIML_ROOT / "experiments" / "campaign" / "runs" / "PH-a10" / "frozen" / "2000" / "U",
    2: RESULTS_DIR / "beta_inv_variants" / "seed2" / "U",
    3: RESULTS_DIR / "beta_inv_variants" / "seed3" / "U",
}


def normalized_rms(U_a: np.ndarray, U_b: np.ndarray, V: np.ndarray, mask: np.ndarray) -> float:
    """sqrt( sum_i V_i |Ua_i - Ub_i|^2 / sum_i V_i |Ub_i|^2 ), restricted to
    `mask`. Symmetric in the numerator, not in the denominator (same
    convention as fiml.metrics.E_U, which always normalizes by the
    "reference" argument); b is the reference field with a symmetric second
    normalized_rms(b, a, ...) call reported alongside so the asymmetry is
    visible rather than hidden."""
    if not np.any(mask):
        return float("nan")
    diff2 = np.sum((U_a[mask] - U_b[mask]) ** 2, axis=1)
    ref2 = np.sum(U_b[mask] ** 2, axis=1)
    denom = np.sum(V[mask] * ref2)
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(np.sum(V[mask] * diff2) / denom))


def main() -> None:
    n_cells = read_cell_volumes(CASE_DIR).shape[0]
    V = read_cell_volumes(CASE_DIR)
    restart_time = latest_time(CASE_DIR)
    Uref = read_field(CASE_DIR / "reference" / "UDNS", n_cells=n_cells).values
    recirc_mask = Uref[:, 0] < 0.0
    whole_mask = np.ones(n_cells, dtype=bool)

    missing = [s for s, p in SEED_U_PATHS.items() if not p.exists()]
    if missing:
        print(f"missing frozen U for seed(s) {missing}; run those variants first.")
        sys.exit(1)

    U = {s: read_field(p, n_cells=n_cells).values for s, p in SEED_U_PATHS.items()}

    rows = []
    for i, j in [(1, 2), (1, 3), (2, 3)]:
        row = {
            "seed_a": i, "seed_b": j,
            "E_U_whole_a_vs_b": normalized_rms(U[i], U[j], V, whole_mask),
            "E_U_whole_b_vs_a": normalized_rms(U[j], U[i], V, whole_mask),
            "E_U_recirc_a_vs_b": normalized_rms(U[i], U[j], V, recirc_mask),
            "E_U_recirc_b_vs_a": normalized_rms(U[j], U[i], V, recirc_mask),
        }
        rows.append(row)
        print(json.dumps(row, indent=2))

    out_csv = RESULTS_DIR / "nonuniqueness_seed_pairwise_EU.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {out_csv}")

    out_json = RESULTS_DIR / "nonuniqueness_seed_pairwise_EU.json"
    out_json.write_text(json.dumps(rows, indent=2))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
