#!/usr/bin/env python3
"""Acceptance gate for the SpaRTA reimplementation, and the SpaRTA rows of the comparison.

    python scripts/sparta_gate.py <baseline SST case> <corrected case> [<corrected case> ...]

WHAT THE PUBLISHED STUDY REPORTS
----------------------
Table 2 of Schmelzer, Dwight and Cinnella (2020) gives, per model and test case, the
"mean-squared error of velocity" normalised by that of baseline k-omega SST,
eps(U)/eps(U^o). For M(1) on PH10595 it is 0.22287. The paper does not say whether
the mean is over cells or weighted by cell volume, nor whether "velocity" is the
vector or the streamwise component (Figure 7 labels it "U").

WHAT IS COMPUTED HERE
---------------------
All cases share one mesh and one reference field (the case's reference/UDNS, the LES
interpolated onto this mesh), so for each corrected case:

  ratio_cell   = mean_i |U_i - Uref_i|^2          / mean_i |U0_i - Uref_i|^2
  ratio_volume = sum_i V_i |U_i - Uref_i|^2        / sum_i V_i |U0_i - Uref_i|^2

with U0 the baseline SST velocity. The volume-weighted ratio is exactly
(E_U / E_U0)^2 with the campaign's fiml.metrics.E_U, since that metric's
normalisation cancels. Both use the full velocity vector. The same two ratios for
the streamwise component alone are reported as a diagnostic and do not enter the gate.

GATE: M(1) passes only if ratio_cell and ratio_volume are both in [0.16, 0.29].
Pass --gate-model <case name> to say which corrected case is M(1).

Also written per case: E_U (campaign metric), and the steadiness flag of the time
used (the time must be the latest written; nothing here judges steadiness, which is
done beforehand by snapshot comparison).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import read_field, read_cell_volumes, latest_time  # noqa: E402

GATE = (0.16, 0.29)
PUBLISHED = {"M1": 0.22287, "M2": 0.38867, "M3": 0.22744}


def load_U(case: Path, n: int):
    t = latest_time(case)
    return t, read_field(case / t / "U", n_cells=n).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("corrected", nargs="+")
    ap.add_argument("--reference", default=None,
                    help="reference velocity field; default <baseline>/reference/UDNS, "
                         "else cases/periodic_hills/PH-Re10595/reference/UDNS")
    ap.add_argument("--gate-model", default=None, help="name of the corrected case that is M(1)")
    ap.add_argument("--out", default=str(R / "results" / "sparta_gate_re10595.json"))
    a = ap.parse_args()

    base = Path(a.baseline)
    ref = Path(a.reference) if a.reference else base / "reference" / "UDNS"
    if not ref.exists():
        ref = R / "cases" / "periodic_hills" / "PH-Re10595" / "reference" / "UDNS"
    V = read_cell_volumes(base)
    n = V.shape[0]
    Uref = read_field(ref, n_cells=n).values
    tb, U0 = load_U(base, n)

    def errs(U):
        d2 = np.sum((U - Uref) ** 2, axis=1)
        dx2 = (U[:, 0] - Uref[:, 0]) ** 2
        return d2, dx2

    d2_0, dx2_0 = errs(U0)
    ref2 = np.sum(Uref ** 2, axis=1)
    E_U0 = float(np.sqrt(np.sum(V * d2_0) / np.sum(V * ref2)))

    out = dict(baseline=str(base), baseline_time=tb, reference=str(ref), n_cells=n,
               baseline_E_U=E_U0, gate_band=GATE, published_ratios_PH10595=PUBLISHED,
               cases={})
    for c in a.corrected:
        cp = Path(c)
        if read_cell_volumes(cp).shape[0] != n:
            raise SystemExit("mesh mismatch: %s" % cp)
        t, U = load_U(cp, n)
        if not np.all(np.isfinite(U)):
            raise SystemExit("non-finite velocity in %s/%s" % (cp, t))
        d2, dx2 = errs(U)
        rec = dict(
            time=t,
            E_U=float(np.sqrt(np.sum(V * d2) / np.sum(V * ref2))),
            ratio_cell=float(np.mean(d2) / np.mean(d2_0)),
            ratio_volume=float(np.sum(V * d2) / np.sum(V * d2_0)),
            diagnostic_streamwise_ratio_cell=float(np.mean(dx2) / np.mean(dx2_0)),
            diagnostic_streamwise_ratio_volume=float(np.sum(V * dx2) / np.sum(V * dx2_0)),
        )
        out["cases"][cp.name] = rec

    if a.gate_model:
        g = out["cases"].get(a.gate_model)
        if g is None:
            raise SystemExit("gate model %s not among corrected cases" % a.gate_model)
        inb = lambda r: GATE[0] <= r <= GATE[1]  # noqa: E731
        out["gate"] = dict(model=a.gate_model, ratio_cell=g["ratio_cell"], ratio_volume=g["ratio_volume"],
                           passed=bool(inb(g["ratio_cell"]) and inb(g["ratio_volume"])))

    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    if "gate" in out:
        print("\nGATE %s: %s" % (out["gate"]["model"], "PASS" if out["gate"]["passed"] else "FAIL"))


if __name__ == "__main__":
    main()
