#!/usr/bin/env python3
"""Build results/baseline_table.csv: the reference point every later result is measured against.

For every periodic hill case this records, for both the reference field and the
converged Spalart-Allmaras baseline, the separation and reattachment locations,
the recirculation bubble area, and the whole-field velocity and Reynolds shear
stress errors.

Both columns are computed by the same code from fields on the same mesh, so the
comparison carries no interpolation error and no difference of definition. The
reference reattachment is therefore a check on the whole pipeline: it should come
out near the published value of about 4.7 hill heights for this case.
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

from fiml import io as fio
from fiml import metrics


def crossings(x, s):
    """Sign changes of s along ascending x, linearly interpolated, tagged with
    direction. Returns a list of (x, kind) with kind in {sep, reatt}."""
    out = []
    for i in range(len(s) - 1):
        if s[i] == 0 or s[i + 1] == 0:
            continue
        if np.sign(s[i]) != np.sign(s[i + 1]):
            t = -s[i] / (s[i + 1] - s[i])
            out.append((x[i] + t * (x[i + 1] - x[i]),
                        "sep" if s[i] > 0 else "reatt"))
    return out


def wall_crossings_from_velocity(case, values):
    """Separation and reattachment from the sign of the streamwise velocity in
    the cell adjacent to each lower wall face.

    Used for the reference field, which has no wall shear stress written, and as
    the sign-convention-free cross-check on the baseline.
    """
    centres, _ = fio.patch_face_geometry(case, "bottomWall")
    cells = fio.boundary_face_owner_cells(case, "bottomWall")
    order = np.argsort(centres[:, 0])
    x = centres[order, 0]
    ux = values[cells[order], 0]
    return x, ux, crossings(x, ux)


def bubble_area_from(case, U, V, thickness):
    return float(V[U[:, 0] < 0].sum() / thickness)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=os.path.expanduser("~/fiml/cases/periodic_hills"))
    ap.add_argument("--out", default=os.path.expanduser("~/fiml/results/baseline_table.csv"))
    args = ap.parse_args()

    rows = []
    for case in sorted(glob.glob(os.path.join(args.cases, "PH-*"))):
        name = os.path.basename(case)
        meta = json.load(open(os.path.join(case, "case.json")))
        t = fio.latest_time(case)

        U = fio.read_field(os.path.join(case, t, "U")).values
        Uref = fio.read_field(os.path.join(case, "reference", "UDNS")).values
        V = fio.read_cell_volumes(case)
        thickness = 0.1   # spanwise extent of the one-cell-thick mesh

        # whole-field errors
        num = float(np.sum(V * np.sum((U - Uref) ** 2, axis=1)))
        den = float(np.sum(V * np.sum(Uref ** 2, axis=1)))
        E_U = float(np.sqrt(num / den))

        try:
            E_uv = float(metrics.E_uv(case))
        except Exception:
            E_uv = float("nan")

        # Primary recirculation bubble, defined as the LONGEST contiguous
        # reversed-flow region on the lower wall with the domain treated as
        # periodic. A first-crossing rule is wrong here: several cases carry
        # secondary bubbles (a corner bubble near the crest on PH-a05, a split
        # bubble in the PH-a08 baseline) and the first crossing then reports the
        # wrong feature entirely.
        ref = metrics.primary_bubble_from_field(case, Uref)
        sa = metrics.primary_bubble(case, t, source="velocity")

        try:
            sign_ok = metrics.check_wall_shear_sign(case, t)
        except Exception:
            sign_ok = float("nan")

        # the wall-shear-stress indicator, as an independent cross-check
        try:
            sa_tau = metrics.primary_bubble(case, t, source="wallShearStress")
            reatt_tau = round(sa_tau["x_reatt"], 4)
        except Exception:
            reatt_tau = float("nan")

        rows.append(dict(
            case=name,
            alpha=meta["alpha"],
            cells=len(V),
            iterations=sum(1 for _ in open(os.path.join(case, "log.simpleFoam"))
                           if _.startswith("Time = ")),
            x_sep_ref=round(ref["x_sep"], 4),
            x_reatt_ref=round(ref["x_reatt"], 4),
            bubble_len_ref=round(ref["length"], 4),
            n_regions_ref=ref["n_regions"],
            secondary_ref=str(ref["secondary"]),
            x_sep_sa=round(sa["x_sep"], 4),
            x_reatt_sa=round(sa["x_reatt"], 4),
            bubble_len_sa=round(sa["length"], 4),
            n_regions_sa=sa["n_regions"],
            secondary_sa=str(sa["secondary"]),
            x_reatt_sa_from_tau=reatt_tau,
            reatt_error_pct=round(100.0 * (sa["x_reatt"] - ref["x_reatt"])
                                  / ref["x_reatt"], 2),
            bubble_len_error_pct=round(100.0 * (sa["length"] - ref["length"])
                                       / ref["length"], 2),
            bubble_area_ref=round(bubble_area_from(case, Uref, V, thickness), 4),
            bubble_area_sa=round(bubble_area_from(case, U, V, thickness), 4),
            E_U=round(E_U, 5),
            E_uv=round(E_uv, 5),
            wall_shear_sign_agreement=round(sign_ok, 3),
        ))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("%-8s %-6s %-10s %-10s %-10s %-9s %-8s %-8s %-5s"
          % ("case", "alpha", "reatt_ref", "reatt_SA", "err_pct", "reatt_tau",
             "E_U", "E_uv", "sign"))
    for r in rows:
        print("%-8s %-6.1f %-10.4f %-10.4f %-+10.2f %-9.4f %-8.4f %-8.4f %-5.2f"
              % (r["case"], r["alpha"], r["x_reatt_ref"], r["x_reatt_sa"],
                 r["reatt_error_pct"], r["x_reatt_sa_from_tau"],
                 r["E_U"], r["E_uv"], r["wall_shear_sign_agreement"]))
    print()
    for r in rows:
        if r["n_regions_ref"] > 1 or r["n_regions_sa"] > 1:
            print("%-8s secondary regions  reference %s   baseline %s"
                  % (r["case"], r["secondary_ref"], r["secondary_sa"]))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
