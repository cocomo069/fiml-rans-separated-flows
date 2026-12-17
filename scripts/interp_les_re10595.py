#!/usr/bin/env python3
"""Build the PH-Re10595 reference velocity field from the NASA TMR LES.

WHY THIS CASE IS DIFFERENT
--------------------------
Every other hill case ships its DNS mean velocity already on the RANS mesh, so the
observation operator is the identity and no interpolation error exists anywhere in
the study. PH-Re10595's reference is the long-time-averaged LES of Temmerman,
Leschziner et al., hosted by the TMR on its own 196 by 128 cell curvilinear grid.
It must be interpolated onto the 14751-cell RANS mesh, and that interpolation is
the one place in the project where the reference carries a numerical error of
its own. So the error is measured and reported, not assumed away.

WHAT IT CHECKS RATHER THAN ASSUMES
----------------------------------
1. File layout. `hill_LES_avgresults.dat` is Tecplot BLOCK format. The variable
   list is parsed from the header, and the number of values is required to equal
   n_variables x 196 x 128 exactly.
2. Velocity normalisation. The LES README says velocities are "normalized by Ub".
   Rather than assume which bulk velocity that is, the LES streamwise velocity is
   integrated over the vertical section at the hill crest. If Ub is the crest bulk
   velocity, that integral divided by the section height is 1. The result is
   printed and the build refuses to continue if it is off by more than 2 percent.
3. Dimensional scale. The RANS family is scaled so that the crest bulk velocity of
   the reference field is `u_crest_ref`, measured by the campaign on PH-a10
   (same geometry, same bulk velocity constraint). The interpolated field is then
   integrated over the RANS crest section, which must return the same value.
4. Interpolation error. 10 percent of LES cells are held out, the remaining 90
   percent interpolated to them, and the RMS error in u and v reported relative to
   the crest bulk velocity. Because the RANS mesh is coarser than the LES grid,
   this is a conservative estimate of the error at RANS cell centres.
5. Coverage. RANS cell centres outside the convex hull of LES cell centres (the
   layer between the wall and the first LES cell centre) cannot be linearly
   interpolated. They take the nearest LES value; their count and maximum distance
   to an LES centre are reported.

The domain is streamwise periodic with period 9 h, so LES points within one hill
height of either end are duplicated across the seam before interpolating.

Writes `cases/periodic_hills/PH-Re10595/reference/UDNS` and
`results/re10595_interpolation.json`. Refuses to overwrite an existing UDNS unless
--force is given. --dry-run performs every check and writes only the report.

(Recreated 2026-09-13 after the first copy was deleted on the Windows side by
scripts/sync.sh before it had been copied into WSL;.)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import (read_cell_centres, patch_face_geometry,  # noqa: E402
                     boundary_face_owner_cells)

LES = R / "data" / "raw" / "tmr" / "ph10595_les"
CASE = R / "cases" / "periodic_hills" / "PH-Re10595"
TEMPLATE = R / "cases" / "periodic_hills" / "PH-a10" / "reference" / "UDNS"
CAMP_A10 = R / "experiments" / "campaign" / "PH-a10_results.json"
LX = 9.0
IDIM, JDIM = 196, 128


def read_tecplot_block(path, idim, jdim):
    lines = Path(path).read_text().splitlines()
    names = []
    data_start = None
    in_vars = False
    for k, line in enumerate(lines):
        s = line.strip()
        low = s.lower()
        if low.startswith("variables"):
            in_vars = True
            names += re.findall(r'"([^"]+)"', s)
            continue
        if in_vars and s.startswith('"'):
            names += re.findall(r'"([^"]+)"', s)
            continue
        if in_vars and not s.startswith('"'):
            in_vars = False
        if "datapacking" in low:
            data_start = k + 1
            break
    if data_start is None:
        raise SystemExit("%s: no DATAPACKING line found" % path)
    vals = []
    for t in " ".join(lines[data_start:]).split():
        try:
            vals.append(float(t))
        except ValueError:
            continue
    vals = np.array(vals)
    n = idim * jdim
    if vals.size != len(names) * n:
        raise SystemExit("%s: %d values, expected %d variables x %d = %d"
                         % (path, vals.size, len(names), n, len(names) * n))
    fields = {nm: vals[i * n:(i + 1) * n].reshape((jdim, idim)) for i, nm in enumerate(names)}
    return names, fields


def crest_bulk(y_col, u_col):
    o = np.argsort(y_col)
    y, u = y_col[o], u_col[o]
    return float(np.trapezoid(u, y) / (y[-1] - y[0])), float(y[0]), float(y[-1])


def pad_periodic(x, *arrays):
    left = x < 1.0
    right = x > LX - 1.0
    xs = np.concatenate([x, x[left] + LX, x[right] - LX])
    rest = [np.concatenate([a, a[left], a[right]]) for a in arrays]
    return (xs, *rest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="run every check and write only the report")
    a = ap.parse_args()

    dst = CASE / "reference" / "UDNS"
    if dst.exists() and not a.force and not a.dry_run:
        raise SystemExit("REFUSING: %s exists; pass --force to overwrite" % dst)

    names, F = read_tecplot_block(LES / "hill_LES_avgresults.dat", IDIM, JDIM)
    print("LES variables (%d): %s" % (len(names), names))
    key = {nm.lower().split("/")[0]: nm for nm in names}
    x, y, u, v = F[key["x"]], F[key["y"]], F[key["u"]], F[key["v"]]
    print("LES x range [%.4f, %.4f], y range [%.4f, %.4f]" % (x.min(), x.max(), y.min(), y.max()))

    # check 2: LES normalisation via the crest bulk velocity
    i0 = int(np.argmin(np.abs(x[0, :] - 0.0)))
    les_bulk, ylo, yhi = crest_bulk(y[:, i0], u[:, i0])
    print("LES crest column x = %.4f: y in [%.4f, %.4f], bulk u/Ub = %.4f"
          % (x[0, i0], ylo, yhi, les_bulk))
    if abs(les_bulk - 1.0) > 0.02:
        raise SystemExit("LES crest bulk velocity is %.4f, not 1: Ub is not the crest bulk "
                         "velocity, the scaling assumption fails" % les_bulk)

    u_crest_ref = float(json.loads(CAMP_A10.read_text())["u_crest_ref"])
    print("RANS crest bulk velocity (PH-a10 reference, campaign): %.6f" % u_crest_ref)

    X, Y, UU, VV = x.reshape(-1), y.reshape(-1), u.reshape(-1), v.reshape(-1)
    Xp, Yp, Up, Vp = pad_periodic(X, Y, UU, VV)
    pts = np.c_[Xp, Yp]

    # check 4: held-out interpolation error at LES resolution
    rng = np.random.default_rng(20260913)
    hold = rng.random(X.size) < 0.10
    kx, ky, ku, kv = pad_periodic(X[~hold], Y[~hold], UU[~hold], VV[~hold])
    pred = LinearNDInterpolator(np.c_[kx, ky], np.c_[ku, kv])(np.c_[X[hold], Y[hold]])
    ok = np.all(np.isfinite(pred), axis=1)
    err_u = float(np.sqrt(np.mean((pred[ok, 0] - UU[hold][ok]) ** 2)))
    err_v = float(np.sqrt(np.mean((pred[ok, 1] - VV[hold][ok]) ** 2)))
    print("held-out interpolation error (fraction of Ub): RMS u %.5f, RMS v %.5f over %d cells "
          "(%d outside hull skipped)" % (err_u, err_v, int(ok.sum()), int((~ok).sum())))

    # interpolate onto the RANS cell centres
    C = read_cell_centres(CASE)
    rc = C[:, :2]
    out = LinearNDInterpolator(pts, np.c_[Up, Vp])(rc)
    miss = ~np.all(np.isfinite(out), axis=1)
    if miss.any():
        out[miss] = NearestNDInterpolator(pts, np.c_[Up, Vp])(rc[miss])
    n_miss = int(miss.sum())
    if n_miss:
        from scipy.spatial import cKDTree
        dmax = float(cKDTree(pts).query(rc[miss])[0].max())
    else:
        dmax = 0.0
    print("RANS cells: %d, linear %d, nearest-value fallback %d (max distance to an LES centre "
          "%.4f h)" % (C.shape[0], C.shape[0] - n_miss, n_miss, dmax))

    Uref = np.zeros((C.shape[0], 3))
    Uref[:, 0] = out[:, 0] * u_crest_ref
    Uref[:, 1] = out[:, 1] * u_crest_ref

    # check 3: crest bulk of the interpolated RANS field, measured EXACTLY as the
    # campaign defined u_crest_ref: the face-area-weighted mean streamwise velocity
    # of the owner cells of the cyclic `inlet` patch,
    # which is the crest section of this periodic domain. The first version of this
    # check selected cells sharing the crest cell's x coordinate, which on a
    # curvilinear mesh matched exactly one cell and returned NaN. Using the same
    # patch and the same formula as the reference quantity makes the comparison
    # like for like, so any difference is interpolation, not definition.
    _, Sf = patch_face_geometry(CASE, "inlet")
    own = boundary_face_owner_cells(CASE, "inlet")
    mag = np.linalg.norm(Sf, axis=1)
    rans_bulk = float(np.sum(Uref[own, 0] * mag) / np.sum(mag))
    print("interpolated field, crest bulk over the inlet patch (%d faces): %.6f, target %.6f, "
          "relative %.3f %%" % (own.size, rans_bulk, u_crest_ref,
                                100 * (rans_bulk - u_crest_ref) / u_crest_ref))
    if abs(rans_bulk - u_crest_ref) / u_crest_ref > 0.02:
        raise SystemExit("interpolated crest bulk differs from the reference family by more than "
                         "2 percent; the reference would not be at the intended Reynolds number")

    report = dict(
        les_variables=names, les_crest_bulk_over_Ub=les_bulk,
        rans_crest_bulk_target=u_crest_ref, rans_crest_bulk_interpolated=rans_bulk,
        rans_crest_bulk_relative_error=(rans_bulk - u_crest_ref) / u_crest_ref,
        heldout_rms_u_over_Ub=err_u, heldout_rms_v_over_Ub=err_v,
        rans_cells=int(C.shape[0]), nearest_fallback_cells=n_miss,
        nearest_fallback_max_distance_h=dmax,
        note=("Crest bulk of the interpolated field is the face-area-weighted mean of the inlet-patch owner-cell velocity, the same definition the campaign used for u_crest_ref on PH-a10."),
    )
    (R / "results" / "re10595_interpolation.json").write_text(json.dumps(report, indent=2))

    if a.dry_run:
        print("dry run: nothing written to the case")
        return 0

    tmpl = TEMPLATE.read_text()
    bi = tmpl.find("boundaryField")
    ii = tmpl.find("internalField")
    if bi < 0 or ii < 0:
        raise SystemExit("template UDNS lacks internalField or boundaryField")
    body = "\n".join("(%.10g %.10g %.10g)" % tuple(r) for r in Uref)
    txt = (tmpl[:ii] + "internalField   nonuniform List<vector>\n%d\n(\n%s\n)\n;\n\n"
           % (Uref.shape[0], body) + tmpl[bi:])
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(txt)
    print("wrote %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
