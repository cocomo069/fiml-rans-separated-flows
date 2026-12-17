#!/usr/bin/env python3
"""Score the NASA TMR verification cases against the published SA results.

    python scripts/score_verification.py flatplate
    python scripts/score_verification.py bfs l3

GATES
------------
flatplate  Cf at x = 0.970084071 within 2 percent of the TMR SA value.
           Primary reference: the incompressible FUN3D SA value on the SAME grid
           level, N = 13056 cells, which is exactly this 137 x 97 grid
           (136 x 96 = 13056). Same grid means discretisation error is not
           charged to the implementation. Also reported against CFL3D and the
           compressible FUN3D on the same level, and against the finest-grid
           incompressible value.
bfs        x_r/H within 5 percent of CFL3D SA, 6.066, measured here by the
           zero crossing of the shipped CFL3D skin friction file
           (backstep_cfl3d_cf_sa.dat) with the same crossing code used below,
           so definition differences cannot enter. Experiment 6.26 +- 0.10 (TMR)
           reported alongside.

TWO INDICATORS FOR REATTACHMENT
-------------------------------
This project requires reattachment from two independent indicators that must
agree: the sign of the streamwise wall shear stress and the sign of the
streamwise velocity in the wall-adjacent cell. The wallShearStress function
object's sign convention was found inverted once already (it reported 0 percent
agreement with near-wall velocity before the fix); comparing the two catches that
class of error rather than trusting either.

SANITY DIAGNOSTICS (not gates, reported)
----------------------------------------
flatplate  first-cell y+ on the plate (must be below 1 for the wall-resolved SA
           comparison to mean anything); Cf(x) against the shipped CFL3D
           distribution over 0.1 <= x <= 2.
bfs        Reference velocity U_ref at the channel centre near x = -4, the
           resulting Re_H = U_ref H / nu against 36000, and the momentum-thickness
           Reynolds number of the lower-wall boundary layer at x = -4 against the
           documented 5000. These check that a uniform inflow at x = -130 grew the
           right incoming boundary layer.

ONE CODE PATH
--------------------
The crossing and reattachment routines (`crossings`, `primary_reattachment`) and
the x = -4 inflow diagnostics now live in `fiml.metrics` (`wall_crossings`,
`primary_reattachment`, `bfs_inflow`) and are imported here, so this scorer, the
steadiness tool that imports it and every step metric use the same code.
The arithmetic is unchanged; a rerun reproduced
results/verification_bfs_l3.json and the l3 steadiness snapshots exactly.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import (read_field, read_cell_centres, patch_face_geometry,  # noqa: E402
                     read_patch_field_value, boundary_face_owner_cells, latest_time)
from fiml.metrics import (wall_crossings as crossings,  # noqa: E402,F401
                          primary_reattachment, bfs_inflow)

TMR = R / "data" / "raw" / "tmr"
X_CF = 0.970084071
FP_REF = {
    "FUN3D incompressible SA, N=13056 (same grid)": 2.726642415e-03,
    "CFL3D SA, N=13056 (same grid)": 2.71115173e-03,
    "FUN3D compressible SA, N=13056 (same grid)": 2.70215403362043e-03,
    "FUN3D incompressible SA, N=208896 (finest)": 2.729090163e-03,
}
FP_PRIMARY = "FUN3D incompressible SA, N=13056 (same grid)"
BFS_EXP = (6.26, 0.10)


def load_dat(path):
    rows = []
    for line in open(path):
        s = line.strip()
        if not s or s.startswith("#") or s.lower().startswith(("variables", "zone")):
            continue
        try:
            rows.append([float(v) for v in s.split()])
        except ValueError:
            pass
    return np.array(rows)


def shear_tau_x(case, time, patch):
    xy, _ = patch_face_geometry(case, patch)
    tau = read_patch_field_value(case / time / "wallShearStress", patch)
    return xy[:, 0], np.asarray(tau)[:, 0]


def near_wall_ux(case, time, patch, n_cells):
    xy, _ = patch_face_geometry(case, patch)
    own = boundary_face_owner_cells(case, patch)
    U = read_field(case / time / "U", n_cells=n_cells).values
    return xy[:, 0], U[own, 0]


def score_flatplate(case):
    time = latest_time(case)
    n = read_cell_centres(case).shape[0]
    x, tau = shear_tau_x(case, time, "plate")
    # the function object reports the stress the wall exerts on the fluid; for an
    # attached boundary layer moving in +x the physical wall stress is positive, so
    # the sign is fixed by requiring Cf > 0 on the clean part of the plate
    cf = 2.0 * tau
    if np.median(cf[x > 0.1]) < 0:
        cf = -cf
        sign_note = "wallShearStress negated to make attached-flow Cf positive"
    else:
        sign_note = "wallShearStress used as written"
    o = np.argsort(x)
    x, cf = x[o], cf[o]
    cf97 = float(np.interp(X_CF, x, cf))

    xu, ux = near_wall_ux(case, time, "plate", n)
    reversed_cells = int(np.sum(ux[xu > 0.01] < 0))

    yp = read_patch_field_value(case / time / "yPlus", "plate")
    yp = np.asarray(yp)
    ypx = patch_face_geometry(case, "plate")[0][:, 0]

    ref = load_dat(TMR / "flatplate_sa" / "cf_plate.dat")
    m = (ref[:, 0] >= 0.1) & (ref[:, 0] <= 2.0)
    ours_at_ref = np.interp(ref[m, 0], x, cf)
    rel_rms = float(np.sqrt(np.mean(((ours_at_ref - ref[m, 1]) / ref[m, 1]) ** 2)))

    comps = {k: dict(reference=v, relative_difference=(cf97 - v) / v) for k, v in FP_REF.items()}
    passed = abs(comps[FP_PRIMARY]["relative_difference"]) <= 0.02
    log = (case / "log.simpleFoam").read_text(errors="ignore") if (case / "log.simpleFoam").exists() else ""
    return dict(
        case="flatplate", time=time, n_cells=n,
        converged="SIMPLE solution converged" in log,
        cf_at_x097=cf97, sign_note=sign_note, comparisons=comps,
        gate="within 2 percent of " + FP_PRIMARY, passed=bool(passed),
        reversed_near_wall_cells_on_plate=reversed_cells,
        yplus_first_cell=dict(max=float(yp.max()), max_for_x_gt_0p01=float(yp[ypx > 0.01].max()),
                              median=float(np.median(yp))),
        cf_curve_vs_cfl3d_rel_rms_0p1_to_2=rel_rms,
    )


def score_bfs(case, level):
    time = latest_time(case)
    C = read_cell_centres(case)
    n = C.shape[0]
    nu = float(re.search(r"nu\s+\[[^\]]*\]\s+([0-9.eE+-]+);",
                         (case / "constant" / "transportProperties").read_text()).group(1))

    ref = load_dat(TMR / "backstep_validation" / "backstep_cfl3d_cf_sa.dat")
    xr_ref, cr_ref = primary_reattachment(ref[:, 0], ref[:, 1], 0.0)

    xs, tau = shear_tau_x(case, time, "downstreamWall")
    xv, ux = near_wall_ux(case, time, "downstreamWall", n)
    # sign of tau: fix it by agreement with near-wall velocity far downstream,
    # where the flow is attached and moving in +x
    far = xs > 30
    tau_sign = 1.0 if np.median(tau[far]) * np.median(ux[xv > 30]) > 0 else -1.0
    xr_tau, cr_tau = primary_reattachment(xs, tau_sign * tau, 0.0)
    xr_u, cr_u = primary_reattachment(xv, ux, 0.0)
    agree = abs(xr_tau - xr_u) / xr_u if np.isfinite(xr_u) else float("nan")

    # reference velocity and incoming boundary layer at x = -4
    U = read_field(case / time / "U", n_cells=n).values
    inf = bfs_inflow(C, U, nu)
    uref = inf["U_ref_centre"]
    theta = inf["theta"]
    re_theta = inf["Re_theta"]

    passed = abs(xr_tau - xr_ref) / xr_ref <= 0.05 and agree <= 0.01
    log = (case / "log.simpleFoam").read_text(errors="ignore") if (case / "log.simpleFoam").exists() else ""
    return dict(
        case="bfs_" + level, time=time, n_cells=n, nu=nu,
        converged="SIMPLE solution converged" in log,
        xr_cfl3d_sa_from_shipped_cf=xr_ref, cfl3d_crossings=cr_ref,
        xr_wall_shear=xr_tau, xr_near_wall_velocity=xr_u,
        indicator_relative_disagreement=agree, wall_shear_sign_applied=tau_sign,
        crossings_wall_shear=cr_tau, crossings_near_wall_velocity=cr_u,
        relative_difference_vs_cfl3d=(xr_tau - xr_ref) / xr_ref,
        experiment=dict(xr=BFS_EXP[0], uncertainty=BFS_EXP[1],
                        relative_difference=(xr_tau - BFS_EXP[0]) / BFS_EXP[0]),
        gate="x_r within 5 percent of CFL3D SA and indicators agree within 1 percent",
        passed=bool(passed),
        inflow=dict(x_station=inf["x_station"], U_ref_centre=uref, Re_H=uref * 1.0 / nu,
                    Re_H_target=36000, theta=theta, Re_theta=re_theta, Re_theta_target=5000),
    )


def main():
    kind = sys.argv[1]
    if kind == "flatplate":
        case = R / "cases" / "verification" / "flatplate"
        out = score_flatplate(case)
        name = "flatplate"
    elif kind == "bfs":
        level = sys.argv[2] if len(sys.argv) > 2 else "l3"
        case = R / "cases" / "verification" / ("bfs_" + level)
        out = score_bfs(case, level)
        name = "bfs_" + level
    else:
        raise SystemExit("kind must be flatplate or bfs")
    dst = R / "results" / ("verification_%s.json" % name)
    dst.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))
    print("\nVERDICT %s: %s" % (name, "PASS" if out["passed"] else "FAIL"))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
