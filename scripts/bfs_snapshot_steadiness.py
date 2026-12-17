#!/usr/bin/env python3
"""Snapshot steadiness of a running backward-facing-step verification solve.

    python scripts/bfs_snapshot_steadiness.py l2

WHY
---
The verification cases run to a fixed endTime and SIMPLE rarely reports
"converged" on them. Whether a written solution is steady is judged the way the
hill baselines were: by comparing successive in-run
snapshots of the quantities that are actually scored, not by residuals.

WHAT
----
For every fully written time directory (time strictly below the log's latest
"Time =", so a directory still being written is never read) it computes, with
the scorer's own routines from scripts/score_verification.py:
  x_r from the near-wall streamwise velocity (always available)
  x_r from the wall shear stress (only where wallShearStress was written)
  U_ref at the channel centre at x = -4 and the incoming Re_theta
and between consecutive snapshots:
  max and RMS of |U_new - U_old| over all cells, divided by U_ref
  change in x_r, per 1000 iterations

CRITERION
-------------------------------------------
Steady when, over the last snapshot interval, scaled to 1000 iterations:
  |dx_r|/x_r        < 5e-4   (0.05 percent; the gate is 5 percent)
  RMS |dU|/U_ref    < 1e-4
  |dRe_theta|/Re_theta < 5e-4
Output: results/verification_bfs_<level>_steadiness.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "scripts"))

from fiml.io import read_field, read_cell_centres  # noqa: E402
import score_verification as sv  # noqa: E402

CRIT = dict(dxr_rel_per_1000=5e-4, rms_dU_per_1000=1e-4, dRe_theta_rel_per_1000=5e-4)


def complete_times(case: Path):
    log = (case / "log.simpleFoam").read_text(errors="ignore")
    it = re.findall(r"^Time = ([0-9.eE+-]+)", log, flags=re.M)
    current = float(it[-1]) if it else 0.0
    # a finished solve ends its log with "End"; its final write is then complete too
    finished = log.rstrip().endswith("End")
    out = []
    for d in case.iterdir():
        if not d.is_dir():
            continue
        try:
            t = float(d.name)
        except ValueError:
            continue
        if 0 < t and (t < current or (finished and t <= current)) and (d / "U").exists():
            out.append((t, d.name))
    return sorted(out), current


def inflow(C, U, nu):
    col = np.abs(C[:, 0] - (-4.0))
    xcol = C[np.argmin(col), 0]
    sel = np.abs(C[:, 0] - xcol) < 1e-9
    yc, uc = C[sel, 1], U[sel, 0]
    o = np.argsort(yc)
    yc, uc = yc[o], uc[o]
    uref = float(np.interp(5.0, yc, uc))
    lower = (yc >= 1.0) & (yc <= 5.0)
    ue = float(uc[lower].max())
    r = uc[lower] / ue
    theta = float(np.trapezoid(r * (1.0 - r), yc[lower]))
    return uref, ue * theta / nu


def main():
    level = sys.argv[1] if len(sys.argv) > 1 else "l2"
    case = R / "cases" / "verification" / ("bfs_" + level)
    nu = float(re.search(r"nu\s+\[[^\]]*\]\s+([0-9.eE+-]+);",
                         (case / "constant" / "transportProperties").read_text()).group(1))
    C = read_cell_centres(case)
    n = C.shape[0]
    times, current = complete_times(case)
    snaps = []
    prevU = None
    for t, name in times:
        U = read_field(case / name / "U", n_cells=n).values
        xv, ux = sv.near_wall_ux(case, name, "downstreamWall", n)
        xr_u, _ = sv.primary_reattachment(xv, ux, 0.0)
        xr_tau = None
        if (case / name / "wallShearStress").exists():
            xs, tau = sv.shear_tau_x(case, name, "downstreamWall")
            far = xs > 30
            sgn = 1.0 if np.median(tau[far]) * np.median(ux[xv > 30]) > 0 else -1.0
            xr_tau = float(sv.primary_reattachment(xs, sgn * tau, 0.0)[0])
        uref, re_theta = inflow(C, U, nu)
        s = dict(time=t, xr_near_wall_velocity=float(xr_u), xr_wall_shear=xr_tau,
                 U_ref=uref, Re_H=uref / nu, Re_theta=float(re_theta))
        if prevU is not None:
            dU = np.linalg.norm(U - prevU[1], axis=1) / uref
            s["interval"] = t - prevU[0]
            s["max_dU_over_Uref"] = float(dU.max())
            s["rms_dU_over_Uref"] = float(np.sqrt(np.mean(dU ** 2)))
        snaps.append(s)
        prevU = (t, U)

    verdict = dict(steady=False, reason="fewer than two complete snapshots")
    if len(snaps) >= 2:
        a, b = snaps[-2], snaps[-1]
        per = 1000.0 / (b["time"] - a["time"])
        dxr = abs(b["xr_near_wall_velocity"] - a["xr_near_wall_velocity"]) / b["xr_near_wall_velocity"] * per
        rms = b["rms_dU_over_Uref"] * per
        dre = abs(b["Re_theta"] - a["Re_theta"]) / b["Re_theta"] * per
        checks = dict(dxr_rel_per_1000=dxr, rms_dU_per_1000=rms, dRe_theta_rel_per_1000=dre)
        ok = {k: bool(v < CRIT[k]) for k, v in checks.items()}
        verdict = dict(steady=all(ok.values()), last_interval=(a["time"], b["time"]),
                       checks=checks, criteria=CRIT, passed=ok)
    out = dict(case="bfs_" + level, solver_iteration_at_read=current, n_cells=n, nu=nu,
               snapshots=snaps, verdict=verdict)
    dst = R / "results" / ("verification_bfs_%s_steadiness.json" % level)
    dst.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))
    print("\nSTEADY" if verdict["steady"] else "\nNOT YET STEADY")


if __name__ == "__main__":
    main()
