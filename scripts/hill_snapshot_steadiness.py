#!/usr/bin/env python3
"""Snapshot steadiness of a periodic-hill solve (SA, SST or SpaRTA case), for early stopping.

    python scripts/hill_snapshot_steadiness.py <case dir> [--out <json>]

The same method as the PH-Re10595 SA baseline and the BFS
verification cases: compare successive in-run snapshots of the
quantities that are actually scored, rather than trusting residuals, which on
these meshes floor well above zero in cells that do not affect any metric.

For every fully written time directory (time below the log's latest "Time =", or
equal to it when the log ends with "End"), with the campaign's own fiml.metrics:
  E_U against <case>/reference/UDNS
  reattachment x_r/h from the lower-wall shear stress (needs wallShearStress)
  crest bulk velocity U_b
and between the last two snapshots, scaled to 1000 iterations:
  |dE_U| / E_U       < 5e-4
  |d x_r/h|          < 1e-3
  RMS |dU| / U_b     < 1e-4
Exit status 0 and "STEADY" when all three hold, 2 when not yet, 1 on error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import read_field, read_cell_centres  # noqa: E402
from fiml import metrics  # noqa: E402

CRIT = dict(dE_U_rel_per_1000=5e-4, dxr_h_per_1000=1e-3, rms_dU_over_Ub_per_1000=1e-4)


def complete_times(case: Path):
    logf = case / "log.simpleFoam"
    log = logf.read_text(errors="ignore") if logf.exists() else ""
    its = re.findall(r"^Time = ([0-9.eE+-]+)", log, flags=re.M)
    current = float(its[-1]) if its else 0.0
    finished = log.rstrip().endswith("End")
    out = []
    for d in case.iterdir():
        if not d.is_dir():
            continue
        try:
            t = float(d.name)
        except ValueError:
            continue
        if t > 0 and (t < current or (finished and t <= current)) and (d / "U").exists():
            out.append((t, d.name))
    return sorted(out), current, finished


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    case = Path(a.case).resolve()
    out_path = Path(a.out) if a.out else R / "results" / "steadiness" / ("steadiness_%s.json" % case.name)

    n = read_cell_centres(case).shape[0]
    times, current, finished = complete_times(case)
    snaps, prev = [], None
    for t, name in times[-3:]:
        U = read_field(case / name / "U", n_cells=n).values
        s = dict(time=t, E_U=float(metrics.E_U(case, time=name)),
                 U_b=float(metrics.bulk_velocity_at_crest(case, time=name)))
        try:
            s["x_r_over_h"] = float(metrics.reattachment_length(case, time=name))
        except Exception as e:  # no wallShearStress at this time, or no bubble yet
            s["x_r_over_h"] = None
            s["x_r_error"] = str(e)
        if prev is not None:
            dU = np.linalg.norm(U - prev[1], axis=1) / s["U_b"]
            s["interval"] = t - prev[0]
            s["rms_dU_over_Ub"] = float(np.sqrt(np.mean(dU ** 2)))
            s["max_dU_over_Ub"] = float(dU.max())
        snaps.append(s)
        prev = (t, U)

    verdict = dict(steady=False, reason="fewer than two complete snapshots")
    if len(snaps) >= 2:
        a_, b_ = snaps[-2], snaps[-1]
        per = 1000.0 / (b_["time"] - a_["time"])
        checks = dict(
            dE_U_rel_per_1000=abs(b_["E_U"] - a_["E_U"]) / b_["E_U"] * per,
            rms_dU_over_Ub_per_1000=b_["rms_dU_over_Ub"] * per,
        )
        if a_["x_r_over_h"] is not None and b_["x_r_over_h"] is not None:
            checks["dxr_h_per_1000"] = abs(b_["x_r_over_h"] - a_["x_r_over_h"]) * per
        else:
            checks["dxr_h_per_1000"] = float("inf")
        ok = {k: bool(checks[k] < CRIT[k]) for k in CRIT}
        verdict = dict(steady=all(ok.values()), last_interval=[a_["time"], b_["time"]],
                       checks=checks, criteria=CRIT, passed=ok)
    out = dict(case=str(case), solver_iteration_at_read=current, solver_finished=finished,
               n_cells=n, snapshots=snaps, verdict=verdict)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))
    print("STEADY" if verdict["steady"] else "NOT YET STEADY")
    return 0 if verdict["steady"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as e:
        print("ERROR:", repr(e))
        raise SystemExit(1)
