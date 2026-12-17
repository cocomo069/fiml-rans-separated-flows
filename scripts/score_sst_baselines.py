#!/usr/bin/env python3
"""Score the six k-omega SST baselines with the reportable metrics, at the
steady snapshot the SST queue stopped each one on.

The steadiness files used fiml.metrics.reattachment_length (first crossing after the
first separation), which was superseded because it reports the wrong feature when a
secondary bubble exists. That was acceptable for judging steadiness and is not for
reporting. This uses fiml.metrics.primary_bubble (velocity source) and the campaign's
E_U, plus E_U restricted to the reference-reversed mask, exactly as the SA baselines
and the a posteriori table are scored.

Output: results/sst_baselines.json and a printed table.
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml import metrics  # noqa: E402
from fiml.io import read_field, read_cell_volumes, latest_time  # noqa: E402

CASES = ["PH-a05", "PH-a08", "PH-a10", "PH-a12", "PH-a15", "PH-Re10595"]
out = {}
for c in CASES:
    sst = R / "cases" / "periodic_hills" / (c + "_SST")
    sa = R / "cases" / "periodic_hills" / c
    rec = {}
    for label, case in (("SST", sst), ("SA", sa)):
        t = latest_time(case)
        V = read_cell_volumes(case)
        n = V.shape[0]
        U = read_field(case / t / "U", n_cells=n).values
        Uref = read_field(case / "reference" / "UDNS", n_cells=n).values
        mask = Uref[:, 0] < 0
        d2 = np.sum((U - Uref) ** 2, axis=1)
        r2 = np.sum(Uref ** 2, axis=1)
        b = metrics.primary_bubble(case, time=t, source="velocity")
        rec[label] = dict(
            time=t,
            E_U=float(np.sqrt(np.sum(V * d2) / np.sum(V * r2))),
            E_U_campaign=float(metrics.E_U(case, time=t)),
            E_U_reversed_ref=float(np.sqrt(np.sum(V[mask] * d2[mask]) / np.sum(V[mask] * r2[mask]))),
            reversed_ref_cells=int(mask.sum()),
            bubble=b,
        )
    out[c] = rec

(R / "results" / "sst_baselines.json").write_text(json.dumps(out, indent=2, default=float))
print("%-11s %-4s %6s %8s %8s %8s %8s %4s" % ("case", "mod", "time", "E_U", "E_Urev", "x_sep", "x_reatt", "nreg"))
for c, rec in out.items():
    for label in ("SA", "SST"):
        r = rec[label]
        b = r["bubble"] if isinstance(r["bubble"], dict) else {}
        print("%-11s %-4s %6s %8.4f %8.4f %8s %8s %4s" % (
            c, label, r["time"], r["E_U"], r["E_U_reversed_ref"],
            "%.3f" % b["x_sep"] if b.get("x_sep") is not None else "-",
            "%.3f" % b["x_reatt"] if b.get("x_reatt") is not None else "-",
            b.get("n_regions", "-")))
    assert abs(rec["SST"]["E_U"] - rec["SST"]["E_U_campaign"]) < 1e-12, c
