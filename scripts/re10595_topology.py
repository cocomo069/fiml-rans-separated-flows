#!/usr/bin/env python3
"""Separation topology on PH-Re10595 for every state in the a posteriori comparison, using the
primary-bubble definition (fiml.metrics.primary_bubble, velocity source), so the coupled run's
reattachment (4.788 against the LES 4.779, with 2 reversed regions) is reported with its full
topology rather than as a single number.

States: LES reference (reference/UDNS on the RANS mesh), SA baseline (8000), frozen inverted field
(experiments/campaign/runs/PH-Re10595/frozen/2000), ML coupled and ML frozen300 at 3000
(experiments/aposteriori/PH-Re10595_*).
Output: results/re10595_topology.json and a printed table.
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from fiml import metrics  # noqa: E402
from fiml.io import read_field, read_cell_centres  # noqa: E402

case = R / "cases/periodic_hills/PH-Re10595"
states = {
    "baseline SA": (case, None),
    "inverted (frozen beta)": (R / "experiments/campaign/runs/PH-Re10595/frozen", None),
    "ML coupled": (R / "experiments/aposteriori/PH-Re10595_coupled", None),
    "ML frozen300": (R / "experiments/aposteriori/PH-Re10595_frozen300", None),
}
out = {}

# reference: primary_bubble_from_field on the LES velocity interpolated to this mesh
n = read_cell_centres(case).shape[0]
Uref = read_field(case / "reference" / "UDNS", n_cells=n).values
try:
    out["LES reference"] = metrics.primary_bubble_from_field(case, Uref)
except Exception as e:
    out["LES reference"] = {"error": repr(e)}

for label, (d, t) in states.items():
    try:
        out[label] = metrics.primary_bubble(d, time=t, source="velocity")
        out[label]["time"] = t or __import__("fiml.io", fromlist=["latest_time"]).latest_time(d)
    except Exception as e:
        out[label] = {"error": repr(e)}

(R / "results" / "re10595_topology.json").write_text(json.dumps(out, indent=2, default=float))
print("%-24s %8s %8s %8s %4s  secondary regions" % ("state", "x_sep", "x_reatt", "length", "nreg"))
for label, b in out.items():
    if "error" in b:
        print("%-24s ERROR %s" % (label, b["error"]))
        continue
    print("%-24s %8.3f %8.3f %8.3f %4d  %s" % (
        label, b["x_sep"], b["x_reatt"], b["length"], b["n_regions"],
        ", ".join("%.3f to %.3f" % (a, c) for a, c in b.get("secondary", [])) or "none"))
