#!/usr/bin/env python3
"""Score the SpaRTA runs on PH-Re10595 with the same reportable metrics as score_sst_baselines.py and the other scorers.

States: the k-omega SST baseline (the SpaRTA carrier) and the three published models at xi = 0.1: M(1) consistent sign, M(1) paper-literal sign, M(2) consistent sign. For comparison the SA
baseline is included. Metrics, identical to scripts/score_sst_baselines.py:
  E_U whole field (campaign fiml.metrics.E_U, volume weighted, normalised by the reference)
  E_U over the reference-reversed region
  primary bubble (x_sep, x_reatt, length, number of regions, secondary intervals)
and, for the SpaRTA runs, the snapshot drift at the stopping point from
results/steadiness/steadiness_<case>.json (per 1000 iterations).
Output: results/sparta_re10595.json and a printed table.
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from fiml import metrics  # noqa: E402
from fiml.io import read_field, read_cell_volumes, latest_time  # noqa: E402

H = R / "cases" / "periodic_hills"
REF = H / "PH-Re10595" / "reference" / "UDNS"
STATES = [
    ("SA baseline", H / "PH-Re10595"),
    ("SST baseline", H / "PH-Re10595_SST"),
    ("SpaRTA M(1) consistent, xi 0.1", H / "PH-Re10595_SpaRTA_M1c_xi01"),
    ("SpaRTA M(1) paper sign, xi 0.1", H / "PH-Re10595_SpaRTA_M1p_xi01"),
    ("SpaRTA M(2) consistent, xi 0.1", H / "PH-Re10595_SpaRTA_M2c_xi01"),
]

out = {}
for label, case in STATES:
    t = latest_time(case)
    V = read_cell_volumes(case)
    n = V.shape[0]
    U = read_field(case / t / "U", n_cells=n).values
    Uref = read_field(REF, n_cells=n).values
    mask = Uref[:, 0] < 0
    d2 = np.sum((U - Uref) ** 2, axis=1)
    r2 = np.sum(Uref ** 2, axis=1)
    rec = dict(
        case=case.name, time=t,
        E_U=float(np.sqrt(np.sum(V * d2) / np.sum(V * r2))),
        E_U_reversed_ref=float(np.sqrt(np.sum(V[mask] * d2[mask]) / np.sum(V[mask] * r2[mask]))),
        reversed_ref_cells=int(mask.sum()),
        bubble=metrics.primary_bubble(case, time=t, source="velocity"),
    )
    st = R / "results" / "steadiness" / ("steadiness_%s.json" % case.name)
    if st.exists():
        v = json.loads(st.read_text()).get("verdict", {})
        rec["steadiness_at_stop"] = dict(steady=v.get("steady"), interval=v.get("last_interval"),
                                         checks=v.get("checks"))
    out[label] = rec

(R / "results" / "sparta_re10595.json").write_text(json.dumps(out, indent=2, default=float))
print("%-32s %6s %8s %9s %7s %8s %6s %4s  %s" % ("state", "time", "E_U", "E_U rev", "x_sep", "x_reatt", "length", "nreg", "secondary"))
for label, r in out.items():
    b = r["bubble"]
    print("%-32s %6s %8.4f %9.4f %7.3f %8.3f %6.3f %4d  %s" % (
        label, r["time"], r["E_U"], r["E_U_reversed_ref"], b["x_sep"], b["x_reatt"], b["length"],
        b["n_regions"], ", ".join("%.3f to %.3f" % (a, c) for a, c in b.get("secondary", [])) or "none"))
for label, r in out.items():
    if "steadiness_at_stop" in r:
        print("%-32s steady %s over %s, drift per 1000: %s" % (
            label, r["steadiness_at_stop"]["steady"], r["steadiness_at_stop"]["interval"],
            {k: float("%.2e" % v) for k, v in (r["steadiness_at_stop"]["checks"] or {}).items()}))
print("reference-reversed cells: %d" % out["SST baseline"]["reversed_ref_cells"])
