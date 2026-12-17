#!/usr/bin/env python3
"""Score the SpaRTA runs on the five periodic hills with the same reportable metrics as
scripts/score_sparta_re10595.py and scripts/score_sst_baselines.py.

Per hill, states: SA baseline, k-omega SST baseline (the SpaRTA carrier), and the two
consistent-sign models at xi = 0.1: M(1) and M(2). Every model was first run at xi = 1 and
diverged within tens of iterations on every hill, so the pre-registered xi = 0.1 rule
was applied; the xi = 1 attempts are recorded (last iteration reached, fatal signal count)
but carry no field metrics.

Metrics:
  E_U whole field (campaign definition, volume weighted, normalised by the reference)
  E_U over the reference-reversed region
  primary bubble (velocity source) for the run AND for the reference field, measured
  with identical code (metrics.primary_bubble_from_field), and the absolute reattachment error
  relative change against SST for E_U, E_U_reversed_ref and the reattachment error
  (positive = better than SST). These are not FIML gain fractions: SpaRTA has no inversion
  ceiling, so no headroom is defined.
and, for the SpaRTA runs, the steadiness verdict at the stopping point from
results/steadiness/steadiness_<case>.json.
Output: results/sparta_hills.json and a printed table.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from fiml import metrics  # noqa: E402
from fiml.io import read_field, read_cell_volumes, latest_time  # noqa: E402

H = R / "cases" / "periodic_hills"
HILLS = ["PH-a05", "PH-a08", "PH-a10", "PH-a12", "PH-a15"]
MODELS = [("M(1) consistent, xi 0.1", "M1c"), ("M(2) consistent, xi 0.1", "M2c")]


def score(case, hill):
    t = latest_time(case)
    V = read_cell_volumes(case)
    n = V.shape[0]
    U = read_field(case / t / "U", n_cells=n).values
    Uref = read_field(H / hill / "reference" / "UDNS", n_cells=n).values
    if not np.all(np.isfinite(U)):
        return dict(case=case.name, time=t, status="non-finite velocity")
    mask = Uref[:, 0] < 0
    d2 = np.sum((U - Uref) ** 2, axis=1)
    r2 = np.sum(Uref ** 2, axis=1)
    rec = dict(
        case=case.name, time=t, status="ok",
        E_U=float(np.sqrt(np.sum(V * d2) / np.sum(V * r2))),
        E_U_reversed_ref=float(np.sqrt(np.sum(V[mask] * d2[mask]) / np.sum(V[mask] * r2[mask]))),
        reversed_ref_cells=int(mask.sum()),
        bubble=metrics.primary_bubble(case, time=t, source="velocity"),
    )
    st = R / "results" / "steadiness" / ("steadiness_%s.json" % case.name)
    if st.exists():
        v = json.loads(st.read_text()).get("verdict", {})
        rec["steadiness_at_stop"] = dict(steady=v.get("steady"), interval=v.get("last_interval"),
                                         checks=v.get("checks"), passed=v.get("passed"))
    return rec


def xi1_attempt(case):
    logs = sorted(case.glob("log.*"))
    if not logs:
        return dict(case=case.name, status="no log")
    txt = logs[-1].read_text(errors="replace")
    times = re.findall(r"^Time = (\S+)", txt, flags=re.M)
    return dict(case=case.name, log=logs[-1].name, last_iteration=times[-1] if times else None,
                iterations=len(times),
                fatal_signals=len(re.findall(r"sigFpe::sigHandler|FOAM FATAL", txt)),
                status="diverged")


def rel(base, new):
    return float((base - new) / base) if base else float("nan")


out = {}
for hill in HILLS:
    ref_case = H / hill
    V = read_cell_volumes(ref_case)
    Uref = read_field(ref_case / "reference" / "UDNS", n_cells=V.shape[0]).values
    ref_b = metrics.primary_bubble_from_field(ref_case, Uref)
    rec = dict(reference_bubble=ref_b, states={}, xi1_attempts={})
    rec["states"]["SA baseline"] = score(H / hill, hill)
    rec["states"]["SST baseline"] = score(H / (hill + "_SST"), hill)
    for label, tag in MODELS:
        rec["states"]["SpaRTA " + label] = score(H / ("%s_SpaRTA_%s_xi01" % (hill, tag)), hill)
        x1 = H / ("%s_SpaRTA_%s" % (hill, tag))
        if x1.exists():
            rec["xi1_attempts"][tag] = xi1_attempt(x1)
    sst = rec["states"]["SST baseline"]
    for label, s in rec["states"].items():
        if s.get("status") != "ok":
            continue
        s["x_reatt_abs_error"] = float(abs(s["bubble"]["x_reatt"] - ref_b["x_reatt"]))
    for label, s in rec["states"].items():
        if s.get("status") != "ok" or label in ("SA baseline", "SST baseline"):
            continue
        s["relative_change_vs_SST"] = dict(
            E_U=rel(sst["E_U"], s["E_U"]),
            E_U_reversed_ref=rel(sst["E_U_reversed_ref"], s["E_U_reversed_ref"]),
            x_reatt_abs_error=rel(sst["x_reatt_abs_error"], s["x_reatt_abs_error"]))
    out[hill] = rec

# cross-check against the stored SST baselines (same code path, must agree exactly)
sb = json.loads((R / "results" / "sst_baselines.json").read_text())
for hill in HILLS:
    a = out[hill]["states"]["SST baseline"]["E_U"]
    b = sb[hill]["SST"]["E_U"]
    assert abs(a - b) < 1e-12, (hill, a, b)

(R / "results" / "sparta_hills.json").write_text(json.dumps(out, indent=2, default=float))
print("%-7s %-26s %6s %8s %8s %7s %8s %7s %4s %7s %7s %7s  %s" % (
    "hill", "state", "time", "E_U", "E_Urev", "x_sep", "x_reatt", "|dxr|", "nreg",
    "dE_U", "dE_Urev", "d|dxr|", "steady"))
for hill, rec in out.items():
    print("%-7s %-26s %6s %8s %8s %7s %8.3f %7s %4s" % (hill, "reference", "-", "-", "-",
          "%.3f" % rec["reference_bubble"]["x_sep"], rec["reference_bubble"]["x_reatt"], "-",
          rec["reference_bubble"]["n_regions"]))
    for label, s in rec["states"].items():
        if s.get("status") != "ok":
            print("%-7s %-26s %s" % (hill, label[:26], s.get("status")))
            continue
        b = s["bubble"]
        rc = s.get("relative_change_vs_SST", {})
        st = s.get("steadiness_at_stop", {})
        print("%-7s %-26s %6s %8.4f %8.4f %7.3f %8.3f %7.3f %4d %7s %7s %7s  %s" % (
            hill, label[:26], s["time"], s["E_U"], s["E_U_reversed_ref"], b["x_sep"], b["x_reatt"],
            s["x_reatt_abs_error"], b["n_regions"],
            "%+.3f" % rc["E_U"] if rc else "-", "%+.3f" % rc["E_U_reversed_ref"] if rc else "-",
            "%+.3f" % rc["x_reatt_abs_error"] if rc else "-", st.get("steady", "-")))
    for tag, a in rec["xi1_attempts"].items():
        print("%-7s xi 1 %s: %s at iteration %s (%s fatal signal lines)" % (
            hill, tag, a["status"], a.get("last_iteration"), a.get("fatal_signals")))
print("SST baseline E_U cross-check against results/sst_baselines.json: PASS")
