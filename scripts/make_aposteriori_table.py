#!/usr/bin/env python3
"""Score the a posteriori matrix.

WHAT THIS MEASURES AND WHY IT IS THE ONE RESULT THAT COUNTS
-----------------------------------------------------------
Everything before this is a priori. The inversion produces a correction field
that fits the data by construction, and the regression fits a function to that
field. Neither shows the learned closure works, because neither runs it.

Here the network is evaluated inside the solver, on its own converging
solution, with no access to the reference data. Three quantities are reported
per case, because they disagree by an order of magnitude
and quoting only one of them would misrepresent the result:

  E_U whole field      volume-weighted RMS velocity error over all cells
  E_U recirculation    the same, restricted to cells where the REFERENCE has
                       reversed flow (Uref_x < 0). The mask is a property of
                       the reference, never of the candidate, so every model is
                       scored on exactly the same cells.
  reattachment         |x_reatt - x_reatt_ref| in hill heights, taken from the
                       largest reversed-flow region, not from the first
                       wall-shear crossing.

For each, the gain fraction is

    (E_base - E_ml) / (E_base - E_inv)

where E_inv is the frozen inverted field: the ceiling any learned function can
reach on this case, since the inversion saw the data and the network did not.
1.0 means the closure recovers everything the inversion found, 0.0 means it is
no better than baseline SA, negative means it made matters worse.

BACKWARD-FACING STEP
---------------------------------------------------
The step has no full-field reference, so it is scored in the
profile metrics of fiml.bfs: E_prof, E_prof,low, E_Cf, x_r error against
6.26 with band membership and region count, and D_U, the distance to the frozen
inverted solution over the correction window. Each gain fraction is quoted only
when the headroom exceeds the metric's resolution (the observation-noise floors,
0.10 H, the RMS published Cf error bar); otherwise the table says "not
meaningful". Also reported: the ML run's own U_ref (plan R8) and the beta field
statistics inside and outside the window when the run wrote one. For
scripts/feature_overlap.py the record also carries `gain_whole`, `gain_recirc`,
`gain_reatt`: the E_prof, E_prof,low and x_r gains, each NaN unless its headroom
exceeds the resolution (never the raw ratio, which is kept only as
`gain_raw_not_meaningful`; `gain_meaningful`, `gain_headroom` and
`gain_key_mapping` sit beside them). The hill tables are unchanged when no BFS
is scored.

CONSISTENCY CHECK
-----------------
Baseline and inversion numbers are recomputed here rather than copied from the
campaign JSON, then compared against it. They must agree to 1e-9. This project
has been bitten three times by a metric that quietly changed definition between
scripts. Recomputing and asserting is cheap, and it turns
any such drift into an error instead of a wrong table.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import read_field, read_cell_volumes, read_cell_centres, latest_time  # noqa: E402
from fiml.metrics import primary_bubble, primary_bubble_from_field, gain_fraction  # noqa: E402

# Overridable through the CASES environment variable (space separated), so the
# Reynolds-number and cross-geometry test cases use the same scoring code.
CASES = os.environ.get("CASES", "PH-a05 PH-a08 PH-a10 PH-a12 PH-a15").split()
MODES = ["coupled", "frozen300"]
CAMP = Path(os.environ.get("CAMP_DIR", str(R / "experiments" / "campaign")))
# Overridable so the matrix can be scored in a different output directory,
# which is how the full-budget re-run is compared against the
# reduced-budget one without either overwriting the other.
E11 = Path(os.environ.get("APOSTERIORI_DIR",
                          str(R / "experiments" / "aposteriori")))
FROZEN_TIME = "2000"          # END_TIME in run_inversion.py
TOL = 1e-9
BFS_METRICS = ("E_prof", "E_prof_low", "x_r_error", "E_cf")


def masked_E_U(U, Uref, V, mask):
    """Identical to fiml.metrics.E_U when mask is all-True, and restricted to
    the masked cells otherwise. Both the error and the normalising energy are
    summed over the mask, which is the recirculation-only column."""
    if not np.any(mask):
        return float("nan")
    diff2 = np.sum((U[mask] - Uref[mask]) ** 2, axis=1)
    ref2 = np.sum(Uref[mask] ** 2, axis=1)
    denom = np.sum(V[mask] * ref2)
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(np.sum(V[mask] * diff2) / denom))


_RESID = re.compile(r"Solving for (\w+), Initial residual = ([0-9.eEnaif+-]+)")


def health(txt):
    """Decide whether a solver log represents a healthy run.

    NOT by substring-sniffing for the words "floating point exception". Every
    OpenFOAM log opens with

        trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE).

    which announces that FPE trapping is ON. A naive search for that phrase
    marks every single healthy run as diverged, which is precisely what it did
    here: all ten a posteriori runs were reported DIVERGED while PH-a05's
    frozen300 run was sitting at a Ux residual of 3.0e-09.

    The signals that actually separate a crash from a clean run are: whether
    the solver reached the end time it was asked for, whether OpenFOAM raised a
    fatal error or its SIGFPE handler actually fired (as opposed to being
    armed), whether nuTilda had to be bounded, and whether the final residuals
    are finite numbers.
    """
    times = [int(m) for m in re.findall(r"^Time = (\d+)", txt, re.M)]
    last_resid = {}
    for name, val in _RESID.findall(txt):
        try:
            last_resid[name] = float(val)
        except ValueError:
            last_resid[name] = float("nan")
    finite = all(np.isfinite(v) for v in last_resid.values()) if last_resid else False
    return dict(
        converged="SIMPLE solution converged" in txt,
        n_iters=len(times),
        last_time=times[-1] if times else 0,
        fatal="FOAM FATAL" in txt,
        sigfpe_fired="sigFpe::sigHandler" in txt,
        n_bounding=len(re.findall(r"bounding nuTilda", txt)),
        final_residuals=last_resid,
        residuals_finite=finite,
        diverged=(("FOAM FATAL" in txt) or ("sigFpe::sigHandler" in txt)
                  or not finite),
    )


def score(case_name):
    if case_name == "BFS":
        return score_bfs(case_name)
    case_dir = R / "cases" / "periodic_hills" / case_name
    camp = json.loads((CAMP / (case_name + "_results.json")).read_text())
    restart_time = str(camp["restart_time"])
    frozen_dir = CAMP / "runs" / case_name / "frozen"

    n_cells = read_cell_centres(case_dir).shape[0]
    V = read_cell_volumes(case_dir)
    Uref = read_field(case_dir / "reference" / "UDNS", n_cells=n_cells).values
    recirc = Uref[:, 0] < 0.0
    whole = np.ones(n_cells, dtype=bool)

    bub_ref = primary_bubble_from_field(case_dir, Uref, time=restart_time)
    x_ref = bub_ref["x_reatt"]

    def entry(U, bub):
        return dict(
            E_whole=masked_E_U(U, Uref, V, whole),
            E_recirc=masked_E_U(U, Uref, V, recirc),
            reatt_err=abs(bub["x_reatt"] - x_ref),
            x_reatt=bub["x_reatt"],
            x_sep=bub["x_sep"],
            n_regions=bub["n_regions"],
        )

    Ub = read_field(case_dir / restart_time / "U", n_cells=n_cells).values
    base = entry(Ub, primary_bubble(case_dir, time=restart_time, source="velocity"))

    Ui = read_field(frozen_dir / FROZEN_TIME / "U", n_cells=n_cells).values
    inv = entry(Ui, primary_bubble(frozen_dir, time=FROZEN_TIME, source="velocity"))

    drift = {}
    checks = [
        ("E_U.whole_field.baseline", base["E_whole"],
         camp["E_U"]["whole_field"]["baseline"]),
        ("E_U.whole_field.recovered", inv["E_whole"],
         camp["E_U"]["whole_field"]["recovered"]),
        ("E_U.recirculation_only.baseline", base["E_recirc"],
         camp["E_U"]["recirculation_only"]["baseline"]),
        ("E_U.recirculation_only.recovered", inv["E_recirc"],
         camp["E_U"]["recirculation_only"]["recovered"]),
        ("reattachment_error.baseline", base["reatt_err"],
         camp["reattachment_error"]["baseline"]),
        ("reattachment_error.recovered", inv["reatt_err"],
         camp["reattachment_error"]["recovered"]),
    ]
    for key, got, want in checks:
        if np.isnan(got) and np.isnan(want):
            continue
        if abs(got - want) > TOL:
            drift[key] = dict(recomputed=got, campaign=want, delta=got - want)

    out = dict(case=case_name, restart_time=restart_time, n_cells=n_cells,
               recirc_cells=int(recirc.sum()),
               x_reatt_reference=x_ref,
               reference_n_regions=bub_ref["n_regions"],
               baseline=base, inversion=inv, ml={}, drift=drift)

    for mode in MODES:
        d = E11 / (case_name + "_" + mode)
        log = d / "log.simpleFoam"
        rec = dict(status="missing")
        if log.exists():
            txt = log.read_text(errors="ignore")
            status = health(txt)
            try:
                t = latest_time(d)
                Um = read_field(d / t / "U", n_cells=n_cells).values
                e = entry(Um, primary_bubble(d, time=t, source="velocity"))
                e.update(status)
                e["final_time"] = t
                e["status"] = "ok"
                for name, k in [("whole", "E_whole"), ("recirc", "E_recirc"),
                                ("reatt", "reatt_err")]:
                    e["gain_" + name] = gain_fraction(base[k], e[k], inv[k])
                    denom = base[k]
                    e["reduction_" + name] = ((denom - e[k]) / denom
                                              if denom else float("nan"))
                rec = e
            except Exception as exc:                       # noqa: BLE001
                rec = dict(status="error: %s: %s" % (type(exc).__name__, exc))
                rec.update(status)
        out["ml"][mode] = rec
    return out


# --------------------------------------------------------------------------- #
# Backward-facing step
# --------------------------------------------------------------------------- #

def bfs_gain_fields(base, e, inv, res):
    """Gain fields of one step ML run, under the headroom rule.

    Per metric, `gain_<metric>` is fiml.bfs.gain_with_headroom's record: the
    headroom, the resolution, `meaningful` (headroom above resolution) and `gain`,
    which is NaN unless meaningful; the ratio computed regardless of the rule is
    kept only under the explicit name `gain_raw_not_meaningful`. The keys read by
    scripts/feature_overlap.py, `gain_whole` (E_prof), `gain_recirc` (E_prof,low) and
    `gain_reatt` (x_r error), carry the quotable gain only, so a negative headroom
    or one at or below the resolution gives NaN there, never an unquotable or
    sign-inverted ratio.
    """
    from fiml import bfs as fbfs
    out = {}
    for k in BFS_METRICS:
        gh = fbfs.gain_with_headroom(base[k], e[k], inv[k], res[k])
        hr = base[k] - inv[k]
        gh["gain_raw_not_meaningful"] = float((base[k] - e[k]) / hr) if hr else float("nan")
        out["gain_" + k] = gh
    mapping = dict(gain_whole="E_prof", gain_recirc="E_prof_low", gain_reatt="x_r_error")
    for key, k in mapping.items():
        out[key] = out["gain_" + k]["gain"]
    out["gain_meaningful"] = {key: out["gain_" + k]["meaningful"] for key, k in mapping.items()}
    out["gain_headroom"] = {key: out["gain_" + k]["headroom"] for key, k in mapping.items()}
    out["gain_key_mapping"] = dict(mapping, rule="quotable gain only: NaN when the headroom is negative "
                                                 "or does not exceed the resolution")
    return out


def bfs_operator(case_dir, cfg, restart_time):
    """The campaign's own operator when the inversion stored it, otherwise
    rebuilt identically (same stations, points, U_ref fixed from case.json)."""
    from fiml import bfs as fbfs
    stored = CAMP / "BFS_observation.json"
    if stored.exists():
        return fbfs.BFSObservationOperator.from_dict(json.loads(stored.read_text()))
    _d, _s, op = fbfs.build_bfs_observation(case_dir, restart_time, u_ref=cfg.u_ref)
    return op


def score_bfs(case_name="BFS"):
    from fiml import bfs as fbfs
    from fiml.config import load_case_json, resolve_case_dir
    from fiml.metrics import bfs_inflow
    case_dir = Path(os.environ.get("BFS_CASE_DIR", str(resolve_case_dir(case_name))))
    cfg = load_case_json(case_dir)
    camp = json.loads((CAMP / (case_name + "_results.json")).read_text())
    restart_time = str(camp["restart_time"])
    frozen_time = str(camp.get("frozen_time") or cfg.end_time)
    frozen_dir = CAMP / "runs" / case_name / "frozen"
    op = bfs_operator(case_dir, cfg, restart_time)
    d = op.target()
    C = read_cell_centres(case_dir)
    V = read_cell_volumes(case_dir)
    n_cells = C.shape[0]
    win = fbfs.window_mask(C, cfg.window)
    lm = fbfs.low_mask(op)
    strict = fbfs.strict_reversed_mask(d, op)
    Ui = read_field(frozen_dir / frozen_time / "U", n_cells=n_cells).values

    def entry(case, t):
        g = op.extract(case, t)
        rea = fbfs.bfs_reattachment(case, t, op.wall_patch)
        U = read_field(Path(case) / t / "U", n_cells=n_cells).values
        return dict(E_prof=fbfs.profile_error(g, d, op), E_prof_low=fbfs.profile_error(g, d, op, lm),
                    E_prof_strict_reversed=fbfs.profile_error(g, d, op, strict),
                    E_cf=fbfs.cf_error(g, d, op), x_r=rea["x_r"], x_r_error=rea["error_vs_experiment"],
                    x_r_inside_band=rea["inside_experimental_band"], n_regions=rea["n_regions"],
                    indicators_agree_1pct=rea["indicators_agree_1pct"],
                    D_U_window=fbfs.distance_to_ceiling(U, Ui, V, win),
                    D_U_whole=fbfs.distance_to_ceiling(U, Ui, V),
                    U_ref_own=bfs_inflow(C, U, cfg.nu)["U_ref_centre"])

    base = entry(case_dir, restart_time)
    inv = entry(frozen_dir, frozen_time)
    cm = camp.get("metrics", {})
    res = cm.get("resolution")
    if not res:
        nf = fbfs.noise_floor(d, op)
        res = dict(E_prof=nf["E_prof_mean"], E_prof_low=nf["E_prof_low_mean"],
                   x_r_error=fbfs.X_R_EXP_UNC, E_cf=fbfs.cf_resolution(op.reference_dir, op.cf_x_max))
    drift = {}
    for which, mine in (("baseline", base), ("inversion", inv)):
        theirs = cm.get(which) or {}
        for k in BFS_METRICS:
            if k in theirs and abs(mine[k] - theirs[k]) > TOL:
                drift["metrics.%s.%s" % (which, k)] = dict(recomputed=mine[k], campaign=theirs[k],
                                                           delta=mine[k] - theirs[k])
    out = dict(case=case_name, geometry="bfs", restart_time=restart_time, frozen_time=frozen_time,
               n_cells=n_cells, u_ref=op.u_ref, window_cells=int(win.sum()),
               counts=dict(profile_points=op.n_prof, low_points=int(lm.sum()),
                           strict_reversed_points=int(strict.sum()), cf_points=int(op.cf_x.size)),
               resolution=res, baseline=base, inversion=inv, ml={}, drift=drift)

    for mode in MODES:
        dd = E11 / (case_name + "_" + mode)
        log = dd / "log.simpleFoam"
        rec = dict(status="missing")
        if log.exists():
            status = health(log.read_text(errors="ignore"))
            try:
                t = latest_time(dd)
                e = entry(dd, t)
                e.update(status)
                e["final_time"] = t
                e["status"] = "ok"
                e.update(bfs_gain_fields(base, e, inv, res))
                for fname in ("betaML", "beta"):
                    fp = dd / t / fname
                    if fp.exists():
                        b = read_field(fp, n_cells=n_cells).values
                        up = C[:, 0] < -1.0
                        e["beta_field"] = dict(field=fname,
                                               window=dict(n=int(win.sum()), min=float(b[win].min()),
                                                           max=float(b[win].max()),
                                                           median=float(np.median(b[win]))),
                                               outside_window=dict(n=int((~win).sum()),
                                                                   median=float(np.median(b[~win])),
                                                                   max_abs_minus_1=float(np.max(np.abs(b[~win] - 1)))),
                                               x_below_minus1=dict(n=int(up.sum()),
                                                                   median=float(np.median(b[up])),
                                                                   max_abs_minus_1=float(np.max(np.abs(b[up] - 1)))))
                        break
                rec = e
            except Exception as exc:                       # noqa: BLE001
                rec = dict(status="error: %s: %s" % (type(exc).__name__, exc))
                rec.update(status)
        out["ml"][mode] = rec
    return out


def bfs_lines(r):
    lines = ["", "## Backward-facing step (%s): section 3 metrics" % r["case"], "",
             "Gain quoted only when the headroom exceeds the resolution (noise floor, 0.10 H, "
             "Cf error bar). Points: %(profile_points)d profile, %(low_points)d at y/H <= 1.5, "
             "%(strict_reversed_points)d with u_exp < 0, %(cf_points)d Cf; window %(w)d cells."
             % dict(r["counts"], w=r["window_cells"]), "",
             "| metric | baseline | inversion | headroom | resolution | ML coupled | gain | ML frozen300 | gain |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in BFS_METRICS:
        c, f = r["ml"]["coupled"], r["ml"]["frozen300"]

        def cell(m):
            return "%.4f" % m[k] if m.get("status") == "ok" else "n/a"

        def gcell(m):
            return m["gain_" + k]["label"] if m.get("status") == "ok" else "n/a"

        lines.append("| %s | %.4f | %.4f | %.4f | %.4f | %s | %s | %s | %s |"
                     % (k, r["baseline"][k], r["inversion"][k], r["baseline"][k] - r["inversion"][k],
                        r["resolution"][k], cell(c), gcell(c), cell(f), gcell(f)))
    lines += ["", "| run | x_r/H | inside 6.16 to 6.36 | regions | D_U window | own U_ref |",
              "|---|---|---|---|---|---|"]
    for label, m in (("baseline", r["baseline"]), ("inversion", r["inversion"]),
                     ("ML coupled", r["ml"]["coupled"]), ("ML frozen300", r["ml"]["frozen300"])):
        if label.startswith("ML") and m.get("status") != "ok":
            lines.append("| %s | n/a | | | | |" % label)
            continue
        lines.append("| %s | %.4f | %s | %d | %.4f | %.6f |" % (label, m["x_r"], m["x_r_inside_band"],
                                                              m["n_regions"], m["D_U_window"], m["U_ref_own"]))
    return lines


def main():
    results = [score(c) for c in CASES]
    (E11 / "aposteriori_results.json").write_text(json.dumps(results, indent=2))
    hills = [r for r in results if r.get("geometry") != "bfs"]
    steps = [r for r in results if r.get("geometry") == "bfs"]

    drifted = {}
    for r in results:
        for kk, vv in r["drift"].items():
            drifted[r["case"] + "." + kk] = vv

    lines = ["# A posteriori matrix", ""]
    lines.append("Learned closure evaluated inside simpleFoam. Gain fraction is")
    lines.append("`(E_base - E_ml) / (E_base - E_inv)`: 1.0 matches the inversion,")
    lines.append("0.0 is no better than baseline SA, negative is worse.")
    lines.append("")
    if drifted:
        lines.append("**METRIC DRIFT against the campaign JSON:**")
        lines.append("")
        for k, v in drifted.items():
            lines.append("- `%s`: recomputed %.12g, campaign %.12g, delta %.3g"
                         % (k, v["recomputed"], v["campaign"], v["delta"]))
        lines.append("")
    else:
        lines.append("Baseline and inversion numbers recomputed here agree with the")
        lines.append("campaign JSON to within 1e-9 on all five cases.")
        lines.append("")

    for label, key, gkey in [("Whole-field E_U", "E_whole", "gain_whole"),
                             ("Recirculation-only E_U", "E_recirc", "gain_recirc"),
                             ("Reattachment error (h)", "reatt_err", "gain_reatt")]:
        if not hills:
            break
        lines.append("")
        lines.append("## " + label)
        lines.append("")
        lines.append("| case | baseline | inversion | ML coupled | gain | ML frozen300 | gain |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in hills:
            c = r["ml"]["coupled"]
            f = r["ml"]["frozen300"]

            def cell(m):
                return "%.4f" % m[key] if m.get("status") == "ok" else "n/a"

            def gcell(m):
                return "%.1f %%" % (m[gkey] * 100) if m.get("status") == "ok" else "n/a"

            lines.append("| %s | %.4f | %.4f | %s | %s | %s | %s |"
                         % (r["case"], r["baseline"][key], r["inversion"][key],
                            cell(c), gcell(c), cell(f), gcell(f)))

    if hills:
        lines.append("")
        lines.append("## Separation topology and run status")
        lines.append("")
        lines.append("| case | ref regions | base regions | inv regions | coupled regions "
                     "| coupled iters | converged | frozen300 regions |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in hills:
            c = r["ml"]["coupled"]
            f = r["ml"]["frozen300"]
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |"
                         % (r["case"], r["reference_n_regions"], r["baseline"]["n_regions"],
                            r["inversion"]["n_regions"], c.get("n_regions", "n/a"),
                            c.get("n_iters", "n/a"), c.get("converged", "n/a"),
                            f.get("n_regions", "n/a")))

    for r in steps:
        lines += bfs_lines(r)

    md = "\n".join(lines) + "\n"
    (E11 / "aposteriori_table.md").write_text(md)
    print(md)

    rc = 0
    if drifted:
        print("FAIL: metric drift detected", file=sys.stderr)
        rc = 1
    bad = []
    for r in results:
        for m in MODES:
            if r["ml"][m].get("status") != "ok":
                bad.append("%s/%s (%s)" % (r["case"], m, r["ml"][m].get("status")))
    if bad:
        print("FAIL: runs not scored: " + ", ".join(bad), file=sys.stderr)
        rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
