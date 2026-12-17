#!/usr/bin/env python3
"""Error bars for the a posteriori table, measured inside uninterrupted runs.

Replaces `scripts/aposteriori_drift.py`, whose restart-based method measured the
beta ramp transient rather than steady-state wander and reported a spread three
orders of magnitude too large on PH-a15.

For each case and mode this reads the last snapshots of a single run and
reports the peak-to-peak spread of the three scored quantities, converted into
the units the table actually quotes: percentage points of gain fraction.

DETERMINISM GATE
----------------
These runs are configured identically to the scored matrix apart from how often
they write, so their final state must match the scored run exactly. If it does
not, something in the setup differs and the error bars would not belong to the
numbers they are attached to, so the script fails rather than reporting them.

BACKWARD-FACING STEP
---------------------------
"BFS" in CASES is scored in the step's metrics (E_prof, E_prof,low, E_Cf, x_r
error) with the same determinism gate against the BFS record of
aposteriori_results.json, and the run-length rule is
evaluated: a band above 0.01 H in x_r or 0.1 percentage point of any gain means
ITERS should be extended in 3000-iteration blocks (reported, not acted on).

The run-length rule is applied only to metrics whose gain is quotable. See
`step_extension_flag`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import read_field, read_cell_volumes, read_cell_centres  # noqa: E402
from fiml.metrics import primary_bubble, primary_bubble_from_field  # noqa: E402

# Overridable through the CASES environment variable (space separated), so the
# Reynolds-number and cross-geometry test cases use the same scoring code.
CASES = os.environ.get("CASES", "PH-a05 PH-a08 PH-a10 PH-a12 PH-a15").split()
MODES = ["coupled", "frozen300"]
# Overridable so the full-budget matrix can be scored without
# touching the reduced-budget one.
E11 = Path(os.environ.get("APOSTERIORI_DIR",
                          str(R / "experiments" / "aposteriori")))
STEADY = Path(os.environ.get("STEADY_DIR", str(E11 / "steadiness")))
CAMP = Path(os.environ.get("CAMP_DIR", str(R / "experiments" / "campaign")))
MATCH_TOL = 1e-6          # relative, on the final scored quantities
BFS_KEYS = ("E_prof", "E_prof_low", "E_cf", "x_r_error")


def write_atomic(path: Path, text: str) -> None:
    """Replace `path` in one step, so a reader never sees a half-written file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp_write")
    tmp.write_text(text)
    tmp.replace(path)


def step_extension_flag(row, sc, keys=BFS_KEYS):
    """Plan section 7 run-length verdict for one step run: should ITERS be
    extended, and on the evidence of which metrics.

    A band in percentage points of gain fraction is only evidence about a gain
    that is quoted. Where the headroom does not clear the metric's resolution,
    `fiml.bfs.gain_with_headroom` refuses to print the gain at all, so a band on
    that gain is a band on a number nobody reads, and the division by a tiny or
    negative headroom makes it arbitrarily large. Before this fix the step's x_r
    headroom, which is negative (-0.0008 H), was turning spreads of 2e-5 and 4e-6
    H into bands of -2.7 and -0.6 points and setting the flag on both full-budget
    step runs, while every quotable band sat two orders of magnitude inside the
    rule. 

    The absolute rule on x_r is kept and is not a gain: 0.01 H of drift in the
    reattachment position says the position has not settled, whatever the
    headroom does.
    """
    considered, skipped = [], []
    extend = False
    for k in keys:
        headroom = sc["baseline"][k] - sc["inversion"][k]
        resolution = sc["resolution"][k]
        if not (np.isfinite(headroom) and headroom > resolution):
            skipped.append(k)
            continue
        considered.append(k)
        pts = row.get("gainpts_" + k, float("nan"))
        if np.isfinite(pts) and abs(pts) > 0.1:
            extend = True
    if float(row.get("spread_x_r_error", 0.0)) > 0.01:
        extend = True
    return extend, considered, skipped


def masked_E_U(U, Uref, V, mask):
    diff2 = np.sum((U[mask] - Uref[mask]) ** 2, axis=1)
    ref2 = np.sum(Uref[mask] ** 2, axis=1)
    return float(np.sqrt(np.sum(V[mask] * diff2) / np.sum(V[mask] * ref2)))


def steady_bfs(c, sc):
    """Snapshot bands for the step, in its own metrics."""
    from fiml import bfs as fbfs
    from fiml.config import load_case_json, resolve_case_dir
    case_dir = Path(os.environ.get("BFS_CASE_DIR", str(resolve_case_dir(c))))
    cfg = load_case_json(case_dir)
    stored = CAMP / "BFS_observation.json"
    if stored.exists():
        op = fbfs.BFSObservationOperator.from_dict(json.loads(stored.read_text()))
    else:
        _d, _s, op = fbfs.build_bfs_observation(case_dir, sc["restart_time"], u_ref=cfg.u_ref)
    d = op.target()
    lm = fbfs.low_mask(op)
    rows, mismatches = [], []
    for mode in MODES:
        dd = STEADY / (c + "_" + mode)
        if not dd.exists():
            rows.append(dict(case=c, mode=mode, status="missing"))
            continue
        times = sorted(int(p.name) for p in dd.iterdir() if p.is_dir() and p.name.isdigit() and p.name != "0")
        snaps = []
        for t in times:
            g = op.extract(dd, str(t))
            snaps.append(dict(time=t, E_prof=fbfs.profile_error(g, d, op),
                              E_prof_low=fbfs.profile_error(g, d, op, lm), E_cf=fbfs.cf_error(g, d, op),
                              x_r_error=fbfs.bfs_reattachment(dd, str(t), op.wall_patch)["error_vs_experiment"]))
        if not snaps:
            rows.append(dict(case=c, mode=mode, status="no snapshots"))
            continue
        ref = sc["ml"][mode]
        for k in BFS_KEYS:
            a, b = snaps[-1][k], ref.get(k, float("nan"))
            if abs(b) > 0 and abs(a - b) / abs(b) > MATCH_TOL:
                mismatches.append((c, mode, k, a, b))
        row = dict(case=c, mode=mode, status="ok", geometry="bfs", n_snapshots=len(snaps),
                   first_time=times[0], last_time=times[-1], snapshots=snaps)
        for k in BFS_KEYS:
            vals = [s[k] for s in snaps]
            spread = max(vals) - min(vals)
            headroom = sc["baseline"][k] - sc["inversion"][k]
            pts = 100.0 * spread / headroom if headroom else float("nan")
            row["spread_" + k] = float(spread)
            row["gainpts_" + k] = float(pts)
        xr = [s["x_r_error"] for s in snaps]
        row["monotone_x_r_error"] = bool(np.all(np.diff(xr) >= 0) or np.all(np.diff(xr) <= 0))
        extend, considered, skipped = step_extension_flag(row, sc)
        row["exceeds_quoting_resolution"] = extend
        row["quoting_rule"] = dict(
            metrics_considered=considered,
            metrics_skipped_headroom_at_or_below_resolution=skipped,
            gain_band_rule_points=0.1, x_r_position_rule_H=0.01)
        rows.append(row)
    return rows, mismatches


def main():
    scored = {r["case"]: r for r in
              json.loads((E11 / "aposteriori_results.json").read_text())}

    rows = []
    mismatches = []
    bfs_rows = []
    for c in CASES:
        if c == "BFS":
            br, bm = steady_bfs(c, scored[c])
            bfs_rows += br
            mismatches += bm
            continue
        case_dir = R / "cases" / "periodic_hills" / c
        n_cells = read_cell_centres(case_dir).shape[0]
        V = read_cell_volumes(case_dir)
        Uref = read_field(case_dir / "reference" / "UDNS", n_cells=n_cells).values
        recirc = Uref[:, 0] < 0.0
        whole = np.ones(n_cells, dtype=bool)
        camp = json.loads((CAMP / (c + "_results.json")).read_text())
        x_ref = primary_bubble_from_field(
            case_dir, Uref, time=str(camp["restart_time"]))["x_reatt"]

        base = scored[c]["baseline"]
        inv = scored[c]["inversion"]

        for mode in MODES:
            d = STEADY / (c + "_" + mode)
            if not d.exists():
                rows.append(dict(case=c, mode=mode, status="missing"))
                continue
            times = sorted(int(p.name) for p in d.iterdir()
                           if p.is_dir() and p.name.isdigit() and p.name != "0")
            snaps = []
            for t in times:
                U = read_field(d / str(t) / "U", n_cells=n_cells).values
                snaps.append(dict(
                    time=t,
                    E_whole=masked_E_U(U, Uref, V, whole),
                    E_recirc=masked_E_U(U, Uref, V, recirc),
                    reatt_err=abs(primary_bubble(
                        d, time=str(t), source="velocity")["x_reatt"] - x_ref),
                ))
            if not snaps:
                rows.append(dict(case=c, mode=mode, status="no snapshots"))
                continue

            ref = scored[c]["ml"][mode]
            for k in ("E_whole", "E_recirc", "reatt_err"):
                a, b = snaps[-1][k], ref[k]
                if abs(b) > 0 and abs(a - b) / abs(b) > MATCH_TOL:
                    mismatches.append((c, mode, k, a, b))

            def band(k):
                vals = [s[k] for s in snaps]
                spread = max(vals) - min(vals)
                headroom = base[k] - inv[k]
                pts = 100.0 * spread / headroom if headroom else float("nan")
                return float(spread), float(pts)

            sw, pw = band("E_whole")
            sr, pr = band("E_recirc")
            st, pt = band("reatt_err")
            rows.append(dict(case=c, mode=mode, status="ok",
                             n_snapshots=len(snaps),
                             first_time=times[0], last_time=times[-1],
                             spread_E_whole=sw, gainpts_E_whole=pw,
                             spread_E_recirc=sr, gainpts_E_recirc=pr,
                             spread_reatt=st, gainpts_reatt=pt,
                             monotone_reatt=bool(
                                 np.all(np.diff([s["reatt_err"] for s in snaps]) >= 0)
                                 or np.all(np.diff([s["reatt_err"] for s in snaps]) <= 0)),
                             snapshots=snaps))

    write_atomic(E11 / "steadiness_results.json", json.dumps(rows + bfs_rows, indent=2))

    lines = ["# A posteriori steadiness: error bars measured inside the runs", "",
             "Peak-to-peak spread across the last snapshots of one uninterrupted run,",
             "expressed both in the raw metric and as percentage points of the gain",
             "fraction that the a posteriori table quotes.", ""]
    if mismatches:
        lines.append("**DETERMINISM GATE FAILED.** These runs were meant to reproduce")
        lines.append("the scored matrix exactly and did not:")
        lines.append("")
        for c, m, k, a, b in mismatches:
            lines.append("- %s/%s %s: re-run %.8g, scored %.8g" % (c, m, k, a, b))
        lines.append("")
    else:
        lines.append("Determinism gate passed: every re-run reproduces its scored")
        lines.append("counterpart to within 1e-6 relative on all three quantities.")
        lines.append("")

    if rows:
        lines.append("| case | mode | snapshots | E_U whole | pts | E_U recirc | pts "
                     "| reattachment (h) | pts | monotone |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r.get("status") != "ok":
            lines.append("| %s | %s | %s | | | | | | | |"
                         % (r["case"], r["mode"], r.get("status")))
            continue
        lines.append("| %s | %s | %d | %.2e | %.2f | %.2e | %.2f | %.2e | %.2f | %s |"
                     % (r["case"], r["mode"], r["n_snapshots"],
                        r["spread_E_whole"], r["gainpts_E_whole"],
                        r["spread_E_recirc"], r["gainpts_E_recirc"],
                        r["spread_reatt"], r["gainpts_reatt"],
                        "yes" if r["monotone_reatt"] else "no"))

    ok = [r for r in rows if r.get("status") == "ok"]
    if ok:
        worst = max(ok, key=lambda r: max(r["gainpts_E_whole"],
                                          r["gainpts_E_recirc"],
                                          r["gainpts_reatt"]))
        lines.append("")
        lines.append("Largest band anywhere in the matrix: %s/%s, %.2f percentage "
                     "points of gain fraction." % (
                         worst["case"], worst["mode"],
                         max(worst["gainpts_E_whole"], worst["gainpts_E_recirc"],
                             worst["gainpts_reatt"])))
        lines.append("")
        lines.append("A monotone column means the tail is still creeping toward a")
        lines.append("fixed point rather than oscillating around one, so the spread")
        lines.append("is residual convergence, not a limit cycle.")

    if bfs_rows:
        lines += ["", "## Backward-facing step", "",
                  "| case | mode | snapshots | E_prof | pts | E_prof,low | pts | E_Cf | pts | x_r error (H) | pts "
                  "| monotone x_r | extend ITERS |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in bfs_rows:
            if r.get("status") != "ok":
                lines.append("| %s | %s | %s | | | | | | | | | | |" % (r["case"], r["mode"], r.get("status")))
                continue
            lines.append("| %s | %s | %d | %.2e | %.2f | %.2e | %.2f | %.2e | %.2f | %.2e | %.2f | %s | %s |"
                         % (r["case"], r["mode"], r["n_snapshots"],
                            r["spread_E_prof"], r["gainpts_E_prof"], r["spread_E_prof_low"],
                            r["gainpts_E_prof_low"], r["spread_E_cf"], r["gainpts_E_cf"],
                            r["spread_x_r_error"], r["gainpts_x_r_error"],
                            "yes" if r["monotone_x_r_error"] else "no",
                            "yes" if r["exceeds_quoting_resolution"] else "no"))

    if bfs_rows:
        lines += ["",
                  "The extend column applies the run-length rule only to metrics whose gain is",
                  "quotable at all (headroom above the metric's resolution), plus the absolute",
                  "0.01 H rule on the reattachment position. Each row records which metrics were",
                  "considered and which were skipped.", ""]
    md = "\n".join(lines) + "\n"
    write_atomic(E11 / "steadiness.md", md)
    print(md)
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
