#!/usr/bin/env python3
"""Score the coupled relaxation ablation.

Reads the kept snapshots from each relaxation setting and reports the
peak-to-peak spread of the three scored quantities, which is the amplitude of
the limit cycle at that setting.

THE TEST
--------
If the oscillation is driven by the under-relaxation on the injected beta, its
amplitude should fall roughly in proportion to the relaxation factor, so 0.1
should be markedly quieter than 0.3 and 0.6 markedly louder. If the amplitudes
are comparable across all three, the relaxation is not what is driving it and
the closure and the mean flow have no joint fixed point, which is a property of
the method rather than of the numerics.

The distinction matters for what gets reported. Under the first reading the
honest coupled number is the converged one at a smaller relaxation, and the
matrix should be re-run. Under the second, the coupled column is inherently a
band and frozen injection is the only configuration with point values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import read_field, read_cell_volumes, read_cell_centres  # noqa: E402
from fiml.metrics import primary_bubble, primary_bubble_from_field  # noqa: E402

CASE = "PH-a15"
RELAX = ["0.1", "0.3", "0.6"]
OUT = R / "experiments" / "aposteriori" / "relax_ablation"
CAMP = R / "experiments" / "campaign"


def masked_E_U(U, Uref, V, mask):
    diff2 = np.sum((U[mask] - Uref[mask]) ** 2, axis=1)
    ref2 = np.sum(Uref[mask] ** 2, axis=1)
    return float(np.sqrt(np.sum(V[mask] * diff2) / np.sum(V[mask] * ref2)))


def main():
    case_dir = R / "cases" / "periodic_hills" / CASE
    n_cells = read_cell_centres(case_dir).shape[0]
    V = read_cell_volumes(case_dir)
    Uref = read_field(case_dir / "reference" / "UDNS", n_cells=n_cells).values
    recirc = Uref[:, 0] < 0.0
    whole = np.ones(n_cells, dtype=bool)
    camp = json.loads((CAMP / (CASE + "_results.json")).read_text())
    x_ref = primary_bubble_from_field(
        case_dir, Uref, time=str(camp["restart_time"]))["x_reatt"]

    rows = []
    for r in RELAX:
        d = OUT / ("relax" + r)
        if not d.exists():
            rows.append(dict(relax=r, status="missing"))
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
                reatt_err=abs(primary_bubble(d, time=str(t),
                                             source="velocity")["x_reatt"] - x_ref),
            ))
        txt = (d / "log.simpleFoam").read_text(errors="ignore")
        ux = [float(v) for v in
              __import__("re").findall(r"Solving for Ux, Initial residual = ([0-9.eE+-]+)", txt)]

        def ptp(k):
            vals = [s[k] for s in snaps]
            return float(max(vals) - min(vals)) if vals else float("nan")

        rows.append(dict(
            relax=float(r), status="ok", n_snapshots=len(snaps),
            times=[s["time"] for s in snaps],
            final_Ux=ux[-1] if ux else float("nan"),
            spread_E_whole=ptp("E_whole"), spread_E_recirc=ptp("E_recirc"),
            spread_reatt=ptp("reatt_err"),
            last_E_whole=snaps[-1]["E_whole"] if snaps else float("nan"),
            last_E_recirc=snaps[-1]["E_recirc"] if snaps else float("nan"),
            last_reatt_err=snaps[-1]["reatt_err"] if snaps else float("nan"),
            snapshots=snaps,
        ))

    (OUT / "relax_ablation_results.json").write_text(json.dumps(rows, indent=2))

    ok = [r for r in rows if r.get("status") == "ok"]
    lines = ["# Coupled relaxation ablation on %s" % CASE, "",
             "Limit-cycle amplitude against the injection relaxation factor.",
             "The spread columns are peak-to-peak across the kept snapshots.", "",
             "| relax | snapshots | final Ux residual | E_U whole spread "
             "| E_U recirc spread | reattachment spread (h) | last reatt error (h) |",
             "|---|---|---|---|---|---|---|"]
    for r in ok:
        lines.append("| %.1f | %d | %.3e | %.3e | %.3e | %.3e | %.4f |"
                     % (r["relax"], r["n_snapshots"], r["final_Ux"],
                        r["spread_E_whole"], r["spread_E_recirc"],
                        r["spread_reatt"], r["last_reatt_err"]))

    lines.append("")
    if len(ok) >= 2:
        amps = {r["relax"]: r["spread_reatt"] for r in ok}
        lo, hi = min(amps), max(amps)
        if amps[lo] > 0:
            ratio_amp = amps[hi] / amps[lo]
            ratio_relax = hi / lo
            lines.append("Relaxation ratio %.1f (%.1f to %.1f), reattachment "
                         "amplitude ratio %.2f." % (ratio_relax, lo, hi, ratio_amp))
            if ratio_amp > 0.5 * ratio_relax:
                lines.append("")
                lines.append("**Reading: the relaxation is driving it.** The amplitude "
                             "scales with the relaxation factor, so the oscillation is "
                             "numerical. The honest coupled number is the one at the "
                             "smaller relaxation, and the matrix should be re-run there.")
            else:
                lines.append("")
                lines.append("**Reading: the relaxation is not driving it.** Cutting the "
                             "relaxation by %.1fx does not cut the amplitude "
                             "proportionally, so this is not a numerical artefact of the "
                             "injection. The closure and the mean flow have no joint "
                             "fixed point on this case, and the coupled column is "
                             "inherently a band." % ratio_relax)

    md = "\n".join(lines) + "\n"
    (OUT / "relax_ablation.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
