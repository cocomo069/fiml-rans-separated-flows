"""A4: skin friction on the lower wall of two hills."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "A4_skin_friction"
CASES = ["PH-a10", "PH-a12"]
STATES = [("sa", "baseline"), ("inv", "inv"), ("ml_frozen", "frozen300"),
          ("ml_coupled", "coupled"), ("sst", "sst")]
SPARTA_STATE = "SpaRTA M(1) consistent, xi 0.1"


def main():
    style.apply(width_cm=8.6)
    fig, axes = style.subplots(2, 1, height_cm=11.0)
    plotted = {}
    sh = C.load_json(C.P("results/sparta_hills.json"))

    handles = None
    for r, case in enumerate(CASES):
        ax = axes[r]
        uref = C.u_ref(case)
        hs = []
        for key, state in STATES:
            root, t = C.state_dir(case, state)
            x, cf = C.wall_cf(root, t, uref)
            e = style.ENTITIES[key]
            hs.append(ax.plot(x, cf, color=e.color, ls=e.ls, lw=e.lw, zorder=3,
                              label=e.label)[0])
            plotted[f"{case}_{key}_cf_min"] = float(cf.min())
        rec = sh[case]["states"][SPARTA_STATE]
        root = C.P("cases/periodic_hills") / rec["case"]
        x, cf = C.wall_cf(root, str(rec["time"]), uref)
        e = style.ENTITIES["sparta"]
        hs.append(ax.plot(x, cf, color=e.color, ls=e.ls, lw=e.lw, zorder=3,
                          label=e.label)[0])
        plotted[f"{case}_sparta_cf_min"] = float(cf.min())

        ax.axhline(0.0, color="#BBBBBB", lw=0.6, zorder=1)
        xl = X.hill_limits(case)[0]
        ax.set_xlim(*xl)
        lo, hi = ax.get_ylim()
        band_h = 0.11 * (hi - lo)
        ax.set_ylim(lo - 1.5 * band_h, hi)
        bub = C.bubble_reference(case)
        primary, secondary = X.intervals_of(bub)
        for a, b in primary + secondary:
            ax.add_patch(Rectangle((a, lo - 1.35 * band_h), b - a, band_h,
                                   fc="#9A9A9A", ec="none", zorder=4))
        ax.axvline(float(bub["x_reatt"]), color="black", lw=0.8, ls=(0, (1, 2)),
                   zorder=5)
        plotted[f"{case}_reference_x_reatt"] = float(bub["x_reatt"])
        plotted[f"{case}_reference_regions"] = int(bub["n_regions"])
        ax.set_ylabel("$C_f$")
        # both panels keep their tick labels: the two domains are different
        # lengths, so a shared bottom axis would misread the upper panel
        ax.set_xlabel("$x/h$")
        style.panel_title(ax, f"({chr(97 + r)})  {style.CASE_DISPLAY[case]}")
        handles = hs

    handles = handles + [
        Rectangle((0, 0), 1, 1, fc="#9A9A9A", ec="none",
                  label="reference reversed flow"),
        Line2D([], [], color="black", lw=0.8, ls=(0, (1, 2)),
               label="reference reattachment")]
    X.top_legend_rows(fig, handles, [h.get_label() for h in handles], ncol=2, pt=7.0)

    style.savefig(fig, NAME, panels=(2, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

