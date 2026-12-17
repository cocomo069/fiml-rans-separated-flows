"""F05: velocity profiles on the training hill and on the interpolation hold-out."""

from __future__ import annotations

import numpy as np

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F05_profiles"
CASES = ["PH-a10", "PH-a12"]
SERIES = ["ref", "sa", "inv", "ml_frozen", "ml_coupled"]
# A plotting definition, not a result: profiles are drawn as x/h + SCALE u/U_b.
# The figure plan proposed 2; at 2 the profiles of neighbouring stations cross
# each other (the stations are one hill height apart and u/U_b reaches 1.18),
# so the offset is 1 and the axis label says so.
SCALE = 1.0


def _profiles(case, values):
    out = []
    cen = C.centres(case)
    for xs in C.HILL_STATIONS:
        idx = C.station_cells(case, xs)
        out.append((cen[idx, 1], values[idx]))
    return out


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(2, 1, height_cm=10.4)
    plotted = {}

    handles = None
    for r, case in enumerate(CASES):
        ax = axes[r]
        xl = X.hill_limits(case)[0]
        _, ylim = X.hill_axes(ax, case, xlim=(-0.45, xl[1]))
        X.station_lines(ax, C.HILL_STATIONS, ylim, color="#C8C8C8", lw=0.4,
                        zorder=1.1)
        ub = C.u_ref(case)
        data = {
            "ref": C.U_reference(case)[:, 0] / ub,
            "sa": C.U_state(case, "baseline")[:, 0] / ub,
            "inv": C.U_state(case, "inv")[:, 0] / ub,
            "ml_frozen": C.U_state(case, "frozen300")[:, 0] / ub,
            "ml_coupled": C.U_state(case, "coupled")[:, 0] / ub,
        }
        hs = []
        for key in SERIES:
            e = style.ENTITIES[key]
            first = None
            for xs, (y, u) in zip(C.HILL_STATIONS, _profiles(case, data[key])):
                ln = ax.plot(xs + SCALE * u, y, color=e.color, ls=e.ls,
                             lw=e.lw if key != "ref" else 1.0, zorder=3)[0]
                if first is None:
                    first = ln
            hs.append(first)
            plotted[f"{case}_{key}_u_max"] = float(np.max(data[key]))
            plotted[f"{case}_{key}_u_min"] = float(np.min(data[key]))
        handles = hs
        ax.set_ylabel("$y/h$")
        ax.set_xlabel(r"$x/h + u/U_b$" if SCALE == 1.0
                      else rf"$x/h + {SCALE:g}\,u/U_b$")
        style.panel_title(
            ax, f"({chr(97 + r)})  {style.CASE_DISPLAY[case]}, "
                f"{C.ROLE_DETAIL[case].split(',')[0]}")
        ck = N.CASE_KEY[case]
        for mk in ("Frozen", "Coupled"):
            plotted[f"{case}_{mk}_gain_whole"] = N.get(f"{ck}{mk}GainWhole")
            plotted[f"{case}_{mk}_reatt_err"] = N.get(f"{ck}{mk}ReattErr")
        plotted[f"{case}_headroom_whole"] = N.get(f"{ck}HeadroomWhole")
        plotted[f"{case}_recirc_cells"] = N.get(f"{ck}RecircCells")
        plotted[f"{case}_station_cells"] = int(C.station_cells(case, 2.0).size)

    labels = [style.ENTITIES[k].label for k in SERIES]
    style.top_legend(fig, handles, labels)

    style.savefig(fig, NAME, panels=(2, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

