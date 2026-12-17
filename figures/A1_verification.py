"""A1: the two published verification cases."""

from __future__ import annotations

import numpy as np

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "A1_verification"
PLATE_CF = "data/raw/tmr/flatplate_sa/cf_plate.dat"
STEP_CF = "data/raw/tmr/backstep_validation/backstep_cfl3d_cf_sa.dat"
GATE_X = 0.970084


def main():
    style.apply(width_cm=8.6)
    fig, axes = style.subplots(2, 1, height_cm=10.8)
    ax_p, ax_s = axes
    plotted = {}

    # ------------------------------------------------------------------ (a)
    t = str(N.get("flatplateTime"))
    # the reference velocity on the plate is 1, so C_f = tau_x / (0.5 * 1^2)
    x, cf = C.patch_cf(C.P("cases/verification/flatplate"), t, "plate", 1.0)
    m = (x >= 0.1) & (x <= 2.0)
    ax_p.plot(x[m], cf[m], color=style.BLUE, lw=1.2, zorder=3, label="this study")
    xr, cfr = C.read_two_column(C.P(PLATE_CF))
    mr = (xr >= 0.1) & (xr <= 2.0)
    step = max(1, int(mr.sum()) // 40)
    ax_p.plot(xr[mr][::step], cfr[mr][::step], color="black", marker="o", ls="none",
              ms=2.8, mew=0.0, zorder=4, label="published, same grid")
    ax_p.axvline(GATE_X, color="#7F7F7F", lw=0.7, ls=(0, (1, 2)), zorder=2)
    ax_p.set_xlabel("$x$")
    ax_p.set_ylabel("$C_f$")
    ax_p.legend(loc="upper right", frameon=False, fontsize=7.0, handletextpad=0.5)
    style.panel_title(ax_p, "(a)  flat plate")
    cf_here = float(np.interp(GATE_X, x, cf))
    plotted["flatplate_cf_recomputed"] = cf_here
    plotted["flatplate_cf_scored"] = N.get("flatplateCf")
    plotted["flatplate_relative_difference"] = N.get("flatplateRelDiff")
    plotted["flatplate_time"] = t
    if abs(cf_here - float(N.get("flatplateCf"))) > 1e-6:
        raise ValueError(f"flat plate: C_f here {cf_here:.9f}, "
                         f"scored record {float(N.get('flatplateCf')):.9f}")

    # ------------------------------------------------------------------ (b)
    for level, key, col, ls, label in (
            # level 3 is the coarser of the two: 19 968 cells against 79 872.
            # The level numbers run the other way round from "finer". The finer
            # grid is drawn first and solid, the coarser one dashed on top, so
            # the two are distinguishable where they coincide, which is almost
            # everywhere.
            ("bfs_l2", "LTwo", style.BLUE, "-", "one grid finer"),
            ("bfs_l3_re36k", "LThree", style.GREEN, (0, (4, 2)),
             "coarser grid, matched Reynolds number")):
        vj = C.load_json(C.P(f"results/verification_{level}.json"))
        uref = float(vj["inflow"]["U_ref_centre"])
        ts = str(vj["time"])
        xs, cfs = C.patch_cf(C.P(f"cases/verification/{level}"), ts, "downstreamWall",
                             uref, x_attached=12.0)
        sel = (xs >= 0.0) & (xs <= 25.0)
        ax_s.plot(xs[sel], cfs[sel], color=col, ls=ls, lw=1.2, zorder=3, label=label)
        ax_s.plot([float(vj["xr_wall_shear"])], [0.0], color=col, marker="|",
                  ls="none", ms=7.0, mew=1.2, zorder=6)
        plotted[f"{level}_x_reatt"] = N.get(f"step{key}Xr")
        plotted[f"{level}_relative_difference"] = N.get(f"step{key}RelDiff")
        plotted[f"{level}_cells"] = N.get(f"step{key}Cells")
        plotted[f"{level}_reference_velocity"] = uref
        plotted[f"{level}_time"] = ts
    xc, cfc = C.read_two_column(C.P(STEP_CF))
    mc = (xc >= 0.0) & (xc <= 25.0)
    ax_s.plot(xc[mc], cfc[mc], color="black", lw=0.9, ls=(0, (1, 2)), zorder=4,
              label="published, same model")
    xe, cfe, erre = C.bfs_exp_cf()
    me = (xe >= 0.0) & (xe <= 25.0)
    ax_s.errorbar(xe[me], cfe[me], yerr=erre[me], color="#7F7F7F", marker="o",
                  ls="none", ms=2.8, mew=0.0, elinewidth=0.7, capsize=2.0, zorder=5,
                  label="experiment")
    ax_s.axhline(0.0, color="#BBBBBB", lw=0.6, zorder=1)
    ax_s.set_xlim(0.0, 25.0)
    ax_s.set_xlabel("$x/H$")
    ax_s.set_ylabel("$C_f$")
    style.panel_title(ax_s, "(b)  backward-facing step")
    ax_s.legend(loc="lower right", frameon=False, fontsize=6.8, handletextpad=0.5,
                labelspacing=0.25)
    plotted["published_x_reatt"] = N.get("stepCflXr")
    plotted["experiment_x_reatt"] = N.get("stepExpXr")
    plotted["experiment_x_reatt_uncertainty"] = N.get("stepExpXrUnc")

    style.savefig(fig, NAME, panels=(2, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)



