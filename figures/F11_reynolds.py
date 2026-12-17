"""F11: the Reynolds-number hold-out."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import matplotlib.patheffects as pe

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F11_reynolds"
CASE = "PH-Re10595"
LES_CF = "data/raw/tmr/ph10595_les/hill_LES_cf_digitized.dat"
SPARTA = [("sparta", "SpaRTA M(1) consistent, xi 0.1"),
          ("sparta2", "SpaRTA M(2) consistent, xi 0.1")]


def _sparta_dir(record):
    return C.P("cases/periodic_hills") / record["case"], str(record["time"])


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(2, 1, height_cm=11.2)
    ax_b, ax_c = axes
    plotted = {}
    uref = C.u_ref(CASE)

    # ------------------------------------------------------------------ (a)
    lb = C.log_beta(CASE)
    L = C.sym_limit([lb])
    xlim, _ = X.hill_axes(ax_b, CASE)
    pc = C.draw_field(ax_b, CASE, lb, style.CMAP_DIVERGING, X.sym_norm(L))
    halo = [pe.withStroke(linewidth=2.1, foreground="white")]
    for values, col, ls in (
            (C.U_reference(CASE)[:, 0] / uref, "black", "solid"),
            (C.U_state(CASE, "inv")[:, 0] / uref, style.ENTITIES["inv"].color, "solid"),
            (C.U_state(CASE, "coupled")[:, 0] / uref,
             style.ENTITIES["ml_coupled"].color, (0, (5, 2, 1, 2)))):
        cs = C.zero_contour(ax_b, CASE, values, colors=[col], linewidths=0.9,
                            linestyles=[ls], zorder=6)
        if cs is not None:
            cs.set_path_effects(halo)
    X.tag(ax_b, "(a)  inferred correction and the reversed-flow boundaries")
    ax_b.set_xlabel("$x/h$")
    ax_b.set_ylabel("$y/h$")
    X.hbar(fig, pc, [ax_b], r"$\log\beta$", shrink=0.6, aspect=32)
    plotted["colour_limit"] = L
    # Panel (a) reads as two flat blocks rather than as a gradient, and the
    # reason is the field and not the scale: the limit here is already this
    # case's own 99.5th percentile, and the correction sits on the bound the
    # inversion clips at over half the domain. The caption says so, from these.
    clip = C.log_beta_clip()
    tol = 1e-6 * max(1.0, clip)
    plotted["log_beta_p1"] = float(np.percentile(lb, 1.0))
    plotted["log_beta_p99"] = float(np.percentile(lb, 99.0))
    plotted["log_beta_clip"] = float(clip)
    plotted["fraction_at_upper_clip"] = float(np.mean(lb >= clip - tol))
    plotted["fraction_at_lower_clip"] = float(np.mean(lb <= -clip + tol))
    plotted["fraction_at_either_clip"] = float(
        np.mean(np.abs(lb) >= clip - tol))

    # ------------------------------------------------------------------ (b)
    xl, cfl = C.read_two_column(C.P(LES_CF))
    ax_c.plot(xl, cfl, color="black", marker="o", ls="none", ms=2.6, mfc="black",
              mew=0.0, zorder=5, label="reference (digitised)")
    plotted["les_cf_points"] = int(xl.size)

    series = [("sa", *C.state_dir(CASE, "baseline")),
              ("sst", *C.state_dir(CASE, "sst")),
              ("inv", *C.state_dir(CASE, "inv")),
              ("ml_frozen", *C.state_dir(CASE, "frozen300")),
              ("ml_coupled", *C.state_dir(CASE, "coupled"))]
    sp = C.load_json(C.P("results/sparta_re10595.json"))
    for key, label in SPARTA:
        series.append((key, *_sparta_dir(sp[label])))
    for key, root, t in series:
        x, cf = C.wall_cf(root, t, uref)
        e = style.ENTITIES[key]
        ax_c.plot(x, cf, color=e.color, ls=e.ls, lw=e.lw, zorder=3, label=e.label)
        plotted[f"{key}_cf_min"] = float(cf.min())
        plotted[f"{key}_cf_max"] = float(cf.max())
    ax_c.axhline(0.0, color="#BBBBBB", lw=0.6, zorder=1)
    xr = float(N.get("topoLesXReatt"))
    ax_c.axvline(xr, color="black", lw=0.8, ls=(0, (1, 2)), zorder=2)
    ax_c.set_xlim(*xlim)
    ax_c.set_xlabel("$x/h$")
    ax_c.set_ylabel("$C_f$")
    style.panel_title(ax_c, "(b)  skin friction on the lower wall")
    plotted["reference_x_reatt"] = xr

    handles, labels = ax_c.get_legend_handles_labels()
    handles.insert(1, Line2D([], [], color="black", lw=0.9))
    labels.insert(1, "reference $u = 0$")
    X.top_legend_rows(fig, handles, labels, ncol=5, pt=7.0)

    ck = N.CASE_KEY[CASE]
    for mk in ("Frozen", "Coupled"):
        for g in ("GainWhole", "GainRecirc", "GainReatt"):
            plotted[f"{mk}_{g}"] = N.get(f"{ck}{mk}{g}")
        plotted[f"{mk}_regions"] = N.get(f"{ck}{mk}Regions")
    for g in ("Whole", "Recirc", "Reatt"):
        plotted[f"headroom_{g}"] = N.get(f"{ck}Headroom{g}")
    for sk in ("SpartaOne", "SpartaTwo"):
        for g in ("RedWhole", "RedRecirc", "RedReatt"):
            plotted[f"{sk}_{g}"] = N.get(f"spRe{sk}{g}")
    plotted["reversed_ref_cells"] = N.get("spReReversedCells")
    plotted["gate_ratio_cell"] = N.get("gateRatioCell")
    plotted["gate_ratio_volume"] = N.get("gateRatioVolume")
    plotted["gate_passed"] = N.get("gatePassed")
    plotted["coupled_secondary_start"] = N.get("topoCoupledSecondaryStart")
    plotted["coupled_secondary_end"] = N.get("topoCoupledSecondaryEnd")

    style.savefig(fig, NAME, panels=(2, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

