"""F12: the hill-trained closure carried across to the step."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F12_step"
# A plotting definition, not a result.
PROFILE_SCALE = 3.0
# The dotted series is the second training pool, which has the step's own
# correction window in it. It is drawn because the contrast is the point of the
# figure, and it is labelled as what it is: on this case it is in sample, not a
# hold-out, and not an input-set ablation.
SERIES = [("sa", "baseline", "B"), ("inv", "inv", "B"),
          ("ml_frozen", "frozen300", "B"), ("ml_coupled", "coupled", "B"),
          ("ml_frozen_A", "frozen300", "A")]
IN_SAMPLE_LABEL = "closure trained with the step included, frozen (in sample)"


def _model_profiles(U):
    op = C.bfs_operator()
    out = {}
    for s in op.stations:
        out[float(s)] = C.bfs_station_profile(U, s)
    return out


def _experiment_profiles():
    op = C.bfs_operator()
    d = op.target()
    u = d[:op.n_prof]
    out = {}
    for s in op.stations:
        m = np.asarray(op.prof_station) == float(s)
        out[float(s)] = (np.asarray(op.prof_y)[m], u[m])
    return out


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(3, 1, height_cm=15.0)
    ax_b, ax_p, ax_c = axes
    plotted = {}
    op = C.bfs_operator()
    uref = C.u_ref(C.BFS)

    # ------------------------------------------------------------------ (a)
    lb = np.log(C.read_values(C.beta_path(C.BFS), C.ncells(C.BFS)))
    L = C.sym_limit([lb])
    xlim = (-1.5, 20.5)
    X.step_axes(ax_b, xlim, (0.0, 4.6), solid=False)
    pc = C.draw_field(ax_b, C.BFS, lb, style.CMAP_DIVERGING, X.sym_norm(L))
    C.draw_solid(ax_b, C.BFS, xlim, (0.0, 4.6))
    X.window_rectangle(ax_b, C.case_cfg(C.BFS).window, taper=True, color="#222222")
    X.station_lines(ax_b, op.stations, (0.0, 4.6), color="#444444", lw=0.5, zorder=4)
    X.tag(ax_b, "(a)  inferred correction in the window")
    ax_b.set_xlabel("$x/H$")
    ax_b.set_ylabel("$y/H$")
    X.hbar(fig, pc, [ax_b], r"$\log\beta$", shrink=0.6, aspect=32)
    plotted["colour_limit"] = L
    plotted["window_cells"] = N.get("bfsWindowCells")

    # ------------------------------------------------------------------ (b)
    exp = _experiment_profiles()
    for s, (y, u) in exp.items():
        ax_p.plot(s + PROFILE_SCALE * u, y, color="black", marker="o", ls="none",
                  ms=2.4, mew=0.0, zorder=5)
    handles = [Line2D([], [], color="black", marker="o", ls="none", ms=3.2,
                      label="experiment")]
    for key, state, variant in SERIES:
        U = C.U_state(C.BFS, state, variant)
        prof = _model_profiles(U)
        e = style.ENTITIES[key]
        for s, (y, u) in prof.items():
            ax_p.plot(s + PROFILE_SCALE * u, y, color=e.color, ls=e.ls, lw=e.lw,
                      zorder=3)
        h = Line2D([], [], **e.line())
        if variant == "A":
            h.set_label(IN_SAMPLE_LABEL)
        handles.append(h)
        plotted[f"{key}_u_at_x1_max"] = float(np.max(prof[1.0][1]))
    ax_p.set_xlim(0.0, 14.0)
    ax_p.set_ylim(0.0, 8.6)
    ax_p.set_xlabel(rf"$x/H + {PROFILE_SCALE:g}\,u/U_{{\mathrm{{ref}}}}$")
    ax_p.set_ylabel("$y/H$")
    style.panel_title(ax_p, "(b)  streamwise velocity at four stations")

    # ------------------------------------------------------------------ (c)
    xe, cfe, erre = C.bfs_exp_cf()
    m = (xe >= 0.0) & (xe <= 25.0)   # the wall downstream of the step only
    ax_c.errorbar(xe[m], cfe[m], yerr=erre[m], color="black", marker="o", ls="none",
                  ms=3.0, mew=0.0, elinewidth=0.8, capsize=2.2, zorder=5)
    for key, state, variant in SERIES:
        root, t = C.state_dir(C.BFS, state, variant)
        x, cf = C.wall_cf(root, t, uref)
        e = style.ENTITIES[key]
        sel = (x >= -1.0) & (x <= 25.0)
        ax_c.plot(x[sel], cf[sel], color=e.color, ls=e.ls, lw=e.lw, zorder=3)
        # the operator's own 13 observed values, as a check on the curve
        g = op.extract(root, t)[-len(op.cf_x):]
        near = np.interp(np.asarray(op.cf_x), x, cf)
        rel = float(np.max(np.abs(g - near)) / max(np.max(np.abs(g)), 1e-12))
        plotted[f"{key}_cf_curve_vs_observed_rel"] = rel
        plotted[f"{key}_cf_min"] = float(cf[sel].min())
    ax_c.axhline(0.0, color="#BBBBBB", lw=0.6, zorder=1)
    xr_lo, xr_hi = 6.16, 6.36
    plotted["experiment_x_reatt"] = N.get("stepExpXr")
    plotted["experiment_x_reatt_uncertainty"] = N.get("stepExpXrUnc")
    lo = float(N.get("stepExpXr")) - float(N.get("stepExpXrUnc"))
    hi = float(N.get("stepExpXr")) + float(N.get("stepExpXrUnc"))
    ax_c.axvspan(lo, hi, color="#DDDDDD", zorder=0.5)
    ax_c.set_xlim(-1.0, 25.0)
    ax_c.set_xlabel("$x/H$")
    ax_c.set_ylabel("$C_f$")
    style.panel_title(ax_c, "(c)  skin friction on the wall downstream of the step")

    handles.append(Line2D([], [], color="#DDDDDD", lw=5.0,
                          label="measured reattachment band"))
    X.top_legend_rows(fig, handles, [h.get_label() for h in handles], ncol=4, pt=7.0)

    for st, sk in (("Baseline", "baseline"), ("Inversion", "inversion")):
        for m_, mk in (("EProf", "E_prof"), ("EProfLow", "E_prof_low"), ("ECf", "E_cf"),
                       ("XrErr", "x_r_error")):
            plotted[f"{sk}_{mk}"] = N.get(f"bfs{st}{m_}")
    for m_, mk in (("EProf", "E_prof"), ("EProfLow", "E_prof_low"), ("ECf", "E_cf"),
                   ("XrErr", "x_r_error")):
        plotted[f"resolution_{mk}"] = N.get(f"bfsResolution{m_}")
        plotted[f"headroom_{mk}"] = N.get(f"bfsHeadroom{m_}")
        plotted[f"meaningful_{mk}"] = N.get(f"bfsMeaningful{m_}")
    for vk, vlabel in (("", "variant B"), ("VariantA", "variant A")):
        for mk_ in ("Frozen", "Coupled"):
            plotted[f"{vlabel}_{mk_}_E_cf"] = N.get(f"bfs{vk}{mk_}ECf")
            plotted[f"{vlabel}_{mk_}_x_r"] = N.get(f"bfs{vk}{mk_}Xr")
            plotted[f"{vlabel}_{mk_}_gain_cf"] = N.get(f"bfs{vk}{mk_}GainCf")
            plotted[f"{vlabel}_{mk_}_regions"] = N.get(f"bfs{vk}{mk_}Regions")

    style.savefig(fig, NAME, panels=(3, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

