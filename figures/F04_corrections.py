"""F04: the inferred correction on the five hills, and how well the data pin it down."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F04_corrections"
SPREAD_CASE = "PH-a10"


def _overlays(ax, case):
    ub = C.u_ref(case)
    C.zero_contour(ax, case, C.U_reference(case)[:, 0] / ub, colors="black",
                   linewidths=0.65, zorder=4)
    C.zero_contour(ax, case, C.U_state(case, "baseline")[:, 0] / ub, colors="#5A5A5A",
                   linewidths=0.65, linestyles=[(0, (4, 2))], zorder=4)


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(3, 2, height_cm=10.6)
    plotted = {}

    lb = {c: C.log_beta(c) for c in C.HILLS}
    L = C.sym_limit(list(lb.values()))
    norm = X.sym_norm(L)
    plotted["colour_limit"] = L
    plotted["clip"] = C.log_beta_clip()

    slots = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]
    letters = style.letters(6)
    xlim = (0.0, max(X.hill_limits(c)[0][1] for c in C.HILLS))
    pc = None
    for k, case in enumerate(C.HILLS):
        r, c = slots[k]
        ax = axes[r][c]
        _, ylim = X.hill_axes(ax, case, xlim=xlim)
        pc = C.draw_field(ax, case, lb[case], style.CMAP_DIVERGING, norm)
        _overlays(ax, case)
        rec = C.campaign(case)["ridge_shape"]
        ax.plot([rec["x_centroid"]], [rec["y_centroid"]], marker="x", color="black",
                ms=4.5, mew=1.0, ls="none", zorder=6)
        X.tag(ax, f"{letters[k]}  {style.CASE_DISPLAY[case]}")
        ax.set_xlabel("$x/h$") if r == 2 else ax.set_xticklabels([])
        ax.set_ylabel("$y/h$") if c == 0 else ax.set_yticklabels([])
        plotted[f"{case}_ridge_x"] = float(rec["x_centroid"])
        plotted[f"{case}_ridge_y"] = float(rec["y_centroid"])
        plotted[f"{case}_ridge_aspect"] = float(rec["aspect_ratio"])
        plotted[f"{case}_log_beta_min"] = float(lb[case].min())
        plotted[f"{case}_log_beta_max"] = float(lb[case].max())

    ax_s = axes[2][1]
    X.hill_axes(ax_s, SPREAD_CASE, xlim=xlim)
    sd = C.log_beta_std(SPREAD_CASE)
    pc2 = C.draw_field(ax_s, SPREAD_CASE, sd, style.CMAP_SEQUENTIAL,
                       Normalize(vmin=0.0, vmax=float(np.percentile(sd, 99.5))))
    _overlays(ax_s, SPREAD_CASE)
    X.tag(ax_s, f"{letters[5]}  {style.CASE_DISPLAY[SPREAD_CASE]}, ensemble spread")
    ax_s.set_xlabel("$x/h$")
    ax_s.set_yticklabels([])
    plotted["spread_max"] = float(sd.max())
    plotted["spread_colour_limit"] = float(np.percentile(sd, 99.5))

    X.hbar(fig, pc, list(axes.ravel()), r"$\log\beta$")
    X.vbar(fig, pc2, [ax_s], r"std($\log\beta$)", pad=0.02, shrink=1.0, aspect=9)

    handles = [Line2D([], [], color="black", lw=0.65, label="reference $u = 0$"),
               Line2D([], [], color="#5A5A5A", lw=0.65, ls=(0, (4, 2)),
                      label="baseline $u = 0$"),
               Line2D([], [], color="black", marker="x", ls="none", ms=4.5,
                      label="ridge centroid")]
    style.top_legend(fig, handles, [h.get_label() for h in handles])

    for case in C.HILLS:
        ck = N.CASE_KEY[case]
        plotted[f"{case}_reversed_ref_cells"] = N.get(f"{ck}ReversedRefCells")
    plotted["PH-a10_median_beta_recirculation"] = N.get("phaTenMedianBetaRecirc")

    style.savefig(fig, NAME, panels=(3, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

