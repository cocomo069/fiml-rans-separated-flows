"""F01: the hill family, the step, and where the data live."""

from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F01_geometry"
MESH_STRIDE = 3          # every third mesh line, so the grid reads as a grid
# The five wall lines are separated by grey level. The ramp starts dark enough
# that the gentlest slope is still clearly darker than the mesh behind it: at
# the first draft's start of 0.45 the two lightest labels came out at grey 0.65
# and 0.48 and the lighter one was unreadable at 100 percent print scale.
SLOPE_GREY = (0.58, 0.40)
LABEL_GREY_CEILING = 0.55   # no slope label lighter than this, whatever the ramp


def _mesh_lines(ax, case, stride, color="#B4B4B4", lw=0.32):
    """Mesh lines of a structured front plane, thinned by `stride`.

    Drawing all 14 751 cell outlines at this printed size fills the panel with
    solid grey and the wall lines disappear into it, so every `stride`-th grid
    line is drawn instead and the caption says so. Thinning them also means the
    remaining lines have to carry the grid on their own: at the first draft's
    #DCDCDC and 0.25 pt they vanished at 100 percent print scale, so they are
    darker and slightly heavier here, still well below the wall lines.
    """
    from fiml.observe import _structured_rows
    cfg = C.case_cfg(case)
    cen = C.centres(case)
    nx, ny = _structured_rows(cen[:, :2], cfg.Lx)
    P = C.mesh_geometry(case)["polys"].reshape(ny, nx, 4, 2)
    segs = []
    for j in range(0, ny, stride):
        segs.append(np.concatenate([P[j, :, 0, :], P[j, ::-1, 1, :]], axis=0))
    for i in range(0, nx, stride):
        segs.append(np.concatenate([P[:, i, 0, :], P[::-1, i, 3, :]], axis=0))
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw,
                                     rasterized=True, zorder=1))
    return nx, ny


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(2, 1, height_cm=11.8)
    ax_h, ax_s = axes
    plotted = {}

    # ---------------------------------------------------------------- hills
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("Greys")
    xmax = max(float(C.mesh_geometry(c)["walls"]["bottomWall"][:, 0].max()) for c in C.HILLS)
    ax_h.set_xlim(-0.15, xmax + 0.75)
    ax_h.set_ylim(0.0, X.HILL_YMAX)
    ax_h.set_aspect("equal", adjustable="box")

    nx, ny = _mesh_lines(ax_h, "PH-a10", MESH_STRIDE)
    plotted["mesh_columns"] = nx
    plotted["mesh_rows"] = ny
    plotted["mesh_stride"] = MESH_STRIDE

    alphas = {c: float(N.get(f"{N.CASE_KEY[c]}Alpha")) for c in C.HILLS}
    for case in C.HILLS:
        w = C.mesh_geometry(case)["walls"]["bottomWall"]
        t = (alphas[case] - 0.5) / 1.0
        col = cmap(SLOPE_GREY[0] + SLOPE_GREY[1] * t)
        lab = tuple(min(float(v), LABEL_GREY_CEILING) for v in col[:3])
        ax_h.plot(w[:, 0], w[:, 1], color=col, lw=1.1, zorder=3, solid_capstyle="round")
        # above the crest plateau, never on it: every other wall runs at y = 1
        ax_h.text(float(w[:, 0].max()) + 0.04, 1.06, rf"$\alpha$ = {alphas[case]:.1f}",
                  color=lab, fontsize=7.2, ha="left", va="bottom", zorder=5)
        plotted[f"length_{case}"] = float(w[:, 0].max())
    top = float(C.mesh_geometry("PH-a10")["walls"]["topWall"][:, 1].mean())
    ax_h.plot([-0.15, xmax + 0.75], [top, top], color="#7F7F7F", lw=0.5, zorder=3)
    X.station_lines(ax_h, C.HILL_STATIONS, (0.0, X.HILL_YMAX))
    ax_h.set_xlabel("$x/h$")
    ax_h.set_ylabel("$y/h$")
    style.panel_title(ax_h, "(a)  periodic hills, five slopes")
    ax_h.text(0.995, 0.96,
              f"{X.thousands(N.get('phaTenMeshCells'))} cells\n"
              f"crest Reynolds number {X.thousands(N.get('phaTenCrestRe'))} "
              f"and {X.thousands(N.get('reTenFiveNineFiveCrestRe'))}",
              transform=ax_h.transAxes, ha="right", va="top", fontsize=7.2,
              linespacing=1.35)
    plotted["hill_cells"] = N.get("phaTenMeshCells")
    plotted["crest_Re_5600_family"] = N.get("phaTenCrestRe")
    plotted["crest_Re_high"] = N.get("reTenFiveNineFiveCrestRe")

    # ---------------------------------------------------------------- step
    xlim = (-5.0, 24.0)
    X.step_axes(ax_s, xlim, X.STEP_Y, solid=False)
    polys = C.mesh_geometry(C.BFS)["polys"]
    cen = C.centres(C.BFS)
    keep = (cen[:, 0] >= xlim[0] - 0.2) & (cen[:, 0] <= xlim[1] + 0.2)
    ax_s.add_collection(PolyCollection(polys[keep], facecolors="none",
                                       edgecolors="#DCDCDC", linewidths=0.12,
                                       rasterized=True, zorder=1))
    plotted["step_cells_in_view"] = int(keep.sum())
    C.draw_solid(ax_s, C.BFS, xlim, X.STEP_Y)

    X.window_rectangle(ax_s, C.case_cfg(C.BFS).window)
    op = C.bfs_operator()
    X.station_lines(ax_s, op.stations, X.STEP_Y, color="#555555", lw=0.5)
    for xs in op.stations:
        ax_s.text(xs, 8.45, f"{xs:g}", fontsize=6.8, ha="center", va="top",
                  color="#333333")
    cfx = np.asarray(op.cf_x, dtype=float)
    ax_s.add_collection(LineCollection([[(x, 0.0), (x, 0.3)] for x in cfx],
                                       colors="black", linewidths=0.9, zorder=5))
    ax_s.axvline(-4.0, color="#7F7F7F", lw=0.6, ls=(0, (5, 3)), zorder=2)
    # beside the line, not centred on it: centred, the dashed line runs through
    # the word
    ax_s.text(-3.75, 8.45, "inflow", fontsize=6.8, ha="left", va="top",
              color="#555555")
    ax_s.set_xlabel("$x/H$")
    ax_s.set_ylabel("$y/H$")
    style.panel_title(ax_s, "(b)  backward-facing step, inlet and outlet cropped")
    plotted["step_cf_points"] = int(cfx.size)
    plotted["step_stations"] = [float(s) for s in op.stations]
    plotted["window_cells"] = N.get("bfsWindowCells")
    plotted["step_total_cells"] = N.get("bfsMeshCells")

    handles = [
        Line2D([], [], color="#B4B4B4", lw=0.6, label="mesh, every third line"),
        Line2D([], [], color="#9A9A9A", lw=0.6, ls=(0, (1, 2)), label="profile stations"),
        Line2D([], [], color="black", lw=0.9, label="skin-friction points"),
        Line2D([], [], color="#444444", lw=0.8, ls=(0, (4, 2)), label="correction window"),
    ]
    style.top_legend(fig, handles, [h.get_label() for h in handles])

    style.savefig(fig, NAME, panels=(2, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

