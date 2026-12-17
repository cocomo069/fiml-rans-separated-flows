"""Drawing helpers shared by the figure scripts.

Everything here is layout, never data selection: the readers live in common.py
and the numbers in fignumbers.py. Kept separate from style.py so the entity map
stays a single short file that is easy to audit.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import common as C
import style

HILL_XMAX = 11.0
HILL_YMAX = 3.036

STEP_Y = (0.0, 9.0)


def hill_limits(case):
    w = C.mesh_geometry(case)["walls"]
    return (0.0, float(w["bottomWall"][:, 0].max())), (0.0, float(w["topWall"][:, 1].mean()))


def hill_axes(ax, case, xlim=None, ylim=None, solid=True):
    xl, yl = hill_limits(case)
    xlim = xlim or xl
    ylim = ylim or yl
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    if solid:
        C.draw_solid(ax, case, xlim, ylim)
    return xlim, ylim


def step_axes(ax, xlim, ylim=STEP_Y, solid=True):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    if solid:
        C.draw_solid(ax, C.BFS, xlim, ylim)
    return xlim, ylim


def sym_norm(L):
    return Normalize(vmin=-L, vmax=L)


def zero_centred_norm(arrays):
    a = np.concatenate([np.asarray(x).ravel() for x in arrays])
    lo, hi = float(a.min()), float(a.max())
    if not (lo < 0 < hi):
        return Normalize(vmin=lo, vmax=hi)
    return TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi)


def hbar(fig, mappable, axes, label, pad=0.02, shrink=0.85, aspect=38):
    """Horizontal colour bar under a row, label as the bar title (a rotated
    vertical label on a full-width row overflows the canvas)."""
    cb = fig.colorbar(mappable, ax=axes, orientation="horizontal", pad=pad,
                      shrink=shrink, aspect=aspect, location="bottom")
    cb.set_label(label)
    cb.ax.tick_params(labelsize=7.5)
    return cb


def vbar(fig, mappable, axes, label, pad=0.015, shrink=0.9, aspect=18):
    cb = fig.colorbar(mappable, ax=axes, orientation="vertical", pad=pad,
                      shrink=shrink, aspect=aspect)
    cb.set_label(label)
    cb.ax.tick_params(labelsize=7.5)
    return cb


def entity_handle(key, kind="line", **kw):
    e = style.ENTITIES[key]
    if kind == "line":
        return Line2D([], [], **e.line(**kw))
    return Line2D([], [], **e.point(**kw))


def draw_line(ax, key, x, y, **kw):
    e = style.ENTITIES[key]
    d = e.line()
    d.update(kw)
    return ax.plot(x, y, **d)[0]


def draw_points(ax, key, x, y, ms=4.5, **kw):
    e = style.ENTITIES[key]
    d = e.point(ms=ms)
    d.update(kw)
    return ax.plot(x, y, **d)[0]


def station_lines(ax, stations, ylim, color="#9A9A9A", lw=0.4, ls=(0, (1, 2)),
                  zorder=0.45):
    """Station markers below the solid fill (zorder 0.5), so a station line
    never appears to run through the wall."""
    for xs in stations:
        ax.plot([xs, xs], [ylim[0], ylim[1]], color=color, lw=lw, ls=ls, zorder=zorder)


def tag(ax, text, pt=8.0, loc="upper left"):
    """In-axes panel tag on a field panel. Nearly opaque: at 0.75 the white box
    takes the colour of whatever is under it and the tag reads as tinted."""
    x, ha = (0.012, "left") if loc.endswith("left") else (0.988, "right")
    y, va = (0.965, "top") if loc.startswith("upper") else (0.035, "bottom")
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=pt,
                   zorder=8,
                   bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none",
                             alpha=0.93))


def top_legend_rows(fig, handles, labels, ncol, pt=7.3, y=1.005):
    """Shared legend above the panels, wrapped onto several rows. A column
    figure cannot hold seven entries in one row."""
    return fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y),
                      ncol=ncol, frameon=False, fontsize=pt,
                      handlelength=2.2, columnspacing=1.1, handletextpad=0.5)


def window_rectangle(ax, window, taper=True, color="#444444"):
    x0, x1 = window["x_min"], window["x_max"]
    y0, y1 = window["y_min"], window["y_max"]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color,
                           lw=0.8, ls=(0, (4, 2)), zorder=4))
    if taper:
        t = window["taper_width"]
        ax.add_patch(Rectangle((x0, y0), t, y1 - y0, fill=True, fc="none", ec=color,
                               hatch="////", lw=0.0, zorder=3.8, alpha=0.55))
        ax.add_patch(Rectangle((x1 - t, y0), t, y1 - y0, fill=True, fc="none", ec=color,
                               hatch="////", lw=0.0, zorder=3.8, alpha=0.55))
        ax.add_patch(Rectangle((x0, y1 - t), x1 - x0, t, fill=True, fc="none", ec=color,
                               hatch="////", lw=0.0, zorder=3.8, alpha=0.55))


def profile_bundle(ax, x_stations, y, values, scale, **kw):
    """Profiles drawn as x_station + scale * value, one polyline per station.
    Returns the first line so it can carry the legend entry."""
    first = None
    for xs, v in zip(x_stations, values):
        ln = ax.plot(xs + scale * np.asarray(v), y[xs], **kw)[0]
        if first is None:
            first = ln
        ln.set_label("_nolegend_")
    if first is not None:
        first.set_label(kw.get("label", "_nolegend_"))
    return first


def barcode_row(ax, y, intervals, color, height=0.62, xmax=None, secondary=False):
    """Reversed-flow intervals as bars on one row of a barcode panel.

    A secondary region is drawn as a pale fill with the entity colour as its
    outline, not as a hatch: on the black reference row a black hatch on black
    is invisible, so the hatch silently stopped distinguishing the two kinds.
    """
    fc = style._blend(color, 0.38) if secondary else color
    ec = color if secondary else "none"
    lw = 0.6 if secondary else 0.0
    for (a, b) in intervals:
        spans = [(a, xmax - a), (0.0, b)] if (xmax is not None and b < a) else [(a, b - a)]
        for x0, w in spans:
            if w <= 0:
                continue
            ax.add_patch(Rectangle((x0, y - height / 2), w, height, fc=fc, ec=ec,
                                   lw=lw, zorder=2))


def intervals_of(bub):
    """(primary, secondary) reversed-flow intervals from a primary_bubble record."""
    primary = [(float(bub["x_sep"]), float(bub["x_reatt"]))]
    secondary = [(float(a), float(b)) for a, b in bub.get("secondary", [])]
    return primary, secondary


def thousands(n):
    return f"{int(round(n)):,}".replace(",", " ")


def finish(fig):
    """Last-chance layout guard: constrained layout is on, so nothing to do
    beyond keeping the call site uniform."""
    return fig
