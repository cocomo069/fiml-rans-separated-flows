"""F02: the baseline bubble against the reference on two slopes."""

from __future__ import annotations

import numpy as np

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F02_baseline"
CASES = ["PH-a10", "PH-a15"]


def _wall_ticks(ax, bub, ylim, dy=0.24):
    for key in ("x_sep", "x_reatt"):
        x = float(bub[key])
        ax.plot([x, x], [ylim[0], ylim[0] + dy], color="black", lw=1.2, zorder=6,
                solid_capstyle="butt")


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(2, 2, height_cm=8.0)
    plotted = {}

    fields, bubbles = {}, {}
    for case in CASES:
        ub = C.u_ref(case)
        fields[(case, "ref")] = C.U_reference(case)[:, 0] / ub
        fields[(case, "sa")] = C.U_state(case, "baseline")[:, 0] / ub
        bubbles[(case, "ref")] = C.bubble_reference(case)
        bubbles[(case, "sa")] = C.bubble(*C.state_dir(case, "baseline"))
    norm = X.zero_centred_norm(list(fields.values()))
    plotted["u_min"] = float(norm.vmin)
    plotted["u_max"] = float(norm.vmax)

    xmax = max(X.hill_limits(c)[0][1] for c in CASES)
    xlim = (0.0, xmax)
    pc = None
    letters = style.letters(4)
    for r, case in enumerate(CASES):
        for c, (state, title) in enumerate((("ref", "reference"), ("sa", "SA baseline"))):
            ax = axes[r][c]
            _, ylim = X.hill_axes(ax, case, xlim=xlim)
            pc = C.draw_field(ax, case, fields[(case, state)], style.CMAP_DIVERGING, norm)
            C.zero_contour(ax, case, fields[(case, state)], colors="black",
                           linewidths=0.8, zorder=4)
            _wall_ticks(ax, bubbles[(case, state)], ylim)
            X.tag(ax, f"{letters[2 * r + c]}  {style.CASE_DISPLAY[case]}, {title}")
            ax.set_xlabel("$x/h$") if r == 1 else ax.set_xticklabels([])
            ax.set_ylabel("$y/h$") if c == 0 else ax.set_yticklabels([])
            b = bubbles[(case, state)]
            plotted[f"{case}_{state}_x_sep"] = float(b["x_sep"])
            plotted[f"{case}_{state}_x_reatt"] = float(b["x_reatt"])
            plotted[f"{case}_{state}_regions"] = int(b["n_regions"])
            plotted[f"{case}_{state}_secondary"] = [list(map(float, s))
                                                    for s in b.get("secondary", [])]

    X.hbar(fig, pc, list(axes.ravel()), "$u/U_b$")
    for case in CASES:
        ck = N.CASE_KEY[case]
        plotted[f"{case}_reatt_error_pct"] = N.get(f"{ck}SaReattErrorPct")

    style.savefig(fig, NAME, panels=(2, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

