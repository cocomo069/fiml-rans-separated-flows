"""F06: where the flow runs backwards along the lower wall, six cases."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F06_topology"
ROWS = ["ref", "sa", "inv", "ml_frozen", "ml_coupled"]
ROW_STATE = {"sa": "baseline", "inv": "inv", "ml_frozen": "frozen300",
             "ml_coupled": "coupled"}
CASES = C.HILLS + [C.RE]
XPAD = 0.015               # margin past the last cell, so no bar meets the spine
AP_KEY = {"sa": ("baseline",), "inv": ("inversion",), "ml_frozen": ("ml", "frozen300"),
          "ml_coupled": ("ml", "coupled")}


def _bubble(case, row):
    if row == "ref":
        return C.bubble_reference(case)
    return C.bubble(*C.state_dir(case, ROW_STATE[row]))


def _unwrap(intervals, case, xmax):
    """Intervals a reader can see, from intervals the scorer recorded.

    A reversed-flow region that straddles the periodic seam is recorded as
    (a, b + Lx), so its far end lies outside the drawn domain and the bar runs
    off the panel and is cut by the spine. Drawn, it is two bars: one to the
    end of the domain and one from the start. The modulus is the same Lx the
    scorer added, read from the case, so the two can never disagree.
    """
    Lx = float(C.case_cfg(case).Lx)
    out = []
    for a, b in intervals:
        if b <= xmax:
            out.append((a, b))
            continue
        out.append((a, xmax))
        end = b - Lx
        if end > 0.0:
            out.append((0.0, min(end, xmax)))
    return out


def _expected_regions(rec, row):
    if row == "ref":
        return int(rec["reference_n_regions"])
    node = rec
    for k in AP_KEY[row]:
        node = node[k]
    return int(node["n_regions"])


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(3, 2, height_cm=11.4)
    plotted = {}
    ap = C.aposteriori()

    for k, case in enumerate(CASES):
        ax = axes[k // 2][k % 2]
        xmax = X.hill_limits(case)[0][1]
        # A reversed-flow interval that runs to the end of the domain would be
        # cut by the panel spine and read as a bar with no end, so the axis is
        # carried a little past the last cell.
        ax.set_xlim(0.0, xmax * (1.0 + XPAD))
        ax.set_ylim(len(ROWS) - 0.5, -0.5)
        rec = ap[case]
        for j, row in enumerate(ROWS):
            bub = _bubble(case, row)
            got = int(bub["n_regions"])
            want = _expected_regions(rec, row)
            if got != want:
                raise ValueError(f"{case} {row}: {got} reversed-flow regions here, "
                                 f"{want} in the scored record")
            primary, secondary = X.intervals_of(bub)
            col = style.ENTITIES[row].color
            X.barcode_row(ax, j, primary, col, xmax=xmax)
            X.barcode_row(ax, j, _unwrap(secondary, case, xmax), col, height=0.40,
                          xmax=xmax, secondary=True)
            ax.plot([0, xmax], [j, j], color="#E4E4E4", lw=0.4, zorder=1)
            plotted[f"{case}_{row}_x_sep"] = float(bub["x_sep"])
            plotted[f"{case}_{row}_x_reatt"] = float(bub["x_reatt"])
            plotted[f"{case}_{row}_regions"] = got
            plotted[f"{case}_{row}_secondary"] = [list(map(float, s)) for s in secondary]
        xr = float(C.bubble_reference(case)["x_reatt"])
        ax.axvline(xr, color="black", lw=0.8, ls=(0, (1, 2)), zorder=5)
        ax.set_yticks(range(len(ROWS)))
        if k % 2 == 0:
            ax.set_yticklabels([style.ENTITIES[r].label for r in ROWS], fontsize=7.2)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        if k // 2 == 2:
            ax.set_xlabel("$x/h$")
        style.panel_title(ax, f"({chr(97 + k)})  {style.CASE_DISPLAY[case]}, "
                              f"{C.ROLE_DETAIL[case]}")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)

    handles = [Rectangle((0, 0), 1, 1, fc="#8A8A8A", ec="none", label="primary region"),
               Rectangle((0, 0), 1, 1, fc="#D3D3D3", ec="#8A8A8A", lw=0.6,
                         label="further reversed regions"),
               Line2D([], [], color="black", lw=0.8, ls=(0, (1, 2)),
                      label="reference reattachment")]
    style.top_legend(fig, handles, [h.get_label() for h in handles])

    for case in CASES:
        ck = N.CASE_KEY[case]
        plotted[f"{case}_ref_x_reatt"] = N.get(f"{ck}RefXReatt")
    plotted["Re_coupled_gain_recirc"] = N.get("reTenFiveNineFiveCoupledGainRecirc")
    plotted["Re_coupled_secondary_start"] = N.get("topoCoupledSecondaryStart")
    plotted["Re_coupled_secondary_end"] = N.get("topoCoupledSecondaryEnd")

    style.savefig(fig, NAME, panels=(3, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

