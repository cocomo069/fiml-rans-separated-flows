"""F13: how far the test cases sit from the training features, and whether it matters."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F13_overlap"
CASES = ["PH-a12", "PH-a05", "PH-Re10595", "BFS"]
# the shear layer holds 7 to 28 cells in these records, far too few to plot
REGIONS = [("whole", "whole domain", "#333333", "o"),
           ("recirculation", "recirculation", style.REGION_COLORS["recirculation"], "s"),
           ("attached_bl", "attached boundary layer", style.REGION_COLORS["attached_bl"], "^"),
           ("core", "core", style.REGION_COLORS["core"], "D")]
DX = {"whole": -0.24, "recirculation": -0.08, "attached_bl": 0.08, "core": 0.24}


def main():
    style.apply(width_cm=8.6)
    fig, axes = style.subplots(2, 1, height_cm=11.6)
    ax_o, ax_g = axes
    plotted = {}
    fo = C.load_json(C.P("results/feature_overlap.json"))
    pos = np.arange(len(CASES))

    for reg, label, col, mk in REGIONS:
        ys = []
        for case in CASES:
            rec = fo["held_out"][case]
            if reg == "whole":
                v = float(rec["ood_fraction_cells"])
                n = int(rec["n_cells"])
            else:
                v = float(rec["regions"][reg]["ood_fraction_cells"])
                n = int(rec["regions"][reg]["n_cells"])
            ys.append(v)
            plotted[f"{case}_{reg}_ood"] = v
            plotted[f"{case}_{reg}_cells"] = n
        ax_o.plot(pos + DX[reg], ys, color=col, marker=mk, ls="none", ms=4.6,
                  mfc=col, mec=col, label=label)
    ax_o.set_xticks(pos)
    ax_o.set_xticklabels(
        [f"{style.CASE_DISPLAY[c]}\n{X.thousands(plotted[f'{c}_whole_cells'])} cells"
         for c in CASES], fontsize=7.0)
    ax_o.set_xlim(-0.6, len(CASES) - 0.4)
    ax_o.set_ylim(0.0, 1.06)
    ax_o.set_ylabel("fraction of cells out of range")
    style.panel_title(ax_o, "(a)  distance from the training features, by region")
    keys = [(Line2D([], [], color=c, marker=m, ls="none", ms=4.6), lab)
            for _, lab, c, m in REGIONS]
    X.top_legend_rows(fig, [h for h, _ in keys], [lab for _, lab in keys],
                      ncol=2, pt=7.0)
    plotted["threshold"] = N.get("oodThreshold")
    plotted["training_pool_cells"] = N.get("oodTrainingCells")

    # ------------------------------------------------------------------ (b)
    e = style.ENTITIES["ml_frozen"]
    quotable = {"PH-a12", "PH-a15", "PH-Re10595"}
    used = []
    for case in CASES:
        rec = fo["held_out"][case]
        g = rec["aposteriori_gain_frozen300_fullbudget"]["whole"]
        x = float(rec["ood_fraction_cells"])
        plotted[f"{case}_gain_whole"] = None if g is None or np.isnan(g) else float(g)
        if g is None or (isinstance(g, float) and np.isnan(g)):
            ax_g.plot([x], [0.0], color="#888888", marker="x", ls="none", ms=5.0,
                      mew=1.1, zorder=3)
            ax_g.annotate("no quotable gain", (x, 0.0), textcoords="offset points",
                          xytext=(-4, 7), ha="right", va="bottom", fontsize=6.8,
                          color="#555555")
            continue
        used.append(case)
        ax_g.plot([x], [100.0 * g], color=e.color, marker=e.marker, ls="none",
                  ms=5.0, mfc=e.color, mec=e.color, zorder=3)
        # label inside the axes on the side with room, so the rightmost point
        # does not push its name off the canvas
        left = x > 0.55
        ax_g.annotate(style.CASE_DISPLAY[case], (x, 100.0 * g),
                      textcoords="offset points",
                      xytext=(-6 if left else 6, 4),
                      ha="right" if left else "left", va="bottom", fontsize=6.8)
    ax_g.axhline(0.0, color="#BBBBBB", lw=0.6, zorder=1)
    gains = [v for k, v in plotted.items() if k.endswith("_gain_whole") and v is not None]
    ax_g.set_ylim(-6.0, 100.0 * max(gains) * 1.22)
    ax_g.set_xlim(0.0, 1.0)
    ax_g.set_xlabel("fraction of cells out of range")
    ax_g.set_ylabel("whole-field gain (percent)")
    style.panel_title(ax_g, "(b)  gain against distance, frozen injection")
    plotted["cases_used_in_panel_b"] = used

    for s, sk in (("Pearson", "pearson"), ("Spearman", "spearman")):
        plotted[f"{sk}_whole"] = N.get(f"ood{s}Whole")
        plotted[f"{sk}_reatt"] = N.get(f"ood{s}Reatt")
    plotted["n_used"] = N.get("oodNUsedWhole")
    plotted["n_cases"] = N.get("oodCorrelationN")

    style.savefig(fig, NAME, panels=(2, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

