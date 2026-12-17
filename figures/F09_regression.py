"""F09: how well the network fits the correction, and how little that transfers."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F09_regression"
FEATURES = [f"eta{i}" for i in range(1, 8)]
WEIGHTS = "results/weights/mlp_all7.txt"
SPLITS = [("train_pooled", "training pool"), ("loco_PH-a08", "leave out PH-a08"),
          ("loco_PH-a10", "leave out PH-a10"), ("loco_PH-a15", "leave out PH-a15"),
          ("heldout_PH-a12", "held out PH-a12"), ("heldout_PH-a05", "held out PH-a05")]
MODEL_STYLE = {"MLP": (style.BLUE, "D", -0.22), "RF": (style.GREEN, "o", 0.0),
               "GBT": (style.ORANGE, "^", 0.22)}


def _pool(cases):
    """The pooled arrays exactly as the regression pipeline builds them.

    Two details decide whether the panel agrees with the table it quotes.
    The weight comes from the ensemble spread, not the cell volume. And it is
    normalised once over the pooled cells, not per case: normalising per case
    and concatenating shifts the weighted mean and moves R^2 by half a point.
    """
    from fiml.train import load_case_data, pool_cases
    p = pool_cases([load_case_data(c) for c in cases], FEATURES)
    return p["X"], p["y"], p["w"]


def _r2(y, p, w):
    from fiml.train import weighted_r2
    return float(weighted_r2(y, p, w))


def _hex(ax, y, p, title, r2_table):
    """Hexbin with limits from the 0.5 to 99.5 percentiles of both axes, so one
    panel whose prediction runs far outside the clip does not flatten the other
    two. The number of points outside the view is returned and reported."""
    both = np.concatenate([y, p])
    lo, hi = np.percentile(both, [0.5, 99.5])
    pad = 0.06 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    outside = int(np.sum((y < lo) | (y > hi) | (p < lo) | (p > hi)))
    hb = ax.hexbin(y, p, gridsize=52, cmap="Greys", bins="log", mincnt=1,
                   linewidths=0.0, rasterized=True, extent=(lo, hi, lo, hi))
    ax.plot([lo, hi], [lo, hi], color=style.VERMILLION, lw=0.8, ls=(0, (4, 2)),
            zorder=4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    style.panel_title(ax, f"{title},  $R^2$ = {r2_table:+.2f}")
    if outside:
        ax.text(0.97, 0.03, f"{outside} cells outside the view",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8,
                color="#555555")
    return hb, outside


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(2, 2, height_cm=13.2)
    plotted = {}

    rt = C.load_csv(C.P("results/regression_table.csv"))

    def table_r2(model, split, col="r2_whole"):
        return float(C.csv_row(rt, variant="B", feature_set="all7", model=model,
                               split=split)[col])

    panels = [("training pool (three hills)", C.TRAIN, "train_pooled"),
              ("held out PH-a12", ["PH-a12"], "heldout_PH-a12"),
              ("held out PH-a05", ["PH-a05"], "heldout_PH-a05")]
    hb = None
    for k, (title, cases, split) in enumerate(panels):
        ax = axes[k // 2][k % 2]
        Xf, y, w = _pool(cases)
        # unclipped, because the table scored the network's raw output; the
        # solver applies the clip and the caption says so
        p, clip = C.mlp_eval(C.P(WEIGHTS), Xf, clip=False)
        r2_here = _r2(y, p, w)
        r2_tab = table_r2("MLP", split)
        if abs(r2_here - r2_tab) > 1e-3:
            raise ValueError(f"{split}: R^2 recomputed here {r2_here:.6f}, "
                             f"scored record {r2_tab:.6f}")
        hb, outside = _hex(ax, y, p, f"({chr(97 + k)})  {title}", r2_tab)
        plotted[f"{split}_points_outside_view"] = outside
        ax.set_xlabel(r"inferred $\log\beta$")
        if k % 2 == 0:
            ax.set_ylabel(r"predicted $\log\beta$")
        plotted[f"{split}_r2_whole"] = r2_tab
        plotted[f"{split}_points"] = int(y.size)
        plotted[f"{split}_clip"] = list(map(float, clip))

    # (d) every split and model
    ax = axes[1][1]
    ax.axhline(0.0, color="#999999", lw=0.6, ls=(0, (1, 2)), zorder=1)
    for model, (col, mk, dx) in MODEL_STYLE.items():
        xs = np.arange(len(SPLITS)) + dx
        ys = [table_r2(model, s) for s, _ in SPLITS]
        ax.plot(xs, ys, color=col, marker=mk, ls="none", ms=5.0, mfc=col, mec=col,
                label=model)
        for s, v in zip([s for s, _ in SPLITS], ys):
            plotted[f"{model}_{s}_r2_whole"] = v
    ax.set_xticks(np.arange(len(SPLITS)))
    ax.set_xticklabels([lab for _, lab in SPLITS], rotation=38, ha="right",
                       fontsize=7.0)
    ax.set_ylabel(r"whole-field $R^2$")
    lo = min(plotted[k] for k in plotted if k.endswith("_r2_whole"))
    ax.set_ylim(min(-0.1, lo - 0.12), 1.0)
    ax.legend(loc="lower left", frameon=False, fontsize=7.2, handletextpad=0.4)
    style.panel_title(ax, "(d)  fit and transfer, all seven features")

    cb = fig.colorbar(hb, ax=[axes[0][0], axes[0][1], axes[1][0]], location="bottom",
                      shrink=0.55, aspect=34, pad=0.03)
    cb.set_label("cells per bin")
    cb.ax.tick_params(labelsize=7.5)

    style.savefig(fig, NAME, panels=(2, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

