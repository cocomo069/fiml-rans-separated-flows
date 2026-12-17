"""F08: the correction against the four features that matter most."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
from figaux import thousands
import fignumbers as N
import style

NAME = "F08_features"
N_FEATURES = 4
CAP_PER_CASE_REGION = 2500
SEED = 0


def top_features(n):
    df = C.load_csv(C.P("results/feature_importance.csv"))
    df = df.sort_values("mean_increase", ascending=False)
    return list(df["feature"])[:n], {r.feature: float(r.mean_increase)
                                     for r in df.itertuples()}


def pooled(features):
    """Subsampled points per region, pooled over the five hills, plus the total
    region sizes so the legend can carry them."""
    rng = np.random.default_rng(SEED)
    pts = {r: {f: [] for f in features} for r in style.REGION_ORDER}
    pts_y = {r: [] for r in style.REGION_ORDER}
    counts = {r: 0 for r in style.REGION_ORDER}
    for case in C.HILLS:
        fp = C.feature_pool(case)
        for r in style.REGION_ORDER:
            m = fp[r].astype(bool)
            counts[r] += int(m.sum())
            idx = C.subsample(m, CAP_PER_CASE_REGION, rng)
            pts_y[r].append(fp["log_beta"][idx])
            for f in features:
                pts[r][f].append(fp[f][idx])
    out = {r: dict(y=np.concatenate(pts_y[r]),
                   **{f: np.concatenate(pts[r][f]) for f in features})
           for r in style.REGION_ORDER}
    return out, counts


def draw(name, features, importance, panels, height_cm):
    style.apply(width_cm=17.8)
    rows = (len(features) + 1) // 2
    fig, axes = style.subplots(rows, 2, height_cm=height_cm)
    axes = np.atleast_2d(axes)
    data, counts = pooled(features)
    plotted = {}

    order = ["core", "attached_bl", "recirculation", "shear_layer"]
    for k, f in enumerate(features):
        ax = axes[k // 2][k % 2]
        ax.axhline(0.0, color="#999999", lw=0.5, ls=(0, (1, 2)), zorder=1)
        for r in order:
            ax.scatter(data[r][f], data[r]["y"], s=2.5, alpha=0.35, linewidths=0,
                       color=style.REGION_COLORS[r], rasterized=True,
                       zorder=2 + order.index(r))
        lo, hi = np.percentile(np.concatenate([data[r][f] for r in order]), [0.5, 99.5])
        pad = 0.04 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel(style.FEATURE_LABELS[f])
        if k % 2 == 0:
            ax.set_ylabel(r"$\log\beta$")
        style.panel_title(ax, f"({chr(97 + k)})  permutation importance {importance[f]:.2f}")
        plotted[f"{f}_importance"] = importance[f]
        plotted[f"{f}_x_low"] = float(lo)
        plotted[f"{f}_x_high"] = float(hi)

    for k in range(len(features), rows * 2):
        axes[k // 2][k % 2].axis("off")

    handles = [Line2D([], [], color=style.REGION_COLORS[r], marker="o", ls="none",
                      ms=4.0, label=f"{style.REGION_LABELS[r]} ({thousands(counts[r])} cells)")
               for r in order]
    style.top_legend(fig, handles, [h.get_label() for h in handles], pt=7.0)
    for r in order:
        plotted[f"{r}_cells"] = counts[r]

    style.savefig(fig, name, panels=panels)
    style.report(name, **plotted)


def main():
    feats, importance = top_features(7)
    chosen = feats[:N_FEATURES]
    print("features chosen by permutation importance:", chosen)
    draw(NAME, chosen, importance, panels=(2, 2), height_cm=11.0)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

