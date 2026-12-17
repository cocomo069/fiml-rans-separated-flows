"""F10: what the learned closure recovers, case by case."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F10_aposteriori"
ORDER = C.APOST_ORDER
SERIES = [("sa", "Baseline", None), ("inv", "Inversion", None),
          ("ml_frozen", "Frozen", "frozen300"), ("ml_coupled", "Coupled", "coupled")]
OFFSET = {"sa": -0.30, "inv": -0.10, "ml_frozen": 0.10, "ml_coupled": 0.30}
SEED_CASES = set(C.SEED_CASES)   # all five, the middle slope included
METRICS = [("EWhole", r"whole-field $E_U$", "Whole"),
           ("ERecirc", r"recirculation $E_U$", "Recirc"),
           ("ReattErr", r"reattachment error ($h$)", "Reatt")]
SEED_FIELD = {"EWhole": ("E_U", "whole_field", "recovered"),
              "ERecirc": ("E_U", "recirculation_only", "recovered"),
              "ReattErr": ("reattachment_error", "recovered")}


def seed_range(case, metric):
    if case not in SEED_CASES:
        return None
    vals = []
    for s in (1, 2, 3):
        node = C.seed_result(case, s)
        for k in SEED_FIELD[metric]:
            node = node[k]
        vals.append(float(node))
    return min(vals), max(vals)


def main():
    style.apply(width_cm=8.6)
    fig, axes = style.subplots(3, 1, height_cm=14.0)
    plotted = {}
    pos = np.arange(len(ORDER))

    for row, (mk, ylabel, band_key) in enumerate(METRICS):
        ax = axes[row]
        for key, prefix, mode in SERIES:
            e = style.ENTITIES[key]
            xs = pos + OFFSET[key]
            ys, errs = [], []
            for case in ORDER:
                ck = N.CASE_KEY[case]
                ys.append(float(N.get(f"{ck}{prefix}{mk}")))
                if mode is None:
                    errs.append(0.0)
                else:
                    errs.append(float(N.get(f"{ck}{'Frozen' if mode == 'frozen300' else 'Coupled'}Band{band_key}")))
                plotted[f"{case}_{key}_{mk}"] = ys[-1]
                if mode is not None:
                    plotted[f"{case}_{key}_{mk}_band"] = errs[-1]
            ax.errorbar(xs, ys, yerr=errs, color=e.color, marker=e.marker, ls="none",
                        ms=4.4, mfc=e.color if e.filled else "white", mec=e.color,
                        mew=0.9, elinewidth=0.9, capsize=2.6, zorder=3, label=e.label)
            if key == "inv":
                for j, case in enumerate(ORDER):
                    rng = seed_range(case, mk)
                    if rng is None:
                        continue
                    ax.plot([xs[j], xs[j]], list(rng), color=e.color, lw=0.8,
                            alpha=0.75, zorder=2)
                    plotted[f"{case}_seed_range_{mk}"] = list(rng)
        ax.set_xticks(pos)
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.axvline(2.5, color="#C8C8C8", lw=0.7, zorder=0.5)
        if row == 2:
            ax.set_xticklabels([style.CASE_DISPLAY[c] for c in ORDER], rotation=38,
                               ha="right", fontsize=7.2)
            ax.set_ylim(bottom=0.0)
        else:
            ax.set_xticklabels([])
        lo = min(plotted[f"{c}_{k}_{mk}"] for c in ORDER for k, _, _ in SERIES)
        hi = max(plotted[f"{c}_{k}_{mk}"] for c in ORDER for k, _, _ in SERIES)
        pad = 0.10 * (hi - lo)
        ax.set_ylim(min(0.0, lo - pad) if row < 2 else 0.0, hi + pad)
        style.panel_title(ax, f"({chr(97 + row)})")

    axes[2].text(1.0, -0.42, "training", transform=axes[2].get_xaxis_transform(),
                 ha="center", va="top", fontsize=7.2, color="#555555")
    axes[2].text(4.0, -0.42, "held out", transform=axes[2].get_xaxis_transform(),
                 ha="center", va="top", fontsize=7.2, color="#555555")

    handles = [Line2D([], [], **style.ENTITIES[k].point(ms=4.4)) for k, _, _ in SERIES]
    X.top_legend_rows(fig, handles, [style.ENTITIES[k].label for k, _, _ in SERIES],
                      ncol=2)

    for case in ORDER:
        ck = N.CASE_KEY[case]
        plotted[f"{case}_recirc_cells"] = N.get(f"{ck}RecircCells")
        plotted[f"{case}_headroom_reatt"] = N.get(f"{ck}HeadroomReatt")
        plotted[f"{case}_reatt_quotable"] = N.get(f"{ck}ReattQuotable")
        plotted[f"{case}_coupled_regions"] = N.get(f"{ck}CoupledRegions")
        plotted[f"{case}_frozen_regions"] = N.get(f"{ck}FrozenRegions")
    plotted["largest_band_points"] = N.get("bandPtsMax")
    plotted["largest_frozen_band_points"] = N.get("frozenBandPtsMax")

    style.savefig(fig, NAME, panels=(3, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

