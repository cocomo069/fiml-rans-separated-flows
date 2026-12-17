"""F14: the learned closure beside a published algebraic model and a tensor network."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F14_comparison"
CASES = ["PH-a10", "PH-a12", "PH-Re10595"]
METHODS = [("SA baseline", "sa"), ("SST baseline", "sst"),
           ("FIML frozen", "ml_frozen"), ("FIML coupled", "ml_coupled"),
           ("SpaRTA M1", "sparta"), ("SpaRTA M2", "sparta2"),
           ("TBNN frozen", "tbnn"), ("TBNN coupled", "tbnn")]
PANELS = [("E_U_whole", r"whole-field $E_U$"),
          ("E_U_recirc", r"recirculation $E_U$"),
          ("reatt_error", r"reattachment error ($h$)")]
LABEL = {"SA baseline": "SA baseline", "SST baseline": "SST baseline",
         "FIML frozen": "learned closure, frozen",
         "FIML coupled": "learned closure, coupled",
         "SpaRTA M1": r"SpaRTA M(1), $\xi = 0.1$",
         "SpaRTA M2": r"SpaRTA M(2), $\xi = 0.1$",
         "TBNN frozen": "TBNN, frozen (fallback settings)",
         "TBNN coupled": "TBNN, coupled"}


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(2, 2, height_cm=12.4)
    plotted = {}
    df = C.load_csv(C.P("results/comparison_table.csv"))
    n = len(METHODS)
    w = 0.86 / n
    pos = np.arange(len(CASES))
    diverged_seen = False
    extra_seen = False

    # which (case, method) pairs produced more reversed-flow regions than the
    # reference, read from the table's own region column
    ref_regions = {c: float(N.get(f"{N.CASE_KEY[c]}RefRegions")) for c in CASES}
    EXTRA = {}
    for case in CASES:
        for method, _ in METHODS:
            row = C.csv_row(df, case=case, method=method)
            r = row["n_regions"]
            EXTRA[(case, method)] = bool(
                r is not None and not (isinstance(r, float) and np.isnan(r))
                and float(r) > ref_regions[case])
            plotted[f"{case}_{method}_regions"] = (
                None if (isinstance(r, float) and np.isnan(r)) else int(r))

    for p, (col, ylabel) in enumerate(PANELS):
        ax = axes[p // 2][p % 2]
        for j, (method, ent) in enumerate(METHODS):
            e = style.ENTITIES[ent]
            xs = pos + (j - (n - 1) / 2) * w
            for k, case in enumerate(CASES):
                row = C.csv_row(df, case=case, method=method)
                status = str(row["status"])
                v = row[col]
                plotted[f"{case}_{method}_{col}"] = None if (status != "ok") else float(v)
                plotted[f"{case}_{method}_status"] = status
                if status != "ok" or v is None or (isinstance(v, float) and np.isnan(v)):
                    diverged_seen = True
                    ax.plot([xs[k]], [0.035], color="#444444", marker="x", ls="none",
                            ms=5.0, mew=1.2, zorder=4,
                            transform=ax.get_xaxis_transform())
                    continue
                ax.bar(xs[k], float(v), width=w * 0.92,
                       color=e.color if e.filled else "white",
                       edgecolor=e.color, linewidth=0.5, zorder=3)
                # A reattachment error from a bubble carrying a region the
                # reference does not have is not a recovery, however small it
                # is. Mark the bar rather than let it read as the best result.
                if col == "reatt_error" and EXTRA[(case, method)]:
                    ax.plot([xs[k]], [0.055], color="#444444", marker=r"$\dagger$",
                            ls="none", ms=6.0, zorder=5,
                            transform=ax.get_xaxis_transform())
                    extra_seen = True
        ax.set_xticks(pos)
        ax.set_xticklabels([style.CASE_DISPLAY[c] for c in CASES], fontsize=7.4)
        ax.set_xlim(-0.5, len(CASES) - 0.5)
        ax.set_ylabel(ylabel)
        style.panel_title(ax, f"({chr(97 + p)})")

    # ------------------------------------------------------------------ (d)
    ax = axes[1][1]
    ta = C.load_json(C.P("results/tbnn_apriori.json"))
    bw = 0.36
    hp = np.arange(len(C.HILLS))
    sst_v, tbnn_v = [], []
    for case in C.HILLS:
        ck = N.CASE_KEY[case]
        sst_v.append(float(N.get(f"{ck}TbnnFrobSst")))
        tbnn_v.append(float(N.get(f"{ck}TbnnFrobTbnn")))
        plotted[f"{case}_frob_sst"] = sst_v[-1]
        plotted[f"{case}_frob_tbnn"] = tbnn_v[-1]
        plotted[f"{case}_label_cells"] = N.get(f"{ck}TbnnLabelCells")
    ax.bar(hp - bw / 2, sst_v, width=bw, color=style.ENTITIES["sst"].color,
           ec=style.ENTITIES["sst"].color, lw=0.5, label="SST (Boussinesq)")
    ax.bar(hp + bw / 2, tbnn_v, width=bw, color=style.ENTITIES["tbnn"].color,
           ec=style.ENTITIES["tbnn"].color, lw=0.5, label="TBNN")
    ax.set_xticks(hp)
    ax.set_xticklabels([style.CASE_DISPLAY[c] for c in C.HILLS], fontsize=7.4)
    ax.set_ylabel("anisotropy error, Frobenius RMSE")
    ax.set_ylim(0.0, 1.34 * max(max(sst_v), max(tbnn_v)))
    ax.legend(loc="upper left", frameon=False, fontsize=7.2, handletextpad=0.5)
    style.panel_title(ax, "(d)  before the solver runs")

    handles = []
    for m, ent in METHODS:
        e = style.ENTITIES[ent]
        if m == "TBNN coupled":
            handles.append(Line2D([], [], color="#444444", marker="x", ls="none",
                                  ms=5.0, mew=1.2,
                                  label="TBNN, coupled: diverged on every case"))
            continue
        handles.append(Rectangle((0, 0), 1, 1, fc=e.color if e.filled else "white",
                                 ec=e.color, lw=0.5, label=LABEL[m]))
    if extra_seen:
        handles.append(Line2D([], [], color="#444444", marker=r"$\dagger$",
                              ls="none", ms=6.0,
                              label="more reversed regions than the reference"))
    X.top_legend_rows(fig, handles, [h.get_label() for h in handles], ncol=3, pt=7.0)

    plotted["gate_ratio_cell"] = N.get("gateRatioCell")
    plotted["gate_ratio_volume"] = N.get("gateRatioVolume")
    plotted["gate_band_low"] = N.get("gateBandLow")
    plotted["gate_band_high"] = N.get("gateBandHigh")
    plotted["published_ratio_M1"] = N.get("gatePublishedOne")
    plotted["published_ratio_M2"] = N.get("gatePublishedTwo")
    plotted["tbnn_network"] = N.get("tbnnNetwork")
    for case in CASES:
        ck = N.CASE_KEY[case]
        plotted[f"{case}_reversed_ref_cells"] = N.get(f"{ck}ReversedRefCells")

    style.savefig(fig, NAME, panels=(2, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

