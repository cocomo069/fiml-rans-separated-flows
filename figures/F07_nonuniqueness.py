"""F07: three inversions of one hill that differ only in the initial ensemble."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F07_nonuniqueness"
CASE = "PH-a12"
SEEDS = (1, 2, 3)
BAR_CASES = C.SEED_CASES     # all five, the middle slope included
REGIONS = [("recirculation_base", "baseline recirculation"),
           ("reversed_reference", "reference reversed flow")]


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(3, 2, height_cm=12.6)
    plotted = {}
    blue = style.ENTITIES["inv"].color

    lb = {s: C.log_beta(CASE, s) for s in SEEDS}
    L = C.sym_limit(list(lb.values()))
    norm = X.sym_norm(L)
    plotted["colour_limit"] = L
    xlim = X.hill_limits(CASE)[0]

    pc = None
    for i, s in enumerate(SEEDS):
        ax = axes[i][0]
        X.hill_axes(ax, CASE, xlim=xlim)
        pc = C.draw_field(ax, CASE, lb[s], style.CMAP_DIVERGING, norm)
        C.zero_contour(ax, CASE, C.U_reference(CASE)[:, 0] / C.u_ref(CASE),
                       colors="black", linewidths=0.65, zorder=4)
        X.tag(ax, f"({chr(97 + 2 * i)})  initial ensemble {s}")
        ax.set_ylabel("$y/h$")
        ax.set_xlabel("$x/h$") if i == 2 else ax.set_xticklabels([])
        plotted[f"seed{s}_log_beta_min"] = float(lb[s].min())
        plotted[f"seed{s}_log_beta_max"] = float(lb[s].max())
    X.hbar(fig, pc, [axes[i][0] for i in range(3)], r"$\log\beta$", shrink=0.95)

    # (b) misfit histories
    ax = axes[0][1]
    tau2 = float(N.get("tauSquared"))
    # beta = 1 is the same state for all three, so the shared starting misfit
    # comes from the campaign record; the seed records hold only the updates.
    m0 = float(C.campaign(CASE)["sanity"]["misfit_at_beta1"])
    plotted["misfit_at_no_correction"] = m0
    for s in SEEDS:
        r = C.seed_result(CASE, s)
        m = [m0] + [float(v) for v in r["eki"]["misfit_history"]]
        ax.plot(np.arange(len(m)) - 1, m, color=blue, ls=style.SEED_LS[s], lw=1.1,
                marker="o", ms=3.0, mfc=blue, mec=blue,
                label=f"initial ensemble {s}")
        plotted[f"seed{s}_misfit_final"] = m[-1]
        plotted[f"seed{s}_iterations"] = int(r["eki"]["n_iter_run"])
        plotted[f"seed{s}_stop"] = r["eki"]["stop_reason"]
    ax.axhline(tau2, color="#7F7F7F", lw=0.8, ls=(0, (5, 3)), zorder=1)
    ax.text(0.015, tau2, rf"$\tau^2$ = {tau2:.2f}", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", fontsize=7.2, color="#555555")
    ax.set_yscale("log")
    ax.set_yticks([2, 3, 5, 10, 20])
    ax.set_yticks([], minor=True)
    ax.set_yticklabels(["2", "3", "5", "10", "20"])
    ax.set_xlabel("update")
    ax.set_ylabel(r"whitened misfit  $M_n$")
    ax.legend(loc="upper right", frameon=False, fontsize=7.0, handletextpad=0.5)
    style.panel_title(ax, "(b)  misfit")

    # (d) near-wall streamwise velocity
    ax = axes[1][1]
    ub = C.u_ref(CASE)
    xw, u_ref_w = C.near_wall_u(CASE, C.U_reference(CASE))
    ax.plot(xw, u_ref_w / ub, **style.ENTITIES["ref"].line())
    _, u_sa = C.near_wall_u(CASE, C.U_state(CASE, "baseline"))
    ax.plot(xw, u_sa / ub, **style.ENTITIES["sa"].line())
    curves = []
    for s in SEEDS:
        _, u = C.near_wall_u(CASE, C.U_seed(CASE, s))
        curves.append(u / ub)
        ax.plot(xw, u / ub, color=blue, ls=style.SEED_LS[s], lw=1.1,
                label=f"initial ensemble {s}")
    pair_max = max(float(np.max(np.abs(curves[i] - curves[j])))
                   for i in range(3) for j in range(i + 1, 3))
    plotted["near_wall_max_pairwise_difference"] = pair_max
    ax.axhline(0.0, color="#BBBBBB", lw=0.5, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_xlabel("$x/h$")
    ax.set_ylabel(r"near-wall $u/U_b$")
    style.panel_title(ax, "(d)  near-wall velocity")
    # upper left, which is empty: every curve hugs zero until the crest peak at
    # the right-hand end. The previous placement sat on the stretch of wall
    # where the three inversions are meant to be compared.
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.6,
              handletextpad=0.4, columnspacing=0.9, labelspacing=0.25,
              borderpad=0.1)

    # (f) seed spread by region
    ax = axes[2][1]
    w = 0.34
    pos = np.arange(len(BAR_CASES))
    colors = {"recirculation_base": style.REGION_COLORS["recirculation"],
              "reversed_reference": style.ENTITIES["ref"].color}
    ticklabels = []
    for j, (reg, label) in enumerate(REGIONS):
        vals, cells = [], []
        for case in BAR_CASES:
            ck = N.CASE_KEY[case]
            rk = "Recirc" if reg == "recirculation_base" else "Reversed"
            vals.append(float(N.get(f"{ck}Seed{rk}Rms")))
            cells.append(int(N.get(f"{ck}Seed{rk}Cells")))
            plotted[f"{case}_{reg}_rms"] = vals[-1]
            plotted[f"{case}_{reg}_cells"] = cells[-1]
        ax.bar(pos + (j - 0.5) * w, vals, width=w, color=colors[reg], ec="none",
               label=label)
        if j == 0:
            first_cells = cells
        else:
            second_cells = cells
    for case, c1, c2 in zip(BAR_CASES, first_cells, second_cells):
        # the word "cells" is in the panel title: at five groups it made the
        # tick labels wide enough to run into each other
        ticklabels.append(f"{style.CASE_DISPLAY[case]}\n{c1} / {c2}")
    ax.set_xticks(pos)
    ax.set_xticklabels(ticklabels, fontsize=7.0)
    ax.set_ylabel(r"RMS $\Delta\log\beta$")
    ax.legend(loc="upper right", frameon=False, fontsize=7.0, handletextpad=0.5)
    ax.set_ylim(0, max(plotted[f"{c}_{r}_rms"] for c in BAR_CASES
                       for r, _ in REGIONS) * 1.42)
    ax.tick_params(axis="x", labelsize=6.4)
    style.panel_title(ax, "(f)  spread between the three inversions")

    plotted["rms_min"] = N.get("seedRmsMin")
    plotted["rms_max"] = N.get("seedRmsMax")
    plotted["cells_min"] = N.get("seedCellsMin")
    plotted["cells_max"] = N.get("seedCellsMax")

    style.savefig(fig, NAME, panels=(3, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)




