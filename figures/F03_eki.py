"""F03: how the seven inversions converged."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "F03_eki"
CASES = C.HILLS + [C.RE, C.BFS]


def main():
    style.apply(width_cm=8.6)
    fig, axes = style.subplots(2, 1, height_cm=11.0)
    ax_m, ax_s = axes
    plotted = {}

    ne = set()
    for case in CASES:
        r = C.campaign(case)
        ne.add(int(round(r["n_forward_solves"] / (r["eki"]["n_iter_run"] + 1))))
    if len(ne) != 1:
        raise ValueError(f"ensemble size differs between inversions: {sorted(ne)}")
    Ne = ne.pop()
    plotted["ensemble_size"] = Ne

    tau2 = float(N.get("tauSquared"))
    blue = style.ENTITIES["inv"].color
    handles, labels = [], []
    for case in CASES:
        r = C.campaign(case)
        eki = r["eki"]
        m = [float(r["sanity"]["misfit_at_beta1"])] + [float(v) for v in eki["misfit_history"]]
        it = np.arange(len(m)) - 1          # -1 is the correction-free start
        sp = np.asarray(eki["spread_history"], dtype=float)
        sp = sp / sp[0]
        stop = eki["stop_reason"]
        filled = stop == "discrepancy"
        mk = style.CASE_MARKERS[case]
        ax_m.plot(it, m, color=blue, lw=0.9, alpha=0.85, zorder=2)
        ax_m.plot(it, m, color=blue, marker=mk, ls="none", ms=4.0, mew=0.8,
                  mfc=blue if filled else "white", mec=blue, zorder=3)
        ax_s.plot(np.arange(sp.size), sp, color=blue, lw=0.9, alpha=0.85, zorder=2)
        ax_s.plot(np.arange(sp.size), sp, color=blue, marker=mk, ls="none", ms=4.0,
                  mew=0.8, mfc=blue if filled else "white", mec=blue, zorder=3)
        handles.append(Line2D([], [], color=blue, marker=mk, ls="-", lw=0.9, ms=4.0,
                              mfc=blue if filled else "white", mec=blue))
        labels.append(style.CASE_DISPLAY[case])
        plotted[f"{case}_misfit_initial"] = m[0]
        plotted[f"{case}_misfit_final"] = m[-1]
        plotted[f"{case}_iterations"] = int(eki["n_iter_run"])
        plotted[f"{case}_stop"] = stop
        plotted[f"{case}_forward_solves"] = int(r["n_forward_solves"])
        plotted[f"{case}_failed_solves"] = int(r["n_failed_forward_solves"])
        plotted[f"{case}_spread_last_over_first"] = float(sp[-1])
        plotted[f"{case}_misfit_history"] = m
        plotted[f"{case}_spread_history"] = [float(v) for v in sp]

    ax_m.axhline(tau2, color="#7F7F7F", lw=0.8, ls=(0, (5, 3)), zorder=1)
    ax_m.text(0.015, tau2, rf"$\tau^2$ = {tau2:.2f}", transform=ax_m.get_yaxis_transform(),
              ha="left", va="top", fontsize=7.2, color="#555555")
    ax_m.set_yscale("log")
    ax_m.set_yticks([2, 3, 5, 10, 20])
    ax_m.set_yticks([], minor=True)
    ax_m.set_yticklabels(["2", "3", "5", "10", "20"])
    ax_m.set_ylabel(r"whitened misfit  $M_n$")
    ax_m.set_xlabel("update")
    ax_m.set_xlim(-1.4, 9.5)
    style.panel_title(ax_m, "(a)  misfit")
    plotted["tau_squared"] = tau2

    sec = ax_m.secondary_xaxis("top", functions=(lambda n: (n + 1) * Ne,
                                                 lambda s: s / Ne - 1))
    sec.set_xlabel("forward solves")

    ax_s.axhline(0.05, color="#7F7F7F", lw=0.8, ls=(0, (1, 2)), zorder=1)
    # Anchored to the line's own y the label sat in the dotted rule and neither
    # read cleanly. It goes in the empty band between the rule and the lowest
    # trace instead, clear of both.
    ax_s.text(0.985, 0.10, "collapse threshold", transform=ax_s.transAxes,
              ha="right", va="bottom", fontsize=7.2, color="#555555")
    ax_s.set_ylabel(r"ensemble spread  $s_n/s_0$")
    ax_s.set_xlabel("update")
    ax_s.set_xlim(-0.4, 9.5)
    ax_s.set_ylim(0.0, 1.08)
    style.panel_title(ax_s, "(b)  ensemble spread")
    # the band below 0.3 is empty in every case, so the marker key goes there
    key = [Line2D([], [], color="#555555", marker="o", ls="none", ms=4.0, mew=0.8,
                  mfc="#555555", label="stopped at the discrepancy level"),
           Line2D([], [], color="#555555", marker="o", ls="none", ms=4.0, mew=0.8,
                  mfc="white", label="stopped on stagnation")]
    ax_s.legend(handles=key, labels=[h.get_label() for h in key], loc="lower left",
                frameon=False, fontsize=7.0, handletextpad=0.4, borderpad=0.2)

    X.top_legend_rows(fig, handles, labels, ncol=4)

    style.savefig(fig, NAME, panels=(2, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

