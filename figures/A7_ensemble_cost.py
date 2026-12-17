"""A7: what a larger ensemble bought on one hill."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "A7_ensemble_cost"
# Every row below comes from the same ablation driver on the same hill. The two
# rows at 36 members differ only in the initial ensemble and in how many solver
# workers were available, so both are shown rather than averaged.
ABLATION = [("ne12", 12), ("ne24", 24), ("seed2", 36), ("seed3", 36), ("ne48", 48)]
CASE = "PH-a10"


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(1, 2, height_cm=6.4)
    ax_g, ax_c = axes
    plotted = {}

    nt = C.load_csv(C.P("results/nonuniqueness_table.csv"))
    ne, gain, hours, resumed = [], [], [], []
    for name, size in ABLATION:
        row = C.csv_row(nt, variant=name)
        h, was_resumed, status = C.run_hours(name)
        if h is None:
            raise C.MissingInput(f"{name}: wall clock {status}")
        ne.append(size)
        gain.append(100.0 * float(row["gain_fraction_whole_variant"]))
        hours.append(h)
        resumed.append(was_resumed)
        plotted[f"{name}_members"] = size
        plotted[f"{name}_gain"] = gain[-1]
        plotted[f"{name}_hours"] = hours[-1]
        plotted[f"{name}_hours_recorded_timer"] = float(row["wall_clock_s"]) / 3600.0
        plotted[f"{name}_resumed"] = was_resumed
        plotted[f"{name}_final_misfit"] = float(row["final_misfit_variant"])
    ref_gain = 100.0 * float(C.csv_row(nt, variant="ne12")["gain_fraction_whole_variant"])
    plotted["reference_gain"] = 100.0 * float(
        C.campaign(CASE)["E_U"]["whole_field"]["gain_fraction"])

    blue = style.ENTITIES["inv"].color
    ne = np.asarray(ne, dtype=float)
    ax_g.plot(ne, gain, color=blue, marker="o", ms=4.2, ls="none")
    ax_g.axhline(plotted["reference_gain"], color="#7F7F7F", lw=0.8, ls=(0, (5, 3)),
                 zorder=1)
    ax_g.text(0.985, plotted["reference_gain"], "production setting ",
              transform=ax_g.get_yaxis_transform(), ha="right", va="bottom",
              fontsize=7.0, color="#555555")
    ax_g.set_ylabel("whole-field gain (percent)")
    ax_g.set_xlabel("ensemble members")
    ax_g.set_xticks([12, 24, 36, 48])
    ax_g.set_xlim(6, 54)
    lo, hi = min(gain + [plotted["reference_gain"]]), max(gain + [plotted["reference_gain"]])
    pad = 0.45 * (hi - lo) + 0.3
    ax_g.set_ylim(lo - pad, hi + pad)
    style.panel_title(ax_g, "(a)  what the inversion recovered")

    ne_a = np.asarray(ne, dtype=float)
    res = np.asarray(resumed, dtype=bool)
    hr = np.asarray(hours, dtype=float)
    ax_c.plot(ne_a[~res], hr[~res], color="#555555", marker="s", ms=4.2, ls="none",
              label="ran in one go")
    ax_c.plot(ne_a[res], hr[res], color="#555555", marker="s", ms=4.2, ls="none",
              mfc="white", mew=1.0, label="interrupted and resumed")
    ax_c.set_xlabel("ensemble members")
    ax_c.set_ylabel("wall clock (h)")
    ax_c.set_xticks([12, 24, 36, 48])
    ax_c.set_xlim(6, 54)
    ax_c.set_ylim(0.0, max(hours) * 1.35)
    ax_c.legend(loc="upper left", frameon=False, fontsize=6.8, handletextpad=0.4,
                borderpad=0.15, labelspacing=0.2)
    style.panel_title(ax_c, "(b)  what it cost")

    plotted["case"] = CASE
    # What tripling the ensemble actually bought, as a number rather than an
    # adjective: the smallest ensemble against the production run on the same
    # hill, in points of recovered whole-field improvement.
    plotted["gain_move_twelve_to_production"] = abs(
        plotted["ne12_gain"] - plotted["reference_gain"])
    plotted["hours_min"] = float(min(hours))
    plotted["hours_max"] = float(max(hours))
    plotted["hours_at_thirty_six"] = sorted(
        h for h, (_, size) in zip(hours, ABLATION) if size == 36)
    plotted["hours_per_member_min"] = float(min(h / s for h, (_, s) in zip(hours, ABLATION)))
    plotted["hours_per_member_max"] = float(max(h / s for h, (_, s) in zip(hours, ABLATION)))
    # the two runs at the production ensemble size did not have the same machine
    for name, _ in ABLATION:
        w, src = C.run_workers(name)
        plotted[f"workers_{name}"] = w
        plotted[f"workers_source_{name}"] = src

    style.savefig(fig, NAME, panels=(1, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

