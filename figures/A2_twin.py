"""A2: the twin experiment, where the answer is known."""

from __future__ import annotations

import numpy as np

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "A2_twin"
CASE = "PH-a10"


def truth_field(centres, cfg):
    """The analytic correction the twin was built from: a Gaussian ridge in
    log beta, with the parameters read from the run's own configuration."""
    amp, x0, y0, lx, ly = (float(cfg[k]) for k in ("amplitude", "x0", "y0", "lx", "ly"))
    x, y = centres[:, 0], centres[:, 1]
    return amp * np.exp(-((x - x0) ** 2 / (2 * lx ** 2) + (y - y0) ** 2 / (2 * ly ** 2)))


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(2, 2, height_cm=8.8)
    plotted = {}

    res = C.load_json(C.P(f"{C.E02}/results.json"))
    cen = C.centres(CASE)
    truth = truth_field(cen, res["config"]["truth"])
    rec = np.log(C.read_values(C.P("results/beta_inv/twin/beta"), C.ncells(CASE)))
    diff = rec - truth

    L = C.sym_limit([truth, rec])
    norm = X.sym_norm(L)
    xlim = X.hill_limits(CASE)[0]
    letters = style.letters(4)

    pc = None
    for k, (field, title) in enumerate(((truth, "correction used to make the data"),
                                        (rec, "correction recovered"))):
        ax = axes[0][k]
        X.hill_axes(ax, CASE, xlim=xlim)
        pc = C.draw_field(ax, CASE, field, style.CMAP_DIVERGING, norm)
        X.tag(ax, f"{letters[k]}  {title}")
        if k == 0:
            # the panel directly below carries the shared x axis
            ax.set_xticklabels([])
            ax.set_ylabel("$y/h$")
        else:
            # nothing sits under the right-hand field panel, and nothing to its
            # left shares its column, so it labels both of its own axes rather
            # than leaving either set of ticks bare
            ax.set_xlabel("$x/h$")
            ax.set_ylabel("$y/h$")

    ax = axes[1][0]
    X.hill_axes(ax, CASE, xlim=xlim)
    Ld = C.sym_limit([diff])
    pcd = C.draw_field(ax, CASE, diff, style.CMAP_DIVERGING, X.sym_norm(Ld))
    X.tag(ax, f"{letters[2]}  recovered minus true")
    ax.set_xlabel("$x/h$")
    ax.set_ylabel("$y/h$")

    X.hbar(fig, pc, [axes[0][0], axes[0][1]], r"$\log\beta$", shrink=0.8)
    X.hbar(fig, pcd, [axes[1][0]], r"$\Delta\log\beta$", shrink=0.8)

    ax = axes[1][1]
    m = [float(res["eki"]["misfit_history"][0])] + \
        [float(v) for v in res["eki"]["misfit_history"][1:]]
    ax.plot(np.arange(len(m)), m, color=style.ENTITIES["inv"].color, lw=1.1,
            marker="o", ms=3.4)
    tau2 = float(res["eki"]["target_misfit"])
    ax.axhline(tau2, color="#7F7F7F", lw=0.8, ls=(0, (5, 3)), zorder=1)
    ax.text(0.015, tau2, rf"target {tau2:.2f}", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", fontsize=7.2, color="#555555")
    ax.set_yscale("log")
    ax.set_yticks([2, 3, 5, 10, 20])
    ax.set_yticks([], minor=True)
    ax.set_yticklabels(["2", "3", "5", "10", "20"])
    ax.set_xticks(np.arange(len(m)))
    ax.set_xlabel("update")
    ax.set_ylabel(r"whitened misfit  $M_n$")
    style.panel_title(ax, f"{letters[3]}  misfit")

    plotted["colour_limit"] = L
    plotted["difference_colour_limit"] = Ld
    plotted["truth_max"] = float(truth.max())
    plotted["recovered_max"] = float(rec.max())
    plotted["difference_rms"] = float(np.sqrt(np.mean(diff ** 2)))
    plotted["error_ratio"] = N.get("twinRatio")
    plotted["correlation"] = N.get("twinCorrelation")
    plotted["iterations"] = N.get("twinIterations")
    plotted["stop_reason"] = N.get("twinStopReason")
    plotted["misfit_first"] = N.get("twinMisfitFirst")
    plotted["misfit_final"] = N.get("twinMisfitFinal")
    plotted["target_misfit"] = tau2

    style.savefig(fig, NAME, panels=(2, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

