"""A5: the first six shapes the correction is built from."""

from __future__ import annotations

import numpy as np

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "A5_kl_modes"
CASE = "PH-a10"
N_MODES = 6


def main():
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(3, 2, height_cm=10.2)
    plotted = {}

    z = np.load(C.need(C.P(f"results/kl/{CASE}_inversion.npz")))
    Phi, lam = z["Phi"], z["lam"]
    if Phi.shape[0] != C.ncells(CASE):
        raise ValueError(f"basis has {Phi.shape[0]} rows, mesh has {C.ncells(CASE)}")
    modes = [Phi[:, k] * np.sqrt(lam[k]) for k in range(N_MODES)]
    L = float(np.percentile(np.abs(np.concatenate(modes)), 99.5))
    norm = X.sym_norm(L)
    xlim = X.hill_limits(CASE)[0]

    pc = None
    for k in range(N_MODES):
        ax = axes[k // 2][k % 2]
        X.hill_axes(ax, CASE, xlim=xlim)
        pc = C.draw_field(ax, CASE, modes[k], style.CMAP_DIVERGING, norm)
        X.tag(ax, f"({chr(97 + k)})  mode {k + 1}")
        ax.set_xlabel("$x/h$") if k // 2 == 2 else ax.set_xticklabels([])
        ax.set_ylabel("$y/h$") if k % 2 == 0 else ax.set_yticklabels([])
        plotted[f"mode{k + 1}_eigenvalue"] = float(lam[k])
        plotted[f"mode{k + 1}_amplitude"] = float(np.abs(modes[k]).max())

    X.hbar(fig, pc, list(axes.ravel()), r"mode shape, scaled by $\sqrt{\lambda}$")

    plotted["colour_limit"] = L
    plotted["modes_stored"] = int(Phi.shape[1])
    plotted["trace_capture_at_forty"] = N.get("phaTenTraceCapture")
    plotted["trace_capture_stored"] = float(z["trace_capture_fraction"])

    style.savefig(fig, NAME, panels=(3, 2))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)
