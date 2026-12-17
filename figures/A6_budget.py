"""A6: what the longer training budget changed."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import common as C
import figaux as X
import fignumbers as N
import style

NAME = "A6_budget"
METRICS = [("gain_whole", "whole field"), ("gain_recirc", "recirculation"),
           ("gain_reatt", "reattachment")]
MODE = "frozen300"


def main():
    style.apply(width_cm=8.6)
    fig, axes = style.subplots(1, 1, height_cm=7.4)
    ax = axes
    plotted = {}

    reduced = {e["case"]: e for e in
               C.load_json(C.P(f"{C.E11R}/aposteriori_results.json"))}
    full = C.aposteriori()
    cases = [c for c in C.APOST_ORDER if c in reduced]
    pos = np.arange(len(cases))
    dx = {"gain_whole": -0.22, "gain_recirc": 0.0, "gain_reatt": 0.22}
    col = {"gain_whole": style.BLUE, "gain_recirc": style.GREEN,
           "gain_reatt": style.VERMILLION}

    skipped = []
    values = []
    for key, label in METRICS:
        for j, case in enumerate(cases):
            a = reduced[case]["ml"][MODE].get(key)
            b = full[case]["ml"][MODE].get(key)
            if a is None or b is None or np.isnan(a) or np.isnan(b):
                continue
            # the same reporting rule the tables use: a reattachment gain whose
            # headroom is a fraction of a hill height is a ratio of two small
            # numbers, and drawing it here would put a gain above one hundred
            # percent on the page with nothing to qualify it
            if key == "gain_reatt" and not N.get(f"{N.CASE_KEY[case]}ReattQuotable"):
                skipped.append(case)
                continue
            a, b = 100.0 * float(a), 100.0 * float(b)
            ax.annotate("", xy=(pos[j] + dx[key], b), xytext=(pos[j] + dx[key], a),
                        arrowprops=dict(arrowstyle="-|>", color=col[key], lw=1.0,
                                        mutation_scale=7, shrinkA=0, shrinkB=0))
            ax.plot([pos[j] + dx[key]], [a], color=col[key], marker="o", ms=2.6,
                    mfc="white", mec=col[key], mew=0.9, ls="none")
            plotted[f"{case}_{key}_reduced"] = a
            plotted[f"{case}_{key}_full"] = b
            values += [a, b]

    lo, hi = min(values), max(values)
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    plotted["reattachment_gain_not_quotable"] = sorted(set(skipped))
    ax.axhline(0.0, color="#BBBBBB", lw=0.6, zorder=1)
    ax.set_xticks(pos)
    ax.set_xticklabels([style.CASE_DISPLAY[c] for c in cases], rotation=38,
                       ha="right", fontsize=7.2)
    ax.set_xlim(-0.6, len(cases) - 0.4)
    ax.set_ylabel("gain (percent)")
    handles = [Line2D([], [], color=col[k], lw=1.2, label=lab) for k, lab in METRICS]
    handles.append(Line2D([], [], color="#555555", marker="o", ls="none", ms=2.6,
                          mfc="white", mec="#555555", label="shorter budget"))
    X.top_legend_rows(fig, handles, [h.get_label() for h in handles], ncol=2, pt=7.0)
    style.panel_title(ax, "frozen injection, arrows point to the longer budget")

    plotted["weights_hash_full"] = N.get("weightsFullHash")
    plotted["weights_hash_reduced"] = N.get("weightsReducedHash")

    style.savefig(fig, NAME, panels=(1, 1))
    style.report(NAME, **plotted)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)

