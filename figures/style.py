"""Project figure style: the skill's figure_style.py plus this study's entity map.

figure_style.py (copied unchanged from the research-figures skill) owns the
rcParams, the Okabe-Ito palette, panel labels, the shared top legend and the
schematic helpers. This module adds the things that are specific to these figures
and must exist in exactly one place:

    ENTITIES        one colour, dash pattern and marker per model or reference
    CASE_MARKERS    one marker per flow case
    REGION_COLORS   the four region masks (never reused for a model)
    DISPLAY         internal key -> printed text

and a savefig() that strips PDF/PNG metadata (byte-identical rebuilds), refuses
an in-figure suptitle and more than two panels per row, appends the draft
suffix to the file name only, and records every string drawn in the figure so
the text-hygiene gate checks what was actually rendered.

    import style
    style.apply(width_cm=17.8)
    fig, axes = style.subplots(2, 2, height_cm=10)
    ...
    style.savefig(fig, "F02_baseline", panels=(2, 2))
    style.report("F02_baseline", reatt_ref=..., ...)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

import figure_style as _fs  # noqa: E402
from figure_style import (  # noqa: E402,F401
    BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERMILLION, PURPLE, GREY, NAVY,
    CM_TO_IN, WIDTH_COLUMN, WIDTH_FULLTEXT, panel_title, panel_tag_in_axes,
    top_legend, annotate_empty,
)

HERE = Path(__file__).resolve().parent
OUTDIR = Path(os.environ.get("FIML_FIG_OUT", str(HERE / "out")))

# Phase 0 and phase 1 drafts carry a suffix in the FILE NAME only, never in the
# image. The final build sets FIML_FIG_FINAL=1.
DRAFT = os.environ.get("FIML_FIG_FINAL", "0") != "1"
SUFFIX = "_draft" if DRAFT else ""

CMAP_DIVERGING = "RdBu_r"
CMAP_SEQUENTIAL = "viridis"
SOLID_FILL = "#EDEDED"       # solid below the hill wall and inside the step
MESH_EDGE = "#BDBDBD"


def _blend(color, frac):
    """Colour at `frac` opacity over white, as an opaque colour. Used instead of
    alpha so overlapping strokes do not darken where they cross."""
    r, g, b = to_rgb(color)
    return (1 - frac + frac * r, 1 - frac + frac * g, 1 - frac + frac * b)


@dataclass(frozen=True)
class Entity:
    label: str
    color: object
    ls: str
    marker: str
    filled: bool = True
    lw: float = 1.2

    def line(self, **extra):
        d = dict(color=self.color, ls=self.ls, lw=self.lw, label=self.label)
        d.update(extra)
        return d

    def point(self, ms=5.0, **extra):
        d = dict(color=self.color, marker=self.marker, ls="none", ms=ms,
                 mfc=self.color if self.filled else "white", mec=self.color,
                 mew=0.9, label=self.label)
        d.update(extra)
        return d


ENTITIES = {
    "ref": Entity("reference", BLACK, "-", "o", True, 1.4),
    "sa": Entity("SA baseline", GREY, "--", "s", True),
    "sst": Entity("SST baseline", SKY, "--", "s", False),
    "inv": Entity("inverted correction", BLUE, "-", "^", True),
    "ml_frozen": Entity("learned closure, frozen", VERMILLION, "-", "D", True),
    "ml_coupled": Entity("learned closure, coupled", PURPLE, "-.", "o", False),
    "ml_frozen_A": Entity("learned closure, variant A", _blend(VERMILLION, 0.5), ":", "D", False),
    "sparta": Entity(r"SpaRTA M(1), $\xi = 0.1$", GREEN, ":", "v", True),
    "sparta2": Entity(r"SpaRTA M(2), $\xi = 0.1$", _blend(GREEN, 0.5), ":", "v", False),
    "tbnn": Entity("TBNN, frozen (fallback settings)", ORANGE, "--", "P", True),
    "tbnn_ceiling": Entity("DNS anisotropy injected", _blend(ORANGE, 0.5), "--", "P", False),
}

# Three draws of the same entity: one colour, line style only.
SEED_LS = {1: "-", 2: "--", 3: ":"}

CASE_MARKERS = {"PH-a05": "o", "PH-a08": "s", "PH-a10": "^", "PH-a12": "D",
                "PH-a15": "v", "PH-Re10595": "P", "BFS": "X"}

# Printed case names. Changing the case notation is a one-line edit here.
CASE_DISPLAY = {"PH-a05": "PH-a05", "PH-a08": "PH-a08", "PH-a10": "PH-a10",
                "PH-a12": "PH-a12", "PH-a15": "PH-a15", "PH-Re10595": "PH-Re10595",
                "BFS": "step"}

REGION_COLORS = {"core": "#B0B0B0", "attached_bl": "#0072B2",
                 "recirculation": "#009E73", "shear_layer": "#D55E00"}
REGION_LABELS = {"core": "core", "attached_bl": "attached boundary layer",
                 "recirculation": "recirculation", "shear_layer": "shear layer"}
REGION_ORDER = ["core", "attached_bl", "recirculation", "shear_layer"]

DISPLAY = {
    "frozen300": "frozen injection",
    "coupled": "coupled injection",
    "bDNS": "DNS anisotropy injected",
    "bSST": "SST anisotropy injected (control)",
    "M1c_xi01": r"SpaRTA M(1), $\xi = 0.1$",
    "M2c_xi01": r"SpaRTA M(2), $\xi = 0.1$",
    "all7": "all seven features",
    "eta145": r"$\eta_1, \eta_4, \eta_5$",
    "no_eta37": r"without $\eta_3$ and $\eta_7$",
    "train_pooled": "training pool",
    "loco_PH-a08": "leave out PH-a08",
    "loco_PH-a10": "leave out PH-a10",
    "loco_PH-a15": "leave out PH-a15",
    "heldout_PH-a12": "held out PH-a12",
    "heldout_PH-a05": "held out PH-a05",
    "heldout_PH-Re10595": "held out PH-Re10595",
    "loco_BFS": "leave out step",
    "E_whole": r"whole-field $E_U$",
    "E_recirc": r"recirculation $E_U$",
    "reatt_err": r"reattachment error ($h$)",
    "discrepancy": "discrepancy",
    "stagnation": "stagnation",
}

FEATURE_LABELS = {
    "eta1": r"$\eta_1$",
    "eta2": r"$\eta_2$",
    "eta3": r"$\eta_3$",
    "eta4": r"$\eta_4$",
    "eta5": r"$\eta_5$",
    "eta6": r"$\eta_6$",
    "eta7": r"$\eta_7$",
}


TARGET_WIDTH_CM = WIDTH_FULLTEXT


def apply(width_cm=WIDTH_FULLTEXT, base_pt=9):
    """Freeze rcParams (the skill's values) plus the few project additions."""
    global TARGET_WIDTH_CM
    TARGET_WIDTH_CM = width_cm
    w = _fs.apply(width_cm=width_cm, font_family="serif", base_pt=base_pt)
    mpl.rcParams.update({
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "legend.fontsize": base_pt - 1.5,
        "errorbar.capsize": 3.5,
        "hatch.linewidth": 0.5,
        "axes.grid": False,
        "legend.frameon": False,
        "svg.hashsalt": "fiml",
    })
    return w


def width_in():
    return _fs.W


def subplots(nrows, ncols, height_cm, **kw):
    if ncols > 2:
        raise ValueError("at most two panels per row")
    return plt.subplots(nrows, ncols, figsize=(_fs.W, height_cm * CM_TO_IN), **kw)


def letters(n):
    return ["({})".format(chr(ord("a") + i)) for i in range(n)]


def _collect_text(fig):
    fig.canvas.draw()
    out = []
    for t in fig.findobj(mtext.Text):
        if not t.get_visible():
            continue
        s = t.get_text()
        if s and s.strip():
            out.append(s)
    return sorted(set(out))


def savefig(fig, name, panels, outdir=None):
    """Write <name><suffix>.pdf and .png at 400 dpi, metadata stripped.

    `panels` is (rows, cols) of data panels as designed; more than two per row
    is refused here, not in a checklist.
    """
    rows, cols = panels
    if cols > 2:
        raise ValueError(f"{name}: {cols} panels per row")
    if getattr(fig, "_suptitle", None) is not None:
        raise ValueError(f"{name}: in-figure suptitle is not allowed")
    outdir = Path(outdir or OUTDIR)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = name + SUFFIX
    texts = _collect_text(fig)
    pdf = outdir / f"{stem}.pdf"
    png = outdir / f"{stem}.png"
    fig.savefig(pdf, dpi=400, metadata={"CreationDate": None, "ModDate": None,
                                        "Producer": None, "Creator": None})
    fig.savefig(png, dpi=400, metadata={"Software": None})
    plt.close(fig)
    _check_width(png, name)
    (outdir / f"{stem}_text.json").write_text(
        json.dumps(dict(figure=name, panels=[rows, cols], text=texts), indent=1,
                   ensure_ascii=False), encoding="utf-8")
    print(f"wrote {pdf}\nwrote {png}")
    return [pdf, png]


DPI = 400
PAD_IN = 0.08
WIDTH_TOLERANCE = 1.04


def _check_width(png, name):
    """Refuse a figure that is wider than the width it was designed for.

    savefig uses bbox_inches="tight", which does not shrink the figure: an
    artist that overflows (a shared legend with too many entries in one row is
    the usual one) makes the canvas grow instead, and the figure then has to be
    scaled down in the document, which breaks the "drawn at final width,
    inserted at 100 percent" rule and shrinks every font with it.
    """
    from PIL import Image
    with Image.open(png) as im:
        w_in = im.size[0] / DPI
    want = TARGET_WIDTH_CM * CM_TO_IN + 2 * PAD_IN
    if w_in > WIDTH_TOLERANCE * want:
        raise ValueError(
            f"{name}: exported {w_in * 2.54:.2f} cm wide, designed for "
            f"{TARGET_WIDTH_CM:.1f} cm. Something overflows the canvas; wrap the "
            f"shared legend onto more rows or shorten the labels.")
    return w_in


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def report(name, outdir=None, **quantities):
    """Print every quantity drawn and write <name><suffix>_plotted.json."""
    _fs.report(**quantities)
    outdir = Path(outdir or OUTDIR)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{name}{SUFFIX}_plotted.json").write_text(
        json.dumps(_plain(quantities), indent=1, sort_keys=True, allow_nan=True),
        encoding="utf-8")
