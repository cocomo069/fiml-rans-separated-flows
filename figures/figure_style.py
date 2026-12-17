"""Frozen style and helpers for every figure in a document.

Import this from every figure script. A rule that lives in a checklist gets
skipped on the tenth figure. A rule that lives in the helper everyone calls
does not.

    import figure_style as fs
    fs.apply(width_cm=8.6)                 # column figure
    fig, axes = plt.subplots(2, 1, figsize=(fs.W, 2.4*fs.CM_TO_IN*4))
    fs.panel_title(axes[0], "(a)  baseline")
    fs.top_legend(fig, handles, labels)
    fs.savefig(fig, "F03_error_envelope")

Everything here is deliberately opinionated. Override in one place if a venue
demands something different, never per figure.
"""

from dataclasses import dataclass
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

CM_TO_IN = 1 / 2.54

# ---------------------------------------------------------------------------
# Target widths, in cm. Decide which one a figure is BEFORE drawing it.
# ---------------------------------------------------------------------------
WIDTH_COLUMN = 8.6      # two-column layout, single column
WIDTH_SPAN = 18.0       # two-column layout, spanning both columns
WIDTH_FULLTEXT = 17.8   # single-column layout, full text width

W = WIDTH_FULLTEXT * CM_TO_IN   # rebound by apply()

OUTDIR = "figures"

# ---------------------------------------------------------------------------
# Palette. Okabe-Ito, colourblind safe. One fixed colour per entity, reused in
# every figure of the document. Reusing a colour for a different meaning is a
# factual error, not a taste issue.
# ---------------------------------------------------------------------------
BLACK = "#000000"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#009E73"
YELLOW = "#F0E442"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"

GREY = "#7F7F7F"        # baselines, dimensions, reference elements: always quieter
NAVY = "#1F3B63"        # headings, dark strokes on schematics
FILL_LIGHT = "#EAF0F6"  # neutral box fill
FILL_WARM = "#F6EDE3"   # second material fill


@dataclass(frozen=True)
class EntityStyle:
    """One fixed visual identity per entity, imported by every figure script."""

    label: str
    color: str
    marker: str = "o"
    linestyle: str = "-"

    def kw(self, **extra):
        d = dict(color=self.color, marker=self.marker, ls=self.linestyle,
                 label=self.label)
        d.update(extra)
        return d


# Edit this map per project. Distinguish by dash pattern AND colour so a
# greyscale printout still parses.
ENTITIES = {
    "baseline": EntityStyle("baseline", GREY, "s", "--"),
    "m1": EntityStyle("M1", BLUE, "o", "-"),
    "m2": EntityStyle("M2", ORANGE, "^", "-."),
    "m3": EntityStyle("M3", GREEN, "v", ":"),
    "hero": EntityStyle("proposed", VERMILLION, "D", "-"),
}


def apply(width_cm=WIDTH_FULLTEXT, font_family="serif", base_pt=9):
    """Freeze the rcParams. Call once at the top of every figure script.

    base_pt must equal the document's body text size AT FINAL SCALE. The figure
    is drawn at its final printed width and inserted at 100%. Never draw big and
    shrink in the document.
    """
    global W
    W = width_cm * CM_TO_IN

    mpl.rcParams.update({
        "font.family": font_family,
        "font.size": base_pt,
        "axes.titlesize": base_pt,
        "axes.labelsize": base_pt,
        "xtick.labelsize": base_pt - 1,
        "ytick.labelsize": base_pt - 1,
        "legend.fontsize": base_pt - 1.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 6.5,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,   # never 0, that clips labels
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,  # verify the glyph exists in your font
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.constrained_layout.use": True,
    })
    return W


# ---------------------------------------------------------------------------
# Labels and legends
# ---------------------------------------------------------------------------
def panel_title(ax, text, pt=8):
    """Panel label OUTSIDE the axes, as a left-aligned title.

    It can never overlap data because it lives outside the data area. Use this
    instead of hand-rolling an in-axes corner label on a line plot.
    """
    ax.set_title(text, loc="left", fontsize=pt, pad=3)


def panel_tag_in_axes(ax, text, pt=8.5):
    """In-axes boxed panel tag. ONLY for 2D image panels (pcolormesh, imshow)
    where the label sits on a uniform field and this is the convention.

    Plain weight, not bold: bold next to body-size text reads as a shout.
    """
    ax.text(0.015, 0.97, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=pt,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none",
                      alpha=0.75))


def top_legend(fig, handles, labels, pt=7.3, y=1.005):
    """One shared legend in a band ABOVE all panels.

    Outside-top, not outside-right: in a column-width figure width is the
    scarce resource, and stealing width makes the panels look squeezed.
    Never draw a per-panel legend when one shared legend would do.
    """
    return fig.legend(handles, labels, loc="lower center",
                      bbox_to_anchor=(0.5, y), ncol=len(labels),
                      frameon=False, fontsize=pt)


def annotate_empty(ax, text, xy, pt=8):
    """Annotation with an opaque box, for a region you have VERIFIED is empty.

    An opaque background is not a fix for a placement problem: it makes the
    text readable while silently deleting the data behind it. Verify empty
    first, or extend the axis limit to make real space.
    """
    return ax.text(xy[0], xy[1], text, fontsize=pt, ha="left", va="top",
                   bbox=dict(boxstyle="square,pad=0.12", fc="white",
                             ec="none", alpha=0.9))


# ---------------------------------------------------------------------------
# Schematic helpers
# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc=FILL_LIGHT, ec=NAVY, fs=8, lw=0.8, zorder=2):
    """Draw a schematic box. (x, y) is the LOWER-LEFT corner, not the centre.

    matplotlib does not size boxes to fit text and does not warn when text
    spills outside. Check the fit before rendering:

        usable_in  = (w / axis_span) * fig_width_in
        chars_fit  = usable_in / (0.55 * fs / 72)

    A multi-line block needs height >= n_lines * line_height, because va=center
    centres the whole block and a taller block bleeds off both edges.

    Returns the anchor dict from anchors() so connectors can track the box.
    """
    from matplotlib.patches import FancyBboxPatch

    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.02,rounding_size=0.08",
                           fc=fc, ec=ec, lw=lw, zorder=zorder)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=zorder + 1)
    return anchors(x, y, w, h)


def anchors(x, y, w, h):
    """Edge anchor points of a box, computed from its geometry.

    Connect these, never centre to centre. Computing them from (x, y, w, h)
    rather than hardcoding numbers means connectors track the box automatically
    when it is moved or resized.
    """
    return {
        "left": (x, y + h / 2),
        "right": (x + w, y + h / 2),
        "top": (x + w / 2, y + h),
        "bottom": (x + w / 2, y),
        "centre": (x + w / 2, y + h / 2),
    }


def arrow(ax, start, end, rad=0.0, style="arc3", color=NAVY, lw=1.0,
          zorder=1.5, **kwargs):
    """Connector between two box EDGE anchors.

    ARROWS ROUTE EDGE-TO-EDGE AND MUST NEVER PASS UNDER A BOX.

    When the middle segment of an arrow is hidden by a box, the reader parses
    it as an arrow terminating at that box, which is a semantic error, not a
    cosmetic one. zorder does not save you: either the segment is hidden (wrong
    meaning) or it cuts across the box face (ugly). Route around, in open space.

    Pick the connection style from the obstacle:
        style="arc3",   rad=+/-k        bow gently around something
        style="angle3", angleA=, angleB= right-angle routing for feedback loops

    Two arrows must not share a departure or arrival point: offset their
    anchors by a few percent of the axis span or they read as one forked line.

    If you find yourself fighting to route an arrow, ask whether the arrow is
    pointing at the right thing. Rerouting is a chance to fix the meaning.
    """
    from matplotlib.patches import FancyArrowPatch

    if style == "arc3":
        cs = "arc3,rad={}".format(rad)
    else:
        cs = style + "," + ",".join("{}={}".format(k, v)
                                    for k, v in kwargs.items())
        kwargs = {}

    p = FancyArrowPatch(start, end, connectionstyle=cs, arrowstyle="-|>",
                        mutation_scale=10, color=color, lw=lw, zorder=zorder,
                        shrinkA=0, shrinkB=0, **kwargs)
    ax.add_patch(p)
    return p


def dimension(ax, p1, p2, text, offset=(0, -0.18), fs=7.5, color=GREY):
    """Double-headed dimension arrow with the value written just below it."""
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="<->", color=color, lw=0.8))
    mx = (p1[0] + p2[0]) / 2 + offset[0]
    my = (p1[1] + p2[1]) / 2 + offset[1]
    ax.text(mx, my, text, ha="center", va="top", fontsize=fs, color=color)


def schematic_axes(xlim=(0, 10), ylim=(0, 10), figsize=None):
    """Fixed coordinate frame for a schematic, axis off.

    Pick one clean range and place everything in it so edge maths is trivial.
    Reserve whitespace for labels by extending the limits, then drop the label
    into the reserved area. Do not nudge a label into a shape.

    Hand-placed patches are clipped SILENTLY when they run past the limits, so
    compute the outermost extents (centre +/- width/2) and pad beyond them.

    Built with subplots inside an rc_context that turns constrained layout off,
    not with add_axes. add_axes on a constrained-layout figure warns
    "no gridspecs with layoutgrids" at save time and the layout engine can
    fight the manual position. Turning the rcParam off for the construction
    call is the version that is warning-free and keeps set_position honoured.
    """
    with mpl.rc_context({"figure.constrained_layout.use": False}):
        fig, ax = plt.subplots(figsize=figsize or (W, W * 0.55))
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("auto")
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def savefig(fig, name, outdir=None, formats=("pdf", "png"), dpi=400,
            close=True):
    """Write PDF (for the document) and PNG (for looking at) from one call.

    The PNG mirror is what the clip gate globs and what you actually inspect.
    Keep every final figure in one directory with a predictable prefix so
    check_clip.py is trivial to point at.
    """
    outdir = outdir or OUTDIR
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in formats:
        p = os.path.join(outdir, "{}.{}".format(name, ext))
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    if close:
        plt.close(fig)
    for p in paths:
        print("wrote {}".format(p))
    return paths


def report(**quantities):
    """Print the quantities this figure just drew.

    Any number the prose asserts about a figure should be printed by the script
    that draws the figure, so the claim can be checked against the curves
    instead of against memory.
    """
    print("--- plotted quantities ---")
    for k, v in quantities.items():
        print("  {:<28} {}".format(k, v))
    print("--------------------------")
