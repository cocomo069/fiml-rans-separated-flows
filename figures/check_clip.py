"""Fail any figure whose ink touches the canvas border.

Labels that overflow almost always deposit dark pixels on the image border, so
scanning a thin border band for anything darker than near-white catches
clipping mechanically. Run it after every figure build and require zero.

    python check_clip.py <figure_dir> [--pattern "*.png"] [--tol 200] [--band 2]

Exit code 0 means clipped: 0. Exit code 1 means at least one figure is clipped.

LIMIT: this catches EDGE clipping only. It cannot see a label sitting on top of
a data marker in the middle of the panel. Always pair it with a visual read of
the rendered image at full resolution.

Fix order when it trips:
    1. shorten the label text
    2. raise the ylim headroom
    3. move the label into verified-empty space
    4. increase savefig pad_inches (0.08, never 0)
"""

import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image


def clipped_edges(path, tol=200, band=2):
    """Return the list of edges ('top', 'bottom', 'left', 'right') carrying ink.

    tol  : greyscale value below which a pixel counts as ink (0 black, 255 white)
    band : thickness in pixels of the border strip that is scanned
    """
    a = np.array(Image.open(path).convert("L"))
    if a.shape[0] <= 2 * band or a.shape[1] <= 2 * band:
        return ["degenerate"]
    edges = {
        "top": a[:band, :],
        "bottom": a[-band:, :],
        "left": a[:, :band],
        "right": a[:, -band:],
    }
    return [name for name, e in edges.items() if int((e < tol).sum()) > 0]


def main():
    p = argparse.ArgumentParser(description="Clip gate for exported figures.")
    p.add_argument("figure_dir", help="directory holding the exported PNGs")
    p.add_argument("--pattern", default="*.png", help="glob pattern (default *.png)")
    p.add_argument("--tol", type=int, default=200, help="ink threshold, 0-255")
    p.add_argument("--band", type=int, default=2, help="border band thickness in px")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.figure_dir, args.pattern)))
    if not files:
        print("no files matched {} in {}".format(args.pattern, args.figure_dir))
        return 1

    bad = 0
    for f in files:
        hits = clipped_edges(f, tol=args.tol, band=args.band)
        if hits:
            bad += 1
            print("CLIPPED  {}  -> {}".format(os.path.basename(f), ",".join(hits)))
        else:
            print("ok       {}".format(os.path.basename(f)))

    print("")
    print("clipped figures: {}".format(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
