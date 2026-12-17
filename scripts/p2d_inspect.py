#!/usr/bin/env python3
"""Inspect a NASA TMR 2-D PLOT3D grid (.p2dfmt) before converting it.

WHY THIS EXISTS
---------------
`plot3dToFoam -2D 0.1 -singleBlock` on the 137 x 97 TMR flat plate grid exited 0,
reported "Merged from 274 down to 274 points" and wrote an empty boundary list.
137 x 2 = 274, so it read the 2-D header as something else and built a degenerate
mesh without complaint. Before writing a converter, establish from the file itself:

  - the block count and per-block dimensions from the header,
  - whether the number of values in the body is exactly 2 x sum(ni x nj), which is
    what the TMR 2-D whole-file format (all x for a block, then all y) implies,
  - which coordinate array is streamwise and which is wall-normal, from the value
    ranges, so the converter does not silently swap axes,
  - for a multi-block file, whether blocks that the .nmf file declares one-to-one
    actually share coincident edge points, which is what plot3dToFoam's point
    merging relies on.

Reads the file as a flat stream of whitespace-separated numbers, so it does not
care how many values sit on each line.
"""
from __future__ import annotations

import sys

import numpy as np


def read_p2dfmt(path):
    with open(path) as f:
        tok = f.read().split()
    vals = iter(tok)
    nb = int(next(vals))
    dims = [(int(next(vals)), int(next(vals))) for _ in range(nb)]
    body = np.array([float(v) for v in vals])
    expected = sum(2 * ni * nj for ni, nj in dims)
    blocks = []
    pos = 0
    for ni, nj in dims:
        n = ni * nj
        if pos + 2 * n > body.size:
            break
        x = body[pos:pos + n].reshape((nj, ni))       # Fortran order, i inner
        y = body[pos + n:pos + 2 * n].reshape((nj, ni))
        pos += 2 * n
        blocks.append((x, y))
    return nb, dims, body.size, expected, blocks


def main():
    for path in sys.argv[1:]:
        nb, dims, nbody, expected, blocks = read_p2dfmt(path)
        print("=== %s ===" % path)
        print("  blocks: %d, dims: %s" % (nb, dims))
        print("  body values: %d, expected 2*sum(ni*nj): %d  -> %s"
              % (nbody, expected, "MATCH" if nbody == expected else "MISMATCH"))
        for b, (x, y) in enumerate(blocks, 1):
            print("  block %d: first-array range [%.6g, %.6g], second-array range [%.6g, %.6g]"
                  % (b, x.min(), x.max(), y.min(), y.max()))
            # along i (index 1) at j=0, and along j (index 0) at i=0
            di = np.hypot(np.diff(x[0, :]), np.diff(y[0, :]))
            dj = np.hypot(np.diff(x[:, 0]), np.diff(y[:, 0]))
            print("           i-direction at j=0: spans first-array [%.4g, %.4g], "
                  "second-array [%.4g, %.4g], min spacing %.3g"
                  % (x[0, :].min(), x[0, :].max(), y[0, :].min(), y[0, :].max(), di.min()))
            print("           j-direction at i=0: spans first-array [%.4g, %.4g], "
                  "second-array [%.4g, %.4g], min spacing %.3g"
                  % (x[:, 0].min(), x[:, 0].max(), y[:, 0].min(), y[:, 0].max(), dj.min()))
            # signed area of the first cell decides handedness
            ax = x[1, 1] - x[0, 0]
            ay = y[1, 1] - y[0, 0]
            bx = x[0, 1] - x[1, 0]
            by = y[0, 1] - y[1, 0]
            print("           first-cell signed area sign: %+d" % np.sign(ax * by - ay * bx))
        if len(blocks) > 1:
            print("  edge coincidence between blocks (max point mismatch, 4 edges each):")
            edges = []
            for x, y in blocks:
                edges.append({
                    "i0": np.c_[x[:, 0], y[:, 0]], "i1": np.c_[x[:, -1], y[:, -1]],
                    "j0": np.c_[x[0, :], y[0, :]], "j1": np.c_[x[-1, :], y[-1, :]]})
            for a in range(len(blocks)):
                for b in range(a + 1, len(blocks)):
                    for ea, pa in edges[a].items():
                        for eb, pb in edges[b].items():
                            if len(pa) == len(pb):
                                d = min(np.abs(pa - pb).max(), np.abs(pa - pb[::-1]).max())
                                if d < 1e-8:
                                    print("    block %d %s == block %d %s (full edge, %d pts)"
                                          % (a + 1, ea, b + 1, eb, len(pa)))
                            else:
                                # partial overlap: every point of the shorter edge on the longer
                                s, l = (pa, pb) if len(pa) < len(pb) else (pb, pa)
                                dist = np.min(np.linalg.norm(s[:, None, :] - l[None, :, :], axis=2), axis=1)
                                if dist.max() < 1e-8:
                                    print("    block %d %s lies on block %d %s (partial, %d of %d pts)"
                                          % (a + 1, ea, b + 1, eb, len(s), len(l)))


if __name__ == "__main__":
    main()
