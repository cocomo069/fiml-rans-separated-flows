#!/usr/bin/env python3
"""Extrude a NASA TMR 2-D PLOT3D grid (.p2dfmt) into a one-cell-thick 3-D PLOT3D
file that `plot3dToFoam` reads correctly.

WHY
---
`plot3dToFoam -2D 0.1 -singleBlock` on the 137 x 97 TMR flat plate grid exited 0
and wrote a degenerate 274-point mesh with an empty boundary list. It does not
read the TMR 2-D whole-file layout (header `nblocks`, then `ni nj` per block, then
all x of a block followed by all y). Rather than depend on an undocumented flag
interaction, write the unambiguous 3-D form it does read: `ni nj nk` per block
with nk = 2, then x, y, z for all points in Fortran order (i innermost, then j,
then k).

`scripts/p2d_inspect.py` established the facts this relies on:
  - the first coordinate array is streamwise x, the second is wall-normal y,
  - the body holds exactly 2 x sum(ni x nj) values on the flat plate and on both
    backward-facing step levels,
  - the (i, j) grid is right-handed in-plane (di x dj > 0), so keeping k along +z
    keeps the extruded cells right-handed,
  - on the step, adjacent blocks share coincident edge points (full edges between
    blocks 1-2 and 3-4, and block 2's outlet edge lying on the upper part of block
    3's inlet edge), which `plot3dToFoam`'s point merge joins into one mesh.

Patches are NOT named here. `plot3dToFoam` lumps all external faces into one
default patch; a separate geometric step splits them by face-centre location, so
the boundary assignment is checked against the geometry rather than inferred from
block and face indices.
"""
from __future__ import annotations

import argparse

import numpy as np


def read_p2dfmt(path):
    with open(path) as f:
        tok = f.read().split()
    it = iter(tok)
    nb = int(next(it))
    dims = [(int(next(it)), int(next(it))) for _ in range(nb)]
    body = np.array([float(v) for v in it])
    expected = sum(2 * ni * nj for ni, nj in dims)
    if body.size != expected:
        raise SystemExit("body has %d values, expected %d: not a TMR 2-D whole-file grid"
                         % (body.size, expected))
    blocks = []
    pos = 0
    for ni, nj in dims:
        n = ni * nj
        x = body[pos:pos + n].reshape((nj, ni))
        y = body[pos + n:pos + 2 * n].reshape((nj, ni))
        pos += 2 * n
        blocks.append((x, y))
    return dims, blocks


def write_p3d(path, dims, blocks, thickness):
    with open(path, "w") as f:
        f.write("%d\n" % len(blocks))
        for ni, nj in dims:
            f.write("%d %d %d\n" % (ni, nj, 2))
        for (ni, nj), (x, y) in zip(dims, blocks):
            # arrays are (k, j, i); flatten in C order = i innermost, then j, then k
            X = np.stack([x, x])
            Y = np.stack([y, y])
            Z = np.stack([np.zeros_like(x), np.full_like(x, thickness)])
            for arr in (X, Y, Z):
                vals = arr.reshape(-1)
                for s in range(0, vals.size, 6):
                    f.write(" ".join("%.15e" % v for v in vals[s:s + 6]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--thickness", type=float, default=0.1,
                    help="extrusion depth in z, the single cell layer of the 2-D case")
    a = ap.parse_args()
    dims, blocks = read_p2dfmt(a.src)
    write_p3d(a.dst, dims, blocks, a.thickness)
    npts = sum(ni * nj * 2 for ni, nj in dims)
    ncells = sum((ni - 1) * (nj - 1) for ni, nj in dims)
    print("wrote %s: %d block(s), %d points, %d cells before merging"
          % (a.dst, len(blocks), npts, ncells))


if __name__ == "__main__":
    main()
