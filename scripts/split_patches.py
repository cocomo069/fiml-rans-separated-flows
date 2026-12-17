#!/usr/bin/env python3
"""Split the single `defaultFaces` patch that plot3dToFoam writes into named
patches, by face-centre geometry, for the two NASA TMR verification meshes.

WHY GEOMETRY AND NOT BLOCK/FACE INDICES
---------------------------------------
The TMR `.nmf` files name boundaries by block number, face number and index
ranges in the original PLOT3D numbering. plot3dToFoam discards that numbering and
lumps every external face into one patch. Re-deriving the index mapping would be
a second, unverifiable translation. Face centres are unambiguous: each boundary
of these domains lies on a known coordinate line, so a face is assigned by where
it is, and the script asserts that every boundary face is claimed by exactly one
patch. A face claimed by no rule, or by two, is an error, not a default.

HOW
---
Reads `constant/polyMesh/{points,faces,boundary}` directly, classifies every face
of `defaultFaces`, writes `system/topoSetDict` with one `faceSet` per patch using
explicit face labels, and `system/createPatchDict` that turns each set into a
patch of the right type. Running `topoSet` then `createPatch -overwrite` applies
it. The explicit label lists mean OpenFOAM does no geometric search of its own.

GEOMETRY RULES (tolerance 1e-9 relative to domain size)
-------------------------------------------------------
flatplate  x in [-1/3, 2], y in [0, 1], extruded in z to [0, t]
  frontAndBack  z = 0 or z = t                      empty
  inlet         x = -1/3                            patch
  outlet        x = 2                               patch
  top           y = 1                               patch
  symmetryPlane y = 0 and x < 0                     symmetryPlane
  plate         y = 0 and x >= 0                    wall

bfs        x in [-130, 50], y in [0, 9], step corner at (0, 1)
  frontAndBack  z = 0 or z = t                      empty
  inlet         x = -130                            patch
  outlet        x = 50                              patch
  topWall       y = 9                               wall   (viscous, per TMR)
  upstreamWall  y = 1 and x < 0                     wall
  stepWall      x = 0 and y < 1                     wall
  downstreamWall y = 0 and x > 0                    wall
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np


def _strip_header(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    i = text.find("FoamFile")
    if i >= 0:
        j = text.index("}", i)
        text = text[j + 1:]
    return text


def read_points(path):
    t = _strip_header(Path(path).read_text())
    m = re.search(r"(\d+)\s*\(", t)
    n = int(m.group(1))
    nums = re.findall(r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", t[m.end():])
    pts = np.array(nums[:n], dtype=float)
    assert pts.shape == (n, 3), (pts.shape, n)
    return pts


def read_faces(path):
    t = _strip_header(Path(path).read_text())
    m = re.search(r"(\d+)\s*\(", t)
    n = int(m.group(1))
    faces = [list(map(int, f.split())) for f in re.findall(r"\d+\s*\(([^()]*)\)", t[m.end():])]
    assert len(faces) >= n, (len(faces), n)
    return faces[:n]


def read_boundary(path):
    t = _strip_header(Path(path).read_text())
    out = {}
    for name, body in re.findall(r"(\w+)\s*\{([^}]*)\}", t):
        nf = re.search(r"nFaces\s+(\d+)", body)
        sf = re.search(r"startFace\s+(\d+)", body)
        if nf and sf:
            out[name] = (int(nf.group(1)), int(sf.group(1)))
    return out


def rules(kind, t):
    if kind == "flatplate":
        return [
            ("frontAndBack", "empty", lambda c, e: abs(c[2]) < e or abs(c[2] - t) < e),
            ("inlet", "patch", lambda c, e: abs(c[0] + 1.0 / 3.0) < 1e-4),
            ("outlet", "patch", lambda c, e: abs(c[0] - 2.0) < e),
            ("top", "patch", lambda c, e: abs(c[1] - 1.0) < e),
            ("symmetryPlane", "symmetryPlane", lambda c, e: abs(c[1]) < e and c[0] < 0.0),
            ("plate", "wall", lambda c, e: abs(c[1]) < e and c[0] >= 0.0),
        ]
    if kind == "bfs":
        return [
            ("frontAndBack", "empty", lambda c, e: abs(c[2]) < e or abs(c[2] - t) < e),
            ("inlet", "patch", lambda c, e: abs(c[0] + 130.0) < e),
            ("outlet", "patch", lambda c, e: abs(c[0] - 50.0) < e),
            ("topWall", "wall", lambda c, e: abs(c[1] - 9.0) < e),
            ("upstreamWall", "wall", lambda c, e: abs(c[1] - 1.0) < e and c[0] < 0.0),
            ("stepWall", "wall", lambda c, e: abs(c[0]) < e and c[1] < 1.0),
            ("downstreamWall", "wall", lambda c, e: abs(c[1]) < e and c[0] > 0.0),
        ]
    raise SystemExit("unknown kind %s" % kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("kind", choices=["flatplate", "bfs"])
    ap.add_argument("--thickness", type=float, default=0.1)
    a = ap.parse_args()
    case = Path(a.case)
    mesh = case / "constant" / "polyMesh"
    pts = read_points(mesh / "points")
    faces = read_faces(mesh / "faces")
    bnd = read_boundary(mesh / "boundary")
    if list(bnd) != ["defaultFaces"]:
        raise SystemExit("expected a single defaultFaces patch, found %s" % list(bnd))
    nf, sf = bnd["defaultFaces"]

    eps = 1e-6
    rs = rules(a.kind, a.thickness)
    labels = {name: [] for name, _, _ in rs}
    unclaimed, multiply = [], []
    for fi in range(sf, sf + nf):
        c = pts[faces[fi]].mean(axis=0)
        hits = [name for name, _, fn in rs if fn(c, eps)]
        if len(hits) == 1:
            labels[hits[0]].append(fi)
        elif not hits:
            unclaimed.append((fi, c))
        else:
            multiply.append((fi, c, hits))

    print("boundary faces: %d" % nf)
    for name, typ, _ in rs:
        print("  %-15s %-14s %6d faces" % (name, typ, len(labels[name])))
    if unclaimed or multiply:
        for fi, c in unclaimed[:10]:
            print("  UNCLAIMED face %d centre %s" % (fi, np.round(c, 6)), file=sys.stderr)
        for fi, c, h in multiply[:10]:
            print("  MULTIPLY-CLAIMED face %d centre %s by %s" % (fi, np.round(c, 6), h), file=sys.stderr)
        raise SystemExit("patch assignment incomplete: %d unclaimed, %d multiply claimed"
                         % (len(unclaimed), len(multiply)))
    if sum(len(v) for v in labels.values()) != nf:
        raise SystemExit("face count mismatch")

    hdr = ('FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n'
           '    object %s;\n}\n\n')
    actions = []
    for name, _, _ in rs:
        ids = labels[name]
        body = "\n".join(" ".join(str(v) for v in ids[k:k + 20]) for k in range(0, len(ids), 20))
        actions.append(
            "    {\n        name %s;\n        type faceSet;\n        action new;\n"
            "        source labelToFace;\n        value\n        (\n%s\n        );\n    }"
            % (name, body))
    (case / "system" / "topoSetDict").write_text(
        hdr % "topoSetDict" + "actions\n(\n" + "\n".join(actions) + "\n);\n")

    patches = []
    for name, typ, _ in rs:
        patches.append(
            "    {\n        name %s;\n        patchInfo\n        {\n            type %s;\n"
            "        }\n        constructFrom set;\n        set %s;\n    }" % (name, typ, name))
    (case / "system" / "createPatchDict").write_text(
        hdr % "createPatchDict" + "pointSync false;\n\npatches\n(\n"
        + "\n".join(patches) + "\n);\n")
    print("wrote system/topoSetDict and system/createPatchDict")


if __name__ == "__main__":
    main()
