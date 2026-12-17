#!/usr/bin/env python3
"""Write a uniform beta = 1 volScalarField whose boundaryField matches a mesh.

    python3 scripts/write_uniform_beta.py <case_dir> <out_file> [--location <time>]

WHY
---
`tests/test_beta_equivalence.sh` used to paste a heredoc `beta` file carrying the
periodic-hill patch names, so it could not run on any other mesh (and the step half of the equivalence test was never run). This tool
generates the boundaryField from `constant/polyMesh/boundary`:

    wall, patch            zeroGradient
    cyclic, cyclicAMI      the same constraint type
    empty, symmetry, symmetryPlane, wedge   the same constraint type

beta enters SpalartAllmarasBeta only as a cell-wise factor on the nuTilda
production term, so its boundary values are never used; the entries exist
because OpenFOAM requires one per patch. Any other patch type is refused rather
than guessed. Standalone (no numpy, no fiml import) so the equivalence script can
call it with the system python.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TYPE_MAP = {
    "wall": "zeroGradient",
    "patch": "zeroGradient",
    "cyclic": "cyclic",
    "cyclicAMI": "cyclicAMI",
    "empty": "empty",
    "symmetry": "symmetry",
    "symmetryPlane": "symmetryPlane",
    "wedge": "wedge",
}


def _matching(text, i, open_c, close_c):
    depth = 0
    for k in range(i, len(text)):
        if text[k] == open_c:
            depth += 1
        elif text[k] == close_c:
            depth -= 1
            if depth == 0:
                return k
    raise ValueError("unbalanced %s%s" % (open_c, close_c))


def read_patch_types(case_dir):
    text = (Path(case_dir) / "constant" / "polyMesh" / "boundary").read_text()
    m = re.search(r"\}\s*\n\s*//.*?\n", text, re.S)       # skip the FoamFile header
    body = text[m.end():] if m else text
    start = body.index("(")
    inner = body[start + 1:_matching(body, start, "(", ")")]
    out = []
    for pm in re.finditer(r"(\w+)\s*\{", inner):
        b0 = pm.end() - 1
        pbody = inner[b0 + 1:_matching(inner, b0, "{", "}")]
        tm = re.search(r"\btype\s+(\w+)\s*;", pbody)
        if not tm:
            raise ValueError("patch %s has no type" % pm.group(1))
        out.append((pm.group(1), tm.group(1)))
    return out


def render(patches, location):
    lines = [
        "/*--------------------------------*- C++ -*----------------------------------*\\",
        "  written by scripts/write_uniform_beta.py",
        "\\*---------------------------------------------------------------------------*/",
        "FoamFile",
        "{",
        "    version     2.0;",
        "    format      ascii;",
        "    class       volScalarField;",
        '    location    "%s";' % location,
        "    object      beta;",
        "}",
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //",
        "",
        "dimensions      [0 0 0 0 0 0 0];",
        "",
        "internalField   uniform 1;",
        "",
        "boundaryField",
        "{",
    ]
    for name, ptype in patches:
        if ptype not in TYPE_MAP:
            raise ValueError("patch %s has type %s, which this tool does not map" % (name, ptype))
        lines += ["    %s" % name, "    {", "        type            %s;" % TYPE_MAP[ptype], "    }"]
    lines += ["}", "", "", "// ************************************************************************* //", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("out_file")
    ap.add_argument("--location", default="0")
    a = ap.parse_args(argv)
    patches = read_patch_types(a.case_dir)
    Path(a.out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_file).write_text(render(patches, a.location))
    print("wrote %s: %s" % (a.out_file, ", ".join("%s(%s)" % p for p in patches)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
