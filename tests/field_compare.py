#!/usr/bin/env python3
"""
Standalone OpenFOAM ASCII field comparator for equivalence test.

Parses volScalarField/volVectorField ASCII files written at writePrecision
12 directly (no OpenFOAM Python bindings, no dependency on the concurrently
developed fiml/io.py) and compares two fields cell by cell.

This file is self-contained on purpose: it is used only by
test_beta_equivalence.sh and must not import anything from fiml/.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

_UNIFORM_SCALAR_RE = re.compile(
    r"internalField\s+uniform\s+([-+0-9.eE]+)\s*;"
)
_UNIFORM_VECTOR_RE = re.compile(
    r"internalField\s+uniform\s+\(([^)]*)\)\s*;"
)
_NONUNIFORM_HEADER_RE = re.compile(
    r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*\n(\d+)\s*\n\(",
)


def parse_field(path: Path) -> np.ndarray:
    """Return internalField values as an (N,) or (N,3) float64 array."""
    text = path.read_text()

    m = _NONUNIFORM_HEADER_RE.search(text)
    if m:
        kind, n = m.group(1), int(m.group(2))
        start = m.end()

        if kind == "scalar":
            # The outer list has no nested parens for a scalar field, so
            # the first ")" after start is the list's own closing paren.
            end = text.index(")", start)
            body = text[start:end]
            vals = np.fromstring(body, sep="\n", dtype=np.float64)
            if vals.size != n:
                # Some numbers may be separated by whitespace/newlines
                # inconsistently; fall back to a general tokenizer.
                vals = np.array(
                    [float(tok) for tok in body.split()], dtype=np.float64
                )
            assert vals.size == n, f"{path}: expected {n} scalars, got {vals.size}"
            return vals
        else:
            # vector: "(x y z)\n(x y z)\n...\n)" -- each entry is itself
            # parenthesized, so take exactly the first n "(x y z)" matches
            # after start rather than trying to locate the outer closing
            # paren by searching for ")" (that would stop at the first
            # entry's own closing paren).
            triple_re = re.compile(
                r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)"
            )
            triples = []
            for i, tm in enumerate(triple_re.finditer(text, start)):
                if i >= n:
                    break
                triples.append(tm.groups())
            assert len(triples) == n, (
                f"{path}: expected {n} vectors, got {len(triples)}"
            )
            return np.array(triples, dtype=np.float64)

    m = _UNIFORM_VECTOR_RE.search(text)
    if m and "(" in m.group(1):
        pass  # not expected, handled below only if plain uniform scalar fails

    m = _UNIFORM_SCALAR_RE.search(text)
    if m:
        return np.array([float(m.group(1))], dtype=np.float64)

    m = _UNIFORM_VECTOR_RE.search(text)
    if m:
        comps = [float(tok) for tok in m.group(1).split()]
        return np.array([comps], dtype=np.float64)

    raise ValueError(f"could not parse internalField in {path}")


def compare(name: str, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (max_abs_diff, max_rel_diff) between two field arrays.

    Broadcasts a uniform field (size 1) against a non-uniform one of the
    same shape otherwise, so a converged-to-uniform field on one side does
    not spuriously fail the shape check.
    """
    if a.shape != b.shape:
        if a.shape[0] == 1 and b.shape[0] != 1:
            a = np.broadcast_to(a, b.shape)
        elif b.shape[0] == 1 and a.shape[0] != 1:
            b = np.broadcast_to(b, a.shape)
        else:
            raise ValueError(
                f"{name}: shape mismatch {a.shape} vs {b.shape}"
            )

    diff = np.abs(a - b)
    max_abs = float(diff.max())

    denom = np.maximum(np.abs(a), np.abs(b))
    denom = np.maximum(denom, 1e-300)
    rel = diff / denom
    # Where both values are (numerically) zero, treat relative diff as 0.
    both_tiny = (np.abs(a) < 1e-300) & (np.abs(b) < 1e-300)
    rel = np.where(both_tiny, 0.0, rel)
    max_rel = float(rel.max())

    return max_abs, max_rel


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "usage: field_compare.py <caseA_time_dir> <caseB_time_dir> "
            "<rel_tol>",
            file=sys.stderr,
        )
        return 2

    dir_a = Path(sys.argv[1])
    dir_b = Path(sys.argv[2])
    rel_tol = float(sys.argv[3])

    fields = ["U", "p", "nuTilda"]
    worst_rel = 0.0
    ok = True

    for f in fields:
        pa = dir_a / f
        pb = dir_b / f
        if not pa.is_file() or not pb.is_file():
            print(f"MISSING: {pa} or {pb}")
            ok = False
            continue

        a = parse_field(pa)
        b = parse_field(pb)
        max_abs, max_rel = compare(f, a, b)
        worst_rel = max(worst_rel, max_rel)

        status = "PASS" if max_rel < rel_tol else "FAIL"
        print(
            f"{f:10s} max_abs_diff = {max_abs:.6e}   "
            f"max_rel_diff = {max_rel:.6e}   [{status}]"
        )
        if max_rel >= rel_tol:
            ok = False

    print(f"\nworst max_rel_diff over U,p,nuTilda = {worst_rel:.6e} "
          f"(tolerance {rel_tol:.1e})")

    if not ok:
        print("EQUIVALENCE TEST: FAILED")
        return 1

    print("EQUIVALENCE TEST: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
