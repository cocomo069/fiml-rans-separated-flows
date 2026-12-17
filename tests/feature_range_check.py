#!/usr/bin/env python3
"""
Range/sanity check for the eta1..eta7 diagnostic fields written by
SpalartAllmarasBeta when writeFeatures is on.

Checks: field exists, no NaN/Inf, every value in [-1, 1]. Reports min, max,
mean per field. Self-contained, does not import fiml/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_compare import parse_field  # noqa: E402


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: feature_range_check.py <time_dir>", file=sys.stderr)
        return 2

    time_dir = Path(sys.argv[1])
    etas = [f"eta{i}" for i in range(1, 8)]

    ok = True
    for name in etas:
        path = time_dir / name
        if not path.is_file():
            print(f"{name}: MISSING file {path}")
            ok = False
            continue

        vals = parse_field(path)
        n_nan = int(np.isnan(vals).sum())
        n_inf = int(np.isinf(vals).sum())
        vmin = float(np.nanmin(vals))
        vmax = float(np.nanmax(vals))
        vmean = float(np.nanmean(vals))

        in_range = (vmin >= -1.0 - 1e-12) and (vmax <= 1.0 + 1e-12)
        status = "PASS" if (n_nan == 0 and n_inf == 0 and in_range) else "FAIL"
        if status == "FAIL":
            ok = False

        print(
            f"{name:6s} n={vals.size:6d}  min={vmin:+.6e}  "
            f"max={vmax:+.6e}  mean={vmean:+.6e}  "
            f"nan={n_nan}  inf={n_inf}  [{status}]"
        )

    print("\nFEATURE RANGE CHECK:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
