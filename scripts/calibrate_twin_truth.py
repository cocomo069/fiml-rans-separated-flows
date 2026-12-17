#!/usr/bin/env python3
"""Calibrate the twin experiment's imposed correction.

WHY THIS IS NEEDED
The first twin experiment stopped at inversion iteration 0 with the discrepancy
principle satisfied: misfit 0.209 against a stopping threshold of tau^2 = 2.04.
That was the correct behaviour for the problem it was given, and the problem it
was given was not a test of anything. Two compounding reasons:

  1. Noise mismatch. The synthetic data was generated with noise at 2 percent of
     the crest bulk velocity, but the inversion was told sigma_obs was 5 percent.
     Assuming 2.5 times more noise than exists deflates the misfit by 6.25.

  2. The imposed correction was far too weak. It moved the whole-field velocity by
     E_U = 0.029 and reattachment by 1.1 percent, from 7.748 to 7.666. The real
     problem this pipeline exists to solve has E_U = 0.096 and a reattachment error
     of 65 percent. The twin was roughly three times easier in velocity and nearly
     sixty times easier in the quantity that matters.

Even with the noise matched the misfit would have been 1.31, still below the
threshold, so both had to change.

WHAT A TWIN EXPERIMENT IS FOR
It should pose a problem of the same difficulty as the real one, so that passing it
is evidence the loop can solve the real one. That means the imposed correction must
produce a velocity error and a reattachment shift comparable to the real model-form
error, and the assumed noise must be the noise actually present.

This script forward solves several candidate corrections and reports, for each:
  E_U against the baseline           target about 0.10, matching the real error
  reattachment                       target a large shift from the baseline 7.748
  KL basis projection residual       must be small, or the twin is also silently
                                     testing whether the basis can represent the
                                     truth, which is a different question

The projection residual matters. If the truth is not representable in the 40 mode
basis, a failure to recover it says nothing about the inversion.
"""

import argparse
import json
import os
import shutil
import subprocess

import numpy as np

from fiml import io as fio
from fiml import kl as fkl
from fiml import metrics
from fiml.runner import clone_case, run_batch

BASE = os.path.expanduser("~/fiml/cases/periodic_hills/PH-a10")
WORK = os.path.join(os.environ.get("FIML_RUN", os.path.join(os.environ.get("FIML_ROOT", "."), "runs")), "twin_calibration")
LIB = "libSpalartAllmarasBeta.so"
ACT = os.path.expanduser("~/fiml/env/activate.sh")

# (name, amplitude, x0, y0, lx, ly)
# The shear layer springs from the crest near x = 0, y = 1 and runs downstream,
# so a correction meant to shorten the bubble sits above and behind the crest.
CANDIDATES = [
    ("c0_original", 0.6, 2.0, 1.2, 1.5, 0.30),
    ("c1_stronger", 1.2, 2.0, 1.2, 1.5, 0.30),
    ("c2_wide", 1.5, 2.5, 1.15, 2.5, 0.40),
    ("c3_broad", 2.0, 3.0, 1.05, 3.0, 0.50),
]


def foam_set(case, rel, entry, value):
    cmd = ('source "%s" > /dev/null 2>&1; cd "$HOME"; '
           'foamDictionary "%s/%s" -entry %s -set "%s"' % (ACT, case, rel, entry, value))
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("foamDictionary failed: %s %s\n%s" % (rel, entry, r.stderr[:300]))


def beta_true(centres, amp, x0, y0, lx, ly):
    x, y = centres[:, 0], centres[:, 1]
    g = np.exp(-((x - x0) ** 2 / (2 * lx ** 2) + (y - y0) ** 2 / (2 * ly ** 2)))
    return np.exp(amp * g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-kl", type=int, default=40)
    args = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    centres = fio.read_cell_centres(BASE)
    V = fio.read_cell_volumes(BASE)
    warm = fio.latest_time(BASE)
    Ubase = fio.read_field(os.path.join(BASE, warm, "U")).values
    basis = fkl.load_basis("PH-a10_reference", args.n_kl)

    tmpl = fio.read_field(os.path.join(BASE, "0", "beta"), n_cells=len(V))

    cases, metas = [], []
    for name, amp, x0, y0, lx, ly in CANDIDATES:
        b = beta_true(centres, amp, x0, y0, lx, ly)
        theta = np.log(b)

        # how well can the 40-mode basis represent this correction?
        # coefficients by least squares in the whitened basis, then residual
        A = basis.Phi * np.sqrt(basis.lam)[None, :]
        coef, *_ = np.linalg.lstsq(A, theta, rcond=None)
        resid = theta - A @ coef
        proj_res = float(np.linalg.norm(resid) / max(np.linalg.norm(theta), 1e-30))

        dst = os.path.join(WORK, name)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        clone_case(BASE, dst, link_mesh=True)
        shutil.copy2(os.path.join(BASE, "case.json"), os.path.join(dst, "case.json"))
        for f in ("U", "p", "nuTilda", "nut"):
            s = os.path.join(BASE, warm, f)
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(dst, "0", f))
        fio.write_field(os.path.join(dst, "0", "beta"), "beta", b,
                        tmpl.boundary_text, [0, 0, 0, 0, 0, 0, 0], "volScalarField", "0")
        foam_set(dst, "system/controlDict", "endTime", str(args.iters))
        foam_set(dst, "system/controlDict", "writeInterval", str(args.iters))
        for f in ("p", "U", "nuTilda"):
            foam_set(dst, "system/fvSolution", "SIMPLE/residualControl/%s" % f, "0")
        foam_set(dst, "constant/turbulenceProperties", "RAS/RASModel", "SpalartAllmarasBeta")

        cases.append(dst)
        metas.append(dict(name=name, amplitude=amp, x0=x0, y0=y0, lx=lx, ly=ly,
                          beta_max=float(b.max()), proj_residual=proj_res))
        print("%-14s beta_max=%5.2f  basis projection residual=%.4f"
              % (name, b.max(), proj_res))

    print("\nforward solving %d candidates at %d workers ..." % (len(cases), args.workers))
    results = run_batch(cases, max_workers=args.workers, extra_libs=(LIB,))

    base_pb = metrics.primary_bubble(BASE, warm, source="velocity")
    print("\nbaseline reattachment %.4f, real-problem targets: E_U about 0.096, "
          "reattachment about 4.68\n" % base_pb["x_reatt"])
    print("%-14s %-9s %-11s %-11s %-9s %s"
          % ("candidate", "E_U", "reatt", "d_reatt %", "proj_res", "verdict"))

    rows = []
    for meta, case, r in zip(metas, cases, results):
        U = fio.read_field(os.path.join(case, str(args.iters), "U")).values
        num = float(np.sum(V * np.sum((U - Ubase) ** 2, axis=1)))
        den = float(np.sum(V * np.sum(Ubase ** 2, axis=1)))
        E = float(np.sqrt(num / den))
        pb = metrics.primary_bubble(case, str(args.iters), source="velocity")
        d = 100.0 * (pb["x_reatt"] - base_pb["x_reatt"]) / base_pb["x_reatt"]
        # a good twin is close to the real difficulty and cleanly representable
        good = (0.06 <= E <= 0.16) and abs(d) >= 15 and meta["proj_residual"] < 0.15
        meta.update(E_U_vs_baseline=E, reattachment=pb["x_reatt"],
                    reatt_change_pct=d, converged=bool(r.converged),
                    suitable=bool(good))
        rows.append(meta)
        print("%-14s %-9.4f %-11.4f %-+11.2f %-9.4f %s"
              % (meta["name"], E, pb["x_reatt"], d, meta["proj_residual"],
                 "SUITABLE" if good else ""))

    out = os.path.expanduser("~/fiml/results/twin_calibration.json")
    with open(out, "w") as fh:
        json.dump(dict(baseline_reattachment=base_pb["x_reatt"],
                       real_E_U=0.0964, real_reattachment=4.6843,
                       candidates=rows), fh, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
