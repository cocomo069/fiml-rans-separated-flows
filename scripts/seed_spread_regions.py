#!/usr/bin/env python3
"""Recompute the seed-ensemble correction spread on regions large enough to mean
something.

WHY THIS EXISTS
---------------
The seed ensemble reports how much the inferred correction varies
across seeds as the spread of `median_beta_shear_layer`: 3.6 percent on PH-a12
up to 108 percent on PH-a05. That quantity is computed by both inversion drivers
from `fiml.features.region_masks(...)["shear_layer"]`: cells in the top 10
percent of the WHOLE domain by SA strain rate, after removing the attached
boundary layer and the recirculation. Most high-strain cells fall in those
removed regions, so the mask is left with 7 to 24 cells. A median over seven
cells is not a population statistic.

One worse possibility was checked and ruled out before writing this: the masks
are built from `compute_features(case_dir, time=restart_time)`, the case's
converged BASELINE, so the same cells are used for every seed of a case. The
spread is not contaminated by mask membership changing between seeds. The only
problem is size.

WHAT IT COMPUTES
----------------
For each of PH-a05, PH-a08, PH-a12, PH-a15 and its three seeds (the campaign reference
run plus seeds 2 and 3), on four regions:

  shear_layer_driver   exactly the drivers' mask, kept for continuity with the
                       numbers already published, with its cell count shown
  recirculation_base   baseline cells with Ux < 0 that are not attached boundary
                       layer, the drivers' own recirculation mask
  reversed_reference   cells where the REFERENCE field has Ux < 0, the mask the
                       gain-fraction metric uses
  active               shear_layer_driver OR recirculation_base, the region the
                       regression weights (fiml.train)

and per region:
  n_cells, per-seed median beta, relative spread (max - min) / min of those
  medians, a 95 percent bootstrap interval for each seed's median (2000
  resamples of the region's cells, fixed seed), and the volume-weighted RMS
  difference in log beta between each pair of seeds, which uses every cell
  rather than one summary number per seed.

Output: results/seed_spread_regions.json and a printed table.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import read_field, read_cell_centres, read_cell_volumes, latest_time  # noqa: E402
from fiml.features import compute_features, region_masks  # noqa: E402

CASES = ["PH-a05", "PH-a08", "PH-a12", "PH-a15"]
RES = R / "results"
N_BOOT = 2000
RNG = np.random.default_rng(20260913)


def beta_paths(case):
    return {
        "reference (seed 1)": RES / "beta_inv" / case / "beta",
        "seed 2": RES / "beta_inv_variants" / (case + "_seed2") / "beta",
        "seed 3": RES / "beta_inv_variants" / (case + "_seed3") / "beta",
    }


def boot_ci(vals):
    if vals.size < 2:
        return [float("nan"), float("nan")]
    idx = RNG.integers(0, vals.size, size=(N_BOOT, vals.size))
    meds = np.median(vals[idx], axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def main():
    out = {}
    for case in CASES:
        cdir = R / "cases" / "periodic_hills" / case
        h = float(json.loads((cdir / "case.json").read_text()).get("h", 1.0))
        restart = latest_time(cdir)
        centres = read_cell_centres(cdir)
        n = centres.shape[0]
        V = read_cell_volumes(cdir)
        feats = compute_features(cdir, time=restart)
        m = region_masks(centres, feats, feats.y, h=h)
        Uref = read_field(cdir / "reference" / "UDNS", n_cells=n).values
        regions = {
            "shear_layer_driver": np.asarray(m["shear_layer"], bool),
            "recirculation_base": np.asarray(m["recirculation"], bool),
            "reversed_reference": Uref[:, 0] < 0.0,
            "active": np.asarray(m["shear_layer"], bool) | np.asarray(m["recirculation"], bool),
        }

        betas = {}
        for label, p in beta_paths(case).items():
            if not p.exists():
                raise SystemExit("missing beta field: %s" % p)
            betas[label] = read_field(p, n_cells=n).values.reshape(-1)

        case_out = {"restart_time": restart, "regions": {}}
        for rname, mask in regions.items():
            nc = int(mask.sum())
            r = {"n_cells": nc, "median_beta": {}, "median_ci95": {}, "pair_rms_log_beta": {}}
            if nc == 0:
                case_out["regions"][rname] = r
                continue
            for label, b in betas.items():
                r["median_beta"][label] = float(np.median(b[mask]))
                r["median_ci95"][label] = boot_ci(b[mask])
            meds = list(r["median_beta"].values())
            r["relative_spread_of_medians"] = float((max(meds) - min(meds)) / min(meds))
            w = V[mask] / V[mask].sum()
            pair_vals = []
            for a, b in combinations(betas, 2):
                d = np.log(betas[a][mask]) - np.log(betas[b][mask])
                rms = float(np.sqrt(np.sum(w * d * d)))
                r["pair_rms_log_beta"]["%s vs %s" % (a, b)] = rms
                pair_vals.append(rms)
            r["mean_pair_rms_log_beta"] = float(np.mean(pair_vals))
            case_out["regions"][rname] = r
        out[case] = case_out

    dst = RES / "seed_spread_regions.json"
    dst.write_text(json.dumps(out, indent=2))

    print("%-8s %-20s %7s %10s %10s %10s %9s %9s" % (
        "case", "region", "cells", "med ref", "med s2", "med s3", "spread", "RMS dlnb"))
    for case in CASES:
        for rname in ["shear_layer_driver", "recirculation_base", "reversed_reference", "active"]:
            r = out[case]["regions"][rname]
            if r["n_cells"] == 0:
                print("%-8s %-20s %7d   (empty)" % (case, rname, 0))
                continue
            med = list(r["median_beta"].values())
            print("%-8s %-20s %7d %10.4f %10.4f %10.4f %8.1f%% %9.4f" % (
                case, rname, r["n_cells"], med[0], med[1], med[2],
                100 * r["relative_spread_of_medians"], r["mean_pair_rms_log_beta"]))
        ci = out[case]["regions"]["shear_layer_driver"]["median_ci95"]
        print("%-8s %-20s bootstrap 95%% CI of the tiny-mask median: %s" % (
            "", "", "  ".join("%s [%.3f, %.3f]" % (k.split()[0], v[0], v[1]) for k, v in ci.items())))
    print("\nwrote %s" % dst)


if __name__ == "__main__":
    main()
