#!/usr/bin/env python3
"""Feature-space overlap diagnostic: is a held-out case out of distribution?

WHAT IT MEASURES
----------------
Per test case, the out-of-distribution fraction is the share of test cells whose
nearest-neighbour distance to the training feature cloud exceeds the 95th percentile of
the training cloud's own nearest-neighbour distances.

Procedure, exactly:
  1. Pool the seven invariant features of the training cases (PH-a08, PH-a10,
     PH-a15) from their frozen solutions, via `fiml.train.load_case_data`, the
     same loader the regression trained on, so train and diagnostic see identical
     features.
  2. Standardise with the training mean and standard deviation. The held-out cells
     are standardised with the TRAINING statistics, never their own.
  3. Subsample 20 000 training cells with a fixed seed.
  4. Threshold: the 95th percentile of each subsampled training cell's distance
     to its nearest OTHER training cell (the 2nd neighbour, so a cell never
     counts itself at distance zero).
  5. For each test cell, distance to the nearest subsampled training cell.
     OOD fraction = share above the threshold.

REPORTED, AND WHY EACH ONE
--------------------------
- OOD fraction by cell count and by volume (cell counts
  over-represent the refined near-wall region).
- OOD fraction restricted to each region mask the regression uses, because the
  correction that matters sits in the shear layer, and a case can be in
  distribution on average and out of it exactly there.
- Leave-one-case-out OOD for each TRAINING case against the other two. PH-a15
  learned its reattachment correction in sample (57.8 percent) while PH-a12
  did not transfer it (5.1 percent); how far each case sits from the rest of the
  family is the natural context for that contrast.
- The frozen300 a posteriori gain fractions from the full-budget matrix
  (`experiments/aposteriori/aposteriori_results.json`) next to
  the OOD fractions. The OOD-versus-gain correlation is meant to run across four
  test cases; with only PH-a12 and PH-a05 available until PH-Re10595 and the step
  are run, the correlation is not computed, because a correlation of two points
  is always plus or minus one and says nothing.

BACKWARD-FACING STEP
---------------------------------------
With EXTRA_HELD_OUT="PH-Re10595 BFS" the step is a held-out case. Its main OOD
numbers are over the correction-window cells (the cells `load_case_data("BFS")`
returns, the cells the inversion constrains), and the same numbers over the
whole domain are reported beside them under `whole_domain`. The step's gains
come from its a posteriori record, where `gain_whole`, `gain_recirc` and
`gain_reatt` are the raw E_prof, E_prof,low and x_r gains (flagged there), so a
correlation over hills and the step mixes metrics and is labelled as such.

Output: `results/feature_overlap.json`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.train import (load_case_data, FEATURE_SETS, TRAIN_CASES,  # noqa: E402
                        HELD_OUT_CASES)

FEATURES = FEATURE_SETS["all7"]
N_SUB = 20000
SEED = 20260913
PCT = 95.0
APOST = R / "experiments" / "aposteriori" / "aposteriori_results.json"
# Extra held-out cases beyond fiml.train.HELD_OUT_CASES, e.g. EXTRA_HELD_OUT="PH-Re10595".
# Their a posteriori gains are read from APOST_EXTRA, a list of results files.
EXTRA_HELD_OUT = os.environ.get("EXTRA_HELD_OUT", "").split()
APOST_EXTRA = [Path(x) for x in os.environ.get("APOST_EXTRA", "").split()]


def features(cd):
    return np.stack([cd.eta[f] for f in FEATURES], axis=1)


def build_cloud(cases):
    X = np.concatenate([features(c) for c in cases])
    V = np.concatenate([c.V for c in cases])
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    rng = np.random.default_rng(SEED)
    idx = rng.choice(Z.shape[0], size=min(N_SUB, Z.shape[0]), replace=False)
    sub = Z[idx]
    nn = NearestNeighbors(n_neighbors=2).fit(sub)
    d_self, _ = nn.kneighbors(sub)
    thr = float(np.percentile(d_self[:, 1], PCT))
    return dict(mu=mu, sd=sd, sub=sub, nn=nn, thr=thr, n_pool=int(Z.shape[0]), V=V)


def ood(cloud, cd):
    Z = (features(cd) - cloud["mu"]) / cloud["sd"]
    d, _ = cloud["nn"].kneighbors(Z, n_neighbors=1)
    d = d[:, 0]
    flag = d > cloud["thr"]
    out = dict(
        n_cells=int(flag.size),
        ood_fraction_cells=float(flag.mean()),
        ood_fraction_volume=float(cd.V[flag].sum() / cd.V.sum()),
        median_distance_over_threshold=float(np.median(d) / cloud["thr"]),
        regions={},
    )
    for k, m in cd.masks.items():
        m = np.asarray(m, dtype=bool)
        if m.any():
            out["regions"][k] = dict(n_cells=int(m.sum()),
                                     ood_fraction_cells=float(flag[m].mean()),
                                     ood_fraction_volume=float(cd.V[m & flag].sum() / cd.V[m].sum()))
    return out


def _finite(x):
    import math
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def ood_gain_correlation(held_out, mixing):
    """OOD fraction against the frozen300 a posteriori gain over the held-out cases.

    NaN gains are excluded per metric: on the step a gain is NaN when its headroom
    is negative or does not exceed the metric's resolution,
    and such a number may not be quoted, so it may not enter a correlation either.
    When a metric loses cases, its entry reports `n_used` and the `excluded` cases
    with the reason; with fewer than 3 usable cases it is "not computed". Without
    exclusions the output is exactly what this tool always wrote.
    """
    pairs = [(c, r["ood_fraction_cells"], r["aposteriori_gain_frozen300_fullbudget"])
             for c, r in held_out.items()
             if r.get("aposteriori_gain_frozen300_fullbudget")]
    n_test = len(pairs)
    if n_test < 3:
        return ("not computed: %d held-out cases with gains. A correlation over two points is "
                "always +-1." % n_test)
    from scipy.stats import pearsonr, spearmanr
    corr = {"n": n_test,
            "caveat": ("n = %d held-out cases. With so few points a correlation "
                       "describes these cases and supports no significance "
                       "claim; p-values are reported for completeness only." % n_test)}
    for key in ("whole", "reatt"):
        use = [(o, g[key]) for c, o, g in pairs if _finite(g.get(key))]
        excluded = [dict(case=c, reason=("gain_%s is NaN: not a quotable gain (headroom negative or at or "
                                         "below the metric resolution), or not "
                                         "scored" % key))
                    for c, o, g in pairs if not _finite(g.get(key))]
        if len(use) < 3:
            corr["gain_" + key] = dict(result="not computed: %d held-out cases with a quotable gain" % len(use),
                                       n_used=len(use), excluded=excluded)
            continue
        ood_v = np.array([u[0] for u in use])
        g = np.array([u[1] for u in use])
        pr = pearsonr(ood_v, g)
        sr = spearmanr(ood_v, g)
        entry = {"pearson_r": float(pr[0]), "pearson_p": float(pr[1]),
                 "spearman_rho": float(sr[0]), "spearman_p": float(sr[1])}
        if excluded:
            entry["n_used"] = len(use)
            entry["excluded"] = excluded
        corr["gain_" + key] = entry
    if mixing:
        corr["mixing_metrics"] = "hill gains are E_U based, step gains E_prof and x_r based"
    return corr


def main():
    held = list(HELD_OUT_CASES) + [c for c in EXTRA_HELD_OUT if c not in HELD_OUT_CASES]
    all_cases = list(TRAIN_CASES) + held
    data = {c: load_case_data(c) for c in all_cases}

    gains = {}
    for apath in [APOST] + APOST_EXTRA:
        if not apath.exists():
            continue
        for r in json.loads(apath.read_text()):
            f = r["ml"]["frozen300"]
            if f.get("status") == "ok":
                gains[r["case"]] = dict(whole=f["gain_whole"], recirc=f["gain_recirc"],
                                        reatt=f["gain_reatt"])

    cloud = build_cloud([data[c] for c in TRAIN_CASES])
    result = dict(
        definition=("OOD fraction = share of test cells whose nearest-neighbour distance "
                    "to the standardised training feature cloud (20 000-cell subsample) "
                    "exceeds the %g th percentile of the training cloud's own "
                    "leave-self-out nearest-neighbour distance" % PCT),
        features=list(FEATURES), train_cases=list(TRAIN_CASES), subsample=N_SUB, seed=SEED,
        threshold=cloud["thr"], training_pool_cells=cloud["n_pool"],
        held_out={}, leave_one_case_out={},
    )
    for c in held:
        result["held_out"][c] = ood(cloud, data[c])
        result["held_out"][c]["aposteriori_gain_frozen300_fullbudget"] = gains.get(c)
        if data[c].cell_idx is not None:
            result["held_out"][c]["cells_scope"] = "correction window (%d cells)" % data[c].cell_idx.size
            result["held_out"][c]["whole_domain"] = ood(cloud, load_case_data(c, window_only=False))
            if c in gains:
                result["held_out"][c]["gain_note"] = ("step gains are E_prof (whole), E_prof,low "
                                                      "(recirc) and x_r error (reatt), not E_U")

    for c in TRAIN_CASES:
        others = [data[o] for o in TRAIN_CASES if o != c]
        cl = build_cloud(others)
        r = ood(cl, data[c])
        r["cloud_cases"] = [o for o in TRAIN_CASES if o != c]
        r["threshold"] = cl["thr"]
        r["aposteriori_gain_frozen300_fullbudget"] = gains.get(c)
        result["leave_one_case_out"][c] = r

    result["ood_vs_gain_correlation"] = ood_gain_correlation(
        result["held_out"], any(data[c].cell_idx is not None for c in held))

    dst = R / "results" / "feature_overlap.json"
    dst.write_text(json.dumps(result, indent=2))

    print("threshold (95th pct of training self-NN distance): %.4f" % cloud["thr"])
    print("%-8s %-22s %9s %9s %11s %9s %9s" % ("case", "role", "OOD cells", "OOD vol",
                                                "d/thr med", "gainWhole", "gainReatt"))
    for c in held:
        r = result["held_out"][c]
        g = r["aposteriori_gain_frozen300_fullbudget"] or {}
        print("%-8s %-22s %9.3f %9.3f %11.2f %9s %9s" % (
            c, "held out vs training", r["ood_fraction_cells"], r["ood_fraction_volume"],
            r["median_distance_over_threshold"],
            "%.3f" % g["whole"] if g else "n/a", "%.3f" % g["reatt"] if g else "n/a"))
        if "whole_domain" in r:
            w = r["whole_domain"]
            print("%-8s %-22s %9.3f %9.3f %11.2f" % (c, "  whole domain", w["ood_fraction_cells"],
                                                     w["ood_fraction_volume"],
                                                     w["median_distance_over_threshold"]))
    for c in TRAIN_CASES:
        r = result["leave_one_case_out"][c]
        g = r["aposteriori_gain_frozen300_fullbudget"] or {}
        print("%-8s %-22s %9.3f %9.3f %11.2f %9s %9s" % (
            c, "LOCO vs other train", r["ood_fraction_cells"], r["ood_fraction_volume"],
            r["median_distance_over_threshold"],
            "%.3f" % g["whole"] if g else "n/a", "%.3f" % g["reatt"] if g else "n/a"))
    print()
    print("region-restricted OOD fraction (cells):")
    rows = [(c, "held out", result["held_out"][c]) for c in held] + \
           [(c, "LOCO", result["leave_one_case_out"][c]) for c in TRAIN_CASES]
    keys = sorted({k for _, _, r in rows for k in r["regions"]})
    print("%-8s %-9s " % ("case", "kind") + " ".join("%14s" % k for k in keys))
    for c, kind, r in rows:
        print("%-8s %-9s " % (c, kind) + " ".join(
            "%14.3f" % r["regions"][k]["ood_fraction_cells"] if k in r["regions"] else "%14s" % "-"
            for k in keys))
    print()
    print(result["ood_vs_gain_correlation"])
    print("wrote %s" % dst)


if __name__ == "__main__":
    main()
