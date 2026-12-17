"""Hill regression guard for the backward-facing-step generalisation.

The BFS work generalises fiml.config, fiml.metrics, fiml.features, fiml.kl,
fiml.train and the campaign driver. None of that may change a single bit of
what the periodic-hill path computes. This file records hashes of every hill
quantity those modules produce, on the untouched code, and then compares the
refactored code against them.

    # 1. once, on the UNTOUCHED code (PYTHONPATH at the live src):
    python tests/test_hill_regression.py --record --out tests/data/hill_regression.json
    # 2. after the refactor:
    pytest tests/test_hill_regression.py

Arrays are compared by sha256 of their raw float64 / bool / int bytes, so the
test is bit-identical, not approximate. Scalars are compared by repr.

The campaign driver is located through FIML_DRIVER (default
FIML_ROOT/experiments/campaign/run_inversion.py). A driver that exposes
`hill_observation` and `basis_name` (the refactored one) is called through
them; the untouched driver is replicated step by step from its own functions.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
CASE_NAME = "PH-a10"
CASE = FIML_ROOT / "cases" / "periodic_hills" / CASE_NAME
TIME = "4782"
DATA = Path(__file__).resolve().parent / "data" / "hill_regression.json"
OLD_CASECONFIG_FIELDS = ["name", "path", "nu", "Ubar", "h", "Lx", "Ly", "model",
                         "alpha", "source", "field_name_map", "extra"]


def _h(a) -> dict:
    a = np.ascontiguousarray(np.asarray(a))
    return {"sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "shape": list(a.shape), "dtype": str(a.dtype)}


def _s(x) -> str:
    return repr(x)


def _load_driver():
    path = Path(os.environ.get("FIML_DRIVER",
                               str(FIML_ROOT / "experiments" / "campaign" / "run_inversion.py")))
    spec = importlib.util.spec_from_file_location("fiml_regression_driver", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def collect() -> dict:
    from fiml import metrics, observe, kl, features, config
    from fiml.io import read_cell_centres, read_field
    out: dict = {}

    # ---- config ----------------------------------------------------------------
    cfg = config.load_case_json(CASE)
    d = asdict(cfg)
    # the absolute path depends on where the tree lives (live or staging), not on
    # the code, so it is recorded relative to FIML_ROOT
    d["path"] = os.path.relpath(d["path"], str(FIML_ROOT))
    out["config.load_case_json"] = _s({k: d[k] for k in OLD_CASECONFIG_FIELDS})

    # ---- metrics ---------------------------------------------------------------
    out["metrics.E_U"] = _s(metrics.E_U(CASE, time=TIME))
    out["metrics.bulk_velocity_at_crest"] = _s(metrics.bulk_velocity_at_crest(CASE, time=TIME))
    out["metrics.separation_point"] = _s(metrics.separation_point(CASE, time=TIME))
    out["metrics.reattachment_length"] = _s(metrics.reattachment_length(CASE, time=TIME))
    out["metrics.check_wall_shear_sign"] = _s(metrics.check_wall_shear_sign(CASE, time=TIME))
    out["metrics.bubble_area"] = _s(metrics.bubble_area(CASE, time=TIME))
    out["metrics.primary_bubble.velocity"] = _s(metrics.primary_bubble(CASE, time=TIME, source="velocity"))
    out["metrics.primary_bubble.wallShearStress"] = _s(
        metrics.primary_bubble(CASE, time=TIME, source="wallShearStress"))
    n = read_cell_centres(CASE).shape[0]
    udns = read_field(CASE / "reference" / "UDNS", n_cells=n).values
    out["metrics.primary_bubble_from_field.UDNS"] = _s(
        metrics.primary_bubble_from_field(CASE, udns, time=TIME))
    x, tau = metrics._bottom_wall_tau_x(CASE, TIME)
    out["metrics._bottom_wall_tau_x.x"] = _h(x)
    out["metrics._bottom_wall_tau_x.tau"] = _h(tau)
    xu, ux = metrics.near_wall_ux(CASE, patch="bottomWall", time=TIME)
    out["metrics.near_wall_ux.x"] = _h(xu)
    out["metrics.near_wall_ux.ux"] = _h(ux)
    xc, cf = metrics.cf_profile(CASE, time=TIME)
    out["metrics.cf_profile"] = _h(np.stack([xc, cf]))
    xp, cp = metrics.cp_profile(CASE, time=TIME)
    out["metrics.cp_profile"] = _h(np.stack([xp, cp]))
    xs = np.linspace(0.0, 9.0, 37)
    for name, sig in [("seam", np.cos(2 * np.pi * xs / 9.0) + 0.3),
                      ("split", np.sin(3 * xs) - 0.1),
                      ("none", np.ones_like(xs))]:
        out["metrics._reversed_intervals." + name] = _s(metrics._reversed_intervals(xs, sig, 9.0))

    # ---- observation operator (hill variants) ----------------------------------
    for variant in ["full", "profiles10", "profiles3"]:
        dd, sg, op = observe.build(CASE, variant=variant, time=TIME)
        out["observe.build.%s.d" % variant] = _h(dd)
        out["observe.build.%s.sigma" % variant] = _h(sg)
        out["observe.build.%s.cell_idx" % variant] = _h(op.cell_idx)

    # ---- campaign driver, dry (no lock, no members) ----------------------------
    drv, drv_path = _load_driver()
    if hasattr(drv, "hill_observation"):
        d0, sigma0, op0 = drv.hill_observation(CASE, cfg, TIME)
        bname = drv.basis_name(CASE_NAME, cfg)
    else:
        u_crest = drv.crest_velocity_from_reference(CASE)
        sval = drv.SIGMA_OBS_FRAC * u_crest
        op0 = observe.ObservationOperator(
            variant=drv.OBSERVE_VARIANT, case=str(CASE), cell_idx=np.arange(n),
            sigma_obs=sval, h=cfg.h, Lx=cfg.Lx, reference_time=TIME)
        d0 = op0.target(CASE / "reference")
        sigma0 = np.full(op0.n_obs, sval)
        bname = f"{CASE_NAME}_inversion"
    out["driver.d"] = _h(d0)
    out["driver.sigma"] = _h(sigma0)
    out["driver.cell_idx"] = _h(op0.cell_idx)
    out["driver.basis_name"] = bname
    g0 = op0.extract(CASE, time=TIME)
    out["driver.g_beta1"] = _h(g0)
    out["driver.misfit0"] = _s(float(np.sum(((d0 - g0) / sigma0) ** 2) / d0.shape[0]))

    # ---- KL basis load ---------------------------------------------------------
    b40 = kl.load_basis(bname, 40)
    out["kl.load_basis.40.Phi"] = _h(b40.Phi)
    out["kl.load_basis.40.lam"] = _h(b40.lam)
    out["kl.load_basis.40.capture"] = _s(b40.trace_capture_fraction)
    out["kl.load_basis.40.meta"] = _s((b40.sigma, b40.ell_x, b40.ell_y, b40.n_kl, b40.periodic_Lx,
                                        b40.n_cells, b40.seed))
    out["kl.load_basis.40.landmark_idx"] = _h(b40.landmark_idx)
    b80 = kl.load_basis(bname)
    out["kl.load_basis.full.Phi"] = _h(b80.Phi)
    out["kl.load_basis.full.capture"] = _s(b80.trace_capture_fraction)

    # ---- features --------------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fs = features.compute_features(CASE, time=TIME)
    for k in features.FEATURE_NAMES:
        out["features.compute_features.%s" % k] = _h(fs.eta[k])
    out["features.compute_features.y"] = _h(fs.y)
    centres = read_cell_centres(CASE)
    masks = features.region_masks(centres, fs, fs.y, h=cfg.h)
    for k in sorted(masks):
        out["features.region_masks.%s" % k] = _h(masks[k])
    # KD-tree fallback computed fresh, in a scratch case so no live cache is written
    tmp = Path(tempfile.mkdtemp(prefix="hillreg_"))
    try:
        (tmp / "constant").symlink_to(CASE / "constant")
        (tmp / ".fiml_cache").mkdir()
        shutil.copy(CASE / ".fiml_cache" / "cellCentres.npy", tmp / ".fiml_cache" / "cellCentres.npy")
        y_kd = features.wall_distance(tmp)
        out["features.wall_distance.kdtree_fresh"] = _h(y_kd)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- train -----------------------------------------------------------------
    from fiml import train
    out["train.TRAIN_CASES"] = _s(list(train.TRAIN_CASES))
    out["train.HELD_OUT_CASES"] = _s(list(train.HELD_OUT_CASES))
    out["train.ALL_CASES"] = _s(list(train.ALL_CASES))
    cd = train.load_case_data(CASE_NAME)
    for k in train.FEATURE_NAMES:
        out["train.load_case_data.eta.%s" % k] = _h(cd.eta[k])
    for k in ("y", "U", "centres", "V", "beta_inv", "beta_logstd"):
        out["train.load_case_data.%s" % k] = _h(getattr(cd, k))
    for k in sorted(cd.masks):
        out["train.load_case_data.masks.%s" % k] = _h(cd.masks[k])
    out["train.load_case_data.frozen_time"] = cd.frozen_time
    pooled = train.pool_cases([cd], train.FEATURE_SETS["all7"])
    for k in ("X", "y", "w", "V"):
        out["train.pool_cases.%s" % k] = _h(pooled[k])
    out["_driver_path"] = str(drv_path)
    return out


def test_hill_regression_bit_identical():
    want = json.loads(DATA.read_text())
    got = collect()
    diffs = []
    for k, v in want.items():
        if k.startswith("_"):
            continue
        if k not in got:
            diffs.append("%s: missing" % k)
        elif got[k] != v:
            diffs.append("%s: recorded %s, now %s" % (k, v, got[k]))
    assert not diffs, "hill regression differs:\n" + "\n".join(diffs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--out", default=str(DATA))
    a = ap.parse_args()
    res = collect()
    if a.record:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
        print("recorded %d entries to %s" % (len(res), a.out))
    else:
        want = json.loads(Path(a.out).read_text())
        bad = [k for k in want if not k.startswith("_") and res.get(k) != want[k]]
        print("differences:", bad if bad else "none")
        raise SystemExit(1 if bad else 0)
