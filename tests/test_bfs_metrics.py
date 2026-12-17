"""Tests for the backward-facing-step metrics and the geometry-aware fiml.metrics
paths, plus fiml.config's step keys."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from fiml import bfs, metrics
from fiml.config import load_case_json, resolve_case_dir
from fiml.io import read_cell_centres, read_field

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
L3 = FIML_ROOT / "cases" / "verification" / "bfs_l3"
L3_TIME = "6000"
L3_JSON = FIML_ROOT / "results" / "verification_bfs_l3.json"


@pytest.fixture(scope="module")
def l3_json():
    p = L3_JSON if L3_JSON.exists() else Path(__file__).resolve().parents[1] / "results" / "verification_bfs_l3.json"
    return json.loads(p.read_text())


@pytest.fixture(scope="module")
def built():
    return bfs.build_bfs_observation(L3, L3_TIME, reference_dir=bfs.tmr_validation_dir())


def test_bfs_reattachment_reproduces_verification(l3_json):
    r = bfs.bfs_reattachment(L3, L3_TIME)
    assert abs(r["x_r_wall_shear"] - l3_json["xr_wall_shear"]) <= 1e-9
    assert abs(r["x_r_velocity"] - l3_json["xr_near_wall_velocity"]) <= 1e-9
    assert r["wall_shear_sign"] == l3_json["wall_shear_sign_applied"] == -1.0
    assert r["indicators_agree_1pct"]
    assert r["n_regions"] == 1
    assert r["inside_experimental_band"] is False     # 6.009 against 6.16 to 6.36
    print("\nbfs_l3 x_r/H", r["x_r_wall_shear"], r["x_r_velocity"], "regions", r["regions_velocity"])


def test_profile_error_is_unwhitened_norm_ratio(built):
    d, _s, op = built
    g = op.extract(L3, L3_TIME)
    b = op.blocks()
    num = np.linalg.norm(np.concatenate([g[b["u"]] - d[b["u"]], g[b["v"]] - d[b["v"]]]))
    den = np.linalg.norm(np.concatenate([d[b["u"]], d[b["v"]]]))
    assert bfs.profile_error(g, d, op) == pytest.approx(num / den, rel=1e-13)
    assert bfs.profile_error(d, d, op) == 0.0


def test_point_counts_low_and_strict(built):
    d, _s, op = built
    lm = bfs.low_mask(op)
    assert lm.sum() == 68
    for s, m in op.station_masks().items():
        assert (lm & m).sum() == 17
    strict = bfs.strict_reversed_mask(d, op)
    assert strict.sum() == 12
    assert (strict & (op.prof_station == 1.0)).sum() == 8
    assert (strict & (op.prof_station == 4.0)).sum() == 4


def test_cf_error_definition(built):
    d, _s, op = built
    g = d.copy()
    b = op.blocks()["cf"]
    g[b] = d[b] + 1e-4
    assert bfs.cf_error(g, d, op) == pytest.approx(1e-4 / 2.02e-3, rel=1e-10)


def test_distance_to_ceiling_and_gain_rule():
    rng = np.random.default_rng(0)
    U = rng.standard_normal((50, 3))
    V = rng.uniform(0.5, 1.5, 50)
    assert bfs.distance_to_ceiling(U, U, V) == 0.0
    assert bfs.distance_to_ceiling(2 * U, U, V) == pytest.approx(1.0)
    g = bfs.gain_with_headroom(0.30, 0.20, 0.10, resolution=0.027)
    assert g["meaningful"] and g["gain"] == pytest.approx(0.5)
    g = bfs.gain_with_headroom(0.30, 0.29, 0.29, resolution=0.027)
    assert not g["meaningful"] and g["label"].startswith("not meaningful")


def test_noise_floor_and_resolution(built):
    d, _s, op = built
    nf = bfs.noise_floor(d, op)
    print("\nnoise floor", nf)
    assert 0.01 < nf["E_prof_mean"] < 0.05
    assert nf["E_prof_low_mean"] > nf["E_prof_mean"]
    res = bfs.cf_resolution(bfs.tmr_validation_dir())
    print("E_Cf resolution", res)
    assert 0.02 < res < 0.08


def _bfs_case_dir(tmp_path, u_ref=None):
    fake = tmp_path / "BFS"
    fake.mkdir()
    (fake / "constant").symlink_to(L3 / "constant")
    (fake / L3_TIME).symlink_to(L3 / L3_TIME)
    (fake / ".fiml_cache").mkdir()
    shutil.copy(L3 / ".fiml_cache" / "cellCentres.npy", fake / ".fiml_cache" / "cellCentres.npy")
    cfg = dict(geometry="bfs", nu=2.7777777778e-05, h=1.0, Lx=180.0, Ly=9.0,
               lower_wall_patch="downstreamWall", periodic_x=False, u_ref=u_ref,
               reference_kind="profiles", window=bfs.DEFAULT_WINDOW,
               end_time=None, chained_end_time=None, baseline_time=L3_TIME, source="test")
    (fake / "case.json").write_text(json.dumps(cfg))
    return fake


def test_geometry_aware_metrics_on_step(tmp_path, l3_json):
    fake = _bfs_case_dir(tmp_path, u_ref=1.25)
    cfg = load_case_json(fake)
    assert cfg.is_bfs and cfg.lower_wall_patch == "downstreamWall" and not cfg.periodic_x
    assert cfg.u_ref == 1.25 and cfg.window["x_max"] == 20.0 and cfg.end_time is None
    assert cfg.extra == {}
    pv = metrics.primary_bubble(fake, time=L3_TIME, source="velocity")
    pt = metrics.primary_bubble(fake, time=L3_TIME, source="wallShearStress")
    assert abs(pv["x_reatt"] - l3_json["xr_near_wall_velocity"]) <= 1e-9
    assert abs(pt["x_reatt"] - l3_json["xr_wall_shear"]) <= 1e-9
    assert pv["n_regions"] == 1
    assert metrics.check_wall_shear_sign(fake, time=L3_TIME) > 0.98
    uref = metrics.reference_velocity(fake, time=L3_TIME)
    assert uref == l3_json["inflow"]["U_ref_centre"]
    assert metrics.reference_velocity(fake, time=L3_TIME, use_fixed=True) == 1.25
    x, cf = metrics.cf_profile(fake, time=L3_TIME)
    assert np.all(np.diff(x) > 0) and cf.min() < 0 < cf.max()


def test_score_verification_uses_fiml_metrics():
    tools = FIML_ROOT / "scripts"
    sys.path.insert(0, str(tools))
    try:
        import score_verification as sv
    finally:
        sys.path.remove(str(tools))
    assert sv.primary_reattachment is metrics.primary_reattachment
    assert sv.crossings is metrics.wall_crossings
    assert sv.bfs_inflow is metrics.bfs_inflow


def test_window_mask_and_taper():
    C = read_cell_centres(L3)
    m = bfs.window_mask(C)
    assert m.sum() == 9406
    t = bfs.taper_weights(C)
    assert np.all(t[~m] == 0.0)
    assert np.all((t >= 0) & (t <= 1))
    interior = m & (C[:, 0] > -0.5) & (C[:, 0] < 19.5) & (C[:, 1] < 3.5)
    assert np.all(t[interior] == 1.0)
    print("\nwindow cells", int(m.sum()), "untapered interior", int(interior.sum()))


def test_resolve_case_dir():
    assert resolve_case_dir("PH-a10") == FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"
    assert resolve_case_dir("BFS") == FIML_ROOT / "cases" / "bfs" / "BFS"
    with pytest.raises(ValueError):
        resolve_case_dir("step")
