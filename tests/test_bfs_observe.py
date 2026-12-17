"""Tests for the backward-facing-step observation operator.

Runs on `cases/bfs/BFS` at its baseline time when that case exists, otherwise on
the Re_H 38 312 verification solution `cases/verification/bfs_l3` at 6000 (a
pipeline check whose numbers are not quoted). Override with BFS_TEST_CASE and
BFS_TEST_TIME.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from fiml import bfs
from fiml.io import read_cell_centres, read_field, patch_face_geometry, read_patch_field_value, latest_time

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
_REAL = FIML_ROOT / "cases" / "bfs" / "BFS"
_L3 = FIML_ROOT / "cases" / "verification" / "bfs_l3"
CASE = Path(os.environ.get("BFS_TEST_CASE", str(_REAL if (_REAL / "case.json").exists() else _L3)))
if not (CASE / "constant" / "polyMesh").exists():
    pytest.skip("backward-facing-step case not built (see data/README.md)", allow_module_level=True)
TIME = os.environ.get("BFS_TEST_TIME") or ("6000" if CASE == _L3 else latest_time(CASE))
REF = CASE / "reference" if (CASE / "reference" / "profiles.exp.dat").exists() else bfs.tmr_validation_dir()


@pytest.fixture(scope="module")
def built():
    return bfs.build_bfs_observation(CASE, TIME, reference_dir=REF)


def test_profile_and_cf_loaders():
    zones = bfs.load_exp_profiles(REF / "profiles.exp.dat")
    assert [z["x"] for z in zones] == [-4.0, 1.0, 4.0, 6.0, 10.0]
    assert [z["y"].size for z in zones] == [17, 28, 28, 28, 28]
    for z in zones[1:]:
        assert np.sum(z["y"] <= 1.5) == 17
        assert z["y"].min() == pytest.approx(0.10) and z["y"].max() == pytest.approx(8.20)
    x, cf, err = bfs.load_exp_cf(REF / "cf.exp.dat")
    assert x.size == 20
    used = (x > 0) & (x < 21.0)
    assert used.sum() == 13
    assert np.max(np.abs(cf[used])) == pytest.approx(2.02e-3)
    assert (x < 0).sum() == 3 and (x >= 21.0).sum() == 4


def test_operator_shape_blocks_sigma(built):
    d, sigma, op = built
    assert op.n_obs == 237 and d.shape == sigma.shape == (237,)
    b = op.blocks()
    assert (b["u"].stop - b["u"].start, b["v"].stop - b["v"].start, b["cf"].stop - b["cf"].start) == (112, 112, 13)
    assert np.all(sigma[b["u"]] == 0.02) and np.all(sigma[b["v"]] == 0.02)
    assert sigma[b["cf"]] == pytest.approx(np.full(13, 0.15 * 2.02e-3), rel=1e-12)
    assert op.tau_sign == -1.0
    assert list(op.stations) == [1.0, 4.0, 6.0, 10.0]
    assert np.all(np.isfinite(d))
    # every profile point is a convex combination of four cells
    assert np.all(op.P_w >= -1e-15) and np.allclose(op.P_w.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    assert np.all(op.Cf_w >= -1e-15) and np.allclose(op.Cf_w.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    # round trip through the JSON-able form
    op2 = type(op).from_dict(op.to_dict())
    np.testing.assert_array_equal(op2.P_idx, op.P_idx)
    np.testing.assert_array_equal(op2.P_w, op.P_w)
    np.testing.assert_array_equal(op2.target(), d)


def test_interpolation_exact_on_linear_fields(built):
    _d, _s, op = built
    C = read_cell_centres(CASE)
    a, bx, cy = 0.3, -0.07, 0.11
    U = np.zeros((C.shape[0], 3))
    U[:, 0] = a + bx * C[:, 0] + cy * C[:, 1]
    U[:, 1] = -0.2 + 0.05 * C[:, 0] - 0.09 * C[:, 1]
    fc, _ = patch_face_geometry(CASE, op.wall_patch)
    tau_fo = 1.7e-3 - 4.0e-5 * fc[:, 0]
    g = op.extract_from_field(U, tau_fo)
    b = op.blocks()
    exact_u = (a + bx * op.prof_station + cy * op.prof_y) / op.u_ref
    exact_v = (-0.2 + 0.05 * op.prof_station - 0.09 * op.prof_y) / op.u_ref
    exact_cf = op.tau_sign * (1.7e-3 - 4.0e-5 * op.cf_x) / (0.5 * op.u_ref ** 2)
    assert np.max(np.abs(g[b["u"]] - exact_u)) < 1e-12
    assert np.max(np.abs(g[b["v"]] - exact_v)) < 1e-12
    assert np.max(np.abs(g[b["cf"]] - exact_cf)) < 1e-12


def test_column_bilinear_against_delaunay(built):
    _d, _s, op = built
    C = read_cell_centres(CASE)
    U = read_field(CASE / TIME / "U", n_cells=C.shape[0]).values
    rep = bfs.delaunay_check(op, C, U)
    print("\nDelaunay check:", {k: rep[k] for k in ("max_abs_diff", "rms_diff", "tolerance",
                                                   "n_above_tolerance", "finite")})
    print("worst points:", rep["worst"])
    assert rep["finite"]
    assert rep["max_abs_diff"] <= rep["tolerance"], rep["above_tolerance"]


def _write_profiles(path, zones):
    lines = ['variables="ID","y","u","v","uu","vv","uv","uuu","uvv","vuu","vvv"']
    for x, y, u, v in zones:
        lines.append('zone,t="exp, x/H=%s"' % repr(float(x)))
        for k, (yy, uu, vv) in enumerate(zip(y, u, v)):
            lines.append("%d %s %s %s 0 0 0 0 0 0 0" % (k, repr(float(yy)), repr(float(uu)), repr(float(vv))))
    Path(path).write_text("\n".join(lines) + "\n")


def test_target_equals_extract_on_fabricated_reference(built, tmp_path):
    """A reference fabricated from the interpolated baseline itself must give
    d == g bit for bit: target() and extract() share one code path."""
    _d, _s, op = built
    g = op.extract(CASE, TIME)
    b = op.blocks()
    zones = []
    for s in op.stations:
        m = op.prof_station == s
        zones.append((s, op.prof_y[m], g[b["u"]][m], g[b["v"]][m]))
    ref = tmp_path / "ref"
    ref.mkdir()
    _write_profiles(ref / "profiles.exp.dat", zones)
    x, cf, err = bfs.load_exp_cf(REF / "cf.exp.dat")
    used = np.where((x > 0) & (x < op.cf_x_max))[0]
    cf = cf.copy()
    cf[used] = g[b["cf"]]
    (ref / "cf.exp.dat").write_text("\n".join("%s %s %s" % (repr(float(a)), repr(float(c)), repr(float(e)))
                                              for a, c, e in zip(x, cf, err)) + "\n")
    d2, _s2, op2 = bfs.build_bfs_observation(CASE, TIME, reference_dir=ref)
    g2 = op2.extract(CASE, TIME)
    np.testing.assert_array_equal(d2, g2)
    np.testing.assert_array_equal(g2, g)


def _fake_case(tmp_path, negate):
    fake = tmp_path / ("neg" if negate else "pos")
    (fake / TIME).mkdir(parents=True)
    (fake / "constant").symlink_to(CASE / "constant")
    (fake / ".fiml_cache").mkdir()
    shutil.copy(CASE / ".fiml_cache" / "cellCentres.npy", fake / ".fiml_cache" / "cellCentres.npy")
    (fake / TIME / "U").symlink_to(CASE / TIME / "U")
    tau = np.asarray(read_patch_field_value(CASE / TIME / "wallShearStress", bfs.WALL_PATCH))
    if negate:
        tau = -tau
    body = "\n".join("(%s %s %s)" % tuple(repr(float(v)) for v in row) for row in tau)
    (fake / TIME / "wallShearStress").write_text(
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class volVectorField;\n"
        "    object wallShearStress;\n}\n\ndimensions [0 2 -2 0 0 0 0];\n\n"
        "internalField uniform (0 0 0);\n\nboundaryField\n{\n    %s\n    {\n"
        "        type calculated;\n        value nonuniform List<vector>\n%d\n(\n%s\n)\n;\n    }\n}\n"
        % (bfs.WALL_PATCH, tau.shape[0], body))
    return fake


def test_wall_shear_sign_assertion(built, tmp_path):
    _d, _s, op = built
    assert op.tau_sign == -1.0
    pos = _fake_case(tmp_path, negate=False)
    _d2, _s2, op2 = bfs.build_bfs_observation(pos, TIME, reference_dir=REF, u_ref=op.u_ref)
    assert op2.tau_sign == -1.0
    neg = _fake_case(tmp_path, negate=True)
    with pytest.raises(RuntimeError, match="sign"):
        bfs.build_bfs_observation(neg, TIME, reference_dir=REF, u_ref=op.u_ref)
