"""Tests for fiml.features against the real PH-a10 baseline at time 4782."""
from pathlib import Path

import numpy as np
import pytest

from fiml.features import (
    compute_features, region_masks, wall_distance, validate_wall_distance,
    spalart_allmaras_terms, FEATURE_NAMES, CB1, CB2, KAPPA, CW1, CW2, CW3, CV1, SIGMA,
)
from fiml.io import read_cell_centres

FIML_ROOT = Path(__file__).resolve().parents[1]
CASE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"


def test_sa_constants():
    assert CW1 == pytest.approx(CB1 / KAPPA ** 2 + (1.0 + CB2) / SIGMA)
    assert CW2 == pytest.approx(0.3)
    assert CW3 == pytest.approx(2.0)
    assert CV1 == pytest.approx(7.1)


def test_wall_distance_matches_yplus_cross_check():
    stats = validate_wall_distance(CASE, time="4782")
    assert stats["max_rel_diff"] < 0.01
    assert stats["mean_rel_diff"] < 0.005


def test_wall_distance_positive_and_cached(tmp_path):
    y = wall_distance(CASE)
    assert np.all(y > 0)
    assert (CASE / ".fiml_cache" / "wallDistance.npy").exists()


@pytest.fixture(scope="module")
def features():
    return compute_features(CASE, time="4782")


def test_features_finite_and_bounded(features):
    for name in FEATURE_NAMES:
        v = features.eta[name]
        assert v.shape == (14751,)
        assert np.all(np.isfinite(v)), f"{name} has non-finite values"
        assert np.all(np.abs(v) <= 1.0 + 1e-9), f"{name} out of [-1, 1]"


def test_sa_terms_physical_bounds(features):
    sa = features.sa
    assert np.all(sa.fv1 >= 0.0) and np.all(sa.fv1 <= 1.0)
    assert np.all(sa.chi >= 0.0)  # nuTilda is non-negative in this solution
    assert np.all(sa.Stilda >= 0.0)
    assert np.all(sa.fw >= 0.0)
    assert np.all(sa.r <= 10.0 + 1e-9)
    # fw saturates near (1+Cw3^6)^(1/6) ~= 2.0 when r hits its cap of 10
    assert sa.fw.max() < 2.01


def test_eta4_is_production_over_production_plus_destruction(features):
    """eta4's construction guarantees it in [0, 1] since both q and q* are
    non-negative."""
    assert np.all(features.eta["eta4"] >= -1e-9)
    assert np.all(features.eta["eta4"] <= 1.0 + 1e-9)


def test_region_masks_partition_domain(features):
    centres = read_cell_centres(CASE)
    masks = region_masks(centres, features, features.y)
    total = sum(m.sum() for m in masks.values())
    assert total == centres.shape[0]
    # mutually exclusive
    stacked = np.vstack(list(masks.values()))
    assert np.all(stacked.sum(axis=0) == 1)
    # every category actually present on this case
    for name, m in masks.items():
        assert m.sum() > 0, f"region {name} is empty"


def test_recirculation_region_matches_negative_ux(features):
    centres = read_cell_centres(CASE)
    masks = region_masks(centres, features, features.y)
    Ux = features.U[:, 0]
    # attached_bl requires Ux > 0 by construction, so every recirculation
    # cell (Ux < 0, not attached_bl) should indeed have negative Ux
    assert np.all(Ux[masks["recirculation"]] < 0)


# --------------------------------------------------------------------------- #
# the production wall distance: the solver's own yWall, not the KD-tree
# --------------------------------------------------------------------------- #

def test_wall_distance_returns_yWall_when_one_exists(tmp_path):
    """`wall_distance(case, time=...)` must return OpenFOAM's own meshWave
    field when the case wrote one, and only fall back to the KD-tree estimate
    when it did not. Nothing tested that. The two differ by up to 0.66 percent
    in y, which is the difference between 3.1e-8 and 4.8e-2 agreement in the
    C++ against Python feature check, so the preference is load bearing.

    The test plants a yWall field whose values could not come from any geometry
    (a constant), so returning it is unambiguous evidence the file was read and
    the fallback was not taken. `field_dir` is the documented hook for reading
    fields from a run directory while the mesh comes from the case.
    """
    from fiml.io import read_field, write_field, latest_time

    n_cells = read_cell_centres(CASE).shape[0]
    planted = np.full(n_cells, 0.1234567)

    time = "70000001"                       # a time no run of this case has
    d = tmp_path / time
    d.mkdir(parents=True)
    template = read_field(CASE / "4782" / "nut", n_cells=n_cells)
    write_field(d / "yWall", "yWall", planted, template.boundary_text,
                (0, 1, 0, 0, 0, 0, 0), template.class_name, time)

    cache = CASE / ".fiml_cache" / ("wallDistance_yWall_%s_%s.npy" % (tmp_path.name, time))
    try:
        y = wall_distance(CASE, time=time, field_dir=tmp_path)
        np.testing.assert_allclose(y, planted, rtol=0, atol=0)

        kd = wall_distance(CASE)            # the fallback, for contrast
        assert not np.allclose(y, kd), "the planted field was not the one returned"
    finally:
        if cache.exists():
            cache.unlink()


def test_wall_distance_warns_and_falls_back_when_no_yWall_exists(tmp_path):
    """The other half of the same rule: a missing yWall must be loud, never a
    silent substitution."""
    empty = tmp_path / "1"
    empty.mkdir(parents=True)
    cache = CASE / ".fiml_cache" / ("wallDistance_yWall_%s_1.npy" % tmp_path.name)
    try:
        with pytest.warns(RuntimeWarning, match="KD-tree"):
            y = wall_distance(CASE, time="1", field_dir=tmp_path)
        np.testing.assert_allclose(y, wall_distance(CASE))
    finally:
        if cache.exists():
            cache.unlink()
