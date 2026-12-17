"""Tests for fiml.metrics against the real PH-a10 baseline (time 6000) and a
synthetic sign-change case for the zero-crossing interpolation itself."""
from pathlib import Path

import numpy as np
import pytest

from fiml.metrics import (
    E_U, E_uv, separation_point, reattachment_length, bubble_area,
    bulk_velocity_at_crest, crest_reynolds_number, cf_profile, cp_profile,
    gain_fraction, find_sign_changes,
)

FIML_ROOT = Path(__file__).resolve().parents[1]
CASE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"


# --------------------------------------------------------------------------- #
# Synthetic sign-crossing test: exact by construction
# --------------------------------------------------------------------------- #

def test_find_sign_changes_exact_linear_crossing():
    # f(x) = 2x - 3 has an exact zero at x = 1.5
    x = np.array([0.0, 1.0, 2.0, 3.0])
    f = 2.0 * x - 3.0
    crossings = find_sign_changes(x, f)
    assert len(crossings) == 1
    idx, xc, direction = crossings[0]
    assert idx == 1
    assert direction == "up"
    assert xc == pytest.approx(1.5, abs=1e-12)


def test_find_sign_changes_multiple_and_direction():
    x = np.linspace(0, 4, 5)  # 0,1,2,3,4
    f = np.array([1.0, -1.0, -2.0, 1.0, 2.0])
    crossings = find_sign_changes(x, f)
    # down at (0,1): 1 -> -1, crosses at x=0.5
    # up at (2,3): -2 -> 1, crosses at x = 2 + 2/3
    assert len(crossings) == 2
    assert crossings[0][2] == "down"
    assert crossings[0][1] == pytest.approx(0.5, abs=1e-12)
    assert crossings[1][2] == "up"
    assert crossings[1][1] == pytest.approx(2.0 + 2.0 / 3.0, abs=1e-12)


def test_find_sign_changes_none_when_no_change():
    x = np.linspace(0, 4, 5)
    f = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert find_sign_changes(x, f) == []


# --------------------------------------------------------------------------- #
# Real-case metrics
# --------------------------------------------------------------------------- #

def test_E_U_baseline_reasonable():
    e = E_U(CASE)
    assert np.isfinite(e)
    # SA baseline vs DNS on periodic hills: an O(0.1) normalized error is
    # the expected ballpark, not machine-perfect agreement
    assert 0.0 < e < 1.0


def test_E_uv_baseline_reasonable():
    e = E_uv(CASE)
    assert np.isfinite(e)
    assert 0.0 < e < 3.0


def test_crest_reynolds_number_matches_nominal_5600():
    re = crest_reynolds_number(CASE)
    # the case is driven at Ubar = 0.020188 over the full 3.036h channel
    # height, not the open gap above the crest, so the crest-measured Re
    # need not equal the nominal 5600 exactly; verify it is close, as a
    # sanity check on the case setup
    assert re == pytest.approx(5600, rel=0.02)


def test_bulk_velocity_at_crest_positive():
    u = bulk_velocity_at_crest(CASE)
    assert u > 0


def test_separation_and_reattachment_ordering_and_range():
    sep = separation_point(CASE)
    xr = reattachment_length(CASE)
    assert xr > sep  # reattachment strictly downstream of separation
    assert 0.0 <= sep <= 9.0
    assert sep <= xr <= 2 * 9.0  # reattachment may wrap past one Lx


def test_bubble_area_positive_and_bounded():
    area = bubble_area(CASE)
    # must be less than the full 9 x 3.036 cross-sectional footprint
    assert 0.0 < area < 9.0 * 3.036


def test_cf_profile_shape_and_sign_matches_crossings():
    x, cf = cf_profile(CASE)
    assert x.shape == cf.shape
    assert np.all(np.diff(x) > 0)
    # Cf should be negative somewhere (the separated region) and positive
    # somewhere (the attached region)
    assert cf.min() < 0 < cf.max()


def test_cp_profile_shape():
    x, cp = cp_profile(CASE)
    assert x.shape == cp.shape
    assert np.all(np.isfinite(cp))


def test_gain_fraction_basic():
    assert gain_fraction(1.0, 0.5, 0.0) == pytest.approx(0.5)
    assert gain_fraction(1.0, 0.0, 0.0) == pytest.approx(1.0)
    assert gain_fraction(1.0, 1.0, 0.0) == pytest.approx(0.0)
    assert np.isnan(gain_fraction(1.0, 0.5, 1.0))
