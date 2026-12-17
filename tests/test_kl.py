"""Tests for fiml.kl."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from fiml.io import read_cell_centres
from fiml.features import wall_distance
from fiml.config import load_case_json
from fiml.kl import build_basis, build_basis_full, sample, save_basis, load_basis

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
CASE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"

SIGMA = 0.5
ELL_X = 0.5
ELL_Y = 0.25
N_KL = 80
N_LANDMARKS = 3000

# The stored campaign basis is built at 80 modes but every inversion loads it
# truncated to 40 (experiments/campaign/run_inversion.py, N_KL). The tests
# above characterise the 80-mode basis, which nothing runs on; these
# characterise the one that produced every posterior in the project.
N_KL_INVERSION = 40
INVERSION_BASIS = "PH-a10_inversion"


@pytest.fixture(scope="module")
def centres():
    return read_cell_centres(CASE)


@pytest.fixture(scope="module")
def cfg():
    return load_case_json(CASE)


@pytest.fixture(scope="module")
def basis(centres, cfg):
    return build_basis_full(
        centres, SIGMA, ELL_X, ELL_Y, N_KL,
        periodic_Lx=cfg.Lx, n_landmarks=N_LANDMARKS, seed=0,
    )


# --------------------------------------------------------------------------- #
# (a) trace capture fraction
# --------------------------------------------------------------------------- #

def test_trace_capture_fraction(basis):
    frac = basis.trace_capture_fraction
    print(f"\nKL trace capture fraction at n_kl={N_KL}: {frac:.4f}")
    assert frac >= 0.85, f"trace capture fraction {frac:.4f} < 0.85"
    # eigenvalues must be positive and descending (allow tiny numerical dips)
    assert np.all(basis.lam >= -1e-8 * SIGMA ** 2)
    assert np.all(np.diff(basis.lam) <= 1e-10 * SIGMA ** 2)


# --------------------------------------------------------------------------- #
# (b) per-cell sample std within 15% of sigma away from the walls
# --------------------------------------------------------------------------- #

def test_sample_std_away_from_walls(basis, centres, cfg):
    n_samples = 100
    rng = np.random.default_rng(42)
    n_cells = centres.shape[0]
    thetas = np.empty((n_samples, n_cells))
    for s in range(n_samples):
        xi = rng.standard_normal(basis.n_kl)
        thetas[s] = sample(basis.Phi, basis.lam, xi)

    y_wall = wall_distance(CASE)
    away = y_wall > 0.4 * cfg.h  # away from both bottomWall and topWall

    std_per_cell = thetas.std(axis=0, ddof=1)
    med_std_away = np.median(std_per_cell[away])
    rel_err = abs(med_std_away - SIGMA) / SIGMA
    print(f"\nmedian per-cell std away from walls: {med_std_away:.4f} "
          f"(sigma={SIGMA}, rel. err {rel_err:.3f}, n_away={away.sum()}/{n_cells})")
    assert rel_err < 0.15, f"median std {med_std_away:.4f} not within 15% of sigma={SIGMA}"


# --------------------------------------------------------------------------- #
# (c) determinism under a fixed seed
# --------------------------------------------------------------------------- #

def test_determinism(centres, cfg):
    b1 = build_basis_full(centres, SIGMA, ELL_X, ELL_Y, N_KL,
                           periodic_Lx=cfg.Lx, n_landmarks=N_LANDMARKS, seed=7)
    b2 = build_basis_full(centres, SIGMA, ELL_X, ELL_Y, N_KL,
                           periodic_Lx=cfg.Lx, n_landmarks=N_LANDMARKS, seed=7)
    assert np.array_equal(b1.landmark_idx, b2.landmark_idx)
    np.testing.assert_allclose(b1.Phi, b2.Phi, rtol=0, atol=0)
    np.testing.assert_allclose(b1.lam, b2.lam, rtol=0, atol=0)

    b3 = build_basis_full(centres, SIGMA, ELL_X, ELL_Y, N_KL,
                           periodic_Lx=cfg.Lx, n_landmarks=N_LANDMARKS, seed=8)
    assert not np.array_equal(b1.landmark_idx, b3.landmark_idx)


# --------------------------------------------------------------------------- #
# (d) periodic consistency to 1e-6
# --------------------------------------------------------------------------- #

def test_periodic_consistency(basis, cfg):
    Lx = cfg.Lx
    y_probe = np.array([0.05, 0.3, 0.8, 1.5, 2.5, 2.9])
    x_probe = np.array([0.001, 1.234, 4.5, 0.02, 3.14, 8.999])

    phi_x = basis.evaluate_at(x_probe, y_probe)
    phi_x_plus_Lx = basis.evaluate_at(x_probe + Lx, y_probe)

    max_diff = np.max(np.abs(phi_x - phi_x_plus_Lx))
    print(f"\nmax |Phi(x,y) - Phi(x+Lx,y)| over probe points: {max_diff:.3e}")
    assert max_diff < 1e-6

    # also check a couple of points exactly at the seam
    phi_0 = basis.evaluate_at(np.array([0.0]), np.array([1.0]))
    phi_Lx = basis.evaluate_at(np.array([Lx]), np.array([1.0]))
    np.testing.assert_allclose(phi_0, phi_Lx, atol=1e-9)


# --------------------------------------------------------------------------- #
# save / load round trip
# --------------------------------------------------------------------------- #

def test_save_load_roundtrip(basis):
    save_basis("test_roundtrip", basis)
    loaded = load_basis("test_roundtrip")
    np.testing.assert_allclose(loaded.Phi, basis.Phi)
    np.testing.assert_allclose(loaded.lam, basis.lam)
    assert loaded.n_kl == basis.n_kl
    assert loaded.periodic_Lx == basis.periodic_Lx


# --------------------------------------------------------------------------- #
# sample() shape / determinism
# --------------------------------------------------------------------------- #

def test_sample_shapes(basis):
    xi = np.zeros(basis.n_kl)
    theta0 = sample(basis.Phi, basis.lam, xi)
    assert theta0.shape == (basis.n_cells,)
    np.testing.assert_allclose(theta0, 0.0)

    xi2 = np.random.default_rng(0).standard_normal((basis.n_kl, 5))
    theta_multi = sample(basis.Phi, basis.lam, xi2)
    assert theta_multi.shape == (basis.n_cells, 5)


# --------------------------------------------------------------------------- #
# the 40-mode truncation the inversions run on
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def basis40():
    try:
        b = load_basis(INVERSION_BASIS, N_KL_INVERSION)
    except FileNotFoundError:
        pytest.skip("stored campaign basis %s not present" % INVERSION_BASIS)
    if b.sigma != SIGMA:
        pytest.skip("stored basis was built at sigma %s, not %s" % (b.sigma, SIGMA))
    return b


def test_inversion_truncation_is_a_nested_slice(basis40):
    """`load_basis(name, n_kl)` must be exactly the leading block of the stored
    basis, not a rebuild: the ablation variants rely on that to separate the
    effect of truncation from landmark resampling."""
    full = load_basis(INVERSION_BASIS)
    assert basis40.n_kl == N_KL_INVERSION
    assert full.n_kl == N_KL
    np.testing.assert_allclose(basis40.Phi, full.Phi[:, :N_KL_INVERSION], rtol=0, atol=0)
    np.testing.assert_allclose(basis40.lam, full.lam[:N_KL_INVERSION], rtol=0, atol=0)
    assert basis40.trace_capture_fraction < full.trace_capture_fraction


def test_inversion_truncation_trace_capture(basis40):
    """0.669 at 40 modes against 0.891 at 80. The 0.85 floor the 80-mode test
    asserts is not met by the basis the campaign actually inverted on, so it is
    recorded here rather than being asserted away."""
    frac = basis40.trace_capture_fraction
    print("\nKL trace capture at n_kl=%d: %.4f" % (N_KL_INVERSION, frac))
    assert 0.60 < frac < 0.72


def test_inversion_truncation_sample_std(basis40, centres, cfg):
    """Per-cell prior standard deviation of the truncated prior, recorded.

    The design note describes the prior as "sigma 0.5 gives beta in [0.6, 1.65] at one
    sigma", which is the untruncated kernel. Dropping 40 of 80 modes removes the
    short-scale content, so the measured per-cell width is NOT sigma everywhere:
    over all cells the median is about 0.38 and the mean about 0.40, while away
    from the walls, where the retained long-scale modes live, it is about 0.48,
    within 5 percent of sigma. The near-wall cells carry the loss. Both numbers
    are asserted so a future change to the truncation cannot move them silently.
    """
    n_samples = 200
    rng = np.random.default_rng(42)
    n_cells = centres.shape[0]
    thetas = np.empty((n_samples, n_cells))
    for s in range(n_samples):
        thetas[s] = sample(basis40.Phi, basis40.lam, rng.standard_normal(basis40.n_kl))
    std_per_cell = thetas.std(axis=0, ddof=1)

    y_wall = wall_distance(CASE)
    away = y_wall > 0.4 * cfg.h
    med_all = float(np.median(std_per_cell))
    mean_all = float(std_per_cell.mean())
    med_away = float(np.median(std_per_cell[away]))
    print("\nper-cell prior std at n_kl=%d: median(all) %.4f, mean(all) %.4f, "
          "median(away from walls) %.4f, sigma %.2f"
          % (N_KL_INVERSION, med_all, mean_all, med_away, SIGMA))
    print("one-sigma beta band away from the walls: [%.3f, %.3f]"
          % (np.exp(-med_away), np.exp(med_away)))

    assert 0.34 < med_all < 0.43, med_all
    assert 0.36 < mean_all < 0.45, mean_all
    assert abs(med_away - SIGMA) / SIGMA < 0.10, med_away
    # the truncation really does cost width, so the whole-field median is
    # materially below sigma and the quoted band is a near-wall overstatement
    assert med_all < 0.9 * SIGMA
