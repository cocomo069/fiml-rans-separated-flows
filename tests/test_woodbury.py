"""Woodbury-identity correctness: for a small
problem, the ensemble-space solve must agree with a dense
(B B^T + alpha I)^{-1} r computed directly, to 1e-10."""

from __future__ import annotations

import numpy as np

from fiml.eki import woodbury_solve


def test_woodbury_matches_dense_solve_vector_rhs():
    rng = np.random.default_rng(123)
    N_obs, Ne = 50, 8
    B = rng.standard_normal((N_obs, Ne))
    alpha = 0.37
    r = rng.standard_normal(N_obs)

    fast = woodbury_solve(B, alpha, r)

    dense_matrix = B @ B.T + alpha * np.eye(N_obs)
    dense = np.linalg.solve(dense_matrix, r)

    max_abs_diff = np.max(np.abs(fast - dense))
    rel_diff = max_abs_diff / np.max(np.abs(dense))
    print(f"\nWoodbury vs dense: max abs diff {max_abs_diff:.3e}, "
          f"max rel diff {rel_diff:.3e}")
    np.testing.assert_allclose(fast, dense, atol=1e-10, rtol=1e-8)


def test_woodbury_matches_dense_solve_matrix_rhs():
    rng = np.random.default_rng(321)
    N_obs, Ne, k = 40, 6, 5
    B = rng.standard_normal((N_obs, Ne)) * 0.5
    alpha = 1.7
    R = rng.standard_normal((N_obs, k))

    fast = woodbury_solve(B, alpha, R)
    dense = np.linalg.solve(B @ B.T + alpha * np.eye(N_obs), R)

    np.testing.assert_allclose(fast, dense, atol=1e-10, rtol=1e-8)


def test_woodbury_never_forms_N_obs_by_N_obs_matrix(monkeypatch):
    """Sanity check on the implementation itself: np.linalg.solve must only
    ever be called with an Ne x Ne (or smaller) matrix, never N_obs x N_obs."""
    import fiml.eki as eki_mod

    rng = np.random.default_rng(7)
    N_obs, Ne = 500, 12
    B = rng.standard_normal((N_obs, Ne))
    alpha = 0.9
    r = rng.standard_normal(N_obs)

    seen_shapes = []
    real_solve = np.linalg.solve

    def spy_solve(a, b):
        seen_shapes.append(np.asarray(a).shape)
        return real_solve(a, b)

    monkeypatch.setattr(eki_mod.np.linalg, "solve", spy_solve)
    eki_mod.woodbury_solve(B, alpha, r)

    assert seen_shapes, "np.linalg.solve was never called"
    for shape in seen_shapes:
        assert shape[0] <= Ne and shape[1] <= Ne, (
            f"woodbury_solve formed a {shape} matrix; must never exceed Ne x Ne = {Ne}x{Ne}"
        )
