"""fiml.eki tests against synthetic forward maps, no CFD (exit
criterion: a random linear map (200 obs, 40 params) must reach the
whitened discrepancy level within 6 iterations; a nonlinear map exercises
the same machinery to show it does not depend on linearity."""

from __future__ import annotations

import numpy as np
import pytest

from fiml.eki import eki_run, TAU_DEFAULT


def test_linear_reaches_discrepancy_within_6_iterations(tmp_path):
    rng = np.random.default_rng(0)
    n_kl = 40
    N_obs = 200
    sigma_obs_val = 0.3

    G = rng.standard_normal((N_obs, n_kl)) / np.sqrt(n_kl)
    theta_true = rng.standard_normal(n_kl)
    noise = sigma_obs_val * rng.standard_normal(N_obs)
    d = G @ theta_true + noise
    sigma_obs = np.full(N_obs, sigma_obs_val)

    # Phi = I, lam = 1 -> theta == xi exactly, isolating the EKI update
    # machinery from the KL basis (tested separately in test_kl.py).
    Phi = np.eye(n_kl)
    lam = np.ones(n_kl)

    def forward_fn(betas, **kwargs):
        # forward_fn receives beta_j = exp(clip(theta_j)); recover theta_j
        # via log to get back the genuinely linear map G @ theta_j.
        # **kwargs absorbs eki_run's `iteration`/`resample_source`
        # (chained-restart bookkeeping): this synthetic map has no notion of
        # warm starts, so it just ignores them.
        return [G @ np.log(b) for b in betas]

    Ne = 64
    n_iter = 8
    result = eki_run(
        forward_fn, d, sigma_obs, Phi, lam, Ne=Ne, n_iter=n_iter, seed=1,
        outdir=tmp_path / "linear_inv", verbose=True,
    )

    print("misfit history:", result.misfit_history)
    print("stop reason:", result.stop_reason, "at iteration", result.n_iter_run)

    target = TAU_DEFAULT ** 2  # M_target = (tau*sqrt(N_obs))^2 / N_obs = tau^2
    assert result.misfit_history[-1] <= target * 1.05, (
        f"final misfit {result.misfit_history[-1]:.4f} did not reach the "
        f"discrepancy level {target:.4f}"
    )
    assert result.stop_reason == "discrepancy"
    assert result.n_iter_run < 6, (
        f"discrepancy reached only at iteration index {result.n_iter_run} "
        f"(the (n_iter_run+1)-th iteration), expected within the first 6"
    )

    # Recovered theta should correlate strongly with the truth in this
    # well-determined linear setting (N_obs=200 >> n_kl=40).
    corr = np.corrcoef(result.theta_mean, theta_true)[0, 1]
    print("correlation(theta_mean, theta_true):", corr)
    assert corr > 0.85


def test_nonlinear_forward_map_converges(tmp_path):
    """G(theta) = A tanh(B theta): demonstrates the EKI machinery is not
    restricted to linear forward maps."""
    rng = np.random.default_rng(2)
    n_kl = 30
    n_hidden = 60
    N_obs = 150
    sigma_obs_val = 0.05

    A = rng.standard_normal((N_obs, n_hidden)) / np.sqrt(n_hidden)
    Bmat = rng.standard_normal((n_hidden, n_kl)) / np.sqrt(n_kl)
    theta_true = rng.standard_normal(n_kl) * 0.7

    def g_of_theta(theta):
        return A @ np.tanh(Bmat @ theta)

    d = g_of_theta(theta_true) + sigma_obs_val * rng.standard_normal(N_obs)
    sigma_obs = np.full(N_obs, sigma_obs_val)

    Phi = np.eye(n_kl)
    lam = np.ones(n_kl)

    def forward_fn(betas, **kwargs):
        return [g_of_theta(np.log(b)) for b in betas]

    Ne = 40
    n_iter = 15
    # Baseline (prior mean, theta = 0) misfit for comparison.
    r0 = (d - g_of_theta(np.zeros(n_kl))) / sigma_obs_val
    misfit0 = float(np.sum(r0 ** 2) / N_obs)

    result = eki_run(
        forward_fn, d, sigma_obs, Phi, lam, Ne=Ne, n_iter=n_iter, seed=3,
        outdir=tmp_path / "nonlinear_inv", verbose=True,
    )

    print("nonlinear misfit history:", result.misfit_history)
    print("prior-mean misfit:", misfit0)

    assert result.misfit_history[-1] < 0.3 * misfit0, (
        "nonlinear EKI did not substantially reduce the misfit relative to "
        f"the prior mean ({result.misfit_history[-1]:.4f} vs {misfit0:.4f})"
    )

    g_recovered = g_of_theta(result.theta_mean)
    rel_pred_err = np.linalg.norm(g_recovered - g_of_theta(theta_true)) / np.linalg.norm(g_of_theta(theta_true))
    print("relative prediction error at recovered theta:", rel_pred_err)
    assert rel_pred_err < 0.5


def test_chained_restart_resample_source_threading(tmp_path):
    """When a member fails, the NEXT call's forward_fn must be told to
    warm-start it from the surviving member it was resampled toward, not
    from itself (which is stale) and not from a default identity mapping.

    This is a regression test for `eki.eki_run`'s bookkeeping only -- no
    CFD -- using a synthetic forward_fn that (a) deterministically fails
    one fixed member on the very first call and (b) records the
    `iteration`/`resample_source` it was given on every call, so the
    exact mapping eki_run threads through can be checked directly."""
    rng = np.random.default_rng(11)
    n_kl = 15
    N_obs = 60
    sigma_obs_val = 0.2
    G = rng.standard_normal((N_obs, n_kl)) / np.sqrt(n_kl)
    theta_true = rng.standard_normal(n_kl)
    d = G @ theta_true + sigma_obs_val * rng.standard_normal(N_obs)
    sigma_obs = np.full(N_obs, sigma_obs_val)
    Phi = np.eye(n_kl)
    lam = np.ones(n_kl)

    Ne = 12
    FAIL_MEMBER = 4
    calls = []

    def forward_fn(betas, iteration=None, resample_source=None):
        calls.append({
            "iteration": iteration,
            "resample_source": None if resample_source is None else np.array(resample_source),
        })
        out = [G @ np.log(b) for b in betas]
        # Fail one fixed member, but only on the very first call: it must
        # be resampled once and then behave normally afterward, exactly
        # like a transient OpenFOAM hiccup rather than a permanently dead
        # member.
        if iteration == 0:
            out[FAIL_MEMBER] = None
        return out

    result = eki_run(
        forward_fn, d, sigma_obs, Phi, lam, Ne=Ne, n_iter=4, seed=21,
        outdir=tmp_path / "chained_resample", verbose=False,
    )
    assert result.n_iter_run >= 1, "test needs at least 2 calls to check the threading"

    # Call 0 (iteration 0): no chaining information yet.
    assert calls[0]["iteration"] == 0
    assert calls[0]["resample_source"] is None

    # Call 1 (iteration 1): every member that succeeded at iteration 0
    # continues from itself; the failed member continues from whichever
    # surviving member it was blended toward, never from itself and never
    # from a different arbitrarily-picked default.
    assert calls[1]["iteration"] == 1
    src = calls[1]["resample_source"]
    assert src is not None and src.shape == (Ne,)
    for j in range(Ne):
        if j == FAIL_MEMBER:
            assert src[j] != FAIL_MEMBER, (
                "the failed member must chain from its resample source, not itself"
            )
        else:
            assert src[j] == j, (
                f"member {j} succeeded at iteration 0 and must chain from itself"
            )

    # A member that fails once and then succeeds reverts to chaining from
    # itself at the following call (no permanent contamination).
    if result.n_iter_run >= 2:
        assert calls[2]["resample_source"][FAIL_MEMBER] == FAIL_MEMBER


def test_resume_matches_uninterrupted_run(tmp_path):
    """A crash after some checkpoints were written, followed by --resume,
    must reproduce the uninterrupted run exactly: randomness is a pure
    function of (seed, iteration index), never of how many draws earlier
    iterations happened to consume, so resuming from iteration m+1 repeats
    exactly what an uninterrupted run would have done from there."""
    import shutil

    rng = np.random.default_rng(5)
    n_kl = 20
    N_obs = 100
    sigma_obs_val = 0.1
    G = rng.standard_normal((N_obs, n_kl)) / np.sqrt(n_kl)
    theta_true = rng.standard_normal(n_kl)
    d = G @ theta_true + sigma_obs_val * rng.standard_normal(N_obs)
    sigma_obs = np.full(N_obs, sigma_obs_val)
    Phi = np.eye(n_kl)
    lam = np.ones(n_kl)

    def forward_fn(betas, **kwargs):
        return [G @ np.log(b) for b in betas]

    Ne = 24
    n_iter = 10

    full_dir = tmp_path / "full_run"
    full = eki_run(forward_fn, d, sigma_obs, Phi, lam, Ne=Ne, n_iter=n_iter,
                    seed=9, outdir=full_dir, verbose=False)
    assert full.n_iter_run >= 3, "test needs a run of at least 4 iterations to be meaningful"

    # Simulate a crash: keep only the first few checkpoints on disk, in a
    # fresh directory (so nothing later can leak in), then resume.
    crash_after = min(2, full.n_iter_run - 1)
    crash_dir = tmp_path / "crash_run"
    crash_dir.mkdir()
    for k in range(crash_after + 1):
        shutil.copytree(full_dir / f"iter_{k:02d}", crash_dir / f"iter_{k:02d}")

    resumed = eki_run(forward_fn, d, sigma_obs, Phi, lam, Ne=Ne, n_iter=n_iter,
                       seed=9, outdir=crash_dir, resume=True, verbose=False)

    np.testing.assert_allclose(resumed.theta_mean, full.theta_mean, rtol=0, atol=0)
    assert resumed.stop_reason == full.stop_reason
    assert resumed.n_iter_run == full.n_iter_run
    assert resumed.misfit_history == pytest.approx(full.misfit_history, rel=0, abs=0)
