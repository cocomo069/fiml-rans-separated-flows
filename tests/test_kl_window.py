"""Windowed, non-periodic KL basis on the backward-facing step .

The fast tests build the basis on the level-3 cell centres (identical for
`bfs_l3` and `cases/bfs/BFS`, the same mesh). The solver check is marked
`slow`: three prior samples through SpalartAllmarasBeta for 300 iterations
each, one solve at a time, only when `cases/bfs/BFS` exists and fewer than six
simpleFoam processes are running.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from fiml import bfs
from fiml.eki import theta_from_xi, beta_from_theta
from fiml.io import read_cell_centres
from fiml.kl import save_basis, load_basis

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
L3 = FIML_ROOT / "cases" / "verification" / "bfs_l3"
BFS = FIML_ROOT / "cases" / "bfs" / "BFS"


@pytest.fixture(scope="module")
def C():
    return read_cell_centres(L3)


@pytest.fixture(scope="module")
def bases(C):
    return bfs.build_window_basis(C)


def test_window_basis_shapes_and_capture(bases, C):
    emb, base = bases
    m = bfs.window_mask(C)
    assert emb.Phi.shape == (C.shape[0], 80) and base.Phi.shape == (int(m.sum()), 80)
    assert emb.periodic_Lx is None and base.periodic_Lx is None
    assert (emb.ell_x, emb.ell_y, emb.sigma) == (1.0, 0.25, 0.5)
    np.testing.assert_array_equal(emb.window_idx, np.where(m)[0])
    cap80 = emb.trace_capture_fraction
    cap40 = float(emb.lam[:40].sum() / (0.5 ** 2 * m.sum()))
    print("\nwindow cells %d, trace capture over the window: 80 modes %.4f, 40 modes %.4f"
          % (m.sum(), cap80, cap40))
    assert cap80 == pytest.approx(float(base.lam.sum() / (0.25 * m.sum())), rel=1e-12)
    assert np.all(np.isin(emb.landmark_idx, emb.window_idx))


def test_theta_exactly_zero_outside_window(bases, C):
    emb, _ = bases
    m = bfs.window_mask(C)
    rng = np.random.default_rng(3)
    for n_kl in (40, 80):
        xi = rng.standard_normal((n_kl, 5))
        theta = theta_from_xi(emb.Phi[:, :n_kl], emb.lam[:n_kl], xi)
        assert np.all(theta[~m] == 0.0)
        assert np.all(beta_from_theta(theta)[~m] == 1.0)
        assert np.any(theta[m] != 0.0)


def test_sample_std_in_untapered_interior(bases, C):
    """Sampling reproduces the loaded basis: the per-cell std of 100
    prior samples through the 40 loaded modes is compared with the exact
    per-cell prior std of that basis, sqrt(diag(Phi Lambda Phi^T)), in the
    untapered window interior, 15 percent tolerance on the median relative
    difference. The truncated basis itself is accepted with its variance
    logged, not gated; the comparison against sigma_beta and the
    near-wall exact std are printed for the record only."""
    emb, _ = bases
    m = bfs.window_mask(C)
    interior = m & (bfs.taper_weights(C) == 1.0)
    n_kl = 40
    Phi, lam = emb.Phi[:, :n_kl], emb.lam[:n_kl]
    exact = np.sqrt(np.sum(Phi ** 2 * lam[None, :], axis=1))[interior]
    rng = np.random.default_rng(42)
    xi = rng.standard_normal((n_kl, 100))
    theta = theta_from_xi(Phi, lam, xi)
    sampled = theta[interior].std(axis=1, ddof=1)
    rel = np.abs(sampled - exact) / exact
    near_wall = C[interior, 1] < 0.1
    print("\n%d untapered interior cells, %d modes, 100 samples:" % (interior.sum(), n_kl))
    print("  median per-cell sampled std %.4f, exact %.4f; median |sampled - exact| / exact %.4f"
          % (np.median(sampled), np.median(exact), np.median(rel)))
    print("  for the record, against sigma_beta 0.5: sampled median %.4f (%.1f percent), exact median %.4f "
          "(%.1f percent)" % (np.median(sampled), 100 * (np.median(sampled) - 0.5) / 0.5,
                              np.median(exact), 100 * (np.median(exact) - 0.5) / 0.5))
    print("  exact std in the first 0.1 H above the wall (%d cells): median %.4f"
          % (near_wall.sum(), np.median(exact[near_wall])))
    assert np.median(rel) < 0.15
    assert abs(np.median(sampled) - np.median(exact)) / np.median(exact) < 0.15


def test_save_load_roundtrip_keeps_window(bases):
    emb, _ = bases
    name = "test_bfs_window_roundtrip"
    path = save_basis(name, emb)
    try:
        b40 = load_basis(name, 40)
        np.testing.assert_array_equal(b40.window_idx, emb.window_idx)
        np.testing.assert_array_equal(b40.taper, emb.taper)
        np.testing.assert_array_equal(b40.Phi, emb.Phi[:, :40])
        assert b40.periodic_Lx is None
        assert b40.trace_capture_fraction == pytest.approx(
            float(emb.lam[:40].sum() / emb.lam.sum() * emb.trace_capture_fraction), rel=1e-12)
    finally:
        path.unlink(missing_ok=True)


def _solvers_running() -> int:
    r = subprocess.run(["pgrep", "-c", "-x", "simpleFoam"], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


@pytest.mark.slow
@pytest.mark.skipif(not (BFS / "case.json").exists(), reason="cases/bfs/BFS not built yet")
def test_three_prior_samples_run_through_the_solver(bases, tmp_path_factory):
    """Physical check on the step: three prior samples, 300 iterations
    each from the baseline, no divergence. One solve at a time, nice 19."""
    from fiml.config import load_case_json
    from fiml.eki import enable_beta_library, write_scalar_field
    from fiml.runner import clone_case, set_control_dict_end_time, _parse_log
    emb, _ = bases
    cfg = load_case_json(BFS)
    base_time = cfg.baseline_time
    work = Path(os.environ.get("KL_SLOW_WORKDIR", str(FIML_ROOT / "runs" / "kl_window_check")))
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    root = os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1]))
    report = []
    for seed in (0, 1, 2):
        xi = np.random.default_rng(seed).standard_normal(40)
        beta = beta_from_theta(theta_from_xi(emb.Phi[:, :40], emb.lam[:40], xi))
        d = work / ("seed%d" % seed)
        clone_case(BFS, d, link_mesh=True, fields=["U", "p", "nuTilda", "nut", "phi"],
                   restart_time=base_time)
        shutil.copy(BFS / "case.json", d / "case.json")
        enable_beta_library(d)
        write_scalar_field(beta, BFS / "0" / "beta", d / "0" / "beta", "beta")
        set_control_dict_end_time(d, 300, start_time=0, start_from="startTime")
        while _solvers_running() > 5:
            time.sleep(30)
        cmd = ("cd \"$HOME\" && source %s/env/activate.sh >/dev/null 2>&1 && "
               "exec nice -n 19 simpleFoam -case \"%s\" -lib libSpalartAllmarasBeta.so" % (root, d))
        with open(d / "log.simpleFoam", "w") as log:
            p = subprocess.run(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, timeout=3600)
        parsed = _parse_log((d / "log.simpleFoam").read_text(errors="replace"))
        ok = (p.returncode == 0 and not parsed["has_fatal"] and not parsed["has_nonfinite"]
              and (d / "300" / "U").exists())
        xr = bfs.bfs_reattachment(d, "300")["x_r"] if ok else float("nan")
        report.append(dict(seed=seed, ok=ok, exit=p.returncode, beta_min=float(beta.min()),
                           beta_max=float(beta.max()), x_r=xr,
                           continuity=parsed["continuity_error"], bounding=parsed["n_bounding"]))
        print(report[-1])
    assert all(r["ok"] for r in report), report
