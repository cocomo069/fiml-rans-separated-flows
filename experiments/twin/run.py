#!/usr/bin/env python
"""twin -- the twin experiment (the gate for
the whole inversion campaign). See config.yaml for every numeric choice.

Chained warm starts: iteration 0 restarts every member from the
converged baseline for `end_time` (2000) SIMPLE iterations; every later
iteration restarts each member from its OWN previous converged solution (or,
if it failed and was resampled, from its resample source's solution) for
only `eki.chained_restart_cap` (900) iterations. This is implemented inside
`fiml.eki.make_forward_fn` / `fiml.eki.eki_run`, not here -- this script just
wires the two caps through from config.yaml and reports what happened
(iteration count and wall time per member per EKI iteration, read back from
`member_timing_log.jsonl`).

Run manually (after checking `pgrep -c simpleFoam` returns 0):

    source $R/env/activate.sh
    source $R/env/activate_ml.sh
    python experiments/twin/run.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(FIML_ROOT / "src"))

from fiml.io import read_cell_centres, read_field, latest_time  # noqa: E402
from fiml.config import load_case_json  # noqa: E402
from fiml.kl import build_basis_full, save_basis  # noqa: E402
from fiml.observe import ObservationOperator  # noqa: E402
from fiml.eki import (  # noqa: E402
    eki_run, enable_beta_library, write_scalar_field, make_forward_fn,
    theta_from_xi, beta_from_theta, result_to_json, TAU_DEFAULT,
)
from fiml.runner import clone_case, set_control_dict_end_time, run_case  # noqa: E402
from fiml.metrics import (  # noqa: E402
    E_U, primary_bubble, bulk_velocity_at_crest,
)

EXP_DIR = FIML_ROOT / "experiments" / "twin"
TEMPLATE_CASE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"


def beta_true_field(centres: np.ndarray, cfg: dict) -> np.ndarray:
    x, y = centres[:, 0], centres[:, 1]
    amp, x0, y0, lx, ly = cfg["amplitude"], cfg["x0"], cfg["y0"], cfg["lx"], cfg["ly"]
    theta_true = amp * np.exp(-((x - x0) ** 2 / (2 * lx ** 2) + (y - y0) ** 2 / (2 * ly ** 2)))
    return np.exp(theta_true), theta_true


def _load_timing_log(path: Path) -> list:
    rows = []
    if not path.exists():
        return rows
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _summarize_timing(rows: list, end_time: int, chained_cap: int) -> dict:
    """Per-EKI-iteration member counts and wall time, plus the headline
    baseline-vs-chained saving, straight from what was actually run (the
    iteration count and wall time per member per EKI iteration)."""
    by_iter: dict = {}
    for row in rows:
        by_iter.setdefault(row["iteration"], []).append(row)

    per_iteration = []
    for it in sorted(k for k in by_iter if k is not None):
        r = by_iter[it]
        wall = [x["wall_time_s"] for x in r]
        per_iteration.append({
            "iteration": it,
            "n_members": len(r),
            "n_converged": sum(1 for x in r if x["converged"]),
            "n_chained_from_other_member": sum(
                1 for x in r if x["source"] != -1 and x["source"] != x["member"]
            ),
            "caps_used": sorted(set(x["cap"] for x in r)),
            "mean_wall_time_s": float(np.mean(wall)),
            "total_wall_time_s": float(np.sum(wall)),
            "mean_iterations_reported": float(np.mean([x["iterations_reported"] for x in r])),
        })

    iter0_wall = [x["wall_time_s"] for x in rows if x["iteration"] == 0]
    chained_wall = [x["wall_time_s"] for x in rows if x["iteration"] not in (None, 0)]
    saving = None
    if iter0_wall and chained_wall:
        mean0 = float(np.mean(iter0_wall))
        meanN = float(np.mean(chained_wall))
        saving = {
            "mean_wall_time_s_iteration0_baseline_restart": mean0,
            "cap_iteration0": end_time,
            "mean_wall_time_s_chained_restart_iter_gt0": meanN,
            "cap_chained": chained_cap,
            "fractional_wall_time_saving": float(1.0 - meanN / mean0) if mean0 > 0 else None,
        }
    return {
        "per_iteration": per_iteration,
        "baseline_vs_chained_saving": saving,
        "total_forward_solves": len(rows),
        "total_solve_wall_time_s": float(np.sum([x["wall_time_s"] for x in rows])) if rows else 0.0,
    }


def main():
    cfg = yaml.safe_load((EXP_DIR / "config.yaml").read_text())
    t_start = time.time()

    case_cfg = load_case_json(TEMPLATE_CASE)
    centres = read_cell_centres(TEMPLATE_CASE)
    n_cells = centres.shape[0]

    # --- 1. Synthetic truth ------------------------------------------------
    beta_true, theta_true = beta_true_field(centres, cfg["truth"])
    print(f"beta_true range: [{beta_true.min():.3f}, {beta_true.max():.3f}], "
          f"theta_true range: [{theta_true.min():.4f}, {theta_true.max():.4f}]")

    runs_dir = EXP_DIR / "runs"
    if runs_dir.exists():
        shutil.rmtree(runs_dir)
    runs_dir.mkdir(parents=True)

    truth_dir = runs_dir / "truth"
    clone_case(TEMPLATE_CASE, truth_dir, link_mesh=True,
               fields=["U", "p", "nuTilda", "nut", "phi"],
               restart_time=cfg["restart_time"])
    shutil.copy(TEMPLATE_CASE / "case.json", truth_dir / "case.json")
    enable_beta_library(truth_dir)
    write_scalar_field(beta_true, TEMPLATE_CASE / "0" / "beta", truth_dir / "0" / "beta", "beta")
    set_control_dict_end_time(truth_dir, cfg["end_time"], start_time=0, start_from="startTime")

    print("running truth forward solve ...")
    res_truth = run_case(truth_dir, core_id=0, timeout_s=1800,
                          extra_libs=("libSpalartAllmarasBeta.so",))
    print(f"truth: converged={res_truth.converged} diverged={res_truth.diverged} "
          f"wall={res_truth.wall_time:.1f}s")
    if not res_truth.converged or res_truth.diverged:
        print("FATAL: truth forward run did not converge", file=sys.stderr)
        sys.exit(1)

    end_time_str = str(cfg["end_time"])
    ref_dir = truth_dir / "reference"
    ref_dir.mkdir(exist_ok=True)
    shutil.copy(truth_dir / end_time_str / "U", ref_dir / "UDNS")

    u_crest = bulk_velocity_at_crest(truth_dir, time=end_time_str)
    print(f"crest bulk velocity (truth solve): {u_crest:.5f}")

    # --- 2. Observation operator and noisy synthetic data ------------------
    op = ObservationOperator(
        variant=cfg["eki"]["observe_variant"],
        case=str(truth_dir),
        cell_idx=np.arange(n_cells),
        sigma_obs=cfg["eki"]["sigma_obs_frac"] * u_crest,
        h=case_cfg.h, Lx=case_cfg.Lx,
        reference_time=end_time_str,
    )
    g_true = op.extract(truth_dir, time=end_time_str)
    noise_std = cfg["truth"]["noise_frac"] * u_crest
    rng = np.random.default_rng(cfg["truth"]["seed"])
    d = g_true + noise_std * rng.standard_normal(g_true.shape)
    sigma_obs = np.full(op.n_obs, op.sigma_obs)
    print(f"N_obs = {op.n_obs}, sigma_obs = {op.sigma_obs:.6f} (5% crest), "
          f"synthetic noise std = {noise_std:.6f} (2% crest)")

    # Observation-noise-floor cross check:
    # the forward map's own non-determinism (from the residual stall) is a
    # velocity limit cycle of about 3.0e-5 in absolute terms (~0.09% of
    # peak velocity), measured on the beta=1 baseline over 200-iteration
    # windows at iteration >1000. Compare that directly to sigma_obs.
    limit_cycle_abs = 3.0e-5
    print(f"limit-cycle floor: {limit_cycle_abs:.2e}  vs  sigma_obs: "
          f"{op.sigma_obs:.2e}  (ratio {limit_cycle_abs / op.sigma_obs:.4f})")

    # --- 3. KL basis ---------------------------------------------------------
    kcfg = cfg["kl"]
    basis = build_basis_full(
        centres, kcfg["sigma"], kcfg["ell_x"], kcfg["ell_y"], kcfg["n_kl"],
        periodic_Lx=case_cfg.Lx, n_landmarks=kcfg["n_landmarks"], seed=kcfg["seed"],
    )
    print(f"KL basis trace capture fraction (prior, ensemble-averaged): "
          f"{basis.trace_capture_fraction:.4f}")
    save_basis("PH-a10_twin", basis)

    # Representability check: the prior trace fraction (0.669 at
    # n_kl=40) is an ENSEMBLE-AVERAGED property of the kernel, not a
    # statement about this specific truth field. Project log(beta_true)
    # onto span(Phi) directly (Phi has orthonormal columns under the same
    # plain per-cell inner product used to build it, so Phi @ Phi.T is the
    # exact orthogonal projector) and measure what is left over. This
    # separates "the basis cannot represent this field" (a basis problem)
    # from "EKI could not find it" (an inversion problem) -- they call for
    # completely different fixes.
    coefs_true = basis.Phi.T @ theta_true
    theta_true_proj = basis.Phi @ coefs_true
    basis_residual = theta_true - theta_true_proj
    rel_l2_residual = float(np.linalg.norm(basis_residual) / np.linalg.norm(theta_true))
    energy_captured = float(1.0 - rel_l2_residual ** 2)
    print(f"basis representability of this truth field: relative L2 residual "
          f"{rel_l2_residual:.4f}, energy captured {energy_captured:.4f} "
          f"(n_kl={kcfg['n_kl']})")

    # --- 4. EKI forward model + inversion -----------------------------------
    # `template_dir` is a private, writable clone of the baseline case that
    # every ensemble member is in turn cloned from: enable_beta_library edits
    # controlDict/turbulenceProperties in place, and those files must never
    # be mutated on the shared TEMPLATE_CASE itself (other experiments
    # read that case concurrently). It needs a real "restart_time" directory
    # of its own (not just a flattened 0/), since make_forward_fn clones one
    # more level from `template_dir` per member with the same restart_time.
    template_dir = runs_dir / "template"
    clone_case(TEMPLATE_CASE, template_dir, link_mesh=True,
               fields=None, restart_time=None)
    shutil.copytree(TEMPLATE_CASE / cfg["restart_time"], template_dir / cfg["restart_time"])
    shutil.copy(TEMPLATE_CASE / "case.json", template_dir / "case.json")
    enable_beta_library(template_dir)

    chained_cap = int(cfg["eki"].get("chained_restart_cap", cfg["end_time"]))
    timing_log_path = EXP_DIR / "member_timing_log.jsonl"
    if timing_log_path.exists():
        timing_log_path.unlink()

    forward_fn = make_forward_fn(
        template_dir, runs_dir / "eki_workdir", op,
        restart_time=cfg["restart_time"],
        max_workers=cfg["eki"]["max_workers"],
        end_time=cfg["end_time"],
        chained_end_time=chained_cap,
        timeout_s=1800,
        timing_log_path=timing_log_path,
    )

    eki_outdir = runs_dir / "eki"
    result = eki_run(
        forward_fn, d, sigma_obs, basis.Phi, basis.lam,
        Ne=cfg["eki"]["n_ensemble"], n_iter=cfg["eki"]["n_iter"], seed=cfg["eki"]["seed"],
        outdir=eki_outdir, rho=cfg["eki"]["rho"], tau=cfg["eki"]["tau"],
        beta_clip=tuple(cfg["eki"]["beta_clip"]), verbose=True,
    )
    result_to_json(result, EXP_DIR / "eki_history.json")

    n_obs = op.n_obs
    target_misfit = cfg["eki"]["tau"] ** 2
    r_final = np.sqrt(result.misfit_history[-1] * n_obs)
    print(f"EKI stopped: reason={result.stop_reason} at iteration {result.n_iter_run}, "
          f"final misfit={result.misfit_history[-1]:.4f} (target {target_misfit:.4f}), "
          f"|r|={r_final:.3f} (target {cfg['eki']['tau'] * np.sqrt(n_obs):.3f})")

    # --- Chained-restart verification: iteration count and wall time per --
    # --- member per EKI iteration (Task 1's "verify the saving before -----
    # --- trusting it"). --------------------------------------------------
    timing_rows = _load_timing_log(timing_log_path)
    timing_summary = _summarize_timing(timing_rows, cfg["end_time"], chained_cap)
    for row in timing_summary["per_iteration"]:
        print(f"[timing] iter {row['iteration']:2d}: {row['n_members']} members "
              f"({row['n_converged']} converged, {row['n_chained_from_other_member']} "
              f"chained from a resample source), caps={row['caps_used']}, "
              f"mean wall={row['mean_wall_time_s']:.1f}s, total wall="
              f"{row['total_wall_time_s']:.1f}s")
    if timing_summary["baseline_vs_chained_saving"] is not None:
        s = timing_summary["baseline_vs_chained_saving"]
        print(f"[timing] mean member wall time: iteration-0 baseline restart "
              f"({s['cap_iteration0']} it) = {s['mean_wall_time_s_iteration0_baseline_restart']:.1f}s "
              f"vs chained restart ({s['cap_chained']} it) = "
              f"{s['mean_wall_time_s_chained_restart_iter_gt0']:.1f}s  "
              f"-> saving {s['fractional_wall_time_saving'] * 100:.1f}%")
    print(f"[timing] total forward solves: {timing_summary['total_forward_solves']}, "
          f"total solve wall time: {timing_summary['total_solve_wall_time_s']:.1f}s")

    # --- 5. Frozen-beta run with the recovered field ------------------------
    frozen_dir = runs_dir / "frozen"
    clone_case(TEMPLATE_CASE, frozen_dir, link_mesh=True,
               fields=["U", "p", "nuTilda", "nut", "phi"],
               restart_time=cfg["restart_time"])
    shutil.copy(TEMPLATE_CASE / "case.json", frozen_dir / "case.json")
    enable_beta_library(frozen_dir)
    write_scalar_field(result.beta_inv, TEMPLATE_CASE / "0" / "beta",
                        frozen_dir / "0" / "beta", "beta")
    write_scalar_field(result.theta_std, TEMPLATE_CASE / "0" / "beta",
                        frozen_dir / "0" / "beta_logstd", "beta_logstd")
    set_control_dict_end_time(frozen_dir, cfg["end_time"], start_time=0, start_from="startTime")

    print("running frozen-beta forward solve ...")
    res_frozen = run_case(frozen_dir, core_id=0, timeout_s=1800,
                           extra_libs=("libSpalartAllmarasBeta.so",))
    print(f"frozen: converged={res_frozen.converged} diverged={res_frozen.diverged} "
          f"wall={res_frozen.wall_time:.1f}s")

    beta_inv_path = FIML_ROOT / "results" / "beta_inv" / "twin"
    beta_inv_path.mkdir(parents=True, exist_ok=True)
    shutil.copy(frozen_dir / end_time_str / "beta", beta_inv_path / "beta")
    write_scalar_field(result.theta_std, TEMPLATE_CASE / "0" / "beta",
                        beta_inv_path / "beta_logstd", "beta_logstd")

    # --- 6. Metrics ----------------------------------------------------------
    ref_udns = ref_dir / "UDNS"
    E_U_baseline = E_U(TEMPLATE_CASE, reference=ref_udns, time=cfg["restart_time"])
    E_U_recovered = E_U(frozen_dir, reference=ref_udns, time=end_time_str) \
        if (res_frozen.converged and not res_frozen.diverged) else float("nan")
    ratio = E_U_recovered / E_U_baseline

    # Reattachment/separation are the bounds of the LARGEST reversed-
    # flow region, not the first wall-shear crossing (which reports the
    # wrong feature on several cases). "velocity" source works on the
    # truth's reference field too, which carries no wallShearStress.
    bubble_truth = primary_bubble(truth_dir, time=end_time_str, source="velocity")
    bubble_baseline = primary_bubble(TEMPLATE_CASE, time=cfg["restart_time"], source="velocity")
    if res_frozen.converged and not res_frozen.diverged:
        bubble_recovered = primary_bubble(frozen_dir, time=end_time_str, source="velocity")
    else:
        bubble_recovered = dict(x_sep=float("nan"), x_reatt=float("nan"),
                                 length=float("nan"), n_regions=0, secondary=[])
    print(f"primary bubble (x_sep, x_reatt): truth=({bubble_truth['x_sep']:.4f}, "
          f"{bubble_truth['x_reatt']:.4f})  baseline=({bubble_baseline['x_sep']:.4f}, "
          f"{bubble_baseline['x_reatt']:.4f})  recovered=({bubble_recovered['x_sep']:.4f}, "
          f"{bubble_recovered['x_reatt']:.4f})")

    log_beta_recovered = np.log(result.beta_inv)
    corr = float(np.corrcoef(log_beta_recovered, theta_true)[0, 1])

    elapsed = time.time() - t_start

    results = {
        "config": cfg,
        "n_obs": n_obs,
        "sigma_obs": op.sigma_obs,
        "synthetic_noise_std": noise_std,
        "limit_cycle_floor_abs": limit_cycle_abs,
        "limit_cycle_to_sigma_obs_ratio": limit_cycle_abs / op.sigma_obs,
        "kl_trace_capture_fraction": basis.trace_capture_fraction,
        "kl_basis_representability_of_truth": {
            "n_kl": kcfg["n_kl"],
            "relative_l2_residual": rel_l2_residual,
            "energy_captured_fraction": energy_captured,
            "note": ("Projection of the actual log(beta_true) field onto span(Phi), "
                     "not the ensemble-averaged prior trace fraction above -- this is "
                     "the number that separates a basis problem from an inversion "
                     "problem."),
        },
        "eki": {
            "n_iter_run": result.n_iter_run,
            "stop_reason": result.stop_reason,
            "misfit_history": result.misfit_history,
            "spread_history": result.spread_history,
            "alpha_history": result.alpha_history,
            "n_fail_history": result.n_fail_history,
            "target_misfit": target_misfit,
            "final_r_norm": r_final,
            "target_r_norm": cfg["eki"]["tau"] * float(np.sqrt(n_obs)),
            "ensemble_collapsed": result.collapsed,
        },
        "chained_restart_verification": timing_summary,
        "E_U_baseline_vs_truth": E_U_baseline,
        "E_U_recovered_vs_truth": E_U_recovered,
        "E_U_ratio_recovered_over_baseline": ratio,
        "target_ratio": 0.2,
        "ratio_meets_target": bool(ratio < 0.2) if np.isfinite(ratio) else False,
        "correlation_logbeta_recovered_vs_true": corr,
        "reattachment": {
            "truth": bubble_truth["x_reatt"], "baseline": bubble_baseline["x_reatt"],
            "recovered": bubble_recovered["x_reatt"],
        },
        "separation": {
            "truth": bubble_truth["x_sep"], "baseline": bubble_baseline["x_sep"],
            "recovered": bubble_recovered["x_sep"],
        },
        "primary_bubble_detail": {
            "truth": bubble_truth, "baseline": bubble_baseline, "recovered": bubble_recovered,
        },
        "wall_clock_s": elapsed,
        "frozen_converged": bool(res_frozen.converged and not res_frozen.diverged),
    }

    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"wrote {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
