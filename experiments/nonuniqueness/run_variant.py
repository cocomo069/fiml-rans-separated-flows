#!/usr/bin/env python
"""nonuniqueness/run_variant.py -- one-factor-at-a-time non-uniqueness
and ablation study around the PH-a10 reference inversion.

Adapted directly from experiments/campaign/run_inversion.py. The
forward model, EKI machinery, metrics and frozen-beta re-solve are identical;
what changes here is that every hyperparameter varied here is a CLI
argument instead of a module constant, and every run is written under its own
variant name so the thirteen variants never collide with each other or with
the campaign's own PH-a10 results.

Reference values (unchanged unless overridden): EKI_SEED=1, KL_SIGMA=0.5,
KL_ELL_X=0.5, KL_ELL_Y=0.25, NE=36, N_KL=40, OBSERVE_VARIANT="full". These are
exactly experiments/campaign/run_inversion.py's PH-a10 settings, so
"reference" here means "rerun the campaign's own reference case through this
driver with no overrides" -- kept as a same-machinery cross-check, not a
fresh compute of what the campaign already produced.

Basis handling: the stored basis holds 80 KL modes and
`kl.load_basis(name, n_kl)` truncates exactly (nested eigenpairs), so an N_KL
ablation is free -- it reuses the reference basis file. A change to sigma_beta
or the correlation length changes the KL kernel itself, so those variants
build and store their OWN 80-mode basis under a name that encodes the
kernel params, then truncate to N_KL=40 same as the reference.

Every run writes a `<variant>_resolved_config.json` before spending any
compute, so the seed runs (and everything else) can be diffed against the
reference config to confirm they differ only in the intended factor.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(FIML_ROOT / "src"))

from fiml.io import (  # noqa: E402
    read_cell_centres, read_cell_volumes, read_field, latest_time,
    patch_face_geometry, boundary_face_owner_cells,
)
from fiml.config import load_case_json  # noqa: E402
from fiml.kl import build_basis_full, save_basis, load_basis  # noqa: E402
from fiml.observe import ObservationOperator  # noqa: E402
from fiml.eki import (  # noqa: E402
    eki_run, enable_beta_library, write_scalar_field, make_forward_fn,
    result_to_json,
)
from fiml.runner import clone_case, set_control_dict_end_time, run_case  # noqa: E402
from fiml.metrics import E_U, primary_bubble, primary_bubble_from_field  # noqa: E402
from fiml.features import compute_features, region_masks  # noqa: E402


# --------------------------------------------------------------------------- #
# Exclusive run lock.
#
# At most one inversion driver may run at a time on this machine. Two schedulers
# collided on a shared run directory once already and crashed both runs, and two
# drivers would also put twelve solvers on a six core machine.
#
# flock is used rather than a lockfile existence check so the lock is released
# automatically on exit, crash or kill. A stale lock cannot wedge the queue.
# --------------------------------------------------------------------------- #

_RUN_LOCK_PATH = os.path.expanduser("~/fiml/runs/.inversion.lock")
_run_lock_handle = None


def acquire_run_lock(label=""):
    """Take the exclusive inversion lock, or exit cleanly if another holds it."""
    global _run_lock_handle
    import fcntl
    os.makedirs(os.path.dirname(_RUN_LOCK_PATH), exist_ok=True)
    fh = open(_RUN_LOCK_PATH, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.seek(0)
        holder = fh.read().strip() or "an unknown process"
        print("another inversion driver holds the run lock (%s); "
              "refusing to start a second one. This is the guard against two "
              "schedulers colliding on a shared run directory." % holder,
              file=sys.stderr)
        sys.exit(3)
    fh.seek(0)
    fh.truncate()
    fh.write("pid %d, %s\n" % (os.getpid(), label))
    fh.flush()
    _run_lock_handle = fh      # keep the handle alive for the process lifetime
    return fh



def _json_default(o):
    """See campaign/run_inversion.py -- identical fix for numpy integers."""
    import numpy as _np
    if isinstance(o, _np.integer):
        return int(o)
    if isinstance(o, _np.floating):
        return float(o)
    if isinstance(o, _np.bool_):
        return bool(o)
    if isinstance(o, _np.ndarray):
        return o.tolist()
    raise TypeError("Object of type %s is not JSON serializable" % type(o).__name__)


EXP_DIR = FIML_ROOT / "experiments" / "nonuniqueness"
DEFAULT_CASE = "PH-a10"
# CASE_DIR is resolved per run from --case; the module level value is only a default.
CASE_DIR = FIML_ROOT / "cases" / "periodic_hills" / DEFAULT_CASE
RESULTS_DIR = FIML_ROOT / "results"
BETA_INV_DIR = RESULTS_DIR / "beta_inv_variants"

# --- Fixed across every variant -------
TAU = 1.43
RHO = 0.7
BETA_CLIP = (-2.3, 2.3)
N_ITER = 10
END_TIME = 2000
CHAINED_CAP = 900
KL_LANDMARKS = 3000
KL_SEED = 0
SIGMA_OBS_FRAC = 0.02
TIMEOUT_S = 1800
# 4, not 6. Measured on 12 real 1000-iteration solves per configuration,
# alternating and repeated on an idle machine: 4 workers finished in 230 and 228 s, 6 workers in 251 and 233 s.
# Six buys nothing over four on this workload, so four leaves two physical
# cores free at no cost in wall clock.
MAX_WORKERS = 4

# --- Reference values, overridden per variant on the command line ----------
REF_SEED = 1
REF_KL_SIGMA = 0.5
REF_KL_ELL_X = 0.5
REF_KL_ELL_Y = 0.25
REF_NE = 36
REF_N_KL = 40
REF_OBSERVE_VARIANT = "full"


def crest_velocity_from_reference(case_dir: Path) -> float:
    n_cells = read_cell_centres(case_dir).shape[0]
    uref = read_field(case_dir / "reference" / "UDNS", n_cells=n_cells).values
    _, areas = patch_face_geometry(case_dir, "inlet")
    owner = boundary_face_owner_cells(case_dir, "inlet")
    mags = np.linalg.norm(areas, axis=1)
    return float(np.sum(uref[owner, 0] * mags) / np.sum(mags))


def masked_E_U(U: np.ndarray, Uref: np.ndarray, V: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    diff2 = np.sum((U[mask] - Uref[mask]) ** 2, axis=1)
    ref2 = np.sum(Uref[mask] ** 2, axis=1)
    denom = np.sum(V[mask] * ref2)
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(np.sum(V[mask] * diff2) / denom))


def gain_fraction_reduction(e_base: float, e_recovered: float) -> float:
    if not (np.isfinite(e_base) and np.isfinite(e_recovered)) or e_base == 0:
        return float("nan")
    return float((e_base - e_recovered) / e_base)


def ridge_shape(centres: np.ndarray, V: np.ndarray, theta: np.ndarray, frac: float = 0.3) -> dict:
    absth = np.abs(theta)
    peak = absth.max()
    if peak <= 1e-12:
        return dict(x_centroid=float("nan"), y_centroid=float("nan"),
                     extent_x=float("nan"), extent_y=float("nan"),
                     aspect_ratio=float("nan"), n_ridge_cells=0)
    mask = absth >= frac * peak
    w = V[mask] * absth[mask]
    wsum = w.sum()
    if wsum <= 0:
        return dict(x_centroid=float("nan"), y_centroid=float("nan"),
                     extent_x=float("nan"), extent_y=float("nan"),
                     aspect_ratio=float("nan"), n_ridge_cells=int(mask.sum()))
    x, y = centres[mask, 0], centres[mask, 1]
    xc = float(np.sum(w * x) / wsum)
    yc = float(np.sum(w * y) / wsum)
    ex = float(np.sqrt(np.sum(w * (x - xc) ** 2) / wsum))
    ey = float(np.sqrt(np.sum(w * (y - yc) ** 2) / wsum))
    ratio = float(ex / ey) if ey > 0 else float("nan")
    return dict(x_centroid=xc, y_centroid=yc, extent_x=ex, extent_y=ey,
                 aspect_ratio=ratio, n_ridge_cells=int(mask.sum()))


def append_csv_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    # keep column order stable across appends even if a later variant adds
    # a key an earlier one did not (all current variants share all keys,
    # this is just future-proofing).
    fieldnames = list(row.keys())
    if exists:
        with open(path) as f:
            existing_fields = next(csv.reader(f))
        fieldnames = existing_fields
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("variant", help="variant name, e.g. seed2, sigma0.2, ell_half, "
                                    "profiles10, ne12, nkl20")
    p.add_argument("--seed", type=int, default=REF_SEED)
    p.add_argument("--kl-sigma", type=float, default=REF_KL_SIGMA)
    p.add_argument("--kl-ell-x", type=float, default=REF_KL_ELL_X)
    p.add_argument("--kl-ell-y", type=float, default=REF_KL_ELL_Y)
    p.add_argument("--ne", type=int, default=REF_NE)
    p.add_argument("--n-kl", type=int, default=REF_N_KL)
    p.add_argument("--observe-variant", default=REF_OBSERVE_VARIANT,
                    choices=["full", "profiles10", "profiles3"])
    p.add_argument("--basis-name", default=None,
                    help="override the KL basis file stem; defaults to "
                         "PH-a10_inversion when "
                         "kl-sigma/ell match the reference, else a name "
                         "derived from the variant.")
    p.add_argument("--case", default=DEFAULT_CASE,
                   help="hill case to invert, default PH-a10")
    p.add_argument("--dry-run", action="store_true",
                    help="write the resolved config and exit before any "
                         "compute (basis build, forward solves). For the "
                         "pre-flight config diff.")
    args = p.parse_args()
    acquire_run_lock(getattr(args, 'variant', None) or getattr(args, 'case', ''))

    variant = args.variant
    t_start = time.time()
    # Resolve the case from the argument. The basis name has to follow it too:
    # bases are built on cell centres, and the five hill cases have identical
    # cell counts with different coordinates, so loading another case's
    # basis would evaluate the correction at the wrong geometry and raise nothing.
    case_name = getattr(args, "case", DEFAULT_CASE) or DEFAULT_CASE
    case_dir = FIML_ROOT / "cases" / "periodic_hills" / case_name
    case_cfg = load_case_json(case_dir)
    centres = read_cell_centres(case_dir)
    V = read_cell_volumes(case_dir)
    n_cells = centres.shape[0]
    restart_time = latest_time(case_dir)

    is_ref_kernel = (abs(args.kl_sigma - REF_KL_SIGMA) < 1e-12 and
                      abs(args.kl_ell_x - REF_KL_ELL_X) < 1e-12 and
                      abs(args.kl_ell_y - REF_KL_ELL_Y) < 1e-12)
    if args.basis_name:
        basis_name = args.basis_name
    elif is_ref_kernel:
        basis_name = f"{case_name}_inversion"    # reuse the campaign's stored basis for THIS case
    else:
        basis_name = f"{case_name}_variant_{variant}"

    resolved = dict(
        variant=variant, case=case_name, seed=args.seed,
        kl_sigma=args.kl_sigma, kl_ell_x=args.kl_ell_x, kl_ell_y=args.kl_ell_y,
        ne=args.ne, n_kl=args.n_kl, observe_variant=args.observe_variant,
        basis_name=basis_name, tau=TAU, rho=RHO, beta_clip=list(BETA_CLIP),
        n_iter=N_ITER, end_time=END_TIME, chained_cap=CHAINED_CAP,
        kl_landmarks=KL_LANDMARKS, kl_seed=KL_SEED,
        sigma_obs_frac=SIGMA_OBS_FRAC, restart_time=restart_time,
        max_workers=MAX_WORKERS,
    )
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / f"{variant}_resolved_config.json").write_text(
        json.dumps(resolved, indent=2, default=_json_default))
    print(f"=== variant '{variant}': {json.dumps(resolved)} ===")
    if args.dry_run:
        print(f"--dry-run: wrote {variant}_resolved_config.json, exiting before compute.")
        return 0

    # --- 1. Reference-based observation operator ---------------------------
    u_crest_ref = crest_velocity_from_reference(case_dir)
    sigma_obs_val = SIGMA_OBS_FRAC * u_crest_ref
    op = ObservationOperator(
        variant=args.observe_variant, case=str(case_dir),
        cell_idx=np.arange(n_cells), sigma_obs=sigma_obs_val,
        h=case_cfg.h, Lx=case_cfg.Lx, reference_time=restart_time,
    )
    d = op.target(case_dir / "reference")
    sigma_obs = np.full(op.n_obs, sigma_obs_val)
    n_obs = op.n_obs
    print(f"u_crest (reference) = {u_crest_ref:.6f}, sigma_obs = {sigma_obs_val:.6e}, "
          f"N_obs = {n_obs} (observe_variant={args.observe_variant})")

    # --- 2. Initial misfit sanity check -------------------------------------
    g_beta1 = op.extract(case_dir, time=restart_time)
    r0 = (d - g_beta1) / sigma_obs_val
    misfit0 = float(np.sum(r0 ** 2) / n_obs)
    tau2 = TAU ** 2
    print(f"initial misfit (beta=1): {misfit0:.4f}  (tau^2 = {tau2:.4f}, "
          f"headroom {misfit0 / tau2:.2f}x)")
    sanity = dict(variant=variant, restart_time=restart_time, u_crest_ref=u_crest_ref,
                  sigma_obs=sigma_obs_val, misfit_at_beta1=misfit0, tau2=tau2,
                  headroom_factor=misfit0 / tau2)
    (EXP_DIR / f"{variant}_sanity.json").write_text(json.dumps(sanity, indent=2, default=_json_default))
    if misfit0 <= tau2:
        print(f"STOP: variant {variant} starts at or below the discrepancy threshold; "
              f"no ensemble compute spent.")
        return 2

    # --- 3. KL basis ---------------------------------------------------------
    basis_path = RESULTS_DIR / "kl" / f"{basis_name}.npz"
    if not basis_path.exists():
        print(f"building KL basis '{basis_name}' (sigma={args.kl_sigma}, "
              f"ell_x={args.kl_ell_x}, ell_y={args.kl_ell_y}, 80 modes stored) ...")
        basis_full = build_basis_full(
            centres, args.kl_sigma, args.kl_ell_x, args.kl_ell_y, 80,
            periodic_Lx=case_cfg.Lx, n_landmarks=KL_LANDMARKS, seed=KL_SEED,
        )
        save_basis(basis_name, basis_full)
        print(f"trace capture fraction (prior, 80 modes): "
              f"{basis_full.trace_capture_fraction:.4f}")
    basis = load_basis(basis_name, args.n_kl)
    print(f"loaded {basis.n_kl}-mode basis '{basis_name}', trace capture "
          f"{basis.trace_capture_fraction:.4f}")

    # --- 4. EKI forward model + inversion ------------------------------------
    runs_dir = EXP_DIR / "runs" / variant
    template_dir = runs_dir / "template"
    eki_outdir = runs_dir / "eki"
    resume = False
    if runs_dir.exists():
        ckpts = sorted(eki_outdir.glob("iter_*/state.npz")) if eki_outdir.exists() else []
        if ckpts and (template_dir / "0" / "beta").exists():
            last = max(ckpts, key=lambda pth: int(pth.parent.name.split("_")[1]))
            state = np.load(last, allow_pickle=True)
            if not bool(state["stopped"]):
                resume = True
                print(f"found an existing, not-yet-stopped checkpoint at "
                      f"{last.parent.name} (misfit history so far: "
                      f"{list(state['misfit_history'])}); resuming from "
                      f"iteration {int(state['iteration']) + 1}")
        if not resume:
            shutil.rmtree(runs_dir)

    if not resume:
        runs_dir.mkdir(parents=True)
        clone_case(case_dir, template_dir, link_mesh=True, fields=None, restart_time=None)
        shutil.copytree(case_dir / restart_time, template_dir / restart_time)
        shutil.copy(case_dir / "case.json", template_dir / "case.json")
        enable_beta_library(template_dir)

    timing_log_path = EXP_DIR / f"{variant}_member_timing_log.jsonl"
    if not resume and timing_log_path.exists():
        timing_log_path.unlink()

    forward_fn = make_forward_fn(
        template_dir, runs_dir / "eki_workdir", op,
        restart_time=restart_time, max_workers=MAX_WORKERS,
        end_time=END_TIME, chained_end_time=CHAINED_CAP,
        timeout_s=TIMEOUT_S, timing_log_path=timing_log_path,
    )

    result = eki_run(
        forward_fn, d, sigma_obs, basis.Phi, basis.lam,
        Ne=args.ne, n_iter=N_ITER, seed=args.seed, outdir=eki_outdir, resume=resume,
        rho=RHO, tau=TAU, beta_clip=BETA_CLIP, verbose=True,
    )
    result_to_json(result, EXP_DIR / f"{variant}_eki_history.json")

    r_final = float(np.sqrt(result.misfit_history[-1] * n_obs))
    print(f"EKI stopped: reason={result.stop_reason} at iteration {result.n_iter_run}, "
          f"final misfit={result.misfit_history[-1]:.4f}, |r|={r_final:.3f} "
          f"(target {TAU * np.sqrt(n_obs):.3f})")

    n_forward_solves = 0
    n_failed_total = 0
    if timing_log_path.exists():
        with open(timing_log_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                n_forward_solves += 1
                if not row["converged"]:
                    n_failed_total += 1

    # --- 5. Frozen-beta forward solve with the recovered field ---------------
    frozen_dir = runs_dir / "frozen"
    clone_case(case_dir, frozen_dir, link_mesh=True,
               fields=["U", "p", "nuTilda", "nut", "phi"], restart_time=restart_time)
    shutil.copy(case_dir / "case.json", frozen_dir / "case.json")
    enable_beta_library(frozen_dir)
    write_scalar_field(result.beta_inv, case_dir / "0" / "beta",
                        frozen_dir / "0" / "beta", "beta")
    write_scalar_field(result.theta_std, case_dir / "0" / "beta",
                        frozen_dir / "0" / "beta_logstd", "beta_logstd")
    set_control_dict_end_time(frozen_dir, END_TIME, start_time=0, start_from="startTime")

    print("running frozen-beta forward solve ...")
    res_frozen = run_case(frozen_dir, core_id=0, timeout_s=TIMEOUT_S,
                           extra_libs=("libSpalartAllmarasBeta.so",))
    frozen_ok = bool(res_frozen.converged and not res_frozen.diverged)
    print(f"frozen: converged={res_frozen.converged} diverged={res_frozen.diverged} "
          f"wall={res_frozen.wall_time:.1f}s")

    beta_inv_path = BETA_INV_DIR / variant
    beta_inv_path.mkdir(parents=True, exist_ok=True)
    if frozen_ok:
        shutil.copy(frozen_dir / str(END_TIME) / "beta", beta_inv_path / "beta")
    else:
        write_scalar_field(result.beta_inv, case_dir / "0" / "beta",
                            beta_inv_path / "beta", "beta")
    write_scalar_field(result.theta_std, case_dir / "0" / "beta",
                        beta_inv_path / "beta_logstd", "beta_logstd")
    if frozen_ok:
        shutil.copy(frozen_dir / str(END_TIME) / "U", beta_inv_path / "U")

    # --- 6. Metrics ------------------------------------------------------------
    ref_udns = case_dir / "reference" / "UDNS"
    Uref = read_field(ref_udns, n_cells=n_cells).values
    Ubaseline = read_field(case_dir / restart_time / "U", n_cells=n_cells).values
    recirc_mask = Uref[:, 0] < 0.0

    E_U_whole_baseline = E_U(case_dir, reference=ref_udns, time=restart_time)
    E_U_recirc_baseline = masked_E_U(Ubaseline, Uref, V, recirc_mask)

    if frozen_ok:
        E_U_whole_recovered = E_U(frozen_dir, reference=ref_udns, time=str(END_TIME))
        Urecovered = read_field(frozen_dir / str(END_TIME) / "U", n_cells=n_cells).values
        E_U_recirc_recovered = masked_E_U(Urecovered, Uref, V, recirc_mask)
    else:
        E_U_whole_recovered = float("nan")
        E_U_recirc_recovered = float("nan")

    gain_whole = gain_fraction_reduction(E_U_whole_baseline, E_U_whole_recovered)
    gain_recirc = gain_fraction_reduction(E_U_recirc_baseline, E_U_recirc_recovered)

    bubble_reference = primary_bubble_from_field(case_dir, Uref, time=restart_time)
    bubble_baseline = primary_bubble(case_dir, time=restart_time, source="velocity")
    if frozen_ok:
        bubble_recovered = primary_bubble(frozen_dir, time=str(END_TIME), source="velocity")
    else:
        bubble_recovered = dict(x_sep=float("nan"), x_reatt=float("nan"),
                                 length=float("nan"), n_regions=0, secondary=[])

    def _reatt_err(b):
        r, ref = b["x_reatt"], bubble_reference["x_reatt"]
        if not (np.isfinite(r) and np.isfinite(ref)):
            return float("nan")
        return abs(r - ref)

    reatt_err_baseline = _reatt_err(bubble_baseline)
    reatt_err_recovered = _reatt_err(bubble_recovered)
    gain_reatt = gain_fraction_reduction(reatt_err_baseline, reatt_err_recovered)

    theta_inv = np.log(result.beta_inv)
    ridge = ridge_shape(centres, V, theta_inv)

    try:
        feats = compute_features(case_dir, time=restart_time)
        masks = region_masks(centres, feats, feats.y, h=case_cfg.h)
        shear_mask = masks["shear_layer"]
        median_beta_shear = float(np.median(result.beta_inv[shear_mask])) if shear_mask.any() else float("nan")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: region_masks/shear-layer median failed: {exc}")
        shear_mask = np.zeros(n_cells, dtype=bool)
        median_beta_shear = float("nan")

    elapsed = time.time() - t_start

    results = {
        "variant": variant, "case": case_name, "config": resolved,
        "restart_time": restart_time, "n_cells": n_cells,
        "u_crest_ref": u_crest_ref, "sigma_obs": sigma_obs_val, "n_obs": n_obs,
        "kl_basis_name": basis_name, "kl_n_kl": args.n_kl,
        "kl_trace_capture_fraction": basis.trace_capture_fraction,
        "misfit0": misfit0,
        "eki": {
            "n_iter_run": result.n_iter_run, "stop_reason": result.stop_reason,
            "misfit_history": result.misfit_history,
            "spread_history": result.spread_history,
            "alpha_history": result.alpha_history,
            "n_fail_history": result.n_fail_history,
            "final_r_norm": r_final,
            "target_r_norm": TAU * float(np.sqrt(n_obs)),
            "ensemble_collapsed": result.collapsed,
        },
        "n_forward_solves": n_forward_solves, "n_failed_forward_solves": n_failed_total,
        "frozen_converged": frozen_ok,
        "E_U": {
            "whole_field": {"baseline": E_U_whole_baseline, "recovered": E_U_whole_recovered,
                             "gain_fraction": gain_whole},
            "recirculation_only": {"baseline": E_U_recirc_baseline, "recovered": E_U_recirc_recovered,
                                    "gain_fraction": gain_recirc},
        },
        "bubble": {"reference": bubble_reference, "baseline": bubble_baseline,
                   "recovered": bubble_recovered},
        "reattachment_error": {"baseline": reatt_err_baseline, "recovered": reatt_err_recovered,
                                "gain_fraction": gain_reatt},
        "ridge_shape": ridge, "median_beta_shear_layer": median_beta_shear,
        "wall_clock_s": elapsed,
    }
    out_path = EXP_DIR / f"{variant}_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=_json_default))
    print(f"wrote {out_path}")
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
