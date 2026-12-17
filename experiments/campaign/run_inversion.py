#!/usr/bin/env python
"""campaign/run_inversion.py -- invert one periodic-hill case against its
REAL reference/UDNS data. Adapted from experiments/twin/run.py,
the twin driver that passed the campaign gate.

Differences from the twin driver:
  - no synthetic truth / noise injection: d comes straight from
    <case>/reference/UDNS, the observation operator is the identity
    (same mesh, cell for cell).
  - sigma_obs is 2% of the crest velocity computed from the REFERENCE
    field itself, not from a solved case.
  - the KL basis is built per case (own cell centres), 80 modes stored,
    truncated to 40 on load.
  - restart_time is each case's own converged baseline time
    (fiml.io.latest_time), not a hardcoded value.
  - an explicit initial-misfit sanity gate: refuses to
    spend ensemble compute if misfit(beta=1) <= tau^2.
  - metric set: E_U whole field AND E_U restricted to the
    reference's own reversed-flow region, gain fraction computed
    separately for whole-field E_U, recirculation E_U, and reattachment
    error magnitude.
  - correction-shape diagnostics: ridge centroid, streamwise/wall-normal
    extent ratio, median beta inside the shear-layer mask.

Run manually (after checking `pgrep -c simpleFoam` returns 0):

    source $FIML_ROOT/env/activate.sh
    source $FIML_ROOT/env/activate_ml.sh
    cd $FIML_ROOT
    python experiments/campaign/run_inversion.py PH-a10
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
from fiml.metrics import (  # noqa: E402
    E_U, primary_bubble, primary_bubble_from_field,
)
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
    """Convert numpy scalars and arrays for `json.dumps`.

    Needed because a resumed run reloads its counters from a `.npz` checkpoint and
    `numpy.load` hands back numpy scalar types, which the stdlib JSON encoder
    rejects. A fresh run never sees this, so the failure only appears after an
    interruption, once all the compute has already been spent.

    Deliberately raises on anything it does not recognise rather than falling back
    to `str`. A number silently written as a quoted string would be far harder to
    notice than an exception.
    """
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


EXP_DIR = FIML_ROOT / "experiments" / "campaign"
CASES_DIR = FIML_ROOT / "cases" / "periodic_hills"
RESULTS_DIR = FIML_ROOT / "results"

# --- Verified settings, do not re-derive -------
TAU = 1.43
RHO = 0.7
BETA_CLIP = (-2.3, 2.3)
N_KL = 40
N_KL_STORE = 80
NE = 36
N_ITER = 10
EKI_SEED = 1
END_TIME = 2000          # iteration-0 cap, restart from baseline
CHAINED_CAP = 900        # later-iteration cap, restart from own history
KL_SIGMA = 0.5
KL_ELL_X = 0.5
KL_ELL_Y = 0.25
KL_LANDMARKS = 3000
KL_SEED = 0
SIGMA_OBS_FRAC = 0.02    # of crest bulk velocity
OBSERVE_VARIANT = "full"
TIMEOUT_S = 1800


def crest_velocity_from_reference(case_dir: Path) -> float:
    """Area-weighted mean streamwise velocity across the inlet (crest)
    patch, computed from the REFERENCE field, not a solved case (sigma_obs must be pinned to the data's own crest velocity)."""
    n_cells = read_cell_centres(case_dir).shape[0]
    uref = read_field(case_dir / "reference" / "UDNS", n_cells=n_cells).values
    _, areas = patch_face_geometry(case_dir, "inlet")
    owner = boundary_face_owner_cells(case_dir, "inlet")
    mags = np.linalg.norm(areas, axis=1)
    return float(np.sum(uref[owner, 0] * mags) / np.sum(mags))


def masked_E_U(U: np.ndarray, Uref: np.ndarray, V: np.ndarray, mask: np.ndarray) -> float:
    """Same normalization as fiml.metrics.E_U, restricted to `mask` cells
    (both the error and the normalizing energy are summed only over the
    masked cells, the "recirculation only" column)."""
    if not np.any(mask):
        return float("nan")
    diff2 = np.sum((U[mask] - Uref[mask]) ** 2, axis=1)
    ref2 = np.sum(Uref[mask] ** 2, axis=1)
    denom = np.sum(V[mask] * ref2)
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(np.sum(V[mask] * diff2) / denom))


def gain_fraction_reduction(e_base: float, e_recovered: float) -> float:
    """Fractional error reduction (E_base - E_recovered) / E_base, the
    operational quantity reported for the twin (72.7%, 88.1%), distinct
    from fiml.metrics.gain_fraction which needs a separate oracle."""
    if not (np.isfinite(e_base) and np.isfinite(e_recovered)) or e_base == 0:
        return float("nan")
    return float((e_base - e_recovered) / e_base)


def ridge_shape(centres: np.ndarray, V: np.ndarray, theta: np.ndarray, frac: float = 0.3) -> dict:
    """Centroid and streamwise/wall-normal extent of the correction ridge:
    cells with |theta| above `frac` of its own max, volume- and
    |theta|-weighted centroid and standard deviations in x and y. Returns
    NaNs if the field is essentially flat (no ridge to measure)."""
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
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def main(case_name: str) -> int:
    t_start = time.time()
    case_dir = CASES_DIR / case_name
    case_cfg = load_case_json(case_dir)
    centres = read_cell_centres(case_dir)
    V = read_cell_volumes(case_dir)
    n_cells = centres.shape[0]
    restart_time = latest_time(case_dir)

    print(f"=== {case_name}: restart_time={restart_time}, n_cells={n_cells} ===")

    # --- 1. Reference-based observation operator ---------------------------
    u_crest_ref = crest_velocity_from_reference(case_dir)
    sigma_obs_val = SIGMA_OBS_FRAC * u_crest_ref
    op = ObservationOperator(
        variant=OBSERVE_VARIANT, case=str(case_dir),
        cell_idx=np.arange(n_cells), sigma_obs=sigma_obs_val,
        h=case_cfg.h, Lx=case_cfg.Lx, reference_time=restart_time,
    )
    d = op.target(case_dir / "reference")
    sigma_obs = np.full(op.n_obs, sigma_obs_val)
    n_obs = op.n_obs
    print(f"u_crest (reference) = {u_crest_ref:.6f}, sigma_obs = {sigma_obs_val:.6e}, "
          f"N_obs = {n_obs}")

    # --- 2. Initial misfit sanity check (task check 3) ----------------------
    g_beta1 = op.extract(case_dir, time=restart_time)
    r0 = (d - g_beta1) / sigma_obs_val
    misfit0 = float(np.sum(r0 ** 2) / n_obs)
    tau2 = TAU ** 2
    print(f"initial misfit (beta=1): {misfit0:.4f}  (tau^2 = {tau2:.4f}, "
          f"headroom {misfit0 / tau2:.2f}x)")

    sanity = dict(case=case_name, restart_time=restart_time, u_crest_ref=u_crest_ref,
                  sigma_obs=sigma_obs_val, misfit_at_beta1=misfit0, tau2=tau2,
                  headroom_factor=misfit0 / tau2)
    (EXP_DIR / f"{case_name}_sanity.json").write_text(json.dumps(sanity, indent=2, default=_json_default))

    if misfit0 <= tau2:
        print(f"STOP: {case_name} starts at or below the discrepancy threshold "
              f"({misfit0:.4f} <= {tau2:.4f}); this case cannot be inverted at "
              f"sigma_obs = {sigma_obs_val:.4e}. No ensemble compute spent.")
        return 2

    # --- 3. KL basis, per case ------------------------------------------------
    basis_name = f"{case_name}_inversion"
    basis_path = RESULTS_DIR / "kl" / f"{basis_name}.npz"
    if not basis_path.exists():
        print(f"building KL basis for {case_name} ({N_KL_STORE} modes stored) ...")
        basis_full = build_basis_full(
            centres, KL_SIGMA, KL_ELL_X, KL_ELL_Y, N_KL_STORE,
            periodic_Lx=case_cfg.Lx, n_landmarks=KL_LANDMARKS, seed=KL_SEED,
        )
        save_basis(basis_name, basis_full)
        print(f"trace capture fraction (prior, {N_KL_STORE} modes): "
              f"{basis_full.trace_capture_fraction:.4f}")
    basis = load_basis(basis_name, N_KL)
    print(f"loaded {basis.n_kl}-mode basis for {case_name}, trace capture "
          f"{basis.trace_capture_fraction:.4f}")

    # --- 4. EKI forward model + inversion ------------------------------------
    # Resume support: if a previous invocation was interrupted externally
    # (WSL/host restart, not a script error) after completing one or more
    # EKI iterations, `eki_run`'s own checkpointing (fiml.eki._checkpoint)
    # already has everything needed to continue rather than re-running the
    # expensive forward solves for the iterations already done. Detect an
    # existing, not-yet-stopped checkpoint and resume from it instead of
    # wiping runs_dir unconditionally.
    runs_dir = EXP_DIR / "runs" / case_name
    template_dir = runs_dir / "template"
    eki_outdir = runs_dir / "eki"
    resume = False
    if runs_dir.exists():
        ckpts = sorted(eki_outdir.glob("iter_*/state.npz")) if eki_outdir.exists() else []
        if ckpts and (template_dir / "0" / "beta").exists():
            last = max(ckpts, key=lambda p: int(p.parent.name.split("_")[1]))
            state = np.load(last, allow_pickle=True)
            if not bool(state["stopped"]):
                resume = True
                print(f"found an existing, not-yet-stopped checkpoint at "
                      f"{last.parent.name} (misfit history so far: "
                      f"{list(state['misfit_history'])}); resuming EKI from "
                      f"iteration {int(state['iteration']) + 1} instead of "
                      f"restarting from scratch")
        if not resume:
            shutil.rmtree(runs_dir)

    if not resume:
        runs_dir.mkdir(parents=True)
        clone_case(case_dir, template_dir, link_mesh=True, fields=None, restart_time=None)
        shutil.copytree(case_dir / restart_time, template_dir / restart_time)
        shutil.copy(case_dir / "case.json", template_dir / "case.json")
        enable_beta_library(template_dir)

    timing_log_path = EXP_DIR / f"{case_name}_member_timing_log.jsonl"
    if not resume and timing_log_path.exists():
        timing_log_path.unlink()

    forward_fn = make_forward_fn(
        template_dir, runs_dir / "eki_workdir", op,
        restart_time=restart_time, max_workers=6,
        end_time=END_TIME, chained_end_time=CHAINED_CAP,
        timeout_s=TIMEOUT_S, timing_log_path=timing_log_path,
    )

    result = eki_run(
        forward_fn, d, sigma_obs, basis.Phi, basis.lam,
        Ne=NE, n_iter=N_ITER, seed=EKI_SEED, outdir=eki_outdir, resume=resume,
        rho=RHO, tau=TAU, beta_clip=BETA_CLIP, verbose=True,
    )
    result_to_json(result, EXP_DIR / f"{case_name}_eki_history.json")

    r_final = float(np.sqrt(result.misfit_history[-1] * n_obs))
    print(f"EKI stopped: reason={result.stop_reason} at iteration {result.n_iter_run}, "
          f"final misfit={result.misfit_history[-1]:.4f}, |r|={r_final:.3f} "
          f"(target {TAU * np.sqrt(n_obs):.3f})")

    # count forward solves from the timing log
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

    beta_inv_path = RESULTS_DIR / "beta_inv" / case_name
    beta_inv_path.mkdir(parents=True, exist_ok=True)
    if frozen_ok:
        shutil.copy(frozen_dir / str(END_TIME) / "beta", beta_inv_path / "beta")
    else:
        write_scalar_field(result.beta_inv, case_dir / "0" / "beta",
                            beta_inv_path / "beta", "beta")
    write_scalar_field(result.theta_std, case_dir / "0" / "beta",
                        beta_inv_path / "beta_logstd", "beta_logstd")

    # --- 6. Metrics: E_U whole field + recirculation-restricted ---------------
    ref_udns = case_dir / "reference" / "UDNS"
    Uref = read_field(ref_udns, n_cells=n_cells).values
    Ubaseline = read_field(case_dir / restart_time / "U", n_cells=n_cells).values
    recirc_mask = Uref[:, 0] < 0.0
    print(f"reference reversed-flow mask: {recirc_mask.sum()} cells "
          f"({100 * recirc_mask.sum() / n_cells:.1f}% of cells), "
          f"{100 * V[recirc_mask].sum() / V.sum():.1f}% of volume")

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

    # --- 7. Bubble metrics (largest reversed-flow region, not first crossing)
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

    print(f"reattachment: reference={bubble_reference['x_reatt']:.4f} "
          f"baseline={bubble_baseline['x_reatt']:.4f} "
          f"recovered={bubble_recovered['x_reatt']:.4f}")
    print(f"n_regions: reference={bubble_reference['n_regions']} "
          f"baseline={bubble_baseline['n_regions']} "
          f"recovered={bubble_recovered['n_regions']}")

    # --- 8. Correction shape: ridge centroid/extent, median in shear layer ---
    theta_inv = np.log(result.beta_inv)
    ridge = ridge_shape(centres, V, theta_inv)
    print(f"ridge: centroid=({ridge['x_centroid']}, {ridge['y_centroid']}), "
          f"extent x/y = {ridge['extent_x']}/{ridge['extent_y']}, "
          f"aspect ratio = {ridge['aspect_ratio']}")

    try:
        feats = compute_features(case_dir, time=restart_time)
        masks = region_masks(centres, feats, feats.y, h=case_cfg.h)
        shear_mask = masks["shear_layer"]
        median_beta_shear = float(np.median(result.beta_inv[shear_mask])) if shear_mask.any() else float("nan")
        median_beta_recirc = float(np.median(result.beta_inv[masks["recirculation"]])) if masks["recirculation"].any() else float("nan")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: region_masks/shear-layer median failed: {exc}")
        median_beta_shear = float("nan")
        median_beta_recirc = float("nan")

    elapsed = time.time() - t_start

    # --- 9. Assemble and write results.json -----------------------------------
    results = {
        "case": case_name,
        "restart_time": restart_time,
        "n_cells": n_cells,
        "u_crest_ref": u_crest_ref,
        "sigma_obs": sigma_obs_val,
        "n_obs": n_obs,
        "kl_n_kl": N_KL,
        "kl_trace_capture_fraction": basis.trace_capture_fraction,
        "sanity": sanity,
        "eki": {
            "n_iter_run": result.n_iter_run,
            "stop_reason": result.stop_reason,
            "misfit_history": result.misfit_history,
            "spread_history": result.spread_history,
            "alpha_history": result.alpha_history,
            "n_fail_history": result.n_fail_history,
            "final_r_norm": r_final,
            "target_r_norm": TAU * float(np.sqrt(n_obs)),
            "ensemble_collapsed": result.collapsed,
        },
        "n_forward_solves": n_forward_solves,
        "n_failed_forward_solves": n_failed_total,
        "frozen_converged": frozen_ok,
        "E_U": {
            "whole_field": {"baseline": E_U_whole_baseline, "recovered": E_U_whole_recovered,
                             "gain_fraction": gain_whole},
            "recirculation_only": {"baseline": E_U_recirc_baseline, "recovered": E_U_recirc_recovered,
                                    "gain_fraction": gain_recirc},
        },
        "recirc_mask_fraction_cells": float(recirc_mask.sum()) / n_cells,
        "recirc_mask_fraction_volume": float(V[recirc_mask].sum() / V.sum()),
        "bubble": {
            "reference": bubble_reference, "baseline": bubble_baseline,
            "recovered": bubble_recovered,
        },
        "reattachment_error": {
            "baseline": reatt_err_baseline, "recovered": reatt_err_recovered,
            "gain_fraction": gain_reatt,
        },
        "ridge_shape": ridge,
        "median_beta_shear_layer": median_beta_shear,
        "median_beta_recirculation": median_beta_recirc,
        "wall_clock_s": elapsed,
    }
    out_path = EXP_DIR / f"{case_name}_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=_json_default))
    print(f"wrote {out_path}")

    # --- 10. Append to the campaign table --------------------------------------
    row = {
        "case": case_name,
        "restart_time": restart_time,
        "misfit0": misfit0,
        "stop_reason": result.stop_reason,
        "n_iter_run": result.n_iter_run,
        "final_misfit": result.misfit_history[-1],
        "spread_first": result.spread_history[0] if result.spread_history else float("nan"),
        "spread_last": result.spread_history[-1] if result.spread_history else float("nan"),
        "n_forward_solves": n_forward_solves,
        "n_failed_forward_solves": n_failed_total,
        "E_U_whole_baseline": E_U_whole_baseline,
        "E_U_whole_recovered": E_U_whole_recovered,
        "gain_fraction_whole": gain_whole,
        "E_U_recirc_baseline": E_U_recirc_baseline,
        "E_U_recirc_recovered": E_U_recirc_recovered,
        "gain_fraction_recirc": gain_recirc,
        "x_reatt_reference": bubble_reference["x_reatt"],
        "x_reatt_baseline": bubble_baseline["x_reatt"],
        "x_reatt_recovered": bubble_recovered["x_reatt"],
        "n_regions_reference": bubble_reference["n_regions"],
        "n_regions_baseline": bubble_baseline["n_regions"],
        "n_regions_recovered": bubble_recovered["n_regions"],
        "gain_fraction_reattachment": gain_reatt,
        "ridge_x_centroid": ridge["x_centroid"],
        "ridge_y_centroid": ridge["y_centroid"],
        "ridge_aspect_ratio": ridge["aspect_ratio"],
        "median_beta_shear_layer": median_beta_shear,
        "wall_clock_s": elapsed,
    }
    append_csv_row(RESULTS_DIR / "inversion_table.csv", row)
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", help="case name, e.g. PH-a10")
    args = parser.parse_args()
    acquire_run_lock(getattr(args, 'variant', None) or getattr(args, 'case', ''))
    sys.exit(main(args.case))
