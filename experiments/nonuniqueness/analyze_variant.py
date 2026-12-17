#!/usr/bin/env python
"""nonuniqueness/analyze_variant.py -- post-process one completed
variant against the PH-a10 reference and append a row to
results/nonuniqueness_table.csv.

Run after each variant's run_variant.py finishes (frozen_converged True or
False both handled; a non-converged frozen solve still has an ensemble
theta/beta_logstd to compare).

Quantities:
  - RMS difference in log beta against the reference inversion, over all
    cells and over the shear-layer mask.
  - Fraction of cells where the two inversions' 2-sigma ensemble bands (from
    the stored per-cell beta_logstd) do not overlap.
  - Final misfit of the variant, alongside the reference's, so it can be
    shown the differing fields fit the data comparably.
  - Ridge centroid and aspect ratio for the variant, next to the reference's,
    to say whether the differing fields still agree on where the correction
    goes.

Pairwise a posteriori seed velocity differences are handled separately by
pairwise_seed_EU.py, since that needs multiple variants
loaded together rather than one variant against the fixed reference.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

FIML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FIML_ROOT / "src"))

from fiml.io import read_field, read_cell_centres, read_cell_volumes  # noqa: E402
from fiml.config import load_case_json  # noqa: E402
from fiml.features import compute_features, region_masks  # noqa: E402

CASE_DIR = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"
RESULTS_DIR = FIML_ROOT / "results"
EXP_DIR = FIML_ROOT / "experiments" / "nonuniqueness"
REF_BETA_DIR = RESULTS_DIR / "beta_inv" / "PH-a10"          # campaign reference
REF_RESULTS_JSON = FIML_ROOT / "experiments" / "campaign" / "PH-a10_results.json"

_shear_mask_cache = None


def shear_layer_mask(n_cells: int) -> np.ndarray:
    global _shear_mask_cache
    if _shear_mask_cache is None:
        case_cfg = load_case_json(CASE_DIR)
        centres = read_cell_centres(CASE_DIR)
        feats = compute_features(CASE_DIR)
        masks = region_masks(centres, feats, feats.y, h=case_cfg.h)
        _shear_mask_cache = masks["shear_layer"]
    assert _shear_mask_cache.shape[0] == n_cells
    return _shear_mask_cache


def load_beta_theta_std(dirpath: Path, n_cells: int):
    beta = read_field(dirpath / "beta", n_cells=n_cells).values
    logstd = read_field(dirpath / "beta_logstd", n_cells=n_cells).values
    return np.log(beta), logstd


def analyze(variant: str) -> dict:
    n_cells = read_cell_centres(CASE_DIR).shape[0]
    V = read_cell_volumes(CASE_DIR)
    shear_mask = shear_layer_mask(n_cells)

    theta_ref, std_ref = load_beta_theta_std(REF_BETA_DIR, n_cells)
    var_dir = RESULTS_DIR / "beta_inv_variants" / variant
    theta_var, std_var = load_beta_theta_std(var_dir, n_cells)

    diff = theta_var - theta_ref
    rms_all = float(np.sqrt(np.mean(diff ** 2)))
    rms_shear = float(np.sqrt(np.mean(diff[shear_mask] ** 2))) if shear_mask.any() else float("nan")
    # volume-weighted variants too, since cell volumes are not uniform on this mesh
    rms_all_vw = float(np.sqrt(np.sum(V * diff ** 2) / np.sum(V)))
    rms_shear_vw = float(np.sqrt(np.sum(V[shear_mask] * diff[shear_mask] ** 2) / np.sum(V[shear_mask]))) if shear_mask.any() else float("nan")

    band_half = 2.0 * (std_var + std_ref)
    non_overlap = np.abs(diff) > band_half
    non_overlap_frac = float(np.mean(non_overlap))
    non_overlap_frac_shear = float(np.mean(non_overlap[shear_mask])) if shear_mask.any() else float("nan")

    var_results = json.loads((EXP_DIR / f"{variant}_results.json").read_text())
    ref_results = json.loads(REF_RESULTS_JSON.read_text())

    row = {
        "variant": variant,
        "final_misfit_variant": var_results["eki"]["misfit_history"][-1],
        "final_misfit_reference": ref_results["eki"]["misfit_history"][-1],
        "n_iter_run_variant": var_results["eki"]["n_iter_run"],
        "stop_reason_variant": var_results["eki"]["stop_reason"],
        "ensemble_collapsed_variant": var_results["eki"]["ensemble_collapsed"],
        "n_failed_forward_solves": var_results["n_failed_forward_solves"],
        "rms_log_beta_diff_all_cells": rms_all,
        "rms_log_beta_diff_all_cells_volweighted": rms_all_vw,
        "rms_log_beta_diff_shear_layer": rms_shear,
        "rms_log_beta_diff_shear_layer_volweighted": rms_shear_vw,
        "frac_2sigma_nonoverlap_all_cells": non_overlap_frac,
        "frac_2sigma_nonoverlap_shear_layer": non_overlap_frac_shear,
        "ridge_x_centroid_variant": var_results["ridge_shape"]["x_centroid"],
        "ridge_y_centroid_variant": var_results["ridge_shape"]["y_centroid"],
        "ridge_aspect_ratio_variant": var_results["ridge_shape"]["aspect_ratio"],
        "ridge_x_centroid_reference": ref_results["ridge_shape"]["x_centroid"],
        "ridge_y_centroid_reference": ref_results["ridge_shape"]["y_centroid"],
        "ridge_aspect_ratio_reference": ref_results["ridge_shape"]["aspect_ratio"],
        "E_U_whole_recovered_variant": var_results["E_U"]["whole_field"]["recovered"],
        "E_U_whole_recovered_reference": ref_results["E_U"]["whole_field"]["recovered"],
        "gain_fraction_whole_variant": var_results["E_U"]["whole_field"]["gain_fraction"],
        "x_reatt_recovered_variant": var_results["bubble"]["recovered"]["x_reatt"],
        "x_reatt_recovered_reference": ref_results["bubble"]["recovered"]["x_reatt"],
        "median_beta_shear_layer_variant": var_results["median_beta_shear_layer"],
        "median_beta_shear_layer_reference": ref_results["median_beta_shear_layer"],
        "wall_clock_s": var_results["wall_clock_s"],
    }
    return row


class DuplicateVariantRow(RuntimeError):
    """A variant already has a row in the table."""


def existing_variants(path: Path):
    """The variant column of an existing table, in file order."""
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return [r["variant"] for r in csv.DictReader(f) if r.get("variant")]


def append_row(path: Path, row: dict, replace: bool = False) -> None:
    """Append one variant's row, refusing to leave two rows for one variant.

    The table is the evidence for the non-uniqueness finding and every
    consumer reads it as one row per variant. Appending blindly does not fail,
    it silently doubles a variant, and whichever row a reader happens to hit
    wins. That is how the superseded profiles10 and profiles3 rows
    survived: the rebuild script moves the CSV aside first, so the appender
    never had to notice, and anyone who ran the appender without the rebuild got
    two rows. It now refuses instead, and `replace=True` rewrites the existing
    row in place, which is what a rerun of a variant wants.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = list(row.keys())
    if exists:
        with open(path, newline="") as f:
            fieldnames = next(csv.reader(f))

    if exists and row["variant"] in existing_variants(path):
        if not replace:
            raise DuplicateVariantRow(
                "%s already holds a row for variant %r. Rerun with --replace to "
                "overwrite it in place, or rebuild the whole table from the "
                "variant records; appending would leave two rows for one variant."
                % (path, row["variant"]))
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        rows = [row if r.get("variant") == row["variant"] else r for r in rows]
        tmp = path.with_name(path.name + ".tmp_write")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)
        return

    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--replace"]
    replace = "--replace" in sys.argv[1:]
    for variant in args:
        row = analyze(variant)
        append_row(RESULTS_DIR / "nonuniqueness_table.csv", row, replace=replace)
        print(json.dumps(row, indent=2))
        print("%s %s in results/nonuniqueness_table.csv"
              % ("replaced" if replace else "appended", variant))
