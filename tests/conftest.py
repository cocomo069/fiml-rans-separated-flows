"""Shared pytest configuration.

Puts src/ on the import path and defaults FIML_ROOT to the repository root, so the
suite runs from a fresh clone without setting anything.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("FIML_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: builds or runs an OpenFOAM case; skipped unless FIML_RUN_SOLVER_TESTS=1")


# Tests that read a built OpenFOAM case (mesh, converged fields or reference profiles).
# The cases are not shipped (see data/README.md); they are skipped until built.
_NEEDS_CASE = {
    "test_bfs_metrics.py": {"test_bfs_reattachment_reproduces_verification", "test_cf_error_definition",
        "test_geometry_aware_metrics_on_step", "test_noise_floor_and_resolution",
        "test_point_counts_low_and_strict", "test_profile_error_is_unwhitened_norm_ratio",
        "test_window_mask_and_taper"},
    "test_features.py": {"test_eta4_is_production_over_production_plus_destruction",
        "test_features_finite_and_bounded", "test_recirculation_region_matches_negative_ux",
        "test_region_masks_partition_domain", "test_sa_terms_physical_bounds",
        "test_wall_distance_matches_yplus_cross_check", "test_wall_distance_positive_and_cached",
        "test_wall_distance_returns_yWall_when_one_exists",
        "test_wall_distance_warns_and_falls_back_when_no_yWall_exists"},
    "test_hill_regression.py": {"test_hill_regression_bit_identical"},
    "test_io.py": {"test_cell_centres_and_volumes", "test_latest_time", "test_openfoam_reads_written_field",
        "test_patch_face_geometry_bottom_wall", "test_read_boundary", "test_read_nonuniform_scalar",
        "test_read_nonuniform_vector", "test_read_symm_tensor_reference", "test_read_uniform_scalar_no_ncells",
        "test_read_uniform_vector_broadcast", "test_roundtrip_scalar_exact", "test_roundtrip_symm_tensor_exact",
        "test_roundtrip_vector_exact"},
    "test_kl.py": {"test_determinism", "test_periodic_consistency", "test_sample_shapes",
        "test_sample_std_away_from_walls", "test_save_load_roundtrip", "test_trace_capture_fraction"},
    "test_kl_window.py": {"test_sample_std_in_untapered_interior", "test_save_load_roundtrip_keeps_window",
        "test_theta_exactly_zero_outside_window", "test_three_prior_samples_run_through_the_solver",
        "test_window_basis_shapes_and_capture"},
    "test_metrics.py": {"test_E_U_baseline_reasonable", "test_E_uv_baseline_reasonable",
        "test_bubble_area_positive_and_bounded", "test_bulk_velocity_at_crest_positive",
        "test_cf_profile_shape_and_sign_matches_crossings", "test_cp_profile_shape",
        "test_crest_reynolds_number_matches_nominal_5600", "test_separation_and_reattachment_ordering_and_range"},
    "test_observe.py": {"test_build_shapes_and_sigma", "test_d_and_extract_share_the_same_code_path",
        "test_extract_matches_manual_indexing", "test_profiles10_is_a_profile_at_every_station",
        "test_profiles3_subset_of_profiles10_stations"},
    "test_runner.py": {"test_clone_case_copy_mesh_when_not_linked", "test_clone_case_warm_start",
        "test_run_batch_two_short_runs", "test_run_case_50_iterations_warm_start",
        "test_run_case_reports_convergence_flag_consistently"},
    "test_station_profiles.py": {"test_one_cell_per_row_per_station", "test_operator_size_is_two_per_cell",
        "test_profiles_span_the_channel_and_order_by_y", "test_stations_outside_the_mesh_are_refused",
        "test_structured_rows_matches_cell_count"},
    "test_tbnn.py": {"test_basis_identities", "test_boussinesq_identity", "test_dataset_counts",
        "test_export_round_trip", "test_label_realizability"},
}


def pytest_collection_modifyitems(config, items):
    import pytest
    built = (ROOT / "cases" / "periodic_hills" / "PH-a10" / "constant" / "polyMesh").exists()
    if built:
        return
    skip = pytest.mark.skip(reason="needs a built OpenFOAM case; cases are not shipped (see data/README.md)")
    for item in items:
        names = _NEEDS_CASE.get(Path(str(item.fspath)).name, ())
        if item.name.split("[")[0] in names:
            item.add_marker(skip)
