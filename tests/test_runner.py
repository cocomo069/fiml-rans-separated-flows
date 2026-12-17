"""Tests for fiml.runner against the real PH-a10 case, warm-started from its
converged time 4782 solution. Kept to 50 iterations on one core so the whole
test finishes well under 90 s (the real PH-a10 case does ~0.06 s/iteration
at 14751 cells, see log.simpleFoam)."""
from pathlib import Path

import pytest

from fiml.runner import clone_case, run_case, set_control_dict_end_time, run_batch

FIML_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"

# Pinned per the shared-machine CPU budget: at most 2 cores, short bursts.
CORE_A = 10
CORE_B = 11


def test_clone_case_warm_start(tmp_path):
    dest = tmp_path / "clone1"
    clone_case(TEMPLATE, dest, link_mesh=True, restart_time="4782")

    assert (dest / "constant" / "polyMesh").is_symlink()
    assert (dest / "constant" / "transportProperties").exists()
    assert (dest / "constant" / "turbulenceProperties").exists()
    assert (dest / "system" / "controlDict").exists()
    # seeded from time 4782, not the original uniform 0/
    assert (dest / "0" / "U").exists()
    assert (dest / "0" / "nuTilda").exists()
    assert (dest / "0" / "p").exists()
    text = (dest / "0" / "U").read_text()
    assert "nonuniform" in text  # time-4782 U is nonuniform, unlike 0/U


def test_clone_case_copy_mesh_when_not_linked(tmp_path):
    dest = tmp_path / "clone2"
    clone_case(TEMPLATE, dest, link_mesh=False, restart_time="4782")
    assert not (dest / "constant" / "polyMesh").is_symlink()
    assert (dest / "constant" / "polyMesh" / "boundary").exists()


def test_run_case_50_iterations_warm_start(tmp_path):
    dest = tmp_path / "warm50"
    clone_case(TEMPLATE, dest, link_mesh=True, restart_time="4782")
    set_control_dict_end_time(dest, end_time=50, start_time=0, start_from="startTime")

    result = run_case(dest, core_id=CORE_A, timeout_s=90)

    assert result.exit_code == 0, Path(result.log_path).read_text()[-4000:]
    assert not result.diverged
    assert result.iterations == 50
    assert result.wall_time < 90
    # every equation solved at least once and residuals parsed as real floats
    assert "Ux" in result.final_residuals
    assert "p" in result.final_residuals
    assert "nuTilda" in result.final_residuals
    for v in result.final_residuals.values():
        assert v == v  # not NaN
        assert v >= 0.0


def test_run_case_reports_convergence_flag_consistently(tmp_path):
    """A very short run (5 iterations) from a warm start should complete
    without diverging, though it need not satisfy residualControl."""
    dest = tmp_path / "warm5"
    clone_case(TEMPLATE, dest, link_mesh=True, restart_time="4782")
    set_control_dict_end_time(dest, end_time=5, start_time=0, start_from="startTime")
    result = run_case(dest, core_id=CORE_A, timeout_s=60)
    assert result.exit_code == 0
    assert not result.diverged
    assert result.iterations == 5


def test_run_batch_two_short_runs(tmp_path):
    dests = []
    for i in range(2):
        d = tmp_path / f"batch{i}"
        clone_case(TEMPLATE, d, link_mesh=True, restart_time="4782")
        set_control_dict_end_time(d, end_time=10, start_time=0, start_from="startTime")
        dests.append(d)

    results = run_batch(dests, max_workers=2, core_offset=CORE_A, timeout_s=90)
    assert len(results) == 2
    for r in results:
        assert r.exit_code == 0
        assert not r.diverged
        assert r.iterations == 10


def test_run_batch_rejects_too_many_workers():
    with pytest.raises(ValueError):
        run_batch([], max_workers=7)
