"""Station-subset observation operator on the body-fitted hill meshes.

The earlier selection matched an exact x column, which does not exist on these
meshes, and returned one cell per station. These tests pin the shape of the
replacement and the property that matters: one cell per mesh row, all of them
close to the station line.
"""
import numpy as np
import pytest

from fiml.config import load_case_json
from fiml.io import read_cell_centres
from fiml.observe import (STATIONS_3, STATIONS_10, ObservationOperator,
                          _structured_rows, station_profile_indices)

from pathlib import Path

CASE = Path(__file__).resolve().parents[1] / "cases" / "periodic_hills" / "PH-a10"
pytestmark = pytest.mark.skipif(not CASE.exists(), reason="hill case not built")


def _mesh():
    cfg = load_case_json(CASE)
    return cfg, read_cell_centres(CASE)


def test_structured_rows_matches_cell_count():
    cfg, c = _mesh()
    nx, ny = _structured_rows(c, cfg.Lx)
    assert nx * ny == c.shape[0]
    assert ny > 50 and nx > 50            # a real two-dimensional grid, not a degenerate split


def test_one_cell_per_row_per_station():
    cfg, c = _mesh()
    nx, ny = _structured_rows(c, cfg.Lx)
    for stations in (STATIONS_3, STATIONS_10):
        idx, dev = station_profile_indices(c, list(stations), cfg.h, cfg.Lx, return_deviation=True)
        assert idx.size == ny * len(stations)
        assert np.unique(idx).size == idx.size
        assert dev < 0.5 * cfg.Lx / nx * 1.5      # within half a cell, with a small allowance


def test_profiles_span_the_channel_and_order_by_y():
    cfg, c = _mesh()
    nx, ny = _structured_rows(c, cfg.Lx)
    idx = station_profile_indices(c, [4.0], cfg.h, cfg.Lx)
    y = c[idx, 1]
    assert np.all(np.diff(y) >= 0)
    assert y.min() < 0.1 * cfg.Ly and y.max() > 0.9 * cfg.Ly


def test_operator_size_is_two_per_cell():
    cfg, c = _mesh()
    for name, stations in (("profiles10", STATIONS_10), ("profiles3", STATIONS_3)):
        idx = station_profile_indices(c, list(stations), cfg.h, cfg.Lx)
        op = ObservationOperator(variant=name, case=str(CASE), cell_idx=idx, stations=list(stations),
                                 sigma_obs=1.0, h=cfg.h, Lx=cfg.Lx)
        assert op.n_obs == 2 * idx.size
        assert op.n_obs < 2 * c.shape[0]
        d = op.target(CASE / "reference")
        assert d.shape == (op.n_obs,)
        assert np.all(np.isfinite(d))


def test_stations_outside_the_mesh_are_refused():
    """The ten standard stations reach x/h = 8, which is past the end of the
    shorter, gentler meshes. Selecting the nearest cell there would hand back the
    boundary cells as if they were a profile, so the selection refuses instead."""
    short = Path(__file__).resolve().parents[1] / "cases" / "periodic_hills" / "PH-a05"
    if not short.exists():
        pytest.skip("PH-a05 not built")
    cfg = load_case_json(short)
    c = read_cell_centres(short)
    assert c[:, 0].max() / cfg.h < max(STATIONS_10)
    with pytest.raises(ValueError, match="outside this mesh"):
        station_profile_indices(c, list(STATIONS_10), cfg.h, cfg.Lx)
    idx = station_profile_indices(c, list(STATIONS_3), cfg.h, cfg.Lx)      # all inside
    assert idx.size > 0
