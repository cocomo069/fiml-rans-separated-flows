"""Tests for fiml.observe."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from fiml.io import read_cell_centres, read_field, write_field, latest_time
from fiml.config import load_case_json
import fiml.observe as observe

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
CASE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"


@pytest.mark.parametrize("variant", ["full", "profiles10", "profiles3"])
def test_build_shapes_and_sigma(variant):
    d, sigma, op = observe.build(CASE, variant=variant)
    n_cells = read_cell_centres(CASE).shape[0]
    if variant == "full":
        assert op.cell_idx.shape[0] == n_cells
    assert d.shape == sigma.shape == (op.n_obs,)
    assert op.n_obs == 2 * op.cell_idx.shape[0]
    assert np.all(sigma > 0)
    assert np.all(sigma == sigma[0])  # isotropic Gamma
    assert np.all(np.isfinite(d))


def test_profiles10_is_a_profile_at_every_station():
    """Replaces test_profiles10_selects_ten_distinct_columns, which asserted
    that ten distinct x values appear among the selected cells and nothing
    about how many cells each station carries. An operator returning ONE cell
    per station satisfies that too, which is why the old assertion stayed green
    for the whole project while profiles10 was a ten-point operator rather than
    ten profiles.

    The property that matters is one cell per structured mesh row at each
    station, so this checks the selection the inversions actually run,
    `station_profile_indices`; tests/test_station_profiles.py covers the rest of
    its behaviour (deviation from the station line, refusal outside the mesh).
    """
    cfg = load_case_json(CASE)
    centres = read_cell_centres(CASE)
    nx, ny = observe._structured_rows(centres, cfg.Lx)
    stations = list(observe.STATIONS_10)
    idx = observe.station_profile_indices(centres, stations, cfg.h, cfg.Lx)

    assert idx.size == ny * len(stations), "one cell per mesh row at each station"
    assert np.unique(idx).size == idx.size, "no cell selected twice"
    assert idx.size < centres.shape[0], "a subset, not the whole field"

    # every station spans the channel from its own lower wall to the top, in
    # station-major order. The lower wall is the hill surface, so the first cell
    # of a station over the crest sits near y = h rather than near y = 0.
    y = centres[idx, 1]
    for k, station in enumerate(stations):
        col = y[k * ny:(k + 1) * ny]
        assert col.size == ny
        assert np.all(np.diff(col) >= 0), "station %s is not ordered by y" % station
        assert col.max() > 0.9 * cfg.Ly, "station %s does not reach the top wall" % station
        assert col.min() < 1.05 * cfg.h, \
            "station %s does not start at its own lower wall" % station

    # and the old assertion is satisfied by a degenerate one-cell-per-station
    # selection as well, which is exactly why it caught nothing
    one_per_station = idx[np.arange(len(stations)) * ny]
    assert np.unique(np.round(centres[one_per_station, 0], 6)).size == len(stations)


@pytest.mark.xfail(strict=True, reason=(
    "fiml.observe.build still selects with the older _station_column_indices "
    "(one cell per station on a body-fitted mesh), while the inversions build the "
    "operator from station_profile_indices directly (experiments/nonuniqueness/"
    "run_variant.py). Two selections answer to one variant name. Not changed here "
    "because tests/data/hill_regression.json pins hashes of the old selection; when "
    "build() is brought onto the production path, regenerate that file and delete "
    "this marker."))
def test_build_profiles10_matches_the_production_selection():
    cfg = load_case_json(CASE)
    centres = read_cell_centres(CASE)
    _, _, op = observe.build(CASE, variant="profiles10")
    expected = observe.station_profile_indices(centres, list(observe.STATIONS_10),
                                               cfg.h, cfg.Lx)
    np.testing.assert_array_equal(op.cell_idx, expected)


def test_profiles3_subset_of_profiles10_stations():
    assert set(observe.STATIONS_3).issubset(set(observe.STATIONS_10))
    _, _, op3 = observe.build(CASE, variant="profiles3")
    assert op3.stations == observe.STATIONS_3


def test_d_and_extract_share_the_same_code_path(tmp_path):
    """If the 'reference' field is made identical to the case's own solved
    U field, d and g must come out bit-identical: this is the direct check
    that target() and extract() are built from the same cell_idx/ordering
    and cannot silently drift apart."""
    fake_case = tmp_path / "PH-a10-selfcheck"
    shutil.copytree(CASE, fake_case, symlinks=True, ignore=shutil.ignore_patterns(".fiml_cache"))

    time = latest_time(fake_case)
    n_cells = read_cell_centres(fake_case).shape[0]
    u_field = read_field(fake_case / time / "U", n_cells=n_cells)

    ref_dir = fake_case / "reference"
    ref_dir.mkdir(exist_ok=True)
    write_field(ref_dir / "UDNS", "UDNS", u_field.values, u_field.boundary_text,
                u_field.dimensions, u_field.class_name, "0")

    for variant in ["full", "profiles10", "profiles3"]:
        d, sigma, op = observe.build(fake_case, variant=variant, time=time)
        g = op.extract(fake_case, time=time)
        np.testing.assert_allclose(d, g, rtol=0, atol=0)


def test_extract_matches_manual_indexing():
    _, _, op = observe.build(CASE, variant="profiles3")
    time = latest_time(CASE)
    n_cells = read_cell_centres(CASE).shape[0]
    u = read_field(CASE / time / "U", n_cells=n_cells).values
    g = op.extract(CASE, time=time)
    expected = np.concatenate([u[op.cell_idx, 0], u[op.cell_idx, 1]])
    np.testing.assert_allclose(g, expected)
