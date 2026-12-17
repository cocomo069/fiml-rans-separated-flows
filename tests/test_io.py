"""Tests for fiml.io against the real PH-a10 case on disk."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fiml.io import (
    read_field, write_field, read_cell_centres, read_cell_volumes,
    read_boundary, patch_face_geometry, latest_time,
)

FIML_ROOT = Path(__file__).resolve().parents[1]
CASE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"
N_CELLS = 14751


def test_latest_time():
    assert latest_time(CASE) == "4782"


def test_read_uniform_scalar_no_ncells():
    f = read_field(CASE / "0" / "nuTilda")
    assert f.is_uniform
    assert f.values.shape == (1,)


def test_read_uniform_vector_broadcast():
    f = read_field(CASE / "0" / "U", n_cells=N_CELLS)
    assert f.is_uniform
    assert f.values.shape == (N_CELLS, 3)
    assert np.allclose(f.values[0], [0.020188, 0.0, 0.0])
    assert np.allclose(f.values[-1], [0.020188, 0.0, 0.0])


def test_read_nonuniform_vector():
    f = read_field(CASE / "4782" / "U")
    assert not f.is_uniform
    assert f.values.shape == (N_CELLS, 3)
    assert f.class_name == "volVectorField"
    assert f.dimensions == (0, 1, -1, 0, 0, 0, 0)
    assert np.all(np.isfinite(f.values))


def test_read_nonuniform_scalar():
    f = read_field(CASE / "4782" / "nuTilda")
    assert f.values.shape == (N_CELLS,)
    assert np.all(np.isfinite(f.values))


def test_read_symm_tensor_reference():
    f = read_field(CASE / "reference" / "TauDNS")
    assert f.values.shape == (N_CELLS, 6)
    assert f.class_name == "volSymmTensorField"


def test_roundtrip_scalar_exact(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.uniform(-1e3, 1e3, size=N_CELLS)
    src = read_field(CASE / "4782" / "nuTilda")
    out = tmp_path / "scalarField"
    write_field(
        out, "testScalar", values, src.boundary_text,
        dimensions=(0, 0, 0, 0, 0, 0, 0), class_name="volScalarField",
        location="0",
    )
    back = read_field(out)
    assert back.values.shape == (N_CELLS,)
    # 12 significant digits round trip
    rel = np.abs(back.values - values) / (np.abs(values) + 1e-300)
    assert np.max(rel) < 1e-11


def test_roundtrip_vector_exact(tmp_path):
    rng = np.random.default_rng(1)
    values = rng.uniform(-1e3, 1e3, size=(N_CELLS, 3))
    src = read_field(CASE / "4782" / "U")
    out = tmp_path / "vectorField"
    write_field(
        out, "testVector", values, src.boundary_text,
        dimensions=(0, 1, -1, 0, 0, 0, 0), class_name="volVectorField",
        location="0",
    )
    back = read_field(out)
    assert back.values.shape == (N_CELLS, 3)
    rel = np.abs(back.values - values) / (np.abs(values) + 1e-300)
    assert np.max(rel) < 1e-11


def test_roundtrip_symm_tensor_exact(tmp_path):
    rng = np.random.default_rng(2)
    values = rng.uniform(-1e3, 1e3, size=(N_CELLS, 6))
    src = read_field(CASE / "reference" / "TauDNS")
    out = tmp_path / "tensorField"
    write_field(
        out, "testTau", values, src.boundary_text,
        dimensions=(0, 2, -2, 0, 0, 0, 0), class_name="volSymmTensorField",
        location="0",
    )
    back = read_field(out)
    assert back.values.shape == (N_CELLS, 6)
    rel = np.abs(back.values - values) / (np.abs(values) + 1e-300)
    assert np.max(rel) < 1e-11


def test_openfoam_reads_written_field(tmp_path):
    """Clone PH-a10's mesh into a scratch case, replace U in time 0 with a
    field written by fiml.io, and confirm a real OpenFOAM utility
    (postProcess -func mag(U)) can read it without complaint."""
    scratch = tmp_path / "of_read_check"
    (scratch / "constant").mkdir(parents=True)
    shutil.copytree(CASE / "constant" / "polyMesh", scratch / "constant" / "polyMesh")
    shutil.copy(CASE / "constant" / "transportProperties", scratch / "constant")
    shutil.copy(CASE / "constant" / "turbulenceProperties", scratch / "constant")
    shutil.copytree(CASE / "system", scratch / "system")
    (scratch / "0").mkdir()

    src = read_field(CASE / "0" / "U", n_cells=N_CELLS)
    rng = np.random.default_rng(3)
    values = rng.uniform(-1.0, 1.0, size=(N_CELLS, 3))
    write_field(
        scratch / "0" / "U", "U", values, src.boundary_text,
        dimensions=(0, 1, -1, 0, 0, 0, 0), class_name="volVectorField",
        location="0",
    )
    # nuTilda is needed for the SpalartAllmaras turbulenceProperties to be
    # readable by generic postProcess utilities; seed a trivial uniform one.
    nut_src = read_field(CASE / "0" / "nuTilda")
    write_field(
        scratch / "0" / "nuTilda", "nuTilda",
        np.full(N_CELLS, 1e-6), nut_src.boundary_text,
        dimensions=(0, 2, -1, 0, 0, 0, 0), class_name="volScalarField",
        location="0",
    )

    cmd = (
        f"source {FIML_ROOT}/env/activate.sh >/dev/null 2>&1 && "
        f"postProcess -case {scratch} -time 0 -func \"mag(U)\""
    )
    result = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FOAM FATAL" not in result.stdout
    assert (scratch / "0" / "mag(U)").exists()
    magU = read_field(scratch / "0" / "mag(U)")
    assert np.allclose(magU.values, np.linalg.norm(values, axis=1), rtol=1e-10)


def test_read_boundary():
    b = read_boundary(CASE)
    assert set(b) == {"bottomWall", "topWall", "inlet", "outlet", "defaultFaces"}
    assert b["bottomWall"]["type"] == "wall"
    assert b["bottomWall"]["nFaces"] == 99
    assert b["inlet"]["neighbourPatch"] == "outlet"


def test_cell_centres_and_volumes():
    c = read_cell_centres(CASE)
    v = read_cell_volumes(CASE)
    assert c.shape == (N_CELLS, 3)
    assert v.shape == (N_CELLS,)
    assert np.all(v > 0)
    # domain footprint 9 x 3.036 x 0.1, hill carves out some volume
    assert 2.0 < v.sum() < 9.0 * 3.036 * 0.1
    assert c[:, 0].min() > 0 and c[:, 0].max() < 9.0
    assert c[:, 1].min() > 0 and c[:, 1].max() < 3.036


def test_patch_face_geometry_bottom_wall():
    centres, areas = patch_face_geometry(CASE, "bottomWall")
    assert centres.shape == (99, 3)
    assert areas.shape == (99, 3)
    # spans the full streamwise extent
    assert centres[:, 0].min() < 0.1
    assert centres[:, 0].max() > 8.9
    # monotonically increasing in x (structured wall row)
    assert np.all(np.diff(centres[:, 0]) > 0)
    # area vectors point away from the fluid, i.e. -y on the bottom wall
    assert np.all(areas[:, 1] < 0)
    # total wall area is close to, and slightly larger than, the flat
    # streamwise-length x spanwise-thickness projection (the hill contour
    # is longer than its flat projection)
    mags = np.linalg.norm(areas, axis=1)
    flat = 9.0 * 0.1
    assert flat <= mags.sum() < 1.15 * flat
