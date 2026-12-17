"""Dry test of the variant-A training branch of fiml.train on the step:
`load_case_data("BFS")` returns the correction-window cells only.

Runs on a dry copy of the step (FIML_BFS_DRY_CASE, built from `cases/verification/bfs_l3` at 6000 with gradients written by postProcess).
The frozen-run directory, `yWall`, `beta` and `beta_logstd` are FABRICATED here in
a temporary directory (yWall from a KD-tree, beta from a smooth function): they
exercise the loader's code path and carry no physical meaning.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from fiml import train, bfs
from fiml.io import read_cell_centres, read_field, write_field, patch_face_geometry
from fiml.features import wall_patches

DRY = Path(os.environ.get("FIML_BFS_DRY_CASE", str(Path(os.environ.get("FIML_RUN", str(Path(__file__).resolve().parents[1] / "runs"))) / "tmp" / "bfs_dry" / "BFS")))
T = "6000"
pytestmark = pytest.mark.skipif(not (DRY / T / "grad(U)").exists(),
                                reason="dry BFS case with gradients not prepared")


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    camp = tmp_path / "E07"
    frozen = camp / "runs" / "BFS" / "frozen" / T
    frozen.mkdir(parents=True)
    for f in ("U", "p", "nuTilda", "nut", "grad(U)", "grad(p)", "grad(nuTilda)"):
        (frozen / f).symlink_to(DRY / T / f)
    C = read_cell_centres(DRY)
    pts = np.vstack([patch_face_geometry(DRY, p)[0] for p in wall_patches(DRY)])
    y, _ = cKDTree(pts).query(C)
    tmpl = read_field(DRY / T / "nut")
    write_field(frozen / "yWall", "yWall", y, tmpl.boundary_text, (0, 1, 0, 0, 0, 0, 0),
                "volScalarField", T)
    res = tmp_path / "results"
    (res / "beta_inv" / "BFS").mkdir(parents=True)
    beta = np.exp(0.3 * np.sin(C[:, 0]) * bfs.taper_weights(C))
    logstd = 0.1 + 0.4 * (1.0 - bfs.taper_weights(C))
    write_field(res / "beta_inv" / "BFS" / "beta", "beta", beta, tmpl.boundary_text,
                (0, 0, 0, 0, 0, 0, 0), "volScalarField", "0")
    write_field(res / "beta_inv" / "BFS" / "beta_logstd", "beta_logstd", logstd, tmpl.boundary_text,
                (0, 0, 0, 0, 0, 0, 0), "volScalarField", "0")
    monkeypatch.setattr(train, "CAMPAIGN_DIR", camp)
    monkeypatch.setattr(train, "RESULTS_DIR", res)
    real_case_dir = train._case_dir
    monkeypatch.setattr(train, "_case_dir", lambda name: DRY if name == "BFS" else real_case_dir(name))
    return C, beta


def test_variant_lists():
    assert train.TRAIN_CASES == ["PH-a08", "PH-a10", "PH-a15"]
    assert train.TRAIN_CASES_A == ["PH-a08", "PH-a10", "PH-a15", "BFS"]
    assert train.VARIANT_TRAIN_CASES["B"] is train.TRAIN_CASES
    assert train.weights_path_for("all7").name == "mlp_all7.txt"
    assert train.weights_path_for("all7", "A").name == "mlp_all7_variantA.txt"


def test_load_case_data_bfs_window_only(fake):
    C, beta = fake
    assert not train.check_frozen_gradients(["BFS"])
    cd = train.load_case_data("BFS")
    win = bfs.window_mask(C)
    np.testing.assert_array_equal(cd.cell_idx, np.where(win)[0])
    assert cd.beta_inv.shape == (9406,) and cd.V.shape == (9406,) and cd.centres.shape == (9406, 3)
    np.testing.assert_allclose(cd.beta_inv, np.asarray(beta)[win], rtol=1e-10, atol=0)
    for k in train.FEATURE_NAMES:
        assert cd.eta[k].shape == (9406,) and np.all(np.isfinite(cd.eta[k]))
        assert np.all(np.abs(cd.eta[k]) <= 1.0)
    counts = {k: int(m.sum()) for k, m in cd.masks.items()}
    print("\nwindow-cell region counts:", counts)
    assert sum(counts.values()) == 9406
    full = train.load_case_data("BFS", window_only=False)
    assert full.beta_inv.shape == (C.shape[0],)
    for k in train.FEATURE_NAMES:
        np.testing.assert_array_equal(full.eta[k][cd.cell_idx], cd.eta[k])
    pooled = train.pool_cases([cd], train.FEATURE_SETS["all7"])
    assert pooled["X"].shape == (9406, 7) and abs(pooled["w"].mean() - 1.0) < 1e-12


def test_regression_table_merge(tmp_path):
    p = tmp_path / "regression_table.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "split", "r2_whole"])
        w.writeheader()
        w.writerow(dict(model="MLP", split="train_pooled", r2_whole="0.5"))
    train.write_regression_table(p, [dict(model="MLP", split="loco_BFS", r2_whole=0.1)], "A")
    train.write_regression_table(p, [dict(model="RF", split="loco_BFS", r2_whole=0.2)], "A")
    rows = list(csv.DictReader(open(p)))
    assert [(r["variant"], r["model"], r["split"]) for r in rows] == [
        ("B", "MLP", "train_pooled"), ("A", "RF", "loco_BFS")]
