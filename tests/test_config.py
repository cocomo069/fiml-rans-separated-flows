from pathlib import Path

import pytest

from fiml.config import (
    load_case_json, load_inversion_config, load_experiment_config,
    CaseConfig, InversionConfig,
)

FIML_ROOT = Path(__file__).resolve().parents[1]
CASE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"


def test_load_case_json_real_case():
    cfg = load_case_json(CASE)
    assert isinstance(cfg, CaseConfig)
    assert cfg.name == "PH-a10"
    assert cfg.nu == 5e-6
    assert cfg.Ubar[0] == pytest.approx(0.020188)
    assert cfg.h == 1.0
    assert cfg.Lx == 9.0
    assert cfg.model == "SpalartAllmaras"
    assert abs(cfg.Re_nominal - 0.020188 * 1.0 / 5e-6) < 1e-9


def test_load_inversion_config(tmp_path):
    p = tmp_path / "inv.yaml"
    p.write_text(
        "name: test_inv\n"
        "case: PH-a10\n"
        "n_kl: 20\n"
        "ell_x: 0.5\n"
        "ell_y: 0.25\n"
        "sigma_beta: 0.5\n"
        "n_ensemble: 12\n"
        "seed: 7\n"
        "beta_clip: [-2.3, 2.3]\n"
    )
    cfg = load_inversion_config(p)
    assert isinstance(cfg, InversionConfig)
    assert cfg.name == "test_inv"
    assert cfg.n_kl == 20
    assert cfg.seed == 7
    assert cfg.beta_clip == (-2.3, 2.3)


def test_load_experiment_config(tmp_path):
    p = tmp_path / "exp.yaml"
    p.write_text(
        "name: my_experiment\n"
        "cases: [PH-a10, PH-a12]\n"
        "max_workers: 4\n"
        "inversions:\n"
        "  - name: inv1\n"
        "    case: PH-a10\n"
        "    n_kl: 40\n"
        "  - name: inv2\n"
        "    case: PH-a12\n"
        "    n_kl: 60\n"
    )
    cfg = load_experiment_config(p)
    assert cfg.name == "my_experiment"
    assert cfg.cases == ["PH-a10", "PH-a12"]
    assert len(cfg.inversions) == 2
    assert cfg.inversions[0].n_kl == 40
    assert cfg.inversions[1].name == "inv2"
