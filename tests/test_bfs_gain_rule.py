"""The headroom rule on the keys other tools consume.

scripts/make_aposteriori_table.py writes, for the step, `gain_whole`,
`gain_recirc` and `gain_reatt`, which scripts/feature_overlap.py correlates with
the OOD fraction. They must carry only a quotable gain: NaN when the headroom is
negative or does not exceed the resolution, never the raw ratio. The
correlation must drop NaN gains per metric, report what it used and excluded,
and fall back to "not computed" below three usable cases.
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import pytest

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))


def _tool(name):
    spec = importlib.util.spec_from_file_location("tool_" + name, FIML_ROOT / "scripts" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mat():
    return _tool("make_aposteriori_table")


@pytest.fixture(scope="module")
def fo():
    return _tool("feature_overlap")


RES = dict(E_prof=0.0376, E_prof_low=0.0488, x_r_error=0.10, E_cf=0.0582)


def test_negative_headroom_gives_nan(mat):
    # x_r error: baseline 0.2511, inversion 0.2519 (headroom -0.0008 H), ML 0.20
    base = dict(E_prof=0.30, E_prof_low=0.40, x_r_error=0.2511, E_cf=0.30)
    inv = dict(E_prof=0.10, E_prof_low=0.20, x_r_error=0.2519, E_cf=0.10)
    ml = dict(E_prof=0.20, E_prof_low=0.30, x_r_error=0.20, E_cf=0.20)
    f = mat.bfs_gain_fields(base, ml, inv, RES)
    assert math.isnan(f["gain_reatt"])
    g = f["gain_x_r_error"]
    assert g["meaningful"] is False and g["headroom"] == pytest.approx(-0.0008)
    assert math.isnan(g["gain"]) and g["label"].startswith("not meaningful")
    assert g["gain_raw_not_meaningful"] == pytest.approx((0.2511 - 0.20) / (-0.0008))
    assert f["gain_meaningful"]["gain_reatt"] is False
    assert f["gain_headroom"]["gain_reatt"] == pytest.approx(-0.0008)
    # the meaningful metrics still carry their gain
    assert f["gain_whole"] == pytest.approx(0.5) and f["gain_meaningful"]["gain_whole"] is True
    assert "gain_raw" not in g


def test_headroom_below_resolution_gives_nan(mat):
    # E_prof: baseline 0.0667, inversion 0.0502 (headroom 0.0165 < 0.0376), ML 0.060
    base = dict(E_prof=0.0667, E_prof_low=0.1036, x_r_error=0.2511, E_cf=0.2734)
    inv = dict(E_prof=0.0502, E_prof_low=0.0900, x_r_error=0.2519, E_cf=0.2600)
    ml = dict(E_prof=0.0600, E_prof_low=0.1000, x_r_error=0.2500, E_cf=0.2700)
    f = mat.bfs_gain_fields(base, ml, inv, RES)
    for key in ("gain_whole", "gain_recirc", "gain_reatt"):
        assert math.isnan(f[key]), key
        assert f["gain_meaningful"][key] is False
    g = f["gain_E_prof"]
    assert g["headroom"] == pytest.approx(0.0165) and not g["meaningful"]
    assert math.isfinite(g["gain_raw_not_meaningful"])


def _held(ood, gw, gr):
    return dict(ood_fraction_cells=ood, aposteriori_gain_frozen300_fullbudget=dict(whole=gw, recirc=0.1, reatt=gr))


def test_correlation_excludes_nan_per_metric(fo):
    nan = float("nan")
    held = {"PH-a05": _held(0.20, -0.2, 1.16), "PH-a12": _held(0.05, 0.46, 0.05),
            "PH-Re10595": _held(0.10, 0.61, 0.08), "BFS": _held(0.30, nan, nan)}
    c = fo.ood_gain_correlation(held, True)
    assert c["n"] == 4
    for key in ("gain_whole", "gain_reatt"):
        e = c[key]
        assert e["n_used"] == 3
        assert [x["case"] for x in e["excluded"]] == ["BFS"]
        assert "headroom" in e["excluded"][0]["reason"]
        assert math.isfinite(e["spearman_rho"])
    assert "mixing_metrics" in c


def test_correlation_not_computed_below_three(fo):
    nan = float("nan")
    held = {"PH-a05": _held(0.20, -0.2, nan), "PH-a12": _held(0.05, 0.46, nan),
            "PH-Re10595": _held(0.10, 0.61, 1.0), "BFS": _held(0.30, nan, nan)}
    c = fo.ood_gain_correlation(held, True)
    assert c["gain_whole"]["n_used"] == 3
    assert isinstance(c["gain_reatt"], dict) and c["gain_reatt"]["result"].startswith("not computed")
    assert c["gain_reatt"]["n_used"] == 1
    assert sorted(x["case"] for x in c["gain_reatt"]["excluded"]) == ["BFS", "PH-a05", "PH-a12"]


def test_correlation_unchanged_without_exclusions(fo):
    held = {"PH-a05": _held(0.20, -0.2, 1.16), "PH-a12": _held(0.05, 0.46, 0.05),
            "PH-Re10595": _held(0.10, 0.61, 0.08)}
    c = fo.ood_gain_correlation(held, False)
    assert set(c) == {"n", "caveat", "gain_whole", "gain_reatt"}
    assert set(c["gain_whole"]) == {"pearson_r", "pearson_p", "spearman_rho", "spearman_p"}
    two = {k: held[k] for k in ("PH-a05", "PH-a12")}
    assert fo.ood_gain_correlation(two, False).startswith("not computed: 2 held-out cases")
