#!/usr/bin/env python3
"""
tests/test_tbnn.py: TBNN Python-side tests, on real fields.

Data: runs/sparta_verification/A_stock/200 (stock k-omega SST, 200 iterations on the
PH-Re10595 mesh; stored in binary, so an ascii precision-17 copy is prepared once under
runs/tbnn_verify/data_A_stock200, which is exact) and the five hills' reference/TauDNS.

Tests (pytest functions; `python tests/test_tbnn.py` runs them all and writes the measured numbers
to runs/tbnn_verify/test_tbnn.json):
  test_rotation_sign          W = -tau skew(G) is the paper's Omega on a simple shear
  test_basis_identities       T2 symmetric and traceless, T3 traceless, and T4 = (I2/I1) T3 on the
                              real field (see the note in that test: the identity needs the in-plane
                              trace of S to vanish, and the discrete grad(U) is not exactly traceless)
  test_boussinesq_identity    g = (-1, 0, 0) reproduces bSST where the SST limiter is inactive
  test_export_round_trip      torch model against the exported text, float64, real invariants
  test_label_realizability    k_DNS, exclusion counts and eigenvalue bounds on the five TauDNS files
  test_dataset_counts         assemble_dataset plumbing and counts (A_stock state as a stand-in
                              for the not yet converged hill baselines, so only counts are tested)
  test_weights_header         reader rejects malformed files as the C++ reader does
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

R = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(R / "src"))

from fiml import tbnn  # noqa: E402

ASTOCK = R / "runs" / "sparta_verification" / "A_stock"
FIX = R / "runs" / "tbnn_verify" / "data_A_stock200"
HILLS = R / "cases" / "periodic_hills"
RESULTS = {}


def _foam(cmd):
    full = f'cd "$HOME" && source "{R}/env/activate.sh" >/dev/null 2>&1 && {cmd}'
    return subprocess.run(["bash", "-c", full], capture_output=True, text=True, timeout=900)


def fixture():
    """ascii precision-17 copy of A_stock/200 with grad(U); built once."""
    # an empty 0 directory: fiml.io.read_cell_volumes runs writeCellVolumes at time 0
    if (FIX / "200" / "grad(U)").exists():
        (FIX / "0").mkdir(exist_ok=True)
        return FIX
    if FIX.exists():
        shutil.rmtree(FIX)
    (FIX / "constant").mkdir(parents=True)
    (FIX / "0").mkdir()
    shutil.copytree(ASTOCK / "constant" / "polyMesh", FIX / "constant" / "polyMesh")
    for f in ("transportProperties", "turbulenceProperties"):
        shutil.copy(ASTOCK / "constant" / f, FIX / "constant" / f)
    shutil.copytree(ASTOCK / "system", FIX / "system")
    cd = (FIX / "system" / "controlDict").read_text()
    cd = cd.replace("writeFormat     binary;", "writeFormat     ascii;")
    assert "writeFormat     ascii;" in cd and "writePrecision  17;" in cd
    (FIX / "system" / "controlDict").write_text(cd)
    shutil.copytree(ASTOCK / "200", FIX / "200")
    src_case = HILLS / "PH-Re10595"
    if (src_case / "case.json").exists():
        shutil.copy(src_case / "case.json", FIX / "case.json")
    r = _foam(f'foamFormatConvert -case "{FIX}" -time 200')
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    tbnn.ensure_grad_u(FIX, "200")
    return FIX


def _state():
    return tbnn.sst_state(fixture(), "200")


# --------------------------------------------------------------------------- tests
def test_rotation_sign():
    G = np.zeros((1, 3, 3))
    G[0, 1, 0] = 2.0              # U = (2 y, 0, 0): dU_x/dy = 2 -> G_yx = 2
    W = tbnn.tensor_basis(G, np.ones(1))["W"][0]
    # paper: Omega_xy = 0.5 (dU_x/dy - dU_y/dx) = 1
    assert W[0, 1] == 1.0 and W[1, 0] == -1.0
    RESULTS["rotation_sign"] = dict(W_xy=float(W[0, 1]), expected=1.0)


def test_basis_identities():
    st = _state()
    n = st["n"]
    S = st["S"]; G = st["G"]
    T2m = st["S"] @ st["W"] - st["W"] @ st["S"]
    asym = np.abs(T2m - np.transpose(T2m, (0, 2, 1))).max() / np.abs(T2m).max()
    tr2 = np.abs(st["T2"][:, 0] + st["T2"][:, 3] + st["T2"][:, 5]).max() / np.abs(st["T2"]).max()
    tr3 = np.abs(st["T3"][:, 0] + st["T3"][:, 3] + st["T3"][:, 5]).max() / np.abs(st["T3"]).max()
    out = dict(n_cells=n, T2_asymmetry_rel=float(asym), T2_trace_rel=float(tr2), T3_trace_rel=float(tr3))
    # 2-D-ness of the gradient
    out["max_abs_Gz_over_max_abs_G"] = float(max(np.abs(G[:, 2, :]).max(), np.abs(G[:, :, 2]).max()) / np.abs(G).max())
    # in-plane trace of S relative to its magnitude
    trS = S[:, 0, 0] + S[:, 1, 1]
    magS = np.sqrt(np.sum(S ** 2, axis=(1, 2)))
    ok = magS > 0
    out["trace_S_over_magS_max"] = float(np.max(np.abs(trS[ok]) / magS[ok]))
    out["trace_S_over_magS_median"] = float(np.median(np.abs(trS[ok]) / magS[ok]))

    def t4_identity(bas):
        m = bas["I1"] > 1e-12
        pred = (bas["I2"][m] / bas["I1"][m])[:, None] * bas["T3"][m]
        num = np.sqrt(tbnn.frob2(bas["T4"][m] - pred))
        den = np.maximum(np.sqrt(tbnn.frob2(bas["T4"][m])), np.sqrt(tbnn.frob2(pred)))
        rel = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        return dict(n_cells=int(m.sum()), max_rel=float(rel.max()), median_rel=float(np.median(rel)),
                    n_above_1e_10=int((rel > 1e-10).sum()))

    out["T4_identity_raw_gradient"] = t4_identity(st)
    # the same identity with the in-plane trace of symm(G) removed (a 2-D traceless S), which is
    # the condition under which it holds exactly
    Gd = G.copy()
    trG = 0.5 * (G[:, 0, 0] + G[:, 1, 1])
    Gd[:, 0, 0] -= trG
    Gd[:, 1, 1] -= trG
    out["T4_identity_traceless_S"] = t4_identity(tbnn.tensor_basis(Gd, st["omega"]))
    RESULTS["basis_identities"] = out
    print(json.dumps(out, indent=1))
    assert asym < 1e-12 and tr2 < 1e-12 and tr3 < 1e-12
    assert out["T4_identity_traceless_S"]["max_rel"] < 1e-10
    # NOT asserted, reported: the 1e-10 target on the raw gradient


def test_boussinesq_identity():
    st = _state()
    ratio = st["nut"] * st["omega"] / st["k"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "b.txt"
        tbnn.write_boussinesq_weights(p)
        T = np.stack([st["T1"], st["T2"], st["T3"]], axis=1)
        ev = tbnn.eval_tbnn(p, st["I1"], st["I2"], T, clip_realizable=False)
        ev_clip = tbnn.eval_tbnn(p, st["I1"], st["I2"], T, clip_realizable=True)
    d = np.sqrt(tbnn.frob2(ev["b"] - st["bSST"]))
    ref = np.sqrt(tbnn.frob2(st["bSST"]))
    out = dict(n_cells=st["n"], ratio_min=float(ratio.min()), ratio_max=float(ratio.max()),
               realizability_clip_cells_if_on=int(ev_clip["n_real_clipped"]))
    for tol in (1e-12, 1e-6):
        m = (np.abs(ratio - 1.0) <= tol) & (ref > 0)
        rel = d[m] / ref[m]
        out[f"inactive_tol{tol:g}"] = dict(n_cells=int(m.sum()), max_rel=float(rel.max()),
                                           max_abs=float(d[m].max()))
    lim = ratio < 1.0 - 1e-6
    out["limiter_active"] = dict(n_cells=int(lim.sum()),
                                 max_abs_diff=float(d[lim].max()) if lim.any() else 0.0,
                                 median_rel=float(np.median(d[lim] / np.maximum(ref[lim], 1e-300))) if lim.any() else 0.0)
    RESULTS["boussinesq_identity"] = out
    print(json.dumps(out, indent=1))
    assert out["inactive_tol1e-12"]["n_cells"] > 0
    assert out["inactive_tol1e-12"]["max_rel"] < 1e-10


def test_export_round_trip():
    st = _state()
    X = np.stack([st["I1"], st["I2"]], axis=1)
    T = np.stack([st["T1"], st["T2"], st["T3"]], axis=1)
    std = tbnn.standardisation(X[:, 0], X[:, 1], T)
    import torch
    torch.manual_seed(7)
    model = tbnn.build_tbnn_class()()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "exported.txt"
        sha = tbnn.export_tbnn_weights(model, p, std["mu"], std["sigma"], std["s"])
        err = tbnn.check_export(model, p, X, T, std["mu"], std["sigma"], std["s"])
    RESULTS["export_round_trip"] = dict(max_abs=err, sha256=sha, mu=std["mu"].tolist(),
                                        sigma=std["sigma"].tolist(), s=std["s"].tolist())
    print("export round trip max abs", err)
    assert err < 1e-6


def test_label_realizability():
    out = {}
    for c in tbnn.ALL_HILLS:
        d = tbnn.dns_anisotropy(HILLS / c)
        rv = tbnn.realizability_violations(d["b"][d["valid"]])
        trace = np.abs(d["b"][:, 0] + d["b"][:, 3] + d["b"][:, 5])[d["valid"]].max()
        out[c] = dict(n_cells=d["n_cells"], n_excluded=d["n_excluded"], n_k_nonpositive=d["n_k_nonpositive"],
                      k_max=d["k_max"], eig_below=rv["n_below"], eig_above=rv["n_above"],
                      min_eig=rv["min_eig"], max_eig=rv["max_eig"], max_abs_trace=float(trace),
                      max_abs_bxz=float(np.abs(d["b"][:, 2]).max()), max_abs_byz=float(np.abs(d["b"][:, 4]).max()))
        assert rv["n_below"] == 0 and rv["n_above"] == 0, c
        assert trace < 1e-12
    RESULTS["label_realizability"] = out
    print(json.dumps(out, indent=1))


def test_dataset_counts():
    fx = fixture()
    entries = [dict(name=c, sst_case=str(fx), time="200", dns_case=str(HILLS / c)) for c in tbnn.TRAINING_HILLS]
    data = tbnn.assemble_dataset(entries)
    expect = sum(int(tbnn.dns_anisotropy(HILLS / c)["valid"].sum()) for c in tbnn.TRAINING_HILLS)
    assert data["X"].shape == (expect, 2)
    assert data["T"].shape == (expect, 3, 6) and data["Y"].shape == (expect, 6)
    assert np.all(np.isfinite(data["mu"])) and np.all(data["sigma"] > 0) and np.all(np.isfinite(data["s"]))
    RESULTS["dataset_counts"] = dict(n_pooled=expect, per_case={k: dict(n_used=v["n_used"], n_excluded=v["n_excluded"])
                                                                for k, v in data["per_case"].items()},
                                     cap=data["cap"], note="A_stock state stands in for the SST baselines: counts only")


def test_weights_header():
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "g.txt"
        tbnn.write_random_weights(good, seed=11)
        txt = good.read_text()
        cases = {
            "bad_magic": txt.replace("TBNN 1", "TBNN 2", 1),
            "bad_activation": txt.replace("leakyrelu", "relu6", 1),
            "nan_value": txt.replace(txt.split("\n")[2].split()[0], "nan", 1),
            "trailing": txt + "1.0\n",
            "truncated": "\n".join(txt.split("\n")[:-3]) + "\n",
        }
        rejected = {}
        for name, body in cases.items():
            p = Path(td) / f"{name}.txt"
            p.write_text(body)
            try:
                tbnn.read_tbnn_weights(p)
                rejected[name] = False
            except (ValueError, IndexError):
                rejected[name] = True
        w = tbnn.read_tbnn_weights(good)
        assert w.n_inv == 2 and w.n_basis == 3 and len(w.layers) == 3
    RESULTS["weights_header"] = rejected
    assert all(rejected.values()), rejected


def main():
    tests = [test_rotation_sign, test_weights_header, test_label_realizability, test_basis_identities,
             test_boussinesq_identity, test_export_round_trip, test_dataset_counts]
    failed = []
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed.append(t.__name__)
            print(f"FAIL {t.__name__}: {type(exc).__name__}: {exc}")
    RESULTS["failed"] = failed
    outp = R / "runs" / "tbnn_verify" / "test_tbnn.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(RESULTS, indent=2, default=float))
    print(f"{len(tests) - len(failed)} of {len(tests)} passed; numbers in {outp}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
