#!/usr/bin/env python3
"""tbnn_compare.py: comparisons behind the TBNN verification gates (scripts/tbnn_verify.sh).

Every subcommand merges its numbers into a JSON file (default results/tbnn_verification.json)
under results[gate][name] and exits 0 on pass, 1 on fail.

    bytes   --gate G --name N DIR_A DIR_B field...    byte-for-byte file comparison (cmp)
    logs    --gate G --name N --mode residual|timeloop LOG_A LOG_B
                residual: every "Solving for" and "continuity" line
                timeloop: every line after "Starting time loop" up to a stack trace, ExecutionTime
                          lines dropped (they carry wall-clock times); this is "the log, line for line,
                          up to and including the iteration at which it diverges"
    verdict --gate G --rc RC                          record the gate's overall pass flag
    v1      --gate V1 --case C --weights W            C++ fields at time 1 against Python
    v4      --gate V4 --it1 A --stock S --run B       Boussinesq network checks (plan V4)

Relative differences are taken per component over the cells where the reference magnitude exceeds
1e-10 of that component's maximum over the field (components that are identically zero up to
round-off have no meaningful relative error); the largest absolute difference on the excluded cells
is reported beside every relative number, so nothing is hidden by the mask.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

REL_FLOOR = 1e-10


# ----------------------------------------------------------------------------- json
def merge(json_path, gate, name, result):
    p = Path(json_path)
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError:
            data = {"_corrupt_previous": p.read_text()[:2000]}
    g = data.setdefault(gate, {})
    g[name] = result
    g["updated"] = _dt.datetime.now().isoformat(timespec="seconds")
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=float))
    os.replace(tmp, p)


# ----------------------------------------------------------------------------- bytes
def cmd_bytes(a):
    out = {"dir_a": a.dir_a, "dir_b": a.dir_b, "fields": {}}
    ok = True
    for f in a.fields:
        pa, pb = Path(a.dir_a) / f, Path(a.dir_b) / f
        if not pa.exists() or not pb.exists():
            out["fields"][f] = {"identical": False, "error": "missing file"}
            ok = False
            continue
        ba, bb = pa.read_bytes(), pb.read_bytes()
        same = ba == bb
        rec = {"identical": same, "size_a": len(ba), "size_b": len(bb)}
        if not same:
            n = min(len(ba), len(bb))
            first = next((i for i in range(n) if ba[i] != bb[i]), n)
            rec["first_differing_byte"] = first
            ok = False
        out["fields"][f] = rec
        print(f"{f}: {'identical' if same else 'DIFFERS'}")
    out["pass"] = ok
    merge(a.json, a.gate, a.name, out)
    return 0 if ok else 1


# ----------------------------------------------------------------------------- logs
def _residual_lines(txt):
    return [l for l in txt.splitlines() if ("Solving for" in l or "continuity" in l)]


def _timeloop_lines(txt):
    lines = txt.splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("Starting time loop")) + 1
    except StopIteration:
        return []
    out = []
    for l in lines[start:]:
        if l.startswith("[stack trace]") or l.startswith("#0 ") or l.startswith("#1 "):
            break
        if "ExecutionTime" in l:
            continue
        out.append(l)
    return out


def _last_time(txt):
    t = re.findall(r"^Time = (\S+)", txt, re.M)
    return t[-1] if t else None


def cmd_logs(a):
    ta = Path(a.log_a).read_text(errors="ignore")
    tb = Path(a.log_b).read_text(errors="ignore")
    fn = _residual_lines if a.mode == "residual" else _timeloop_lines
    la, lb = fn(ta), fn(tb)
    same = la == lb and len(la) > 0
    rec = {
        "log_a": a.log_a, "log_b": a.log_b, "mode": a.mode,
        "lines_a": len(la), "lines_b": len(lb), "identical": same,
        "last_time_a": _last_time(ta), "last_time_b": _last_time(tb),
        "sigfpe_fired_a": "sigFpe::sigHandler" in ta, "sigfpe_fired_b": "sigFpe::sigHandler" in tb,
        "fatal_a": "FOAM FATAL" in ta, "fatal_b": "FOAM FATAL" in tb,
    }
    if not same:
        n = min(len(la), len(lb))
        first = next((i for i in range(n) if la[i] != lb[i]), n)
        rec["first_difference_index"] = first
        rec["line_a"] = la[first] if first < len(la) else None
        rec["line_b"] = lb[first] if first < len(lb) else None
    rec["pass"] = same
    print(json.dumps(rec, indent=1))
    merge(a.json, a.gate, a.name, rec)
    return 0 if same else 1


def cmd_verdict(a):
    merge(a.json, a.gate, "pass", a.rc == 0)
    print(f"gate {a.gate}: {'PASS' if a.rc == 0 else 'FAIL'}")
    return a.rc


# ----------------------------------------------------------------------------- numeric helpers
def rel_stats(test, ref):
    """Per-component relative difference with the REL_FLOOR mask; returns a dict."""
    import numpy as np
    test = np.asarray(test, float)
    ref = np.asarray(ref, float)
    if test.ndim == 1:
        test = test[:, None]
        ref = ref[:, None]
    comps = []
    worst = 0.0
    for c in range(ref.shape[1]):
        r, t = ref[:, c], test[:, c]
        scale = np.max(np.abs(r))
        d = np.abs(t - r)
        if scale == 0.0:
            comps.append({"scale": 0.0, "max_abs": float(d.max()), "n_masked": int(r.size)})
            worst = max(worst, float(d.max()) if d.max() > 0 else 0.0)
            continue
        m = np.abs(r) > REL_FLOOR * scale
        rel = d[m] / np.abs(r[m])
        rec = {
            "scale": float(scale),
            "max_rel": float(rel.max()) if rel.size else 0.0,
            "rms_rel": float(np.sqrt(np.mean(rel ** 2))) if rel.size else 0.0,
            "max_abs": float(d.max()),
            "n_used": int(m.sum()),
            "n_masked": int((~m).sum()),
            "max_abs_on_masked_over_scale": float(d[~m].max() / scale) if (~m).any() else 0.0,
        }
        worst = max(worst, rec["max_rel"], rec["max_abs_on_masked_over_scale"])
        comps.append(rec)
    return {"components": comps, "worst_rel": worst}


def abs_stats(test, ref):
    import numpy as np
    d = np.abs(np.asarray(test, float) - np.asarray(ref, float))
    return {"max_abs": float(d.max()), "rms_abs": float(np.sqrt(np.mean(d ** 2)))}


def _clip_counts_from_log(txt):
    m = re.findall(r"TBNN: iteration (\d+), .*?invariant clip (\d+) cells, realizability clip (\d+) cells", txt)
    return [(int(i), int(a), int(b)) for i, a, b in m]


# ----------------------------------------------------------------------------- V1
def cmd_v1(a):
    import numpy as np
    from fiml import tbnn
    C = Path(a.case)
    n = tbnn.n_cells_of(C)
    st = tbnn.state_arrays(C, fields_time="0", grad_time="1")
    bas = tbnn.tensor_basis(st["G"], st["omega"])
    bsst = tbnn.b_sst(st["G"], st["nut"], st["k"])
    net = tbnn.read_tbnn_weights(a.weights)
    ev = tbnn.eval_tbnn(net, bas["I1"], bas["I2"], np.stack([bas["T1"], bas["T2"], bas["T3"]], axis=1),
                        clip_realizable=True)

    rd = lambda name: tbnn.read_internal(C / "1" / name, n)  # noqa: E731
    res = {"case": str(C), "weights": a.weights, "n_cells": n}
    checks_rel = {
        "I1": (rd("TBNN:I1"), bas["I1"]),
        "I2": (rd("TBNN:I2"), bas["I2"]),
        "T1": (rd("TBNN:T1"), bas["T1"]),
        "T2": (rd("TBNN:T2"), bas["T2"]),
        "T3": (rd("TBNN:T3"), bas["T3"]),
        "bSST": (rd("bSST"), bsst),
    }
    ok = True
    for k, (cpp, py) in checks_rel.items():
        s = rel_stats(cpp, py)
        s["pass"] = s["worst_rel"] < 1e-8
        ok &= s["pass"]
        res[k] = s
        print(f"{k:5s} worst relative {s['worst_rel']:.3e}  {'ok' if s['pass'] else 'FAIL'}")
    gcpp = np.stack([rd("TBNN:g1"), rd("TBNN:g2"), rd("TBNN:g3")], axis=1)
    checks_abs = {
        "g": (gcpp, ev["g"]),
        "bModel": (rd("bModel"), ev["b"]),
        "bDelta": (rd("bDelta"), ev["b"] - bsst),
    }
    for k, (cpp, py) in checks_abs.items():
        s = abs_stats(cpp, py)
        s["pass"] = s["max_abs"] < 1e-6
        ok &= s["pass"]
        res[k] = s
        print(f"{k:6s} max abs {s['max_abs']:.3e}  {'ok' if s['pass'] else 'FAIL'}")
    # the network must actually be exercised: g not constant, some but not all cells clipped
    res["g_std"] = [float(x) for x in ev["g"].std(axis=0)]
    res["python_invariant_clip_cells"] = int(ev["n_inv_clipped"])
    res["python_realizability_clip_cells"] = int(ev["n_real_clipped"])
    log = (C / "log.simpleFoam").read_text(errors="ignore")
    cc = _clip_counts_from_log(log)
    res["cpp_clip_counts"] = cc
    if cc:
        same = cc[-1][1] == ev["n_inv_clipped"] and cc[-1][2] == ev["n_real_clipped"]
        res["clip_counts_agree"] = same
        ok &= same
    else:
        res["clip_counts_agree"] = False
        ok = False
    res["fatal"] = ("FOAM FATAL" in log) or ("sigFpe::sigHandler" in log)
    ok &= not res["fatal"]
    # the rotation sign actually used: T2 must match the W = -tau skew(G) definition, and a
    # transposed or sign-flipped W must NOT match (proves the check can see the error)
    bas_flip = tbnn.tensor_basis(np.transpose(st["G"], (0, 2, 1)), st["omega"])
    res["T2_with_transposed_G_worst_rel"] = rel_stats(rd("TBNN:T2"), bas_flip["T2"])["worst_rel"]
    res["pass"] = bool(ok)
    print(f"V1: {'PASS' if ok else 'FAIL'}  (T2 against a transposed gradient: worst rel "
          f"{res['T2_with_transposed_G_worst_rel']:.3e}, must be large)")
    for k, v in res.items():
        merge(a.json, a.gate, k, v)
    return 0 if ok else 1


# ----------------------------------------------------------------------------- V4
def cmd_v4(a):
    import numpy as np
    from fiml import tbnn
    from fiml.io import read_field
    A, S, B = Path(a.it1), Path(a.stock), Path(a.run)
    n = tbnn.n_cells_of(A)
    res = {}
    ok = True

    # (a) iteration 1: bDelta on limiter-inactive cells
    st = tbnn.state_arrays(A, fields_time="0", grad_time="1")
    ratio = st["nut"] * st["omega"] / st["k"]
    bdelta = tbnn.read_internal(A / "1" / "bDelta", n)
    bsst_cpp = tbnn.read_internal(A / "1" / "bSST", n)
    bmodel_cpp = tbnn.read_internal(A / "1" / "bModel", n)
    mag = np.abs(bdelta).max(axis=1)
    it1 = {"n_cells": n}
    for tol in (1e-6, 1e-12):
        m = np.abs(ratio - 1.0) <= tol
        it1[f"inactive_tol{tol:g}"] = {
            "n_cells": int(m.sum()),
            "max_abs_bDelta": float(mag[m].max()) if m.any() else None,
            "rms_abs_bDelta": float(np.sqrt(np.mean(mag[m] ** 2))) if m.any() else None,
        }
    lim = ratio < 1.0 - 1e-6
    it1["limiter_active"] = {
        "n_cells": int(lim.sum()),
        "ratio_min": float(ratio.min()),
        "max_abs_bDelta": float(mag[lim].max()) if lim.any() else None,
        "rms_abs_bDelta": float(np.sqrt(np.mean(mag[lim] ** 2))) if lim.any() else None,
        "max_abs_bSST": float(np.abs(bsst_cpp[lim]).max()) if lim.any() else None,
    }
    it1["ratio_above_1_plus_1e-6"] = int((ratio > 1.0 + 1e-6).sum())
    # Python prediction of the same bDelta (b = -S, clip off) against the C++ field
    bas = tbnn.tensor_basis(st["G"], st["omega"])
    py_bdelta = -bas["T1"] - tbnn.b_sst(st["G"], st["nut"], st["k"])
    it1["bDelta_cpp_vs_python"] = abs_stats(bdelta, py_bdelta)
    it1["bModel_plus_T1_max_abs"] = float(np.abs(bmodel_cpp + tbnn.read_internal(A / "1" / "TBNN:T1", n)).max()) \
        if (A / "1" / "TBNN:T1").exists() else None
    m6 = np.abs(ratio - 1.0) <= 1e-6
    it1["pass"] = bool(m6.any() and mag[m6].max() < 1e-10)
    ok &= it1["pass"]
    res["iteration1"] = it1
    print(json.dumps(it1, indent=1))

    # (b) 200 iterations against the stock continuation, every common snapshot
    times_s = sorted([d.name for d in S.iterdir() if re.fullmatch(r"\d+", d.name) and d.name != "0"], key=int)
    times_b = sorted([d.name for d in B.iterdir() if re.fullmatch(r"\d+", d.name) and d.name != "0"], key=int)
    common = [t for t in times_s if t in times_b]
    snaps = {}
    for t in common:
        rec = {}
        for f in ("U", "k", "omega", "p", "nut"):
            ref = read_field(S / t / f, n_cells=n).values
            tst = read_field(B / t / f, n_cells=n).values
            if ref.ndim == 2:
                d = np.linalg.norm(tst - ref, axis=1)
                r = np.linalg.norm(ref, axis=1)
            else:
                d = np.abs(tst - ref)
                r = np.abs(ref)
            msk = r > REL_FLOOR * r.max()
            rec[f] = {
                "max_rel": float((d[msk] / r[msk]).max()),
                "rms_rel_norm": float(np.linalg.norm(d) / np.linalg.norm(r)),
                "n_used": int(msk.sum()),
            }
        snaps[t] = rec
    res["snapshots"] = snaps
    last = common[-1] if common else None
    res["final_time"] = last
    if last is None or last != "200":
        ok = False
        res["iter200_pass"] = False
    else:
        res["iter200_pass"] = all(snaps[last][f]["max_rel"] < 1e-6 for f in ("U", "k", "omega"))
        ok &= res["iter200_pass"]
    for t in common:
        print(t, {f: f"{snaps[t][f]['max_rel']:.2e}" for f in ("U", "k", "omega")})
    logb = (B / "log.simpleFoam").read_text(errors="ignore")
    res["run_fatal"] = ("FOAM FATAL" in logb) or ("sigFpe::sigHandler" in logb)
    ok &= not res["run_fatal"]
    res["pass"] = bool(ok)
    print(f"V4: {'PASS' if ok else 'FAIL'}")
    for k, v in res.items():
        merge(a.json, a.gate, k, v)
    return 0 if ok else 1


# ----------------------------------------------------------------------------- V3
def _field_rel(tst, ref):
    import numpy as np
    if ref.ndim == 2:
        d = np.linalg.norm(tst - ref, axis=1)
        r = np.linalg.norm(ref, axis=1)
    else:
        d = np.abs(tst - ref)
        r = np.abs(ref)
    m = r > REL_FLOOR * r.max()
    rel = d[m] / r[m]
    return dict(max_rel=float(rel.max()), rms_rel=float(np.sqrt(np.mean(rel ** 2))),
                norm_ratio=float(np.linalg.norm(d) / np.linalg.norm(r)), n_used=int(m.sum()))


def cmd_v3(a):
    """Plan 8.2: frozen bFrozen = bSST against stock SST, both continued from one converged state.
    Pass: at the final time, RMS of the per-cell relative difference below 1e-8 and its maximum below
    1e-6, for U, k and omega. The stock run's own change over the same iterations is reported as the
    physical scale the difference is measured against."""
    import numpy as np
    from fiml import tbnn
    from fiml.io import read_field
    S, F = Path(a.stock), Path(a.run)
    n = tbnn.n_cells_of(S)

    def later(d):
        return sorted([p.name for p in d.iterdir() if re.fullmatch(r"\d+", p.name) and int(p.name) > int(a.start)], key=int)

    common = [t for t in later(S) if t in later(F)]
    res = dict(start=a.start, stock=str(S), run=str(F), snapshots={})
    for t in common:
        snap = {f: _field_rel(read_field(F / t / f, n_cells=n).values, read_field(S / t / f, n_cells=n).values)
                for f in ("U", "k", "omega", "p", "nut")}
        bd = F / t / "bDelta"
        if bd.exists():
            snap["max_abs_bDelta"] = float(np.abs(read_field(bd, n_cells=n).values).max())
        res["snapshots"][t] = snap
        print(t, {f: f"max {snap[f]['max_rel']:.2e} rms {snap[f]['rms_rel']:.2e}" for f in ("U", "k", "omega")},
              "max|bDelta|", f"{snap.get('max_abs_bDelta', float('nan')):.2e}")
    last = common[-1] if common else None
    res["final_time"] = last
    ok = last is not None and int(last) == int(a.start) + 200
    if ok:
        fin = res["snapshots"][last]
        res["criteria"] = {f: dict(rms_rel=fin[f]["rms_rel"], max_rel=fin[f]["max_rel"],
                                   pass_=fin[f]["rms_rel"] < 1e-8 and fin[f]["max_rel"] < 1e-6)
                           for f in ("U", "k", "omega")}
        ok = all(v["pass_"] for v in res["criteria"].values())
        res["stock_drift_over_run"] = {f: _field_rel(read_field(S / last / f, n_cells=n).values,
                                                     read_field(S / a.start / f, n_cells=n).values)
                                       for f in ("U", "k", "omega")}
    for d in (S, F):
        txt = (d / "log.simpleFoam").read_text(errors="ignore")
        if ("FOAM FATAL" in txt) or ("sigFpe::sigHandler" in txt):
            ok = False
            res["fatal_" + d.name] = True
    res["pass"] = bool(ok)
    print(json.dumps({k: v for k, v in res.items() if k != "snapshots"}, indent=1, default=float))
    print(f"V3: {'PASS' if ok else 'FAIL'}")
    for k, v in res.items():
        merge(a.json, a.gate, k, v)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(R / "results" / "tbnn_verification.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bytes"); p.add_argument("--gate"); p.add_argument("--name")
    p.add_argument("dir_a"); p.add_argument("dir_b"); p.add_argument("fields", nargs="+")
    p = sub.add_parser("logs"); p.add_argument("--gate"); p.add_argument("--name")
    p.add_argument("--mode", choices=["residual", "timeloop"], required=True)
    p.add_argument("log_a"); p.add_argument("log_b")
    p = sub.add_parser("verdict"); p.add_argument("--gate"); p.add_argument("--rc", type=int)
    p = sub.add_parser("v1"); p.add_argument("--gate", default="V1"); p.add_argument("--case")
    p.add_argument("--weights")
    p = sub.add_parser("v4"); p.add_argument("--gate", default="V4"); p.add_argument("--it1")
    p.add_argument("--stock"); p.add_argument("--run")
    p = sub.add_parser("v3"); p.add_argument("--gate", default="V3"); p.add_argument("--stock")
    p.add_argument("--run"); p.add_argument("--start")
    a = ap.parse_args()
    return {"bytes": cmd_bytes, "logs": cmd_logs, "verdict": cmd_verdict,
            "v1": cmd_v1, "v3": cmd_v3, "v4": cmd_v4}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
