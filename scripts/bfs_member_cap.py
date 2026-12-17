#!/usr/bin/env python3
"""How converged must a backward-facing-step ensemble member be?

    python scripts/bfs_member_cap.py [--write-caps]
    python scripts/bfs_member_cap.py --dry          # build both member cases, no solver

The step analogue of the hill measurements (observation convergence, chained restarts). The hills' caps (2000 from the baseline,
900 chained) were measured on a 9 h periodic domain; the step has a
180 H open domain through which a perturbation convects out, so the caps are
measured here rather than inherited.

  A  one KL prior sample (sigma 0.5, xi seed 1, the 40 loaded modes of the window
     basis) restarted from the baseline, 5000 iterations, fields written every 250;
  B  a second prior sample (xi seed 2) restarted from A's 5000 state (a chained
     restart), the same 5000 iterations and writes.

At every write the observation vector g_t (fiml.bfs operator, U_ref fixed) is
compared with the run's own 5000 state, per block (u, v, Cf) in units of that
block's sigma: max and RMS over the entries. residualControl is disabled in both
runs so each runs the full 5000 iterations.

Cap rule (fixed before the measurement): the smallest write time after
which every block's max deviation stays below 0.01 sigma, rounded up to the next
250; from-baseline cap from A, chained cap from B. `--write-caps` writes them into
cases/bfs/BFS/case.json as `end_time` and `chained_end_time` (atomic replace).

Core budget: each solve starts only when at most five simpleFoam processes run,
one solve at a time, nice 19. Output: results/bfs_obs_convergence.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

R = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(R / "src"))

from fiml.config import load_case_json, resolve_case_dir  # noqa: E402
from fiml.io import read_cell_centres  # noqa: E402
from fiml.kl import save_basis, load_basis  # noqa: E402
from fiml.eki import enable_beta_library, write_scalar_field, theta_from_xi, beta_from_theta  # noqa: E402
from fiml.runner import clone_case, set_control_dict_end_time, _parse_log  # noqa: E402
from fiml import bfs as fbfs  # noqa: E402

N_KL = 40
THRESH = 0.01


def solvers_running() -> int:
    r = subprocess.run(["pgrep", "-c", "-x", "simpleFoam"], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


def disable_residual_control(case: Path) -> None:
    p = case / "system" / "fvSolution"
    text = p.read_text()
    m = re.search(r"residualControl\s*\{", text)
    if not m:
        return
    i0 = m.end() - 1
    depth, k = 0, i0
    for k in range(i0, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                break
    block = re.sub(r"([\w\"().|*]+\s+)[0-9.eE+-]+\s*;", r"\g<1>0;", text[i0:k])
    p.write_text(text[:i0] + block + text[k:])
    if re.search(r"[1-9][0-9.]*e-?[0-9]+\s*;", p.read_text()[i0:i0 + len(block)]):
        raise RuntimeError(f"{p}: residualControl not disabled")


def prepare(src_case: Path, src_time: str, dest: Path, beta: np.ndarray, template_beta: Path,
            iters: int, every: int) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    clone_case(src_case, dest, link_mesh=True, fields=["U", "p", "nuTilda", "nut", "phi"],
               restart_time=src_time)
    shutil.copy(template_beta.parent.parent / "case.json", dest / "case.json")
    enable_beta_library(dest)
    write_scalar_field(beta, template_beta, dest / "0" / "beta", "beta")
    set_control_dict_end_time(dest, iters, start_time=0, start_from="startTime")
    cd = dest / "system" / "controlDict"
    text = re.sub(r"writeInterval\s+[0-9.eE+-]+;", f"writeInterval   {every};", cd.read_text(), count=1)
    text = re.sub(r"purgeWrite\s+[0-9]+;", "purgeWrite      0;", text, count=1)
    cd.write_text(text)
    if not re.search(rf"writeInterval\s+{every}\s*;", cd.read_text()):
        raise RuntimeError(f"{cd}: writeInterval edit did not land")
    disable_residual_control(dest)


def solve(case: Path, timeout_s: int) -> dict:
    while solvers_running() > 5:
        print(f"[{time.strftime('%H:%M:%S')}] six simpleFoam running, waiting", flush=True)
        time.sleep(60)
    cmd = ('cd "$HOME" && source %s/env/activate.sh >/dev/null 2>&1 && '
           'exec nice -n 19 simpleFoam -case "%s" -lib libSpalartAllmarasBeta.so' % (R, case))
    t0 = time.time()
    with open(case / "log.simpleFoam", "w") as log:
        p = subprocess.run(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s)
    wall = time.time() - t0
    parsed = _parse_log((case / "log.simpleFoam").read_text(errors="replace"))
    return dict(exit=p.returncode, wall_s=wall, iterations=parsed["iterations"],
                fatal=parsed["has_fatal"], nonfinite=parsed["has_nonfinite"],
                continuity=parsed["continuity_error"], n_bounding=parsed["n_bounding"],
                final_residuals=parsed["final_residuals"])


def measure(case: Path, op, iters: int, every: int) -> dict:
    times = list(range(every, iters + 1, every))
    g = {t: op.extract(case, str(t)) for t in times}
    ref = g[iters]
    blocks = op.blocks()
    rows = []
    for t in times:
        dev = (g[t] - ref) / op.sigma
        row = dict(time=t)
        for k, s in blocks.items():
            row[k + "_max"] = float(np.max(np.abs(dev[s])))
            row[k + "_rms"] = float(np.sqrt(np.mean(dev[s] ** 2)))
        row["x_r"] = fbfs.bfs_reattachment(case, str(t))["x_r"]
        rows.append(row)
    cap = None
    for i, row in enumerate(rows):
        if all(all(r[k + "_max"] < THRESH for k in blocks) for r in rows[i:]):
            cap = row["time"]
            break
    cap = int(np.ceil(cap / 250.0) * 250) if cap is not None else None
    return dict(snapshots=rows, cap=cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None, help="case directory (default cases/bfs/BFS)")
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--workdir", default=str(R / "runs" / "bfs_member_cap"))
    ap.add_argument("--out", default=str(R / "results" / "bfs_obs_convergence.json"))
    ap.add_argument("--timeout", type=int, default=4 * 3600)
    ap.add_argument("--dry", action="store_true", help="prepare both member cases only")
    ap.add_argument("--write-caps", action="store_true")
    a = ap.parse_args()

    case = Path(a.case) if a.case else resolve_case_dir("BFS")
    cfg = load_case_json(case)
    if not cfg.is_bfs:
        raise SystemExit(f"{case}: case.json does not declare geometry bfs")
    base = cfg.baseline_time
    d, sigma, op = fbfs.build_bfs_observation(case, base, u_ref=cfg.u_ref)
    C = read_cell_centres(case)
    try:
        basis = load_basis("BFS_inversion", N_KL)
        if basis.window_idx is None or basis.Phi.shape[0] != C.shape[0]:
            raise FileNotFoundError
    except FileNotFoundError:
        emb, _ = fbfs.build_window_basis(C, cfg.window)
        save_basis("BFS_inversion", emb)
        basis = load_basis("BFS_inversion", N_KL)
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    betas = {}
    for label, seed in (("A", 1), ("B", 2)):
        xi = np.random.default_rng(seed).standard_normal(N_KL)
        betas[label] = beta_from_theta(theta_from_xi(basis.Phi, basis.lam, xi))
    out = dict(case=str(case), baseline_time=base, u_ref=op.u_ref, iters=a.iters, every=a.every,
               threshold_sigma=THRESH, n_kl=N_KL, sigma=dict(u=float(sigma[0]), cf=float(sigma[-1])),
               beta_range={k: [float(v.min()), float(v.max())] for k, v in betas.items()},
               rule="smallest write time after which every block max |g_t - g_end|/sigma < 0.01, "
                    "rounded up to 250; A from the baseline, B chained from A's end state")

    A = work / "A_from_baseline"
    prepare(case, base, A, betas["A"], case / "0" / "beta", a.iters, a.every)
    if a.dry:
        B = work / "B_chained"
        prepare(A, "0", B, betas["B"], case / "0" / "beta", a.iters, a.every)
        out["dry"] = True
        print(json.dumps(out, indent=2))
        return 0
    out["A_run"] = solve(A, a.timeout)
    if out["A_run"]["exit"] != 0 or out["A_run"]["fatal"] or not (A / str(a.iters) / "U").exists():
        Path(a.out).write_text(json.dumps(out, indent=2))
        raise SystemExit("run A failed; see %s/log.simpleFoam" % A)
    out["A"] = measure(A, op, a.iters, a.every)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("A cap:", out["A"]["cap"], flush=True)

    B = work / "B_chained"
    prepare(A, str(a.iters), B, betas["B"], case / "0" / "beta", a.iters, a.every)
    out["B_run"] = solve(B, a.timeout)
    if out["B_run"]["exit"] != 0 or out["B_run"]["fatal"] or not (B / str(a.iters) / "U").exists():
        Path(a.out).write_text(json.dumps(out, indent=2))
        raise SystemExit("run B failed; see %s/log.simpleFoam" % B)
    out["B"] = measure(B, op, a.iters, a.every)
    out["caps"] = dict(end_time=out["A"]["cap"], chained_end_time=out["B"]["cap"])
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("caps:", out["caps"], flush=True)

    if a.write_caps:
        if None in out["caps"].values():
            raise SystemExit("a cap is undefined; case.json left unchanged")
        raw = json.loads((case / "case.json").read_text())
        raw["end_time"] = int(out["caps"]["end_time"])
        raw["chained_end_time"] = int(out["caps"]["chained_end_time"])
        raw["caps_source"] = str(a.out)
        tmp = case / "case.json.tmp"
        tmp.write_text(json.dumps(raw, indent=2))
        os.replace(tmp, case / "case.json")
        print("wrote caps into", case / "case.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
