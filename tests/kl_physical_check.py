#!/usr/bin/env python
"""KL basis physical check (the
"physical check that matters"): sample three beta fields from the reference
KL basis, run each through SpalartAllmarasBeta on a warm-started clone of
PH-a10, confirm all three converge without the solver blowing up, and report
the resulting reattachment lengths to show the prior spans a useful range of
flow behaviour.

Not a pytest file (runs real solves under the shared-machine CPU budget of
at most 4 concurrent processes): run manually with

    source $R/env/activate.sh   # (or activate_ml.sh already covers python)
    source $R/env/activate_ml.sh
    python tests/kl_physical_check.py

after checking `pgrep -c simpleFoam` returns 0.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(FIML_ROOT / "src"))

from fiml.io import read_cell_centres, read_field  # noqa: E402
from fiml.config import load_case_json  # noqa: E402
from fiml.kl import build_basis_full, sample, save_basis  # noqa: E402
from fiml.eki import enable_beta_library, write_scalar_field, BETA_CLIP_DEFAULT  # noqa: E402
from fiml.runner import clone_case, run_batch, set_control_dict_end_time  # noqa: E402
from fiml.metrics import reattachment_length, separation_point, E_U  # noqa: E402

TEMPLATE = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"
WORKDIR = FIML_ROOT / "runs" / "kl_physical_check"
RESTART_TIME = "6000"
END_TIME = 800
SEEDS = [0, 1, 2]

SIGMA = 0.5
ELL_X = 0.5
ELL_Y = 0.25
N_KL = 80
N_LANDMARKS = 3000
BASIS_SEED = 0


def main():
    cfg = load_case_json(TEMPLATE)
    centres = read_cell_centres(TEMPLATE)

    basis = build_basis_full(
        centres, SIGMA, ELL_X, ELL_Y, N_KL,
        periodic_Lx=cfg.Lx, n_landmarks=N_LANDMARKS, seed=BASIS_SEED,
    )
    print(f"KL basis: trace capture fraction = {basis.trace_capture_fraction:.4f}")
    save_basis("PH-a10_reference", basis)

    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    WORKDIR.mkdir(parents=True)

    member_dirs = []
    betas = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        xi = rng.standard_normal(basis.n_kl)
        theta = sample(basis.Phi, basis.lam, xi)
        beta = np.exp(np.clip(theta, BETA_CLIP_DEFAULT[0], BETA_CLIP_DEFAULT[1]))
        betas.append(beta)
        print(f"  seed {s}: theta range [{theta.min():.3f}, {theta.max():.3f}], "
              f"beta range [{beta.min():.3f}, {beta.max():.3f}]")

        mdir = WORKDIR / f"seed{s}"
        clone_case(TEMPLATE, mdir, link_mesh=True,
                   fields=["U", "p", "nuTilda", "nut", "phi"],
                   restart_time=RESTART_TIME)
        shutil.copy(TEMPLATE / "case.json", mdir / "case.json")  # clone_case does not copy it
        enable_beta_library(mdir)
        write_scalar_field(beta, TEMPLATE / "0" / "beta", mdir / "0" / "beta", "beta")
        set_control_dict_end_time(mdir, END_TIME, start_time=0, start_from="startTime")
        member_dirs.append(mdir)

    print(f"running {len(member_dirs)} members, max_workers=3 ...")
    results = run_batch(member_dirs, max_workers=3, timeout_s=1800,
                         extra_libs=("libSpalartAllmarasBeta.so",))

    report = []
    all_ok = True
    for s, mdir, res in zip(SEEDS, member_dirs, results):
        ok = res.converged and not res.diverged
        row = {
            "seed": s,
            "converged": res.converged,
            "diverged": res.diverged,
            "wall_time_s": res.wall_time,
            "exit_code": res.exit_code,
        }
        if ok:
            try:
                x_r = reattachment_length(mdir, time=str(END_TIME))
                x_s = separation_point(mdir, time=str(END_TIME))
                eu = E_U(mdir, time=str(END_TIME))
                row.update(reattachment=x_r, separation=x_s, E_U=eu)
            except Exception as exc:
                ok = False
                row["error"] = str(exc)
        if not ok:
            all_ok = False
        report.append(row)
        print(f"seed {s}: converged={res.converged} diverged={res.diverged} "
              f"wall={res.wall_time:.1f}s " +
              (f"x_r/h={row.get('reattachment', 'NA')} x_s/h={row.get('separation', 'NA')} "
               f"E_U={row.get('E_U', 'NA')}" if ok else f"FAILED: {row.get('error', '')}"))

    out_path = FIML_ROOT / "results" / "kl" / "physical_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "trace_capture_fraction": basis.trace_capture_fraction,
        "seeds": report,
        "all_converged": all_ok,
    }, indent=2))
    print(f"wrote {out_path}")

    if not all_ok:
        print("FAIL: not all three members converged", file=sys.stderr)
        sys.exit(1)
    print("PASS: all three members converged")


if __name__ == "__main__":
    main()
