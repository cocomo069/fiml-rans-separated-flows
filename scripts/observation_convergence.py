#!/usr/bin/env python3
"""Set the ensemble-member iteration cap from observation convergence.

The residual is the wrong thing to target. What the inversion consumes is the
observation vector, and what it needs is that the vector be a deterministic
function of the correction field to a precision well below the observation noise.
Chasing a residual of 1e-7 because that is what the baseline uses costs thousands
of iterations per member and buys nothing once the velocity field has stopped
moving at the scale the data can see.

This runs one perturbed member from a warm start, writing often, then measures how
far the velocity field at each intermediate time is from the final one, expressed
as a fraction of the observation standard deviation sigma_obs = 0.05 * U_crest.
The cap is then the iteration count at which that ratio is comfortably small,
taken here as 1 percent of sigma_obs, which is two orders of magnitude below the
noise the inversion already accounts for.
"""

import argparse
import json
import os
import shutil
import subprocess

import numpy as np

from fiml import io as fio
from fiml import kl as fkl
from fiml import metrics
from fiml.runner import clone_case, run_case

BASE = os.path.expanduser("~/fiml/cases/periodic_hills/PH-a10")
WORK = os.path.join(os.environ.get("FIML_RUN", os.path.join(os.environ.get("FIML_ROOT", "."), "runs")), "obs_convergence")
LIB = "libSpalartAllmarasBeta.so"
ACT = os.path.expanduser("~/fiml/env/activate.sh")


def foam_set(case, dict_rel, entry, value):
    cmd = ('source "%s" > /dev/null 2>&1; cd "$HOME"; '
           'foamDictionary "%s/%s" -entry %s -set "%s"'
           % (ACT, case, dict_rel, entry, value))
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("foamDictionary failed: %s %s\n%s"
                           % (dict_rel, entry, r.stderr[:300]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--write-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-kl", type=int, default=40)
    ap.add_argument("--core", type=int, default=0)
    args = ap.parse_args()

    warm = fio.latest_time(BASE)
    dst = os.path.join(WORK, "member")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(WORK, exist_ok=True)
    clone_case(BASE, dst, link_mesh=True)
    shutil.copy2(os.path.join(BASE, "case.json"), os.path.join(dst, "case.json"))

    for f in ("U", "p", "nuTilda", "nut"):
        s = os.path.join(BASE, warm, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(dst, "0", f))

    basis = fkl.load_basis("PH-a10_reference", args.n_kl)
    rng = np.random.default_rng(args.seed)
    theta = fkl.sample(basis.Phi, basis.lam, rng.standard_normal(basis.Phi.shape[1]))
    beta = np.exp(np.clip(theta, -2.3, 2.3))
    tmpl = fio.read_field(os.path.join(BASE, "0", "beta"), n_cells=len(beta))
    fio.write_field(os.path.join(dst, "0", "beta"), "beta", beta,
                    tmpl.boundary_text, [0, 0, 0, 0, 0, 0, 0], "volScalarField", "0")
    print("perturbation: beta in [%.3f, %.3f], mean %.3f"
          % (beta.min(), beta.max(), beta.mean()))

    foam_set(dst, "system/controlDict", "endTime", str(args.iters))
    foam_set(dst, "system/controlDict", "writeInterval", str(args.write_every))
    for f in ("p", "U", "nuTilda"):
        foam_set(dst, "system/fvSolution", "SIMPLE/residualControl/%s" % f, "0")
    foam_set(dst, "constant/turbulenceProperties", "RAS/RASModel", "SpalartAllmarasBeta")

    print("running %d iterations, writing every %d ..." % (args.iters, args.write_every))
    r = run_case(dst, core_id=args.core, timeout_s=7200, extra_libs=(LIB,))
    print("  exit=%d iterations=%d wall=%.1f s" % (r.exit_code, r.iterations, r.wall_time))

    # Reference crest bulk velocity, measured on the reference field itself.
    # The reference lives in <case>/reference/, not in a time directory, so it is
    # staged into a scratch time directory that bulk_velocity_at_crest can read.
    import tempfile
    ref_dir = os.path.join(dst, "reference_stage")
    os.makedirs(ref_dir, exist_ok=True)
    shutil.copy2(os.path.join(BASE, "reference", "UDNS"),
                 os.path.join(ref_dir, "U"))
    stage_time = "999999"
    stage_path = os.path.join(dst, stage_time)
    os.makedirs(stage_path, exist_ok=True)
    shutil.copy2(os.path.join(BASE, "reference", "UDNS"),
                 os.path.join(stage_path, "U"))
    U_crest = metrics.bulk_velocity_at_crest(dst, "U", stage_time)
    shutil.rmtree(stage_path)
    shutil.rmtree(ref_dir)
    sigma_obs = 0.05 * U_crest
    print("U_crest = %.6f, sigma_obs = %.6e" % (U_crest, sigma_obs))

    times = sorted(int(t) for t in os.listdir(dst)
                   if t.isdigit() and int(t) > 0)
    Ufin = fio.read_field(os.path.join(dst, str(times[-1]), "U")).values
    V = fio.read_cell_volumes(BASE)

    print()
    print("%-8s %-14s %-14s %-14s %s"
          % ("iters", "max|dU|", "max/sigma_obs", "rms/sigma_obs", "reattachment"))
    rows = []
    for t in times:
        U = fio.read_field(os.path.join(dst, str(t), "U")).values
        d = np.linalg.norm(U - Ufin, axis=1)
        rms = float(np.sqrt(np.sum(V * d ** 2) / V.sum()))
        try:
            pb = metrics.primary_bubble(dst, str(t), source="velocity")
            reatt = pb["x_reatt"]
        except Exception:
            reatt = float("nan")
        rows.append(dict(iterations=t, max_dU=float(d.max()),
                         max_over_sigma=float(d.max() / sigma_obs),
                         rms_over_sigma=float(rms / sigma_obs),
                         reattachment=float(reatt)))
        print("%-8d %-14.4e %-14.4e %-14.4e %.4f"
              % (t, d.max(), d.max() / sigma_obs, rms / sigma_obs, reatt))

    target = 0.01
    ok = [r["iterations"] for r in rows if r["max_over_sigma"] < target]
    rec = ok[0] if ok else None
    print()
    print("smallest cap with max|dU| below %g sigma_obs: %s"
          % (target, rec if rec is not None else "not reached"))

    out = os.path.expanduser("~/fiml/results/observation_convergence.json")
    with open(out, "w") as fh:
        json.dump(dict(U_crest=float(U_crest), sigma_obs=float(sigma_obs),
                       target_fraction=target, recommended_cap=rec,
                       wall_time_s=float(r.wall_time), rows=rows), fh, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
