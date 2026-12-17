#!/usr/bin/env python3
"""Measure the cost of one ensemble member solve.

An inversion iteration is Ne of these, so this single number sets the wall clock
of the entire campaign. It has to be measured with the real ingredients: the
beta-enabled Spalart-Allmaras library, a correction field drawn from the actual
prior, a warm start from the converged baseline, and the concurrency the campaign
will really use.

What is being decided:
  1. how many SIMPLE iterations a perturbed member needs from a warm start,
  2. what residual target is both reachable and tight enough that the observation
     vector is a deterministic function of the correction field,
  3. the wall clock per member at the configured concurrency.

The third point matters because a member that is not converged makes the forward
map stochastic, and ensemble Kalman inversion builds its covariances from exactly
that map.
"""

import argparse
import json
import os
import shutil
import time

import numpy as np

from fiml import io as fio
from fiml import kl as fkl
from fiml import metrics
from fiml.runner import clone_case, run_batch

BASE = os.path.expanduser("~/fiml/cases/periodic_hills/PH-a10")
WORK = os.path.join(os.environ.get("FIML_RUN", os.path.join(os.environ.get("FIML_ROOT", "."), "runs")), "warm_restart")
LIB = "libSpalartAllmarasBeta.so"


def set_entry(case, dict_name, entry, value):
    """Edit an OpenFOAM dictionary entry via foamDictionary, failing loudly.

    Never runs from a path containing a space: OpenFOAM's fileName::stripInvalid
    treats that as fatal and every edit silently fails.
    """
    import subprocess
    act = os.path.expanduser("~/fiml/env/activate.sh")
    cmd = (
        'source "%s" > /dev/null 2>&1; '
        'cd "$HOME"; '
        'foamDictionary "%s/system/%s" -entry %s -set "%s"'
        % (act, case, dict_name, entry, value)
    )
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("foamDictionary failed on %s %s: %s"
                           % (dict_name, entry, r.stderr.strip()[:300]))


def prepare(member, beta, warm_time, cap, res_U):
    dst = os.path.join(WORK, "m%02d" % member)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    clone_case(BASE, dst, link_mesh=True)
    shutil.copy2(os.path.join(BASE, "case.json"), os.path.join(dst, "case.json"))

    # warm start: copy the converged fields into 0/
    for f in ("U", "p", "nuTilda", "nut"):
        src = os.path.join(BASE, warm_time, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst, "0", f))

    # write the correction field, reusing the template's boundary conditions
    tmpl = fio.read_field(os.path.join(BASE, "0", "beta"), n_cells=len(beta))
    fio.write_field(os.path.join(dst, "0", "beta"), "beta", beta,
                    tmpl.boundary_text, [0, 0, 0, 0, 0, 0, 0], "volScalarField", "0")

    set_entry(dst, "controlDict", "endTime", str(cap))
    set_entry(dst, "controlDict", "writeInterval", str(cap))
    set_entry(dst, "fvSolution", "SIMPLE/residualControl/U", str(res_U))
    set_entry(dst, "fvSolution", "SIMPLE/residualControl/p", str(res_U * 10))
    set_entry(dst, "fvSolution", "SIMPLE/residualControl/nuTilda", str(res_U))
    # select the beta-enabled model
    import subprocess
    act = os.path.expanduser("~/fiml/env/activate.sh")
    subprocess.run(["bash", "-lc",
                    'source "%s" >/dev/null 2>&1; cd "$HOME"; '
                    'foamDictionary "%s/constant/turbulenceProperties" '
                    '-entry RAS/RASModel -set SpalartAllmarasBeta' % (act, dst)],
                   capture_output=True, text=True, check=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--res-U", type=float, default=1e-7)
    ap.add_argument("--basis", default="PH-a10_reference")
    ap.add_argument("--n-kl", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    warm_time = fio.latest_time(BASE)
    print("warm start from %s/%s" % (os.path.basename(BASE), warm_time))

    basis = fkl.load_basis(args.basis, args.n_kl)
    rng = np.random.default_rng(args.seed)

    cases, betas = [], []
    for j in range(args.members):
        xi = rng.standard_normal(basis.Phi.shape[1])
        theta = fkl.sample(basis.Phi, basis.lam, xi)
        beta = np.exp(np.clip(theta, -2.3, 2.3))
        betas.append(beta)
        cases.append(prepare(j, beta, warm_time, args.cap, args.res_U))
        print("  member %d: beta in [%.3f, %.3f], mean %.3f"
              % (j, beta.min(), beta.max(), beta.mean()))

    t0 = time.time()
    results = run_batch(cases, max_workers=args.workers, extra_libs=(LIB,))
    wall = time.time() - t0

    print()
    print("%-6s %-10s %-9s %-11s %-10s %s"
          % ("member", "converged", "iters", "wall_s", "reatt", "beta range"))
    rows = []
    for j, (c, r) in enumerate(zip(cases, results)):
        try:
            pb = metrics.primary_bubble(c, source="velocity")
            reatt = pb["x_reatt"]
        except Exception:
            reatt = float("nan")
        print("%-6d %-10s %-9d %-11.1f %-10.4f [%.3f, %.3f]"
              % (j, r.converged, r.iterations, r.wall_time, reatt,
                 betas[j].min(), betas[j].max()))
        rows.append(dict(member=j, converged=bool(r.converged),
                         iterations=int(r.iterations),
                         wall_time_s=float(r.wall_time),
                         reattachment=float(reatt),
                         beta_min=float(betas[j].min()),
                         beta_max=float(betas[j].max())))

    iters = [r.iterations for r in results]
    walls = [r.wall_time for r in results]
    summary = dict(
        members=args.members, workers=args.workers, cap=args.cap,
        res_U=args.res_U, n_kl=args.n_kl,
        all_converged=all(r.converged for r in results),
        iterations_mean=float(np.mean(iters)),
        iterations_max=int(np.max(iters)),
        wall_per_member_mean_s=float(np.mean(walls)),
        wall_per_member_max_s=float(np.max(walls)),
        batch_wall_s=float(wall),
        throughput_members_per_hour=float(3600.0 * args.members / wall),
        per_member=rows,
    )
    out = os.path.expanduser("~/fiml/results/warm_restart_cost.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)

    print()
    print("all converged      : %s" % summary["all_converged"])
    print("iterations mean/max: %.0f / %d" % (summary["iterations_mean"], summary["iterations_max"]))
    print("wall per member    : %.1f s mean, %.1f s max"
          % (summary["wall_per_member_mean_s"], summary["wall_per_member_max_s"]))
    print("batch of %d at %d workers: %.1f s  (%.0f members/hour)"
          % (args.members, args.workers, wall, summary["throughput_members_per_hour"]))
    print("wrote", out)


if __name__ == "__main__":
    main()
