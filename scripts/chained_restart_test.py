#!/usr/bin/env python3
"""Chained warm starts: cost saving, and whether they keep the forward map deterministic.

MOTIVATION
Restarting every ensemble member from the baseline costs about 2000 SIMPLE
iterations, because the correction field is a large perturbation away from
beta = 1. Across an ensemble of 36 and ten inversion iterations and twenty one
inversions that is roughly nine days of wall clock at the configured concurrency.

Between successive inversion iterations, however, a member's correction field
changes only modestly. Restarting member j from its OWN previous converged
solution should therefore cost far less than restarting it from the baseline.
Iteration zero still pays full price; every later iteration should not.

THE RISK
Ensemble Kalman inversion assumes the observation vector is a function of the
correction field alone. A chained restart makes the initial condition depend on
the member's history, so if the solve is stopped too early the observation vector
inherits a memory of where it started, the forward map becomes path dependent, and
the ensemble covariances are built on something that is not a function. Since
quantifying genuine non-uniqueness is one of the aims of the study, a path dependent
forward map would be fatal to it.

WHAT THIS MEASURES
  A. cost: iterations for a chained restart to reach the same observation
     convergence as a 2000 iteration restart from the baseline.
  B. path independence: the SAME correction field solved from two different warm
     starts, compared in the observation vector and in reattachment length. The
     difference must be far below sigma_obs.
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
WORK = os.path.join(os.environ.get("FIML_RUN", os.path.join(os.environ.get("FIML_ROOT", "."), "runs")), "chained_restart")
LIB = "libSpalartAllmarasBeta.so"
ACT = os.path.expanduser("~/fiml/env/activate.sh")


def foam_set(case, rel, entry, value):
    cmd = ('source "%s" > /dev/null 2>&1; cd "$HOME"; '
           'foamDictionary "%s/%s" -entry %s -set "%s"' % (ACT, case, rel, entry, value))
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("foamDictionary failed: %s %s\n%s" % (rel, entry, r.stderr[:300]))


def make_case(name, beta, warm_from, warm_time, iters, write_every):
    dst = os.path.join(WORK, name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    clone_case(BASE, dst, link_mesh=True)
    shutil.copy2(os.path.join(BASE, "case.json"), os.path.join(dst, "case.json"))
    for f in ("U", "p", "nuTilda", "nut"):
        s = os.path.join(warm_from, warm_time, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(dst, "0", f))
    tmpl = fio.read_field(os.path.join(BASE, "0", "beta"), n_cells=len(beta))
    fio.write_field(os.path.join(dst, "0", "beta"), "beta", beta,
                    tmpl.boundary_text, [0, 0, 0, 0, 0, 0, 0], "volScalarField", "0")
    foam_set(dst, "system/controlDict", "endTime", str(iters))
    foam_set(dst, "system/controlDict", "writeInterval", str(write_every))
    for f in ("p", "U", "nuTilda"):
        foam_set(dst, "system/fvSolution", "SIMPLE/residualControl/%s" % f, "0")
    foam_set(dst, "constant/turbulenceProperties", "RAS/RASModel", "SpalartAllmarasBeta")
    return dst


def obs(case, time):
    """The observation vector as the inversion sees it: streamwise and
    wall-normal velocity at every cell."""
    U = fio.read_field(os.path.join(case, str(time), "U")).values
    return U[:, :2].ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--n-kl", type=int, default=40)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--step", type=float, default=0.25,
                    help="size of the parameter update between the two iterations, "
                         "as a fraction of a prior standard deviation")
    args = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    basis = fkl.load_basis("PH-a10_reference", args.n_kl)
    rng = np.random.default_rng(args.seed)
    nk = basis.Phi.shape[1]

    xi_a = rng.standard_normal(nk)
    xi_b = xi_a + args.step * rng.standard_normal(nk)     # a plausible EKI update

    def beta_of(xi):
        return np.exp(np.clip(fkl.sample(basis.Phi, basis.lam, xi), -2.3, 2.3))

    beta_a, beta_b = beta_of(xi_a), beta_of(xi_b)
    rel = float(np.abs(np.log(beta_b) - np.log(beta_a)).max())
    print("correction fields: beta_a in [%.3f, %.3f], beta_b in [%.3f, %.3f]"
          % (beta_a.min(), beta_a.max(), beta_b.min(), beta_b.max()))
    print("update size: max |log beta_b - log beta_a| = %.4f" % rel)

    U_crest = 0.028049                      # measured on the reference field
    sigma_obs = 0.05 * U_crest
    print("sigma_obs = %.6e" % sigma_obs)

    warm = fio.latest_time(BASE)

    # --- step 1: member A, full restart from the baseline
    print("\n[1] member A, 2500 iterations from the baseline")
    ca = make_case("A_from_baseline", beta_a, BASE, warm, 2500, 2500)
    ra = run_case(ca, core_id=args.core, timeout_s=7200, extra_libs=(LIB,))
    print("    exit=%d iters=%d wall=%.1f s" % (ra.exit_code, ra.iterations, ra.wall_time))

    # --- step 2: member B chained from A, written often to find the cheapest cap
    print("\n[2] member B chained from A, 2500 iterations, written every 100")
    cb = make_case("B_chained_from_A", beta_b, ca, "2500", 2500, 100)
    rb = run_case(cb, core_id=args.core, timeout_s=7200, extra_libs=(LIB,))
    print("    exit=%d iters=%d wall=%.1f s" % (rb.exit_code, rb.iterations, rb.wall_time))

    # --- step 3: member B from the baseline, the reference answer
    print("\n[3] member B, 2500 iterations from the baseline (reference answer)")
    cc = make_case("B_from_baseline", beta_b, BASE, warm, 2500, 2500)
    rc = run_case(cc, core_id=args.core, timeout_s=7200, extra_libs=(LIB,))
    print("    exit=%d iters=%d wall=%.1f s" % (rc.exit_code, rc.iterations, rc.wall_time))

    # --- A: how fast does the chained restart settle?
    ref = obs(cc, 2500)
    times = sorted(int(t) for t in os.listdir(cb) if t.isdigit() and int(t) > 0)
    print("\n%-8s %-15s %-15s %s" % ("iters", "max|dObs|/sigma", "rms|dObs|/sigma", "reattachment"))
    rows = []
    for t in times:
        d = np.abs(obs(cb, t) - ref)
        try:
            reatt = metrics.primary_bubble(cb, str(t), source="velocity")["x_reatt"]
        except Exception:
            reatt = float("nan")
        rows.append(dict(iterations=t, max_over_sigma=float(d.max() / sigma_obs),
                         rms_over_sigma=float(np.sqrt((d ** 2).mean()) / sigma_obs),
                         reattachment=float(reatt)))
        if t % 250 == 0 or t <= 300:
            print("%-8d %-15.4e %-15.4e %.4f"
                  % (t, d.max() / sigma_obs, np.sqrt((d ** 2).mean()) / sigma_obs, reatt))

    ok = [r["iterations"] for r in rows if r["max_over_sigma"] < 0.01]
    rec = ok[0] if ok else None

    # --- B: path independence, same beta from two different warm starts
    d_final = np.abs(obs(cb, times[-1]) - ref)
    reatt_chained = metrics.primary_bubble(cb, str(times[-1]), source="velocity")["x_reatt"]
    reatt_direct = metrics.primary_bubble(cc, "2500", source="velocity")["x_reatt"]

    print("\n=== path independence, identical beta from two warm starts ===")
    print("max |dObs| / sigma_obs      : %.4e" % (d_final.max() / sigma_obs))
    print("rms |dObs| / sigma_obs      : %.4e" % (np.sqrt((d_final ** 2).mean()) / sigma_obs))
    print("reattachment chained/direct : %.5f / %.5f  (difference %.2e)"
          % (reatt_chained, reatt_direct, abs(reatt_chained - reatt_direct)))
    print("\nchained restart reaches 0.01 sigma_obs at iteration: %s"
          % (rec if rec is not None else "not reached"))
    print("cost saving versus 2000 from baseline: %s"
          % ("%.0f percent" % (100 * (1 - rec / 2000.0)) if rec else "none"))

    out = os.path.expanduser("~/fiml/results/chained_restart.json")
    with open(out, "w") as fh:
        json.dump(dict(sigma_obs=sigma_obs, update_size_log_beta=rel,
                       recommended_chained_cap=rec,
                       path_independence_max_over_sigma=float(d_final.max() / sigma_obs),
                       path_independence_rms_over_sigma=float(np.sqrt((d_final ** 2).mean()) / sigma_obs),
                       reattachment_chained=float(reatt_chained),
                       reattachment_direct=float(reatt_direct),
                       rows=rows), fh, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
