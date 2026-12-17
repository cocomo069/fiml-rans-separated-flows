"""
fiml.eki -- Ensemble Kalman Inversion driver (iterated EKI with a discrepancy-principle
stop, Woodbury form of the update).

The forward model is injected (`forward_fn`), so the update machinery is
testable with no CFD (see tests/test_eki_linear.py, tests/test_woodbury.py):

    forward_fn(list_of_beta_arrays, iteration=n, resample_source=src) ->
        list of observation vectors or None

`iteration` is the 0-based EKI iteration index and `resample_source` is
either None (iteration 0) or an (Ne,) int array where `resample_source[j]`
is the ensemble member index whose *previous* converged solution member j
should warm start from this call (itself, unless j failed last iteration
and was resampled from another member, see chained warm starts).
Both are passed as keywords, so a forward_fn that has no notion of chaining
(every synthetic forward_fn in this repo's tests) can declare
`def forward_fn(betas, **kwargs)` and drop them on the floor.

Parameters are the KL coefficients xi in R^{n_kl} with a standard normal
prior (the prior covariance lives inside the basis, fiml.kl). Every linear
algebra step is routed through the Woodbury identity so only an Ne x Ne
matrix is ever formed, never an N_obs x N_obs one.
"""

from __future__ import annotations

import json
import re
import shutil
import time as _time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _json_default(o):
    """Convert numpy scalars and arrays for `json.dumps`.

    Needed because a resumed run reloads its counters from a `.npz` checkpoint and
    `numpy.load` hands back numpy scalar types, which the stdlib JSON encoder
    rejects. A fresh run never sees this, so the failure only appears after an
    interruption, once all the compute has already been spent.

    Deliberately raises on anything it does not recognise rather than falling back
    to `str`. A number silently written as a quoted string would be far harder to
    notice than an exception.
    """
    import numpy as _np
    if isinstance(o, _np.integer):
        return int(o)
    if isinstance(o, _np.floating):
        return float(o)
    if isinstance(o, _np.bool_):
        return bool(o)
    if isinstance(o, _np.ndarray):
        return o.tolist()
    raise TypeError("Object of type %s is not JSON serializable" % type(o).__name__)


TAU_DEFAULT = 1.43
RHO_DEFAULT = 0.7
BETA_CLIP_DEFAULT = (-2.3, 2.3)
MAX_FAIL_FRAC_DEFAULT = 1.0 / 3.0
COLLAPSE_FRAC_DEFAULT = 0.05
MAX_ALPHA_DOUBLINGS = 20


# --------------------------------------------------------------------------- #
# Core linear algebra (Woodbury identity)
# --------------------------------------------------------------------------- #

def woodbury_solve(B: np.ndarray, alpha: float, rhs: np.ndarray) -> np.ndarray:
    """(B B^T + alpha I)^{-1} @ rhs, computed as

        (1/alpha) [ rhs - B (alpha I + B^T B)^{-1} B^T rhs ]

    B: (N_obs, Ne). rhs: (N_obs,) or (N_obs, k). Only ever forms the
    Ne x Ne matrix `alpha I + B^T B`.
    """
    Ne = B.shape[1]
    BtB = B.T @ B
    M = alpha * np.eye(Ne) + BtB
    Bt_rhs = B.T @ rhs
    inner = np.linalg.solve(M, Bt_rhs)
    return (rhs - B @ inner) / alpha


def _select_alpha(
    B: np.ndarray, r: np.ndarray, alpha_prev: Optional[float], is_first: bool,
    rho: float = RHO_DEFAULT, max_doublings: int = MAX_ALPHA_DOUBLINGS,
) -> float:
    """alpha_0 = 1; alpha_n = alpha_{n-1}/2 for n>0; then double while
    rho*|r| > alpha*|(BB^T + alpha I)^{-1} r|."""
    alpha = 1.0 if is_first else alpha_prev / 2.0
    r_norm = float(np.linalg.norm(r))
    doublings = 0
    while True:
        Ainv_r = woodbury_solve(B, alpha, r)
        lhs = rho * r_norm
        rhs_val = alpha * float(np.linalg.norm(Ainv_r))
        if lhs <= rhs_val:
            break
        if doublings >= max_doublings:
            raise RuntimeError(
                f"alpha doubling exceeded 2^{max_doublings} without satisfying "
                f"rho|r| <= alpha|(BB^T+alpha I)^-1 r|; aborting"
            )
        alpha *= 2.0
        doublings += 1
    return alpha


# --------------------------------------------------------------------------- #
# theta / beta mapping (shared with fiml.kl.sample, restated here for Ne columns)
# --------------------------------------------------------------------------- #

def theta_from_xi(Phi: np.ndarray, lam: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """xi: (n_kl,) or (n_kl, Ne) -> theta: (N_c,) or (N_c, Ne)."""
    sqrt_lam = np.sqrt(np.maximum(lam, 0.0))
    if xi.ndim == 1:
        return Phi @ (sqrt_lam * xi)
    return Phi @ (sqrt_lam[:, None] * xi)


def beta_from_theta(theta: np.ndarray, beta_clip: Tuple[float, float] = BETA_CLIP_DEFAULT) -> np.ndarray:
    return np.exp(np.clip(theta, beta_clip[0], beta_clip[1]))


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class EKIResult:
    xi: np.ndarray                      # (n_kl, Ne) final ensemble
    g: np.ndarray                       # (N_obs, Ne) final ensemble observations
    theta_mean: np.ndarray              # (N_c,)
    theta_std: np.ndarray               # (N_c,) std over final ensemble
    beta_inv: np.ndarray                # (N_c,) = exp(clip(theta_mean))
    alpha: float
    n_iter_run: int
    stop_reason: str
    misfit_history: List[float] = field(default_factory=list)
    spread_history: List[float] = field(default_factory=list)
    alpha_history: List[float] = field(default_factory=list)
    n_fail_history: List[int] = field(default_factory=list)
    collapsed: bool = False


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #

def _iter_dir(outdir: Path, n: int) -> Path:
    return outdir / f"iter_{n:02d}"


def _checkpoint(outdir: Path, n: int, xi, g, alpha, misfit, spread, n_fail,
                 misfit_history, spread_history, alpha_history, n_fail_history,
                 s0, collapsed, stopped, stop_reason, resample_source) -> None:
    d = _iter_dir(outdir, n)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(
        d / "state.npz",
        xi=xi, g=g, alpha=alpha, misfit=misfit, spread=spread, n_fail=n_fail,
        misfit_history=np.array(misfit_history), spread_history=np.array(spread_history),
        alpha_history=np.array(alpha_history), n_fail_history=np.array(n_fail_history),
        s0=s0, collapsed=collapsed, stopped=stopped, stop_reason=stop_reason,
        iteration=n, resample_source=np.asarray(resample_source, dtype=int),
    )


def _find_last_checkpoint(outdir: Path) -> Optional[Path]:
    if not outdir.exists():
        return None
    best_n, best_path = -1, None
    for d in outdir.glob("iter_*"):
        f = d / "state.npz"
        if not f.exists():
            continue
        try:
            n = int(d.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        if n > best_n:
            best_n, best_path = n, f
    return best_path


# --------------------------------------------------------------------------- #
# Stopping rule
# --------------------------------------------------------------------------- #

def _check_stop(r_norm: float, N_obs: int, tau: float, misfit_history: List[float],
                 n: int, n_iter: int) -> Tuple[bool, str]:
    if r_norm <= tau * np.sqrt(N_obs):
        return True, "discrepancy"
    if len(misfit_history) >= 3:
        m = misfit_history
        if m[-1] > 0.98 * m[-2] and m[-2] > 0.98 * m[-3]:
            return True, "stagnation"
    if n >= n_iter - 1:
        return True, "cap"
    return False, ""


# --------------------------------------------------------------------------- #
# Main driver
# --------------------------------------------------------------------------- #

def eki_run(
    forward_fn: Callable[[List[np.ndarray]], Sequence[Optional[np.ndarray]]],
    d: np.ndarray,
    sigma_obs,
    Phi: np.ndarray,
    lam: np.ndarray,
    Ne: int,
    n_iter: int,
    seed: int,
    outdir,
    resume: bool = False,
    rho: float = RHO_DEFAULT,
    tau: float = TAU_DEFAULT,
    beta_clip: Tuple[float, float] = BETA_CLIP_DEFAULT,
    max_fail_frac: float = MAX_FAIL_FRAC_DEFAULT,
    collapse_frac: float = COLLAPSE_FRAC_DEFAULT,
    verbose: bool = True,
) -> EKIResult:
    """Run EKI to convergence (discrepancy principle), stagnation, or the
    iteration cap, as follows:

    Per iteration n: map xi_j -> theta_j -> beta_j (clipped); forward_fn
    runs the ensemble (told which iteration this is and, for n>0, which
    member each one should chain its warm start from) and returns
    g_j or None for failed members; failed members are excluded from the
    covariance estimate and resampled toward the ensemble mean using a
    random surviving member k (recorded so the NEXT call's forward_fn
    warm-starts that member from k's solution, not a stale one of its own);
    anomalies A_xi, B and the whitened residual r are formed; the misfit is
    logged; the adaptive regularization alpha_n is chosen by doubling from
    alpha_{n-1}/2 (alpha_0 = 1) until rho|r| <= alpha|(BB^T+alpha I)^-1 r|;
    every member (including resampled ones) is updated with perturbed
    observations through the same Woodbury solve; the iteration is
    checkpointed (including the resample-source map, so --resume chains
    correctly too).

    `d`, `sigma_obs` : (N_obs,) target and per-entry noise std (Gamma is
        diagonal). `Phi`, `lam` : the KL basis (fiml.kl.build_basis).
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    n_kl = Phi.shape[1]
    N_obs = d.shape[0]
    sigma_obs = np.broadcast_to(np.asarray(sigma_obs, dtype=float), (N_obs,))
    if np.any(sigma_obs <= 0):
        raise ValueError("sigma_obs must be strictly positive everywhere")
    W = 1.0 / sigma_obs

    # Randomness is a pure function of (seed, iteration index), not of a
    # continuously advancing stream: this makes --resume bit-exact
    # regardless of where the run was interrupted, since iteration n's
    # draws never depend on how many draws earlier iterations consumed.
    init_rng = np.random.default_rng((seed, 0))

    start_iter = 0
    xi = None
    alpha_prev: Optional[float] = None
    misfit_history: List[float] = []
    spread_history: List[float] = []
    alpha_history: List[float] = []
    n_fail_history: List[int] = []
    s0: Optional[float] = None
    # None at iteration 0 (every member restarts from the baseline); an
    # (Ne,) int array thereafter, the mapping forward_fn's chained warm
    # starts need. Restored from the checkpoint on resume so a
    # resumed run warm-starts each member from the same source a
    # continuous run would have used, not from a default identity mapping
    # that would silently mis-warm-start any member that was resampled in
    # the iteration just before the interruption.
    resample_source: Optional[np.ndarray] = None

    if resume:
        ckpt = _find_last_checkpoint(outdir)
        if ckpt is not None:
            state = np.load(ckpt, allow_pickle=True)
            xi = state["xi"]
            start_iter = int(state["iteration"]) + 1
            alpha_prev = float(state["alpha"])
            misfit_history = list(state["misfit_history"])
            spread_history = list(state["spread_history"])
            alpha_history = list(state["alpha_history"])
            n_fail_history = list(state["n_fail_history"])
            s0 = float(state["s0"])
            if "resample_source" in state:
                resample_source = np.asarray(state["resample_source"], dtype=int)
            if bool(state["stopped"]):
                # already finished; rebuild the result from the checkpoint.
                g_last = state["g"]
                theta = theta_from_xi(Phi, lam, xi)
                theta_mean = theta.mean(axis=1)
                theta_std = theta.std(axis=1, ddof=1)
                return EKIResult(
                    xi=xi, g=g_last, theta_mean=theta_mean, theta_std=theta_std,
                    beta_inv=beta_from_theta(theta_mean, beta_clip),
                    alpha=alpha_prev, n_iter_run=int(state["iteration"]),
                    stop_reason=str(state["stop_reason"]),
                    misfit_history=misfit_history, spread_history=spread_history,
                    alpha_history=alpha_history, n_fail_history=n_fail_history,
                    collapsed=bool(state["collapsed"]),
                )

    if xi is None:
        xi = init_rng.standard_normal((n_kl, Ne))

    n = start_iter
    g = None
    collapsed = False
    stop_reason = ""

    while True:
        t0 = _time.perf_counter()
        rng = np.random.default_rng((seed, n + 1))
        theta = theta_from_xi(Phi, lam, xi)               # (N_c, Ne)
        betas = [beta_from_theta(theta[:, j], beta_clip) for j in range(Ne)]

        raw = forward_fn(betas, iteration=n, resample_source=resample_source)
        if len(raw) != Ne:
            raise ValueError(f"forward_fn returned {len(raw)} results, expected Ne={Ne}")
        fail_mask = np.array([
            (r is None) or (not np.all(np.isfinite(r))) for r in raw
        ])
        n_fail = int(fail_mask.sum())
        if n_fail > max_fail_frac * Ne:
            raise RuntimeError(
                f"iteration {n}: {n_fail}/{Ne} members failed, exceeding the "
                f"{max_fail_frac:.3f} abort threshold"
            )
        surviving = np.where(~fail_mask)[0]
        if surviving.size == 0:
            raise RuntimeError(f"iteration {n}: all members failed")

        xi_mean_before = xi.mean(axis=1)
        g = np.zeros((N_obs, Ne))
        # next_resample_source[j]: which member's *this-iteration* converged
        # solution member j should warm start from at the NEXT call. Default
        # is "itself" (its own solution just produced); a failed member
        # instead points at the surviving member k it was blended toward, so
        # forward_fn's chained restart reads k's fields, not a stale or
        # nonexistent solve of its own.
        next_resample_source = np.arange(Ne, dtype=int)
        for j in range(Ne):
            if fail_mask[j]:
                k = int(rng.choice(surviving))
                xi[:, j] = xi_mean_before + 0.5 * (xi[:, k] - xi_mean_before)
                g[:, j] = raw[k]
                next_resample_source[j] = k
            else:
                g[:, j] = raw[j]

        # Covariance/anomaly estimate excludes failed members: use
        # the surviving subset only for A_xi, B, g_bar.
        xi_s = xi[:, surviving]
        g_s = g[:, surviving]
        Ne_eff = int(surviving.size)
        if Ne_eff < 2:
            raise RuntimeError(f"iteration {n}: fewer than 2 surviving members, cannot form covariance")
        xi_bar = xi_s.mean(axis=1)
        g_bar = g_s.mean(axis=1)

        A_xi = xi_s - xi_bar[:, None]                       # (n_kl, Ne_eff)
        B = (W[:, None] * (g_s - g_bar[:, None])) / np.sqrt(Ne_eff - 1)   # (N_obs, Ne_eff)

        r = W * (d - g_bar)
        r_norm = float(np.linalg.norm(r))
        misfit = float(r_norm ** 2 / N_obs)

        spread = float(np.mean(np.std(xi, axis=1)))
        if s0 is None:
            s0 = spread
        collapsed = spread < collapse_frac * s0

        misfit_history.append(misfit)
        spread_history.append(spread)
        n_fail_history.append(n_fail)

        stop, stop_reason = _check_stop(r_norm, N_obs, tau, misfit_history, n, n_iter)

        alpha = _select_alpha(B, r, alpha_prev, is_first=(n == 0), rho=rho)
        alpha_prev = alpha
        alpha_history.append(alpha)

        if verbose:
            dt = _time.perf_counter() - t0
            print(f"[eki] iter {n:2d}: misfit={misfit:.4f} |r|={r_norm:.3f} "
                  f"(target {tau*np.sqrt(N_obs):.3f}) alpha={alpha:.3g} "
                  f"spread={spread:.4f} n_fail={n_fail} dt={dt:.1f}s"
                  + (f"  STOP({stop_reason})" if stop else ""))

        if stop:
            # Checkpoint the final (un-updated) xi. A resume that finds a
            # checkpoint with stopped=True returns immediately (see above)
            # without re-entering the loop, so there is nothing further to
            # continue from here.
            _checkpoint(outdir, n, xi, g, alpha, misfit, spread, n_fail,
                        misfit_history, spread_history, alpha_history, n_fail_history,
                        s0, collapsed, stop, stop_reason, next_resample_source)
            break

        # Perturbed-observation update through Woodbury, applied to every
        # member (including the ones just resampled).
        Z = rng.standard_normal((N_obs, Ne))
        for j in range(Ne):
            v_j = W * (d - g[:, j]) + np.sqrt(alpha) * Z[:, j]
            Ainv_v = woodbury_solve(B, alpha, v_j)
            xi[:, j] = xi[:, j] + (A_xi @ (B.T @ Ainv_v)) / np.sqrt(Ne_eff - 1)

        # Checkpoint AFTER the update: the saved `xi` is exactly the state
        # the next iteration (n+1) should start from, so --resume (which
        # loads this xi and sets start_iter = n+1) reproduces an
        # uninterrupted run bit for bit, never re-running iteration n's
        # (expensive) forward solves.
        _checkpoint(outdir, n, xi, g, alpha, misfit, spread, n_fail,
                    misfit_history, spread_history, alpha_history, n_fail_history,
                    s0, collapsed, stop, stop_reason, next_resample_source)

        resample_source = next_resample_source
        n += 1

    theta_final = theta_from_xi(Phi, lam, xi)
    theta_mean = theta_final.mean(axis=1)
    theta_std = theta_final.std(axis=1, ddof=1)

    return EKIResult(
        xi=xi, g=g, theta_mean=theta_mean, theta_std=theta_std,
        beta_inv=beta_from_theta(theta_mean, beta_clip),
        alpha=alpha_prev, n_iter_run=n, stop_reason=stop_reason,
        misfit_history=misfit_history, spread_history=spread_history,
        alpha_history=alpha_history, n_fail_history=n_fail_history,
        collapsed=collapsed,
    )


# --------------------------------------------------------------------------- #
# Field I/O convenience (writing beta_inv / beta_logstd as OpenFOAM fields)
# --------------------------------------------------------------------------- #

def write_scalar_field(values: np.ndarray, template_field_path, out_path, name: str) -> None:
    """Write `values` as an OpenFOAM volScalarField at `out_path`, reusing
    the dimensions/class/boundary text of an existing scalar field (e.g. the
    case's own `0/beta`) as the template."""
    from fiml.io import read_field, write_field
    tmpl = read_field(template_field_path)
    write_field(out_path, name, np.asarray(values, dtype=float),
                tmpl.boundary_text, tmpl.dimensions, tmpl.class_name, tmpl.location)


def result_to_json(result: EKIResult, path) -> None:
    payload = {
        "alpha": result.alpha,
        "n_iter_run": result.n_iter_run,
        "stop_reason": result.stop_reason,
        "misfit_history": result.misfit_history,
        "spread_history": result.spread_history,
        "alpha_history": result.alpha_history,
        "n_fail_history": result.n_fail_history,
        "collapsed": result.collapsed,
    }
    Path(path).write_text(json.dumps(payload, indent=2, default=_json_default))


# --------------------------------------------------------------------------- #
# Real-CFD forward model: wires fiml.runner and
# fiml.observe into the `forward_fn` signature eki_run expects. Kept
# separate from the pure update machinery above so that machinery stays
# testable with no CFD (tests/test_eki_linear.py, tests/test_woodbury.py).
# --------------------------------------------------------------------------- #

_CONTINUITY_RE = re.compile(
    r"time step continuity errors\s*:\s*sum local = ([^,]+), "
    r"global = ([^,]+), cumulative = ([^\s]+)"
)


def _final_continuity_error(log_path) -> Optional[float]:
    """Last 'sum local' continuity error reported in a simpleFoam log, or
    None if the log has none (e.g. the run crashed before any time step)."""
    log_path = Path(log_path)
    if not log_path.exists():
        return None
    text = log_path.read_text(errors="replace")
    last = None
    for m in _CONTINUITY_RE.finditer(text):
        try:
            last = float(m.group(1))
        except ValueError:
            pass
    return last


def enable_beta_library(case_dir) -> None:
    """Add `libs ("libSpalartAllmarasBeta.so");` to system/controlDict and
    set `RASModel SpalartAllmarasBeta;` in constant/turbulenceProperties, on
    a case that is otherwise a plain SpalartAllmaras setup. Idempotent (a
    no-op if already set). Re-reads both files after writing to confirm the
    edit actually landed -- a dictionary edit whose result is never checked
    is exactly the failure mode this project has already been burned by
    once."""
    case_dir = Path(case_dir)

    control_path = case_dir / "system" / "controlDict"
    text = control_path.read_text()
    if "libSpalartAllmarasBeta.so" not in text:
        if re.search(r"^\s*libs\s*\(", text, re.M):
            text = re.sub(r"(libs\s*\()", r'\1"libSpalartAllmarasBeta.so" ', text, count=1)
        else:
            text = re.sub(
                r"(application\s+\w+;)",
                r'libs            ("libSpalartAllmarasBeta.so");\n\n\1',
                text, count=1,
            )
        control_path.write_text(text)
    if "libSpalartAllmarasBeta.so" not in control_path.read_text():
        raise RuntimeError(f"failed to add libSpalartAllmarasBeta.so to {control_path}")

    turb_path = case_dir / "constant" / "turbulenceProperties"
    ttext = turb_path.read_text()
    if not re.search(r"RASModel\s+SpalartAllmarasBeta\s*;", ttext):
        ttext = re.sub(r"RASModel\s+\w+\s*;", "RASModel        SpalartAllmarasBeta;", ttext)
        turb_path.write_text(ttext)
    if not re.search(r"RASModel\s+SpalartAllmarasBeta\s*;", turb_path.read_text()):
        raise RuntimeError(f"failed to set RASModel SpalartAllmarasBeta in {turb_path}")


def make_forward_fn(
    template_case,
    workdir,
    observation_op,
    restart_time: str,
    max_workers: int = 6,
    end_time: int = 2000,
    chained_end_time: Optional[int] = 900,
    timeout_s: int = 1800,
    continuity_threshold: float = 1e-4,
    beta_clip: Tuple[float, float] = BETA_CLIP_DEFAULT,
    timing_log_path=None,
) -> Callable[..., List[Optional[np.ndarray]]]:
    """Build a `forward_fn` for `eki_run` that actually runs OpenFOAM, with
    chained warm starts: at EKI iteration 0 every member
    restarts from the shared baseline (`template_case` at `restart_time`)
    and runs `end_time` iterations (the 2000-iteration, from-baseline
    observation-convergence cap); at every later iteration, member j
    restarts from its OWN previous converged solution (or, if it failed
    last iteration and eki_run resampled it from member k, from k's
    solution -- see `resample_source` below) and runs only
    `chained_end_time` iterations (900, the cap at which a chained restart
    reaches the same fraction of sigma_obs that 2000 iterations from the
    baseline needs; measured on PH-a10, which also showed
    that the forward map stays a function of beta alone to within 0.06% of
    sigma_obs across two different warm-start histories of the same field,
    i.e. this is safe, not merely fast).

    Member state is kept in a persistent per-member directory
    `workdir/members/mem{j:03d}` (one solved case tree, overwritten on
    every successful call) rather than the old per-call
    `call{call_id}_mem{j}` throwaway directories, precisely so a later
    iteration can read a member's own prior solution instead of re-cloning
    the baseline every time. A member's directory is never mutated while
    being read from: each call solves into a fresh `..._tmp` directory
    (cloned from whichever source case/time this call needs) and only
    replaces the persistent directory on convergence, so member j chaining
    from itself does not clobber the fields it is warm-starting from.

    `iteration` and `resample_source` come from `eki_run` (see the module
    docstring). If `iteration` is None (a forward_fn used outside eki_run,
    e.g. a smoke test) the first call is treated as iteration 0. If a
    member's resample source has no persisted solution yet (should not
    happen once iteration 0 has completed; guarded rather than silently
    reusing an unrelated stale directory) that member falls back to a
    from-baseline restart at the full `end_time` cap for this call only.

    A member counts as failed (returned as None,) if it diverged,
    did not converge, or its final continuity error exceeds
    `continuity_threshold`; its temp directory is discarded and its
    persistent directory (if any) is left untouched, since a failed member
    is resampled away from in eki_run and its stale directory is simply
    never read again. Persistent member directories are never deleted by
    `forward_fn` itself (deleting `workdir` once `eki_run` has actually
    finished with it is the caller's job -- `experiments/twin/run.py`
    wipes its whole `runs/` tree at the start of every invocation).

    `timing_log_path`, if given, gets one JSON line appended per member per
    call: `{call, iteration, member, source, cap, converged, wall_time_s,
    iterations_reported}`, so the chained-restart saving can be verified
    after the fact rather than trusted on faith.
    """
    from fiml.runner import clone_case, run_batch, set_control_dict_end_time

    template_case = Path(template_case)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    template_beta = template_case / "0" / "beta"
    if not template_beta.exists():
        raise FileNotFoundError(
            f"{template_case} has no 0/beta; run enable_beta_library and seed a beta "
            f"template field before building a forward_fn"
        )
    if chained_end_time is None:
        chained_end_time = end_time

    members_root = workdir / "members"
    members_root.mkdir(parents=True, exist_ok=True)

    # last_time[j]: the time-directory name holding member j's most recent
    # PERSISTED converged solution (absent until that member has succeeded
    # at least once). Purely in-memory bookkeeping alongside the on-disk
    # `members_root/mem{j:03d}` directories -- rebuilt from scratch if a
    # fresh `make_forward_fn` is constructed against an already-populated
    # `workdir` (see `_discover_member_state` below), so a restarted
    # process does not think every member is unconverged just because this
    # dict starts empty.
    last_time: Dict[int, str] = {}

    def _member_dir(j: int) -> Path:
        return members_root / f"mem{j:03d}"

    def _discover_member_state() -> None:
        for p in members_root.glob("mem*"):
            if not p.is_dir():
                continue
            try:
                j = int(p.name[3:])
            except ValueError:
                continue
            times = [q.name for q in p.iterdir()
                     if q.is_dir() and q.name.replace(".", "", 1).isdigit()]
            if times:
                last_time[j] = max(times, key=lambda t: float(t))

    _discover_member_state()

    call_counter = {"n": 0}

    def forward_fn(
        betas: List[np.ndarray],
        iteration: Optional[int] = None,
        resample_source: Optional[np.ndarray] = None,
    ) -> List[Optional[np.ndarray]]:
        call_id = call_counter["n"]
        call_counter["n"] += 1
        is_first = (call_id == 0) if iteration is None else (iteration == 0)

        tmp_dirs: List[Path] = []
        caps: List[int] = []
        sources: List[int] = []
        for j, beta in enumerate(betas):
            tmp_dir = workdir / f"call{call_id:03d}_mem{j:03d}_tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)

            src_idx = j
            if is_first:
                src_case, src_time, cap = template_case, restart_time, end_time
                src_idx = -1  # baseline, not a member index
            else:
                src_idx = int(resample_source[j]) if resample_source is not None else j
                src_dir = _member_dir(src_idx)
                if src_idx not in last_time or not src_dir.exists():
                    # Safety net (should not trigger once iteration 0 has
                    # completed): no persisted solution for the requested
                    # source, so fall back to the baseline rather than
                    # reading a directory that does not reflect that
                    # member's actual history.
                    src_case, src_time, cap = template_case, restart_time, end_time
                    src_idx = -1
                else:
                    src_case, src_time, cap = src_dir, last_time[src_idx], chained_end_time

            clone_case(
                src_case, tmp_dir, link_mesh=True,
                fields=["U", "p", "nuTilda", "nut", "phi"],
                restart_time=src_time,
            )
            case_json = template_case / "case.json"
            if case_json.exists():
                shutil.copy(case_json, tmp_dir / "case.json")  # clone_case does not copy it
            write_scalar_field(beta, template_beta, tmp_dir / "0" / "beta", "beta")
            set_control_dict_end_time(tmp_dir, cap, start_time=0, start_from="startTime")
            tmp_dirs.append(tmp_dir)
            caps.append(cap)
            sources.append(src_idx)

        results = run_batch(
            tmp_dirs, max_workers=max_workers, timeout_s=timeout_s,
            extra_libs=("libSpalartAllmarasBeta.so",),
        )

        g_list: List[Optional[np.ndarray]] = []
        log_rows = []
        for j, (tmp_dir, res, cap, src_idx) in enumerate(zip(tmp_dirs, results, caps, sources)):
            ok = res.converged and not res.diverged
            if ok:
                cont_err = _final_continuity_error(res.log_path)
                if cont_err is not None and abs(cont_err) > continuity_threshold:
                    ok = False
            g = None
            if ok:
                try:
                    g = observation_op.extract(tmp_dir, time=str(cap))
                    if not np.all(np.isfinite(g)):
                        g = None
                        ok = False
                except Exception:
                    g = None
                    ok = False

            log_rows.append(dict(
                call=call_id, iteration=iteration, member=j, source=src_idx,
                cap=cap, converged=ok, wall_time_s=res.wall_time,
                iterations_reported=res.iterations,
            ))

            if ok:
                mdir = _member_dir(j)
                if mdir.exists():
                    shutil.rmtree(mdir)
                tmp_dir.rename(mdir)
                last_time[j] = str(cap)
            else:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            g_list.append(g)

        if timing_log_path is not None:
            with open(timing_log_path, "a") as fh:
                for row in log_rows:
                    fh.write(json.dumps(row, default=_json_default) + "\n")

        return g_list

    return forward_fn
