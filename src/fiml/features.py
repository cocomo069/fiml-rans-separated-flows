"""
fiml.features -- the seven Galilean-invariant SA-closure features (eta1..eta7).

Reimplements src/openfoam/common/betaFeatures.H in Python. The C++ header is the
single source of truth for the in-solver features; this module is a test against it,
not a second producer. See that header's
own docstring for the full derivation; summary:

    gradU  = fvc::grad(U)                    -- read back from OpenFOAM,
    gradP  = fvc::grad(p)                       never recomputed by finite
    gradNut = fvc::grad(nuTilda)                 differences in Python, so
                                                  the C++ and Python features
                                                  act on the same discrete
                                                  operator.
    S      = symm(gradU) = 0.5*(gradU + gradU^T)
    Omega  = skew(gradU) = 0.5*(gradU - gradU^T)
    |S|^2     = S_ij S_ij            (tensor double-dot, no factor of 2)
    |Omega|^2 = Omega_ij Omega_ij
    magS_SA    = sqrt(2*|S|^2)       -- SA-convention strain-rate magnitude,
                                         used only inside eta3's k-proxy
    magOmega_SA = sqrt(2*|Omega|^2)  -- SA-convention rotation-rate
                                         magnitude; identical to the "Omega"
                                         the shipped SpalartAllmaras model
                                         itself uses inside Stilda()

    eta = q / (|q| + |q*| + 1e-30)

Every (q, q*) pair below is written in the |S|^2/|Omega|^2 convention (no
factor of 2).
betaFeatures.H instead carries a factor of 2 through both q and q*
everywhere (its magSqrS = 2|S|^2, etc.); since eta is a ratio, a common
factor cancels and the two conventions are numerically identical to machine
precision -- verified directly for eta1 rather than assumed.

    eta1  q = 0.5*(|Omega|^2 - |S|^2)                  q* = |S|^2
    eta2  q = nuTilda                                   q* = 100*nu
    eta3  q = sqrt(kProxy)*y/nu, kProxy = nut*magS_SA/0.31   q* = 50
    eta4  q = Cb1*Stilda*nuTilda           (production)  q* = Cw1*fw*(nuTilda/y)^2  (destruction)
    eta5  q = U . grad(p)                                 q* = |grad p|*|U|
    eta6  q = U_i U_j dU_j/dx_i = U . (gradU . U)          q* = |U|^2 * magS_SA
    eta7  q = |grad nuTilda| * y / nuTilda                 q* = 1

Stilda and fw are the standard Spalart-Allmaras (NASA TMR) protected
functions, reimplemented here exactly as
src/TurbulenceModels/turbulenceModels/lnInclude/SpalartAllmarasBase.C
computes them for the plain (non-DES) SpalartAllmaras model, where dTilda
== the wall distance y:

    chi   = nuTilda / nu
    fv1   = chi^3 / (chi^3 + Cv1^3)
    fv2   = 1 - chi/(1 + chi*fv1)
    Stilda = max(magOmega_SA + fv2*nuTilda/(kappa*y)^2, Cs*magOmega_SA)
    r     = min(nuTilda / (max(Stilda, eps)*(kappa*y)^2), 10)
    g     = r + Cw2*(r^6 - r)
    fw    = g*((1 + Cw3^6)/(g^6 + Cw3^6))^(1/6)

Wall distance y: `wall_distance()` prefers OpenFOAM's own `yWall` field
(written by the `wallDist` function object, backed by `meshWave`, which
walks the mesh) whenever one exists at the requested case/time, and falls
back to a nearest-neighbour KD-tree estimate (nearest face centroid on every
patch of type `wall` in the mesh's boundary file) only when it does not, with
a loud warning. On the backward-facing step (case.json `geometry` "bfs") there
is no fallback: a missing `yWall` raises, because the step's features always
come from the solver's own field. This was NOT
always true: earlier versions of this module used the KD-tree estimate
unconditionally, since no wall-distance field was written by any case for
most of the project. The C++-vs-Python injection cross-check (the train/deploy
consistency concern, realized) found the KD-tree estimate
disagrees with the solver's own `meshWave` field by up to 0.66% in y,
enough to fail a 1e-6 feature-agreement target at 4.8e-2 -- because eta3
and eta7 are direct functions of y, features computed from the KD-tree
estimate systematically differ from what the in-solver evaluation
actually sees. Substituting the solver's own field brought agreement to
3.1e-8. The KD-tree estimate is kept only as a documented, loudly-flagged
fallback for solutions that were never asked to write `yWall` (chiefly the
baseline template time, which predates this fix); it was separately
validated against y implied by the yPlus/wallShearStress function-object
output on PH-a10 at time 6000 (agreement within 0.3%), which is a real check but a weaker one than
comparing directly against `meshWave`.
"""

from __future__ import annotations

import os
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy.spatial import cKDTree

from fiml.io import (
    read_field, read_cell_centres, patch_face_geometry, _cache_dir,
    latest_time, read_boundary,
)

# --------------------------------------------------------------------------- #
# Spalart-Allmaras constants (NASA TMR / OpenFOAM SpalartAllmarasBase defaults)
# --------------------------------------------------------------------------- #

CB1 = 0.1355
CB2 = 0.622
SIGMA = 2.0 / 3.0
KAPPA = 0.41
CW1 = CB1 / KAPPA ** 2 + (1.0 + CB2) / SIGMA
CW2 = 0.3
CW3 = 2.0
CV1 = 7.1
CS = 0.3  # Stilda floor coefficient, OpenFOAM default

EPS = 1e-30

FEATURE_NAMES = ["eta1", "eta2", "eta3", "eta4", "eta5", "eta6", "eta7"]


def _normalize(q: np.ndarray, qstar: np.ndarray) -> np.ndarray:
    return q / (np.abs(q) + np.abs(qstar) + EPS)


# --------------------------------------------------------------------------- #
# Wall distance
# --------------------------------------------------------------------------- #

def _is_bfs_case(case) -> bool:
    """True when `case` (or, for a frozen/member clone, the case it was cloned
    from, which copies case.json) declares the step geometry."""
    from fiml.config import load_case_json_or_default
    return load_case_json_or_default(case).is_bfs


def wall_patches(case):
    """Names of every patch of type `wall` in the mesh boundary file, in file
    order (bottomWall and topWall on the hills; upstreamWall, stepWall,
    downstreamWall and topWall on the step)."""
    return [name for name, entry in read_boundary(case).items()
            if str(entry.get("type", "")).strip() == "wall"]


def wall_distance(case, time: Optional[str] = None, field_dir=None,
                   force: bool = False) -> np.ndarray:
    """(N,) wall distance.

    Preferred source: OpenFOAM's own `yWall` field (`meshWave`) at
    `<field_dir or case>/<time>/yWall`, when `time` is given and that file
    exists. `field_dir` lets the caller point at a different directory than
    `case` for the field itself (e.g. an experiment's frozen-run directory)
    while `case` still supplies the mesh geometry (cell centres) and cache
    location -- the mesh is identical between the two (symlinked polyMesh,
    clone_case), so this is exact, not an approximation.

    Fallback: a nearest-neighbour KD-tree estimate (nearest face centroid of
    any `wall`-type patch), used only when no `yWall` field is found (no
    `time` given, or the file does not exist there -- e.g. a baseline
    template time, which predates this field being written). This path
    emits a RuntimeWarning: it disagrees with `meshWave` by up to 0.66% in
    y (measured, see this module's docstring), which is enough to matter
    for eta3 and eta7. Never silently mix the two: they are cached under
    different keys precisely so a case that has both cannot accidentally
    return the wrong one. On the backward-facing step the fallback is refused
    and a missing `yWall` raises FileNotFoundError.
    """
    case = Path(case)
    field_dir = Path(field_dir) if field_dir is not None else case

    if time is not None:
        ywall_path = field_dir / time / "yWall"
        cache_key = f"wallDistance_yWall_{field_dir.name}_{time}.npy"
        cache = _cache_dir(case) / cache_key
        if cache.exists() and not force:
            return np.load(cache)
        if ywall_path.exists():
            n_cells = read_cell_centres(case).shape[0]
            y = read_field(ywall_path, n_cells=n_cells).values
            np.save(cache, y)
            return y
        if _is_bfs_case(case):
            raise FileNotFoundError(
                f"no yWall field at {ywall_path}: the backward-facing step always "
                "uses the solver's own meshWave wall distance; write it with "
                "scripts/build_bfs_case.sh or scripts/write_wall_distance.sh")
        warnings.warn(
            f"no yWall field at {ywall_path}; falling back to the KD-tree "
            "wall-distance estimate, which disagrees with OpenFOAM's own "
            "meshWave field by up to 0.66% -- "
            "eta3 and eta7 computed from it will not exactly match the "
            "in-solver evaluation.",
            RuntimeWarning, stacklevel=2,
        )
    elif _is_bfs_case(case):
        raise FileNotFoundError(
            f"{case}: wall distance requested without a time on the backward-facing "
            "step; the step has no KD-tree fallback, pass the time holding yWall")

    cache = _cache_dir(case) / "wallDistance.npy"
    if cache.exists() and not force:
        return np.load(cache)

    centres = read_cell_centres(case)
    wall_pts = []
    for patch in wall_patches(case):
        fc, _ = patch_face_geometry(case, patch)
        wall_pts.append(fc)
    if not wall_pts:
        raise ValueError(f"{case}: no patch of type wall in constant/polyMesh/boundary")
    wall_pts = np.vstack(wall_pts)
    tree = cKDTree(wall_pts)
    y, _ = tree.query(centres)
    np.save(cache, y)
    return y


def validate_wall_distance(case, time: Optional[str] = None) -> Dict[str, float]:
    """Cross-check `wall_distance` against y implied by yPlus and
    wallShearStress at the bottomWall-adjacent cells: y = yPlus*nu/u_tau,
    u_tau = sqrt(|tau_wall|). Returns the max/mean relative difference."""
    from fiml.io import boundary_face_owner_cells, read_patch_field_value
    from fiml.config import load_case_json

    case = Path(case)
    time = time or latest_time(case)
    nu = load_case_json(case).nu

    y = wall_distance(case)
    owner = boundary_face_owner_cells(case, "bottomWall")
    tau = read_patch_field_value(case / time / "wallShearStress", "bottomWall")
    yplus = read_patch_field_value(case / time / "yPlus", "bottomWall")
    u_tau = np.sqrt(np.linalg.norm(tau, axis=1))
    y_from_yplus = yplus * nu / u_tau
    y_kdtree = y[owner]
    rel = np.abs(y_kdtree - y_from_yplus) / y_from_yplus
    return {"max_rel_diff": float(rel.max()), "mean_rel_diff": float(rel.mean())}


# --------------------------------------------------------------------------- #
# Gradients (from OpenFOAM, never recomputed by finite differences)
# --------------------------------------------------------------------------- #

def _run_openfoam(cmd: str, cwd, timeout=300) -> subprocess.CompletedProcess:
    root = os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2]))
    full = f"source {root}/env/activate.sh >/dev/null 2>&1 && {cmd}"
    return subprocess.run(
        ["bash", "-lc", full], cwd=cwd, capture_output=True, text=True, timeout=timeout,
    )


def ensure_gradients(case, time: Optional[str] = None) -> Dict[str, Path]:
    """Make sure grad(U), grad(p), grad(nuTilda) exist at `time` (computed
    once via `postProcess -func "grad(<field>)"` and left in the time
    directory, exactly like the wallShearStress/yPlus function-object
    outputs already there); return their paths."""
    case = Path(case)
    time = time or latest_time(case)
    time_dir = case / time
    wanted = {"U": "grad(U)", "p": "grad(p)", "nuTilda": "grad(nuTilda)"}
    paths = {}
    for src_field, out_name in wanted.items():
        out_path = time_dir / out_name
        if not out_path.exists():
            result = _run_openfoam(
                f'postProcess -case . -time {time} -func "grad({src_field})"',
                cwd=case,
            )
            if result.returncode != 0 or not out_path.exists():
                raise RuntimeError(
                    f"grad({src_field}) failed for {case} at {time}:\n"
                    f"{result.stdout}\n{result.stderr}"
                )
        paths[src_field] = out_path
    return paths


# --------------------------------------------------------------------------- #
# Spalart-Allmaras protected-function reimplementation
# --------------------------------------------------------------------------- #

@dataclass
class SATerms:
    chi: np.ndarray
    fv1: np.ndarray
    fv2: np.ndarray
    magS_SA: np.ndarray
    magOmega_SA: np.ndarray
    Stilda: np.ndarray
    fw: np.ndarray
    r: np.ndarray


def spalart_allmaras_terms(nuTilda: np.ndarray, gradU: np.ndarray, y: np.ndarray, nu: float) -> SATerms:
    """gradU: (N, 3, 3) in OpenFOAM's own fvc::grad(U) convention,
    gradU[n, i, j] = dU_j/dx_i: the FIRST index is the differentiation
    direction, the second is the velocity component (betaFeatures.H line 46).
    Only symmetric and full-contraction combinations of gradU are formed
    here (S = symm, Omega = skew, and the invariants S:S and Omega:Omega),
    all of which are unchanged by a transpose, so nothing downstream depends
    on which of the two conventions the array arrived in. A future feature
    built from a single off-diagonal component would.
    y: wall distance (dTilda for plain SA)."""
    S = 0.5 * (gradU + gradU.transpose(0, 2, 1))
    Omega = 0.5 * (gradU - gradU.transpose(0, 2, 1))
    magS2 = np.einsum("nij,nij->n", S, S)
    magOmega2 = np.einsum("nij,nij->n", Omega, Omega)
    magS_SA = np.sqrt(2.0 * magS2)
    magOmega_SA = np.sqrt(2.0 * magOmega2)

    chi = nuTilda / nu
    chi3 = chi ** 3
    fv1 = chi3 / (chi3 + CV1 ** 3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)

    y2 = y ** 2
    Stilda_raw = magOmega_SA + fv2 * nuTilda / (KAPPA ** 2 * y2)
    Stilda = np.maximum(Stilda_raw, CS * magOmega_SA)

    r = np.minimum(nuTilda / (np.maximum(Stilda, 1e-30) * (KAPPA * y) ** 2), 10.0)
    g = r + CW2 * (r ** 6 - r)
    fw = g * ((1.0 + CW3 ** 6) / (g ** 6 + CW3 ** 6)) ** (1.0 / 6.0)

    return SATerms(chi, fv1, fv2, magS_SA, magOmega_SA, Stilda, fw, r)


# --------------------------------------------------------------------------- #
# Main feature computation
# --------------------------------------------------------------------------- #

@dataclass
class FeatureSet:
    eta: Dict[str, np.ndarray]
    y: np.ndarray
    sa: SATerms
    U: np.ndarray
    p: np.ndarray
    nuTilda: np.ndarray
    nut: np.ndarray
    gradU: np.ndarray
    gradP: np.ndarray
    gradNuTilda: np.ndarray


def compute_features(case, time: Optional[str] = None, nu: Optional[float] = None) -> FeatureSet:
    """Compute eta1..eta7 (and the intermediate fields) on `case` at `time`
    (default: latest_time). `nu` defaults to the value in case.json."""
    case = Path(case)
    time = time or latest_time(case)
    if nu is None:
        from fiml.config import load_case_json
        nu = load_case_json(case).nu

    n_cells = read_cell_centres(case).shape[0]

    U = read_field(case / time / "U", n_cells=n_cells).values
    p = read_field(case / time / "p", n_cells=n_cells).values
    nuTilda = read_field(case / time / "nuTilda", n_cells=n_cells).values
    nut = read_field(case / time / "nut", n_cells=n_cells).values

    grad_paths = ensure_gradients(case, time)
    gradU_flat = read_field(grad_paths["U"], n_cells=n_cells).values
    gradP = read_field(grad_paths["p"], n_cells=n_cells).values
    gradNuTilda = read_field(grad_paths["nuTilda"], n_cells=n_cells).values
    gradU = gradU_flat.reshape(n_cells, 3, 3)

    y = wall_distance(case, time=time)
    sa = spalart_allmaras_terms(nuTilda, gradU, y, nu)

    S = 0.5 * (gradU + gradU.transpose(0, 2, 1))
    Omega = 0.5 * (gradU - gradU.transpose(0, 2, 1))
    magS2 = np.einsum("nij,nij->n", S, S)
    magOmega2 = np.einsum("nij,nij->n", Omega, Omega)

    eta = {}

    # eta1: 0.5*(|Omega|^2 - |S|^2) normalized by |S|^2
    q1 = 0.5 * (magOmega2 - magS2)
    eta["eta1"] = _normalize(q1, magS2)

    # eta2: nuTilda normalized by 100*nu
    eta["eta2"] = _normalize(nuTilda, np.full(n_cells, 100.0 * nu))

    # eta3: sqrt(kProxy)*y/nu normalized by 50, kProxy = nut*magS_SA/0.31
    kProxy = np.maximum(nut * sa.magS_SA / 0.31, 0.0)
    q3 = np.sqrt(kProxy) * y / nu
    eta["eta3"] = _normalize(q3, np.full(n_cells, 50.0))

    # eta4: production Cb1*Stilda*nuTilda normalized by destruction
    #       Cw1*fw*(nuTilda/y)^2
    q4 = CB1 * sa.Stilda * nuTilda
    qstar4 = CW1 * sa.fw * (nuTilda / y) ** 2
    eta["eta4"] = _normalize(q4, qstar4)

    # eta5: U . grad(p) normalized by |grad p| |U|
    q5 = np.einsum("ni,ni->n", U, gradP)
    qstar5 = np.linalg.norm(gradP, axis=1) * np.linalg.norm(U, axis=1)
    eta["eta5"] = _normalize(q5, qstar5)

    # eta6: U_i U_j dU_j/dx_i = U . (gradU . U) normalized by |U|^2 * magS_SA
    # (OpenFOAM convention, betaFeatures.H line 49; the double contraction is
    #  the same number under either index convention, U_i U_j being symmetric)
    q6 = np.einsum("ni,nij,nj->n", U, gradU, U)
    qstar6 = np.einsum("ni,ni->n", U, U) * sa.magS_SA
    eta["eta6"] = _normalize(q6, qstar6)

    # eta7: |grad nuTilda| * y / nuTilda normalized by 1
    nuTilda_safe = np.maximum(nuTilda, 1e-30)
    q7 = np.linalg.norm(gradNuTilda, axis=1) * y / nuTilda_safe
    eta["eta7"] = _normalize(q7, np.ones(n_cells))

    return FeatureSet(
        eta=eta, y=y, sa=sa, U=U, p=p, nuTilda=nuTilda, nut=nut,
        gradU=gradU, gradP=gradP, gradNuTilda=gradNuTilda,
    )


# --------------------------------------------------------------------------- #
# Region masks
# --------------------------------------------------------------------------- #

def region_masks(centres: np.ndarray, features: FeatureSet, y: np.ndarray, h: float = 1.0,
                 subset: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Boolean masks, mutually exclusive, in priority order:
    attached boundary layer, recirculation, shear layer, core (the rest).

    `subset` (optional boolean mask over all cells): the 90th percentile of
    the strain rate that defines the shear layer is taken over these cells
    only. On the backward-facing step this is the correction window, because
    over the whole domain the 130 H inflow channel sets the threshold (a
    small-mask failure in a new form). The masks themselves still cover every
    cell; report their cell counts beside any statistic.
    """
    Ux = features.U[:, 0]
    magS_SA = features.sa.magS_SA

    attached_bl = (y < 0.1 * h) & (Ux > 0)
    recirculation = (~attached_bl) & (Ux < 0)
    if subset is None:
        threshold = np.percentile(magS_SA, 90)
    else:
        threshold = np.percentile(magS_SA[np.asarray(subset, dtype=bool)], 90)
    shear_layer = (~attached_bl) & (~recirculation) & (magS_SA > threshold)
    core = ~(attached_bl | recirculation | shear_layer)

    return {
        "attached_bl": attached_bl,
        "recirculation": recirculation,
        "shear_layer": shear_layer,
        "core": core,
    }
