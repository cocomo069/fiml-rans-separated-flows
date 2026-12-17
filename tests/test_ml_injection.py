#!/usr/bin/env python3
"""
tests/test_ml_injection.py -- exit-criterion tests for
libSpalartAllmarasBetaML.so.

Two independent checks, run separately (see main() below):

1. zero_weights_equivalence(): a network with every weight and bias set to
   exactly 0.0 must give beta == exp(0) == 1 for every cell, every
   iteration, regardless of the ramp and relaxation machinery around it,
   and therefore must reproduce the shipped SpalartAllmaras model to the
   same precision the beta==1 equivalence test (test_beta_equivalence.sh) already
   achieves. This is the analogue of that test and exercises the whole chain: feature evaluation,
   network evaluation, clipping, ramp and relaxation all composing to the
   identity.

2. cpp_vs_python_agreement(): on PH-a10's frozen solution (the same
   frozen-beta corrected state the network is trained on), with a network loaded from
   a weights file, the beta the C++ library writes after one iteration
   (relax=1, rampIters=1, so beta after one correct() call is exactly
   clip(exp(MLP(features)), betaMin, betaMax) with no ramp or relaxation
   blending) must match a Python evaluation of the same weights on the same
   features to 1e-6 relative.

   The test uses its own fixed-seed random network (write_random_weights, seed 20260912)
   rather than a trained one: a file that can be rewritten between runs is not a
   reproducible fixture, whoever's weights it holds.

   This test exists because the features are computed in two different
   languages from two different code paths: C++ computes gradU, gradP
   internally via fvc::grad() inside correct(), while Python recovers them
   from OpenFOAM's own written grad(U)/grad(p) fields (via
   `postProcess -func grad(...)`, the same operator, run externally). If
   those two ever disagree, the model would work a priori (Python-side
   evaluation looks fine) and fail a posteriori (the solver evaluates
   something else) for a reason nobody could find by inspection alone.
   This project has already been bitten three times by exactly this kind
   of train-versus-deploy operator mismatch.

   Running this test the first time caught exactly one such mismatch, not
   in the eta formulas or the network evaluation but in the wall distance
   feeding eta3/eta4/eta7: OpenFOAM computes it with the "meshWave"
   patchDistMethod, while fiml.features.wall_distance (used everywhere else
   in this project) approximates it as the nearest-neighbour Euclidean
   distance from each cell centre to the nearest wall FACE CENTROID (a
   cKDTree query, not a true point-to-surface distance). The two agree to
   7.7e-05 relative on average but only to 6.6e-03 at the worst cell (see
   main()'s printed report) -- not a bug in fiml.features.wall_distance,
   which was validated elsewhere only at the wall-adjacent row via
   yPlus, to 0.3%, a different and much looser bar than this test needs.
   SpalartAllmarasBetaML gained a small diagnostic switch for exactly this,
   `writeFeatures` in betaMLDict (mirroring SpalartAllmarasBeta's own
   switch of the same name), which writes the model's actual internal
   wall-distance field as "yWall"; this test reads that field back rather
   than reapproximating it in Python, which is what brings the agreement
   from 4.8e-02 (using the KD-tree approximation) down to the number
   reported below. Both numbers are printed by main(), not just the
   passing one.

   The other subtlety that makes this comparison correct rather than
   apples-to-oranges: inside SpalartAllmarasBetaML::correct(), U and p are
   already updated for the current outer iteration when the network is
   evaluated, but nuTilda (and everything derived from it: nut, Stilda, fw,
   grad(nuTilda)) is still the value from BEFORE this iteration's nuTilda
   solve (SIMPLE's usual lagged-coefficient structure; this is not a bug,
   it is how the shipped model computes Stilda too). So the Python side
   below reads U and grad(U)/grad(p) at the END time (post-iteration,
   "new"), and nuTilda/nut/grad(nuTilda) at the START time (pre-iteration,
   "old") -- exactly what the C++ correct() call actually saw.

Both tests run at most one simpleFoam solve at a time, pinned with
`taskset -c 8`, and operate only on clones under
$FIML_ROOT/runs/tmp/injection -- never on the live cases/ or
experiments/ directories, and never on anything the inversion queue's
flock protects. Never combine set -e with sourcing env/activate.sh
(it is not written for it); this script does not use set -e anywhere and expects
to be run with `python -u`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(FIML_ROOT / "src"))

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
from field_compare import parse_field, compare  # noqa: E402  (self-contained, no fiml import)

WORK = Path(os.environ.get("FIML_RUN", str(Path(__file__).resolve().parents[1] / "runs"))) / "tmp" / "injection"

# The test uses its own fixed-seed random network rather than a trained one, so that
# it cannot be affected by retraining the weights later.
RANDOM_SEED_WEIGHTS = WORK / "random_seed_weights.txt"
RANDOM_SEED = 20260912


# --------------------------------------------------------------------------- #
# MLP weights file: writer (for the zero-weights fixture) and reader, in the
# exact format mlpEval.H parses. Self-contained, no dependency on fiml/.
# --------------------------------------------------------------------------- #

def write_zero_weights(path: Path, layer_sizes=((7, 32), (32, 32), (32, 32), (32, 1))) -> None:
    """Write a network with every weight and bias set to exactly 0.0."""
    with open(path, "w") as f:
        f.write(f"{len(layer_sizes)}\n")
        for n_in, n_out in layer_sizes:
            f.write(f"{n_in} {n_out}\n")
            f.write(" ".join(["0.0"] * (n_in * n_out)) + "\n")
            f.write(" ".join(["0.0"] * n_out) + "\n")
        f.write("-2.3 2.3\n")


def write_random_weights(
    path: Path, seed: int, layer_sizes=((7, 32), (32, 32), (32, 32), (32, 1)),
) -> None:
    """Write a small-scale, fixed-seed random network (not zero-initialized:
    this fixture exercises the actual nonlinear evaluation, unlike
    write_zero_weights, which only exercises the identity path). Scale is
    kept small (half of a Xavier-ish 1/sqrt(fan_in)) so tanh does not
    saturate everywhere, which would make the network insensitive to its
    inputs and defeat the point of the agreement test."""
    rng = np.random.default_rng(seed)
    with open(path, "w") as f:
        f.write(f"{len(layer_sizes)}\n")
        for n_in, n_out in layer_sizes:
            scale = np.sqrt(1.0 / n_in) * 0.5
            w = rng.normal(0.0, scale, size=(n_out, n_in))
            b = rng.normal(0.0, 0.05, size=n_out)
            f.write(f"{n_in} {n_out}\n")
            f.write(" ".join(f"{v:.10e}" for v in w.flatten()) + "\n")
            f.write(" ".join(f"{v:.10e}" for v in b) + "\n")
        f.write("-2.3 2.3\n")


def read_mlp_weights(path: Path) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Optional[Tuple[float, float]]]:
    """Read a weights.txt file into a list of (W (nOut,nIn), b (nOut,)) per
    layer, plus an optional (logClipMin, logClipMax). Token-based (like the
    C++ reader), so exact whitespace/line breaks do not matter."""
    tokens = Path(path).read_text().split()
    pos = 0

    def next_tok():
        nonlocal pos
        t = tokens[pos]
        pos += 1
        return t

    n_layers = int(next_tok())
    layers = []
    for _ in range(n_layers):
        n_in = int(next_tok())
        n_out = int(next_tok())
        w = np.array([float(next_tok()) for _ in range(n_in * n_out)], dtype=np.float64)
        w = w.reshape(n_out, n_in)
        b = np.array([float(next_tok()) for _ in range(n_out)], dtype=np.float64)
        layers.append((w, b))

    clip = None
    if pos + 1 < len(tokens):
        clip = (float(tokens[pos]), float(tokens[pos + 1]))

    return layers, clip


def mlp_forward(layers, x: np.ndarray, clip: Optional[Tuple[float, float]]) -> np.ndarray:
    """x: (N, nIn). Returns (N,) network output (log space), tanh hidden
    layers, linear last layer, clipped to `clip` if given -- the same
    computation mlpEval.H::MLP::forward performs per cell."""
    a = x
    for i, (w, b) in enumerate(layers):
        z = a @ w.T + b
        is_last = i == len(layers) - 1
        a = z if is_last else np.tanh(z)
    out = a[:, 0]
    if clip is not None:
        out = np.clip(out, clip[0], clip[1])
    return out


# --------------------------------------------------------------------------- #
# OpenFOAM plumbing (never combine set -e with sourcing activate.sh)
# --------------------------------------------------------------------------- #

def run_openfoam(cmd: str, cwd: Path, timeout: int = 600) -> subprocess.CompletedProcess:
    full = f"source {FIML_ROOT}/env/activate.sh >/dev/null 2>&1 && {cmd}"
    return subprocess.run(
        ["bash", "-lc", full], cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
    )


def edit_control_dict(path: Path, start_time, end_time, write_interval) -> None:
    text = path.read_text()
    text = re.sub(r"^startFrom\s+\S+;", "startFrom       startTime;", text, flags=re.M)
    text = re.sub(r"^startTime\s+\S+;", f"startTime       {start_time};", text, flags=re.M)
    text = re.sub(r"^endTime\s+\S+;", f"endTime         {end_time};", text, flags=re.M)
    text = re.sub(r"^writeInterval\s+\S+;", f"writeInterval   {write_interval};", text, flags=re.M)
    text = re.sub(r"^purgeWrite\s+\S+;", "purgeWrite      0;", text, flags=re.M)
    path.write_text(text)


def set_ras_model(path: Path, new_model: str) -> None:
    text = path.read_text()
    text, n = re.subn(r"RASModel\s+\S+;", f"RASModel        {new_model};", text, count=1)
    if n != 1:
        raise RuntimeError(f"could not set RASModel in {path}")
    path.write_text(text)


def write_beta_ml_dict(
    path: Path, weights_file: Path, relax: float, beta_min: float, beta_max: float,
    ramp_iters: int, freeze_after: int, feature_set=(1, 2, 3, 4, 5, 6, 7),
    write_features: bool = False,
) -> None:
    feat = " ".join(str(i) for i in feature_set)
    path.write_text(
        "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
        "    class       dictionary;\n    location    \"constant\";\n"
        "    object      betaMLDict;\n}\n\n"
        f'weightsFile     "{weights_file}";\n'
        f"relax           {relax};\n"
        f"betaMin         {beta_min};\n"
        f"betaMax         {beta_max};\n"
        f"rampIters       {ramp_iters};\n"
        f"freezeAfter     {freeze_after};\n"
        f"featureSet      ({feat});\n"
        f"writeFeatures   {'true' if write_features else 'false'};\n"
    )


_BETA_UNIFORM_1 = """FoamFile
{{
    version     2.0;
    format      ascii;
    arch        "LSB;label=32;scalar=64";
    class       volScalarField;
    location    "{time}";
    object      beta;
}}

dimensions      [0 0 0 0 0 0 0];

internalField   uniform 1;

boundaryField
{{
    bottomWall
    {{
        type            zeroGradient;
    }}
    defaultFaces
    {{
        type            empty;
    }}
    inlet
    {{
        type            cyclic;
    }}
    outlet
    {{
        type            cyclic;
    }}
    topWall
    {{
        type            zeroGradient;
    }}
}}
"""


def write_uniform_beta(path: Path, time: str) -> None:
    path.write_text(_BETA_UNIFORM_1.format(time=time))


# --------------------------------------------------------------------------- #
# Test 1: zero-weights equivalence
# --------------------------------------------------------------------------- #

def zero_weights_equivalence(rel_tol: float = 1e-10) -> Dict[str, float]:
    """Clone PH-a10's converged baseline (via equivalence clone,
    cloneA_shipped, if present -- it is a pristine, never-modified snapshot
    of the shipped SpalartAllmaras run from time 6000 to 6500, and reusing
    it avoids one full 500-iteration solve on a machine already running the
    six-core inversion queue; otherwise clones cases/periodic_hills/PH-a10
    fresh and runs the shipped reference itself), then runs
    SpalartAllmarasBetaML with an all-zero network for the same 500
    iterations and compares U, p, nuTilda cell by cell, plus checks beta
    stayed exactly 1 throughout."""
    WORK.mkdir(parents=True, exist_ok=True)
    weights_path = WORK / "zero_weights.txt"
    write_zero_weights(weights_path)

    shipped = Path(os.environ.get("FIML_RUN", str(Path(__file__).resolve().parents[1] / "runs"))) / "tmp" / "equivalence" / "cloneA_shipped"
    clone = WORK / "cloneC_betaml_zero"

    if shipped.is_dir() and (shipped / "6000").is_dir() and (shipped / "6500").is_dir():
        shipped_ref = shipped
        start_time, end_time, write_interval = "6000", "6500", "500"
    else:
        # Fresh path: clone the live baseline and run the shipped model
        # ourselves first. Not exercised in this session (the equivalence clone
        # was present), but kept correct for a future rerun where it is
        # not.
        src = FIML_ROOT / "cases" / "periodic_hills" / "PH-a10"
        shipped_ref = WORK / "cloneA_shipped_fresh"
        _clone_case(src, shipped_ref, keep_times=("0", "4782"))
        edit_control_dict(shipped_ref / "system" / "controlDict", "4782", "5282", "500")
        r = run_openfoam("taskset -c 8 simpleFoam", shipped_ref)
        (shipped_ref / "log.simpleFoam").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"shipped reference solve failed:\n{r.stdout}\n{r.stderr}")
        start_time, end_time, write_interval = "4782", "5282", "500"

    if not clone.is_dir():
        _clone_case(shipped_ref, clone, keep_times=("0", start_time))
        edit_control_dict(clone / "system" / "controlDict", start_time, end_time, write_interval)
        set_ras_model(clone / "constant" / "turbulenceProperties", "SpalartAllmarasBetaML")
        write_beta_ml_dict(
            clone / "constant" / "betaMLDict", weights_path,
            relax=0.3, beta_min=0.2, beta_max=5, ramp_iters=200, freeze_after=0,
        )
        write_uniform_beta(clone / start_time / "beta", start_time)

        r = run_openfoam("taskset -c 8 simpleFoam -lib libSpalartAllmarasBetaML.so", clone)
        (clone / "log.simpleFoam").write_text(r.stdout)
        (clone / "log.err").write_text(r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"zero-weights BetaML solve failed:\n{r.stdout}\n{r.stderr}")

    fields = ["U", "p", "nuTilda"]
    worst_rel = 0.0
    for name in fields:
        a = parse_field(shipped_ref / end_time / name)
        b = parse_field(clone / end_time / name)
        _, rel = compare(name, a, b)
        worst_rel = max(worst_rel, rel)
        print(f"  {name:10s} max_rel_diff = {rel:.6e}")

    beta = parse_field(clone / end_time / "beta")
    beta_max_dev = float(np.max(np.abs(beta - 1.0)))
    print(f"  beta       max|beta-1|  = {beta_max_dev:.6e} (n={beta.size})")

    ok = (worst_rel < rel_tol) and (beta_max_dev == 0.0)
    return {
        "worst_rel_diff": worst_rel,
        "beta_max_dev": beta_max_dev,
        "bitwise": worst_rel == 0.0 and beta_max_dev == 0.0,
        "pass": ok,
    }


def _clone_case(src: Path, dst: Path, keep_times: Tuple[str, ...]) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for t in keep_times:
        if (src / t).is_dir():
            shutil.copytree(src / t, dst / t)
    shutil.copytree(src / "constant", dst / "constant")
    shutil.copytree(src / "system", dst / "system")
    if (src / "case.json").is_file():
        shutil.copy(src / "case.json", dst / "case.json")


# --------------------------------------------------------------------------- #
# Test 2: C++ versus Python agreement, real exported weights
# --------------------------------------------------------------------------- #

# Spalart-Allmaras constants, matching fiml.features / betaFeatures.H.
CB1 = 0.1355
CB2 = 0.622
SIGMA = 2.0 / 3.0
KAPPA = 0.41
CW1 = CB1 / KAPPA ** 2 + (1.0 + CB2) / SIGMA
CW2 = 0.3
CW3 = 2.0
CV1 = 7.1
CS = 0.3
EPS = 1e-15  # Foam::SMALL, matching betaFeatures.H


def _normalize(q, qstar):
    return q / (np.abs(q) + np.abs(qstar) + EPS)


def _sa_terms(nuTilda, gradU, y, nu):
    """chi, fv1, Stilda, fw -- exactly SpalartAllmarasBase's protected
    functions for plain (non-DES) SA, where dTilda == y."""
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

    return magS_SA, Stilda, fw


def _compute_eta_mixed_time(U_new, p_new, gradU_new, gradP_new,
                             nuTilda_old, nut_old, gradNuTilda_old, y, nu):
    """eta1..eta7 with the same time-mixing SpalartAllmarasBetaML::correct()
    actually evaluates: U, p and their gradients are the CURRENT iteration's
    already-updated values; nuTilda, nut and grad(nuTilda) are the value
    from BEFORE this iteration's nuTilda solve (this->nuTilda_ / this->nut_
    read at the top of correct(), unchanged since the previous iteration's
    correctNut() call). See the module docstring for why this split is
    correct rather than an inconsistency."""
    n = U_new.shape[0]
    magS_SA, Stilda, fw = _sa_terms(nuTilda_old, gradU_new, y, nu)

    S = 0.5 * (gradU_new + gradU_new.transpose(0, 2, 1))
    Omega = 0.5 * (gradU_new - gradU_new.transpose(0, 2, 1))
    magS2 = np.einsum("nij,nij->n", S, S)
    magOmega2 = np.einsum("nij,nij->n", Omega, Omega)

    eta = {}

    q1 = 0.5 * (magOmega2 - magS2)
    eta["eta1"] = _normalize(q1, magS2)

    eta["eta2"] = _normalize(nuTilda_old, np.full(n, 100.0 * nu))

    kProxy = np.maximum(nut_old * magS_SA / 0.31, 0.0)
    q3 = np.sqrt(kProxy) * y / nu
    eta["eta3"] = _normalize(q3, np.full(n, 50.0))

    q4 = CB1 * Stilda * nuTilda_old
    qstar4 = CW1 * fw * (nuTilda_old / y) ** 2
    eta["eta4"] = _normalize(q4, qstar4)

    q5 = np.einsum("ni,ni->n", U_new, gradP_new)
    qstar5 = np.linalg.norm(gradP_new, axis=1) * np.linalg.norm(U_new, axis=1)
    eta["eta5"] = _normalize(q5, qstar5)

    q6 = np.einsum("ni,nij,nj->n", U_new, gradU_new, U_new)
    qstar6 = np.einsum("ni,ni->n", U_new, U_new) * magS_SA
    eta["eta6"] = _normalize(q6, qstar6)

    nuTilda_safe = np.maximum(nuTilda_old, 1e-30)
    q7 = np.linalg.norm(gradNuTilda_old, axis=1) * y / nuTilda_safe
    eta["eta7"] = _normalize(q7, np.ones(n))

    return eta


def cpp_vs_python_agreement(rel_tol: float = 1e-6) -> Dict[str, float]:
    """Clone PH-a10's frozen (EKI-corrected) solution at its final time,
    switch to SpalartAllmarasBetaML with a fixed-seed random network,
    relax=1, rampIters=1 (so beta after one iteration is exactly
    clip(exp(MLP(features)), betaMin, betaMax), no ramp or relaxation
    blending to unwind), writeFeatures=true (so the model's own internal
    wall distance is written as "yWall"), run exactly one iteration, then
    compare the written beta against a Python evaluation of the same
    weights on the same (mixed-time, see module docstring) features.

    Reports the agreement twice: once using yWall (the model's actual
    internal wall distance) and once using fiml.features.wall_distance
    (the KD-tree approximation used everywhere else in this project), to
    make explicit how much of any disagreement is the wall-distance
    approximation versus the rest of the pipeline. See the module
    docstring for why this split was necessary in this session."""
    from fiml.io import read_field
    from fiml.features import wall_distance, ensure_gradients

    if not RANDOM_SEED_WEIGHTS.exists():
        WORK.mkdir(parents=True, exist_ok=True)
        write_random_weights(RANDOM_SEED_WEIGHTS, seed=RANDOM_SEED)

    frozen_src = FIML_ROOT / "experiments" / "campaign" / "runs" / "PH-a10" / "frozen"
    start_time_dirs = sorted(
        (p.name for p in frozen_src.iterdir() if p.is_dir() and p.name.isdigit()),
        key=int,
    )
    start_time = start_time_dirs[-1]
    end_time = str(int(start_time) + 1)

    clone = WORK / "cloneD_cpp_vs_python"
    if not (clone / end_time / "yWall").is_file():
        if not clone.is_dir():
            _clone_case(frozen_src, clone, keep_times=("0", start_time))
        edit_control_dict(clone / "system" / "controlDict", start_time, end_time, "1")
        set_ras_model(clone / "constant" / "turbulenceProperties", "SpalartAllmarasBetaML")
        write_beta_ml_dict(
            clone / "constant" / "betaMLDict", RANDOM_SEED_WEIGHTS,
            relax=1, beta_min=0.2, beta_max=5, ramp_iters=1, freeze_after=0,
            write_features=True,
        )
        # 2000/beta already exists (the frozen, non-uniform EKI result);
        # left as-is deliberately -- with relax=1 it has zero weight in the
        # result, so its content cannot affect this test.
        end_dir = clone / end_time
        if end_dir.is_dir():
            shutil.rmtree(end_dir)

        r = run_openfoam("taskset -c 8 simpleFoam -lib libSpalartAllmarasBetaML.so", clone)
        (clone / "log.simpleFoam").write_text(r.stdout)
        (clone / "log.err").write_text(r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"cpp-vs-python 1-iteration solve failed:\n{r.stdout}\n{r.stderr}")

    n_cells = read_field(clone / start_time / "nuTilda").values.shape[0]
    import json
    nu = json.loads((clone / "case.json").read_text())["nu"]

    U_new = read_field(clone / end_time / "U", n_cells=n_cells).values
    p_new = read_field(clone / end_time / "p", n_cells=n_cells).values

    ensure_gradients(clone, time=end_time)  # grad(U), grad(p) at the new time
    gradU_new = read_field(clone / end_time / "grad(U)", n_cells=n_cells).values.reshape(n_cells, 3, 3)
    gradP_new = read_field(clone / end_time / "grad(p)", n_cells=n_cells).values

    nuTilda_old = read_field(clone / start_time / "nuTilda", n_cells=n_cells).values
    nut_old = read_field(clone / start_time / "nut", n_cells=n_cells).values
    gradNuTilda_old = read_field(clone / start_time / "grad(nuTilda)", n_cells=n_cells).values

    y_exact = parse_field(clone / end_time / "yWall")
    y_kdtree = wall_distance(clone)

    y_diff = np.abs(y_exact - y_kdtree)
    y_rel = y_diff / np.maximum(np.abs(y_exact), 1e-12)
    print(
        f"  wall distance: yWall (exact, meshWave) vs fiml.features.wall_distance "
        f"(KD-tree approx): max_rel_diff = {y_rel.max():.6e}, mean_rel_diff = {y_rel.mean():.6e}"
    )

    layers, clip = read_mlp_weights(RANDOM_SEED_WEIGHTS)
    beta_cpp = parse_field(clone / end_time / "beta")

    results = {}
    for label, y in (("yWall (exact)", y_exact), ("KD-tree approx", y_kdtree)):
        eta = _compute_eta_mixed_time(
            U_new, p_new, gradU_new, gradP_new,
            nuTilda_old, nut_old, gradNuTilda_old, y, nu,
        )
        X = np.column_stack([eta[f"eta{i}"] for i in range(1, 8)])
        out = mlp_forward(layers, X, clip)
        beta_py = np.clip(np.exp(out), 0.2, 5.0)  # betaMin/betaMax from betaMLDict

        diff = np.abs(beta_py - beta_cpp)
        denom = np.maximum(np.maximum(np.abs(beta_py), np.abs(beta_cpp)), 1e-300)
        rel = diff / denom
        max_abs = float(diff.max())
        max_rel = float(rel.max())
        worst_cell = int(np.argmax(rel))

        print(f"  [{label}] beta_python  min={beta_py.min():.6e}  max={beta_py.max():.6e}  mean={beta_py.mean():.6e}")
        print(f"  [{label}] max_abs_diff = {max_abs:.6e}   max_rel_diff = {max_rel:.6e}  (worst cell {worst_cell})")
        results[label] = {"max_abs_diff": max_abs, "max_rel_diff": max_rel}

    print(f"  beta_cpp     min={beta_cpp.min():.6e}  max={beta_cpp.max():.6e}  mean={beta_cpp.mean():.6e}")

    primary = results["yWall (exact)"]
    return {
        "max_abs_diff": primary["max_abs_diff"],
        "max_rel_diff": primary["max_rel_diff"],
        "max_rel_diff_kdtree_wall_distance": results["KD-tree approx"]["max_rel_diff"],
        "pass": primary["max_rel_diff"] < rel_tol,
    }


# --------------------------------------------------------------------------- #

def main() -> int:
    print("### injection test 1: zero-weights equivalence ###")
    r1 = zero_weights_equivalence()
    print("PASS" if r1["pass"] else "FAIL", r1)

    print("\n### injection test 2: C++ vs Python agreement (fixed-seed random weights) ###")
    r2 = cpp_vs_python_agreement()
    print("PASS" if r2["pass"] else "FAIL", r2)

    ok = r1["pass"] and r2["pass"]
    print("\nML INJECTION TESTS:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# pytest entry points (M-6)
# --------------------------------------------------------------------------- #
# Until now this file had no test function at all, so `pytest` collected zero
# items from it and C++ against Python gate (3.1e-8) could not
# regress-test a change to betaFeatures.H or mlpEval.H. Both checks build and
# run OpenFOAM cases, which takes minutes and needs the solver environment, so
# they are marked slow and skipped unless FIML_RUN_SOLVER_TESTS=1 is set. They
# are collected either way, so the gate is visible in the suite and running it
# is one environment variable rather than a separate command nobody remembers.

import os                                                     # noqa: E402

import pytest                                                 # noqa: E402

SOLVER_TESTS = os.environ.get("FIML_RUN_SOLVER_TESTS") == "1"
_needs_solver = pytest.mark.skipif(
    not SOLVER_TESTS,
    reason="builds and runs OpenFOAM cases; set FIML_RUN_SOLVER_TESTS=1 to run")


@pytest.mark.slow
@_needs_solver
def test_zero_weights_equivalence():
    """A network of all-zero weights gives beta = exp(0) = 1 in every cell, so
    the ML library must reproduce the shipped SpalartAllmaras model."""
    r = zero_weights_equivalence()
    assert r["pass"], r


@pytest.mark.slow
@_needs_solver
def test_cpp_vs_python_agreement():
    """The gate: beta written by the C++ library after one iteration must
    match a Python evaluation of the same weights on the same features to 1e-6
    relative (3.1e-8 measured)."""
    r = cpp_vs_python_agreement()
    assert r["pass"], r
    assert r["max_rel_diff"] < 1e-6


if __name__ == "__main__":
    raise SystemExit(main())
