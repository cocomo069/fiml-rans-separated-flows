#!/usr/bin/env python
"""
fiml.train -- beta_ML = exp(N(eta)) trained on the inverted correction
fields, plus tree comparators, feature ablations and the a priori diagnostics
that matter for this problem (masked R^2, permutation importance, and the
within-bin between-case spread that bounds any local closure).

-----------------------------------------------------------------------------
Variants
-----------------------------------------------------------------------------
Variant B (the default and the primary model) trains on the
three hills PH-a08, PH-a10, PH-a15, exactly as before: same files, same weights
paths. Variant A (`--variant A`) adds the backward-facing step: its inverted
correction on the correction-window cells only (`load_case_data("BFS")` returns
the window cells, with their indices in `CaseData.cell_idx`), weights
normalised over the pooled cells, the all7 feature set only. Variant A writes
`results/weights/mlp_all7_variantA.txt` (plus the torch state for `--check`),
`results/feature_importance_variantA.csv`, and its rows into
`results/regression_table.csv` beside variant B's, told apart by a `variant`
column (rows written before the column existed are variant B).

-----------------------------------------------------------------------------
Training features
-----------------------------------------------------------------------------
Training features come from the FROZEN-beta solution, not the baseline, because at run
time the injected network sees the features of its own corrected solution.
fiml.features.compute_features reads grad(U), grad(p) and grad(nuTilda) back from
OpenFOAM's own output rather than recomputing them by finite differences in Python, so the
C++ and Python feature pipelines share one discrete operator. The frozen runs do not write
those three gradient fields (only the converged-baseline template does), so
scripts/write_frozen_gradients.sh produces them with `postProcess -func "grad(<field>)"`.

This module never calls postProcess itself. check_frozen_gradients() is a preflight gate that
only reads directory listings, and main() refuses to proceed while any case is missing its
gradients. The eta1..eta7 formulas are re-derived here rather than calling
fiml.features.compute_features, because that function's geometry caching would itself call
postProcess the first time it is pointed at a directory with no cache; see
_compute_case_features for the cached geometry this module reuses instead, and
verify_against_features_module() for the check that the reimplementation agrees with the
validated fiml.features module (run on the baseline template time, where the gradients
already exist).

Until the gradients exist, `python -u src/fiml/train.py` prints the preflight report and
exits 2. `python -u src/fiml/train.py --selftest` runs the full numerical pipeline (MLP
zero-init, LOCO seed selection, RF/GBT, weight export and --check round trip, permutation
importance, the within-bin between-case spread diagnostic) on synthetic data of the right
shape.
-----------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(FIML_ROOT / "src"))

from fiml.io import read_field, read_cell_centres, read_cell_volumes, latest_time  # noqa: E402
from fiml.config import load_case_json, resolve_case_dir  # noqa: E402
from fiml.features import (  # noqa: E402
    FEATURE_NAMES, CB1, CW1, spalart_allmaras_terms, wall_distance, region_masks,
    FeatureSet, compute_features as _validated_compute_features,
)

CASES_DIR = FIML_ROOT / "cases" / "periodic_hills"
CAMPAIGN_DIR = FIML_ROOT / "experiments" / "campaign"
RESULTS_DIR = FIML_ROOT / "results"
WEIGHTS_DIR = RESULTS_DIR / "weights"

ALL_CASES = ["PH-a05", "PH-a08", "PH-a10", "PH-a12", "PH-a15"]
# Case-matrix roles: variant B is the primary model.
TRAIN_CASES = ["PH-a08", "PH-a10", "PH-a15"]
HELD_OUT_CASES = ["PH-a05", "PH-a12"]  # a05: slope extrapolation, a12: interpolation
# Variant A: the three training hills plus the step's
# correction window.
TRAIN_CASES_A = ["PH-a08", "PH-a10", "PH-a15", "BFS"]
VARIANT_TRAIN_CASES = {"B": TRAIN_CASES, "A": TRAIN_CASES_A}

FEATURE_SETS: Dict[str, List[str]] = {
    "all7": list(FEATURE_NAMES),
    "eta145": ["eta1", "eta4", "eta5"],
    # "all except the wall-distance-dependent ones (eta3, eta7)" -- both use y
    # explicitly in their raw quantity (eta3 ~ y/nu, eta7 ~ y); the rest do not.
    "no_eta37": ["eta1", "eta2", "eta4", "eta5", "eta6"],
}

REQUIRED_GRAD_FIELDS = ["grad(U)", "grad(p)", "grad(nuTilda)"]
# yWall: OpenFOAM's own meshWave wall distance. Checked separately from the
# gradients (different remediation: a wallDist function object run, not
# postProcess -func "grad(...)") but by the same principle -- prefer the
# solver's own field, never a Python-side approximation, and
# cross-check that found the KD-tree fallback disagrees with
# meshWave by up to 0.66% in y. See fiml.features.wall_distance.
REQUIRED_WALLDIST_FIELD = "yWall"
LOG_BETA_CLIP = (-2.3, 2.3)
EPS = 1e-30
# CPU threads for torch, the random forest and gradient boosting. 2 reproduces
# every earlier run; `--threads` (or FIML_TRAIN_THREADS) lowers it when solvers
# plus training threads would otherwise exceed the six physical cores (variant A can
# train on one thread while other queues run).
N_THREADS = int(os.environ.get("FIML_TRAIN_THREADS", "2"))
# Gradient boosting was never thread-limited (OpenMP, all cores); it is limited
# only when a thread count is given explicitly, so a default variant-B run keeps
# exactly the configuration that produced the published tables.
LIMIT_GBT = "FIML_TRAIN_THREADS" in os.environ


class MissingGradientsError(RuntimeError):
    """A frozen-run time directory lacks grad(U)/grad(p)/grad(nuTilda) or
    yWall. Fixing the gradients needs postProcess; fixing yWall needs a
    wallDist function-object run. This module will not call either. See the
    module docstring."""


def _case_dir(case_name: str) -> Path:
    """Case directory: the hills keep their historical path expression; the
    step goes through fiml.config.resolve_case_dir."""
    if case_name.startswith("PH-"):
        return CASES_DIR / case_name
    return resolve_case_dir(case_name)


# --------------------------------------------------------------------------- #
# Preflight: never run postProcess, only ever look
# --------------------------------------------------------------------------- #

def _frozen_dir(case_name: str) -> Path:
    return CAMPAIGN_DIR / "runs" / case_name / "frozen"


def check_frozen_gradients(cases: Sequence[str] = ALL_CASES) -> Dict[str, List[str]]:
    """{case: [missing file path, ...]} for every case whose frozen-run time
    directory lacks one or more of grad(U)/grad(p)/grad(nuTilda)/yWall. Only
    reads directory listings; never runs postProcess or any other OpenFOAM
    binary. Empty dict means every case is ready to featurize."""
    missing_by_case: Dict[str, List[str]] = {}
    for case in cases:
        fdir = _frozen_dir(case)
        if not fdir.exists():
            missing_by_case[case] = [f"{fdir} (frozen run directory itself is missing)"]
            continue
        try:
            t = latest_time(fdir)
        except FileNotFoundError:
            missing_by_case[case] = [f"{fdir}/<time> (no numeric time directory found)"]
            continue
        required = REQUIRED_GRAD_FIELDS + [REQUIRED_WALLDIST_FIELD]
        missing = [
            str(fdir / t / fname) for fname in required
            if not (fdir / t / fname).exists()
        ]
        if missing:
            missing_by_case[case] = missing
    return missing_by_case


def report_missing_gradients(missing: Dict[str, List[str]]) -> str:
    lines = [
        "Cannot assemble training features: the frozen-run solutions are",
        "missing one or more of grad(U), grad(p), grad(nuTilda), yWall at",
        "their final time. Features are computed from the FROZEN solution by",
        "design, and the feature pipeline never recomputes gradients or",
        "wall distance approximately in Python when the solver's own field is",
        "available -- it always prefers OpenFOAM's own output.",
        "",
        "Generating grad(U)/grad(p)/grad(nuTilda) needs",
        "`postProcess -func \"grad(<field)\"`; generating yWall needs a wallDist",
        "function-object run (meshWave). Both are OpenFOAM utility binaries.",
        "This session may not start any OpenFOAM solver, and both are covered",
        "by that rule, so this script reports the gap instead of running them.",
        "",
        "Exact grad(...) commands needed where missing (single-pass, non-",
        "iterative, ~14751 cells, on the order of seconds each; run from a",
        "space-free working directory, with the OpenFOAM environment",
        "sourced):",
        "",
    ]
    for case in sorted(missing):
        fdir = _frozen_dir(case)
        try:
            t = latest_time(fdir)
        except Exception:
            t = "<END_TIME>"
        case_missing = missing[case]
        grad_missing = [f for f in ("U", "p", "nuTilda")
                         if any(f"grad({f})" in m for m in case_missing)]
        ywall_missing = any(REQUIRED_WALLDIST_FIELD in m for m in case_missing)
        if grad_missing:
            lines.append(f"  # {case}, frozen time {t}")
            for f in grad_missing:
                lines.append(f'  postProcess -case "{fdir}" -time {t} -func "grad({f})"')
            lines.append("")
        if ywall_missing:
            lines.append(
                f"  # {case}, frozen time {t}: yWall is also missing. Regenerate it"
                " with whatever wallDist/meshWave function-object invocation"
                " produced the yWall field already present on the other cases"
                " (not fabricated here, since the exact invocation was not"
                " run by this module)."
            )
            lines.append("")
    lines.append(
        "Once these commands have been run, re-run this script (no flags "
        "needed); it re-checks automatically."
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Feature computation from the frozen solution
# --------------------------------------------------------------------------- #

@dataclass
class CaseData:
    name: str
    eta: Dict[str, np.ndarray]
    y: np.ndarray
    U: np.ndarray
    centres: np.ndarray
    V: np.ndarray
    beta_inv: np.ndarray
    beta_logstd: np.ndarray
    masks: Dict[str, np.ndarray]
    h: float
    frozen_time: str
    # Indices of the returned cells in the case's full cell vector
    # (None for the hills, which always return every cell).
    cell_idx: Optional[np.ndarray] = None


def _eta_from_fields(U, p, nuTilda, nut, gradU, gradP, gradNuTilda, y, nu):
    """eta1..eta7, reimplemented identically to fiml.features.compute_features
    (the single source is betaFeatures.H; this and fiml.features are both
    Python transcriptions of it, kept deliberately in the same numerical
    form so they can be cross-checked -- see verify_against_features_module).
    Duplicated here, rather than calling fiml.features.compute_features
    directly, only to control exactly which directory read_cell_centres /
    wall_distance are pointed at, so this module never risks an indirect
    postProcess call on an uncached directory (see module docstring)."""
    n_cells = nuTilda.shape[0]
    sa = spalart_allmaras_terms(nuTilda, gradU, y, nu)

    S = 0.5 * (gradU + gradU.transpose(0, 2, 1))
    Omega = 0.5 * (gradU - gradU.transpose(0, 2, 1))
    magS2 = np.einsum("nij,nij->n", S, S)
    magOmega2 = np.einsum("nij,nij->n", Omega, Omega)

    def norm(q, qstar):
        return q / (np.abs(q) + np.abs(qstar) + EPS)

    eta = {}
    eta["eta1"] = norm(0.5 * (magOmega2 - magS2), magS2)
    eta["eta2"] = norm(nuTilda, np.full(n_cells, 100.0 * nu))
    kProxy = np.maximum(nut * sa.magS_SA / 0.31, 0.0)
    eta["eta3"] = norm(np.sqrt(kProxy) * y / nu, np.full(n_cells, 50.0))
    q4 = CB1 * sa.Stilda * nuTilda
    qstar4 = CW1 * sa.fw * (nuTilda / y) ** 2
    eta["eta4"] = norm(q4, qstar4)
    q5 = np.einsum("ni,ni->n", U, gradP)
    qstar5 = np.linalg.norm(gradP, axis=1) * np.linalg.norm(U, axis=1)
    eta["eta5"] = norm(q5, qstar5)
    q6 = np.einsum("ni,nij,nj->n", U, gradU, U)
    qstar6 = np.einsum("ni,ni->n", U, U) * sa.magS_SA
    eta["eta6"] = norm(q6, qstar6)
    nuTilda_safe = np.maximum(nuTilda, EPS)
    q7 = np.linalg.norm(gradNuTilda, axis=1) * y / nuTilda_safe
    eta["eta7"] = norm(q7, np.ones(n_cells))

    feats = FeatureSet(eta=eta, y=y, sa=sa, U=U, p=p, nuTilda=nuTilda, nut=nut,
                        gradU=gradU, gradP=gradP, gradNuTilda=gradNuTilda)
    return eta, feats


def _baseline_time(case_name: str, case_dir: Path) -> str:
    if case_name.startswith("PH-"):
        return latest_time(case_dir)
    cfg = load_case_json(case_dir)
    return cfg.baseline_time or latest_time(case_dir)


def verify_against_features_module(case_name: str) -> float:
    """Real check, run without any solver call: on the BASELINE template
    time (where grad(U)/grad(p)/grad(nuTilda) already exist -- computed
    during the inversion campaign, so fiml.features.ensure_gradients finds them
    cached and never shells out), compute eta1..eta7 two ways: (a) via the
    validated fiml.features.compute_features, (b) via _eta_from_fields
    above fed the same fields read independently. Returns the max absolute
    difference over all seven features; should be at machine precision."""
    case_dir = _case_dir(case_name)
    restart_time = _baseline_time(case_name, case_dir)
    cfg = load_case_json(case_dir)

    validated = _validated_compute_features(case_dir, time=restart_time, nu=cfg.nu)

    n_cells = read_cell_centres(case_dir).shape[0]
    gradU = read_field(case_dir / restart_time / "grad(U)", n_cells=n_cells).values.reshape(n_cells, 3, 3)
    gradP = read_field(case_dir / restart_time / "grad(p)", n_cells=n_cells).values
    gradNuTilda = read_field(case_dir / restart_time / "grad(nuTilda)", n_cells=n_cells).values
    U = read_field(case_dir / restart_time / "U", n_cells=n_cells).values
    p = read_field(case_dir / restart_time / "p", n_cells=n_cells).values
    nuTilda = read_field(case_dir / restart_time / "nuTilda", n_cells=n_cells).values
    nut = read_field(case_dir / restart_time / "nut", n_cells=n_cells).values
    # time=restart_time so this takes the same yWall-preferring path
    # fiml.features.compute_features now takes internally (there is no
    # yWall at the baseline template time, so both sides fall back to the
    # same KD-tree estimate here -- this cross-check still exercises the
    # real code path, just not the yWall branch, which load_case_data below
    # exercises instead).
    y = wall_distance(case_dir, time=restart_time)

    mine, _ = _eta_from_fields(U, p, nuTilda, nut, gradU, gradP, gradNuTilda, y, cfg.nu)

    max_diff = 0.0
    for name in FEATURE_NAMES:
        d = float(np.max(np.abs(mine[name] - validated.eta[name])))
        max_diff = max(max_diff, d)
    return max_diff


def load_case_data(case_name: str, window_only: bool = True) -> CaseData:
    """Assemble features + target + weight for one case from its FROZEN
    solution. Raises MissingGradientsError if the required gradient fields
    are absent; never calls postProcess itself.

    For the backward-facing step the features are computed on the whole mesh
    (the gradients need every cell) and, with `window_only` (the default),
    every returned array is then restricted to the correction-window cells,
    whose full-mesh indices are `cell_idx`. The shear-layer threshold of the
    region masks is taken over the window cells (fiml.features.region_masks
    `subset`)."""
    case_dir = _case_dir(case_name)
    fdir = _frozen_dir(case_name)
    if not fdir.exists():
        raise MissingGradientsError(f"{case_name}: frozen run directory missing: {fdir}")
    t = latest_time(fdir)
    required = REQUIRED_GRAD_FIELDS + [REQUIRED_WALLDIST_FIELD]
    missing = [f for f in required if not (fdir / t / f).exists()]
    if missing:
        raise MissingGradientsError(f"{case_name}: missing {missing} at {fdir / t}")

    cfg = load_case_json(case_dir)
    # Geometry (cell centres, volumes) only depends on the mesh, which the
    # frozen run symlinks from case_dir; reuse case_dir's
    # already-cached geometry rather than pointing read_cell_centres at
    # fdir, which has no cache yet and would otherwise trigger postProcess.
    # Wall distance is different: it is a FIELD (yWall, written by the
    # solver's meshWave at the frozen solution), not pure mesh geometry, so
    # it must be read from fdir/t, not from case_dir. Passing field_dir=fdir
    # keeps the geometry cache keyed on case_dir while reading the actual
    # yWall values from the frozen run -- this is the fix for the train/
    # deploy wall-distance mismatch found in the injection check (up to 0.66% in y, enough to
    # fail its 1e-6 feature check at 4.8e-2; see fiml.features.wall_distance).
    n_cells = read_cell_centres(case_dir).shape[0]
    centres = read_cell_centres(case_dir)
    V = read_cell_volumes(case_dir)
    y = wall_distance(case_dir, time=t, field_dir=fdir)

    U = read_field(fdir / t / "U", n_cells=n_cells).values
    p = read_field(fdir / t / "p", n_cells=n_cells).values
    nuTilda = read_field(fdir / t / "nuTilda", n_cells=n_cells).values
    nut = read_field(fdir / t / "nut", n_cells=n_cells).values
    gradU = read_field(fdir / t / "grad(U)", n_cells=n_cells).values.reshape(n_cells, 3, 3)
    gradP = read_field(fdir / t / "grad(p)", n_cells=n_cells).values
    gradNuTilda = read_field(fdir / t / "grad(nuTilda)", n_cells=n_cells).values

    eta, feats = _eta_from_fields(U, p, nuTilda, nut, gradU, gradP, gradNuTilda, y, cfg.nu)

    beta_inv_path = RESULTS_DIR / "beta_inv" / case_name / "beta"
    beta_logstd_path = RESULTS_DIR / "beta_inv" / case_name / "beta_logstd"
    beta_inv = read_field(beta_inv_path, n_cells=n_cells).values
    beta_logstd = read_field(beta_logstd_path, n_cells=n_cells).values

    if not cfg.is_bfs:
        masks = region_masks(centres, feats, y, h=cfg.h)
        return CaseData(name=case_name, eta=eta, y=y, U=U, centres=centres, V=V,
                         beta_inv=beta_inv, beta_logstd=beta_logstd, masks=masks,
                         h=cfg.h, frozen_time=t)

    from fiml.bfs import window_mask
    win = window_mask(centres, cfg.window)
    masks = region_masks(centres, feats, y, h=cfg.h, subset=win)
    idx = np.where(win)[0] if window_only else np.arange(n_cells)
    return CaseData(name=case_name, eta={k: v[idx] for k, v in eta.items()}, y=y[idx],
                     U=U[idx], centres=centres[idx], V=V[idx], beta_inv=beta_inv[idx],
                     beta_logstd=beta_logstd[idx], masks={k: m[idx] for k, m in masks.items()},
                     h=cfg.h, frozen_time=t, cell_idx=idx)


# --------------------------------------------------------------------------- #
# Weights, pooling
# --------------------------------------------------------------------------- #

def compute_weights(beta_logstd: np.ndarray) -> np.ndarray:
    """1/(s_i^2 + 0.05^2), normalised to mean 1. Normalised fresh for
    whatever pool of cells is passed in, so a LOCO fold's weights and the
    final refit's weights are each self-normalised."""
    w = 1.0 / (beta_logstd ** 2 + 0.05 ** 2)
    return w / w.mean()


def pool_cases(cases: Sequence[CaseData], feature_names: Sequence[str]) -> Dict[str, np.ndarray]:
    X = np.stack([np.concatenate([c.eta[f] for c in cases]) for f in feature_names], axis=1)
    y = np.concatenate([np.log(c.beta_inv) for c in cases])
    w = compute_weights(np.concatenate([c.beta_logstd for c in cases]))
    case_id = np.concatenate([[c.name] * c.beta_inv.shape[0] for c in cases])
    V = np.concatenate([c.V for c in cases])
    mask_keys = cases[0].masks.keys()
    masks = {k: np.concatenate([c.masks[k] for c in cases]) for k in mask_keys}
    return dict(X=X, y=y, w=w, case_id=case_id, V=V, masks=masks)


# --------------------------------------------------------------------------- #
# MLP: 7-32-32-32-1, tanh, zero-initialised output layer
# --------------------------------------------------------------------------- #

def _torch():
    import torch  # deferred import: --selftest and the CLI both need it,
    import torch.nn as nn  # but the preflight-only path (missing gradients)
    return torch, nn        # should not require torch to be importable to fail cleanly.


class _MLPBase:
    """Placeholder so type hints below resolve even before torch is
    imported; the real class is built in build_mlp_class()."""


def build_mlp_class():
    torch, nn = _torch()

    class MLP(nn.Module):
        def __init__(self, n_in: int, hidden: int = 32):
            super().__init__()
            self.layers = nn.ModuleList([
                nn.Linear(n_in, hidden),
                nn.Linear(hidden, hidden),
                nn.Linear(hidden, hidden),
                nn.Linear(hidden, 1),
            ])
            # Zero-initialised output layer: at init the network outputs 0
            # for every input, so beta = exp(0) = 1 everywhere before any
            # training happens.
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)

        def forward(self, x):
            h = x
            for layer in self.layers[:-1]:
                h = torch.tanh(layer(h))
            return self.layers[-1](h).squeeze(-1)

    return MLP


def train_mlp(X: np.ndarray, y: np.ndarray, w: np.ndarray, seed: int,
              epochs: int = 3000, batch_size: int = 4096, lr: float = 1e-3,
              weight_decay: float = 1e-5, n_threads: Optional[int] = None):
    torch, nn = _torch()
    torch.manual_seed(seed)
    torch.set_num_threads(int(n_threads if n_threads is not None else N_THREADS))
    MLP = build_mlp_class()
    model = MLP(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    wt = torch.tensor(w, dtype=torch.float32)
    n = X.shape[0]
    rng = np.random.default_rng(seed)

    for _epoch in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            pred = model(Xt[idx])
            loss = (wt[idx] * (pred - yt[idx]) ** 2).mean()
            loss.backward()
            opt.step()
    model.eval()
    return model


def mlp_predict(model, X: np.ndarray) -> np.ndarray:
    torch, _ = _torch()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).numpy()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def weighted_rms(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.average((y_true - y_pred) ** 2, weights=w)))


def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    ybar = np.average(y_true, weights=w)
    ss_res = np.average((y_true - y_pred) ** 2, weights=w)
    ss_tot = np.average((y_true - ybar) ** 2, weights=w)
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def masked_metrics(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray,
                    masks: Dict[str, np.ndarray]) -> Dict[str, Tuple[float, float]]:
    """(rms, r2) over the whole field and over the shear-layer +
    recirculation union (the correction that matters lives in a
    small part of the domain)."""
    out = {"whole": (weighted_rms(y_true, y_pred, w), weighted_r2(y_true, y_pred, w))}
    active = masks["shear_layer"] | masks["recirculation"]
    if active.sum() >= 10:
        out["shear_recirc"] = (
            weighted_rms(y_true[active], y_pred[active], w[active]),
            weighted_r2(y_true[active], y_pred[active], w[active]),
        )
    if masks["recirculation"].sum() >= 10:
        r = masks["recirculation"]
        out["recirc_only"] = (
            weighted_rms(y_true[r], y_pred[r], w[r]),
            weighted_r2(y_true[r], y_pred[r], w[r]),
        )
    return out


# --------------------------------------------------------------------------- #
# LOCO model selection for the MLP (over 5 seeds)
# --------------------------------------------------------------------------- #

def select_mlp_seed(train_data: Dict[str, CaseData], feature_names: Sequence[str],
                     seeds: Sequence[int] = (0, 1, 2, 3, 4), epochs: int = 3000
                     ) -> Tuple[int, Dict[int, float], Dict[str, Dict[int, float]], Dict[str, object]]:
    """Leave-one-training-case-out over `seeds`; returns the seed with the
    lowest mean LOCO weighted RMS, the per-seed mean, the per-seed per-fold
    detail, and the trained LOCO fold models for the WINNING seed only
    (`{held_case: model}`), so the caller can reuse them for reporting
    instead of retraining the same fold a second time."""
    names = list(train_data.keys())
    per_seed_mean: Dict[int, float] = {}
    per_case_per_seed: Dict[str, Dict[int, float]] = {c: {} for c in names}
    models_by_seed: Dict[int, Dict[str, object]] = {}
    for seed in seeds:
        fold_rms = []
        models_by_seed[seed] = {}
        for held in names:
            fit_cases = [train_data[c] for c in names if c != held]
            pooled = pool_cases(fit_cases, feature_names)
            model = train_mlp(pooled["X"], pooled["y"], pooled["w"], seed=seed, epochs=epochs)
            models_by_seed[seed][held] = model
            val = pool_cases([train_data[held]], feature_names)
            pred = mlp_predict(model, val["X"])
            rms = weighted_rms(val["y"], pred, val["w"])
            fold_rms.append(rms)
            per_case_per_seed[held][seed] = rms
        per_seed_mean[seed] = float(np.mean(fold_rms))
    best_seed = min(per_seed_mean, key=per_seed_mean.get)
    return best_seed, per_seed_mean, per_case_per_seed, models_by_seed[best_seed]


# --------------------------------------------------------------------------- #
# Tree comparators
# --------------------------------------------------------------------------- #

def train_rf(X, y, w, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                               random_state=seed, n_jobs=N_THREADS)
    m.fit(X, y, sample_weight=w)
    return m


def train_gbt(X, y, w, seed=0):
    """HistGradientBoosting parallelises with OpenMP over every core by default.
    When a thread count was given explicitly (LIMIT_GBT) its OpenMP threads are
    capped at N_THREADS with threadpoolctl (a scikit-learn dependency);
    otherwise it runs exactly as before."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=seed)
    if LIMIT_GBT:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=N_THREADS, user_api="openmp"):
            m.fit(X, y, sample_weight=w)
    else:
        m.fit(X, y, sample_weight=w)
    return m


# --------------------------------------------------------------------------- #
# Weight export + --check
# --------------------------------------------------------------------------- #

def export_mlp_weights(model, path: Path, clip: Tuple[float, float] = LOG_BETA_CLIP) -> None:
    """Line 1: nLayers. Per layer: "nIn nOut", then nOut lines of nIn
    weights (row-major: row i is output unit i's weights), then one line of
    nOut biases. Final line: the output clip in log space. No normalization
    constants: the eta features are already bounded in (-1, 1)."""
    lines = [str(len(model.layers))]
    for layer in model.layers:
        Wt = layer.weight.detach().cpu().numpy()  # (nOut, nIn)
        b = layer.bias.detach().cpu().numpy()
        nout, nin = Wt.shape
        lines.append(f"{nin} {nout}")
        for row in Wt:
            lines.append(" ".join(f"{v:.10e}" for v in row))
        lines.append(" ".join(f"{v:.10e}" for v in b))
    lines.append(f"{clip[0]:.10g} {clip[1]:.10g}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def eval_exported_weights(path: Path, X: np.ndarray, dtype=np.float32
                           ) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Plain-numpy forward pass through an exported weights.txt, mirroring
    exactly what the C++ side is specified to do: tanh after every layer
    except the last, then clip in log space.

    dtype defaults to float32, matching the torch model's own precision
    (train_mlp/mlp_predict build every tensor as torch.float32). An earlier
    version of this function computed in float64, which on real (not
    synthetic) data produced a max abs disagreement of 6.1e-6 against the
    torch model -- above the 1e-6 --check gate. That was never a wrong
    export: parsing the same %.10e text and doing the forward pass at
    higher precision than the model that was actually trained is a strictly
    more accurate computation than the model's own, and the two are bound
    to differ by an amount that grows with network depth and the range of
    real (non-synthetic) feature values. Matching dtype removes the
    discrepancy at its source instead of loosening the tolerance to hide
    it."""
    lines = Path(path).read_text().splitlines()
    idx = 0
    nlayers = int(lines[idx]); idx += 1
    h = np.asarray(X, dtype=dtype)
    for li in range(nlayers):
        nin, nout = (int(v) for v in lines[idx].split()); idx += 1
        W = np.zeros((nout, nin), dtype=dtype)
        for r in range(nout):
            W[r] = [float(v) for v in lines[idx].split()]
            idx += 1
        b = np.array([float(v) for v in lines[idx].split()], dtype=dtype)
        idx += 1
        h = h @ W.T + b
        if li < nlayers - 1:
            h = np.tanh(h)
    clip_lo, clip_hi = (float(v) for v in lines[idx].split())
    return h.reshape(-1), (clip_lo, clip_hi)


def check_export(model, path: Path, X: np.ndarray, tol: float = 1e-6) -> float:
    """Re-evaluate the exported text weights against the torch model on X;
    raise if they disagree by more than `tol` in absolute terms (the
    network's raw output is log beta, typically O(0.1-1), so an absolute
    tolerance is the meaningful one -- a purely relative check blows up
    near the many cells where the network legitimately outputs close to
    zero, i.e. beta close to 1, which is not a real disagreement). This is
    the guard against a model that works in Python and silently differs in
    the solver.

    The comparison is done in float64 on both sides. A first version
    compared the text weights (evaluated in float64, then float32) against
    `mlp_predict`, which always runs the torch model in float32. On real
    trained weights (as opposed to the small, briefly-trained selftest
    model) this failed at 4-6e-6, and measuring it directly showed the exported text is exact
    to 5e-10 against a float64 evaluation of the SAME model -- the 4-6e-6
    was entirely float32 rounding in torch's own forward pass (trained
    weight magnitudes reach about 2.7, so float32's ~1.2e-7 relative
    precision compounds to a few 1e-6 absolute over 4 layers), not a wrong
    export. Comparing both sides at float64 removes that artifact rather
    than loosening the tolerance to hide it, and float64 is the relevant
    precision anyway: OpenFOAM's default scalar type is double, so the
    solver-side evaluation this guards will not be done in float32 either.
    A deep copy is used so the caller's float32 model is left untouched."""
    import copy
    torch, _nn = _torch()
    model64 = copy.deepcopy(model).double()
    with torch.no_grad():
        torch_out = model64(torch.tensor(X, dtype=torch.float64)).numpy()
    text_out, _clip = eval_exported_weights(path, X, dtype=np.float64)
    abs_diff = np.abs(text_out - torch_out)
    max_abs = float(abs_diff.max())
    if max_abs >= tol:
        raise AssertionError(
            f"export check FAILED for {path}: max abs diff {max_abs:.3e} >= {tol:.1e}"
        )
    return max_abs


# --------------------------------------------------------------------------- #
# Permutation feature importance (weighted), on the random forest
# --------------------------------------------------------------------------- #

def permutation_importance_weighted(predict_fn, X: np.ndarray, y: np.ndarray, w: np.ndarray,
                                     feature_names: Sequence[str], n_repeats: int = 10,
                                     seed: int = 0) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    base_err = weighted_rms(y, predict_fn(X), w)
    out: Dict[str, Dict[str, float]] = {}
    for j, name in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            deltas.append(weighted_rms(y, predict_fn(Xp), w) - base_err)
        out[name] = {"mean_increase": float(np.mean(deltas)), "std_increase": float(np.std(deltas))}
    return out


# --------------------------------------------------------------------------- #
# The consistency question: within-bin, between-case target spread
# --------------------------------------------------------------------------- #

def between_case_spread(pooled: Dict[str, np.ndarray], feature_idx: int, n_bins: int = 10,
                         region_mask: Optional[np.ndarray] = None,
                         exclude_case: Optional[str] = None,
                         min_cells_per_case_bin: int = 3) -> List[dict]:
    """Bin the pooled data by quantile of feature `feature_idx`; within each
    bin, compute the per-case median of the target (log beta_inv) and
    report the spread of those per-case medians (between-case spread), next
    to the mean within-case std in the same bin. If cells with near-
    identical features across different cases carry systematically
    different targets, a single-valued function of the features cannot fit
    them; between-case spread is then a direct upper bound on any local
    feature map's achievable accuracy."""
    X = pooled["X"][:, feature_idx]
    y = pooled["y"]
    case_id = pooled["case_id"]
    keep = np.ones(len(y), dtype=bool)
    if region_mask is not None:
        keep &= region_mask
    if exclude_case is not None:
        keep &= case_id != exclude_case
    Xk, yk, ck = X[keep], y[keep], case_id[keep]
    if len(Xk) < 5 * n_bins:
        n_bins = max(1, len(Xk) // 20)

    edges = np.quantile(Xk, np.linspace(0.0, 1.0, n_bins + 1))
    edges[-1] += 1e-9
    bin_idx = np.digitize(Xk, edges[1:-1])

    rows = []
    for b in range(n_bins):
        sel = bin_idx == b
        if sel.sum() < 5:
            continue
        case_medians, within_std = {}, []
        for c in np.unique(ck[sel]):
            csel = sel & (ck == c)
            if csel.sum() < min_cells_per_case_bin:
                continue
            case_medians[str(c)] = float(np.median(yk[csel]))
            within_std.append(float(np.std(yk[csel])))
        if len(case_medians) < 2:
            continue
        vals = np.array(list(case_medians.values()))
        rows.append(dict(
            bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n_cells=int(sel.sum()),
            n_cases=len(case_medians), case_medians=case_medians,
            between_case_spread=float(vals.max() - vals.min()),
            between_case_std=float(vals.std()),
            mean_within_case_std=float(np.mean(within_std)) if within_std else float("nan"),
        ))
    return rows


def summarize_spread(rows: List[dict]) -> Dict[str, float]:
    if not rows:
        return {"mean_between_case_spread": float("nan"), "mean_within_case_std": float("nan"),
                "n_bins_with_overlap": 0}
    return {
        "mean_between_case_spread": float(np.mean([r["between_case_spread"] for r in rows])),
        "mean_within_case_std": float(np.mean([r["mean_within_case_std"] for r in rows])),
        "n_bins_with_overlap": len(rows),
    }


# --------------------------------------------------------------------------- #
# Self-test on synthetic data: proves the pipeline is correct independent
# of the frozen-solution data gap. Never touches case data or OpenFOAM.
# --------------------------------------------------------------------------- #

def _make_synthetic_case(name: str, n: int, seed: int, region_bias: float = 0.0) -> CaseData:
    rng = np.random.default_rng(seed)
    eta = {f: rng.uniform(-1, 1, n) for f in FEATURE_NAMES}
    true = (0.6 * eta["eta1"] - 0.4 * eta["eta4"] + 0.3 * eta["eta5"] + region_bias)
    target_beta = np.exp(np.clip(true, *LOG_BETA_CLIP))
    logstd = rng.uniform(0.05, 0.5, n)
    U = np.stack([rng.uniform(-0.5, 1.0, n), rng.uniform(-0.2, 0.2, n), np.zeros(n)], axis=1)
    y = rng.uniform(0.001, 1.0, n)
    centres = np.stack([rng.uniform(0, 9, n), rng.uniform(0, 3, n), np.zeros(n)], axis=1)
    V = np.full(n, 1.0 / n)
    masks = {
        "attached_bl": (y < 0.1) & (U[:, 0] > 0),
        "recirculation": U[:, 0] < 0,
    }
    masks["shear_layer"] = (~masks["attached_bl"]) & (~masks["recirculation"]) & (rng.uniform(0, 1, n) > 0.8)
    masks["core"] = ~(masks["attached_bl"] | masks["recirculation"] | masks["shear_layer"])
    return CaseData(name=name, eta=eta, y=y, U=U, centres=centres, V=V,
                     beta_inv=target_beta, beta_logstd=logstd, masks=masks,
                     h=1.0, frozen_time="synthetic")


def selftest(epochs: int = 60) -> None:
    print("=== fiml.train selftest (synthetic data, no case files touched) ===")
    train_cases = {
        "A": _make_synthetic_case("A", 3000, seed=1),
        "B": _make_synthetic_case("B", 3000, seed=2),
        "C": _make_synthetic_case("C", 3000, seed=3),
    }
    feature_names = FEATURE_SETS["all7"]
    pooled_all = pool_cases(list(train_cases.values()), feature_names)

    # 1. zero-init sanity: untrained model must output exactly 0 (beta = 1).
    torch, _ = _torch()
    MLP = build_mlp_class()
    m0 = MLP(len(feature_names))
    pred0 = mlp_predict(m0, pooled_all["X"][:5])
    assert np.allclose(pred0, 0.0), f"zero-init failed: {pred0}"
    print("  [ok] untrained MLP outputs exactly 0 (beta = 1) at init")

    # 2. LOCO seed selection over a couple of seeds (cheap epoch count here).
    best_seed, per_seed_mean, _detail, _loco_models = select_mlp_seed(
        train_cases, feature_names, seeds=(0, 1), epochs=epochs)
    print(f"  [ok] LOCO seed selection ran, seeds {list(per_seed_mean)}, best={best_seed}, "
          f"means={ {k: round(v, 4) for k, v in per_seed_mean.items()} }")

    # 3. Refit on all training cases, export, and check the export round trip.
    final_model = train_mlp(pooled_all["X"], pooled_all["y"], pooled_all["w"],
                             seed=best_seed, epochs=epochs)
    tmp_path = Path(FIML_ROOT) / "results" / "weights" / "_selftest_mlp.txt"
    export_mlp_weights(final_model, tmp_path)
    max_rel = check_export(final_model, tmp_path, pooled_all["X"], tol=1e-6)
    print(f"  [ok] export/--check round trip agrees to {max_rel:.2e} (tol 1e-6)")
    tmp_path.unlink(missing_ok=True)

    # 4. RF + permutation importance.
    rf = train_rf(pooled_all["X"], pooled_all["y"], pooled_all["w"], seed=0)
    imp = permutation_importance_weighted(rf.predict, pooled_all["X"], pooled_all["y"],
                                           pooled_all["w"], feature_names, n_repeats=3)
    ranked = sorted(imp, key=lambda k: -imp[k]["mean_increase"])
    print(f"  [ok] RF + permutation importance ran; top features: {ranked[:3]}")
    assert ranked[0] in ("eta1", "eta4", "eta5"), (
        "permutation importance did not surface the features the synthetic "
        f"target actually depends on: {ranked}"
    )

    # 5. GBT.
    gbt = train_gbt(pooled_all["X"], pooled_all["y"], pooled_all["w"], seed=0)
    r2_gbt = weighted_r2(pooled_all["y"], gbt.predict(pooled_all["X"]), pooled_all["w"])
    print(f"  [ok] GBT trained, in-sample weighted R^2 = {r2_gbt:.3f}")

    # 6. Masked metrics.
    mm = masked_metrics(pooled_all["y"], rf.predict(pooled_all["X"]), pooled_all["w"],
                         pooled_all["masks"])
    print(f"  [ok] masked_metrics ran: {mm}")

    # 7. Between-case spread diagnostic, with a case whose bias is offset
    #    so the synthetic test can assert the diagnostic actually detects it.
    biased = {
        "A": _make_synthetic_case("A", 3000, seed=1),
        "B": _make_synthetic_case("B", 3000, seed=2),
        "C_shifted": _make_synthetic_case("C_shifted", 3000, seed=4, region_bias=1.0),
    }
    pooled_biased = pool_cases(list(biased.values()), feature_names)
    rows = between_case_spread(pooled_biased, feature_idx=feature_names.index("eta1"), n_bins=8)
    summary = summarize_spread(rows)
    print(f"  [ok] between_case_spread ran: {summary}")
    assert summary["mean_between_case_spread"] > summary["mean_within_case_std"], (
        "diagnostic failed to detect the injected between-case offset"
    )
    print("  [ok] between-case spread correctly exceeds within-case spread for the "
          "deliberately offset synthetic case")

    print("=== SELFTEST OK: pipeline mechanics verified on synthetic data ===")
    print("    (this does NOT substitute for real numbers -- those need the")
    print("    frozen-solution gradients; see the module docstring.)")


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #

def _rows_for_pool(name_label: str, pool: Dict[str, np.ndarray], pred: np.ndarray,
                    model_name: str, feature_set: str) -> dict:
    rms = weighted_rms(pool["y"], pred, pool["w"])
    r2 = weighted_r2(pool["y"], pred, pool["w"])
    mm = masked_metrics(pool["y"], pred, pool["w"], pool["masks"])
    row = {
        "model": model_name, "feature_set": feature_set, "split": name_label,
        "n_cells": len(pool["y"]),
        "rms_whole": rms, "r2_whole": r2,
    }
    if "shear_recirc" in mm:
        row["rms_shear_recirc"] = mm["shear_recirc"][0]
        row["r2_shear_recirc"] = mm["shear_recirc"][1]
    if "recirc_only" in mm:
        row["rms_recirc_only"] = mm["recirc_only"][0]
        row["r2_recirc_only"] = mm["recirc_only"][1]
    return row


def weights_path_for(fset_name: str, variant: str = "B") -> Path:
    suffix = "" if variant == "B" else "_variant" + variant
    return WEIGHTS_DIR / f"mlp_{fset_name}{suffix}.txt"


def write_regression_table(table_path: Path, rows: List[dict], variant: str) -> None:
    """Merge `rows` (tagged with `variant`) into the regression table, keeping
    the other variant's rows. Rows written before the `variant` column existed
    are variant B."""
    kept: List[dict] = []
    if table_path.exists():
        with open(table_path, newline="") as f:
            for r in csv.DictReader(f):
                if not r.get("variant"):
                    r["variant"] = "B"
                if r["variant"] != variant:
                    kept.append(r)
    new = [dict(r, variant=variant) for r in rows]
    allrows = kept + new
    fieldnames = sorted({k for r in allrows for k in r})
    with open(table_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(allrows)


def _held_out_for(variant: str) -> List[str]:
    held = list(HELD_OUT_CASES)
    if variant == "A" and not check_frozen_gradients(["PH-Re10595"]):
        held.append("PH-Re10595")
    return held


def run_full_pipeline(epochs: int = 3000, mlp_seeds: Sequence[int] = (0, 1, 2, 3, 4),
                      variant: str = "B") -> None:
    train_cases = VARIANT_TRAIN_CASES[variant]
    held_out = _held_out_for(variant)
    needed = list(ALL_CASES) + [c for c in train_cases + held_out if c not in ALL_CASES]
    missing = check_frozen_gradients(needed)
    if missing:
        print(report_missing_gradients(missing))
        sys.exit(2)

    print("Verifying the reimplemented eta1..eta7 formulas against the validated "
          "fiml.features module on each case's baseline template time "
          "(no solver call: gradients already exist there)...")
    for case in needed:
        d = verify_against_features_module(case)
        print(f"  {case}: max abs eta difference vs fiml.features = {d:.3e}")
        assert d < 1e-10, f"{case}: reimplemented features disagree with fiml.features"

    print(f"Loading frozen-solution features for {needed} (variant {variant})...")
    data = {c: load_case_data(c) for c in needed}
    train_data = {c: data[c] for c in train_cases}

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    table_rows: List[dict] = []
    importance_rows: List[dict] = []
    feature_sets = FEATURE_SETS if variant == "B" else {"all7": FEATURE_SETS["all7"]}

    for fset_name, feature_names in feature_sets.items():
        print(f"=== feature set {fset_name}: {feature_names} ===")

        best_seed, per_seed_mean, per_case_per_seed, loco_models = select_mlp_seed(
            train_data, feature_names, seeds=mlp_seeds, epochs=epochs)
        print(f"  MLP model selection: best seed {best_seed}, LOCO means {per_seed_mean}")

        pooled_train = pool_cases(list(train_data.values()), feature_names)
        final_mlp = train_mlp(pooled_train["X"], pooled_train["y"], pooled_train["w"],
                               seed=best_seed, epochs=epochs)

        weights_path = weights_path_for(fset_name, variant)
        export_mlp_weights(final_mlp, weights_path)
        max_rel = check_export(final_mlp, weights_path, pooled_train["X"], tol=1e-6)
        print(f"  exported {weights_path}, --check max abs diff {max_rel:.2e}")
        if variant != "B":
            torch, _ = _torch()
            torch.save(final_mlp.state_dict(), weights_path.with_suffix(".pt"))

        rf = train_rf(pooled_train["X"], pooled_train["y"], pooled_train["w"])
        gbt = train_gbt(pooled_train["X"], pooled_train["y"], pooled_train["w"])

        models = {
            "MLP": lambda X, m=final_mlp: mlp_predict(m, X),
            "RF": rf.predict,
            "GBT": gbt.predict,
        }

        for model_name, predict_fn in models.items():
            table_rows.append(_rows_for_pool("train_pooled", pooled_train,
                                              predict_fn(pooled_train["X"]), model_name, fset_name))
            for held in train_cases:
                val_pool = pool_cases([train_data[held]], feature_names)
                if model_name == "MLP":
                    # Reuse the fold model select_mlp_seed already trained for
                    # the winning seed, rather than paying for the same
                    # training a second time.
                    pred = mlp_predict(loco_models[held], val_pool["X"])
                else:
                    fit_cases = [train_data[c] for c in train_cases if c != held]
                    fold_pool = pool_cases(fit_cases, feature_names)
                    fold_model = (train_rf if model_name == "RF" else train_gbt)(
                        fold_pool["X"], fold_pool["y"], fold_pool["w"])
                    pred = fold_model.predict(val_pool["X"])
                table_rows.append(_rows_for_pool(f"loco_{held}", val_pool, pred, model_name, fset_name))
            for ho in held_out:
                ho_pool = pool_cases([data[ho]], feature_names)
                table_rows.append(_rows_for_pool(f"heldout_{ho}", ho_pool,
                                                  predict_fn(ho_pool["X"]), model_name, fset_name))

        if fset_name == "all7":
            imp = permutation_importance_weighted(rf.predict, pooled_train["X"], pooled_train["y"],
                                                   pooled_train["w"], feature_names, n_repeats=10)
            for feat, vals in imp.items():
                importance_rows.append({"feature": feat, **vals})

    table_path = RESULTS_DIR / "regression_table.csv"
    write_regression_table(table_path, table_rows, variant)
    print(f"wrote {table_path} ({len(table_rows)} rows, variant {variant})")

    imp_name = "feature_importance.csv" if variant == "B" else f"feature_importance_variant{variant}.csv"
    imp_path = RESULTS_DIR / imp_name
    with open(imp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "mean_increase", "std_increase"])
        writer.writeheader()
        writer.writerows(importance_rows)
    print(f"wrote {imp_path}")

    if variant != "B":
        # the consistency spread below is a statement about the hill family
        return

    # Consistency question: pool ALL FIVE cases for this diagnostic,
    # since it is about non-uniqueness across the whole slope family, not
    # just the three training cases.
    pooled_5 = pool_cases([data[c] for c in ALL_CASES], FEATURE_SETS["all7"])
    active_mask = pooled_5["masks"]["shear_layer"] | pooled_5["masks"]["recirculation"]
    spread_rows_out = []
    for feat_name in FEATURE_SETS["all7"]:
        idx = FEATURE_SETS["all7"].index(feat_name)
        rows_all5 = between_case_spread(pooled_5, idx, n_bins=10, region_mask=active_mask)
        rows_no_a05 = between_case_spread(pooled_5, idx, n_bins=10, region_mask=active_mask,
                                           exclude_case="PH-a05")
        spread_rows_out.append({
            "feature": feat_name,
            **{f"all5_{k}": v for k, v in summarize_spread(rows_all5).items()},
            **{f"no_a05_{k}": v for k, v in summarize_spread(rows_no_a05).items()},
        })
    spread_path = RESULTS_DIR / "consistency_spread.csv"
    with open(spread_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(spread_rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(spread_rows_out)
    print(f"wrote {spread_path}")


def check_exported_variant(variant: str, fset_name: str = "all7", tol: float = 1e-6) -> float:
    """`--check`: re-evaluate the exported text weights of `variant` against the
    torch state saved beside them, on that variant's pooled training features,
    in float64 (the same gate the pipeline applies at export)."""
    weights = weights_path_for(fset_name, variant)
    state = weights.with_suffix(".pt")
    if not state.exists():
        raise FileNotFoundError(f"{state}: no saved torch state for --check (variant B keeps "
                                f"its historical export, checked inside the pipeline)")
    torch, _ = _torch()
    missing = check_frozen_gradients(VARIANT_TRAIN_CASES[variant])
    if missing:
        raise MissingGradientsError(report_missing_gradients(missing))
    data = [load_case_data(c) for c in VARIANT_TRAIN_CASES[variant]]
    pooled = pool_cases(data, FEATURE_SETS[fset_name])
    MLP = build_mlp_class()
    model = MLP(len(FEATURE_SETS[fset_name]))
    model.load_state_dict(torch.load(state))
    model.eval()
    return check_export(model, weights, pooled["X"], tol=tol)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true",
                         help="run the pipeline mechanics on synthetic data only")
    parser.add_argument("--check-only", action="store_true",
                         help="only run the preflight gradient check and exit")
    parser.add_argument("--check", action="store_true",
                         help="re-check the exported weights of --variant against their saved torch state")
    parser.add_argument("--variant", choices=["A", "B"], default="B",
                         help="B: three training hills (primary, default); A: hills plus the step window")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--mlp-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                         help="seeds swept for LOCO MLP model selection (default: 5 seeds, "
                              "0..4; pass fewer under wall-clock pressure "
                              "and document the deviation)")
    parser.add_argument("--threads", type=int, default=None,
                         help="CPU threads for torch, RF and GBT (default FIML_TRAIN_THREADS or 2); keep "
                              "simpleFoam processes plus threads at six or fewer")
    return parser


def main() -> None:
    global N_THREADS, LIMIT_GBT
    args = build_parser().parse_args()
    if args.threads is not None:
        if args.threads < 1:
            raise SystemExit("--threads must be at least 1")
        N_THREADS = int(args.threads)
        LIMIT_GBT = True
    print(f"fiml.train: {N_THREADS} thread(s)", flush=True)

    if args.selftest:
        selftest(epochs=min(args.epochs, 80))
        return

    if args.check_only:
        cases = list(ALL_CASES) + [c for c in VARIANT_TRAIN_CASES[args.variant] if c not in ALL_CASES]
        missing = check_frozen_gradients(cases)
        if missing:
            print(report_missing_gradients(missing))
            sys.exit(2)
        print("all cases have grad(U)/grad(p)/grad(nuTilda)/yWall at their frozen time.")
        return

    if args.check:
        d = check_exported_variant(args.variant)
        print(f"variant {args.variant} export check: max abs diff {d:.3e} (tol 1e-6)")
        return

    run_full_pipeline(epochs=args.epochs, mlp_seeds=tuple(args.mlp_seeds), variant=args.variant)


if __name__ == "__main__":
    main()
