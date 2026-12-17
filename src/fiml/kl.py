"""
fiml.kl -- Karhunen-Loeve parameterization of log beta.

Builds a low-rank basis for smooth, spatially correlated log-beta
correction fields on an unstructured OpenFOAM cell-centre mesh, using an
anisotropic squared-exponential kernel that is periodic in x for the
periodic-hill family. The basis is built once per case and reused by every
EKI ensemble member (fiml.eki): a member's parameter vector is a standard
normal xi in R^{n_kl}, mapped to a physical field by

    theta = Phi @ (sqrt(lam) * xi)          (N_c,)
    beta  = exp(clip(theta, -2.3, 2.3))

so the prior on theta is exactly a zero-mean Gaussian process with kernel
C0 restricted to the n_kl-dimensional subspace spanned by the top
eigenfunctions of C0, and the prior on xi is a standard normal.

Kernel
------
    C0(x_i, x_j) = sigma^2 * exp(-dx^2/(2*ell_x^2) - dy^2/(2*ell_y^2))

with dx = min(|x_i - x_j|, Lx - |x_i - x_j|) when `periodic_Lx` is given
(the streamwise direction wraps through the cyclic inlet/outlet pair), and
dx = |x_i - x_j| otherwise. dy is always the plain difference (no
periodicity in y: bottomWall/topWall are physical walls).

Nystrom approximation
----------------------
An exact eigendecomposition of the N_c x N_c kernel matrix (N_c ~ 15,000)
is not needed and would cost O(N_c^3). Instead:

1. Pick m landmark cells by deterministic farthest-point sampling (FPS) on
   the cell centres, using the same periodic-aware distance as the kernel
   itself so landmarks are spread evenly around the wrap seam too.
2. Form the m x m landmark kernel K_mm, eigendecompose it with
   `scipy.linalg.eigh` (dense, symmetric, exact for a matrix this size),
   keep the top n_kl eigenpairs (v_k, mu_k).
3. Nystrom-extend each landmark eigenvector to every cell:
       phi_k(x) = (1/mu_k) * sum_j v_k[j] * C0(x, landmark_j)
   equivalently Phi_raw = K_Nm @ V @ diag(1/mu).
4. Orthonormalize the extended columns with a thin QR (the raw Nystrom
   vectors are only approximately orthogonal on the full point set), then
   re-estimate the corresponding eigenvalues by projecting a random subset
   of cells through the *exact* kernel: lam_k = phi_k^T C0 phi_k restricted
   to that subset, scaled back to the full sum (a Monte-Carlo estimate of
   the Rayleigh quotient phi_k^T C0 phi_k / phi_k^T phi_k, phi_k already
   unit norm after the QR).

The approach is: "eigendecompose the landmark matrix,
extend to all cells by the Nystrom formula, orthonormalize the columns
with a thin QR, and re-estimate the eigenvalues by projecting a random
subset of the exact kernel."

Trace capture fraction
-----------------------
The quantity reported as "fraction of prior trace captured" is
    sum_{k=1}^{n_kl} lam_k  /  (sigma^2 * N_c)
since trace(C0) = sigma^2 * N_c (every diagonal entry of the exact kernel
is C0(x_i, x_i) = sigma^2). This is the standard KL truncation diagnostic:
the fraction of the total prior variance, integrated over the domain,
that lives in the retained modes.

Windowed bases
-------------------------------------------
`embed_window_basis` takes a basis built on the cells of a correction window,
multiplies it by a taper, and embeds it into the full cell vector with zeros
outside the window, so `fiml.eki.theta_from_xi` works unchanged and
beta = exp(0) = 1 exactly outside the window. The embedded basis keeps the
window's own trace capture fraction (defined over the window cells) and carries
`window_idx` and `taper`, which `save_basis` and `load_basis` persist when
present. Bases without a window are saved and loaded exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import eigh, qr


# --------------------------------------------------------------------------- #
# Kernel and distances
# --------------------------------------------------------------------------- #

def _pairwise_kernel(
    xa: np.ndarray, ya: np.ndarray,
    xb: np.ndarray, yb: np.ndarray,
    sigma: float, ell_x: float, ell_y: float,
    periodic_Lx: Optional[float],
) -> np.ndarray:
    """C0 between point set a (Na,) and point set b (Nb,) -> (Na, Nb)."""
    dx = xa[:, None] - xb[None, :]
    if periodic_Lx is not None:
        # Reduce into [0, Lx) FIRST (mod, not abs): the raw difference can
        # be many multiples of Lx away from either point's home cell (e.g.
        # evaluating the basis out-of-sample at x + Lx to check the wrap),
        # and min(|dx|, Lx-|dx|) is only the correct periodic distance once
        # dx has already been folded into a single period.
        dx = np.mod(dx, periodic_Lx)
        dx = np.minimum(dx, periodic_Lx - dx)
    dy = ya[:, None] - yb[None, :]
    return sigma ** 2 * np.exp(-(dx ** 2) / (2.0 * ell_x ** 2) - (dy ** 2) / (2.0 * ell_y ** 2))


def _periodic_dist2(
    xa: np.ndarray, ya: np.ndarray,
    xb: np.ndarray, yb: np.ndarray,
    periodic_Lx: Optional[float],
) -> np.ndarray:
    """Squared Euclidean distance used for farthest-point sampling, with the
    same periodic wrap in x as the kernel (so FPS spreads landmarks evenly
    across the cyclic seam instead of treating it as a domain edge)."""
    dx = xa[:, None] - xb[None, :]
    if periodic_Lx is not None:
        # Reduce into [0, Lx) FIRST (mod, not abs): the raw difference can
        # be many multiples of Lx away from either point's home cell (e.g.
        # evaluating the basis out-of-sample at x + Lx to check the wrap),
        # and min(|dx|, Lx-|dx|) is only the correct periodic distance once
        # dx has already been folded into a single period.
        dx = np.mod(dx, periodic_Lx)
        dx = np.minimum(dx, periodic_Lx - dx)
    dy = ya[:, None] - yb[None, :]
    return dx ** 2 + dy ** 2


# --------------------------------------------------------------------------- #
# Farthest-point sampling (deterministic given the seed)
# --------------------------------------------------------------------------- #

def farthest_point_sampling(
    x: np.ndarray, y: np.ndarray, m: int, periodic_Lx: Optional[float], seed: int = 0
) -> np.ndarray:
    """Return indices of m landmark points chosen by greedy farthest-point
    sampling: start from a seed-determined point, repeatedly add the point
    whose distance to the current landmark set (min over landmarks) is
    largest. O(N*m) with a running min-distance array, which is fine for
    N ~ 15,000 and m ~ 3000.
    """
    n = x.shape[0]
    m = min(m, n)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, n))

    chosen = np.empty(m, dtype=int)
    chosen[0] = first
    min_d2 = _periodic_dist2(x, y, x[first:first + 1], y[first:first + 1], periodic_Lx)[:, 0]

    for k in range(1, m):
        nxt = int(np.argmax(min_d2))
        chosen[k] = nxt
        d2_new = _periodic_dist2(x, y, x[nxt:nxt + 1], y[nxt:nxt + 1], periodic_Lx)[:, 0]
        min_d2 = np.minimum(min_d2, d2_new)

    return chosen


# --------------------------------------------------------------------------- #
# Basis container
# --------------------------------------------------------------------------- #

@dataclass
class KLBasis:
    Phi: np.ndarray          # (N_c, n_kl), orthonormal columns (unit L2 norm over cells)
    lam: np.ndarray          # (n_kl,), re-estimated eigenvalues, descending
    sigma: float
    ell_x: float
    ell_y: float
    n_kl: int
    periodic_Lx: Optional[float]
    landmark_idx: np.ndarray
    trace_capture_fraction: float
    n_cells: int
    seed: int
    # Out-of-sample Nystrom extension operator (not persisted by
    # save_basis/load_basis; only populated by build_basis_full, used by
    # `evaluate_at` for diagnostics such as the periodicity test).
    _landmarks_xy: Optional[np.ndarray] = None   # (m, 2)
    _V: Optional[np.ndarray] = None              # (m, n_kl) landmark eigenvectors
    _mu: Optional[np.ndarray] = None             # (n_kl,) landmark eigenvalues
    _Rinv: Optional[np.ndarray] = None           # (n_kl, n_kl) inverse of the QR R factor
    _signs: Optional[np.ndarray] = None          # (n_kl,) sign-fix applied after QR
    _resort: Optional[np.ndarray] = None         # (n_kl,) reorder applied after re-estimating lam
    # Windowed basis: indices of the window cells in the full cell
    # vector and the taper applied there. None for an ordinary basis.
    window_idx: Optional[np.ndarray] = None
    taper: Optional[np.ndarray] = None

    def sample(self, xi: np.ndarray) -> np.ndarray:
        return sample(self.Phi, self.lam, xi)

    def evaluate_at(self, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
        """Nystrom-extend the basis to arbitrary new points (xq, yq), not
        necessarily mesh cell centres, using the same landmark eigenpairs,
        QR transform, sign fix and eigenvalue-based column reorder that
        produced `Phi`. Returns (len(xq), n_kl). Used to check the periodic
        wrap exactly (evaluate at x and x + Lx and compare), independent of
        mesh discretization."""
        if self._landmarks_xy is None:
            raise RuntimeError("basis has no stored extension operator (loaded from disk?)")
        xq = np.atleast_1d(np.asarray(xq, dtype=float))
        yq = np.atleast_1d(np.asarray(yq, dtype=float))
        xl, yl = self._landmarks_xy[:, 0], self._landmarks_xy[:, 1]
        K_qm = _pairwise_kernel(xq, yq, xl, yl, self.sigma, self.ell_x, self.ell_y, self.periodic_Lx)
        mu_safe = np.maximum(self._mu, 1e-300)
        Phi_raw_q = (K_qm @ self._V) / mu_safe[None, :]
        Q_q = Phi_raw_q @ self._Rinv
        Q_q = Q_q * self._signs[None, :]
        return Q_q[:, self._resort]


# --------------------------------------------------------------------------- #
# build_basis
# --------------------------------------------------------------------------- #

def build_basis(
    centres: np.ndarray,
    sigma: float,
    ell_x: float,
    ell_y: float,
    n_kl: int,
    periodic_Lx: Optional[float] = None,
    n_landmarks: int = 3000,
    seed: int = 0,
    n_eig_check: int = 2000,
    jitter: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the (Phi, lam) Nystrom KL basis for the anisotropic
    squared-exponential kernel on `centres` (N_c, >=2 columns: x, y used,
    z ignored -- the hill meshes are a single cell thick in z).

    Returns
    -------
    Phi : (N_c, n_kl) array, orthonormal columns.
    lam : (n_kl,) array, descending re-estimated eigenvalues.

    Use `build_basis_full` for the full KLBasis dataclass including the
    trace-capture-fraction diagnostic; this function is the bare (Phi, lam)
    pair.
    """
    basis = build_basis_full(
        centres, sigma, ell_x, ell_y, n_kl,
        periodic_Lx=periodic_Lx, n_landmarks=n_landmarks, seed=seed,
        n_eig_check=n_eig_check, jitter=jitter,
    )
    return basis.Phi, basis.lam


def build_basis_full(
    centres: np.ndarray,
    sigma: float,
    ell_x: float,
    ell_y: float,
    n_kl: int,
    periodic_Lx: Optional[float] = None,
    n_landmarks: int = 3000,
    seed: int = 0,
    n_eig_check: int = 2000,
    jitter: float = 1e-10,
) -> KLBasis:
    centres = np.asarray(centres, dtype=float)
    x = centres[:, 0]
    y = centres[:, 1]
    n_cells = x.shape[0]

    if n_kl > n_landmarks:
        raise ValueError(f"n_kl ({n_kl}) must not exceed n_landmarks ({n_landmarks})")

    # 1. Landmarks by deterministic farthest-point sampling.
    landmark_idx = farthest_point_sampling(x, y, n_landmarks, periodic_Lx, seed=seed)
    xl, yl = x[landmark_idx], y[landmark_idx]
    m = landmark_idx.shape[0]

    # 2. Landmark kernel matrix, eigendecompose (dense, symmetric).
    K_mm = _pairwise_kernel(xl, yl, xl, yl, sigma, ell_x, ell_y, periodic_Lx)

    # Diagonal jitter for conditioning, scaled to the kernel's own diagonal
    # magnitude (sigma^2), applied unconditionally at a small level and
    # bumped if the matrix is still ill-conditioned.
    diag_scale = sigma ** 2
    K_mm = K_mm + jitter * diag_scale * np.eye(m)
    cond = np.linalg.cond(K_mm)
    bump = jitter * diag_scale
    while cond > 1e12 and bump < 1e-2 * diag_scale:
        bump *= 10.0
        K_mm = K_mm + bump * np.eye(m)
        cond = np.linalg.cond(K_mm)

    # eigh returns ascending order; take the top n_kl.
    eigvals, eigvecs = eigh(K_mm)
    order = np.argsort(eigvals)[::-1][:n_kl]
    mu = eigvals[order]              # (n_kl,) landmark eigenvalues, descending
    V = eigvecs[:, order]            # (m, n_kl)

    mu_safe = np.maximum(mu, 1e-300)

    # 3. Nystrom extension to all cells: Phi_raw = K_Nm @ V @ diag(1/mu).
    K_Nm = _pairwise_kernel(x, y, xl, yl, sigma, ell_x, ell_y, periodic_Lx)
    Phi_raw = (K_Nm @ V) / mu_safe[None, :]

    # 4. Orthonormalize with a thin QR (columns become unit L2 norm over
    # cells and mutually orthogonal on the full point set).
    Phi_q, R = qr(Phi_raw, mode="economic")
    Rinv = np.linalg.inv(R)
    # QR sign is arbitrary per column; fix it so the column's largest-magnitude
    # entry is positive, for reproducibility of downstream plots.
    signs = np.sign(Phi_q[np.argmax(np.abs(Phi_q), axis=0), np.arange(Phi_q.shape[1])])
    signs[signs == 0] = 1.0
    Phi_q = Phi_q * signs[None, :]

    # Re-estimate eigenvalues by projecting a random subset of the exact
    # kernel: lam_k = phi_k^T C0 phi_k, phi_k already unit norm, estimated
    # from a random subset of cells and rescaled to the full domain (a
    # Monte-Carlo / Nystrom-style estimate of the quadratic form that
    # avoids ever forming the full N_c x N_c kernel).
    rng = np.random.default_rng(seed + 1)
    n_check = min(n_eig_check, n_cells)
    check_idx = rng.choice(n_cells, size=n_check, replace=False)
    xc, yc = x[check_idx], y[check_idx]
    K_check_full = _pairwise_kernel(xc, yc, x, y, sigma, ell_x, ell_y, periodic_Lx)  # (n_check, N_c)
    # (C0 @ phi_k) at the check points, for every k at once: (n_check, n_kl)
    C0_phi_at_check = K_check_full @ Phi_q
    # phi_k value at the check points themselves: (n_check, n_kl)
    phi_at_check = Phi_q[check_idx, :]
    # lam_k estimate = (1/n_check) * sum_i phi_k(x_i) * (C0 phi_k)(x_i) * (N_c/1)
    #   because phi_k^T C0 phi_k = sum over ALL cells i of phi_k(x_i)*(C0 phi_k)(x_i),
    #   and the check subset gives an unbiased per-cell average multiplied by N_c.
    lam_est = n_cells * np.mean(phi_at_check * C0_phi_at_check, axis=0)
    lam_est = np.maximum(lam_est, 0.0)

    # Keep descending order (re-estimation can reorder slightly).
    resort = np.argsort(lam_est)[::-1]
    Phi_final = Phi_q[:, resort]
    lam_final = lam_est[resort]

    trace_capture = float(np.sum(lam_final) / (sigma ** 2 * n_cells))

    return KLBasis(
        Phi=Phi_final,
        lam=lam_final,
        sigma=sigma,
        ell_x=ell_x,
        ell_y=ell_y,
        n_kl=n_kl,
        periodic_Lx=periodic_Lx,
        landmark_idx=landmark_idx,
        trace_capture_fraction=trace_capture,
        n_cells=n_cells,
        seed=seed,
        _landmarks_xy=np.column_stack([xl, yl]),
        _V=V,
        _mu=mu,
        _Rinv=Rinv,
        _signs=signs,
        _resort=resort,
    )


def embed_window_basis(basis: KLBasis, window_idx: np.ndarray, n_cells: int,
                       taper: np.ndarray) -> KLBasis:
    """Embed a basis built on the cells `window_idx` (in that order) into the
    full cell vector of length `n_cells`, multiplied by `taper` (one weight per
    window cell, 1 in the interior, falling to 0 at the tapered window edges).

    Outside the window every column is exactly 0, so theta = 0 and beta = 1
    there for any xi. The eigenvalues and the trace capture fraction are those
    of the untapered window basis (capture defined over the window cells,
    sigma^2 times the window cell count). Landmark indices are mapped to the
    full cell numbering.
    """
    window_idx = np.asarray(window_idx, dtype=int)
    taper = np.asarray(taper, dtype=float)
    if basis.Phi.shape[0] != window_idx.shape[0]:
        raise ValueError(f"basis has {basis.Phi.shape[0]} rows but the window has "
                         f"{window_idx.shape[0]} cells")
    if taper.shape != window_idx.shape:
        raise ValueError("taper must hold one weight per window cell")
    if np.any((taper < 0) | (taper > 1)):
        raise ValueError("taper weights must lie in [0, 1]")
    Phi = np.zeros((int(n_cells), basis.Phi.shape[1]))
    Phi[window_idx] = basis.Phi * taper[:, None]
    return KLBasis(
        Phi=Phi,
        lam=np.array(basis.lam, copy=True),
        sigma=basis.sigma,
        ell_x=basis.ell_x,
        ell_y=basis.ell_y,
        n_kl=basis.n_kl,
        periodic_Lx=basis.periodic_Lx,
        landmark_idx=window_idx[np.asarray(basis.landmark_idx, dtype=int)],
        trace_capture_fraction=basis.trace_capture_fraction,
        n_cells=int(n_cells),
        seed=basis.seed,
        window_idx=window_idx,
        taper=taper,
    )


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #

def sample(Phi: np.ndarray, lam: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """theta = Phi @ (sqrt(lam) * xi). xi: (n_kl,) or (n_kl, n_samples)."""
    xi = np.asarray(xi, dtype=float)
    sqrt_lam = np.sqrt(np.maximum(lam, 0.0))
    if xi.ndim == 1:
        return Phi @ (sqrt_lam * xi)
    return Phi @ (sqrt_lam[:, None] * xi)


# --------------------------------------------------------------------------- #
# Save / load
# --------------------------------------------------------------------------- #

def _results_kl_dir() -> Path:
    import os
    root = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2])))
    d = root / "results" / "kl"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_basis(name: str, basis: KLBasis) -> Path:
    path = _results_kl_dir() / f"{name}.npz"
    arrays = dict(
        Phi=basis.Phi,
        lam=basis.lam,
        sigma=basis.sigma,
        ell_x=basis.ell_x,
        ell_y=basis.ell_y,
        n_kl=basis.n_kl,
        periodic_Lx=(basis.periodic_Lx if basis.periodic_Lx is not None else np.nan),
        landmark_idx=basis.landmark_idx,
        trace_capture_fraction=basis.trace_capture_fraction,
        n_cells=basis.n_cells,
        seed=basis.seed,
    )
    # Windowed bases only; an ordinary basis is written with exactly the keys
    # it always had.
    if basis.window_idx is not None:
        arrays["window_idx"] = basis.window_idx
        arrays["taper"] = basis.taper
    np.savez(path, **arrays)
    return path


def load_basis(name: str, n_kl: Optional[int] = None) -> KLBasis:
    """Load a stored basis, optionally truncated to its leading `n_kl` modes.

    Truncation is exact rather than approximate. The Nystrom eigenpairs are
    ordered by eigenvalue and nested, so slicing the leading n columns of a stored
    80 mode basis gives precisely what an n mode build would give. Rebuilding each
    ablation variant separately would resample the landmarks and mix the effect of
    truncation with sampling noise.

    `trace_capture_fraction` is stored for the full basis, so it is rescaled here
    to the truncated one from the retained eigenvalue sum.
    """
    path = _results_kl_dir() / f"{name}.npz"
    d = np.load(path)
    periodic_Lx = float(d["periodic_Lx"])
    if np.isnan(periodic_Lx):
        periodic_Lx = None

    Phi = d["Phi"]
    lam = d["lam"]
    capture = float(d["trace_capture_fraction"])

    if n_kl is not None:
        if n_kl > Phi.shape[1]:
            raise ValueError(
                "requested %d modes but the stored basis %r has only %d"
                % (n_kl, name, Phi.shape[1])
            )
        total = lam.sum() / max(capture, 1e-300)
        Phi = Phi[:, :n_kl].copy()
        lam = lam[:n_kl].copy()
        capture = float(lam.sum() / total)

    files = set(d.files)
    return KLBasis(
        Phi=Phi,
        lam=lam,
        sigma=float(d["sigma"]),
        ell_x=float(d["ell_x"]),
        ell_y=float(d["ell_y"]),
        n_kl=int(Phi.shape[1]),
        periodic_Lx=periodic_Lx,
        landmark_idx=d["landmark_idx"],
        trace_capture_fraction=capture,
        n_cells=int(d["n_cells"]),
        seed=int(d["seed"]),
        window_idx=(d["window_idx"] if "window_idx" in files else None),
        taper=(d["taper"] if "taper" in files else None),
    )
