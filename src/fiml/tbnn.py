"""
fiml.tbnn: tensor basis neural network (TBNN) on the k-omega SST carrier, 2-D reduced basis.

Reference: Ling, Kurzawski and Templeton, J. Fluid Mech. 807 (2016) 155, and the released code
sandialabs/tbnn (architecture and training defaults).

DEFINITIONS (identical to the C++ library src/openfoam/kOmegaSSTTBNN, which uses the shared
kOmegaSSTSpaRTA::tensorBasis helper; gate V1 compares the two directly)

    G      = OpenFOAM's fvc::grad(U), as written by `postProcess -func "grad(U)"`,
             G[:, i, j] = dU_j/dx_i (row-major tensor order xx xy xz yx yy yz zx zy zz).
             Never transposed and never recomputed by finite differences here.
    tau    = 1/max(omega, SMALL)
    S      = tau symm(G)                 = tau 0.5 (G + G^T)
    W      = -tau skew(G)                = -tau 0.5 (G - G^T)
             This is the paper's Omega_ij = tau 0.5 (dU_i/dx_j - dU_j/dx_i);
             only T2 is odd in W.
    I1     = tr(S.S),  I2 = tr(W.W) (<= 0)
    T1     = S,  T2 = symm(S.W - W.S),  T3 = dev(symm(S.S)),  T4 = dev(symm(W.W))
    bSST   = -(nut/max(k, kMin)) symm(G)
    x_i    = clip((I_i - mu_i)/sigma_i, -5, 5)
    g      = network(x),  2 -> 20 -> 20 -> 3, leaky ReLU slope 0.1 on hidden layers
    bTBNN  = clipR( sum_n g_n s_n T_n ),  s_n = 1/RMS_train(|T_n|_F)
    clipR  = componentwise box: diagonal [-1/3, 2/3], off-diagonal [-1/2, 1/2]
    bDNS   = tau_DNS/(2 k_DNS) - I/3,  k_DNS = tr(tau_DNS)/2, cells with k_DNS < 1e-3 max excluded

Symmetric tensors are (n, 6) arrays in OpenFOAM order xx xy xz yy yz zz. The loss and the
Frobenius norms count every tensor component (off-diagonals twice), the "nine components" of
the loss.

CONVENTIONS shared with fiml.train: torch imported lazily, float32 training, the export checked in
float64 on both sides, plain text weights read by a
header-only C++ evaluator.

NOTE on fiml.features.ensure_gradients: it also computes grad(p) and grad(nuTilda), and the SST
cases have no nuTilda, so it raises on them. This module therefore runs the same
`postProcess -func "grad(U)"` itself (ensure_grad_u), which is the same operator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from fiml.io import read_field, write_field, read_cell_volumes, latest_time

SMALL = 1e-15            # OpenFOAM double SMALL, the floor on omega and the default kMin
INV_CLIP = 5.0           # standardised invariant clip, in standard deviations
K_DNS_FRACTION = 1e-3    # label exclusion: k_DNS < 1e-3 max_case(k_DNS)
S_CAP_EQUIV = 0.63       # the reference code's component cap of 7 in k/epsilon units, in 1/omega units
DIAG = (0, 3, 5)
OFFD = (1, 2, 4)
SYM_WEIGHT = np.array([1.0, 2.0, 2.0, 1.0, 2.0, 1.0])  # 6 unique -> 9 components
REALIZABLE_DIAG = (-1.0 / 3.0, 2.0 / 3.0)
REALIZABLE_OFFD = (-0.5, 0.5)
TRAINING_HILLS = ("PH-a08", "PH-a10", "PH-a15")
ALL_HILLS = ("PH-a05", "PH-a08", "PH-a10", "PH-a12", "PH-a15")

R = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2])))


# ============================================================================ tensor algebra
def sym6_to_mat(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    M = np.empty((a.shape[0], 3, 3))
    M[:, 0, 0] = a[:, 0]; M[:, 0, 1] = a[:, 1]; M[:, 0, 2] = a[:, 2]
    M[:, 1, 0] = a[:, 1]; M[:, 1, 1] = a[:, 3]; M[:, 1, 2] = a[:, 4]
    M[:, 2, 0] = a[:, 2]; M[:, 2, 1] = a[:, 4]; M[:, 2, 2] = a[:, 5]
    return M


def mat_to_sym6(M: np.ndarray) -> np.ndarray:
    return np.stack([M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 1, 1], M[:, 1, 2], M[:, 2, 2]], axis=1)


def symm(M):
    return 0.5 * (M + np.transpose(M, (0, 2, 1)))


def skew(M):
    return 0.5 * (M - np.transpose(M, (0, 2, 1)))


def dev(M):
    tr = np.trace(M, axis1=1, axis2=2)
    out = M.copy()
    for i in range(3):
        out[:, i, i] -= tr / 3.0
    return out


def grad9_to_mat(g: np.ndarray) -> np.ndarray:
    """OpenFOAM tensor (n, 9), order xx xy xz yx yy yz zx zy zz, to G[:, i, j]."""
    g = np.asarray(g, float)
    if g.ndim != 2 or g.shape[1] != 9:
        raise ValueError(f"expected an (n, 9) tensor field, got {g.shape}")
    return g.reshape(-1, 3, 3)


def tensor_basis(G: np.ndarray, omega: np.ndarray) -> Dict[str, np.ndarray]:
    """S, W, invariants and T1..T4 exactly as kOmegaSSTSpaRTA::tensorBasis computes them."""
    tau = 1.0 / np.maximum(np.asarray(omega, float), SMALL)
    S = tau[:, None, None] * symm(G)
    W = (-tau)[:, None, None] * skew(G)
    SS = S @ S
    WW = W @ W
    I1 = np.trace(SS, axis1=1, axis2=2)
    I2 = np.trace(WW, axis1=1, axis2=2)
    T1 = mat_to_sym6(S)
    T2 = mat_to_sym6(symm(S @ W - W @ S))
    T3 = mat_to_sym6(dev(symm(SS)))
    T4 = mat_to_sym6(dev(symm(WW)))
    return dict(tau=tau, S=S, W=W, I1=I1, I2=I2, T1=T1, T2=T2, T3=T3, T4=T4)


def b_sst(G: np.ndarray, nut: np.ndarray, k: np.ndarray, kmin: float = SMALL) -> np.ndarray:
    """Boussinesq anisotropy of the carrier, -(nut/max(k, kMin)) symm(G), (n, 6)."""
    f = -(np.asarray(nut, float) / np.maximum(np.asarray(k, float), kmin))
    return f[:, None] * mat_to_sym6(symm(G))


def frob2(a6: np.ndarray) -> np.ndarray:
    """Squared Frobenius norm of symmetric (n, 6) tensors, all nine components."""
    return np.sum(SYM_WEIGHT * np.asarray(a6) ** 2, axis=-1)


def realizability_box(b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """clipR: componentwise box. Returns (clipped copy, per-cell 'changed' mask)."""
    out = np.array(b, float, copy=True)
    for c in DIAG:
        out[:, c] = np.clip(out[:, c], *REALIZABLE_DIAG)
    for c in OFFD:
        out[:, c] = np.clip(out[:, c], *REALIZABLE_OFFD)
    changed = np.any(out != np.asarray(b), axis=1)
    return out, changed


def realizability_violations(b: np.ndarray, tol: float = 1e-6) -> Dict[str, int]:
    """Eigenvalues of b outside [-1/3, 2/3] by more than tol."""
    ev = np.linalg.eigvalsh(sym6_to_mat(b))
    return dict(n_below=int(np.sum(ev[:, 0] < -1.0 / 3.0 - tol)),
                n_above=int(np.sum(ev[:, 2] > 2.0 / 3.0 + tol)),
                min_eig=float(ev[:, 0].min()), max_eig=float(ev[:, 2].max()))


# ============================================================================ OpenFOAM fields
def _run_openfoam(cmd: str, timeout: int = 600) -> subprocess.CompletedProcess:
    # cd $HOME first: OpenFOAM aborts silently when the working directory contains a space
    full = f'cd "$HOME" && source "{R}/env/activate.sh" >/dev/null 2>&1 && {cmd}'
    return subprocess.run(["bash", "-c", full], capture_output=True, text=True, timeout=timeout)


def n_cells_of(case) -> int:
    """Cell count from the polyMesh owner header note (no OpenFOAM call)."""
    owner = Path(case) / "constant" / "polyMesh" / "owner"
    head = owner.read_bytes()[:4000].decode("latin-1")
    m = re.search(r"nCells:\s*(\d+)", head)
    if not m:
        raise ValueError(f"no nCells note in {owner}")
    return int(m.group(1))


def _check_ascii(path: Path) -> None:
    head = path.read_bytes()[:2000].decode("latin-1")
    if re.search(r"format\s+binary", head):
        raise ValueError(f"{path} is a binary field; convert it with foamFormatConvert "
                         "(writeFormat ascii, writePrecision 17) before reading it here")


def read_internal(path, n: int) -> np.ndarray:
    path = Path(path)
    _check_ascii(path)
    return read_field(path, n_cells=n).values


def ensure_grad_u(case, time: str) -> Path:
    """OpenFOAM's own grad(U) at `time`, computed once with postProcess and left in place."""
    case = Path(case)
    out = case / time / "grad(U)"
    if not out.exists():
        r = _run_openfoam(f'postProcess -case "{case}" -time {time} -func "grad(U)"')
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"grad(U) failed for {case} at {time}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return out


def state_arrays(case, fields_time: str, grad_time: Optional[str] = None) -> Dict[str, np.ndarray]:
    """k, omega, nut at `fields_time` and G = grad(U) at `grad_time` (default the same time).

    Within one outer iteration the C++ model sees U updated and k, omega, nut lagged, so a
    one-iteration comparison reads the fields at the start time and grad(U) at the end time
. A converged state uses one time.
    """
    case = Path(case)
    grad_time = grad_time or fields_time
    n = n_cells_of(case)
    gpath = ensure_grad_u(case, grad_time)
    out = dict(n=n)
    for f in ("k", "omega", "nut"):
        out[f] = read_internal(case / fields_time / f, n)
    out["G"] = grad9_to_mat(read_internal(gpath, n))
    return out


def sst_state(case, time: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Converged SST state: G, S, W, I1, I2, T1..T4, bSST, cell volumes."""
    case = Path(case)
    time = time or latest_time(case)
    st = state_arrays(case, time, time)
    bas = tensor_basis(st["G"], st["omega"])
    bas.update(st)
    bas["bSST"] = b_sst(st["G"], st["nut"], st["k"])
    bas["V"] = read_cell_volumes(case)
    bas["time"] = time
    bas["case"] = str(case)
    return bas


def dns_anisotropy(case, n: Optional[int] = None) -> Dict[str, object]:
    """b_DNS from <case>/reference/TauDNS, the exclusion mask and its counts."""
    case = Path(case)
    n = n or n_cells_of(case)
    tau = read_internal(case / "reference" / "TauDNS", n)
    k = 0.5 * (tau[:, 0] + tau[:, 3] + tau[:, 5])
    kmax = float(k.max())
    valid = k >= K_DNS_FRACTION * kmax
    b = np.zeros_like(tau)
    b[valid] = tau[valid] / (2.0 * k[valid, None])
    for c in DIAG:
        b[valid, c] -= 1.0 / 3.0
    return dict(b=b, k=k, valid=valid, n_cells=n, n_excluded=int((~valid).sum()),
                n_k_nonpositive=int((k <= 0).sum()), k_max=kmax, tau=tau)


def write_bfrozen(case_dir, time: str, b: np.ndarray, name: str = "bFrozen") -> Path:
    """A frozen anisotropy as a volSymmTensorField: walls zeroGradient, inlet/outlet cyclic,
    defaultFaces empty (the hill and PH-Re10595 patch set)."""
    boundary = """boundaryField
{
    bottomWall
    {
        type            zeroGradient;
    }
    topWall
    {
        type            zeroGradient;
    }
    inlet
    {
        type            cyclic;
    }
    outlet
    {
        type            cyclic;
    }
    defaultFaces
    {
        type            empty;
    }
}"""
    b = np.asarray(b, float)
    if not np.all(np.isfinite(b)):
        raise ValueError("non-finite values in the frozen anisotropy")
    path = Path(case_dir) / time / name
    write_field(path, name, b, boundary, (0, 0, 0, 0, 0, 0, 0), "volSymmTensorField", time)
    return path


# ============================================================================ weights file
@dataclass
class TBNNWeights:
    mu: np.ndarray
    sigma: np.ndarray
    clip_lo: float
    clip_hi: float
    s: np.ndarray
    layers: List[Tuple[np.ndarray, np.ndarray]]
    activation: str = "leakyrelu"
    leak: float = 0.1

    @property
    def n_inv(self):
        return int(len(self.mu))

    @property
    def n_basis(self):
        return int(len(self.s))


def _fmt(v: float) -> str:
    return format(float(v), ".17g")


def write_tbnn_weights(path, w: TBNNWeights) -> str:
    """Write the plain-text format of tbnnEval.H at 17 significant digits (exact round trip).
    Returns the sha256 of the file."""
    lines = ["TBNN 1", f"{w.n_inv} {w.n_basis} {w.activation} {_fmt(w.leak)}",
             " ".join(_fmt(v) for v in w.mu), " ".join(_fmt(v) for v in w.sigma),
             f"{_fmt(w.clip_lo)} {_fmt(w.clip_hi)}", " ".join(_fmt(v) for v in w.s),
             str(len(w.layers))]
    for W, b in w.layers:
        W = np.asarray(W, float); b = np.asarray(b, float)
        lines.append(f"{W.shape[1]} {W.shape[0]}")
        for row in W:
            lines.append(" ".join(_fmt(v) for v in row))
        lines.append(" ".join(_fmt(v) for v in b))
    text = "\n".join(lines) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return hashlib.sha256(text.encode()).hexdigest()


def read_tbnn_weights(path) -> TBNNWeights:
    """Reader with the same checks as tbnnEval.H."""
    toks = Path(path).read_text().split()
    pos = [0]

    def nxt(what):
        if pos[0] >= len(toks):
            raise ValueError(f"{path}: truncated ({what})")
        t = toks[pos[0]]; pos[0] += 1
        return t

    def num(what):
        v = float(nxt(what))
        if not math.isfinite(v):
            raise ValueError(f"{path}: non-finite value ({what})")
        return v

    if nxt("magic") != "TBNN" or nxt("version") != "1":
        raise ValueError(f"{path}: expected header 'TBNN 1'")
    n_inv = int(nxt("nInv")); n_basis = int(nxt("nBasis"))
    act = nxt("activation"); leak = num("leak")
    if n_inv <= 0 or n_basis <= 0:
        raise ValueError(f"{path}: nInv and nBasis must be positive")
    if act not in ("leakyrelu", "tanh"):
        raise ValueError(f"{path}: unknown activation {act!r}")
    mu = np.array([num("mu") for _ in range(n_inv)])
    sigma = np.array([num("sigma") for _ in range(n_inv)])
    if np.any(sigma <= 0):
        raise ValueError(f"{path}: sigma must be positive")
    lo, hi = num("clipLo"), num("clipHi")
    if not lo < hi:
        raise ValueError(f"{path}: clipLo must be below clipHi")
    s = np.array([num("s") for _ in range(n_basis)])
    n_layers = int(nxt("nLayers"))
    if n_layers <= 0:
        raise ValueError(f"{path}: bad nLayers")
    layers = []
    prev = n_inv
    for l in range(n_layers):
        nin, nout = int(nxt("nIn")), int(nxt("nOut"))
        if nin != prev or nout <= 0:
            raise ValueError(f"{path}: layer {l} nIn={nin} does not match {prev}")
        W = np.array([num("W") for _ in range(nin * nout)]).reshape(nout, nin)
        b = np.array([num("b") for _ in range(nout)])
        layers.append((W, b)); prev = nout
    if prev != n_basis:
        raise ValueError(f"{path}: last layer nOut does not equal nBasis")
    if pos[0] != len(toks):
        raise ValueError(f"{path}: trailing token {toks[pos[0]]!r}")
    return TBNNWeights(mu=mu, sigma=sigma, clip_lo=lo, clip_hi=hi, s=s, layers=layers,
                       activation=act, leak=leak)


def forward_numpy(w: TBNNWeights, x: np.ndarray) -> np.ndarray:
    h = np.asarray(x, float)
    for li, (W, b) in enumerate(w.layers):
        h = h @ W.T + b
        if li < len(w.layers) - 1:
            h = np.tanh(h) if w.activation == "tanh" else np.where(h >= 0.0, h, w.leak * h)
    return h


def eval_tbnn(w, I1: np.ndarray, I2: np.ndarray, T: np.ndarray, clip_realizable: bool = True) -> Dict[str, np.ndarray]:
    """Numpy evaluation with the C++ operations: standardise and clip the invariants, forward,
    b = sum g_n s_n T_n, optional realizability box. T is (n, 3, 6)."""
    if not isinstance(w, TBNNWeights):
        w = read_tbnn_weights(w)
    I = np.stack([np.asarray(I1, float), np.asarray(I2, float)], axis=1)
    xr = (I - w.mu) / w.sigma
    inv_clipped = np.any((xr < w.clip_lo) | (xr > w.clip_hi), axis=1)
    x = np.clip(xr, w.clip_lo, w.clip_hi)
    g = forward_numpy(w, x)
    b_raw = np.einsum("nk,nkc->nc", g * w.s, np.asarray(T, float))
    if clip_realizable:
        b, real_clipped = realizability_box(b_raw)
    else:
        b, real_clipped = b_raw.copy(), np.zeros(len(b_raw), bool)
    return dict(x=x, g=g, b_raw=b_raw, b=b, inv_clipped=inv_clipped, real_clipped=real_clipped,
                n_inv_clipped=int(inv_clipped.sum()), n_real_clipped=int(real_clipped.sum()))


def standardisation(I1, I2, T: np.ndarray) -> Dict[str, np.ndarray]:
    """mu, sigma of the raw invariants and s_n = 1/RMS(|T_n|_F) over the given cells."""
    I = np.stack([I1, I2], axis=1)
    mu = I.mean(axis=0)
    sigma = I.std(axis=0)
    if np.any(sigma <= 0):
        raise ValueError("an invariant has zero spread over the given cells")
    rms = np.sqrt(np.mean(frob2(T), axis=0))   # T (n, 3, 6) -> (3,)
    if np.any(rms <= 0):
        raise ValueError("a basis tensor is identically zero over the given cells")
    return dict(mu=mu, sigma=sigma, s=1.0 / rms)


def write_random_weights(path, seed: int, mu=(0.0, 0.0), sigma=(1.0, 1.0), s=(1.0, 1.0, 1.0),
                         hidden: int = 20) -> str:
    """Fixed-seed random 2-20-20-3 leaky ReLU network (a verification fixture, not a model)."""
    rng = np.random.default_rng(seed)
    sizes = [2, hidden, hidden, 3]
    layers = []
    for nin, nout in zip(sizes[:-1], sizes[1:]):
        bound = math.sqrt(6.0 / nin)
        layers.append((rng.uniform(-bound, bound, size=(nout, nin)) * 0.5,
                       rng.normal(0.0, 0.1, size=nout)))
    w = TBNNWeights(mu=np.asarray(mu, float), sigma=np.asarray(sigma, float), clip_lo=-INV_CLIP,
                    clip_hi=INV_CLIP, s=np.asarray(s, float), layers=layers)
    return write_tbnn_weights(path, w)


def write_boussinesq_weights(path, hidden: int = 20) -> str:
    """mu 0, sigma 1, s (1, 1, 1), every weight and hidden bias 0, output bias (-1, 0, 0):
    g = (-1, 0, 0) for every input, so b = -S (plan V4)."""
    sizes = [2, hidden, hidden, 3]
    layers = [(np.zeros((nout, nin)), np.zeros(nout)) for nin, nout in zip(sizes[:-1], sizes[1:])]
    layers[-1] = (layers[-1][0], np.array([-1.0, 0.0, 0.0]))
    w = TBNNWeights(mu=np.zeros(2), sigma=np.ones(2), clip_lo=-INV_CLIP, clip_hi=INV_CLIP,
                    s=np.ones(3), layers=layers)
    return write_tbnn_weights(path, w)


# ============================================================================ dataset
def training_entries(cases: Sequence[str] = TRAINING_HILLS, time_of: Optional[Dict[str, str]] = None) -> List[dict]:
    """(SST baseline, time, DNS case) triples for the hills: cases/periodic_hills/<c>_SST at its
    latest (or given) time, TauDNS from cases/periodic_hills/<c>/reference."""
    out = []
    for c in cases:
        sst = R / "cases" / "periodic_hills" / f"{c}_SST"
        t = (time_of or {}).get(c) or latest_time(sst)
        out.append(dict(name=c, sst_case=str(sst), time=str(t),
                        dns_case=str(R / "cases" / "periodic_hills" / c)))
    return out


def assemble_dataset(entries: Sequence[dict], verbose: bool = True) -> Dict[str, object]:
    """Pooled training data. X raw invariants (n, 2), T (n, 3, 6), Y = b_DNS (n, 6), bSST, V,
    case index; only label-valid cells. Also mu, sigma, s over the pooled cells and the S-cap
    diagnostic."""
    Xs, Ts, Ys, Bs, Vs, idx, per_case = [], [], [], [], [], [], {}
    smax = wmax = 0.0
    n_above = n_tot = 0
    for ci, e in enumerate(entries):
        st = sst_state(e["sst_case"], e["time"])
        dns = dns_anisotropy(e["dns_case"], st["n"])
        if dns["n_cells"] != st["n"]:
            raise ValueError(f"{e['name']}: DNS and SST cell counts differ")
        m = dns["valid"]
        Xs.append(np.stack([st["I1"][m], st["I2"][m]], axis=1))
        Ts.append(np.stack([st["T1"][m], st["T2"][m], st["T3"][m]], axis=1))
        Ys.append(dns["b"][m]); Bs.append(st["bSST"][m]); Vs.append(st["V"][m])
        idx.append(np.full(int(m.sum()), ci))
        Sm = np.abs(st["S"][m]).reshape(-1, 9).max(axis=1)
        Wm = np.abs(st["W"][m]).reshape(-1, 9).max(axis=1)
        smax = max(smax, float(Sm.max())); wmax = max(wmax, float(Wm.max()))
        n_above += int(np.sum(np.maximum(Sm, Wm) > S_CAP_EQUIV)); n_tot += int(m.sum())
        per_case[e["name"]] = dict(sst_case=e["sst_case"], time=e["time"], n_cells=st["n"],
                                   n_used=int(m.sum()), n_excluded=dns["n_excluded"],
                                   n_k_nonpositive=dns["n_k_nonpositive"],
                                   realizability=realizability_violations(dns["b"][m]))
    X = np.concatenate(Xs); T = np.concatenate(Ts); Y = np.concatenate(Ys)
    std = standardisation(X[:, 0], X[:, 1], T)
    cap = dict(max_abs_S_component=smax, max_abs_W_component=wmax, cap=S_CAP_EQUIV,
               fraction_above=n_above / max(n_tot, 1), n_above=n_above, n_total=n_tot,
               over_one_percent=(n_above / max(n_tot, 1)) > 0.01)
    if verbose:
        for k, v in per_case.items():
            print(f"  {k}: {v['n_used']} cells used, {v['n_excluded']} excluded (k_DNS < 1e-3 max), "
                  f"eigenvalue violations {v['realizability']['n_below'] + v['realizability']['n_above']}")
        print(f"  S/W component cap diagnostic: max |S_ij| {smax:.3f}, max |W_ij| {wmax:.3f}, "
              f"{100 * cap['fraction_above']:.2f} % of cells above {S_CAP_EQUIV} (cap kept off)")
    return dict(X=X, T=T, Y=Y, bSST=np.concatenate(Bs), V=np.concatenate(Vs),
                case_index=np.concatenate(idx), names=[e["name"] for e in entries],
                mu=std["mu"], sigma=std["sigma"], s=std["s"], per_case=per_case, cap=cap)


# ============================================================================ network (torch)
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_tbnn_class():
    torch, nn = _torch()

    class TBNNNet(nn.Module):
        """2 -> 20 -> 20 -> 3, leaky ReLU 0.1, He-uniform init (sandialabs/tbnn defaults).
        forward(x, Ts) takes standardised clipped invariants and the SCALED basis s_n T_n."""

        def __init__(self, n_inv: int = 2, n_basis: int = 3, hidden: int = 20, n_hidden: int = 2,
                     leak: float = 0.1):
            super().__init__()
            sizes = [n_inv] + [hidden] * n_hidden + [n_basis]
            self.leak = leak
            self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])])
            for lin in self.layers:
                nn.init.kaiming_uniform_(lin.weight, a=leak, nonlinearity="leaky_relu")
                nn.init.zeros_(lin.bias)

        def g(self, x):
            h = x
            for lin in self.layers[:-1]:
                h = torch.nn.functional.leaky_relu(lin(h), self.leak)
            return self.layers[-1](h)

        def forward(self, x, Ts):
            return torch.einsum("nk,nkc->nc", self.g(x), Ts)

    return TBNNNet


def _standardise_inputs(X, mu, sigma):
    return np.clip((X - mu) / sigma, -INV_CLIP, INV_CLIP)


def split_cells(n: int, frac_train: float = 0.8, split_seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """80/20 random cell split. The split seed is fixed and independent of the initialisation
    seed, so that validation losses of different seeds are measured on the same cells."""
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n)
    ntr = int(round(frac_train * n))
    return np.sort(perm[:ntr]), np.sort(perm[ntr:])


def rmse9(b_pred, b_ref) -> float:
    d = np.asarray(b_pred, float) - np.asarray(b_ref, float)
    return float(np.sqrt(np.mean(frob2(d)) / 9.0))


def train_tbnn(data: Dict[str, object], seed: int, max_epochs: int = 2000, min_epochs: int = 1000,
               interval: int = 100, average_interval: int = 4, lr: float = 1e-2, lr_min: float = 1e-4,
               batch: int = 256, split_seed: int = 0, n_threads: int = 2, verbose: bool = True):
    """Train one seed.

    Reference settings (sandialabs/tbnn turbulence example): 2 x 20 leaky ReLU, Adam,
    RMSE over the tensor components, 80 percent training split, 1000 to 2000 epochs, early
    stopping checked every 100 epochs averaged over 4 intervals: after min_epochs, stop when the
    mean validation loss of the last 4 checks is not below the mean of the 4 before.
    DEVIATIONS from the reference defaults, recorded here: mini-batch
    256 instead of 1 (a batch of one over about 35 000 cells per epoch is 2000 times the cost),
    and a cosine learning-rate decay from 1e-2 to 1e-4 over max_epochs (the reference keeps a
    fixed rate). Loss: mean over cells of the nine-component squared error, reported as RMSE.
    """
    torch, _nn = _torch()
    torch.manual_seed(seed)
    torch.set_num_threads(n_threads)
    Net = build_tbnn_class()
    model = Net()
    X = _standardise_inputs(data["X"], data["mu"], data["sigma"])
    Ts = data["T"] * np.asarray(data["s"])[None, :, None]
    Y = data["Y"]
    itr, iva = split_cells(len(X), split_seed=split_seed)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    Xt, Tt, Yt = t(X), t(Ts), t(Y)
    wt = t(SYM_WEIGHT)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    def loss_on(ids):
        with torch.no_grad():
            d = model(Xt[ids], Tt[ids]) - Yt[ids]
            return float(torch.sqrt(((d ** 2) * wt).sum(1).mean() / 9.0))

    hist = []
    epochs_used = max_epochs
    for ep in range(1, max_epochs + 1):
        for gparam in opt.param_groups:
            gparam["lr"] = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * (ep - 1) / max_epochs))
        perm = itr[rng.permutation(len(itr))]
        model.train()
        for st in range(0, len(perm), batch):
            ids = perm[st:st + batch]
            opt.zero_grad()
            d = model(Xt[ids], Tt[ids]) - Yt[ids]
            loss = ((d ** 2) * wt).sum(1).mean() / 9.0
            loss.backward()
            opt.step()
        if ep % interval == 0:
            model.eval()
            rec = dict(epoch=ep, train_rmse=loss_on(itr), val_rmse=loss_on(iva))
            hist.append(rec)
            if verbose:
                print(f"    seed {seed} epoch {ep}: train {rec['train_rmse']:.5f} val {rec['val_rmse']:.5f}", flush=True)
            v = [h["val_rmse"] for h in hist]
            if ep >= min_epochs and len(v) >= 2 * average_interval:
                if np.mean(v[-average_interval:]) >= np.mean(v[-2 * average_interval:-average_interval]):
                    epochs_used = ep
                    break
    model.eval()
    record = dict(seed=seed, epochs_used=epochs_used, history=hist,
                  train_rmse=loss_on(itr), val_rmse=loss_on(iva), n_train=len(itr), n_val=len(iva),
                  split_seed=split_seed, batch=batch, lr=lr, lr_min=lr_min,
                  gap=(loss_on(iva) - loss_on(itr)) / max(loss_on(itr), 1e-30))
    return model, record


def select_seed(data, seeds: Sequence[int] = (0, 1, 2, 3, 4), **kw):
    models, records = {}, {}
    for s in seeds:
        m, rec = train_tbnn(data, s, **kw)
        models[s], records[s] = m, rec
    best = min(records, key=lambda s: records[s]["val_rmse"])
    return best, models, records


def model_to_weights(model, mu, sigma, s) -> TBNNWeights:
    layers = [(lin.weight.detach().double().cpu().numpy(), lin.bias.detach().double().cpu().numpy())
              for lin in model.layers]
    return TBNNWeights(mu=np.asarray(mu, float), sigma=np.asarray(sigma, float), clip_lo=-INV_CLIP,
                       clip_hi=INV_CLIP, s=np.asarray(s, float), layers=layers, leak=float(model.leak))


def export_tbnn_weights(model, path, mu, sigma, s) -> str:
    return write_tbnn_weights(path, model_to_weights(model, mu, sigma, s))


def eval_exported_tbnn(path, I1, I2, T, clip_realizable: bool = True):
    return eval_tbnn(read_tbnn_weights(path), I1, I2, T, clip_realizable=clip_realizable)


def check_export(model, path, X: np.ndarray, T: np.ndarray, mu, sigma, s, tol: float = 1e-6) -> float:
    """Torch model in float64 against the exported text in float64, on raw invariants X (n, 2)
    and unscaled T (n, 3, 6), before the realizability box; max abs over g and b (gate V5)."""
    torch, _nn = _torch()
    m64 = copy.deepcopy(model).double()
    x = _standardise_inputs(np.asarray(X, float), mu, sigma)
    Ts = np.asarray(T, float) * np.asarray(s)[None, :, None]
    with torch.no_grad():
        g_t = m64.g(torch.tensor(x, dtype=torch.float64)).numpy()
        b_t = m64(torch.tensor(x, dtype=torch.float64), torch.tensor(Ts, dtype=torch.float64)).numpy()
    ev = eval_exported_tbnn(path, X[:, 0], X[:, 1], T, clip_realizable=False)
    err = max(float(np.abs(ev["g"] - g_t).max()), float(np.abs(ev["b_raw"] - b_t).max()))
    if err >= tol:
        raise AssertionError(f"TBNN export check FAILED for {path}: max abs {err:.3e} >= {tol:.1e}")
    return err


# ============================================================================ a priori metrics
def region_masks_sst(Uref: np.ndarray, y_wall: np.ndarray, G: np.ndarray, h: float = 1.0) -> Dict[str, np.ndarray]:
    """Regions: whole; reference reversed flow (Uref_x < 0); near wall (y < 0.1 h); wide shear layer (not near wall, not reversed, |symm(G)| above the 90th percentile of
    that subset, with the SST strain); core (the rest)."""
    n = len(Uref)
    whole = np.ones(n, bool)
    rev = Uref[:, 0] < 0.0
    near = y_wall < 0.1 * h
    Smag = np.sqrt(2.0 * np.sum(symm(G) ** 2, axis=(1, 2)))
    sub = ~near & ~rev
    thr = np.percentile(Smag[sub], 90.0) if sub.any() else np.inf
    shear = sub & (Smag > thr)
    core = ~(rev | near | shear)
    return dict(whole=whole, reversed=rev, near_wall=near, shear_wide=shear, core=core)


def apriori_metrics(b_pred: np.ndarray, b_ref: np.ndarray, V: np.ndarray, regions: Dict[str, np.ndarray]) -> Dict[str, dict]:
    """Per region, with its cell count: RMSE per component (cell and volume weighted), R^2 per
    component against the reference variance (cell weighted), Frobenius RMSE over the six unique
    components (cell and volume weighted)."""
    names = ("xx", "xy", "xz", "yy", "yz", "zz")
    out = {}
    for rname, m in regions.items():
        rec = dict(n_cells=int(m.sum()))
        if m.sum() == 0:
            out[rname] = rec
            continue
        d = b_pred[m] - b_ref[m]
        w = V[m] / V[m].sum()
        for c, nm in enumerate(names):
            ref = b_ref[m, c]
            var = float(np.mean((ref - ref.mean()) ** 2))
            mse = float(np.mean(d[:, c] ** 2))
            rec[nm] = dict(rmse_cell=math.sqrt(mse), rmse_vol=float(np.sqrt(np.sum(w * d[:, c] ** 2))),
                           r2=(1.0 - mse / var) if var > 0 else float("nan"))
        rec["frob6_rmse_cell"] = float(np.sqrt(np.mean(np.sum(d ** 2, axis=1) / 6.0)))
        rec["frob6_rmse_vol"] = float(np.sqrt(np.sum(w * np.sum(d ** 2, axis=1) / 6.0)))
        out[rname] = rec
    return out


# ============================================================================ selftest
def selftest(epochs: int = 60) -> None:
    """Synthetic checks, no OpenFOAM: identities, rotation sign, weights round trip, Boussinesq
    network, training reduces the loss, float64 export check below 1e-6."""
    import tempfile
    rng = np.random.default_rng(1)
    n = 4000
    # 2-D incompressible gradients: G_ij = dU_j/dx_i, du/dx = -dv/dy
    a = rng.normal(size=n); b = rng.normal(size=n); c = rng.normal(size=n)
    G = np.zeros((n, 3, 3))
    G[:, 0, 0] = a; G[:, 1, 1] = -a; G[:, 1, 0] = b; G[:, 0, 1] = c
    omega = np.exp(rng.normal(size=n))
    bas = tensor_basis(G, omega)
    # identities of a traceless 2-D S
    T4pred = (bas["I2"] / bas["I1"])[:, None] * bas["T3"]
    err = np.abs(bas["T4"] - T4pred).max() / np.abs(bas["T4"]).max()
    assert err < 1e-10, f"T4 = (I2/I1) T3 identity {err:.2e}"
    assert np.abs(np.trace(sym6_to_mat(bas["T2"]), axis1=1, axis2=2)).max() < 1e-12
    assert np.all(bas["I2"] <= 1e-15) and np.all(bas["I1"] >= 0)
    # rotation sign: simple shear U = (gamma y, 0, 0): dU_x/dy = gamma -> G[1, 0] = gamma;
    # paper Omega_xy = 0.5 (dU_x/dy - dU_y/dx) = 0.5 gamma (tau = 1)
    Gs = np.zeros((1, 3, 3)); Gs[0, 1, 0] = 2.0
    assert abs(tensor_basis(Gs, np.ones(1))["W"][0, 0, 1] - 1.0) < 1e-15, "W sign"
    # label-free Boussinesq identity with nut = k/omega
    k = np.exp(rng.normal(size=n)); nut = k / omega
    diff = np.abs(-bas["T1"] - b_sst(G, nut, k)).max()
    assert diff < 1e-12 * np.abs(bas["T1"]).max(), "b_SST = -S with nut = k/omega"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "w.txt"
        write_boussinesq_weights(p)
        T = np.stack([bas["T1"], bas["T2"], bas["T3"]], axis=1)
        ev = eval_tbnn(p, bas["I1"], bas["I2"], T, clip_realizable=False)
        assert np.array_equal(ev["g"], np.tile([-1.0, 0.0, 0.0], (n, 1))), "Boussinesq g"
        assert np.abs(ev["b"] + bas["T1"]).max() == 0.0, "Boussinesq b = -S"
        # header checks
        write_random_weights(p, seed=3)
        w = read_tbnn_weights(p)
        write_tbnn_weights(Path(td) / "w2.txt", w)
        assert (Path(td) / "w2.txt").read_text() == p.read_text(), "weights text round trip"
        bad = p.read_text().replace("TBNN 1", "TBNN 2")
        (Path(td) / "bad.txt").write_text(bad)
        try:
            read_tbnn_weights(Path(td) / "bad.txt"); raise AssertionError("bad header accepted")
        except ValueError:
            pass
        # training on a synthetic target in the span of the basis
        std = standardisation(bas["I1"], bas["I2"], T)
        x = _standardise_inputs(np.stack([bas["I1"], bas["I2"]], 1), std["mu"], std["sigma"])
        g_true = np.stack([-0.5 + 0.2 * np.tanh(x[:, 0]), 0.3 * np.tanh(x[:, 1]), 0.1 + 0.0 * x[:, 0]], 1)
        Y = np.einsum("nk,nkc->nc", g_true * std["s"], T)
        data = dict(X=np.stack([bas["I1"], bas["I2"]], 1), T=T, Y=Y, mu=std["mu"], sigma=std["sigma"], s=std["s"])
        model, rec = train_tbnn(data, seed=0, max_epochs=epochs, min_epochs=epochs // 2, interval=10,
                                batch=256, verbose=False)
        h = rec["history"]
        assert h[-1]["val_rmse"] < 0.5 * h[0]["val_rmse"] or h[-1]["val_rmse"] < 1e-3, \
            f"training did not reduce the loss: {h[0]['val_rmse']:.4f} -> {h[-1]['val_rmse']:.4f}"
        pe = Path(td) / "exported.txt"
        export_tbnn_weights(model, pe, std["mu"], std["sigma"], std["s"])
        e = check_export(model, pe, data["X"], T, std["mu"], std["sigma"], std["s"])
        print(f"selftest: identities ok, W sign ok, Boussinesq network exact, weights round trip exact, "
              f"training val RMSE {h[0]['val_rmse']:.4f} -> {h[-1]['val_rmse']:.4f} over {rec['epochs_used']} epochs, "
              f"export check {e:.2e}")
    print("fiml.tbnn selftest PASSED")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
