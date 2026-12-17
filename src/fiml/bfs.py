"""
fiml.bfs -- the backward-facing step: reference data, the interpolating
observation operator, the correction window, and the step's metrics.

Choices made here: the experiment is the physical reference (the CFL3D SA solution is
used for verification only); the wallShearStress function object has the opposite sign to
the physical stress; the reattachment point is taken from the largest reversed-flow region;
observation noise is 2 percent of the reference velocity; the profile metrics have a noise
floor; and U_ref is the centre-channel velocity near x/H = -4.

Observation vector, N_obs = 237, blocks in this order:
    u/U_ref at x/H = 1, 4, 6, 10, all 28 points each   (112)
    v/U_ref at the same points                          (112)
    Cf on the downstream wall at the 13 points 0 < x/H < 21 (13)

Mapping onto the mesh. The level-3 grid has no exact cell columns
at the stations, so each observation is a fixed convex combination of four
cells: in each of the two complete cell columns bracketing the station, linear
interpolation in y between the cell centres bracketing the experimental y; then
linear interpolation in x between the two column points, using the x positions
those column points actually have (a column drifts in x by up to about 1e-3 H,
so using the interpolated x rather than a nominal column x makes the operator
exact on any field linear in x and y). Complete columns are found by splitting
the x-sorted cell centres wherever consecutive x differ by more than 2e-3 H and
keeping groups of at least 100 cells, with distinct y, spanning y < 0.01 H to
y > 8.9 H. Skin friction is linear interpolation in x over the downstream-wall
face centres. U_ref is fixed once from the baseline solution and used for every
member, which keeps the operator linear.

The wall-shear sign is asserted at build time by the verification scorer's own
rule (median sign of the function-object stress against the near-wall velocity
beyond x = 30 H) and must come out negative; the operator refuses to
build otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from fiml.config import fiml_root
from fiml.io import (
    read_field, read_cell_centres, patch_face_geometry, boundary_face_owner_cells,
    read_patch_field_value, latest_time,
)
from fiml.metrics import primary_reattachment, reversed_intervals_open, bfs_inflow

STATIONS = (1.0, 4.0, 6.0, 10.0)
WALL_PATCH = "downstreamWall"
UPSTREAM_PATCH = "upstreamWall"
X_R_EXP = 6.26
X_R_EXP_UNC = 0.10
LOW_Y = 1.5                      # E_prof,low: points with y/H <= 1.5
SPLIT_Y = 4.0                    # pre-flight split: inside / above the window height
DEFAULT_WINDOW = dict(x_min=-1.0, x_max=20.0, y_min=0.0, y_max=4.0, taper_width=0.5)
KL_SETTINGS = dict(sigma=0.5, ell_x=1.0, ell_y=0.25, n_kl_store=80, n_kl=40,
                   n_landmarks=3000, seed=0)


def tmr_validation_dir() -> Path:
    return fiml_root() / "data" / "raw" / "tmr" / "backstep_validation"


def read_nu(case) -> float:
    text = (Path(case) / "constant" / "transportProperties").read_text()
    return float(re.search(r"nu\s+\[[^\]]*\]\s+([0-9.eE+-]+);", text).group(1))


# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #

def load_exp_profiles(path) -> List[Dict[str, np.ndarray]]:
    """Driver and Seegmiller profiles (`profiles.exp.dat`): one dict per zone,
    in file order, with the station `x` (x/H) and arrays `id`, `y`, `u`, `v`,
    `uu`, `vv`, `uv` (y/H, u/U_ref, v/U_ref, 1000 times the normalised
    Reynolds stresses)."""
    zones = []
    cur = None
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        if not s or s.startswith("#") or s.lower().startswith("variables"):
            continue
        if s.lower().startswith("zone"):
            m = re.search(r"x/H\s*=\s*([-+0-9.eE]+)", s)
            if not m:
                raise ValueError(f"{path}: zone line without x/H: {s!r}")
            cur = dict(x=float(m.group(1)), rows=[])
            zones.append(cur)
            continue
        if cur is None:
            raise ValueError(f"{path}: data before the first zone")
        cur["rows"].append([float(v) for v in s.split()])
    out = []
    for z in zones:
        a = np.array(z["rows"], dtype=float)
        out.append(dict(x=z["x"], id=a[:, 0], y=a[:, 1], u=a[:, 2], v=a[:, 3],
                        uu=a[:, 4], vv=a[:, 5], uv=a[:, 6]))
    return out


def load_exp_cf(path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Driver and Seegmiller lower-wall skin friction (`cf.exp.dat`):
    (x/H, Cf, error), in file order."""
    rows = []
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        if not s or s.startswith("#") or s.lower().startswith(("variables", "zone")):
            continue
        rows.append([float(v) for v in s.split()])
    a = np.array(rows, dtype=float)
    return a[:, 0], a[:, 1], a[:, 2]


# --------------------------------------------------------------------------- #
# Interpolation onto the mesh
# --------------------------------------------------------------------------- #

def complete_columns(C: np.ndarray, tol: float = 2e-3, min_cells: int = 100,
                     y_lo: float = 0.01, y_hi: float = 8.9) -> List[Dict[str, object]]:
    """Complete cell columns, sorted by x: each a dict with the mean column `x`
    and `idx`, the cell indices sorted by ascending y."""
    x = C[:, 0]
    y = C[:, 1]
    o = np.argsort(x, kind="stable")
    xs = x[o]
    br = np.where(np.diff(xs) > tol)[0]
    starts = np.r_[0, br + 1]
    ends = np.r_[br + 1, len(xs)]
    cols = []
    for a, b in zip(starts, ends):
        if b - a < min_cells:
            continue
        idx = o[a:b]
        yy = y[idx]
        if yy.min() >= y_lo or yy.max() <= y_hi:
            continue
        if np.unique(yy).shape[0] != yy.shape[0]:
            continue
        idx = idx[np.argsort(yy, kind="stable")]
        cols.append(dict(x=float(x[idx].mean()), idx=idx))
    cols.sort(key=lambda c: c["x"])
    return cols


def _column_point(C: np.ndarray, col_idx: np.ndarray, y_t: float):
    """Two cells of a column bracketing y_t, their weights, and the x of the
    interpolated point."""
    yy = C[col_idx, 1]
    k = int(np.searchsorted(yy, y_t, side="right")) - 1
    if k < 0 or k >= yy.shape[0] - 1:
        raise ValueError(f"y = {y_t} outside the column's cell-centre range "
                         f"[{yy[0]}, {yy[-1]}]; no extrapolation")
    t = (y_t - yy[k]) / (yy[k + 1] - yy[k])
    cells = (int(col_idx[k]), int(col_idx[k + 1]))
    w = (1.0 - t, t)
    xhat = w[0] * C[cells[0], 0] + w[1] * C[cells[1], 0]
    return cells, w, xhat


def profile_interpolation_matrix(C: np.ndarray, x_s: float, y_targets: Sequence[float],
                                 columns: List[Dict[str, object]]
                                 ) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    """Column-bilinear weights for the points (x_s, y) of one station.

    Returns (idx, w, (x_left, x_right)): idx and w are (n, 4) arrays of cell
    indices and weights, one row per target y, so that the value at a point is
    sum_k w[k] * field[idx[k]].
    """
    xc = np.array([c["x"] for c in columns])
    iL = int(np.searchsorted(xc, x_s, side="right")) - 1
    if iL < 0 or iL + 1 >= len(columns):
        raise ValueError(f"station x = {x_s} is not bracketed by two complete columns")
    L, Rc = columns[iL], columns[iL + 1]
    idx = np.zeros((len(y_targets), 4), dtype=int)
    w = np.zeros((len(y_targets), 4))
    for i, y_t in enumerate(y_targets):
        cl, wl, xl = _column_point(C, L["idx"], float(y_t))
        cr, wr, xr = _column_point(C, Rc["idx"], float(y_t))
        if not (xl <= x_s <= xr):
            raise ValueError(f"station x = {x_s} at y = {y_t} lies outside its "
                             f"column points [{xl}, {xr}]")
        s = (x_s - xl) / (xr - xl)
        idx[i] = [cl[0], cl[1], cr[0], cr[1]]
        w[i] = [(1.0 - s) * wl[0], (1.0 - s) * wl[1], s * wr[0], s * wr[1]]
    return idx, w, (L["x"], Rc["x"])


def wall_interpolation_matrix(xf: np.ndarray, x_targets: Sequence[float]
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """Linear interpolation in x over patch faces. `xf` is the face-centre x in
    patch face order; returns (idx, w), (m, 2) arrays in that face numbering."""
    order = np.argsort(xf, kind="stable")
    xs = xf[order]
    idx = np.zeros((len(x_targets), 2), dtype=int)
    w = np.zeros((len(x_targets), 2))
    for i, x_t in enumerate(x_targets):
        k = int(np.searchsorted(xs, x_t, side="right")) - 1
        if k < 0 or k >= xs.shape[0] - 1:
            raise ValueError(f"x = {x_t} outside the patch face range [{xs[0]}, {xs[-1]}]")
        s = (x_t - xs[k]) / (xs[k + 1] - xs[k])
        idx[i] = [order[k], order[k + 1]]
        w[i] = [1.0 - s, s]
    return idx, w


def apply_weights(values: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.sum(values[idx] * w, axis=1)


def wall_shear_sign(case, time: str, patch: str = WALL_PATCH, x_far: float = 30.0) -> float:
    """The verification scorer's sign rule: +1 if the function-object stress
    and the near-wall velocity have the same median sign beyond `x_far`,
    else -1. The correct answer for the step cases is -1."""
    case = Path(case)
    xy, _ = patch_face_geometry(case, patch)
    tau = np.asarray(read_patch_field_value(case / time / "wallShearStress", patch))[:, 0]
    own = boundary_face_owner_cells(case, patch)
    ux = read_field(case / time / "U").values[own, 0]
    far = xy[:, 0] > x_far
    return 1.0 if np.median(tau[far]) * np.median(ux[far]) > 0 else -1.0


# --------------------------------------------------------------------------- #
# Observation operator
# --------------------------------------------------------------------------- #

@dataclass
class BFSObservationOperator:
    """H for the step. `target()` and `extract()` share the station, point and
    weight arrays built once, so d and g cannot drift apart. All velocities
    are divided by the fixed `u_ref`; Cf = tau_sign * tau_x / (0.5 u_ref^2)."""

    case: str
    reference_dir: str
    restart_time: str
    stations: List[float]
    u_ref: float
    n_cells: int
    wall_patch: str
    n_faces: int
    tau_sign: float
    sigma_u_frac: float
    sigma_cf_frac: float
    prof_station: np.ndarray        # (112,) station x of each profile point
    prof_y: np.ndarray              # (112,)
    P_idx: np.ndarray               # (112, 4)
    P_w: np.ndarray                 # (112, 4)
    cf_x: np.ndarray                # (13,)
    Cf_idx: np.ndarray              # (13, 2) patch face indices
    Cf_w: np.ndarray                # (13, 2)
    sigma: np.ndarray               # (237,)
    cf_x_max: float = 21.0
    variant: str = "bfs_profiles_cf"

    @property
    def n_prof(self) -> int:
        return int(self.prof_y.shape[0])

    @property
    def n_obs(self) -> int:
        return 2 * self.n_prof + int(self.cf_x.shape[0])

    @property
    def sigma_obs(self) -> float:
        """Velocity-block noise (nondimensional), for code that expects a scalar."""
        return float(self.sigma[0])

    def blocks(self) -> Dict[str, slice]:
        n = self.n_prof
        return {"u": slice(0, n), "v": slice(n, 2 * n), "cf": slice(2 * n, self.n_obs)}

    def station_masks(self) -> Dict[float, np.ndarray]:
        """Boolean masks over the profile points, one per station."""
        return {float(s): self.prof_station == s for s in self.stations}

    # ---- reference ----------------------------------------------------------
    def _reference_arrays(self, reference_dir=None):
        ref = Path(reference_dir) if reference_dir is not None else Path(self.reference_dir)
        zones = {z["x"]: z for z in load_exp_profiles(ref / "profiles.exp.dat")}
        u, v, ys, st = [], [], [], []
        for s in self.stations:
            if s not in zones:
                raise ValueError(f"{ref}: no profile zone at x/H = {s}")
            z = zones[s]
            u.append(z["u"]); v.append(z["v"]); ys.append(z["y"])
            st.append(np.full(z["y"].shape[0], s))
        ys = np.concatenate(ys)
        if ys.shape != self.prof_y.shape or np.any(ys != self.prof_y) \
                or np.any(np.concatenate(st) != self.prof_station):
            raise ValueError(f"{ref}: profile points differ from those the operator was built on")
        x, cf, _err = load_exp_cf(ref / "cf.exp.dat")
        m = (x > 0.0) & (x < self.cf_x_max)
        if x[m].shape != self.cf_x.shape or np.any(x[m] != self.cf_x):
            raise ValueError(f"{ref}: Cf points differ from those the operator was built on")
        return np.concatenate(u), np.concatenate(v), cf[m]

    def target(self, reference_dir=None) -> np.ndarray:
        """d = [u/U_ref (112), v/U_ref (112), Cf (13)] from the reference files."""
        u, v, cf = self._reference_arrays(reference_dir)
        return np.concatenate([u, v, cf])

    d = target

    # ---- model --------------------------------------------------------------
    def extract(self, case=None, time: Optional[str] = None) -> np.ndarray:
        """g = H(w) from a solved case sharing this mesh (a member clone)."""
        case = Path(case) if case is not None else Path(self.case)
        time = time or latest_time(case)
        U = read_field(case / time / "U", n_cells=self.n_cells).values
        if U.shape[0] != self.n_cells:
            raise ValueError(f"{case}/{time}/U: {U.shape[0]} rows, expected {self.n_cells}")
        u = apply_weights(U[:, 0], self.P_idx, self.P_w) / self.u_ref
        v = apply_weights(U[:, 1], self.P_idx, self.P_w) / self.u_ref
        tau = np.asarray(read_patch_field_value(case / time / "wallShearStress", self.wall_patch))
        if tau.shape[0] != self.n_faces:
            raise ValueError(f"{case}/{time}/wallShearStress: {tau.shape[0]} faces on "
                             f"{self.wall_patch}, expected {self.n_faces}")
        taux = self.tau_sign * tau[:, 0]
        cf = apply_weights(taux, self.Cf_idx, self.Cf_w) / (0.5 * self.u_ref ** 2)
        return np.concatenate([u, v, cf])

    def extract_from_field(self, U: np.ndarray, tau_x_fo: np.ndarray) -> np.ndarray:
        """Same as `extract` for arrays already in memory (U cells x 3, the raw
        function-object streamwise stress in patch face order)."""
        u = apply_weights(U[:, 0], self.P_idx, self.P_w) / self.u_ref
        v = apply_weights(U[:, 1], self.P_idx, self.P_w) / self.u_ref
        cf = apply_weights(self.tau_sign * tau_x_fo, self.Cf_idx, self.Cf_w) / (0.5 * self.u_ref ** 2)
        return np.concatenate([u, v, cf])

    # ---- persistence --------------------------------------------------------
    _ARRAYS = ("prof_station", "prof_y", "P_idx", "P_w", "cf_x", "Cf_idx", "Cf_w", "sigma")

    def to_dict(self) -> dict:
        out = {}
        for k, v in self.__dict__.items():
            out[k] = v.tolist() if isinstance(v, np.ndarray) else v
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "BFSObservationOperator":
        d = dict(d)
        for k in cls._ARRAYS:
            dtype = int if k in ("P_idx", "Cf_idx") else float
            d[k] = np.asarray(d[k], dtype=dtype)
        return cls(**d)


def build_bfs_observation(case_dir, restart_time: Optional[str] = None,
                          sigma_u_frac: float = 0.02, sigma_cf_frac: float = 0.15,
                          stations: Sequence[float] = STATIONS, cf_x_max: float = 21.0,
                          reference_dir=None, wall_patch: str = WALL_PATCH,
                          u_ref: Optional[float] = None
                          ) -> Tuple[np.ndarray, np.ndarray, BFSObservationOperator]:
    """Build (d, sigma, op) for the step.

    `reference_dir` defaults to `<case>/reference`. `u_ref` defaults to the
    centre-channel value of the solution at `restart_time`.
    """
    case_dir = Path(case_dir)
    restart_time = restart_time or latest_time(case_dir)
    reference_dir = Path(reference_dir) if reference_dir is not None else case_dir / "reference"
    C = read_cell_centres(case_dir)
    n_cells = C.shape[0]

    # sign convention, asserted before anything else (plan R9)
    tau_sign = wall_shear_sign(case_dir, restart_time, wall_patch)
    if tau_sign != -1.0:
        raise RuntimeError(
            f"{case_dir}/{restart_time}: the wallShearStress sign check returned "
            f"{tau_sign:+.0f}; -1 is required (function object opposite to the physical "
            "stress). Refusing to build the observation operator.")

    if u_ref is None:
        U0 = read_field(case_dir / restart_time / "U", n_cells=n_cells).values
        u_ref = bfs_inflow(C, U0, read_nu(case_dir))["U_ref_centre"]

    zones = {z["x"]: z for z in load_exp_profiles(reference_dir / "profiles.exp.dat")}
    columns = complete_columns(C)
    idx_l, w_l, y_l, st_l = [], [], [], []
    for s in stations:
        s = float(s)
        if s not in zones:
            raise ValueError(f"{reference_dir}: no profile zone at x/H = {s}")
        z = zones[s]
        idx, w, _cols = profile_interpolation_matrix(C, s, z["y"], columns)
        idx_l.append(idx); w_l.append(w); y_l.append(z["y"])
        st_l.append(np.full(z["y"].shape[0], s))

    xcf, cf, _err = load_exp_cf(reference_dir / "cf.exp.dat")
    m = (xcf > 0.0) & (xcf < cf_x_max)
    fc, _ = patch_face_geometry(case_dir, wall_patch)
    Cf_idx, Cf_w = wall_interpolation_matrix(fc[:, 0], xcf[m])

    n_prof = int(sum(a.shape[0] for a in y_l))
    sigma = np.concatenate([
        np.full(2 * n_prof, sigma_u_frac),
        np.full(int(m.sum()), sigma_cf_frac * float(np.max(np.abs(cf[m])))),
    ])
    op = BFSObservationOperator(
        case=str(case_dir), reference_dir=str(reference_dir), restart_time=str(restart_time),
        stations=[float(s) for s in stations], u_ref=float(u_ref), n_cells=int(n_cells),
        wall_patch=wall_patch, n_faces=int(fc.shape[0]), tau_sign=float(tau_sign),
        sigma_u_frac=float(sigma_u_frac), sigma_cf_frac=float(sigma_cf_frac),
        prof_station=np.concatenate(st_l), prof_y=np.concatenate(y_l),
        P_idx=np.vstack(idx_l), P_w=np.vstack(w_l),
        cf_x=xcf[m], Cf_idx=Cf_idx, Cf_w=Cf_w, sigma=sigma, cf_x_max=float(cf_x_max),
    )
    d = op.target()
    return d, sigma, op


def delaunay_check(op: BFSObservationOperator, C: np.ndarray, U: np.ndarray,
                   half_width: float = 1.0) -> Dict[str, object]:
    """Independent check of the column-bilinear operator: a scipy Delaunay
    linear interpolant of the same cell values, built per station on the cells
    within `half_width` H of it. Differences in units of U_ref."""
    from scipy.interpolate import LinearNDInterpolator
    col = np.concatenate([apply_weights(U[:, k], op.P_idx, op.P_w) for k in (0, 1)]) / op.u_ref
    dl = np.zeros(2 * op.n_prof)
    for s in op.stations:
        sel = np.abs(C[:, 0] - s) < half_width
        pts = op.prof_station == s
        tri = LinearNDInterpolator(C[sel, :2], U[sel, :2])
        vals = tri(np.column_stack([np.full(pts.sum(), s), op.prof_y[pts]]))
        dl[:op.n_prof][pts] = vals[:, 0] / op.u_ref
        dl[op.n_prof:][pts] = vals[:, 1] / op.u_ref
    diff = np.abs(col - dl)
    tol = 0.1 * op.sigma_u_frac
    worst = np.argsort(diff)[::-1][:5]
    bad = np.where(diff > tol)[0]

    def label(i):
        comp = "u" if i < op.n_prof else "v"
        j = i % op.n_prof
        return dict(component=comp, x=float(op.prof_station[j]), y=float(op.prof_y[j]),
                    diff=float(diff[i]))

    return dict(max_abs_diff=float(diff.max()), rms_diff=float(np.sqrt(np.mean(diff ** 2))),
                tolerance=tol, n_above_tolerance=int(bad.size),
                above_tolerance=[label(i) for i in bad], worst=[label(i) for i in worst],
                finite=bool(np.all(np.isfinite(dl))))


# --------------------------------------------------------------------------- #
# Correction window
# --------------------------------------------------------------------------- #

def window_mask(C: np.ndarray, window: Optional[Dict[str, float]] = None) -> np.ndarray:
    w = dict(DEFAULT_WINDOW, **(window or {}))
    x, y = C[:, 0], C[:, 1]
    return (x >= w["x_min"]) & (x <= w["x_max"]) & (y >= w["y_min"]) & (y <= w["y_max"])


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def taper_weights(C: np.ndarray, window: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Per-cell taper, 0 outside the window, smoothstep over `taper_width` H
    inside the upstream (x_min), downstream (x_max) and top (y_max) edges, and
    no taper at the wall (y_min)."""
    w = dict(DEFAULT_WINDOW, **(window or {}))
    x, y = C[:, 0], C[:, 1]
    tw = w["taper_width"]
    t = (_smoothstep((x - w["x_min"]) / tw) * _smoothstep((w["x_max"] - x) / tw)
         * _smoothstep((w["y_max"] - y) / tw))
    return np.where(window_mask(C, w), t, 0.0)


def build_window_basis(C: np.ndarray, window: Optional[Dict[str, float]] = None,
                       sigma: float = KL_SETTINGS["sigma"], ell_x: float = KL_SETTINGS["ell_x"],
                       ell_y: float = KL_SETTINGS["ell_y"], n_kl: int = KL_SETTINGS["n_kl_store"],
                       n_landmarks: int = KL_SETTINGS["n_landmarks"], seed: int = KL_SETTINGS["seed"]):
    """Plan section 4: non-periodic kernel on the window cells, tapered and
    embedded. Returns (embedded basis, untapered window basis)."""
    from fiml.kl import build_basis_full, embed_window_basis
    m = window_mask(C, window)
    widx = np.where(m)[0]
    base = build_basis_full(C[widx], sigma, ell_x, ell_y, n_kl, periodic_Lx=None,
                            n_landmarks=n_landmarks, seed=seed)
    taper = taper_weights(C, window)[widx]
    return embed_window_basis(base, widx, C.shape[0], taper), base


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def profile_error(g: np.ndarray, d: np.ndarray, op: BFSObservationOperator,
                  mask: Optional[np.ndarray] = None) -> float:
    """E_prof = sqrt( sum[(u - u_exp)^2 + (v - v_exp)^2] / sum[u_exp^2 + v_exp^2] )
    over the profile points (all 112, or those in `mask`)."""
    b = op.blocks()
    m = np.ones(op.n_prof, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    gu, gv = g[b["u"]][m], g[b["v"]][m]
    du, dv = d[b["u"]][m], d[b["v"]][m]
    return float(np.sqrt(np.sum((gu - du) ** 2 + (gv - dv) ** 2) / np.sum(du ** 2 + dv ** 2)))


def low_mask(op: BFSObservationOperator, y_max: float = LOW_Y) -> np.ndarray:
    return op.prof_y <= y_max


def strict_reversed_mask(d: np.ndarray, op: BFSObservationOperator) -> np.ndarray:
    """Points where the experiment has reversed flow (u_exp < 0)."""
    return d[op.blocks()["u"]] < 0.0


def cf_error(g: np.ndarray, d: np.ndarray, op: BFSObservationOperator) -> float:
    """E_Cf = sqrt(mean over the 13 points of (Cf - Cf_exp)^2) / max|Cf_exp|."""
    b = op.blocks()["cf"]
    r = g[b] - d[b]
    return float(np.sqrt(np.mean(r ** 2)) / np.max(np.abs(d[b])))


def bfs_reattachment(case, time: Optional[str] = None, patch: str = WALL_PATCH) -> Dict[str, object]:
    """Reattachment on the downstream wall from both indicators (the scorer's
    definition, non-periodic form), region count, experimental band."""
    case = Path(case)
    time = time or latest_time(case)
    xy, _ = patch_face_geometry(case, patch)
    own = boundary_face_owner_cells(case, patch)
    x = xy[:, 0]
    U = read_field(case / time / "U").values
    ux = U[own, 0]
    xr_u, cr_u = primary_reattachment(x, ux, 0.0)
    ivals_u, _ = reversed_intervals_open(x, ux, 0.0)
    out = dict(time=str(time), x_r_velocity=float(xr_u), crossings_velocity=cr_u,
               regions_velocity=[(float(a), float(b)) for a, b in ivals_u],
               n_regions=len(ivals_u))
    wss = case / time / "wallShearStress"
    if wss.exists():
        tau = np.asarray(read_patch_field_value(wss, patch))[:, 0]
        far = x > 30
        sgn = 1.0 if np.median(tau[far]) * np.median(ux[far]) > 0 else -1.0
        xr_t, cr_t = primary_reattachment(x, sgn * tau, 0.0)
        ivals_t, _ = reversed_intervals_open(x, sgn * tau, 0.0)
        agree = abs(xr_t - xr_u) / xr_u if np.isfinite(xr_u) else float("nan")
        out.update(x_r_wall_shear=float(xr_t), wall_shear_sign=sgn, crossings_wall_shear=cr_t,
                   regions_wall_shear=[(float(a), float(b)) for a, b in ivals_t],
                   n_regions_wall_shear=len(ivals_t),
                   indicator_relative_disagreement=float(agree),
                   indicators_agree_1pct=bool(agree <= 0.01))
        xr = float(xr_t)
    else:
        out.update(x_r_wall_shear=None, indicator_relative_disagreement=None,
                   indicators_agree_1pct=None)
        xr = float(xr_u)
    out.update(x_r=xr, error_vs_experiment=abs(xr - X_R_EXP),
               inside_experimental_band=bool(X_R_EXP - X_R_EXP_UNC <= xr <= X_R_EXP + X_R_EXP_UNC))
    return out


def distance_to_ceiling(U: np.ndarray, U_inv: np.ndarray, V: np.ndarray,
                        mask: Optional[np.ndarray] = None) -> float:
    """D_U = sqrt( sum V |U - U_inv|^2 / sum V |U_inv|^2 ) over `mask`."""
    m = np.ones(U.shape[0], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    num = np.sum(V[m] * np.sum((U[m] - U_inv[m]) ** 2, axis=1))
    den = np.sum(V[m] * np.sum(U_inv[m] ** 2, axis=1))
    return float(np.sqrt(num / den))


def noise_floor(d: np.ndarray, op: BFSObservationOperator, n_real: int = 20,
                seed: int = 20260913) -> Dict[str, float]:
    """Noise floor for the profile metrics: E_prof and E_prof,low of
    (d + N(0, sigma)) against d, over `n_real` realisations."""
    rng = np.random.default_rng(seed)
    lm = low_mask(op)
    e, el, ecf = [], [], []
    for _ in range(n_real):
        dn = d + rng.standard_normal(d.shape[0]) * op.sigma
        e.append(profile_error(dn, d, op))
        el.append(profile_error(dn, d, op, lm))
        ecf.append(cf_error(dn, d, op))
    return dict(E_prof_mean=float(np.mean(e)), E_prof_std=float(np.std(e)),
                E_prof_low_mean=float(np.mean(el)), E_prof_low_std=float(np.std(el)),
                E_cf_mean=float(np.mean(ecf)), n_realisations=int(n_real), seed=int(seed))


def cf_resolution(reference_dir, cf_x_max: float = 21.0) -> float:
    """RMS of the published Cf error bars over the observed points, divided by
    max|Cf_exp| there: the resolution below which an E_Cf headroom is not
    meaningful."""
    x, cf, err = load_exp_cf(Path(reference_dir) / "cf.exp.dat")
    m = (x > 0.0) & (x < cf_x_max)
    return float(np.sqrt(np.mean(err[m] ** 2)) / np.max(np.abs(cf[m])))


HEADROOM_RULES = {
    "E_prof": "headroom must exceed the observation-noise floor of E_prof",
    "E_prof_low": "headroom must exceed the observation-noise floor of E_prof,low",
    "x_r_error": "headroom must exceed 0.10 H (experimental uncertainty)",
    "E_cf": "headroom must exceed the RMS published Cf error bar over max|Cf_exp|",
}


def gain_with_headroom(e_base: float, e_ml: float, e_inv: float, resolution: float) -> Dict[str, object]:
    """Gain fraction (E_base - E_ml) / (E_base - E_inv), quoted only when the
    headroom E_base - E_inv exceeds `resolution`."""
    headroom = e_base - e_inv
    meaningful = bool(np.isfinite(headroom) and headroom > resolution)
    gain = (e_base - e_ml) / headroom if (meaningful and headroom != 0) else float("nan")
    return dict(headroom=float(headroom), resolution=float(resolution), meaningful=meaningful,
                gain=float(gain),
                label=("%.1f %%" % (100 * gain)) if meaningful
                else "not meaningful (headroom below resolution)")


# --------------------------------------------------------------------------- #
# Pre-flight and diagnostics
# --------------------------------------------------------------------------- #

def misfit_breakdown(d: np.ndarray, g: np.ndarray, op: BFSObservationOperator,
                     tau: float = 1.43) -> Dict[str, object]:
    """Misfit at beta = 1: total, per block, per station, split at y = 4 H, and
    the go/no-go decision. Every sub-total is reported with its entry count."""
    r = (d - g) / op.sigma
    N = r.shape[0]
    M0 = float(np.sum(r ** 2) / N)
    b = op.blocks()
    out = dict(n_obs=int(N), misfit=M0, r_norm=float(np.linalg.norm(r)),
               target_r_norm=float(tau * np.sqrt(N)), tau2=float(tau ** 2),
               headroom_factor=float(M0 / tau ** 2))
    blocks = {}
    for k, s in b.items():
        rk = r[s]
        blocks[k] = dict(n=int(rk.size), sum_r2=float(np.sum(rk ** 2)),
                         mean_r2=float(np.mean(rk ** 2)),
                         share_of_total=float(np.sum(rk ** 2) / np.sum(r ** 2)))
    out["blocks"] = blocks
    ru, rv = r[b["u"]], r[b["v"]]
    st = {}
    for s, m in op.station_masks().items():
        rr = np.concatenate([ru[m], rv[m]])
        st["x/H=%g" % s] = dict(n=int(rr.size), sum_r2=float(np.sum(rr ** 2)),
                                mean_r2=float(np.mean(rr ** 2)),
                                u_mean_r2=float(np.mean(ru[m] ** 2)),
                                v_mean_r2=float(np.mean(rv[m] ** 2)))
    out["stations"] = st
    split = {}
    for name, m in (("y<=4", op.prof_y <= SPLIT_Y), ("y>4", op.prof_y > SPLIT_Y)):
        rr = np.concatenate([ru[m], rv[m]])
        split[name] = dict(n=int(rr.size), sum_r2=float(np.sum(rr ** 2)),
                           mean_r2=float(np.mean(rr ** 2)) if rr.size else float("nan"))
    out["velocity_split_y"] = split
    if M0 <= tau ** 2:
        rule = "not run: baseline within the observation noise (M_0 <= tau^2)"
    elif M0 < 1.5 * tau ** 2:
        rule = "run, headroom under 1.5x reported beside the result"
    else:
        rule = "run"
    out["rule_2_4"] = rule
    out["run_inversion"] = bool(M0 > tau ** 2)
    return out


def inflow_and_wall_diagnostics(case, time: str, op: BFSObservationOperator,
                                reference_dir=None) -> Dict[str, object]:
    """Plan 2.5: the x/H = -4 profile against the experiment, theta and Re_theta
    at x = -4, the three upstream Cf residuals, the four recovery Cf residuals
    beyond 21 H. None of these enters the observation vector."""
    case = Path(case)
    ref = Path(reference_dir) if reference_dir is not None else Path(op.reference_dir)
    C = read_cell_centres(case)
    U = read_field(case / time / "U", n_cells=C.shape[0]).values
    nu = read_nu(case)
    inf = bfs_inflow(C, U, nu)
    zones = {z["x"]: z for z in load_exp_profiles(ref / "profiles.exp.dat")}
    out = dict(inflow_scorer=inf, Re_H=float(inf["U_ref_centre"] / nu),
               u_ref_fixed=op.u_ref)
    if -4.0 in zones:
        z = zones[-4.0]
        cols = complete_columns(C, min_cells=60, y_lo=1.01)
        idx, w, xb = profile_interpolation_matrix(C, -4.0, z["y"], cols)
        u = apply_weights(U[:, 0], idx, w) / op.u_ref
        out["profile_x_minus4"] = dict(n=int(z["y"].size), columns=list(xb),
                                       rms_u=float(np.sqrt(np.mean((u - z["u"]) ** 2))),
                                       max_abs_u=float(np.max(np.abs(u - z["u"]))))
    x, cf, err = load_exp_cf(ref / "cf.exp.dat")
    q = 0.5 * op.u_ref ** 2

    def cf_residuals(patch, sel):
        if not np.any(sel):
            return []
        xy, _ = patch_face_geometry(case, patch)
        tau = np.asarray(read_patch_field_value(case / time / "wallShearStress", patch))[:, 0]
        i, ww = wall_interpolation_matrix(xy[:, 0], x[sel])
        model = apply_weights(op.tau_sign * tau, i, ww) / q
        return [dict(x=float(a), cf_model=float(m_), cf_exp=float(e), residual=float(m_ - e),
                     error_bar=float(eb)) for a, m_, e, eb in zip(x[sel], model, cf[sel], err[sel])]

    out["upstream_cf"] = cf_residuals(UPSTREAM_PATCH, x < 0.0)
    out["recovery_cf"] = cf_residuals(op.wall_patch, x >= op.cf_x_max)
    return out


def preflight(case, time: str, op: BFSObservationOperator, d: np.ndarray,
              tau: float = 1.43, reference_dir=None) -> Dict[str, object]:
    """The pre-flight diagnostics at beta = 1, from fields on disk."""
    g = op.extract(case, time)
    out = misfit_breakdown(d, g, op, tau)
    lm = low_mask(op)
    out["metrics_beta1"] = dict(
        E_prof=profile_error(g, d, op), E_prof_low=profile_error(g, d, op, lm),
        n_low_points=int(lm.sum()),
        E_prof_strict_reversed=profile_error(g, d, op, strict_reversed_mask(d, op)),
        n_strict_reversed_points=int(strict_reversed_mask(d, op).sum()),
        E_cf=cf_error(g, d, op))
    out["reattachment"] = bfs_reattachment(case, time, op.wall_patch)
    out["noise_floor"] = noise_floor(d, op)
    out["cf_resolution"] = cf_resolution(reference_dir or op.reference_dir, op.cf_x_max)
    out["diagnostics"] = inflow_and_wall_diagnostics(case, time, op, reference_dir)
    out["sigma"] = dict(u=float(op.sigma[0]), v=float(op.sigma[op.n_prof]),
                        cf=float(op.sigma[-1]))
    out["u_ref"] = op.u_ref
    return out
