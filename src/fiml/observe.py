"""
fiml.observe -- the observation operator H.

Builds the data vector d and its diagonal noise covariance Gamma from a case
plus its reference field, and provides a matching `extract(case, time)` that
turns a *solved* case into the predicted observation vector g = H(w), using
exactly the same cell selection and component ordering. Both d and g are
produced by methods of the same `ObservationOperator` instance (the same
`cell_idx` array built once in `build()`), so the two vectors cannot drift
apart from each other.

Variants:
    full        : U_x and U_y at every cell.                N_obs ~ 2 * N_c.
    profiles10  : U_x, U_y at the ten standard stations
                  x/h = 0.05, 0.5, 1, 2, 3, 4, 5, 6, 7, 8.
    profiles3   : x/h = 1, 3, 6 only.

sigma_obs defaults to `sigma_obs_frac` (0.05) times the crest bulk velocity,
obtained from `fiml.metrics.bulk_velocity_at_crest` (the measured crest
velocity, not the nominal Ubar driving the fvOption).

The DNS/LES field-name mapping (`UDNS`, ...) is read from `case.json`'s
`field_name_map` (see `fiml.config.CaseConfig`) with a fallback default, so
it lives in configuration rather than being hardcoded in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from fiml.io import read_field, read_cell_centres, latest_time
from fiml.config import load_case_json
from fiml.metrics import bulk_velocity_at_crest

STATIONS_10 = [0.05, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
STATIONS_3 = [1.0, 3.0, 6.0]

_DEFAULT_FIELD_MAP = {"U": "UDNS", "Tau": "TauDNS"}


def _select_station_cells(centres: np.ndarray, x_target: float, x_tol: float = 1e-6) -> np.ndarray:
    """Indices of every cell whose centre sits at the streamwise grid column
    nearest to x = x_target. These hill meshes are a 2D grid extruded one
    cell in z, with a fixed set of distinct x-columns, so "within half a
    cell width of the station line" is exactly "belongs to the nearest
    column"; snapping to the actual column avoids interpolation and keeps
    the observation operator exact (identity) rather than approximate."""
    x = centres[:, 0]
    ux = np.unique(np.round(x, 8))
    nearest = ux[np.argmin(np.abs(ux - x_target))]
    idx = np.where(np.abs(x - nearest) < x_tol)[0]
    return idx


def _station_column_indices(centres: np.ndarray, stations: Sequence[float], h: float) -> np.ndarray:
    """Concatenated cell indices for a list of x/h stations, each column
    internally sorted by ascending y, in the given station order."""
    idx_list = []
    for xh in stations:
        idx = _select_station_cells(centres, xh * h)
        idx = idx[np.argsort(centres[idx, 1])]
        idx_list.append(idx)
    return np.concatenate(idx_list)


def _structured_rows(centres: np.ndarray, Lx: float):
    """(nx, ny) for a structured mesh stored with the streamwise index fastest.

    The hill meshes are body fitted, so a vertical grid line is not a set of cells
    sharing one x: `centres` holds 14692 distinct x values for 14751 cells. The
    layout is still structured, so the cells split into ny rows of nx cells, each
    row monotone in x and spanning the domain. The smallest such nx is the true
    one; any smaller divisor reshapes monotonically too but its rows cover only a
    fraction of the domain, which the span test rejects. The span is measured
    against the mesh's own streamwise extent as well as Lx, because the gentler
    hills are shorter than the nominal domain length.
    """
    n = centres.shape[0]
    x = centres[:, 0]
    for nx in range(2, n):
        if n % nx:
            continue
        X = x.reshape(n // nx, nx)
        d = np.diff(X, axis=1)
        if not (np.all(d < 0) or np.all(d > 0)):
            continue
        span = float(np.min(X.max(axis=1) - X.min(axis=1)))
        if span < 0.9 * min(Lx, float(x.max() - x.min())):
            continue
        return nx, n // nx
    raise ValueError("could not identify the structured row layout of this mesh")


def station_profile_indices(centres: np.ndarray, stations: Sequence[float], h: float,
                            Lx: float, return_deviation: bool = False):
    """Cell indices of a velocity profile at each x/h station, one cell per mesh row.

    For every structured row the cell whose centre is nearest the station line is
    taken, so the operator stays an identity on cell values (no interpolation) and
    every station carries the full wall-to-wall profile. On a body-fitted mesh the
    selected centres sit up to half a local cell width from the station line; the
    largest such deviation is returned when `return_deviation` is set, and the
    inversion driver records it.
    """
    nx, ny = _structured_rows(centres, Lx)
    x_lo, x_hi = float(centres[:, 0].min()), float(centres[:, 0].max())
    outside = [float(xh) for xh in stations if not (x_lo <= xh * h <= x_hi)]
    if outside:
        raise ValueError(
            "stations %s are outside this mesh (x/h from %.3f to %.3f). The nearest-cell rule "
            "would return the boundary cells instead of a profile." % (outside, x_lo / h, x_hi / h))
    X = centres[:, 0].reshape(ny, nx)
    base = np.arange(ny) * nx
    idx_list, dev = [], 0.0
    for xh in stations:
        xs = xh * h
        j = np.argmin(np.abs(X - xs), axis=1)
        idx = base + j
        idx = idx[np.argsort(centres[idx, 1])]
        dev = max(dev, float(np.abs(centres[idx, 0] - xs).max()))
        idx_list.append(idx)
    out = np.concatenate(idx_list)
    return (out, dev) if return_deviation else out


@dataclass
class ObservationOperator:
    """H, bound to one case's mesh topology. `cell_idx` is the ordered list
    of cell indices contributing observations; the returned vector is
    [U_x at cell_idx..., U_y at cell_idx...] (block layout: all streamwise
    components first, then all wall-normal components), for both `d` and
    every `extract()` call."""

    variant: str
    case: str
    cell_idx: np.ndarray
    sigma_obs: float
    field_map: Dict[str, str] = field(default_factory=lambda: dict(_DEFAULT_FIELD_MAP))
    stations: Optional[List[float]] = None
    h: float = 1.0
    Lx: float = 9.0
    reference_time: Optional[str] = None

    @property
    def n_obs(self) -> int:
        return 2 * self.cell_idx.shape[0]

    def _stack(self, values2: np.ndarray) -> np.ndarray:
        """values2: (M, >=2) velocity-like array at the selected cells ->
        (2M,) = [U_x block, U_y block]."""
        return np.concatenate([values2[:, 0], values2[:, 1]])

    def target(self, reference_dir=None) -> np.ndarray:
        """The observation vector d, built from the reference field
        (default `<case>/reference/<field_map['U']>`)."""
        case = Path(self.case)
        reference_dir = Path(reference_dir) if reference_dir is not None else case / "reference"
        ref_path = reference_dir / self.field_map.get("U", "UDNS")
        n_cells_case = read_cell_centres(case).shape[0]
        field_obj = read_field(ref_path, n_cells=n_cells_case)
        values = field_obj.values
        if values.shape[0] != n_cells_case:
            raise ValueError(
                f"{ref_path}: {values.shape[0]} rows, expected {n_cells_case} "
                f"(reference field must be on the same mesh, cell index for cell index)"
            )
        return self._stack(values[self.cell_idx])

    # alias: the data vector is called "d" in the inversion notation
    d = target

    def extract(self, case=None, time: Optional[str] = None) -> np.ndarray:
        """The predicted observation vector g = H(w) from a *solved* case
        (typically an EKI ensemble member, sharing the same mesh topology
        as the case this operator was built from -- e.g. a clone of the
        same template). Uses exactly `self.cell_idx` and the same stacking
        order as `target()`, so d and g can never drift apart."""
        case = Path(case) if case is not None else Path(self.case)
        time = time or latest_time(case)
        n_cells_case = read_cell_centres(case).shape[0]
        u = read_field(case / time / "U", n_cells=n_cells_case).values
        if u.shape[0] != n_cells_case:
            raise ValueError(f"{case}/{time}/U: {u.shape[0]} rows, expected {n_cells_case}")
        return self._stack(u[self.cell_idx])

    def to_dict(self) -> dict:
        return {
            "variant": self.variant,
            "case": str(self.case),
            "cell_idx": self.cell_idx.tolist(),
            "sigma_obs": self.sigma_obs,
            "field_map": self.field_map,
            "stations": self.stations,
            "h": self.h,
            "Lx": self.Lx,
            "reference_time": self.reference_time,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ObservationOperator":
        d = dict(d)
        d["cell_idx"] = np.asarray(d["cell_idx"], dtype=int)
        return cls(**d)


def build(
    case,
    variant: str = "full",
    reference_dir=None,
    field_map: Optional[Dict[str, str]] = None,
    sigma_obs_frac: float = 0.05,
    sigma_obs: Optional[float] = None,
    time: Optional[str] = None,
    stations: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, ObservationOperator]:
    """Build (d, sigma, meta) for `case`.

    `sigma` is returned as a per-entry array (all equal, since Gamma is
    isotropic) so the caller (fiml.eki) never has to special-case a
    scalar. `meta` is the bound `ObservationOperator`: call
    `meta.extract(solved_case, time)` to get a same-ordering g.
    """
    case = Path(case)
    cfg = load_case_json(case)
    centres = read_cell_centres(case)
    fmap = dict(_DEFAULT_FIELD_MAP)
    fmap.update(cfg.field_name_map or {})
    if field_map:
        fmap.update(field_map)

    if variant == "full":
        cell_idx = np.arange(centres.shape[0])
        use_stations = None
    elif variant == "profiles10":
        use_stations = list(stations) if stations is not None else list(STATIONS_10)
        cell_idx = _station_column_indices(centres, use_stations, cfg.h)
    elif variant == "profiles3":
        use_stations = list(stations) if stations is not None else list(STATIONS_3)
        cell_idx = _station_column_indices(centres, use_stations, cfg.h)
    else:
        raise ValueError(f"unknown observation variant {variant!r}")

    ref_time = time or latest_time(case)
    if sigma_obs is None:
        u_crest = bulk_velocity_at_crest(case, time=ref_time)
        sigma_obs_val = sigma_obs_frac * u_crest
    else:
        sigma_obs_val = float(sigma_obs)

    op = ObservationOperator(
        variant=variant,
        case=str(case),
        cell_idx=cell_idx,
        sigma_obs=sigma_obs_val,
        field_map=fmap,
        stations=use_stations,
        h=cfg.h,
        Lx=cfg.Lx,
        reference_time=ref_time,
    )
    d = op.target(reference_dir)
    sigma = np.full(op.n_obs, sigma_obs_val)
    return d, sigma, op
