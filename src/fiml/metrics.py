"""
fiml.metrics -- the quantitative comparisons used throughout the project:
volume-weighted field errors, separation/reattachment from the wall-shear
sign change, the recirculation bubble area, Cf/Cp profiles, the actual
crest Reynolds number of the reference data, and the EKI gain fraction.

Geometry. The lower wall and its periodicity come from `case.json`
(`lower_wall_patch`, default "bottomWall"; `periodic_x`, default true), so the
same functions serve the periodic hills and the backward-facing step. A case
directory without a case.json is treated as a periodic hill, which is what
every one of these functions assumed before. The non-periodic reattachment
code (`wall_crossings`, `reversed_intervals_open`, `primary_reattachment`) and
the step's inflow diagnostics (`bfs_inflow`) were moved here from
scripts/score_verification.py, which imports them back, so the verification
scorer and every step metric run one code path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from fiml.config import load_case_json, load_case_json_or_default
from fiml.io import (
    read_field, read_cell_volumes, read_cell_centres, patch_face_geometry,
    boundary_face_owner_cells, read_patch_field_value, latest_time,
)
from fiml.features import ensure_gradients


def _resolve_time(case, time: Optional[str]) -> str:
    return time or latest_time(case)


def _wall_setup(case) -> Tuple[str, bool]:
    """(lower wall patch name, periodic in x) for `case`, from case.json, with
    the periodic-hill defaults ("bottomWall", True) when there is none."""
    cfg = load_case_json_or_default(case)
    return cfg.lower_wall_patch, bool(cfg.periodic_x)


# --------------------------------------------------------------------------- #
# Volume-weighted field errors
# --------------------------------------------------------------------------- #

def E_U(case, reference=None, time: Optional[str] = None) -> float:
    """Cell-volume-weighted normalized RMS error of the mean velocity field
    against a DNS/LES reference:

        E_U = sqrt( sum_i V_i |U_i - U_ref_i|^2  /  sum_i V_i |U_ref_i|^2 )

    `reference` defaults to `<case>/reference/UDNS`.
    """
    case = Path(case)
    time = _resolve_time(case, time)
    reference = Path(reference) if reference is not None else case / "reference" / "UDNS"

    V = read_cell_volumes(case)
    n_cells = V.shape[0]
    U = read_field(case / time / "U", n_cells=n_cells).values
    Uref = read_field(reference, n_cells=n_cells).values

    diff2 = np.sum((U - Uref) ** 2, axis=1)
    ref2 = np.sum(Uref ** 2, axis=1)
    return float(np.sqrt(np.sum(V * diff2) / np.sum(V * ref2)))


def E_uv(case, reference=None, time: Optional[str] = None) -> float:
    """Cell-volume-weighted normalized RMS error of the Reynolds shear
    stress: the RANS Boussinesq estimate -nut*(dU/dy + dV/dx) against the
    `xy` component of the reference symmetric Reynolds-stress tensor
    (`<case>/reference/TauDNS` by default, storage order xx,xy,xz,yy,yz,zz).
    """
    case = Path(case)
    time = _resolve_time(case, time)
    reference = Path(reference) if reference is not None else case / "reference" / "TauDNS"

    V = read_cell_volumes(case)
    n_cells = V.shape[0]
    nut = read_field(case / time / "nut", n_cells=n_cells).values
    grad_paths = ensure_gradients(case, time)
    gradU = read_field(grad_paths["U"], n_cells=n_cells).values.reshape(n_cells, 3, 3)
    # OpenFOAM's fvc::grad(U) is gradU[n, i, j] = dU_j/dx_i, so dV/dx = gradU[:,0,1]
    # and dU/dy = gradU[:,1,0]. Only their sum enters here and the sum is the same
    # either way round, so this line is unchanged by the convention.
    uv_rans = -nut * (gradU[:, 0, 1] + gradU[:, 1, 0])

    tau_ref = read_field(reference, n_cells=n_cells).values
    uv_ref = tau_ref[:, 1]  # xy component, symmTensor order xx,xy,xz,yy,yz,zz

    diff2 = (uv_rans - uv_ref) ** 2
    ref2 = uv_ref ** 2
    return float(np.sqrt(np.sum(V * diff2) / np.sum(V * ref2)))


# --------------------------------------------------------------------------- #
# Sign-change utilities (wall shear stress zero crossings)
# --------------------------------------------------------------------------- #

def find_sign_changes(x: np.ndarray, f: np.ndarray):
    """Every sign change of `f` along ascending `x`, linearly interpolated.

    Returns a list of (index, x_crossing, direction) tuples, `index` being
    the position of the sample just before the crossing, `direction` one of
    "down" (positive to negative) or "up" (negative to positive).
    """
    x = np.asarray(x, dtype=float)
    f = np.asarray(f, dtype=float)
    crossings = []
    for i in range(len(x) - 1):
        f0, f1 = f[i], f[i + 1]
        if f0 == 0.0:
            crossings.append((i, x[i], "down" if f1 < 0 else "up"))
            continue
        if f0 * f1 < 0:
            t = f0 / (f0 - f1)
            xc = x[i] + t * (x[i + 1] - x[i])
            crossings.append((i, xc, "down" if f0 > 0 else "up"))
    return crossings


def _bottom_wall_tau_x(case, time: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Lower wall x positions and streamwise wall shear stress, sorted by x.

    The lower wall is `case.json`'s `lower_wall_patch` ("bottomWall" on the
    hills, "downstreamWall" on the step).

    SIGN CONVENTION. OpenFOAM's `wallShearStress` function object writes a vector
    whose streamwise component is the NEGATIVE of the shear stress felt by the
    fluid at the wall. Verified on PH-a10 at time 6000 over all 99 lower wall
    faces: the sign of the raw function object value agrees with the sign of the
    streamwise velocity in the wall adjacent cell in exactly 0 percent of faces,
    that is, it is perfectly anti-correlated. Left unnegated, every separation
    point is reported as a reattachment point and vice versa.

    The near-wall velocity is unambiguous, so it is the arbiter. With the
    negation applied, this case gives separation at x/h = 0.2514 and
    reattachment at x/h = 7.7476, and the reference field on the same mesh gives
    0.2087 and 4.6843, the latter matching the published value of about 4.7.

    `check_wall_shear_sign` below re-verifies this on any case and is called by
    the test suite, so a future OpenFOAM version that changes the convention will
    be caught rather than silently inverting every reattachment length.
    """
    time = _resolve_time(case, time)
    patch, _ = _wall_setup(case)
    centres, _ = patch_face_geometry(case, patch)
    tau = read_patch_field_value(Path(case) / time / "wallShearStress", patch)
    order = np.argsort(centres[:, 0])
    return centres[order, 0], -tau[order, 0]


def near_wall_ux(case, patch: Optional[str] = None, time: Optional[str] = None):
    """Streamwise velocity in the cell adjacent to each face of `patch`, sorted
    by x. This is the sign-convention-free way to locate separated flow and is
    used to validate the wall shear stress convention. `patch` defaults to the
    case's lower wall (case.json `lower_wall_patch`, "bottomWall" if absent)."""
    time = _resolve_time(case, time)
    if patch is None:
        patch, _ = _wall_setup(case)
    centres, _ = patch_face_geometry(case, patch)
    cells = boundary_face_owner_cells(case, patch)
    U = read_field(Path(case) / time / "U").values
    order = np.argsort(centres[:, 0])
    return centres[order, 0], U[cells[order], 0]


def check_wall_shear_sign(case, time: Optional[str] = None, tol: float = 0.98) -> float:
    """Fraction of lower wall faces where the sign of the (already negated) wall
    shear stress agrees with the sign of the near-wall streamwise velocity.

    Returns that fraction. A value near 1 confirms the convention in
    `_bottom_wall_tau_x`. A value near 0 means OpenFOAM changed the convention
    and the negation must be removed. Values in between mean the solution is not
    converged, since the two indicators only disagree where the wall shear is
    close to zero.
    """
    patch, _ = _wall_setup(case)
    x1, taux = _bottom_wall_tau_x(case, time)
    x2, ux = near_wall_ux(case, patch, time)
    if not np.allclose(x1, x2):
        raise ValueError(f"{case}: wall face ordering mismatch between tau and U")
    agree = float(np.mean(np.sign(taux) == np.sign(ux)))
    return agree


def _periodic_wall_crossings(case, time: Optional[str]):
    """Sign changes of the lower-wall tau_wall_x, made periodicity-aware: the
    mesh's `bottomWall` face list runs from just inside x=0 to just inside
    x=Lx (it never quite reaches either end, and does not wrap on its own),
    but the flow itself is periodic through the `inlet`/`outlet` cyclic
    pair. A recirculation bubble straddling that x=0/Lx seam is real (it is
    exactly what this baseline shows) and
    must not be reported as "no crossing found" just because the raw face
    list happens to start and end mid-bubble.

    Implementation: tile the (x, tau_x) samples once more at x + Lx and run
    find_sign_changes over the doubled array, so any crossing that would
    fall past the end of the raw list reappears, shifted by +Lx, before the
    doubled array itself ends. A non-periodic lower wall (case.json
    `periodic_x` false, the step) is not tiled.
    """
    cfg = load_case_json(case)
    x, taux = _bottom_wall_tau_x(case, time)
    if not cfg.periodic_x:
        return x, cfg, find_sign_changes(x, taux)
    Lx = cfg.Lx
    x_ext = np.concatenate([x, x + Lx])
    f_ext = np.concatenate([taux, taux])
    crossings = find_sign_changes(x_ext, f_ext)
    return x, cfg, crossings


def separation_point(case, time: Optional[str] = None, h: Optional[float] = None) -> float:
    """x/h of the first positive-to-negative crossing of the lower-wall
    streamwise wall-shear-stress component, scanning in increasing x
    (periodicity-aware, see `_periodic_wall_crossings`)."""
    x, cfg, crossings = _periodic_wall_crossings(case, time)
    h = h if h is not None else cfg.h
    downs = [c for c in crossings if c[2] == "down" and c[1] >= x[0]]
    if not downs:
        raise ValueError(f"{case}: no separation (positive-to-negative Cf crossing) found")
    return downs[0][1] / h


def reattachment_length(case, time: Optional[str] = None, h: Optional[float] = None) -> float:
    """x/h of the first negative-to-positive wall-shear crossing that
    occurs AFTER the first positive-to-negative (separation) crossing,
    periodicity-aware. Reported on the same continuous x coordinate as
    `separation_point` (i.e. NOT reduced modulo Lx), so that a bubble which
    straddles the periodic seam still gives reattachment_length >
    separation_point and their difference is the true bubble length."""
    x, cfg, crossings = _periodic_wall_crossings(case, time)
    h = h if h is not None else cfg.h
    downs = [c for c in crossings if c[2] == "down" and c[1] >= x[0]]
    if not downs:
        raise ValueError(f"{case}: no separation found, cannot define reattachment")
    sep_x = downs[0][1]
    ups_after = [c for c in crossings if c[2] == "up" and c[1] > sep_x]
    if not ups_after:
        raise ValueError(f"{case}: no reattachment (negative-to-positive crossing) after separation")
    return ups_after[0][1] / h


# --------------------------------------------------------------------------- #
# Bubble area, Cf/Cp, crest velocity
# --------------------------------------------------------------------------- #

def _mesh_span_z(case) -> float:
    from fiml.io import _read_points
    pts = _read_points(case)
    return float(pts[:, 2].max() - pts[:, 2].min())


def bubble_area(case, time: Optional[str] = None, h: Optional[float] = None) -> float:
    """Recirculation bubble area (U_x < 0), in h^2: sum of cell volumes with
    U_x < 0, divided by the spanwise (z) thickness of the (2D-extruded) mesh."""
    case = Path(case)
    time = _resolve_time(case, time)
    h = h if h is not None else load_case_json(case).h
    V = read_cell_volumes(case)
    n_cells = V.shape[0]
    U = read_field(case / time / "U", n_cells=n_cells).values
    dz = _mesh_span_z(case)
    area = V[U[:, 0] < 0].sum() / dz
    return float(area / h ** 2)


def bulk_velocity_at_crest(case, field: str = "U", time: Optional[str] = None) -> float:
    """Area-weighted average streamwise velocity across the vertical line
    at x = 0 (the `inlet` cyclic patch, which sits exactly at the hill
    crest for this mesh family), using the owner-cell value of `field` at
    each inlet face weighted by that face's area (inlet/outlet are cyclic,
    so they carry no stored boundary value of their own; the adjacent
    interior cells are the best available proxy for the crest cross
    section, and are what "the open height above the crest" resolves to
    on this mesh)."""
    case = Path(case)
    time = _resolve_time(case, time)
    n_cells = read_cell_centres(case).shape[0]
    values = read_field(case / time / field, n_cells=n_cells).values
    _, areas = patch_face_geometry(case, "inlet")
    owner = boundary_face_owner_cells(case, "inlet")
    mags = np.linalg.norm(areas, axis=1)
    ux = values[owner, 0] if values.ndim == 2 else values[owner]
    return float(np.sum(ux * mags) / np.sum(mags))


def bfs_inflow(C: np.ndarray, U: np.ndarray, nu: float, x_station: float = -4.0,
               y_ref: float = 5.0) -> Dict[str, float]:
    """Backward-facing-step reference velocity and incoming boundary layer
    (TMR definition), moved verbatim from scripts/score_verification.py.

    U_ref is the streamwise velocity interpolated at y = 5 H in the complete
    cell column nearest x = -4 H; the lower-wall boundary layer between y = 1
    and 5 H gives the edge velocity, the momentum thickness and Re_theta.
    """
    col = np.abs(C[:, 0] - (x_station))
    xcol = C[np.argmin(col), 0]
    sel = np.abs(C[:, 0] - xcol) < 1e-9
    yc = C[sel, 1]
    uc = U[sel, 0]
    o = np.argsort(yc)
    yc, uc = yc[o], uc[o]
    uref = float(np.interp(y_ref, yc, uc))
    lower = (yc >= 1.0) & (yc <= 5.0)
    ue = float(uc[lower].max())
    r = uc[lower] / ue
    theta = float(np.trapezoid(r * (1.0 - r), yc[lower]))
    re_theta = ue * theta / nu
    return dict(x_station=float(xcol), U_ref_centre=uref, u_edge=ue, theta=theta,
                Re_theta=re_theta)


def reference_velocity(case, time: Optional[str] = None, use_fixed: bool = False) -> float:
    """The velocity scale a case's nondimensional quantities are built on.

    Periodic hills: the crest bulk velocity, `bulk_velocity_at_crest`.
    Backward-facing step: the TMR centre-channel velocity at x = -4 H,
    `bfs_inflow`; with `use_fixed` the value fixed once from the baseline and
    stored in case.json (`u_ref`) is returned instead, which is what every
    observation and metric uses (plan R8).
    """
    cfg = load_case_json_or_default(case)
    if not cfg.is_bfs:
        return bulk_velocity_at_crest(case, time=time)
    if use_fixed and cfg.u_ref is not None:
        return float(cfg.u_ref)
    case = Path(case)
    time = _resolve_time(case, time)
    C = read_cell_centres(case)
    U = read_field(case / time / "U", n_cells=C.shape[0]).values
    return bfs_inflow(C, U, cfg.nu)["U_ref_centre"]


def crest_reynolds_number(case, time: Optional[str] = None) -> float:
    """Re = U_crest * h / nu, from the ACTUAL reference/baseline field at
    the crest cross section (not the nominal Ubar used to drive the
    meanVelocityForce fvOption)."""
    cfg = load_case_json(case)
    u_crest = bulk_velocity_at_crest(case, time=time)
    return u_crest * cfg.h / cfg.nu


def cf_profile(case, time: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(x, Cf) along the lower wall, sorted by x, Cf = tau_wall_x / (0.5*U^2),
    U the case's reference velocity (crest bulk velocity on the hills, the
    fixed centre-channel U_ref on the step)."""
    time = _resolve_time(case, time)
    u_crest = reference_velocity(case, time=time, use_fixed=True)
    x, taux = _bottom_wall_tau_x(case, time)
    q = 0.5 * u_crest ** 2
    return x, taux / q


def cp_profile(case, time: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(x, Cp) along the lower wall, sorted by x, Cp = p_wall / (0.5*U^2).
    p_wall is the owner-cell pressure (the wall's `p` boundary condition
    is zeroGradient, so the wall value equals the adjacent-cell value)."""
    case = Path(case)
    time = _resolve_time(case, time)
    u_crest = reference_velocity(case, time=time, use_fixed=True)
    patch, _ = _wall_setup(case)
    n_cells = read_cell_centres(case).shape[0]
    p = read_field(case / time / "p", n_cells=n_cells).values
    centres, _ = patch_face_geometry(case, patch)
    owner = boundary_face_owner_cells(case, patch)
    order = np.argsort(centres[:, 0])
    q = 0.5 * u_crest ** 2
    return centres[order, 0], p[owner][order] / q


# --------------------------------------------------------------------------- #
# EKI gain fraction
# --------------------------------------------------------------------------- #

REATT_GAIN_MIN_HEADROOM = 0.5
"""Smallest reattachment headroom, in hill heights, for which a reattachment
gain fraction is quoted anywhere in the project.

The gain fraction divides by the headroom E_base - E_inv. When the inversion
itself barely moved the reattachment point, that denominator is a small
difference of two large numbers, so the ratio swings wildly on a change that is
physically negligible and, when the headroom is negative, it even changes sign.
Below this threshold the number carries no information about the closure and is
withheld rather than printed. This is the single copy of the rule: every table
tool imports it from here so a figure built from one table cannot disagree with
a figure built from another."""

REATT_GAIN_WITHHELD = ("not quotable (reattachment headroom below %.1f h)"
                       % REATT_GAIN_MIN_HEADROOM)


def reatt_gain_quotable(headroom) -> bool:
    """True when a reattachment gain fraction built on this headroom (in hill
    heights, E_base - E_inv, signed) may be printed. See
    `REATT_GAIN_MIN_HEADROOM`."""
    if headroom is None:
        return False
    h = float(headroom)
    return bool(np.isfinite(h) and h >= REATT_GAIN_MIN_HEADROOM)


def gain_fraction(E_base: float, E_ml: float, E_inv: float) -> float:
    """Fraction of the achievable error reduction (baseline -> inversion
    "oracle") that the ML-corrected model actually recovers:

        gain_fraction = (E_base - E_ml) / (E_base - E_inv)

    1.0 means the ML model matches the inversion; 0.0 means it does no
    better than the baseline; negative means it is worse than baseline."""
    denom = E_base - E_inv
    if denom == 0.0:
        return float("nan")
    return (E_base - E_ml) / denom


# ---------------------------------------------------------------------------
# Non-periodic walls (the step): moved from scripts/score_verification.py
# ---------------------------------------------------------------------------

def wall_crossings(x, f, xmin=-np.inf):
    """Sign changes of `f` along `x` (sorted here), strictly downstream of
    `xmin`, as (x_crossing, "neg->pos" | "pos->neg"). Moved unchanged from
    scripts/score_verification.py (`crossings`), which imports it back."""
    o = np.argsort(x)
    x, f = x[o], f[o]
    m = x > xmin
    x, f = x[m], f[m]
    out = []
    for k in range(len(x) - 1):
        if f[k] == 0.0 or f[k + 1] == f[k]:
            continue
        if np.sign(f[k]) != np.sign(f[k + 1]):
            xc = x[k] - f[k] * (x[k + 1] - x[k]) / (f[k + 1] - f[k])
            out.append((float(xc), "neg->pos" if f[k] < 0 else "pos->neg"))
    return out


def reversed_intervals_open(x, f, xmin=0.0):
    """Closed reversed-flow (negative) intervals of `f` downstream of `xmin` on
    a non-periodic wall, in streamwise order, plus the crossings they were
    built from. A region already reversed at the first sample starts at
    `xmin`; a region still reversed at the last sample has no end and is not
    returned, exactly as in the verification scorer."""
    cr = wall_crossings(x, f, xmin)
    o = np.argsort(x)
    xs, fs = x[o], f[o]
    starts = [xmin] if fs[xs > xmin][0] < 0 else []
    ivals = []
    cur = starts[0] if starts else None
    for xc, kind in cr:
        if kind == "pos->neg":
            cur = xc
        elif cur is not None:
            ivals.append((cur, xc))
            cur = None
    return ivals, cr


def primary_reattachment(x, f, xmin=0.0):
    """End of the longest reversed (negative) interval downstream of xmin.
    Moved unchanged from scripts/score_verification.py, which imports it back."""
    ivals, cr = reversed_intervals_open(x, f, xmin)
    if not ivals:
        return float("nan"), cr
    a, b = max(ivals, key=lambda iv: iv[1] - iv[0])
    return b, cr


# ---------------------------------------------------------------------------
# Primary recirculation bubble
# ---------------------------------------------------------------------------

def _reversed_intervals(x, s, Lx, periodic: bool = True, xmin: float = 0.0):
    """Contiguous intervals where `s` is negative, along ascending `x`, with the
    domain treated as periodic in x with period `Lx`.

    Boundaries are placed at linearly interpolated sign changes. If the sign at
    the first sample equals the sign at the last, the first and last intervals
    are the same physical region seen twice and are merged through the seam, with
    the merged length measured the short way round.

    With `periodic=False` (the step) the intervals are those of
    `reversed_intervals_open` downstream of `xmin`, longest first.
    """
    import numpy as _np

    if not periodic:
        ivals, _cr = reversed_intervals_open(_np.asarray(x), _np.asarray(s), xmin)
        return sorted(ivals, key=lambda p: p[1] - p[0], reverse=True)

    ch = []
    for i in range(len(s) - 1):
        if s[i] == 0 or s[i + 1] == 0:
            continue
        if _np.sign(s[i]) != _np.sign(s[i + 1]):
            t = -s[i] / (s[i + 1] - s[i])
            ch.append((x[i] + t * (x[i + 1] - x[i]), _np.sign(s[i + 1])))

    if not ch:
        return []

    intervals = []
    # a region that is negative at the very first sample starts before x[0]
    if s[0] < 0:
        start = None                      # to be closed by the wrap below
        for xc, to_pos in ch:
            if to_pos > 0:
                intervals.append(("wrap_start", xc))
                break
    open_at = None
    for xc, to_pos in ch:
        if to_pos < 0:                    # entering reversed flow
            open_at = xc
        elif open_at is not None:         # leaving reversed flow
            intervals.append((open_at, xc))
            open_at = None
    if open_at is not None:
        intervals.append((open_at, "wrap_end"))

    # merge the wrapped pair, if both halves exist
    starts = [i for i in intervals if i[0] == "wrap_start"]
    ends = [i for i in intervals if i[1] == "wrap_end"]
    out = [i for i in intervals if i[0] != "wrap_start" and i[1] != "wrap_end"]
    if starts and ends:
        a = ends[0][0]                    # begins late in the domain
        b = starts[0][1]                  # ends early in the domain
        out.append((a, b + Lx))           # length measured through the seam
    elif starts:
        out.append((x[0], starts[0][1]))
    elif ends:
        out.append((ends[0][0], x[-1]))
    return sorted(out, key=lambda p: p[1] - p[0], reverse=True)


def primary_bubble(case, time=None, source="velocity"):
    """Separation and reattachment of the LARGEST reversed-flow region on the
    lower wall, plus any secondary regions.

    `source` selects the indicator. "velocity" uses the streamwise velocity in
    the wall adjacent cell, which involves no sign convention and works on a
    reference field that has no wall shear stress written. "wallShearStress" uses
    the (sign corrected) function object output, which resolves the crossing at
    the wall itself and is used for the skin friction profile.

    Returns a dict with x_sep, x_reatt, length, n_regions and secondary, all in
    hill heights. x_reatt may exceed the domain length when the bubble straddles
    the periodic seam, so that x_reatt - x_sep is always the true bubble length.
    On a non-periodic lower wall (the step) the regions are closed reversed-flow
    intervals downstream of x = 0.
    """
    cfg = load_case_json(case)
    Lx = cfg.Lx
    if source == "wallShearStress":
        x, s = _bottom_wall_tau_x(case, time)
    elif source == "velocity":
        x, s = near_wall_ux(case, cfg.lower_wall_patch, time)
    else:
        raise ValueError("source must be 'velocity' or 'wallShearStress'")

    regions = _reversed_intervals(np.asarray(x), np.asarray(s), Lx, periodic=cfg.periodic_x)
    if not regions:
        return dict(x_sep=float("nan"), x_reatt=float("nan"), length=0.0,
                    n_regions=0, secondary=[])
    a, b = regions[0]
    return dict(
        x_sep=float(a) / cfg.h,
        x_reatt=float(b) / cfg.h,
        length=float(b - a) / cfg.h,
        n_regions=len(regions),
        secondary=[(round(float(p) / cfg.h, 4), round(float(q) / cfg.h, 4))
                   for p, q in regions[1:]],
    )


def primary_bubble_from_field(case, values, time=None):
    """Same as `primary_bubble` but for an arbitrary velocity field on the same
    mesh, so the reference field can be measured with identical code."""
    cfg = load_case_json(case)
    patch = cfg.lower_wall_patch
    centres, _ = patch_face_geometry(case, patch)
    cells = boundary_face_owner_cells(case, patch)
    order = np.argsort(centres[:, 0])
    x = centres[order, 0]
    s = np.asarray(values)[cells[order], 0]
    regions = _reversed_intervals(x, s, cfg.Lx, periodic=cfg.periodic_x)
    if not regions:
        return dict(x_sep=float("nan"), x_reatt=float("nan"), length=0.0,
                    n_regions=0, secondary=[])
    a, b = regions[0]
    return dict(
        x_sep=float(a) / cfg.h,
        x_reatt=float(b) / cfg.h,
        length=float(b - a) / cfg.h,
        n_regions=len(regions),
        secondary=[(round(float(p) / cfg.h, 4), round(float(q) / cfg.h, 4))
                   for p, q in regions[1:]],
    )
