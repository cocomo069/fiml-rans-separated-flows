"""Shared readers for every figure and table script.

Rules enforced here rather than in a checklist:

* Every path is resolved against FIML_ROOT (env, default ~/fiml), never the CWD.
* A missing input raises MissingInput. There is no fallback to another case,
  time directory or weights file. `run()` turns that into exit code 3 with a
  one-line message, so a pending figure fails cleanly instead of drawing a
  blank or substituted panel. With `--partial`, a script may declare an input
  optional; the omission is then recorded in <name>_inputs.json.
* Explicit time directories only. The frozen hill runs hold one directory per
  solver iteration from the function-object defect, so latest_time is never
  used on a run directory.
* Nothing here calls a fiml function that would shell out to postProcess or
  create a cache inside experiments/ (read_cell_centres on a run directory
  does both); geometry always comes from the parent case's cache.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
if str(FIML_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(FIML_ROOT / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
CACHE = HERE / "cache"

EXIT_MISSING = 3

HILLS = ["PH-a05", "PH-a08", "PH-a10", "PH-a12", "PH-a15"]
TRAIN = ["PH-a08", "PH-a10", "PH-a15"]
HELD_HILLS = ["PH-a12", "PH-a05"]
RE = "PH-Re10595"
BFS = "BFS"
HILLS_RE = HILLS + [RE]
APOST_ORDER = ["PH-a08", "PH-a10", "PH-a15", "PH-a12", "PH-a05", RE]
ROLE = {"PH-a08": "training", "PH-a10": "training", "PH-a15": "training",
        "PH-a12": "held out", "PH-a05": "held out", RE: "held out", BFS: "held out"}
ROLE_DETAIL = {"PH-a08": "training", "PH-a10": "training", "PH-a15": "training",
               "PH-a12": "held out, slope interpolation",
               "PH-a05": "held out, slope extrapolation",
               RE: "held out, Reynolds number", BFS: "held out, geometry"}
MODES = ["frozen300", "coupled"]

# Reporting rule: hill reattachment gains are
# quoted only when the headroom is at least this many hill heights.
REATT_HEADROOM_MIN_H = 0.5
# Plotting definitions (not results): profile offsets x/h + k u/U.
HILL_PROFILE_SCALE = 2.0
STEP_PROFILE_SCALE = 4.0

E02 = "experiments/twin"
E07 = "experiments/campaign"
E09 = "experiments/nonuniqueness"
E11R = "experiments/aposteriori"
E11B = "experiments/aposteriori"
E12A = "experiments/aposteriori_variant_a"
APOST_DIR = {"B": E11B, "A": E12A}


class MissingInput(RuntimeError):
    pass


READ_LOG: list = []
MISSING_OPTIONAL: list = []
PARTIAL = False


def P(rel) -> Path:
    return FIML_ROOT / rel


def relpath(p) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(FIML_ROOT.resolve()))
    except ValueError:
        return str(p)


def need(path) -> Path:
    p = Path(path)
    if not p.exists():
        raise MissingInput(f"missing input: {relpath(p)}")
    r = relpath(p)
    if r not in READ_LOG:
        READ_LOG.append(r)
    return p


def optional(path) -> bool:
    """True if `path` exists. If not: with --partial record it and return False,
    otherwise raise MissingInput."""
    p = Path(path)
    if p.exists():
        need(p)
        return True
    if PARTIAL:
        MISSING_OPTIONAL.append(relpath(p))
        return False
    raise MissingInput(f"missing input: {relpath(p)} (rerun with --partial to build without it)")


@functools.lru_cache(maxsize=None)
def _load_json_cached(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_json(path):
    return _load_json_cached(str(need(path)))


@functools.lru_cache(maxsize=None)
def _load_csv_cached(path: str):
    import pandas as pd
    return pd.read_csv(path)


def load_csv(path):
    return _load_csv_cached(str(need(path))).copy()


def csv_row(df, **match):
    m = np.ones(len(df), dtype=bool)
    for k, v in match.items():
        m &= (df[k].astype(str) == str(v)).to_numpy()
    rows = df[m]
    if len(rows) != 1:
        raise KeyError(f"expected one row for {match}, found {len(rows)}")
    return rows.iloc[0]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Results files
# --------------------------------------------------------------------------- #

def case_dir(case) -> Path:
    return P("cases/bfs/BFS") if case == BFS else P(f"cases/periodic_hills/{case}")


@functools.lru_cache(maxsize=None)
def case_cfg(case):
    from fiml.config import load_case_json
    need(case_dir(case) / "case.json")
    return load_case_json(case_dir(case))


def campaign(case):
    return load_json(P(f"{E07}/{case}_results.json"))


# PH-a10's ablation records are named after the variant, not after the case, so
# every loop keyed on "<case>_seed<n>" silently skipped the one hill whose
# recovered reattachment is not reproducible across initial ensembles. The
# mapping lives here so no caller has to know.
SEED_RECORD = {("PH-a10", 2): "seed2", ("PH-a10", 3): "seed3"}
SEED_CASES = ["PH-a05", "PH-a08", "PH-a10", "PH-a12", "PH-a15"]


def seed_record_name(case, seed):
    return SEED_RECORD.get((case, seed), f"{case}_seed{seed}")


def seed_result(case, seed):
    if seed == 1:
        return campaign(case)
    rec = load_json(P(f"{E09}/{seed_record_name(case, seed)}_results.json"))
    if rec.get("case") != case:
        raise ValueError(f"{seed_record_name(case, seed)}_results.json is case "
                         f"{rec.get('case')}, expected {case}")
    return rec


@functools.lru_cache(maxsize=None)
def seed_spread(case):
    """Region spreads between the three initial ensembles, in one shape.

    Four hills are in the shared file; PH-a10 has its own, written later and with
    a different shape (pairwise values but no mean, and different key spellings).
    The mean of the three pairwise values is computed here rather than read, and
    the source is recorded so a table can say where a row came from.
    """
    shared = P("results/seed_spread_regions.json")
    if case != "PH-a10":
        rec = load_json(shared)[case]["regions"]
        src = relpath(shared)
    else:
        rec = load_json(P("results/seed_spread_PH-a10.json"))["regions"]
        src = relpath(P("results/seed_spread_PH-a10.json"))
    out = {"_source": src}
    for region, node in rec.items():
        pairs = list(node["pair_rms_log_beta"].values())
        out[region] = dict(
            n_cells=int(node["n_cells"]),
            mean_pair_rms_log_beta=float(node.get("mean_pair_rms_log_beta",
                                                  sum(pairs) / len(pairs))),
            relative_spread_of_medians=float(
                node.get("relative_spread_of_medians",
                         node.get("median_spread_rel"))),
            median_beta=dict(node["median_beta"]),
        )
    return out


@functools.lru_cache(maxsize=None)
def wall_clock():
    """Per-run wall clocks derived from the run logs, not from the process timer
    the drivers record (which measures one launch, so it undercounts every run
    that was resumed). Written by scripts/derive_wall_clock.py."""
    return load_json(P("results/wall_clock.json"))


def stale_ablation_rows():
    """Variants whose row in the ablation table is still the superseded one.

    Detected from the data rather than listed: the row reports exactly zero
    difference from the reference inversion in every column, which no real
    variant does, so the row is still the superseded one. The list empties
    itself when the table is rebuilt.
    """
    out = []
    try:
        df = load_csv(P("results/nonuniqueness_table.csv"))
    except MissingInput:
        return out
    for _, r in df.iterrows():
        name = str(r["variant"])
        if float(r["rms_log_beta_diff_all_cells"]) == 0.0:
            out.append(name)
    return out


def run_workers(name):
    """(workers, source) for one run. Three concurrencies are mixed across this
    project, so a wall clock without this column is not comparable."""
    rec = wall_clock()["runs"].get(name)
    if rec is None:
        return None, "not recorded"
    return rec.get("workers"), rec.get("workers_source", "not recorded")


def run_hours(name):
    """(hours, resumed, status) for one run, or (None, ..., status) when the
    rule cannot recover it."""
    rec = wall_clock()["runs"].get(name)
    if rec is None:
        return None, False, "not recorded"
    if rec["status"] != "ok":
        return None, bool(rec.get("resumed")), rec["status"]
    return rec["wall_clock_s"] / 3600.0, bool(rec.get("resumed")), "ok"


def aposteriori(variant="B"):
    return {e["case"]: e for e in load_json(P(APOST_DIR[variant]) / "aposteriori_results.json")}


def steadiness(variant="B"):
    return {(e["case"], e["mode"]): e
            for e in load_json(P(APOST_DIR[variant]) / "steadiness_results.json")}


def sst_baselines():
    return load_json(P("results/sst_baselines.json"))


@functools.lru_cache(maxsize=None)
def campaign_end_time() -> str:
    """The member cap END_TIME of the campaign driver, which is the time
    directory of every hill frozen run (never latest_time)."""
    text = need(P(f"{E07}/run_inversion.py")).read_text(encoding="utf-8")
    m = re.search(r"^END_TIME\s*=\s*(\d+)", text, re.M)
    if not m:
        raise MissingInput("END_TIME not found in the campaign driver")
    return str(int(m.group(1)))


def restart_time(case) -> str:
    return str(campaign(case)["restart_time"])


def frozen_time(case) -> str:
    c = campaign(case)
    return str(c["frozen_time"]) if "frozen_time" in c else campaign_end_time()


def u_ref(case) -> float:
    c = campaign(case)
    return float(c["u_ref"] if case == BFS else c["u_crest_ref"])


def state_dir(case, state, variant="B"):
    """(root directory, time) of a solution state, with the U file asserted.

    state: baseline | inv | frozen300 | coupled | sst
    """
    if state == "baseline":
        root, t = case_dir(case), restart_time(case)
    elif state == "inv":
        root, t = P(f"{E07}/runs/{case}/frozen"), frozen_time(case)
    elif state in MODES:
        rec = aposteriori(variant).get(case)
        if rec is None:
            raise MissingInput(f"no {case} record in {APOST_DIR[variant]}/aposteriori_results.json")
        ml = rec["ml"][state]
        if ml.get("status") != "ok":
            raise MissingInput(f"{case} {state} variant {variant}: status {ml.get('status')}")
        root, t = P(f"{APOST_DIR[variant]}/{case}_{state}"), str(ml["final_time"])
    elif state == "sst":
        root = P(f"cases/periodic_hills/{case}_SST")
        t = str(sst_baselines()[case]["SST"]["time"])
    else:
        raise ValueError(state)
    need(root / t / "U")
    return root, t


def ml_run_dir(case, mode, variant="B"):
    return state_dir(case, mode, variant)


# --------------------------------------------------------------------------- #
# Fields
# --------------------------------------------------------------------------- #

@functools.lru_cache(maxsize=None)
def centres(case) -> np.ndarray:
    p = case_dir(case) / ".fiml_cache" / "cellCentres.npy"
    if not p.exists():
        raise MissingInput(f"cell-centre cache missing for {case}: run "
                           f"`postProcess -func writeCellCentres` in the OpenFOAM environment")
    need(p)
    return np.load(p)


@functools.lru_cache(maxsize=None)
def volumes(case) -> np.ndarray:
    p = case_dir(case) / ".fiml_cache" / "cellVolumes.npy"
    if not p.exists():
        raise MissingInput(f"cell-volume cache missing for {case}")
    need(p)
    return np.load(p)


def ncells(case) -> int:
    return int(centres(case).shape[0])


def read_values(path, n) -> np.ndarray:
    from fiml.io import read_field
    v = read_field(need(path), n_cells=n).values
    if v.shape[0] != n:
        raise ValueError(f"{relpath(path)}: {v.shape[0]} rows, expected {n}")
    return v


def U_state(case, state, variant="B"):
    root, t = state_dir(case, state, variant)
    return read_values(root / t / "U", ncells(case))


def U_reference(case):
    return read_values(case_dir(case) / "reference" / "UDNS", ncells(case))


def beta_path(case, seed=1):
    if seed == 1:
        return P(f"results/beta_inv/{case}/beta")
    return P(f"results/beta_inv_variants/{case}_seed{seed}/beta")


def log_beta(case, seed=1):
    b = read_values(beta_path(case, seed), ncells(case))
    if np.any(b <= 0):
        raise ValueError(f"non-positive beta in {relpath(beta_path(case, seed))}")
    return np.log(b)


def log_beta_std(case):
    return read_values(P(f"results/beta_inv/{case}/beta_logstd"), ncells(case))


def U_seed(case, seed):
    if seed == 1:
        return U_state(case, "inv")
    return read_values(P(f"results/beta_inv_variants/{case}_seed{seed}/U"), ncells(case))


# --------------------------------------------------------------------------- #
# Mesh geometry (exact front-plane polygons, wall lines)
# --------------------------------------------------------------------------- #

def _mesh_signature(case):
    pm = case_dir(case) / "constant" / "polyMesh"
    parts = []
    for name in ("points", "faces", "owner", "boundary"):
        st = need(pm / name).stat()
        parts.append(f"{name}:{st.st_size}:{int(st.st_mtime)}")
    return "|".join(parts)


@functools.lru_cache(maxsize=None)
def mesh_geometry(case):
    """{'polys': (N, 4, 2) front-plane polygon of each cell in cell order,
        'walls': {patch: (M, 2) front-plane wall vertices in path order},
        'area_rel_err': relative mismatch of polygon area against V/dz}"""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{case}_mesh.npz"
    sig = _mesh_signature(case)
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["sig"]) == sig:
            walls = {k[5:]: z[k] for k in z.files if k.startswith("wall_")}
            return dict(polys=z["polys"], walls=walls, area_rel_err=float(z["area_rel_err"]))
    from fiml.io import _read_points, _read_faces, read_owner, read_boundary
    cd = case_dir(case)
    pts = _read_points(cd)
    faces = _read_faces(cd)
    owner = read_owner(cd)
    bnd = read_boundary(cd)
    zmin = float(pts[:, 2].min())
    zspan = float(pts[:, 2].max() - zmin)
    tol = 1e-6 * max(zspan, 1.0)
    empty = [k for k, v in bnd.items() if v.get("type") == "empty"]
    if len(empty) != 1:
        raise ValueError(f"{case}: expected one empty patch, found {empty}")
    b = bnd[empty[0]]
    n = ncells(case)
    polys = np.full((n, 4, 2), np.nan)
    seen = np.zeros(n, dtype=bool)
    for fi in range(b["startFace"], b["startFace"] + b["nFaces"]):
        f = faces[fi]
        if np.all(np.abs(pts[f, 2] - zmin) < tol):
            if len(f) != 4:
                raise ValueError(f"{case}: non-quad front face {fi}")
            c = owner[fi]
            if seen[c]:
                raise ValueError(f"{case}: cell {c} has two front faces")
            polys[c] = pts[f, :2]
            seen[c] = True
    if not seen.all():
        raise ValueError(f"{case}: {int((~seen).sum())} cells without a front face")
    x, y = polys[..., 0], polys[..., 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))
    domain = float(volumes(case).sum()) / zspan
    rel = abs(float(area.sum()) - domain) / domain
    if rel > 1e-6:
        raise ValueError(f"{case}: polygon area {area.sum():.9g} against V/dz {domain:.9g} "
                         f"(relative {rel:.2e})")
    walls = {}
    for name, v in bnd.items():
        if v.get("type") != "wall":
            continue
        vid = set()
        for fi in range(v["startFace"], v["startFace"] + v["nFaces"]):
            for p in faces[fi]:
                if abs(pts[p, 2] - zmin) < tol:
                    vid.add(int(p))
        xy = pts[sorted(vid), :2]
        span = np.ptp(xy, axis=0)
        order = np.argsort(xy[:, 0] if span[0] >= span[1] else xy[:, 1])
        walls[name] = xy[order]
    np.savez(cache, polys=polys, sig=np.array(sig), area_rel_err=np.array(rel),
             **{f"wall_{k}": w for k, w in walls.items()})
    print(f"{case}: {n} front polygons, polygon area against V/dz relative {rel:.2e}")
    return dict(polys=polys, walls=walls, area_rel_err=rel)


def _lower_boundary(case, x):
    g = mesh_geometry(case)["walls"]
    if case == BFS:
        up, down = g["upstreamWall"], g["downstreamWall"]
        return np.where(x < 0, np.interp(x, up[:, 0], up[:, 1]),
                        np.interp(x, down[:, 0], down[:, 1]))
    w = g["bottomWall"]
    return np.interp(x, w[:, 0], w[:, 1])


def _upper_boundary(case, x):
    w = mesh_geometry(case)["walls"]["topWall"]
    return np.interp(x, w[:, 0], w[:, 1])


@functools.lru_cache(maxsize=None)
def masked_triangulation(case):
    """Delaunay triangulation of the cell centres with every triangle masked
    whose centroid or any edge midpoint lies in the solid (below the lower wall,
    above the top wall, inside the step) or whose longest edge exceeds four times
    the median edge length."""
    import matplotlib.tri as mtri
    CACHE.mkdir(parents=True, exist_ok=True)
    C = centres(case)[:, :2]
    tri = mtri.Triangulation(C[:, 0], C[:, 1])
    cache = CACHE / f"{case}_trimask.npz"
    sig = _mesh_signature(case)
    if cache.exists():
        z = np.load(cache)
        if str(z["sig"]) == sig and z["triangles"].shape == tri.triangles.shape \
                and np.array_equal(z["triangles"], tri.triangles):
            tri.set_mask(z["mask"])
            return tri
    T = tri.triangles
    pa, pb, pc = C[T[:, 0]], C[T[:, 1]], C[T[:, 2]]
    e = np.stack([np.linalg.norm(pa - pb, axis=1), np.linalg.norm(pb - pc, axis=1),
                  np.linalg.norm(pc - pa, axis=1)], axis=1)
    med = float(np.median(e))
    mask = e.max(axis=1) > 4.0 * med
    for q in ((pa + pb + pc) / 3.0, 0.5 * (pa + pb), 0.5 * (pb + pc), 0.5 * (pc + pa)):
        eps = 1e-9
        mask |= q[:, 1] < _lower_boundary(case, q[:, 0]) - eps
        mask |= q[:, 1] > _upper_boundary(case, q[:, 0]) + eps
    np.savez(cache, triangles=T, mask=mask, sig=np.array(sig))
    tri.set_mask(mask)
    return tri


def draw_field(ax, case, values, cmap, norm):
    from matplotlib.collections import PolyCollection
    pc = PolyCollection(mesh_geometry(case)["polys"], array=np.asarray(values, dtype=float),
                        cmap=cmap, norm=norm, edgecolors="face", linewidths=0.1,
                        rasterized=True)
    ax.add_collection(pc)
    return pc


def draw_mesh(ax, case, lw=0.15, color="#BDBDBD"):
    from matplotlib.collections import PolyCollection
    pc = PolyCollection(mesh_geometry(case)["polys"], facecolors="none", edgecolors=color,
                        linewidths=lw, rasterized=True)
    ax.add_collection(pc)
    return pc


def draw_solid(ax, case, xlim, ylim, fill="#EDEDED", wall_lw=0.7):
    """Solid below the lower wall (and the step block), wall lines on top."""
    g = mesh_geometry(case)["walls"]
    if case == BFS:
        from matplotlib.patches import Rectangle
        step_h = float(g["upstreamWall"][:, 1].mean())
        ax.add_patch(Rectangle((xlim[0], ylim[0]), -xlim[0], step_h - ylim[0],
                               facecolor=fill, edgecolor="none", zorder=0.5))
        lw = np.vstack([g["upstreamWall"], g["stepWall"][::-1], g["downstreamWall"]])
        m = (lw[:, 0] >= xlim[0] - 1) & (lw[:, 0] <= xlim[1] + 1)
        ax.plot(lw[m, 0], lw[m, 1], color="black", lw=wall_lw, zorder=3)
    else:
        w = g["bottomWall"]
        ax.fill_between(w[:, 0], ylim[0], w[:, 1], facecolor=fill, edgecolor="none", zorder=0.5)
        ax.plot(w[:, 0], w[:, 1], color="black", lw=wall_lw, zorder=3)
    top = g["topWall"]
    m = (top[:, 0] >= xlim[0] - 1) & (top[:, 0] <= xlim[1] + 1)
    ax.plot(top[m, 0], top[m, 1], color="#7F7F7F", lw=0.5, zorder=3)


def zero_contour(ax, case, ux, **kw):
    ux = np.asarray(ux, dtype=float)
    if not (ux.min() < 0 < ux.max()):
        return None
    return ax.tricontour(masked_triangulation(case), ux, levels=[0.0], **kw)


HILL_STATIONS = [0.05, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
STEP_STATIONS = [1.0, 4.0, 6.0, 10.0]


@functools.lru_cache(maxsize=None)
def station_cells(case, x_station):
    """Cell indices of a wall-to-wall velocity profile at one station.

    The hill meshes are body fitted, so a station line is not a set of cells
    sharing one x: the observation operator takes the nearest cell of each
    structured mesh row instead, and this reuses that rule so a plotted profile
    is exactly the observed one. Snapping to a distinct x column (which the
    figure plan assumed) returns a single cell on these meshes.
    """
    from fiml.observe import station_profile_indices
    cfg = case_cfg(case)
    C = centres(case)
    idx, dev = station_profile_indices(C, [float(x_station)], cfg.h, cfg.Lx,
                                       return_deviation=True)
    if idx.size < 50:
        raise ValueError(f"{case} station x/h={x_station}: only {idx.size} cells")
    return idx


@functools.lru_cache(maxsize=None)
def _wall_faces(case):
    from fiml.io import patch_face_geometry, boundary_face_owner_cells
    patch = case_cfg(case).lower_wall_patch
    xy, _ = patch_face_geometry(case_dir(case), patch)
    own = boundary_face_owner_cells(case_dir(case), patch)
    o = np.argsort(xy[:, 0])
    return xy[o, 0], own[o]


def near_wall_u(case, U):
    x, own = _wall_faces(case)
    return x, np.asarray(U)[own, 0]


def bubble(root, time):
    from fiml.metrics import primary_bubble
    need(Path(root) / str(time) / "U")
    need(Path(root) / "case.json")
    return primary_bubble(root, time=str(time), source="velocity")


def bubble_reference(case):
    from fiml.metrics import primary_bubble_from_field
    return primary_bubble_from_field(case_dir(case), U_reference(case))


def wall_cf(root, time, uref):
    """(x, Cf) on the lower wall from the sign-corrected wallShearStress, with a
    fixed reference velocity. Never fiml.metrics.cf_profile on a run directory:
    on the hills it recomputes the crest velocity through read_cell_centres,
    which would try postProcess and write a cache into experiments/."""
    from fiml.metrics import _bottom_wall_tau_x
    need(Path(root) / str(time) / "wallShearStress")
    need(Path(root) / "case.json")
    x, tau = _bottom_wall_tau_x(root, str(time))
    return x, tau / (0.5 * uref ** 2)


def patch_cf(root, time, patch, uref, x_attached=0.1):
    """(x, C_f) on a named wall patch, without needing a case.json.

    The verification cases carry no case.json, so `wall_cf` cannot read them.
    The sign follows the verification scorer's rule: the function object reports
    the stress the wall exerts on the fluid, and the sign is fixed by requiring
    C_f to be positive where the flow is attached.
    """
    from fiml.io import patch_face_geometry, read_patch_field_value
    root = Path(root)
    need(root / str(time) / "wallShearStress")
    xy, _ = patch_face_geometry(root, patch)
    tau = np.asarray(read_patch_field_value(root / str(time) / "wallShearStress", patch))[:, 0]
    o = np.argsort(xy[:, 0])
    x, cf = xy[o, 0], tau[o] / (0.5 * float(uref) ** 2)
    far = x > x_attached
    if far.any() and np.median(cf[far]) < 0:
        cf = -cf
    return x, cf


def log_beta_clip() -> float:
    from fiml.eki import BETA_CLIP_DEFAULT
    return float(BETA_CLIP_DEFAULT[1])


def sym_limit(arrays, pct=99.5):
    a = np.concatenate([np.abs(np.asarray(x)).ravel() for x in arrays])
    return float(min(np.percentile(a, pct), log_beta_clip()))


def mlp_eval(path, X, clip=True, dtype=np.float32):
    """Numpy forward pass of the exported weights.

    `dtype` is float32 to match the precision the network was trained at; at
    float64 the same text weights disagree with the torch model by more than
    the export check allows. `clip=True` applies the log-space clip the solver
    applies; the regression table scored the raw output, so a figure that
    quotes that table must pass clip=False.
    """
    from fiml.train import eval_exported_weights
    out, (lo, hi) = eval_exported_weights(need(path), X, dtype=dtype)
    return (np.clip(out, lo, hi) if clip else out), (lo, hi)


# --------------------------------------------------------------------------- #
# Feature pools (F08, F09, A3), cached because the frozen fields are ASCII
# --------------------------------------------------------------------------- #

def feature_pool(case):
    """eta1..eta7, log beta_inv, its ensemble std, cell volumes and the four
    region masks on the frozen solution, with the shear layer replaced by the
    wide definition (not attached boundary layer, not recirculation, SA strain
    above the 90th percentile of that subset)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    fdir = P(f"{E07}/runs/{case}/frozen/{frozen_time(case)}")
    srcs = [need(fdir / "U"), need(fdir / "grad(U)"), need(beta_path(case)),
            need(P(f"results/beta_inv/{case}/beta_logstd"))]
    sig = "|".join(f"{relpath(s)}:{s.stat().st_size}:{int(s.stat().st_mtime)}" for s in srcs)
    cache = CACHE / f"{case}_features.npz"
    if cache.exists():
        z = np.load(cache)
        if str(z["sig"]) == sig:
            return {k: z[k] for k in z.files if k != "sig"}
    from fiml.train import load_case_data
    from fiml.features import FEATURE_NAMES
    cd = load_case_data(case)
    if cd.frozen_time != frozen_time(case):
        raise ValueError(f"{case}: training loader used time {cd.frozen_time}, "
                         f"expected {frozen_time(case)}")
    n = cd.V.shape[0]
    gradU = read_values(fdir / "grad(U)", n).reshape(n, 3, 3)
    S = 0.5 * (gradU + gradU.transpose(0, 2, 1))
    magS = np.sqrt(2.0 * np.sum(S * S, axis=(1, 2)))
    m = cd.masks
    free = (~m["attached_bl"]) & (~m["recirculation"])
    thr = np.percentile(magS[free], 90)
    wide = free & (magS > thr)
    out = {f: cd.eta[f] for f in FEATURE_NAMES}
    out.update(log_beta=np.log(cd.beta_inv), log_beta_std=cd.beta_logstd, V=cd.V,
               attached_bl=m["attached_bl"], recirculation=m["recirculation"],
               shear_layer=wide, core=~(m["attached_bl"] | m["recirculation"] | wide),
               shear_layer_driver=m["shear_layer"])
    np.savez(cache, sig=np.array(sig), **out)
    return out


# --------------------------------------------------------------------------- #
# Step: the observation operator and the published experiment
# --------------------------------------------------------------------------- #

@functools.lru_cache(maxsize=None)
def bfs_operator():
    """The step observation operator exactly as the inversion built it, so a
    plotted model value is the observed one and not a second interpolation."""
    from fiml.bfs import BFSObservationOperator
    return BFSObservationOperator.from_dict(load_json(P(f"{E07}/BFS_observation.json")))


@functools.lru_cache(maxsize=None)
def bfs_exp_profiles():
    """{station: (y, u, v)} from the published profile file, stations as floats."""
    from fiml.bfs import load_exp_profiles
    zones = load_exp_profiles(need(case_dir(BFS) / "reference" / "profiles.exp.dat"))
    out = {}
    for z in zones:
        out[float(z["x"])] = (np.asarray(z["y"]), np.asarray(z["u"]), np.asarray(z["v"]))
    return out


@functools.lru_cache(maxsize=None)
def bfs_exp_cf():
    from fiml.bfs import load_exp_cf
    x, cf, err = load_exp_cf(need(case_dir(BFS) / "reference" / "cf.exp.dat"))
    return np.asarray(x), np.asarray(cf), np.asarray(err)


def read_two_column(path, skip_tokens=("#", "variables", "zone")):
    """Two numeric columns from a TMR data file, header lines skipped."""
    xs, ys = [], []
    for line in need(path).read_text(encoding="utf-8", errors="replace").splitlines():
        t = line.strip()
        if not t or any(t.lower().startswith(k) for k in skip_tokens):
            continue
        parts = t.replace(",", " ").split()
        if len(parts) < 2:
            continue
        try:
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
        except ValueError:
            continue
    return np.asarray(xs), np.asarray(ys)


def bfs_station_profile(case_state_U, station):
    """(y, u/U_ref) at one step station, taken through the operator's own
    interpolation weights so it matches the observation vector."""
    op = bfs_operator()
    m = np.asarray(op.prof_station) == float(station)
    idx = np.asarray(op.P_idx)[m]
    w = np.asarray(op.P_w)[m]
    y = np.asarray(op.prof_y)[m]
    u = (np.asarray(case_state_U)[idx, 0] * w).sum(axis=1) / float(op.u_ref)
    return y, u


def subsample(mask, cap, rng):
    idx = np.flatnonzero(mask)
    if idx.size > cap:
        idx = np.sort(rng.choice(idx, size=cap, replace=False))
    return idx


# --------------------------------------------------------------------------- #
# Script entry point
# --------------------------------------------------------------------------- #

def cli(doc):
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--out", default=None, help="output directory (default figures/out)")
    ap.add_argument("--partial", action="store_true",
                    help="build without inputs the script declares optional, and record them")
    args, _ = ap.parse_known_args()
    global PARTIAL
    PARTIAL = bool(args.partial)
    if args.out:
        import style
        style.OUTDIR = Path(args.out)
    return args


def run(name, main):
    import style
    status, message = "ok", ""
    try:
        main()
    except MissingInput as e:
        status, message = "missing", str(e)
    out = Path(style.OUTDIR)
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(figure=name, status=status, message=message, partial=PARTIAL,
               missing_optional=MISSING_OPTIONAL, inputs=sorted(READ_LOG))
    (out / f"{name}{style.SUFFIX}_inputs.json").write_text(json.dumps(rec, indent=1),
                                                          encoding="utf-8")
    if status == "missing":
        print(f"MISSING INPUT ({name}): {message}", file=sys.stderr)
        sys.exit(EXIT_MISSING)
    if MISSING_OPTIONAL:
        print(f"PARTIAL ({name}): built without {MISSING_OPTIONAL}")
