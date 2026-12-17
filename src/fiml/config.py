"""
fiml.config -- small YAML/JSON-backed configuration loading.

Three shapes are used across the project: a physical
case (mesh + fluid properties, one per OpenFOAM case directory, already
written by scripts/build_hill_cases.py as `case.json`), an inversion (one EKI
run), and an experiment (a batch of cases and/or inversions run together).
This module keeps the loading logic in one place instead of scattering ad
hoc `json.load`/`yaml.safe_load` calls through the driver scripts.

Geometry. A case is either a periodic hill (the default, and every
field below keeps its hill default so a hill `case.json` loads exactly as
before) or the backward-facing step (`"geometry": "bfs"`). The step differs in
its lower-wall patch name, its lack of streamwise periodicity, its reference
velocity (the TMR centre-channel value, fixed once from the baseline), its
reference data (profiles and skin friction, not a field) and its correction
window. `resolve_case_dir` maps a case name to its directory so drivers and
tools need no geometry-specific path logic.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


def _from_dict(cls, d: Dict[str, Any]):
    """Build a dataclass instance from a dict, ignoring unknown keys and
    leaving dataclass defaults in place for missing ones."""
    valid = {f.name for f in fields(cls)}
    unknown = set(d) - valid
    kwargs = {k: v for k, v in d.items() if k in valid}
    inst = cls(**kwargs)
    if unknown:
        inst.extra = {k: d[k] for k in unknown}
    return inst


@dataclass
class CaseConfig:
    """One physical OpenFOAM case: mesh + fluid + drive conditions.

    Matches the `case.json` schema written for every case in
    cases/periodic_hills/PH-a*, and the step's `cases/bfs/BFS/case.json`
    (written by scripts/build_bfs_case.sh).
    """

    name: str = ""
    path: str = ""
    nu: float = 5e-6
    Ubar: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    h: float = 1.0
    Lx: float = 9.0
    Ly: float = 3.036
    model: str = "SpalartAllmaras"
    alpha: float = 1.0
    source: str = ""
    field_name_map: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
    # ---- step additions; the defaults reproduce the periodic-hill behaviour ----
    geometry: str = "periodic_hill"          # "periodic_hill" or "bfs"
    lower_wall_patch: str = "bottomWall"     # wall carrying separation/reattachment
    periodic_x: bool = True                  # streamwise periodicity of that wall
    u_ref: Optional[float] = None            # fixed reference velocity (BFS: TMR centre channel)
    reference_kind: str = "field"            # "field" (hills) or "profiles" (BFS)
    window: Optional[Dict[str, float]] = None  # correction window (BFS), in units of h
    end_time: Optional[int] = None           # member cap from the baseline (overrides driver)
    chained_end_time: Optional[int] = None   # member cap for chained restarts
    timeout_s: Optional[int] = None          # member timeout override
    baseline_time: Optional[str] = None      # baseline time directory, when fixed explicitly

    @property
    def Re_nominal(self) -> float:
        """Nominal bulk Reynolds number Ubar_x * h / nu (not the same as the
        Reynolds number measured from the reference field at the crest;
        see fiml.metrics.bulk_velocity_at_crest for that)."""
        ux = self.Ubar[0] if isinstance(self.Ubar, (list, tuple)) else self.Ubar
        return ux * self.h / self.nu

    @property
    def is_bfs(self) -> bool:
        return self.geometry == "bfs"


_STEP_KEYS = ("geometry", "lower_wall_patch", "periodic_x", "u_ref", "reference_kind",
              "window", "end_time", "chained_end_time", "timeout_s", "baseline_time")


def load_case_json(case_dir) -> CaseConfig:
    """Load `<case_dir>/case.json` (alpha, nu, Ubar, h, Lx, Ly, model,
    source, and for the step the geometry keys) into a CaseConfig,
    filling in `name` and `path` from the directory itself."""
    case_dir = Path(case_dir)
    with open(case_dir / "case.json", encoding="utf-8") as f:
        raw = json.load(f)
    ubar = raw.get("Ubar", 0.0)
    if not isinstance(ubar, (list, tuple)):
        ubar = (float(ubar), 0.0, 0.0)
    else:
        ubar = tuple(float(x) for x in ubar)
    cfg = CaseConfig(
        name=case_dir.name,
        path=str(case_dir),
        nu=float(raw.get("nu", 5e-6)),
        Ubar=ubar,
        h=float(raw.get("h", 1.0)),
        Lx=float(raw.get("Lx", 9.0)),
        Ly=float(raw.get("Ly", 3.036)),
        model=raw.get("model", "SpalartAllmaras"),
        alpha=float(raw.get("alpha", 1.0)),
        source=raw.get("source", ""),
    )
    known = {"alpha", "nu", "Ubar", "h", "Lx", "Ly", "model", "source"}
    # Step keys: parsed only when present, so a hill case.json (which has none
    # of them) produces exactly the CaseConfig it always did.
    if "geometry" in raw:
        cfg.geometry = str(raw["geometry"])
    if "lower_wall_patch" in raw:
        cfg.lower_wall_patch = str(raw["lower_wall_patch"])
    if "periodic_x" in raw:
        cfg.periodic_x = bool(raw["periodic_x"])
    if raw.get("u_ref") is not None:
        cfg.u_ref = float(raw["u_ref"])
    if "reference_kind" in raw:
        cfg.reference_kind = str(raw["reference_kind"])
    if raw.get("window") is not None:
        cfg.window = {k: float(v) for k, v in raw["window"].items()}
    for key in ("end_time", "chained_end_time", "timeout_s"):
        if raw.get(key) is not None:
            setattr(cfg, key, int(raw[key]))
    if raw.get("baseline_time") is not None:
        cfg.baseline_time = str(raw["baseline_time"])
    known.update(_STEP_KEYS)
    cfg.extra = {k: v for k, v in raw.items() if k not in known}
    return cfg


def load_case_json_or_default(case_dir) -> CaseConfig:
    """`load_case_json`, or a default (periodic-hill) CaseConfig when the
    directory has no case.json. Used by functions that only need the wall
    patch and periodicity and must keep working on bare case directories
    (the verification cases, clones that were never given a case.json)."""
    case_dir = Path(case_dir)
    if not (case_dir / "case.json").exists():
        return CaseConfig(name=case_dir.name, path=str(case_dir))
    return load_case_json(case_dir)


def fiml_root() -> Path:
    return Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2])))


def resolve_case_dir(name: str) -> Path:
    """Directory of a named case: `PH-*` -> cases/periodic_hills/<name>,
    `BFS` -> cases/bfs/BFS. Anything else is refused rather than guessed."""
    root = fiml_root()
    if name.startswith("PH-"):
        return root / "cases" / "periodic_hills" / name
    if name == "BFS":
        return root / "cases" / "bfs" / "BFS"
    raise ValueError(f"unknown case name {name!r}: expected PH-* or BFS")


@dataclass
class InversionConfig:
    """One EKI inversion run."""

    name: str = ""
    case: str = ""
    n_kl: int = 40
    ell_x: float = 0.5
    ell_y: float = 0.25
    sigma_beta: float = 0.5
    n_ensemble: int = 36
    n_iter: int = 10
    seed: int = 0
    observe: str = "profiles10"
    sigma_obs_frac: float = 0.05
    tau: float = 1.43
    rho: float = 0.7
    beta_clip: Tuple[float, float] = (-2.3, 2.3)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """A named batch of cases and/or inversions run together."""

    name: str = ""
    cases: List[str] = field(default_factory=list)
    inversions: List[InversionConfig] = field(default_factory=list)
    output_dir: str = "results"
    max_workers: int = 4
    extra: Dict[str, Any] = field(default_factory=dict)


def _load_yaml(path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_inversion_config(path) -> InversionConfig:
    raw = _load_yaml(path)
    if "beta_clip" in raw:
        raw["beta_clip"] = tuple(raw["beta_clip"])
    return _from_dict(InversionConfig, raw)


def load_experiment_config(path) -> ExperimentConfig:
    raw = dict(_load_yaml(path))
    inversions_raw = raw.pop("inversions", [])
    inversions = []
    for item in inversions_raw:
        if "beta_clip" in item:
            item["beta_clip"] = tuple(item["beta_clip"])
        inversions.append(_from_dict(InversionConfig, item))
    cfg = _from_dict(ExperimentConfig, raw)
    cfg.inversions = inversions
    return cfg
