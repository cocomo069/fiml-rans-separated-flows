"""
fiml.io -- minimal, dependency-free reader/writer for ASCII OpenFOAM fields.

No VTK, no meshio. Parses the FoamFile header, the
internalField (uniform or nonuniform List<...>), and preserves the
boundaryField block verbatim as text so it can be re-emitted without having
to understand every boundary condition type that might appear in it.

Also provides mesh-geometry helpers (cell centres, cell volumes, the raw
polyMesh boundary table, wall-patch face centres and face area vectors) built
either by invoking the real OpenFOAM utilities (writeCellCentres /
writeCellVolumes, cached to .npy) or by parsing constant/polyMesh directly
(points/faces, needed for face centres and areas since OpenFOAM has no
"writeFaceCentres" function object).
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

# Number of scalar components for each recognized OpenFOAM field class / List type.
_NCOMP = {
    "scalar": 1,
    "vector": 3,
    "symmTensor": 6,
    "tensor": 9,
    "sphericalTensor": 1,
}

_CLASS_TO_TOKEN = {
    "volScalarField": "scalar",
    "volVectorField": "vector",
    "volSymmTensorField": "symmTensor",
    "volTensorField": "tensor",
    "volSphericalTensorField": "sphericalTensor",
    "surfaceScalarField": "scalar",
    "surfaceVectorField": "vector",
}


# --------------------------------------------------------------------------- #
# Field dataclass
# --------------------------------------------------------------------------- #

@dataclass
class FoamField:
    """A parsed OpenFOAM volField (or surfaceField) file.

    Attributes
    ----------
    name : field object name (e.g. "U", "nuTilda")
    class_name : the OpenFOAM `class` entry (e.g. "volVectorField")
    location : the `location` entry (time directory name, as a string)
    dimensions : 7-tuple of dimension exponents
    values : internal field values.
        - If the field was nonuniform, or uniform with n_cells given at
          read time: shape (N,) for scalar, (N, ncomp) otherwise.
        - If the field was uniform and n_cells was NOT given: shape (1,)
          or (1, ncomp), i.e. the single uniform value, not yet broadcast.
    is_uniform : True if internalField was `uniform ...`
    n_cells : number of rows actually present in `values` (1 if the field
        is uniform and was read without an n_cells hint).
    boundary_text : the raw `boundaryField { ... }` block, verbatim, so it
        can be pasted back unchanged by write_field.
    """

    name: str
    class_name: str
    location: str
    dimensions: Tuple[float, ...]
    values: np.ndarray
    is_uniform: bool
    n_cells: int
    boundary_text: str

    @property
    def ncomp(self) -> int:
        return 1 if self.values.ndim == 1 else self.values.shape[1]

    def broadcast(self, n_cells: int) -> np.ndarray:
        """Return `values` expanded to `n_cells` rows (a no-op if already
        that size; tiles a uniform value otherwise)."""
        if self.values.shape[0] == n_cells:
            return self.values
        if not self.is_uniform:
            raise ValueError(
                f"field {self.name!r} is nonuniform with {self.values.shape[0]} "
                f"rows, cannot broadcast to {n_cells}"
            )
        if self.values.ndim == 1:
            return np.full(n_cells, self.values[0])
        return np.tile(self.values[0], (n_cells, 1))


# --------------------------------------------------------------------------- #
# Small text-scanning helpers
# --------------------------------------------------------------------------- #

def _find_matching_paren(text: str, open_idx: int) -> int:
    """Given the index of an opening '(' in `text`, return the index of the
    matching ')' (depth-aware, so nested parens are handled correctly)."""
    assert text[open_idx] == "("
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unmatched '(' while scanning OpenFOAM list")


def _find_matching_brace(text: str, open_idx: int) -> int:
    assert text[open_idx] == "{"
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unmatched '{' while scanning OpenFOAM dictionary")


def _parse_flat_tuple_list(inner: str) -> np.ndarray:
    """Parse the interior of a List<vector|symmTensor|tensor> body, i.e. a
    sequence of "(a b c ...)" tuples with no nesting inside a tuple, into an
    (N, ncomp) float array."""
    tuples = re.findall(r"\(([^()]*)\)", inner)
    return np.array([[float(x) for x in t.split()] for t in tuples], dtype=float)


# --------------------------------------------------------------------------- #
# read_field / write_field
# --------------------------------------------------------------------------- #

def read_field(path, n_cells: Optional[int] = None) -> FoamField:
    """Read an ASCII OpenFOAM volField file.

    Parameters
    ----------
    path : path to the field file (e.g. ".../6000/U")
    n_cells : if the field's internalField is `uniform`, and n_cells is
        given, the returned `values` array is broadcast to (n_cells, ...).
        If the field is `nonuniform`, n_cells is ignored (the count is read
        from the file itself and is authoritative).
    """
    path = Path(path)
    text = path.read_text()

    m = re.search(r"\bclass\s+(\S+?)\s*;", text)
    if not m:
        raise ValueError(f"{path}: could not find 'class' entry in FoamFile header")
    class_name = m.group(1)

    m = re.search(r'\blocation\s+"([^"]*)"\s*;', text)
    location = m.group(1) if m else ""

    m = re.search(r"\bobject\s+(\S+?)\s*;", text)
    name = m.group(1) if m else path.name

    m = re.search(r"\bdimensions\s+\[([^\]]*)\]\s*;", text)
    if not m:
        raise ValueError(f"{path}: could not find 'dimensions' entry")
    dims = []
    for tok in m.group(1).split():
        v = float(tok)
        dims.append(int(v) if v.is_integer() else v)
    dimensions = tuple(dims)

    m = re.search(r"internalField\s+(uniform|nonuniform)\s+", text)
    if not m:
        raise ValueError(f"{path}: could not find 'internalField' entry")
    kind = m.group(1)
    after = m.end()

    if kind == "uniform":
        m2 = re.match(r"\s*(\(.*?\)|[^;]+?)\s*;", text[after:], re.S)
        if not m2:
            raise ValueError(f"{path}: malformed uniform internalField")
        raw = m2.group(1).strip()
        if raw.startswith("("):
            vals = np.array([float(x) for x in raw[1:-1].split()], dtype=float)
            values = vals.reshape(1, -1)
        else:
            values = np.array([float(raw)], dtype=float)
        is_uniform = True
        n = 1
        if n_cells is not None:
            if values.ndim == 1:
                values = np.full(n_cells, values[0])
            else:
                values = np.tile(values, (n_cells, 1))
            n = n_cells
    else:
        m2 = re.match(r"List<(\w+)>\s*(\d+)\s*\(", text[after:])
        if not m2:
            raise ValueError(f"{path}: malformed nonuniform internalField header")
        list_type = m2.group(1)
        count = int(m2.group(2))
        open_idx = after + m2.end() - 1  # index of the '(' just matched
        close_idx = _find_matching_paren(text, open_idx)
        inner = text[open_idx + 1:close_idx]
        ncomp = _NCOMP.get(list_type)
        if ncomp is None:
            raise ValueError(f"{path}: unsupported List<{list_type}>")
        if ncomp == 1:
            values = np.array([float(x) for x in inner.split()], dtype=float)
        else:
            values = _parse_flat_tuple_list(inner)
        if values.shape[0] != count:
            raise ValueError(
                f"{path}: internalField declares {count} entries but parsed "
                f"{values.shape[0]}"
            )
        is_uniform = False
        n = count

    m = re.search(r"\bboundaryField\b", text)
    if not m:
        raise ValueError(f"{path}: could not find 'boundaryField' block")
    brace_idx = text.index("{", m.start())
    brace_end = _find_matching_brace(text, brace_idx)
    boundary_text = text[m.start():brace_end + 1]

    return FoamField(
        name=name,
        class_name=class_name,
        location=location,
        dimensions=dimensions,
        values=values,
        is_uniform=is_uniform,
        n_cells=n,
        boundary_text=boundary_text,
    )


_HEADER_TEMPLATE = """\
/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Written by fiml.io                              |
|   \\\\  /    A nd           |                                                 |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {class_name};
    location    "{location}";
    object      {name};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [{dims}];

internalField   nonuniform List<{list_type}>
{n}
(
{body}
)
;

"""


def write_field(
    path,
    name: str,
    values: np.ndarray,
    boundary_text: str,
    dimensions,
    class_name: str,
    location: str,
) -> None:
    """Write `values` as an ASCII OpenFOAM nonuniform field, at 12
    significant digits, followed by `boundary_text` verbatim.

    `values` must be shape (N,) for a scalar field or (N, ncomp) for
    vector/symmTensor/tensor, with ncomp matching `class_name`.
    """
    values = np.asarray(values, dtype=float)
    list_type = _CLASS_TO_TOKEN.get(class_name)
    if list_type is None:
        raise ValueError(f"unsupported class_name {class_name!r}")
    ncomp = _NCOMP[list_type]

    if ncomp == 1:
        if values.ndim != 1:
            raise ValueError(f"scalar field {name!r} needs a 1-D values array")
        n = values.shape[0]
        body_lines = [f"{v:.12g}" for v in values]
    else:
        if values.ndim != 2 or values.shape[1] != ncomp:
            raise ValueError(
                f"field {name!r} of class {class_name!r} needs shape (N, {ncomp}), "
                f"got {values.shape}"
            )
        n = values.shape[0]
        body_lines = [
            "(" + " ".join(f"{x:.12g}" for x in row) + ")" for row in values
        ]

    dims_str = " ".join(
        str(d) if float(d).is_integer() else f"{d:.12g}" for d in dimensions
    )

    header = _HEADER_TEMPLATE.format(
        class_name=class_name,
        location=location,
        name=name,
        dims=dims_str,
        list_type=list_type,
        n=n,
        body="\n".join(body_lines),
    )

    footer = "\n\n// ************************************************************************* //\n"

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(header)
        f.write(boundary_text.rstrip())
        f.write("\n")
        f.write(footer)


# --------------------------------------------------------------------------- #
# Mesh / geometry helpers
# --------------------------------------------------------------------------- #

def _run_openfoam(cmd: str, cwd=None, timeout=300) -> subprocess.CompletedProcess:
    """Run a shell command with the OpenFOAM environment sourced, through bash."""
    root = os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2]))
    full = f"source {root}/env/activate.sh >/dev/null 2>&1 && {cmd}"
    return subprocess.run(
        ["bash", "-lc", full],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _cache_dir(case) -> Path:
    d = Path(case) / ".fiml_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_cell_centres(case, force: bool = False) -> np.ndarray:
    """(N, 3) cell-centre coordinates, from `postProcess -func writeCellCentres`,
    cached as `<case>/.fiml_cache/cellCentres.npy`."""
    case = Path(case)
    cache = _cache_dir(case) / "cellCentres.npy"
    if cache.exists() and not force:
        return np.load(cache)

    time0 = case / "0"
    made_C = time0 / "C"
    pre_existing = made_C.exists()
    result = _run_openfoam(
        "postProcess -case . -time 0 -func writeCellCentres", cwd=case
    )
    if result.returncode != 0 or not made_C.exists():
        raise RuntimeError(
            f"writeCellCentres failed for {case}:\n{result.stdout}\n{result.stderr}"
        )
    field = read_field(made_C)
    centres = field.values
    np.save(cache, centres)
    if not pre_existing:
        made_C.unlink()
    return centres


def read_cell_volumes(case, force: bool = False) -> np.ndarray:
    """(N,) cell volumes, from `postProcess -func writeCellVolumes`, cached
    as `<case>/.fiml_cache/cellVolumes.npy`."""
    case = Path(case)
    cache = _cache_dir(case) / "cellVolumes.npy"
    if cache.exists() and not force:
        return np.load(cache)

    time0 = case / "0"
    made_V = time0 / "V"
    pre_existing = made_V.exists()
    result = _run_openfoam(
        "postProcess -case . -time 0 -func writeCellVolumes", cwd=case
    )
    if result.returncode != 0 or not made_V.exists():
        raise RuntimeError(
            f"writeCellVolumes failed for {case}:\n{result.stdout}\n{result.stderr}"
        )
    field = read_field(made_V)
    volumes = field.values
    np.save(cache, volumes)
    if not pre_existing:
        made_V.unlink()
    return volumes


def read_boundary(case) -> Dict[str, dict]:
    """Parse constant/polyMesh/boundary into {patch_name: {type, nFaces,
    startFace, ...other raw key/value entries}}."""
    path = Path(case) / "constant" / "polyMesh" / "boundary"
    text = path.read_text()

    # Skip past the FoamFile header dict.
    m = re.search(r"\}\s*\n\s*//.*?\n", text, re.S)
    body = text[m.end():] if m else text

    # Find the "N ( patch { ... } patch { ... } ... )" list.
    m = re.search(r"\(", body)
    if not m:
        raise ValueError(f"{path}: could not find patch list")
    close = _find_matching_paren(body, m.start())
    inner = body[m.start() + 1:close]

    patches: Dict[str, dict] = {}
    for pm in re.finditer(r"(\w+)\s*\{", inner):
        pname = pm.group(1)
        brace_idx = pm.end() - 1
        brace_end = _find_matching_brace(inner, brace_idx)
        pbody = inner[brace_idx + 1:brace_end]
        entry: Dict[str, object] = {}
        for km in re.finditer(r"(\w+)\s+([^;]+);", pbody):
            key, val = km.group(1), km.group(2).strip()
            if key in ("nFaces", "startFace"):
                entry[key] = int(val)
            else:
                entry[key] = val
        patches[pname] = entry
    return patches


def _read_points(case) -> np.ndarray:
    path = Path(case) / "constant" / "polyMesh" / "points"
    text = path.read_text()
    m = re.search(r"\}\s*\n\s*//.*?\n\s*\n?\s*(\d+)\s*\n\s*\(", text, re.S)
    if not m:
        # fall back: any "<int>\n(" after the header
        m = re.search(r"\n(\d+)\s*\n\(", text)
    open_idx = text.index("(", m.end() - 1)
    close_idx = _find_matching_paren(text, open_idx)
    inner = text[open_idx + 1:close_idx]
    return _parse_flat_tuple_list(inner)


def _read_faces(case):
    """Return a list of numpy int arrays, one per face, of point indices,
    in global face order (matches boundary startFace/nFaces numbering)."""
    path = Path(case) / "constant" / "polyMesh" / "faces"
    text = path.read_text()
    m = re.search(r"\n(\d+)\s*\n\(", text)
    open_idx = text.index("(", m.end() - 1)
    close_idx = _find_matching_paren(text, open_idx)
    inner = text[open_idx + 1:close_idx]
    faces = []
    for fm in re.finditer(r"(\d+)\(([^()]*)\)", inner):
        idx = np.array([int(x) for x in fm.group(2).split()], dtype=int)
        faces.append(idx)
    return faces


def _face_centre_and_area(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """OpenFOAM's own face-centre/area-vector algorithm
    (primitiveMeshFaceCentresAndAreas.C): triangulate about an approximate
    centre and area-weight the triangle centroids. Exact for planar
    polygons, robust for slightly non-planar ones."""
    n = len(pts)
    if n < 3:
        raise ValueError("face needs at least 3 points")
    f_centre = pts.mean(axis=0)
    sum_n = np.zeros(3)
    sum_a = 0.0
    sum_ac = np.zeros(3)
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        nvec = np.cross(p1 - f_centre, p2 - f_centre)
        tri_area = np.linalg.norm(nvec)
        sum_n += nvec
        sum_a += tri_area
        sum_ac += tri_area * (f_centre + p1 + p2)
    if sum_a < 1e-30:
        return f_centre, np.zeros(3)
    centre = sum_ac / (3.0 * sum_a)
    area_vec = 0.5 * sum_n
    return centre, area_vec


def patch_face_geometry(case, patch: str) -> Tuple[np.ndarray, np.ndarray]:
    """Face centres (N,3) and face area vectors Sf (N,3) for the named patch,
    computed directly from constant/polyMesh (points + faces + boundary),
    in patch face order."""
    boundary = read_boundary(case)
    if patch not in boundary:
        raise KeyError(f"no patch {patch!r} in {case}; have {list(boundary)}")
    start = boundary[patch]["startFace"]
    nfaces = boundary[patch]["nFaces"]

    points = _read_points(case)
    faces = _read_faces(case)

    centres = np.zeros((nfaces, 3))
    areas = np.zeros((nfaces, 3))
    for i in range(nfaces):
        verts = faces[start + i]
        c, a = _face_centre_and_area(points[verts])
        centres[i] = c
        areas[i] = a
    return centres, areas


def read_face_centres(case, patch: str) -> np.ndarray:
    centres, _ = patch_face_geometry(case, patch)
    return centres


def read_owner(case) -> np.ndarray:
    """The polyMesh `owner` list: owner[face_id] = index of the cell that
    owns that face, in global face order (internal faces first, then
    boundary faces grouped by patch per constant/polyMesh/boundary)."""
    path = Path(case) / "constant" / "polyMesh" / "owner"
    text = path.read_text()
    m = re.search(r"\n(\d+)\s*\n\(", text)
    open_idx = text.index("(", m.end() - 1)
    close_idx = _find_matching_paren(text, open_idx)
    inner = text[open_idx + 1:close_idx]
    return np.array([int(x) for x in inner.split()], dtype=int)


def boundary_face_owner_cells(case, patch: str) -> np.ndarray:
    """Index, into the volume-field cell arrays, of the cell adjacent to
    each face of `patch`, in patch face order."""
    boundary = read_boundary(case)
    if patch not in boundary:
        raise KeyError(f"no patch {patch!r} in {case}; have {list(boundary)}")
    start = boundary[patch]["startFace"]
    nfaces = boundary[patch]["nFaces"]
    owner = read_owner(case)
    return owner[start:start + nfaces]


def read_patch_field_value(path, patch: str) -> np.ndarray:
    """Read the `value` entry of one patch's boundaryField sub-dictionary
    from a field file (e.g. the actual wallShearStress or yPlus values
    written on `bottomWall`, as opposed to the placeholder internalField)."""
    text = Path(path).read_text()
    m = re.search(r"\bboundaryField\b", text)
    if not m:
        raise ValueError(f"{path}: no boundaryField block")
    brace_idx = text.index("{", m.start())
    brace_end = _find_matching_brace(text, brace_idx)
    inner = text[brace_idx + 1:brace_end]

    pm = re.search(rf"\b{re.escape(patch)}\s*\{{", inner)
    if not pm:
        raise KeyError(f"{path}: no patch {patch!r} in boundaryField")
    p_brace = pm.end() - 1
    p_end = _find_matching_brace(inner, p_brace)
    pbody = inner[p_brace + 1:p_end]

    vm = re.search(r"\bvalue\s+(uniform|nonuniform)\s+", pbody)
    if not vm:
        raise ValueError(f"{path}: patch {patch!r} has no explicit 'value' entry")
    kind = vm.group(1)
    after = vm.end()
    if kind == "uniform":
        m2 = re.match(r"\s*(\(.*?\)|[^;]+?)\s*;", pbody[after:], re.S)
        raw = m2.group(1).strip()
        if raw.startswith("("):
            return np.array([float(x) for x in raw[1:-1].split()])
        return np.array([float(raw)])

    m2 = re.match(r"List<(\w+)>\s*(\d+)\s*\(", pbody[after:])
    if not m2:
        raise ValueError(f"{path}: malformed nonuniform value for patch {patch!r}")
    list_type = m2.group(1)
    count = int(m2.group(2))
    open_idx = after + m2.end() - 1
    close_idx = _find_matching_paren(pbody, open_idx)
    inner2 = pbody[open_idx + 1:close_idx]
    ncomp = _NCOMP[list_type]
    if ncomp == 1:
        values = np.array([float(x) for x in inner2.split()], dtype=float)
    else:
        values = _parse_flat_tuple_list(inner2)
    if values.shape[0] != count:
        raise ValueError(f"{path}: patch {patch!r} declares {count}, parsed {values.shape[0]}")
    return values


def latest_time(case) -> str:
    """Highest numeric time-directory name present in `case`."""
    case = Path(case)
    best = None
    best_name = None
    for entry in case.iterdir():
        if not entry.is_dir():
            continue
        nm = entry.name
        if nm in ("constant", "system") or nm.startswith("processor"):
            continue
        try:
            v = float(nm)
        except ValueError:
            continue
        if best is None or v > best:
            best = v
            best_name = nm
    if best_name is None:
        raise FileNotFoundError(f"no numeric time directory found in {case}")
    return best_name
