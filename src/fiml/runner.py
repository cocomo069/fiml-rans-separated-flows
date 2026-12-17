"""
fiml.runner -- drive simpleFoam (single case and batches) and clone case
directories for restarts/inversions.

Every solve is a subprocess launched through `bash -lc "source
$FIML_ROOT/env/activate.sh && exec taskset -c <core> simpleFoam -case
<dir>"`, so the OpenFOAM environment is picked up exactly the way a human
would from a shell, and the process is pinned to one core (each member solve
is a serial run, and concurrency is capped by the worker count).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

FIML_ROOT = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[2])))

_RESIDUAL_RE = re.compile(
    r"Solving for (\w+), Initial residual = ([^,]+), Final residual = ([^,]+), "
    r"No Iterations (\d+)"
)
_CONTINUITY_RE = re.compile(
    r"time step continuity errors\s*:\s*sum local = ([^,]+), "
    r"global = ([^,]+), cumulative = ([^\s]+)"
)
_TIME_RE = re.compile(r"^Time = ([0-9.eE+-]+)\s*$", re.M)
_CONVERGED_RE = re.compile(r"[Ss]olution converged")
_FATAL_RE = re.compile(r"FOAM FATAL")
_BOUNDING_RE = re.compile(r"[Bb]ounding ")
_NONFINITE_RESIDUAL_RE = re.compile(
    r"Initial residual = (nan|-nan|inf|-inf)", re.IGNORECASE
)


def _to_float(text: str) -> Optional[float]:
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        return None


@dataclass
class RunResult:
    converged: bool
    diverged: bool
    iterations: int
    wall_time: float
    final_residuals: Dict[str, float] = field(default_factory=dict)
    exit_code: int = 0
    log_path: str = ""
    case_dir: str = ""


def _parse_log(text: str) -> Dict[str, object]:
    final_residuals: Dict[str, float] = {}
    for m in _RESIDUAL_RE.finditer(text):
        name, initial, _final, _n = m.groups()
        v = _to_float(initial)
        if v is not None:
            final_residuals[name] = v

    continuity_error = None
    for m in _CONTINUITY_RE.finditer(text):
        v = _to_float(m.group(1))
        if v is not None:
            continuity_error = v

    iterations = 0
    times = _TIME_RE.findall(text)
    for t in reversed(times):
        v = _to_float(t)
        if v is not None:
            iterations = int(v)
            break

    n_bounding = len(_BOUNDING_RE.findall(text))
    has_fatal = bool(_FATAL_RE.search(text))
    has_nonfinite = bool(_NONFINITE_RESIDUAL_RE.search(text))
    reported_converged = bool(_CONVERGED_RE.search(text))

    return dict(
        final_residuals=final_residuals,
        continuity_error=continuity_error,
        iterations=iterations,
        n_bounding=n_bounding,
        has_fatal=has_fatal,
        has_nonfinite=has_nonfinite,
        reported_converged=reported_converged,
    )



def physical_core_cpus():
    """One logical CPU per physical core, in a stable order.

    Read from `/sys/devices/system/cpu/cpu*/topology/core_id` so it is correct on
    any machine rather than assuming a numbering. On this host (i7-8850H, 6 cores,
    hyperthreaded, interleaved numbering) it returns [0, 2, 4, 6, 8, 10].

    Pinning two solvers to two hyperthreads of the SAME physical core roughly
    halves each one's rate, so a batch that thinks it is using four cores while
    actually using two is silently paying a large factor. See
    `scripts/cpu_scaling_test.sh` for the measurement.
    """
    seen, out = set(), []
    base = "/sys/devices/system/cpu"
    try:
        cpus = sorted(
            (int(d[3:]) for d in os.listdir(base)
             if d.startswith("cpu") and d[3:].isdigit()),
        )
        for c in cpus:
            f = os.path.join(base, "cpu%d" % c, "topology", "core_id")
            if not os.path.exists(f):
                continue
            core = open(f).read().strip()
            if core not in seen:
                seen.add(core)
                out.append(c)
    except OSError:
        pass
    return out or list(range(os.cpu_count() or 1))


PHYSICAL_CPUS = physical_core_cpus()

def run_case(
    case_dir,
    core_id: Optional[int] = None,
    timeout_s: int = 1800,
    extra_libs: Sequence[str] = (),
) -> RunResult:
    """Run `simpleFoam` on `case_dir`, capture `log.simpleFoam`, and classify
    the outcome.

    converged: SIMPLE reported convergence (residualControl satisfied), OR
        the run reached its endTime with continuity error under 1e-5 and no
        divergence.
    diverged: a non-finite residual appeared, the process exited nonzero, or
        more than 1000 "bounding ..." warnings were printed.
    """
    case_dir = str(case_dir)
    log_path = os.path.join(case_dir, "log.simpleFoam")

    lib_flag = ""
    if extra_libs:
        lib_flag = " " + " ".join(f'-lib "{lib}"' for lib in extra_libs)
    taskset = f"taskset -c {core_id} " if core_id is not None else ""
    inner = f'exec {taskset}simpleFoam -case "{case_dir}"{lib_flag}'
    cmd = f"source {FIML_ROOT}/env/activate.sh >/dev/null 2>&1 && {inner}"

    t0 = time.perf_counter()
    timed_out = False
    try:
        with open(log_path, "w") as logf:
            proc = subprocess.run(
                ["bash", "-lc", cmd],
                stdout=logf,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
            )
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        exit_code = -1
        timed_out = True
    wall_time = time.perf_counter() - t0

    text = ""
    if os.path.exists(log_path):
        with open(log_path, errors="replace") as f:
            text = f.read()

    parsed = _parse_log(text)

    diverged = bool(
        parsed["has_fatal"]
        or parsed["has_nonfinite"]
        or parsed["n_bounding"] > 1000
        or (exit_code != 0 and not timed_out)
    )

    converged = False
    if not diverged and not timed_out:
        if parsed["reported_converged"]:
            converged = True
        elif (
            exit_code == 0
            and parsed["continuity_error"] is not None
            and abs(parsed["continuity_error"]) < 1e-5
        ):
            converged = True

    return RunResult(
        converged=converged,
        diverged=diverged,
        iterations=parsed["iterations"],
        wall_time=wall_time,
        final_residuals=parsed["final_residuals"],
        exit_code=exit_code,
        log_path=log_path,
        case_dir=case_dir,
    )


def run_batch(
    case_dirs: Sequence,
    max_workers: int = 6,
    core_offset: int = 0,
    timeout_s: int = 1800,
    extra_libs: Sequence[str] = (),
) -> List[RunResult]:
    """Run `simpleFoam` on every case in `case_dirs` concurrently (subprocess
    work, so a ThreadPoolExecutor is correct: the GIL is idle while we wait
    on each subprocess), one core per worker, round-robin from
    `core_offset`. Results come back in the same order as `case_dirs`.

    `max_workers` must never exceed 6, one worker per physical core of the machine the
    campaigns were run on. The solver is memory-bandwidth bound (measured), so aggregate
    throughput is fairly flat in the worker count and giving cores back is cheap.
    """
    if max_workers > 6:
        raise ValueError("max_workers must not exceed 6, one per physical core")
    case_dirs = list(case_dirs)
    results: List[Optional[RunResult]] = [None] * len(case_dirs)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {}
        for i, cd in enumerate(case_dirs):
            # One logical CPU per PHYSICAL core. Never `core_offset + i`, which
            # on an interleaved topology puts two solvers on one physical core.
            core_id = PHYSICAL_CPUS[(core_offset + i) % len(PHYSICAL_CPUS)]
            fut = ex.submit(run_case, cd, core_id, timeout_s, extra_libs)
            futures[fut] = i
        for fut in as_completed(futures):
            i = futures[fut]
            results[i] = fut.result()
    return results  # type: ignore[return-value]


def _copy_path(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def clone_case(
    template,
    dest,
    link_mesh: bool = True,
    fields: Optional[Sequence[str]] = None,
    restart_time: Optional[str] = None,
) -> Path:
    """Clone an OpenFOAM case: copy `system/` and `constant/` (mesh
    symlinked by default, since it is the bulk of the bytes and this is
    meant to be done thousands of times), and seed `0/` either from the
    template's own `0/` or, for a warm restart, from one of its converged
    time directories.

    Parameters
    ----------
    fields : which field files to seed `0/` with; None copies every file
        present in the source time directory.
    restart_time : name of the time directory in `template` to seed `0/`
        from (e.g. "6000"); None uses `template/0`.
    """
    template = Path(template)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    dest_constant = dest / "constant"
    dest_constant.mkdir(exist_ok=True)
    for item in (template / "constant").iterdir():
        if item.name == "polyMesh":
            continue
        _copy_path(item, dest_constant / item.name)

    mesh_link = dest_constant / "polyMesh"
    mesh_src = (template / "constant" / "polyMesh").resolve()
    if mesh_link.exists() or mesh_link.is_symlink():
        if mesh_link.is_symlink() or mesh_link.is_dir():
            if mesh_link.is_symlink():
                mesh_link.unlink()
            else:
                shutil.rmtree(mesh_link)
    if link_mesh:
        os.symlink(mesh_src, mesh_link)
    else:
        shutil.copytree(mesh_src, mesh_link)

    shutil.copytree(template / "system", dest / "system", dirs_exist_ok=True)

    dest_zero = dest / "0"
    dest_zero.mkdir(exist_ok=True)
    src_time_dir = template / (str(restart_time) if restart_time is not None else "0")
    if fields is None:
        names = [p.name for p in src_time_dir.iterdir() if p.is_file()]
    else:
        names = list(fields)
    for name in names:
        src_file = src_time_dir / name
        if src_file.exists():
            shutil.copy2(src_file, dest_zero / name)

    return dest


def set_control_dict_end_time(case_dir, end_time, start_time=0, start_from="startTime") -> None:
    """Rewrite `system/controlDict`'s startTime/startFrom/endTime entries in
    place (used to run a short N-iteration check from a warm-started 0/),
    AND force `writeControl timeStep;` with `writeInterval` set to
    `end_time` itself, so the run writes its base solver fields exactly
    once, at the iteration this function was asked to stop at.

    Without the writeInterval fix, a case cloned from a long-running
    baseline inherits that baseline's own writeInterval (e.g. 8000, tuned
    for a multi-thousand-iteration convergence run): a short N-iteration
    restart/ensemble solve then writes NO base fields (U/p/nuTilda/nut/phi)
    at all at `end_time`, since N does not divide 8000. `wallShearStress`
    and `yPlus` (function objects with their own independent `writeControl
    onEnd`) still get written, so `<end_time>/` exists and looks like an
    ordinary time directory -- it is just missing every field anything
    downstream (`fiml.observe.ObservationOperator.extract`, `fiml.metrics`)
    actually reads. `run_case`'s own converged/diverged classification
    (residuals and continuity error) is entirely unaffected by this, so the
    solve reports success while silently producing no usable output. Found
    while verifying `fiml.eki.make_forward_fn`'s chained restarts against
    real OpenFOAM before trusting it with the twin campaign-gate run
; every current call site of this
    function (EKI ensemble members, the twin experiment's truth/frozen
    solves, `kl_physical_check.py`) is exactly this "bounded restart, read
    the final field" pattern, never a long from-scratch baseline build, so
    forcing a single write at `end_time` is correct everywhere it is used.
    """
    path = Path(case_dir) / "system" / "controlDict"
    text = path.read_text()
    text = re.sub(r"startFrom\s+\w+;", f"startFrom       {start_from};", text)
    text = re.sub(r"startTime\s+[0-9.eE+-]+;", f"startTime       {start_time};", text)
    text = re.sub(r"endTime\s+[0-9.eE+-]+;", f"endTime         {end_time};", text)
    # count=1 on purpose. controlDict holds three writeControl entries: the
    # top-level one and one inside each of the wallShearStress and yPlus
    # function objects, which are deliberately `onEnd`. An unbounded re.sub
    # rewrote all three, and since function objects carry no writeInterval of
    # their own (default 1), each then wrote a time directory on every single
    # SIMPLE iteration. Solver fields were unaffected, so nothing was wrong,
    # only wasteful: thousands of tiny directories and the I/O to create them,
    # on every ensemble member of every inversion iteration.
    text = re.sub(r"writeControl\s+\w+;", "writeControl    timeStep;", text, count=1)
    if not re.search(r"writeInterval\s+[0-9.eE+-]+;", text):
        raise RuntimeError(f"{path}: no writeInterval entry found to rewrite")
    # count=1 for the same reason. No function object currently carries a
    # writeInterval, but if one ever did it would be silently clobbered too.
    text = re.sub(r"writeInterval\s+[0-9.eE+-]+;", f"writeInterval   {end_time};", text, count=1)
    path.write_text(text)

    # Verify the edit actually landed (a dictionary edit whose result is
    # never checked is exactly the failure mode this
    # project has already been burned by once).
    check = path.read_text()
    if not re.search(rf"endTime\s+{end_time}\s*;", check):
        raise RuntimeError(f"{path}: endTime edit did not land as expected")
    if not re.search(rf"writeInterval\s+{end_time}\s*;", check):
        raise RuntimeError(f"{path}: writeInterval edit did not land as expected")
