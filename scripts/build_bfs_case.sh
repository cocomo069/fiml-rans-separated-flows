#!/bin/bash
# Build cases/bfs/BFS, the backward-facing-step inversion baseline.
#
#   bash scripts/build_bfs_case.sh            # time from the steadiness verdict
#   TIME=2500 bash scripts/build_bfs_case.sh
#
# What it does, and why each step exists:
#   1. copies the matched-Reynolds-number level-3 verification case
#      (cases/verification/bfs_l3_re36k) into cases/bfs/BFS: polyMesh COPIED
#      (not linked, so the inversion case does not depend on the verification tree),
#      dictionaries, the 0/ fields and the time directory the steadiness tool
#      judged steady. The verification case is not modified.
#   2. writes 0/beta (uniform 1, boundaryField from the mesh) with
#      scripts/write_uniform_beta.py; the member and frozen solves take it as the
#      template for every beta field they write.
#   3. copies profiles.exp.dat, cf.exp.dat and cp.expnew.dat into reference/ and
#      checks each against data/sha256sums.txt, quoting the lines in a README.
#   4. writes yWall into the baseline time directory: one SpalartAllmarasBeta
#      iteration with writeFeatures on, in a scratch clone (the trick of
#      scripts/write_wall_distance.sh), because the step's features always use the
#      solver's meshWave distance. Only yWall is copied back.
#   5. writes grad(U), grad(p), grad(nuTilda) at the baseline time (postProcess).
#   6. caches cell centres and volumes, and writes case.json with U_ref from the
#      verification scorer's rule (fiml.metrics.bfs_inflow) and no member caps
#      (end_time and chained_end_time stay null until scripts/bfs_member_cap.py
#      measures them; the driver refuses to run while they are null).
#
# SAFETY: refuses to run when cases/bfs/BFS already holds a solution time directory
# unless FORCE=1. Starts one single-iteration simpleFoam only when at most five are
# running (core budget), at nice 19. No set -u / set -e.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1
die () { echo "BUILD FAILED: $*" >&2; exit 1; }

R=${R:-$FIML_ROOT}
SRC=${SRC:-$R/cases/verification/bfs_l3_re36k}
DST=${DST:-$R/cases/bfs/BFS}
STEADY_JSON=${STEADY_JSON:-$R/results/verification_bfs_l3_re36k_steadiness.json}
TOOLS=${TOOLS:-$R/tools}
PYSRC=${PYSRC:-$R/src}
SCRATCH=${SCRATCH:-$R/runs/bfs_build_walldist}
REFDATA=$R/data/raw/tmr/backstep_validation
OF="source $R/env/activate.sh >/dev/null 2>&1"
ML="source $R/env/activate_ml.sh >/dev/null 2>&1"

[ -d "$SRC" ] || die "no source case $SRC"
if [ -z "$TIME" ]; then
  TIME=$(python3 -c "
import json, sys
d = json.load(open('$STEADY_JSON'))
v = d['verdict']
if not v.get('steady'):
    sys.exit(1)
print(int(v['last_interval'][1]))
") || die "steadiness verdict in $STEADY_JSON is not steady; set TIME explicitly only with a reason"
fi
[ -f "$SRC/$TIME/U" ] || die "no $SRC/$TIME/U"
[ -f "$SRC/$TIME/wallShearStress" ] || die "no $SRC/$TIME/wallShearStress"
echo "[0] source $SRC, baseline time $TIME"

if [ -d "$DST" ] && ls "$DST" 2>/dev/null | grep -E '^[0-9.eE+-]+$' | grep -vqx "0"; then
  if [ "${FORCE:-0}" != "1" ]; then
    echo "REFUSING: $DST already holds solution time directories. Set FORCE=1 to rebuild." >&2
    exit 3
  fi
fi
rm -rf "$DST"
mkdir -p "$DST/constant" "$DST/0" "$DST/$TIME" "$DST/reference"

echo "[1] copy mesh, dictionaries, 0/ and $TIME/"
cp -r "$SRC/constant/polyMesh" "$DST/constant/polyMesh" || die "polyMesh"
cp "$SRC/constant/transportProperties" "$SRC/constant/turbulenceProperties" "$DST/constant/" || die "constant dicts"
cp -r "$SRC/system" "$DST/system" || die "system"
for f in U p nuTilda nut; do
  cp "$SRC/0/$f" "$DST/0/$f" || die "0/$f"
done
for f in U p nuTilda nut phi wallShearStress yPlus; do
  cp "$SRC/$TIME/$f" "$DST/$TIME/$f" || die "$TIME/$f"
done
[ -d "$SRC/$TIME/uniform" ] && cp -r "$SRC/$TIME/uniform" "$DST/$TIME/uniform"
cp "$SRC/log.simpleFoam" "$DST/log.simpleFoam.verification" 2>/dev/null

echo "[2] 0/beta"
python3 "$TOOLS/write_uniform_beta.py" "$DST" "$DST/0/beta" --location 0 || die "0/beta"

echo "[3] reference data"
{
  echo "Driver and Seegmiller (1985) backward-facing-step data, copied from"
  echo "data/raw/tmr/backstep_validation by scripts/build_bfs_case.sh on $(date -Is)."
  echo "Checksums, as recorded in data/sha256sums.txt and re-verified at copy time:"
} > "$DST/reference/README"
for f in profiles.exp.dat cf.exp.dat cp.expnew.dat; do
  cp "$REFDATA/$f" "$DST/reference/$f" || die "reference $f"
  want=$(grep "backstep_validation/$f\$" "$R/data/sha256sums.txt" | awk '{print $1}')
  got=$(sha256sum "$DST/reference/$f" | awk '{print $1}')
  [ -n "$want" ] && [ "$want" = "$got" ] || die "checksum mismatch for $f (want '$want', got '$got')"
  echo "  $want  tmr/backstep_validation/$f" >> "$DST/reference/README"
done

echo "[4] yWall by one SpalartAllmarasBeta iteration in $SCRATCH"
rm -rf "$SCRATCH"; mkdir -p "$SCRATCH/constant" "$SCRATCH/0"
cp -r "$DST/system" "$SCRATCH/system"
cp "$DST/constant/transportProperties" "$DST/constant/turbulenceProperties" "$SCRATCH/constant/"
ln -s "$DST/constant/polyMesh" "$SCRATCH/constant/polyMesh"
for f in U p nuTilda nut; do cp "$DST/$TIME/$f" "$SCRATCH/0/$f"; done
cp "$DST/0/beta" "$SCRATCH/0/beta"
( eval "$OF"; cd "$SCRATCH" && \
  foamDictionary system/controlDict -entry startFrom     -set startTime > /dev/null 2>&1 && \
  foamDictionary system/controlDict -entry startTime     -set 0         > /dev/null 2>&1 && \
  foamDictionary system/controlDict -entry endTime       -set 1         > /dev/null 2>&1 && \
  foamDictionary system/controlDict -entry writeInterval -set 1         > /dev/null 2>&1 && \
  foamDictionary constant/turbulenceProperties -entry RAS/RASModel -set SpalartAllmarasBeta > /dev/null 2>&1 && \
  foamDictionary constant/turbulenceProperties -entry RAS/SpalartAllmarasBetaCoeffs \
      -set "{ writeFeatures true; }" > /dev/null 2>&1 ) || die "scratch dictionary edits"
grep -q "SpalartAllmarasBeta;" "$SCRATCH/constant/turbulenceProperties" || die "RASModel edit did not land"
grep -qE "^endTime +1;" "$SCRATCH/system/controlDict" || die "endTime edit did not land"
while [ "$(pgrep -c -x simpleFoam)" -gt 5 ]; do
  echo "  six simpleFoam processes running; waiting"; sleep 30
done
( eval "$OF"; cd "$SCRATCH" && nice -n 19 simpleFoam -lib libSpalartAllmarasBeta.so > log.walldist 2>&1 )
[ -f "$SCRATCH/1/yWall" ] || { tail -20 "$SCRATCH/log.walldist"; die "no yWall produced"; }
cp "$SCRATCH/1/yWall" "$DST/$TIME/yWall"

echo "[5] gradients at $TIME"
for f in U p nuTilda; do
  ( eval "$OF"; cd "$DST" && nice -n 19 postProcess -func "grad($f)" -time "$TIME" > "log.grad_$f" 2>&1 )
  [ -f "$DST/$TIME/grad($f)" ] || { tail -10 "$DST/log.grad_$f"; die "grad($f)"; }
done

echo "[6] geometry caches and case.json"
( eval "$ML"; cd "$HOME" && PYTHONPATH="$PYSRC" FIML_ROOT="$R" python - "$DST" "$TIME" "$SRC" <<'PYEOF'
import json, re, sys
from pathlib import Path
import numpy as np
from fiml.io import read_cell_centres, read_cell_volumes, read_field
from fiml.metrics import bfs_inflow
from fiml.bfs import DEFAULT_WINDOW, wall_shear_sign
dst, time, src = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
C = read_cell_centres(dst)
V = read_cell_volumes(dst)
nu = float(re.search(r"nu\s+\[[^\]]*\]\s+([0-9.eE+-]+);",
                     (dst / "constant" / "transportProperties").read_text()).group(1))
U = read_field(dst / time / "U", n_cells=C.shape[0]).values
inf = bfs_inflow(C, U, nu)
sign = wall_shear_sign(dst, time)
if sign != -1.0:
    raise SystemExit("wallShearStress sign check returned %+.0f, -1 is required" % sign)
cfg = {
    "name": "BFS", "geometry": "bfs", "model": "SpalartAllmaras",
    "source": "%s at time %s (TMR level-3 grid, matched Re_H)" % (src, time),
    "nu": nu, "Ubar": 0.0, "h": 1.0, "Lx": float(C[:, 0].max() - C[:, 0].min()), "Ly": 9.0,
    "lower_wall_patch": "downstreamWall", "periodic_x": False,
    "u_ref": inf["U_ref_centre"], "u_ref_rule": "U_x at y = 5 H in the cell column nearest x = -4 H (scripts/score_verification.py, fiml.metrics.bfs_inflow)",
    "Re_H": inf["U_ref_centre"] / nu, "Re_theta_x_minus4": inf["Re_theta"],
    "reference_kind": "profiles", "window": DEFAULT_WINDOW,
    "baseline_time": time, "end_time": None, "chained_end_time": None, "timeout_s": None,
    "n_cells": int(C.shape[0]), "volume_sum": float(V.sum()),
}
(dst / "case.json").write_text(json.dumps(cfg, indent=2))
print(json.dumps(cfg, indent=2))
PYEOF
) || die "case.json"

echo "[7] verification"
for f in case.json 0/beta "$TIME/yWall" "$TIME/grad(U)" "$TIME/grad(p)" "$TIME/grad(nuTilda)" \
         reference/profiles.exp.dat reference/cf.exp.dat reference/cp.expnew.dat reference/README \
         .fiml_cache/cellCentres.npy .fiml_cache/cellVolumes.npy; do
  if [ -e "$DST/$f" ]; then echo "  present: $f"; else die "missing $f"; fi
done
echo "BUILT $DST (baseline time $TIME)"
