#!/usr/bin/env bash
# Build a NASA TMR verification case end to end, reproducibly.
#
#   bash scripts/build_verification_case.sh flatplate
#   bash scripts/build_verification_case.sh bfs l3
#   bash scripts/build_verification_case.sh bfs l2
#
# Chain, and why each step exists:
#   1. constant/ and system/ dictionaries      plot3dToFoam needs a controlDict
#   2. p2d_to_p3d.py                            plot3dToFoam silently misreads the
#                                               TMR 2-D PLOT3D layout (degenerate
#                                               274-point mesh, exit 0); a 3-D
#                                               one-cell-thick file it reads correctly
#   3. plot3dToFoam -noBlank                    merges coincident block-edge points
#   4. split_patches.py                         names patches by face-centre geometry
#                                               and asserts every face is claimed once
#   5. topoSet, createPatch -overwrite
#   6. 0/ fields                                AFTER createPatch, which edits any
#                                               existing 0/ fields
#   7. checkMesh gate                           the only failed check allowed is high
#                                               aspect ratio, inherent to a
#                                               wall-resolved grid extruded 0.1 in z
#
# OpenFOAM and python run in separate subshells: activating the python env takes
# OpenFOAM off PATH, and this project has hit that three times.
#
# SAFETY: refuses to rebuild a case that already holds a solution (any time
# directory other than 0) unless FORCE=1. The hill case builder's rmtree once came
# close to deleting converged baselines; a verification solve is not re-run cheaply
# either.

# No `set -u` and no `set -e`. Sourcing the micromamba / OpenFOAM activation
# scripts under either one kills the shell silently: the activation scripts read
# unset variables and return nonzero internally, and with their output sent to
# /dev/null nothing is printed. The first version of this script had `set -u` and
# stopped dead after step 1 on all three cases with no message. Failures are
# instead reported explicitly per step by `die`.
FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
die () { echo "BUILD FAILED at step: $*" >&2; exit 1; }
cd "$HOME" || die "cd HOME"

KIND=${1:?kind: flatplate or bfs}
LEVEL=${2:-l3}
R=$FIML_ROOT
T=$R/data/raw/tmr
OF="source $R/env/activate.sh >/dev/null 2>&1"
ML="source $R/env/activate_ml.sh >/dev/null 2>&1"

case "$KIND" in
  flatplate) G=$T/flatplate_grids/flatplate_clust2_2levelsdown_137x97.p2dfmt; NAME=flatplate; PKIND=flatplate ;;
  bfs)
    case "$LEVEL" in
      l3) G=$T/backstep_grids/backstep5_3levdn.p2dfmt ;;
      l2) G=$T/backstep_grids/backstep5_2levdn.p2dfmt ;;
      *) echo "bfs level must be l3 or l2" >&2; exit 2 ;;
    esac
    NAME=bfs_$LEVEL; PKIND=bfs ;;
  *) echo "kind must be flatplate or bfs" >&2; exit 2 ;;
esac

C=$R/cases/verification/$NAME

if [ -d "$C" ] && ls "$C" 2>/dev/null | grep -qE "^[0-9.eE+-]+$" \
   && ls "$C" | grep -E "^[0-9.eE+-]+$" | grep -vqx "0"; then
  if [ "${FORCE:-0}" != "1" ]; then
    echo "REFUSING: $C already holds solution time directories. Set FORCE=1 to rebuild." >&2
    exit 3
  fi
fi

rm -rf "$C"
mkdir -p "$C"
echo "[1] dictionaries"
( eval "$ML"; python -u $R/scripts/write_verification_dicts.py "$C" "$PKIND" --part system ) || die "line $LINENO"
echo "[2] 2-D PLOT3D -> 3-D"
( eval "$ML"; python -u $R/scripts/p2d_to_p3d.py "$G" "$C/grid.p3d" --thickness 0.1 ) || die "line $LINENO"
echo "[3] plot3dToFoam"
( eval "$OF"; cd "$C" && plot3dToFoam -noBlank grid.p3d > log.plot3dToFoam 2>&1 ) || { tail -20 "$C/log.plot3dToFoam"; exit 1; }
grep -E "Merged" "$C/log.plot3dToFoam"
echo "[4] geometric patch split"
( eval "$ML"; python -u $R/scripts/split_patches.py "$C" "$PKIND" --thickness 0.1 ) || die "line $LINENO"
echo "[5] topoSet + createPatch"
( eval "$OF"; cd "$C" && topoSet > log.topoSet 2>&1 && createPatch -overwrite > log.createPatch 2>&1 ) \
  || { tail -20 "$C/log.topoSet" "$C/log.createPatch"; exit 1; }
rm -f "$C/grid.p3d"
echo "[6] 0/ fields"
( eval "$ML"; python -u $R/scripts/write_verification_dicts.py "$C" "$PKIND" --part fields ) || die "line $LINENO"
echo "[7] checkMesh gate"
( eval "$OF"; cd "$C" && checkMesh > log.checkMesh 2>&1 )
grep -E "^\s+cells:|Failed [0-9]+ mesh|\*\*\*|Mesh OK" "$C/log.checkMesh"
bad=$(grep -E "^\s*\*\*\*" "$C/log.checkMesh" | grep -viE "aspect ratio" | wc -l)
if [ "$bad" -ne 0 ]; then
  echo "MESH GATE FAILED: checks other than aspect ratio failed" >&2
  exit 1
fi
echo "BUILT $C"
