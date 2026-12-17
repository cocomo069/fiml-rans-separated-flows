#!/bin/bash
# tbnn_verify.sh: verification gates for the SpaRTA basis refactor and the kOmegaSSTTBNN library
#.
#
#   bash scripts/tbnn_verify.sh V0ref   M(1) consistent cold start with the CURRENT (unrefactored)
#                                     libkOmegaSSTSpaRTA.so, captured immediately before the refactor
#   bash scripts/tbnn_verify.sh V0      refactored library under its staging name:
#                                     (i) zero terms, 200 iterations cold: byte-identical to the stored
#                                         B_zero/200 and A_stock/200, residual lines identical;
#                                     (ii) M(1) consistent cold start: log identical, line for line, to
#                                          V0ref up to and including the divergence
#   bash scripts/tbnn_verify.sh V1      C++ basis, invariants, b_SST, g_n, b_TBNN against Python,
#                                     one iteration from A_stock/200, random fixed-seed network
#   bash scripts/tbnn_verify.sh V2      zero model (8.1): coupled, relax 0, 200 iterations cold, byte-identical
#                                     to A_stock/200 with identical residual lines
#   bash scripts/tbnn_verify.sh V4      Boussinesq network g = (-1, 0, 0): bDelta at iteration 1 on
#                                     limiter-inactive cells, and 200 iterations against a stock continuation
#   V3 (needs a converged SST baseline) and V5 (needs trained weights) are run by the orchestrator later.
#
# Rules: one solve at a time, nice 19, never while 6 simpleFoam processes run (waits instead).
# No set -u / set -e (the activation scripts die under them). Every gate writes its numbers into
# results/tbnn_verification.json through scripts/tbnn_compare.py and exits non-zero on failure.
# Cases are built under runs/tbnn_verify; nothing under runs/sparta_verification is modified.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
R=$FIML_ROOT
ROOT=${ROOT:-$R/runs/tbnn_verify}
SRC=$R/cases/periodic_hills/PH-Re10595
SRCTIME=8000
SPV=$R/runs/sparta_verification
ASTOCK=$SPV/A_stock
JSON=${JSON:-$R/results/tbnn_verification.json}
STAGING_LIB=${STAGING_LIB:-libkOmegaSSTSpaRTA_staging.so}
M1_BD='((1 2 0 24.94) (1 0 1 2.65) (2 0 0 2.96) (3 0 1 2.49) (3 0 0 20.05) (4 1 0 2.49) (4 0 0 14.93))'
M1_BR='((1 0 0 0.4))'

die() { echo "FATAL: $*"; exit 1; }
note() { echo "[$(date -Is)] $*"; }
mkdir -p "$ROOT" "$R/results" || die "mkdir line $LINENO"

# ---------------------------------------------------------------- environment helpers
pyml() {  # run python in the ML environment, in its own subshell
  ( cd "$HOME" && source "$R/env/activate_ml.sh" >/dev/null 2>&1 && python -u "$@" )
}
foam() {  # run an OpenFOAM command in its own subshell (cwd $HOME: no space in the path)
  ( cd "$HOME" && source "$R/env/activate.sh" >/dev/null 2>&1 && "$@" )
}
wait_core() {
  local n
  n=$(pgrep -c -x simpleFoam)
  while [ "$n" -ge 6 ]; do
    note "core budget: $n simpleFoam running, waiting"
    sleep 30
    n=$(pgrep -c -x simpleFoam)
  done
  note "core budget: $n simpleFoam running, starting"
}
solve() {  # $1 case dir
  local C=$1 T0 RC
  wait_core
  T0=$(date +%s)
  ( cd "$HOME" && source "$R/env/activate.sh" >/dev/null 2>&1 && \
    nice -n 19 simpleFoam -case "$C" > "$C/log.simpleFoam" 2>&1 )
  RC=$?
  note "$(basename "$C"): exit $RC, $(( $(date +%s) - T0 )) s, iterations $(grep -c '^Time =' "$C/log.simpleFoam"), fatal $(grep -cE 'FOAM FATAL|sigFpe::sigHandler' "$C/log.simpleFoam")"
  return 0
}

# ---------------------------------------------------------------- case construction
# Copied from scripts/sparta_bitwise_test.sh (the protocol behind the stored A_stock and B_zero results),
# parameterised by library, iteration count, write settings and initial state.
make_base() {  # $1 case dir
  local C=$1
  rm -rf "$C"
  mkdir -p "$C/0" "$C/constant" "$C/system" || die "mkdir line $LINENO"
  cp -r "$SRC/constant/polyMesh" "$C/constant/" || die "cp mesh line $LINENO"
  cp "$SRC/constant/transportProperties" "$C/constant/" || die "cp transport line $LINENO"
  cp "$SRC/system/fvOptions" "$SRC/system/fvSolution" "$C/system/" || die "cp system line $LINENO"
  [ -f "$SRC/case.json" ] && cp "$SRC/case.json" "$C/case.json"
  [ -d "$SRC/reference" ] && ln -s "$(readlink -f "$SRC/reference")" "$C/reference"
  sed -e "s/div(phi,omega)  bounded Gauss limitedLinear 1;/div(phi,omega)  bounded Gauss limitedLinear 1;\n    div(nonlinearStress) Gauss linear;/" \
      "$SRC/system/fvSchemes" > "$C/system/fvSchemes"
  grep -q "div(nonlinearStress)" "$C/system/fvSchemes" || die "div(nonlinearStress) scheme not added"
  python3 - "$C/system/fvSolution" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
s2 = re.sub(r"\n\s*residualControl\s*\{[^}]*\}", "\n", s)
open(p, "w").write(s2)
PY
}

cold_fields() {  # $1 case dir: SA U p nut from PH-Re10595/8000, k 1e-3, omega 1 (the A_stock protocol)
  local C=$1 F DIM VAL WALL
  cp "$SRC/$SRCTIME/U" "$SRC/$SRCTIME/p" "$C/0/" || die "cp U p line $LINENO"
  cp "$SRC/$SRCTIME/nut" "$C/0/nut" 2>/dev/null || cp "$SRC/0/nut" "$C/0/nut"
  for F in k omega; do
    if [ $F = k ]; then DIM="[0 2 -2 0 0 0 0]"; VAL=1e-3; WALL="fixedValue;\n        value           uniform 0;"
    else DIM="[0 0 -1 0 0 0 0]"; VAL=1; WALL="omegaWallFunction;\n        value           uniform 1;"; fi
    printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volScalarField;\n    object      %s;\n}\n\ndimensions      %s;\n\ninternalField   uniform %s;\n\nboundaryField\n{\n    bottomWall\n    {\n        type            %b\n    }\n    topWall\n    {\n        type            %b\n    }\n    inlet\n    {\n        type            cyclic;\n    }\n    outlet\n    {\n        type            cyclic;\n    }\n    defaultFaces\n    {\n        type            empty;\n    }\n}\n' "$F" "$DIM" "$VAL" "$WALL" "$WALL" > "$C/0/$F"
  done
}

warm_fields() {  # $1 case dir: U p k omega nut phi from A_stock/200 (binary, precision 17)
  local C=$1 F
  [ -f "$ASTOCK/200/U" ] || die "no $ASTOCK/200"
  for F in U p k omega nut phi; do
    cp "$ASTOCK/200/$F" "$C/0/$F" || die "cp $F line $LINENO"
  done
}

control() {  # $1 case  $2 libs text  $3 endTime  $4 writeInterval  $5 purgeWrite  $6 format
  cat > "$1/system/controlDict" <<EOF
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}

libs            ($2);

application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         $3;
deltaT          1;
writeControl    timeStep;
writeInterval   $4;
purgeWrite      $5;
writeFormat     $6;
writePrecision  17;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable false;
EOF
}

turb() {  # $1 case  $2 RASModel  $3 coefficient block text (may be empty)
  printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      turbulenceProperties;\n}\n\nsimulationType  RAS;\n\nRAS\n{\n    RASModel        %s;\n    turbulence      on;\n    printCoeffs     on;\n%b\n}\n' "$2" "$3" > "$1/constant/turbulenceProperties"
}

tbnndict() {  # $1 case  $2 mode  $3 weights  $4 relax  $5 ramp  $6 freezeAfter  $7 clipRealizable  $8 writeFields
  # FoamFile header is mandatory for an IOdictionary
  cat > "$1/constant/tbnnDict" <<EOF
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      tbnnDict;
}

mode            $2;
weightsFile     "$3";
bFrozenField    bFrozen;
relax           $4;
rampIters       $5;
freezeAfter     $6;
clipRealizable  $7;
writeFields     $8;
EOF
}

to_ascii() {  # $1 case  $2 time: rewrite the fields of one time directory as ascii, precision 17 (exact)
  foam foamFormatConvert -case "$1" -time "$2" > "$1/log.foamFormatConvert.$2" 2>&1 || die "foamFormatConvert $1 $2"
}

grad_u() {  # $1 case  $2 time: OpenFOAM's own grad(U), the operator the solver uses
  foam postProcess -case "$1" -time "$2" -func "grad(U)" > "$1/log.gradU.$2" 2>&1
  [ -f "$1/$2/grad(U)" ] || die "grad(U) not written for $1 at $2"
}

cmp_py() { pyml "$R/scripts/tbnn_compare.py" --json "$JSON" "$@"; }

need_lib() {  # $1 library file name
  foam bash -c "test -f \"\$FOAM_USER_LIBBIN/$1\"" || die "library $1 not found in FOAM_USER_LIBBIN"
}

# ---------------------------------------------------------------- gates
gate=$1
case "$gate" in

V0ref)
  need_lib libkOmegaSSTSpaRTA.so
  C=$ROOT/V0_C_M1_ref
  make_base "$C"; cold_fields "$C"
  control "$C" '"libkOmegaSSTSpaRTA.so"' 200 200 0 binary
  turb "$C" kOmegaSSTSpaRTA "    kOmegaSSTSpaRTACoeffs\n    {\n        bDeltaTerms $M1_BD;\n        bRTerms $M1_BR;\n        productionConvention consistent;\n    }"
  foam bash -c 'md5sum "$FOAM_USER_LIBBIN/libkOmegaSSTSpaRTA.so"' > "$C/library.md5"
  solve "$C"
  cmp_py logs --gate V0ref --name ref_vs_stored_C_M1 --mode timeloop "$C/log.simpleFoam" "$SPV/C_M1_consistent/log.simpleFoam"
  ;;

V0)
  need_lib "$STAGING_LIB"
  [ -f "$ROOT/V0_C_M1_ref/log.simpleFoam" ] || die "run V0ref first"
  B=$ROOT/V0_B_zero_staging
  make_base "$B"; cold_fields "$B"
  control "$B" "\"$STAGING_LIB\"" 200 200 0 binary
  turb "$B" kOmegaSSTSpaRTA "    kOmegaSSTSpaRTACoeffs\n    {\n        bDeltaTerms ();\n        bRTerms ();\n        productionConvention consistent;\n    }"
  solve "$B"
  C=$ROOT/V0_C_M1_staging
  make_base "$C"; cold_fields "$C"
  control "$C" "\"$STAGING_LIB\"" 200 200 0 binary
  turb "$C" kOmegaSSTSpaRTA "    kOmegaSSTSpaRTACoeffs\n    {\n        bDeltaTerms $M1_BD;\n        bRTerms $M1_BR;\n        productionConvention consistent;\n    }"
  solve "$C"
  RC=0
  cmp_py bytes --gate V0 --name B_zero_staging_vs_stored_B_zero "$B/200" "$SPV/B_zero/200" U p k omega nut || RC=1
  cmp_py bytes --gate V0 --name B_zero_staging_vs_A_stock "$B/200" "$ASTOCK/200" U p k omega nut || RC=1
  cmp_py logs --gate V0 --name B_zero_staging_vs_stored_B_zero_residuals --mode residual "$B/log.simpleFoam" "$SPV/B_zero/log.simpleFoam" || RC=1
  cmp_py logs --gate V0 --name C_M1_staging_vs_ref --mode timeloop "$C/log.simpleFoam" "$ROOT/V0_C_M1_ref/log.simpleFoam" || RC=1
  cmp_py verdict --gate V0 --rc $RC
  exit $RC
  ;;

V1)
  need_lib libkOmegaSSTTBNN.so
  C=$ROOT/V1_basis
  W=$ROOT/weights_random_seed20260913.txt
  make_base "$C"; warm_fields "$C"
  control "$C" '"libkOmegaSSTTBNN.so"' 1 1 0 ascii
  turb "$C" kOmegaSSTTBNN ""
  to_ascii "$C" 0
  # A fixed-seed random network whose input standardisation and basis scales are measured on the
  # start state (as training would measure them), so that the inputs span the clip and some but not
  # all cells reach the realizability box: every branch of the evaluator is exercised.
  grad_u "$C" 0
  pyml -c "
import sys; sys.path.insert(0, '$R/src')
import numpy as np
from fiml import tbnn
st = tbnn.state_arrays('$C', '0', '0')
b = tbnn.tensor_basis(st['G'], st['omega'])
z = tbnn.standardisation(b['I1'], b['I2'], np.stack([b['T1'], b['T2'], b['T3']], 1))
print('random network: mu', z['mu'], 'sigma', z['sigma'], 's', z['s'])
tbnn.write_random_weights('$W', seed=20260913, mu=z['mu'], sigma=z['sigma'], s=z['s'])
" || die "random weights"
  rm -f "$C/0/grad(U)" "$C/log.gradU.0"
  tbnndict "$C" coupled "$W" 1 1 0 yes yes
  solve "$C"
  grad_u "$C" 1
  cmp_py v1 --gate V1 --case "$C" --weights "$W"
  exit $?
  ;;

V2)
  need_lib libkOmegaSSTTBNN.so
  C=$ROOT/V2_zero_relax0
  W=$ROOT/weights_random_seed20260913.txt
  [ -f "$W" ] || pyml -c "import sys; sys.path.insert(0, '$R/src'); from fiml.tbnn import write_random_weights; write_random_weights('$W', seed=20260913)"
  make_base "$C"; cold_fields "$C"
  control "$C" '"libkOmegaSSTTBNN.so"' 200 200 0 binary
  turb "$C" kOmegaSSTTBNN ""
  tbnndict "$C" coupled "$W" 0 1 0 yes no
  solve "$C"
  RC=0
  cmp_py bytes --gate V2 --name V2_vs_A_stock "$C/200" "$ASTOCK/200" U p k omega nut || RC=1
  cmp_py logs --gate V2 --name V2_vs_A_stock_residuals --mode residual "$C/log.simpleFoam" "$ASTOCK/log.simpleFoam" || RC=1
  cmp_py verdict --gate V2 --rc $RC
  exit $RC
  ;;

V4)
  need_lib libkOmegaSSTTBNN.so
  W=$ROOT/weights_boussinesq.txt
  pyml -c "import sys; sys.path.insert(0, '$R/src'); from fiml.tbnn import write_boussinesq_weights; write_boussinesq_weights('$W')" || die "boussinesq weights"
  # (a) one iteration, fields written, for bDelta at iteration 1
  A=$ROOT/V4_it1
  make_base "$A"; warm_fields "$A"
  control "$A" '"libkOmegaSSTTBNN.so"' 1 1 0 ascii
  turb "$A" kOmegaSSTTBNN ""
  tbnndict "$A" coupled "$W" 1 1 0 no yes
  to_ascii "$A" 0
  solve "$A"
  grad_u "$A" 1
  # (b) stock k-omega SST continued 200 iterations from the same state
  S=$ROOT/V4_stock_cont
  make_base "$S"; warm_fields "$S"
  control "$S" '' 200 25 8 ascii
  turb "$S" kOmegaSST ""
  solve "$S"
  # (c) the Boussinesq network, 200 iterations, eight snapshots kept (also the table dry-run input)
  B=$ROOT/V4_coupled200
  make_base "$B"; warm_fields "$B"
  control "$B" '"libkOmegaSSTTBNN.so"' 200 25 8 ascii
  turb "$B" kOmegaSSTTBNN ""
  tbnndict "$B" coupled "$W" 1 1 0 no yes
  solve "$B"
  cmp_py v4 --gate V4 --it1 "$A" --stock "$S" --run "$B"
  exit $?
  ;;

V3)
  # bFrozen = b_SST from the converged, steady SST field, 200 iterations in mode frozen, relax 1,
  # ramp 1, against stock SST continued 200 iterations from the same state. Both runs start from a copy of
  # the baseline time directory (fields, phi and the momentum-source state in uniform/), keep its time value,
  # and differ only in the turbulence model entry, the library and the frozen field.
  need_lib libkOmegaSSTTBNN.so
  BASE=${V3_BASE:-$R/cases/periodic_hills/PH-a10_SST}
  BT=${V3_TIME:-7000}
  END=$(( BT + 200 ))
  [ -f "$BASE/$BT/U" ] || die "no $BASE/$BT"
  mk3() {  # $1 case dir  $2 libs text
    local C=$1
    rm -rf "$C"
    mkdir -p "$C/constant" "$C/system" || die "mkdir line $LINENO"
    cp -r "$BASE/constant/polyMesh" "$C/constant/" || die "cp mesh line $LINENO"
    cp "$BASE/constant/transportProperties" "$C/constant/" || die "cp transport line $LINENO"
    cp "$BASE/system/fvSchemes" "$BASE/system/fvSolution" "$BASE/system/fvOptions" "$C/system/" || die "cp system line $LINENO"
    [ -f "$BASE/case.json" ] && cp "$BASE/case.json" "$C/"
    [ -e "$BASE/reference" ] && ln -s "$(readlink -f "$BASE/reference")" "$C/reference"
    grep -q "div(nonlinearStress)" "$C/system/fvSchemes" || die "no div(nonlinearStress) scheme in $BASE"
    grep -q "residualControl" "$C/system/fvSolution" && die "residualControl present in $BASE/system/fvSolution"
    cp -r "$BASE/$BT" "$C/$BT" || die "cp time line $LINENO"
    control "$C" "$2" "$END" 50 0 ascii
    sed -i -e "s/^startTime .*/startTime       $BT;/" "$C/system/controlDict"
    grep -q "^startTime       $BT;" "$C/system/controlDict" || die "startTime not set"
  }
  S=$ROOT/V3_stock_cont
  mk3 "$S" ''
  turb "$S" kOmegaSST ""
  F=$ROOT/V3_frozen_bSST
  mk3 "$F" '"libkOmegaSSTTBNN.so"'
  turb "$F" kOmegaSSTTBNN ""
  tbnndict "$F" frozen "unused-in-frozen-mode" 1 1 0 yes yes
  grad_u "$F" "$BT"
  pyml -c "
import sys; sys.path.insert(0, '$R/src')
from fiml import tbnn
st = tbnn.state_arrays('$F', '$BT', '$BT')
b = tbnn.b_sst(st['G'], st['nut'], st['k'])
p = tbnn.write_bfrozen('$F', '$BT', b)
print('bFrozen = bSST written to', p, 'max |b|', abs(b).max())
" || die "bFrozen"
  rm -f "$F/$BT/grad(U)" "$F/log.gradU.$BT"
  solve "$S"
  solve "$F"
  cmp_py v3 --gate V3 --stock "$S" --run "$F" --start "$BT"
  exit $?
  ;;

*)
  echo "usage: $0 V0ref|V0|V1|V2|V3|V4"; exit 2 ;;
esac
