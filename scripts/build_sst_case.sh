#!/bin/bash
# build_sst_case.sh: build a k-omega SST, kOmegaSSTSpaRTA or kOmegaSSTTBNN periodic-hill case from an SA case's mesh.
#
#   SRC=<SA case dir>  DST=<new case dir>  [START=<SA time dir, default latest>]
#   [MODEL=kOmegaSST | kOmegaSSTSpaRTA | kOmegaSSTTBNN]  [COEFFS=<file holding the <MODEL>Coeffs block>]
#   [INIT_FROM=<converged SST case dir: copies U p k omega nut from its latest time>]
#   [TBNNDICT=<tbnnDict file, required for kOmegaSSTTBNN, copied to constant/tbnnDict>]
#   [BFROZEN=<volSymmTensorField file, required when the tbnnDict says mode frozen, copied to 0/<bFrozenField>>]
#   [ENDTIME=20000] [WRITE=1000] [PURGE=0]
#
# Numerics are the campaign's (SA case fvSchemes/fvSolution, momentum source fvOptions), so SST, SpaRTA, TBNN and
# the FIML closure differ only in the turbulence model. residualControl is removed: steadiness is judged by
# snapshot comparison, not by residuals, as for the PH-Re10595 SA baseline.
# Libraries: kOmegaSST and kOmegaSSTSpaRTA load libkOmegaSSTSpaRTA.so (unchanged); kOmegaSSTTBNN loads
# libkOmegaSSTTBNN.so ALONE, because that library carries its own instance of the SpaRTA template and loading
# both into one process would let the dynamic linker mix template code from two builds.
# No set -u / set -e (activation scripts). Refuses to overwrite a case that already has solution times
# unless FORCE=1.
FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
die() { echo "FATAL: $*"; exit 1; }
[ -n "$SRC" ] && [ -n "$DST" ] || die "SRC and DST are required"
[ -d "$SRC/constant/polyMesh" ] || die "no mesh in $SRC"
MODEL=${MODEL:-kOmegaSST}
ENDTIME=${ENDTIME:-20000}
WRITE=${WRITE:-1000}
PURGE=${PURGE:-0}
if [ -d "$DST" ] && ls -d "$DST"/[1-9]* >/dev/null 2>&1 && [ "$FORCE" != 1 ]; then
  die "$DST already has solution times; set FORCE=1 to rebuild"
fi
if [ -z "$START" ]; then
  START=$(ls -d "$SRC"/[0-9]* | xargs -n1 basename | sort -g | tail -n 1)
fi
[ -f "$SRC/$START/U" ] || die "no $SRC/$START/U"

COEFFTEXT=""
BFNAME=""
case "$MODEL" in
  kOmegaSST)
    LIBS='"libkOmegaSSTSpaRTA.so"' ;;
  kOmegaSSTSpaRTA)
    [ -f "$COEFFS" ] || die "MODEL=kOmegaSSTSpaRTA needs COEFFS=<file>"
    COEFFTEXT=$(cat "$COEFFS")
    LIBS='"libkOmegaSSTSpaRTA.so"' ;;
  kOmegaSSTTBNN)
    [ -f "$TBNNDICT" ] || die "MODEL=kOmegaSSTTBNN needs TBNNDICT=<file>"
    grep -q "FoamFile" "$TBNNDICT" || die "$TBNNDICT has no FoamFile header (an IOdictionary needs one)"
    [ -n "$COEFFS" ] && { [ -f "$COEFFS" ] || die "no $COEFFS"; COEFFTEXT=$(cat "$COEFFS"); }
    if grep -Eq "^[[:space:]]*mode[[:space:]]+frozen[[:space:]]*;" "$TBNNDICT"; then
      BFNAME=$(sed -nE 's/^[[:space:]]*bFrozenField[[:space:]]+([A-Za-z0-9_:.]+)[[:space:]]*;.*/\1/p' "$TBNNDICT" | head -n 1)
      [ -n "$BFNAME" ] || die "$TBNNDICT: mode frozen needs a bFrozenField entry"
      [ -f "$BFROZEN" ] || die "mode frozen needs BFROZEN=<field file>"
    fi
    LIBS='"libkOmegaSSTTBNN.so"' ;;
  *)
    die "unknown MODEL=$MODEL" ;;
esac

rm -rf "$DST"
mkdir -p "$DST/0" "$DST/constant" "$DST/system" || die "mkdir line $LINENO"
cp -r "$SRC/constant/polyMesh" "$DST/constant/" || die "cp mesh line $LINENO"
cp "$SRC/constant/transportProperties" "$DST/constant/" || die "cp transport line $LINENO"
cp "$SRC/system/fvOptions" "$SRC/system/fvSolution" "$SRC/system/fvSchemes" "$DST/system/" || die "cp system line $LINENO"
# case metadata (hill height, crest bulk velocity) and the reference fields, so fiml.metrics
# and the campaign tools score an SST case exactly as they score the SA case it came from
[ -f "$SRC/case.json" ] && { cp "$SRC/case.json" "$DST/case.json" || die "cp case.json line $LINENO"; }
[ -d "$SRC/reference" ] && { ln -s "$(readlink -f "$SRC/reference")" "$DST/reference" || die "link reference line $LINENO"; }

if [ -n "$INIT_FROM" ]; then
  T=$(ls -d "$INIT_FROM"/[0-9]* | xargs -n1 basename | sort -g | tail -n 1)
  for F in U p k omega nut; do
    cp "$INIT_FROM/$T/$F" "$DST/0/$F" || die "cp $F from $INIT_FROM/$T line $LINENO"
  done
  echo "initial fields from $INIT_FROM/$T"
else
  cp "$SRC/$START/U" "$SRC/$START/p" "$DST/0/" || die "cp U p line $LINENO"
  cp "$SRC/0/nut" "$DST/0/nut" || die "cp nut line $LINENO"
  for F in k omega; do
    if [ $F = k ]; then DIM="[0 2 -2 0 0 0 0]"; VAL=1e-3; WALL="fixedValue;\n        value           uniform 0;"
    else DIM="[0 0 -1 0 0 0 0]"; VAL=1; WALL="omegaWallFunction;\n        value           uniform 1;"; fi
    printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volScalarField;\n    object      %s;\n}\n\ndimensions      %s;\n\ninternalField   uniform %s;\n\nboundaryField\n{\n    bottomWall\n    {\n        type            %b\n    }\n    topWall\n    {\n        type            %b\n    }\n    inlet\n    {\n        type            cyclic;\n    }\n    outlet\n    {\n        type            cyclic;\n    }\n    defaultFaces\n    {\n        type            empty;\n    }\n}\n' "$F" "$DIM" "$VAL" "$WALL" "$WALL" > "$DST/0/$F"
  done
  echo "initial fields: U p from $SRC/$START, k 1e-3, omega 1"
fi

if [ "$MODEL" = kOmegaSSTTBNN ]; then
  cp "$TBNNDICT" "$DST/constant/tbnnDict" || die "cp tbnnDict line $LINENO"
  if [ -n "$BFNAME" ]; then
    NC=$(head -c 4000 "$DST/constant/polyMesh/owner" | sed -nE 's/.*nCells:[[:space:]]*([0-9]+).*/\1/p' | head -n 1)
    NB=$(awk '/internalField/{f=1; next} f && /^[0-9]+$/{print; exit}' "$BFROZEN")
    [ -n "$NC" ] && [ "$NC" = "$NB" ] || die "BFROZEN has $NB values, the mesh has $NC cells"
    grep -q "volSymmTensorField" "$BFROZEN" || die "BFROZEN is not a volSymmTensorField"
    # the IOobject name inside the file must be the name the model reads
    sed -E "s/^([[:space:]]*object[[:space:]]+)[^;]+;/\1$BFNAME;/" "$BFROZEN" > "$DST/0/$BFNAME" || die "cp bFrozen line $LINENO"
    echo "frozen anisotropy $BFROZEN -> 0/$BFNAME ($NB cells)"
  fi
fi

cat > "$DST/constant/turbulenceProperties" <<EOF
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}

simulationType  RAS;

RAS
{
    RASModel        $MODEL;
    turbulence      on;
    printCoeffs     on;
$COEFFTEXT
}
EOF

# the nonlinear stress divergence needs its own scheme; harmless for stock SST
grep -q "div(nonlinearStress)" "$DST/system/fvSchemes" || \
  sed -i "s/div(phi,omega)  bounded Gauss limitedLinear 1;/div(phi,omega)  bounded Gauss limitedLinear 1;\n    div(nonlinearStress) Gauss linear;/" "$DST/system/fvSchemes"
grep -q "div(nonlinearStress)" "$DST/system/fvSchemes" || die "could not add div(nonlinearStress) scheme"

python3 - "$DST/system/fvSolution" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
s2 = re.sub(r"\n\s*residualControl\s*\{[^}]*\}", "\n", s)
open(p, "w").write(s2)
print("residualControl removed" if s2 != s else "residualControl not present")
PY

cat > "$DST/system/controlDict" <<EOF
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}

libs            ($LIBS);

application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         $ENDTIME;
deltaT          1;
writeControl    timeStep;
writeInterval   $WRITE;
purgeWrite      $PURGE;
writeFormat     ascii;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{
    wallShearStress
    {
        type            wallShearStress;
        libs            ("libfieldFunctionObjects.so");
        patches         (bottomWall topWall);
        writeControl    writeTime;
        log             false;
    }

    yPlus
    {
        type            yPlus;
        libs            ("libfieldFunctionObjects.so");
        writeControl    writeTime;
        log             false;
    }
}
EOF
echo "built $DST: model $MODEL, endTime $ENDTIME, write every $WRITE, purgeWrite $PURGE"
