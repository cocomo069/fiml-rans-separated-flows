#!/usr/bin/env bash
# Write the solver's own wall distance (yWall) into each frozen solution.
#
# WHY
# `fiml.features` estimated wall distance with a KD-tree to the nearest wall
# face centroid. OpenFOAM uses `meshWave`, which walks the mesh. They differ by up
# to 0.66 percent, which made the C++ versus Python feature comparison fail at
# 4.8e-02 against a 1e-6 target. Two features depend on wall distance, eta3 and
# eta7, so the training features differed systematically from the ones the
# deployed model evaluates. That is the train-versus-deploy mismatch the single
# betaFeatures.H definition exists to prevent.
#
# HOW
# The beta-enabled model has a `writeFeatures` switch that writes its own internal
# fields, including the wall distance it actually uses. Running one iteration with
# that switch on produces the authoritative field.
#
# Wall distance is purely geometric: it depends on the mesh and nothing else. So a
# single iteration is enough, and the field is valid for the frozen solution even
# though the iteration perturbs the flow fields slightly. The five cases have
# different meshes, so it must be done per case.
#
# SAFETY
# The work happens in a scratch clone. Only the resulting `yWall` is copied into
# the frozen directory, which is a completed campaign result; no solution field there is
# touched. The script refuses to write if the frozen solution looks incomplete.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1
source "$FIML_ROOT/env/activate.sh" > /dev/null 2>&1

R=$FIML_ROOT
# CASES is overridable, e.g. CASES="PH-Re10595". Default: the five hills.
CASES=${CASES:-"PH-a05 PH-a08 PH-a10 PH-a12 PH-a15"}
CAMP=$R/experiments/campaign/runs
SCRATCH=$R/runs/walldist
TIME=${TIME:-2000}
CPUS=${CPUS:-8,10}
LIB=libSpalartAllmarasBeta.so

rm -rf "$SCRATCH"; mkdir -p "$SCRATCH"
ok=0; fail=0

for c in $CASES; do
  frozen=$CAMP/$c/frozen
  if [ ! -f "$frozen/$TIME/U" ]; then
    echo "SKIP $c: frozen/$TIME/U missing"; fail=$((fail+1)); continue
  fi
  if [ -f "$frozen/$TIME/yWall" ]; then
    echo "  $c: yWall already present"; continue
  fi

  d=$SCRATCH/$c
  mkdir -p "$d"
  cp -r "$frozen/system" "$frozen/constant" "$d/" 2>/dev/null
  mkdir -p "$d/0"
  for f in U p nuTilda nut beta; do
    [ -f "$frozen/$TIME/$f" ] && cp "$frozen/$TIME/$f" "$d/0/$f"
  done
  [ -f "$d/0/beta" ] || cp "$R/cases/periodic_hills/$c/0/beta" "$d/0/beta" 2>/dev/null

  # one iteration, features written
  ( cd "$d" && foamDictionary system/controlDict -entry startFrom     -set startTime > /dev/null 2>&1
               foamDictionary system/controlDict -entry startTime     -set 0         > /dev/null 2>&1
               foamDictionary system/controlDict -entry endTime       -set 1         > /dev/null 2>&1
               foamDictionary system/controlDict -entry writeInterval -set 1         > /dev/null 2>&1
               for f in p U nuTilda; do
                 foamDictionary system/fvSolution -entry "SIMPLE/residualControl/$f" -set 0 > /dev/null 2>&1
               done
               foamDictionary constant/turbulenceProperties -entry RAS/RASModel -set SpalartAllmarasBeta > /dev/null 2>&1
               foamDictionary constant/turbulenceProperties -entry RAS/SpalartAllmarasBetaCoeffs \
                   -set "{ writeFeatures true; }" > /dev/null 2>&1 )

  ( cd "$d" && taskset -c "$CPUS" simpleFoam -lib "$LIB" > log.walldist 2>&1 )

  if [ -f "$d/1/yWall" ]; then
    cp "$d/1/yWall" "$frozen/$TIME/yWall"
    echo "  $c: yWall written"
    ok=$((ok+1))
  else
    echo "  $c: FAILED, no yWall produced"
    tail -6 "$d/log.walldist" 2>/dev/null | sed "s/^/      /"
    fail=$((fail+1))
  fi
done

echo
echo "yWall written: $ok, failures: $fail"
echo "verification:"
for c in $CASES; do
  f=$CAMP/$c/frozen/$TIME/yWall
  if [ -f "$f" ]; then echo "  $c: present ($(stat -c%s "$f") bytes)"; else echo "  $c: MISSING"; fi
done
