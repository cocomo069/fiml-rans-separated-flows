#!/usr/bin/env bash
# How steady are the a posteriori solutions, measured INSIDE the run.
#
# WHY THIS REPLACES THE EARLIER CONTINUATION METHOD
# The first attempt at this measurement cloned each finished run and continued
# it for 250 more iterations, writing every 50. It reported that PH-a15's
# reattachment position wandered by 1.72 hill heights, which would have made the
# coupled column unquotable.
#
# That number was an artefact of the method. `betaMLDict` sets `rampIters 200`,
# and the ramp is counted from the start of the solver process, not from the
# start time. A restarted run therefore ramps the correction in again from
# scratch, and the snapshots at 50, 100 and 150 iterations after the restart are
# taken during that transient. The sequence gives it away: reattachment error
# went 2.94, 3.09, 4.39, 2.84, 2.67, 2.67, rising and falling on exactly the
# ramp timescale and then settling.
#
# The correct way to ask whether a solution is steady is to look at it without
# interrupting it. This script runs each case to the same 3000 iterations as the
# scored matrix, but writes every 50 and keeps the last 8 snapshots, so the
# spread is measured across the tail of one uninterrupted run.
#
# The scored runs are deterministic, so these reproduce them exactly: the
# relaxation ablation at relax 0.3 returned a final reattachment error of 2.9433
# against the scored run's 2.9433. That equality is worth checking rather than
# assuming, and the scorer checks it.
#
# Both modes are run, so the coupled and frozen columns carry error bars derived
# the same way.
#
# Case directories come from resolve_case_dir, so CASES="BFS" works on the
# backward-facing step (cases/bfs/BFS); scripts/score_steadiness.py scores it in the
# step's metrics.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1
source "$FIML_ROOT/env/activate.sh" > /dev/null 2>&1

R=$FIML_ROOT
# CASES is overridable, e.g. CASES="PH-Re10595" for the Reynolds-number test
# case. Default: the five hills this script was written for.
CASES=${CASES:-"PH-a05 PH-a08 PH-a10 PH-a12 PH-a15"}
OUT=${OUT:-$R/experiments/aposteriori/steadiness}
WEIGHTS=${WEIGHTS:-$R/results/weights/mlp_all7.txt}
ITERS=${ITERS:-3000}
INTERVAL=${INTERVAL:-50}
KEEP=${KEEP:-8}
# NWORKERS defaults to 6 for a solo run. Lower it to share the machine with
# a running inversion. PIN=0 leaves placement to the kernel, which is right
# when sharing, because members roam across all six cores by index.
NWORKERS=${NWORKERS:-6}
ALL_CPUS=(0 2 4 6 8 10)
CPUS=("${ALL_CPUS[@]:0:$NWORKERS}")
resolve_case_dir () {  # same mapping as fiml.config.resolve_case_dir
  case "$1" in
    BFS) echo "$R/cases/bfs/BFS" ;;
    *)   echo "$R/cases/periodic_hills/$1" ;;
  esac
}

if pgrep -x simpleFoam > /dev/null 2>&1 && [ "${ALLOW_CONCURRENT:-0}" != "1" ]; then
  echo "ABORT: solvers already running. Set ALLOW_CONCURRENT=1 with a low"\
       " NWORKERS to share the machine deliberately." >&2
  exit 1
fi
if [ ! -f "$WEIGHTS" ]; then
  echo "ABORT: no weights at $WEIGHTS" >&2; exit 1
fi

mkdir -p "$OUT"
i=0
for c in $CASES; do
  for mode in coupled frozen300; do
    d=$OUT/${c}_${mode}
    rm -rf "$d"; mkdir -p "$d"
    src=$(resolve_case_dir "$c")
    cp -r "$src/0" "$src/system" "$d/"
    mkdir -p "$d/constant"
    cp "$src/constant/transportProperties" "$src/constant/turbulenceProperties" "$d/constant/"
    ln -s "$src/constant/polyMesh" "$d/constant/polyMesh"
    cp "$src/case.json" "$d/" 2>/dev/null

    warm=$(ls "$src" | grep -E "^[0-9]+$" | sort -n | tail -1)
    for f in U p nuTilda nut; do
      [ -f "$src/$warm/$f" ] && cp "$src/$warm/$f" "$d/0/$f"
    done

    freeze=0
    [ "$mode" = "frozen300" ] && freeze=300

    cat > "$d/constant/betaMLDict" <<EOF
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      betaMLDict;
}

weightsFile     "$WEIGHTS";
relax           0.3;
betaMin         0.2;
betaMax         5;
rampIters       200;
freezeAfter     $freeze;
featureSet      (${FEATURE_SET:-1 2 3 4 5 6 7});
EOF

    ( cd "$d" && foamDictionary constant/turbulenceProperties -entry RAS/RASModel \
        -set SpalartAllmarasBetaML > /dev/null 2>&1
      foamDictionary system/controlDict -entry endTime       -set "$ITERS"    > /dev/null 2>&1
      foamDictionary system/controlDict -entry writeInterval -set "$INTERVAL" > /dev/null 2>&1
      foamDictionary system/controlDict -entry purgeWrite    -set "$KEEP"     > /dev/null 2>&1 )

    if [ "${PIN:-1}" = "1" ]; then
      ( cd "$d" && taskset -c "${CPUS[$((i % NWORKERS))]}" simpleFoam \
          -lib libSpalartAllmarasBetaML.so > log.simpleFoam 2>&1 ) &
    else
      ( cd "$d" && simpleFoam -lib libSpalartAllmarasBetaML.so \
          > log.simpleFoam 2>&1 ) &
    fi
    i=$((i+1))
    while [ "$(jobs -rp | wc -l)" -ge "$NWORKERS" ]; do sleep 5; done
  done
done
wait

echo "done. $ITERS iterations per run, last $KEEP snapshots kept."
for c in $CASES; do
  for mode in coupled frozen300; do
    d=$OUT/${c}_${mode}
    n=$(ls "$d" | grep -cE "^[0-9]+$")
    fatal=$(grep -qE "FOAM FATAL|sigFpe::sigHandler" "$d/log.simpleFoam" && echo FATAL || echo ok)
    printf "  %-22s snapshots=%-3s %s\n" "${c}_${mode}" "$n" "$fatal"
  done
done
echo "score with scripts/score_steadiness.py"
