#!/usr/bin/env bash
# A posteriori matrix: run the learned closure inside the solver.
#
# This is the step with no substitute. Everything up to here is a priori: the
# inversion produces a correction field, and the regression fits a function to it.
# Only this run evaluates the learned function inside the solver, against its own
# converging solution, with no access to the reference data. The project's framing
# is a posteriori testing, so without this there is no result to report.
#
# What it produces, per case:
#   coupled     the network evaluated every outer iteration, ramped and relaxed
#   frozen300   the network frozen after 300 iterations, a fallback and
#               also a deliberate ablation: if coupled and frozen differ, the
#               coupled iteration is interacting with its own correction
#
# The gain fraction compares the learned closure against the frozen inverted field,
# which is the ceiling, and against the baseline. Expect it to be reported for
# whole-field E_U, recirculation-restricted E_U and reattachment separately, since
# those three disagree by an order of magnitude.
#
# Concurrency: 6, one per physical core. Each run is a single solve, so the cases
# are run as a batch rather than sequentially.
#
# Case directories come from resolve_case_dir, so CASES="BFS" runs the
# backward-facing step (cases/bfs/BFS) warm started from its baseline time, which is
# the only numeric time directory besides 0 in that case. Nothing else changes.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1
source "$FIML_ROOT/env/activate.sh" > /dev/null 2>&1

R=$FIML_ROOT
# CASES is overridable, e.g. CASES="PH-Re10595" for the Reynolds-number test
# case. Default: the five hills this script was written for.
CASES=${CASES:-"PH-a05 PH-a08 PH-a10 PH-a12 PH-a15"}
CASES_DIR=$R/cases/periodic_hills
OUT=${OUT:-$R/experiments/aposteriori}
WEIGHTS=${WEIGHTS:-$R/results/weights/mlp_all7.txt}
ITERS=${ITERS:-3000}
LOG=$OUT/aposteriori.log

note () { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
resolve_case_dir () {  # same mapping as fiml.config.resolve_case_dir
  case "$1" in
    BFS) echo "$R/cases/bfs/BFS" ;;
    *)   echo "$CASES_DIR/$1" ;;
  esac
}

mkdir -p "$OUT"

# refuse to run without real trained weights, and refuse to run on top of the queue
if [ ! -f "$WEIGHTS" ]; then
  echo "ABORT: no weights at $WEIGHTS. Train and export them first (src/fiml/train.py)." >&2
  exit 1
fi
# Refuse to run on top of an inversion driver UNLESS the caller has said it
# knows, by setting NWORKERS low enough to leave the driver its cores. A
# re-run at 2 workers alongside a 4-worker ensemble is deliberate; a re-run
# at 6 alongside it is the oversubscription this check exists to prevent.
if pgrep -f "[r]un_variant.py|[r]un_inversion.py" > /dev/null 2>&1; then
  if [ "${ALLOW_CONCURRENT:-0}" != "1" ]; then
    echo "ABORT: an inversion driver is running. Pause the queue at a variant"\
         " boundary first, or set ALLOW_CONCURRENT=1 with NWORKERS<=2." >&2
    exit 1
  fi
  if [ "${NWORKERS:-6}" -gt 2 ]; then
    echo "ABORT: ALLOW_CONCURRENT=1 needs NWORKERS<=2; got ${NWORKERS}." >&2
    exit 1
  fi
  echo "NOTE: running alongside an inversion driver at ${NWORKERS} workers."
fi

note "a posteriori matrix starting, weights $WEIGHTS ($(stat -c%s "$WEIGHTS") bytes)"

# NWORKERS defaults to 6. Set it lower to share the machine with a running
# inversion: the seed ensemble holds 4 of the 6 physical cores, so a
# concurrent re-run of this matrix must take 2, not 6, or both slow down.
NWORKERS=${NWORKERS:-6}
ALL_CPUS=(0 2 4 6 8 10)
CPUS=("${ALL_CPUS[@]:0:$NWORKERS}")
i=0
pids=()

for c in $CASES; do
  src=$(resolve_case_dir "$c")
  for mode in coupled frozen300; do
    d=$OUT/${c}_${mode}
    rm -rf "$d"; mkdir -p "$d"
    cp -r "$src/0" "$src/system" "$d/"
    mkdir -p "$d/constant"
    cp "$src/constant/transportProperties" "$src/constant/turbulenceProperties" "$d/constant/"
    ln -s "$src/constant/polyMesh" "$d/constant/polyMesh"
    cp "$src/case.json" "$d/" 2>/dev/null

    # warm start from the converged baseline, the same state the inversion started from
    warm=$(ls "$src" | grep -E "^[0-9]+$" | sort -n | tail -1)
    for f in U p nuTilda nut; do
      [ -f "$src/$warm/$f" ] && cp "$src/$warm/$f" "$d/0/$f"
    done

    freeze=0
    [ "$mode" = "frozen300" ] && freeze=300

    # FoamFile header is mandatory: betaMLDict is read as an IOdictionary with
    # MUST_READ, and OpenFOAM rejects a headerless file with a fatal IO error
    # before the solver ever starts.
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
      foamDictionary system/controlDict -entry endTime       -set "$ITERS" > /dev/null 2>&1
      foamDictionary system/controlDict -entry writeInterval -set "$ITERS" > /dev/null 2>&1 )

    core=${CPUS[$(( i % NWORKERS ))]}
    # PIN=0 leaves placement to the kernel. That is the right choice when
    # sharing the machine with an inversion, because `fiml.runner` assigns a
    # member its core by member index modulo the six physical CPUs, so the
    # four running members occupy four *varying* cores and any fixed pin here
    # will periodically land on top of one of them. With four busy and two
    # free, the scheduler places two unpinned solvers better than a fixed
    # mask can. Pinning stays the default for a solo run, where the mask is
    # exact and avoids process migration.
    if [ "${PIN:-1}" = "1" ]; then
      ( cd "$d" && taskset -c "$core" simpleFoam -lib libSpalartAllmarasBetaML.so > log.simpleFoam 2>&1 ) &
    else
      ( cd "$d" && simpleFoam -lib libSpalartAllmarasBetaML.so > log.simpleFoam 2>&1 ) &
    fi
    pids+=($!)
    i=$((i+1))
    while [ "$(jobs -rp | wc -l)" -ge "$NWORKERS" ]; do sleep 5; done
  done
done
wait

note "all runs finished"
printf "%-22s %-10s %-9s %s\n" case mode converged reattachment | tee -a "$LOG"
for c in $CASES; do
  for mode in coupled frozen300; do
    d=$OUT/${c}_${mode}
    conv=$(grep -q "SIMPLE solution converged" "$d/log.simpleFoam" 2>/dev/null && echo yes || echo capped)
    # NOT a grep for "floating point": every OpenFOAM log opens with
    # "trapFpe: Floating point exception trapping enabled", which announces
    # that trapping is ON. Matching that marks every healthy run as diverged,
    # which is exactly what it did on the first scored batch. A real
    # crash leaves a FOAM FATAL block or a fired sigFpe handler behind.
    div=$(grep -qE "FOAM FATAL|sigFpe::sigHandler" "$d/log.simpleFoam" 2>/dev/null && echo DIVERGED || echo ok)
    printf "%-22s %-10s %-9s %s\n" "$c" "$mode" "$conv" "$div" | tee -a "$LOG"
  done
done
note "metrics are computed separately by scripts/make_aposteriori_table.py"
