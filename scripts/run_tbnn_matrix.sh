#!/usr/bin/env bash
# run_tbnn_matrix.sh: the TBNN a posteriori matrix.
# Mirrors scripts/run_aposteriori.sh: same guard against the inversion driver, same worker and pinning
# rules, same divergence signals, but every run is built by scripts/build_sst_case.sh from the
# converged SST baseline of its case.
#
# Modes (per case):
#   bdns       mode frozen, bFrozen = b_DNS (the propagation ceiling; skipped where no TauDNS exists)
#   bsst       mode frozen, bFrozen = b_SST of the baseline itself: the control run whose departure from SST is the
#              floor of every frozen column (required for every case that reports frozen columns)
#   frozen0    mode frozen, bFrozen = b_TBNN evaluated once in Python on the SST baseline
#   frozen300  mode coupled, freezeAfter 300
#   coupled    mode coupled, network every iteration
# All: relax 0.3, rampIters 200, endTime 3000, writeInterval 50, purgeWrite 8 (the last eight snapshots of the
# single run give the tail spread without a second solve), writeFields yes (bModel for the b_ij metrics).
#
# Environment:
#   CASES            default "PH-a08 PH-a10 PH-a15"
#   MODES            default "bdns frozen300 coupled"   (frozen0 is run last, plan step 9)
#   OUT              default $FIML_ROOT/runs/tbnn_runs
#   WEIGHTS          default $FIML_ROOT/results/weights/tbnn_2d.txt
#   BFROZEN_ROOT     default $OUT/bfrozen  (files <root>/<case>/bDNS/bFrozen and <root>/<case>/bTBNN0/bFrozen,
#                    written by scripts/tbnn_apriori.py)
#   SST_ROOT         default $FIML_ROOT/cases/periodic_hills  (baseline <root>/<case>_SST)
#   SST_DIR_OVERRIDE a single baseline directory used for every case (dry runs only)
#   SA_ROOT          default $FIML_ROOT/cases/periodic_hills  (mesh source <root>/<case>)
#   ITERS WRITE PURGE RELAX RAMP   defaults 3000 50 8 0.3 200
#   NWORKERS PIN ALLOW_CONCURRENT  as run_aposteriori.sh (default NWORKERS 1)
#   FALLBACK         default 1: a diverged run is rebuilt once as <run>_fallback with relax 0.1 and
#                    rampIters 500 ; the network, clip, scales and timescale are
#                    never changed
#   DRYRUN=1         build every run and check it with `simpleFoam -dry-run` (one step, nothing written),
#                    sequentially at nice 19; no solve. -dry-run runs on a "simplified mesh", so the bDelta it
#                    prints is meaningless; it checks that the dictionary, weights and frozen field are read.
#                    (Checked 2026-09-13: one real iteration of the same built cases gives the expected bDelta.)
# Never starts a solve while 6 simpleFoam processes run. No set -u / set -e (activation scripts).

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1
source "$FIML_ROOT/env/activate.sh" > /dev/null 2>&1

R=$FIML_ROOT
CASES=${CASES:-"PH-a08 PH-a10 PH-a15"}
MODES=${MODES:-"bdns frozen300 coupled"}
OUT=${OUT:-$R/runs/tbnn_runs}
WEIGHTS=${WEIGHTS:-$R/results/weights/tbnn_2d.txt}
BFROZEN_ROOT=${BFROZEN_ROOT:-$OUT/bfrozen}
SST_ROOT=${SST_ROOT:-$R/cases/periodic_hills}
SA_ROOT=${SA_ROOT:-$R/cases/periodic_hills}
ITERS=${ITERS:-3000}
WRITE=${WRITE:-50}
PURGE=${PURGE:-8}
RELAX=${RELAX:-0.3}
RAMP=${RAMP:-200}
NWORKERS=${NWORKERS:-1}
FALLBACK=${FALLBACK:-1}
LOG=$OUT/matrix.log
mkdir -p "$OUT/dicts"

note () { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

[ -f "$WEIGHTS" ] || { echo "ABORT: no weights at $WEIGHTS (scripts/tbnn_train.py exports them)" >&2; exit 1; }
[ -f "$FOAM_USER_LIBBIN/libkOmegaSSTTBNN.so" ] || { echo "ABORT: libkOmegaSSTTBNN.so not built" >&2; exit 1; }

if [ "${DRYRUN:-0}" != 1 ] && pgrep -f "[r]un_variant.py|[r]un_inversion.py" > /dev/null 2>&1; then
  if [ "${ALLOW_CONCURRENT:-0}" != "1" ]; then
    echo "ABORT: an inversion driver is running. Set ALLOW_CONCURRENT=1 with NWORKERS<=2." >&2
    exit 1
  fi
  if [ "$NWORKERS" -gt 2 ]; then
    echo "ABORT: ALLOW_CONCURRENT=1 needs NWORKERS<=2; got ${NWORKERS}." >&2
    exit 1
  fi
  echo "NOTE: running alongside an inversion driver at ${NWORKERS} workers."
fi

wait_core () {
  while [ "$(pgrep -c -x simpleFoam)" -ge 6 ]; do sleep 30; done
}

has_tau () { [ -f "$SA_ROOT/$1/reference/TauDNS" ]; }

# write the per-run tbnnDict; $1 file $2 mode $3 relax $4 ramp $5 freezeAfter
write_dict () {
  cat > "$1" <<EOF
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      tbnnDict;
}

mode            $2;
weightsFile     "$WEIGHTS";
bFrozenField    bFrozen;
relax           $3;
rampIters       $4;
freezeAfter     $5;
clipRealizable  yes;
writeFields     yes;
EOF
}

# build one run; $1 case $2 mode $3 relax $4 ramp $5 suffix; echoes the run dir, returns 1 when skipped
build_run () {
  local c=$1 mode=$2 relax=$3 ramp=$4 sfx=$5
  local d=$OUT/${c}_${mode}${sfx}
  local sst=${SST_DIR_OVERRIDE:-$SST_ROOT/${c}_SST}
  local T bf="" fmode=coupled freeze=0 dict
  T=$(ls -d "$sst"/[0-9]* 2>/dev/null | xargs -n1 basename | sort -g | tail -n 1)
  if [ -z "$T" ] || [ "$T" = 0 ]; then note "SKIP $c $mode: $sst has no solution"; return 1; fi
  case $mode in
    bdns)
      has_tau "$c" || { note "SKIP $c bdns: no TauDNS, no ceiling"; return 1; }
      fmode=frozen; bf=$BFROZEN_ROOT/$c/bDNS/bFrozen ;;
    bsst)      fmode=frozen; bf=$BFROZEN_ROOT/$c/bSST/bFrozen ;;   # control: the baseline's own anisotropy
    frozen0)   fmode=frozen; bf=$BFROZEN_ROOT/$c/bTBNN0/bFrozen ;;
    frozen300) freeze=300 ;;
    coupled)   freeze=0 ;;
    *) note "SKIP $c $mode: unknown mode"; return 1 ;;
  esac
  if [ -n "$bf" ] && [ ! -f "$bf" ]; then note "SKIP $c $mode: no $bf (scripts/tbnn_apriori.py writes it)"; return 1; fi
  dict=$OUT/dicts/${c}_${mode}${sfx}.tbnnDict
  write_dict "$dict" "$fmode" "$relax" "$ramp" "$freeze"
  SRC=$SA_ROOT/$c DST=$d INIT_FROM=$sst MODEL=kOmegaSSTTBNN TBNNDICT=$dict BFROZEN=$bf \
    ENDTIME=$ITERS WRITE=$WRITE PURGE=$PURGE FORCE=1 bash "$R/scripts/build_sst_case.sh" >> "$LOG" 2>&1 \
    || { note "BUILD FAILED $c $mode$sfx"; return 1; }
  python3 - "$d/run.json" <<PY
import json, hashlib, sys, datetime
w = open("$WEIGHTS", "rb").read()
json.dump(dict(case="$c", mode="$mode", suffix="$sfx", tbnn_mode="$fmode", relax=$relax, rampIters=$ramp,
               freezeAfter=$freeze, endTime=$ITERS, writeInterval=$WRITE, purgeWrite=$PURGE,
               weights="$WEIGHTS", weights_sha256=hashlib.sha256(w).hexdigest(), bfrozen="$bf",
               sst_baseline="$sst", sst_time="$T", built=datetime.datetime.now().isoformat(timespec="seconds")),
          open(sys.argv[1], "w"), indent=2)
PY
  echo "$d"
  return 0
}

diverged () {  # failure signals only
  grep -qE "FOAM FATAL|sigFpe::sigHandler" "$1/log.simpleFoam" 2>/dev/null && return 0
  local last; last=$(grep -E "^Time = [0-9]+" "$1/log.simpleFoam" 2>/dev/null | tail -n 1 | awk '{print $3}')
  [ "$last" != "$ITERS" ]
}

ALL_CPUS=(0 2 4 6 8 10)
CPUS=("${ALL_CPUS[@]:0:$NWORKERS}")
i=0
RUNS=()
note "TBNN matrix: cases [$CASES] modes [$MODES] weights $WEIGHTS dryrun ${DRYRUN:-0}"
for c in $CASES; do
  for mode in $MODES; do
    d=$(build_run "$c" "$mode" "$RELAX" "$RAMP" "") || continue
    d=$(echo "$d" | tail -n 1)
    RUNS+=("$d")
    if [ "${DRYRUN:-0}" = 1 ]; then
      wait_core
      ( cd "$HOME" && nice -n 19 simpleFoam -case "$d" -dry-run > "$d/log.dryrun" 2>&1 )
      rc=$?
      ok=$(grep -cE "FOAM FATAL|sigFpe::sigHandler" "$d/log.dryrun")
      note "dry-run $(basename "$d"): exit $rc, fatal $ok, $(grep -m1 -o 'kOmegaSSTTBNN: mode [a-z]*' "$d/log.dryrun"), $(grep -m1 -o 'TBNN: iteration 1, [a-z ]*' "$d/log.dryrun")"
      continue
    fi
    wait_core
    core=${CPUS[$(( i % NWORKERS ))]}
    if [ "${PIN:-1}" = "1" ]; then
      ( cd "$HOME" && taskset -c "$core" nice -n 19 simpleFoam -case "$d" > "$d/log.simpleFoam" 2>&1 ) &
    else
      ( cd "$HOME" && nice -n 19 simpleFoam -case "$d" > "$d/log.simpleFoam" 2>&1 ) &
    fi
    note "started $(basename "$d") (pid $!)"
    i=$((i+1))
    while [ "$(jobs -rp | wc -l)" -ge "$NWORKERS" ]; do sleep 10; done
  done
done
wait
[ "${DRYRUN:-0}" = 1 ] && { note "dry run finished: ${#RUNS[@]} runs built"; exit 0; }

note "first pass finished"
if [ "$FALLBACK" = 1 ]; then
  for d in "${RUNS[@]}"; do
    if diverged "$d"; then
      b=$(basename "$d"); c=${b%_*}; mode=${b##*_}
      note "DIVERGED $b at $(grep -E '^Time = ' "$d/log.simpleFoam" | tail -n 1); fallback relax 0.1 rampIters 500"
      f=$(build_run "$c" "$mode" 0.1 500 "_fallback" | tail -n 1) || continue
      wait_core
      ( cd "$HOME" && nice -n 19 simpleFoam -case "$f" > "$f/log.simpleFoam" 2>&1 )
      diverged "$f" && note "fallback $b also diverged at $(grep -E '^Time = ' "$f/log.simpleFoam" | tail -n 1): the column reads diverged"
    fi
  done
fi
printf "%-28s %s\n" run status | tee -a "$LOG"
for d in "${RUNS[@]}" "$OUT"/*_fallback; do
  [ -d "$d" ] || continue
  if diverged "$d"; then s=DIVERGED; else s=ok; fi
  printf "%-28s %s\n" "$(basename "$d")" "$s" | tee -a "$LOG"
done
note "metrics are computed separately by scripts/make_tbnn_table.py"
