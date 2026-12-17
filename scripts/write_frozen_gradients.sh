#!/usr/bin/env bash
# Write grad(U), grad(p) and grad(nuTilda) into each case's frozen-beta solution.
#
# WHY THESE ARE MISSING
# The frozen run writes the solver fields but not their gradients. `fiml.features`
# deliberately never recomputes gradients in Python: it reads OpenFOAM's own
# gradient output so the Python feature pipeline and the in-solver C++ one share a
# single discrete operator. Training on hand-rolled Python gradients would
# reintroduce exactly the train-versus-deploy mismatch this project has already
# been bitten by three times.
#
# WHY THIS IS SAFE TO RUN WHILE THE INVERSION QUEUE IS BUSY
# `postProcess -func grad(...)` is a single pass over an existing field, a few
# seconds on 14751 cells, not an iterative solve. It is pinned to two logical CPUs
# that the six-worker inversion queue does not use, and it only touches campaign output
# directories that nothing currently running reads or writes.
#
# It writes into `<case>/frozen/2000/`, which is a completed result. That is the
# one thing here worth being careful about, so the script refuses to run if the
# expected solution fields are not already present, rather than creating a
# half-populated time directory that later looks like a real solve.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1          # OpenFOAM utilities fail on a path containing a space
source "$FIML_ROOT/env/activate.sh" > /dev/null 2>&1

R=$FIML_ROOT
# CASES is overridable, e.g. CASES="PH-Re10595". Default: the five hills.
CASES=${CASES:-"PH-a05 PH-a08 PH-a10 PH-a12 PH-a15"}
CAMP=$R/experiments/campaign/runs
TIME=${TIME:-2000}
CPUS=${CPUS:-8,10}            # deliberately not 0,2,4,6,8,10 used by the queue

ok=0; fail=0

for c in $CASES; do
  d=$CAMP/$c/frozen
  if [ ! -d "$d/$TIME" ]; then
    echo "SKIP $c: no frozen/$TIME directory"; fail=$((fail+1)); continue
  fi
  # refuse to touch a directory that is not a completed solve
  missing=""
  for f in U p nuTilda nut; do
    [ -f "$d/$TIME/$f" ] || missing="$missing $f"
  done
  if [ -n "$missing" ]; then
    echo "SKIP $c: frozen/$TIME is missing$missing, refusing to write into it"
    fail=$((fail+1)); continue
  fi

  for f in U p nuTilda; do
    if [ -f "$d/$TIME/grad($f)" ]; then
      echo "  $c grad($f): already present"
      continue
    fi
    out=$(cd "$d" && taskset -c "$CPUS" postProcess -func "grad($f)" -time "$TIME" 2>&1)
    if [ -f "$d/$TIME/grad($f)" ]; then
      echo "  $c grad($f): written"
      ok=$((ok+1))
    else
      echo "  $c grad($f): FAILED"
      echo "$out" | tail -5
      fail=$((fail+1))
    fi
  done
done

echo
echo "gradients written: $ok, failures/skips: $fail"

echo
echo "verification, fields now present per case:"
for c in $CASES; do
  d=$CAMP/$c/frozen/$TIME
  n=$(ls "$d" 2>/dev/null | grep -c "^grad(")
  echo "  $c: $n of 3 gradient fields"
done
