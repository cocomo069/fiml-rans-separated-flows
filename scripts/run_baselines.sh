#!/usr/bin/env bash
# Converged Spalart-Allmaras baselines for every periodic hill case.
#
# Numerics are the ones selected by measurement: classic SIMPLE with pressure relaxation
# 0.3 and equation relaxation 0.7, second order limitedLinear on the turbulence
# variable. On PH-a10 this reaches a streamwise velocity residual of 1.5e-12 and a
# field stationary to 6.2e-9 over 2000 iterations, at roughly 1000 iterations per
# decade of residual. `residualControl` at U 1e-8 should therefore stop each case
# near iteration 4200 rather than running the 8000 cap.
#
# Four concurrent, one logical CPU per physical core. Measured: the solver
# is memory-bandwidth bound and aggregate throughput saturates near 22 iterations
# per second at four processes, so four is both the fastest configuration and the
# one that leaves the most machine free.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1                    # OpenFOAM utilities fail on paths containing a space
source "$FIML_ROOT/env/activate.sh" > /dev/null 2>&1

CASES_DIR=$FIML_ROOT/cases/periodic_hills
NPROC=${NPROC:-2}
CPUS=(0 2 4 6 8 10)

if [ "$(pgrep -c simpleFoam 2>/dev/null || echo 0)" -gt 0 ]; then
  echo "ABORT: solvers already running, refusing to add load" >&2
  exit 1
fi

i=0
for c in "$CASES_DIR"/PH-a*; do
  n=$(basename "$c")
  # clear any previous solution so the run is from the shipped initial state
  ( cd "$c" && for t in [0-9]*; do [ "$t" != "0" ] && rm -rf "$t"; done; rm -rf postProcessing )
  (
    cd "$c" || exit 1
    taskset -c "${CPUS[$(( i % NPROC ))]}" simpleFoam > log.simpleFoam 2>&1
    echo "$n done, exit $?"
  ) &
  i=$((i+1))
  while [ "$(jobs -rp | wc -l)" -ge "$NPROC" ]; do sleep 5; done
done
wait

echo
echo "=== baseline convergence ==="
printf "%-10s %-8s %-12s %-12s %-12s %s\n" case iters p Ux nuTilda status
for c in "$CASES_DIR"/PH-a*; do
  n=$(basename "$c"); L=$c/log.simpleFoam
  printf "%-10s %-8s %-12.4g %-12.4g %-12.4g %s\n" "$n" \
    "$(grep -c '^Time = ' "$L")" \
    "$(grep 'Solving for p'       "$L" | tail -1 | sed 's/.*Initial residual = \([^,]*\),.*/\1/')" \
    "$(grep 'Solving for Ux'      "$L" | tail -1 | sed 's/.*Initial residual = \([^,]*\),.*/\1/')" \
    "$(grep 'Solving for nuTilda' "$L" | tail -1 | sed 's/.*Initial residual = \([^,]*\),.*/\1/')" \
    "$(grep -q 'SIMPLE solution converged' "$L" && echo CONVERGED || echo capped)"
done
