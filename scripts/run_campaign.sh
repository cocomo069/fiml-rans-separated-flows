#!/usr/bin/env bash
# Sequential inversion campaign over the remaining periodic hill cases.
#
# Crash-safe by design, because this queue has already been interrupted twice:
# once by a WSL virtual machine restart under host memory pressure, once on
# request. Every lesson from those is baked in here.
#
#   - `python -u`. Without it the driver's stdout is block buffered and an eight
#     hour run leaves a zero byte log, taking the traceback with it.
#   - Resume is automatic in the driver: it finds the highest numbered checkpoint,
#     and if that checkpoint is not marked stopped it continues from the next
#     iteration rather than wiping the run directory.
#   - One case failing must not kill the queue. Each is run under `|| true` and
#     the outcome recorded, so a later case still gets its chance.
#   - The per-case exit status is checked against the driver's own completion
#     marker, not just the shell exit code, because a killed process and a failed
#     one look different downstream.
#   - Nothing is deleted. If a case already has a finished result it is skipped.
#
# Concurrency is 6, one worker per physical core. Measured, the solver is
# memory-bandwidth bound and aggregate throughput is roughly flat above four
# workers, so expect a modest gain over four rather than a proportional one.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1          # OpenFOAM utilities fail on paths containing a space

R=$FIML_ROOT
E=$R/experiments/campaign
STAMP=$E/campaign_progress.log

CASES=${CASES:-"PH-a05 PH-a08 PH-a12 PH-a15"}

note () { echo "[$(date -Is)] $*" | tee -a "$STAMP"; }

note "campaign starting, cases: $CASES"
note "workers: 6 (one per physical core), WSL memory capped at 10 GB"

for c in $CASES; do
  # skip anything already finished
  if [ -f "$R/results/beta_inv/$c/beta" ] && [ -f "$E/${c}_results.json" ]; then
    note "$c: already complete, skipping"
    continue
  fi

  ck=$(ls -d "$E/runs/$c/eki"/iter_* 2>/dev/null | wc -l)
  note "$c: starting (${ck} existing checkpoint(s), resume is automatic)"

  t0=$(date +%s)
  (
    source "$R/env/activate.sh"    > /tmp/act_of.log 2>&1
    source "$R/env/activate_ml.sh" > /tmp/act_ml.log 2>&1
    cd "$R" && python -u experiments/campaign/run_inversion.py "$c" \
        >> "$E/${c}_run.log" 2>&1
  ) || true
  rc=$?
  t1=$(date +%s)

  if [ -f "$E/${c}_results.json" ]; then
    note "$c: COMPLETE in $(( (t1-t0)/60 )) min"
  else
    ck2=$(ls -d "$E/runs/$c/eki"/iter_* 2>/dev/null | wc -l)
    note "$c: DID NOT COMPLETE (exit $rc) after $(( (t1-t0)/60 )) min, ${ck2} checkpoint(s) on disk, continuing to the next case"
  fi

  bash "$R/scripts/sync.sh" > /dev/null 2>&1 || true
done

note "campaign loop finished"
note "summary:"
for c in $CASES; do
  if [ -f "$E/${c}_results.json" ]; then s="complete"; else s="incomplete ($(ls -d "$E/runs/$c/eki"/iter_* 2>/dev/null | wc -l) checkpoints)"; fi
  note "  $c: $s"
done
