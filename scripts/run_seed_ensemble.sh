#!/usr/bin/env bash
# Seed ensemble for the four hill cases other than PH-a10.
#
# WHY THIS IS NOT OPTIONAL
# Changing only the initial ensemble seed on PH-a10 moved the reattachment
# gain from 6.3 percent to 74.0 percent, with both runs fitting the data equally
# well and agreeing to RMS 0.059 in log beta inside the shear layer. The spread
# between seeds on one case is larger than the differences between cases in the
# campaign table.
#
# Every reattachment number currently in that table is therefore a single draw
# from a distribution whose width is unknown. Publishing them as point values
# would put error bars smaller than the effects being argued for. Three seeds per
# case is the minimum that lets the table report a spread.
#
# Eight inversions, roughly 16 to 20 hours at 6 workers. Run AFTER the nonuniqueness queue,
# since both need the same cores and the drivers hold an exclusive lock:
# a second scheduler will exit with status 3 rather than collide.
#
# PH-a10 already has three seeds once the nonuniqueness seed2 and seed3 runs are done, so it is
# deliberately absent here.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1

R=$FIML_ROOT
E=$R/experiments/nonuniqueness
LOG=$E/seed_ensemble.log

note () { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# refuse to start on top of another scheduler, and say so clearly
if pgrep -f "[r]un_variant.py|[r]un_inversion.py" > /dev/null 2>&1; then
  note "another inversion driver is running; not starting. Re-run this when the queue is clear."
  exit 1
fi

note "seed ensemble starting: 2 extra seeds for each of PH-a05, PH-a08, PH-a12, PH-a15"

for c in PH-a05 PH-a08 PH-a12 PH-a15; do
  for s in 2 3; do
    name="${c}_seed${s}"
    if [ -f "$E/${name}_results.json" ]; then
      note "$name: already complete, skipping"
      continue
    fi
    note "$name: starting"
    t0=$(date +%s)
    (
      source "$R/env/activate.sh"    > /tmp/se_of.log 2>&1
      source "$R/env/activate_ml.sh" > /tmp/se_ml.log 2>&1
      cd "$R" && python -u experiments/nonuniqueness/run_variant.py "${c}_seed${s}" \
          --case "$c" --seed "$s" >> "$E/${name}_run.log" 2>&1
    ) || true
    t1=$(date +%s)
    if [ -f "$E/${name}_results.json" ]; then
      note "$name: COMPLETE in $(( (t1-t0)/60 )) min"
    else
      note "$name: DID NOT COMPLETE after $(( (t1-t0)/60 )) min, continuing"
    fi
    bash "$R/scripts/sync.sh" > /dev/null 2>&1 || true
  done
done

note "seed ensemble finished"
