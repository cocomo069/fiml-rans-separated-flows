#!/bin/bash
# Beta equivalence test for libSpalartAllmarasBeta.so, on any case.
#
#   bash tests/test_beta_equivalence.sh [CASE_DIR] [RESTART] [REL_TOL]
#
# Clones CASE_DIR (default: the PH-a10 hill), warm-starts both clones from time
# RESTART (default: the case's latest time directory), runs NITER (default 500)
# more simpleFoam iterations with the shipped SpalartAllmaras (clone A) and with
# SpalartAllmarasBeta at beta=1 (clone B), then compares U, p and nuTilda cell
# by cell. Exits nonzero unless the max relative difference is below REL_TOL
# (default 1e-13) for all three fields. Also checks the eta1..eta7 diagnostic
# fields clone B writes with writeFeatures on: no NaN/Inf, range within [-1, 1].
#
# The case and restart time are arguments, and the beta boundaryField is generated
# from the mesh boundary file by scripts/write_uniform_beta.py, so any case with
# SpalartAllmaras in constant/turbulenceProperties works. A single numeric first
# argument is read as REL_TOL. Environment:
#   NITER=500       iterations after the restart
#   SEQUENTIAL=0    1 runs clone A then clone B on one core instead of in parallel
#   PIN=1           0 leaves core placement to the kernel (taskset CORE_A and CORE_B otherwise)
#   NICE=0          nice level for both solves
#   CORE_A=8 CORE_B=9   cores the two clones are pinned to when PIN=1
# The default restart is the latest time directory of the case.
#
# Operates only on clones under $FIML_ROOT/runs/tmp; never touches $FIML_ROOT/cases.
# Do NOT combine set -e with source activate.sh.

FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HOME" || exit 1

if [ -n "$1" ] && [ ! -d "$1" ] && echo "$1" | grep -qE '^[0-9.eE+-]+$'; then
    REL_TOL="$1"; SRC="$FIML_ROOT/cases/periodic_hills/PH-a10"; RESTART=""
else
    SRC="${1:-$FIML_ROOT/cases/periodic_hills/PH-a10}"
    RESTART="${2:-}"
    REL_TOL="${3:-${REL_TOL:-1e-13}}"
fi
SRC="$(cd "$SRC" && pwd)" || { echo "FATAL: no case directory $1"; exit 1; }
if [ -z "$RESTART" ]; then
    RESTART=$(ls "$SRC" | grep -E '^[0-9]+$' | sort -n | tail -n 1)
fi
NITER=${NITER:-500}
SEQUENTIAL=${SEQUENTIAL:-0}
PIN=${PIN:-1}
NICE=${NICE:-0}
CORE_A=${CORE_A:-8}
CORE_B=${CORE_B:-9}
if ! echo "$RESTART" | grep -qE '^[0-9]+$' || [ ! -d "$SRC/$RESTART" ]; then
    echo "FATAL: restart time '$RESTART' is not an integer time directory of $SRC"
    exit 1
fi
END=$((RESTART + NITER))

NAME=$(basename "$SRC")
WORK="$FIML_ROOT/runs/tmp/equivalence_$NAME"
CLONE_A="$WORK/cloneA_shipped"
CLONE_B="$WORK/cloneB_beta"

FAIL=0

echo "###############################################################"
echo "# Beta equivalence test: libSpalartAllmarasBeta.so (beta = 1)"
echo "# case $SRC, restart $RESTART, $NITER iterations, tolerance $REL_TOL"
echo "###############################################################"

# ---------------------------------------------------------------------
# 1. Prepare clones (never touches $FIML_ROOT/cases)
# ---------------------------------------------------------------------
echo
echo "=== 1. preparing clones under $WORK ==="
rm -rf "$WORK"
mkdir -p "$WORK"

cp -r "$SRC" "$CLONE_A"
cp -r "$SRC" "$CLONE_B"

for C in "$CLONE_A" "$CLONE_B"; do
    find "$C" -maxdepth 1 -regextype posix-extended \
        -regex '.*/[0-9]+(\.[0-9]+)?' ! -name "$RESTART" ! -name '0' \
        -exec rm -rf {} +
    rm -rf "$C/postProcessing" "$C/log.err" "$C/log.simpleFoam"
done

python3 - "$CLONE_A" "$CLONE_B" "$RESTART" "$END" "$NITER" <<'PYEOF'
import re
import sys

cloneA, cloneB, restart, end, niter = sys.argv[1:6]

def edit_control_dict(path):
    with open(path) as f:
        text = f.read()
    text = re.sub(r'^startFrom\s+\S+;', 'startFrom       startTime;', text, flags=re.M)
    text = re.sub(r'^startTime\s+\S+;', 'startTime       %s;' % restart, text, flags=re.M)
    text = re.sub(r'^endTime\s+\S+;', 'endTime         %s;' % end, text, flags=re.M)
    text = re.sub(r'^writeInterval\s+\S+;', 'writeInterval   %s;' % niter, text, flags=re.M)
    text = re.sub(r'^purgeWrite\s+\S+;', 'purgeWrite      0;', text, flags=re.M)
    with open(path, 'w') as f:
        f.write(text)

for c in (cloneA, cloneB):
    edit_control_dict(f"{c}/system/controlDict")

cdB = f"{cloneB}/system/controlDict"
with open(cdB) as f:
    text = f.read()
if "libSpalartAllmarasBeta.so" not in text:
    new_text, n = re.subn(
        r'^application\s+\S+;\s*$',
        'libs            ("libSpalartAllmarasBeta.so");\n\napplication     simpleFoam;',
        text, count=1, flags=re.M,
    )
    if n != 1:
        raise SystemExit(f"FAILED to insert libs line into {cdB}")
    with open(cdB, 'w') as f:
        f.write(new_text)

tpB = f"{cloneB}/constant/turbulenceProperties"
with open(tpB) as f:
    text = f.read()
if not re.search(r'RASModel\s+SpalartAllmarasBeta;', text):
    text, n1 = re.subn(
        r'(RASModel\s+)SpalartAllmaras;', r'\1SpalartAllmarasBeta;', text, count=1,
    )
    if n1 != 1:
        raise SystemExit(f"FAILED to replace RASModel line in {tpB}")
if "SpalartAllmarasBetaCoeffs" not in text:
    text, n2 = re.subn(
        r'^(\s*printCoeffs\s+on;\s*)$',
        r'\1\n\n    SpalartAllmarasBetaCoeffs\n    {\n        writeFeatures   true;\n    }',
        text, count=1, flags=re.M,
    )
    if n2 != 1:
        raise SystemExit(f"FAILED to insert SpalartAllmarasBetaCoeffs into {tpB}")
with open(tpB, 'w') as f:
    f.write(text)
PYEOF
if [ $? -ne 0 ]; then
    echo "FATAL: case preparation failed"
    exit 1
fi

python3 "$SCRIPT_DIR/../scripts/write_uniform_beta.py" "$CLONE_B" "$CLONE_B/$RESTART/beta" --location "$RESTART"
if [ $? -ne 0 ] || [ ! -f "$CLONE_B/$RESTART/beta" ]; then
    echo "FATAL: could not write the uniform beta field"
    exit 1
fi

echo "clones ready:"
echo "  A (shipped SpalartAllmaras): $CLONE_A"
echo "  B (SpalartAllmarasBeta, beta=1): $CLONE_B"

# ---------------------------------------------------------------------
# 2. Run both cases
# ---------------------------------------------------------------------
echo
echo "=== 2. running $NITER iterations ($RESTART -> $END) on each clone (sequential=$SEQUENTIAL pin=$PIN nice=$NICE) ==="

source "$FIML_ROOT/env/activate.sh"

run_one () {  # dir core
    if [ "$PIN" = "1" ]; then
        ( cd "$1" && nice -n "$NICE" taskset -c "$2" simpleFoam > "$1/log.simpleFoam" 2> "$1/log.err" )
    else
        ( cd "$1" && nice -n "$NICE" simpleFoam > "$1/log.simpleFoam" 2> "$1/log.err" )
    fi
}

if [ "$SEQUENTIAL" = "1" ]; then
    run_one "$CLONE_A" "$CORE_A"; STATUS_A=$?
    run_one "$CLONE_B" "$CORE_B"; STATUS_B=$?
else
    run_one "$CLONE_A" "$CORE_A" &
    PID_A=$!
    run_one "$CLONE_B" "$CORE_B" &
    PID_B=$!
    wait "$PID_A"; STATUS_A=$?
    wait "$PID_B"; STATUS_B=$?
fi

echo "cloneA simpleFoam exit status: $STATUS_A"
echo "cloneB simpleFoam exit status: $STATUS_B"

if [ "$STATUS_A" -ne 0 ] || [ "$STATUS_B" -ne 0 ]; then
    echo "FATAL: solver did not exit cleanly"
    echo "--- cloneA log tail ---"
    tail -40 "$CLONE_A/log.simpleFoam"
    echo "--- cloneA stderr ---"
    cat "$CLONE_A/log.err"
    echo "--- cloneB log tail ---"
    tail -40 "$CLONE_B/log.simpleFoam"
    echo "--- cloneB stderr ---"
    cat "$CLONE_B/log.err"
    exit 1
fi

# compare at the final written time; both clones must have reached the same one
TA=$(ls "$CLONE_A" | grep -E '^[0-9]+$' | sort -n | tail -n 1)
TB=$(ls "$CLONE_B" | grep -E '^[0-9]+$' | sort -n | tail -n 1)
if [ "$TA" != "$TB" ] || [ "$TA" = "$RESTART" ] || [ ! -f "$CLONE_A/$TA/U" ]; then
    echo "FATAL: final time directories differ or are missing (A: $TA, B: $TB, restart $RESTART)"
    ls "$CLONE_A"
    ls "$CLONE_B"
    exit 1
fi
[ "$TA" = "$END" ] || echo "NOTE: both clones stopped at $TA before endTime $END (residualControl); compared there"

# ---------------------------------------------------------------------
# 3. Compare U, p, nuTilda cell by cell (Python, ml env)
# ---------------------------------------------------------------------
echo
echo "=== 3. comparing U, p, nuTilda at time $TA (tolerance $REL_TOL) ==="

source "$FIML_ROOT/env/activate_ml.sh"

python3 "$SCRIPT_DIR/field_compare.py" "$CLONE_A/$TA" "$CLONE_B/$TA" "$REL_TOL"
CMP_STATUS=$?
if [ "$CMP_STATUS" -ne 0 ]; then
    FAIL=1
fi

# ---------------------------------------------------------------------
# 4. Feature range check on cloneB's eta1..eta7 (writeFeatures true)
# ---------------------------------------------------------------------
echo
echo "=== 4. eta1..eta7 range check (cloneB, time $TA) ==="

python3 "$SCRIPT_DIR/feature_range_check.py" "$CLONE_B/$TA"
RANGE_STATUS=$?
if [ "$RANGE_STATUS" -ne 0 ]; then
    FAIL=1
fi

echo
if [ "$FAIL" -ne 0 ]; then
    echo "###############################################################"
    echo "# BETA EQUIVALENCE TEST: FAILED"
    echo "###############################################################"
    exit 1
fi

echo "###############################################################"
echo "# BETA EQUIVALENCE TEST: PASSED"
echo "###############################################################"
exit 0
