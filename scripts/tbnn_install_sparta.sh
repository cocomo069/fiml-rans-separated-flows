#!/bin/bash
# tbnn_install_sparta.sh: install the refactored SpaRTA library (built as libkOmegaSSTSpaRTA_staging.so)
# under the real name libkOmegaSSTSpaRTA.so, only if
#   (a) gate V0 passed in results/tbnn_verification.json, and
#   (b) no process has libkOmegaSSTSpaRTA.so mapped and no simpleFoam runs a periodic_hills/*_SST case
#       (cwd or -case argument), because scripts/sst_queue.sh loads that library for every SST baseline.
# The replacement is an atomic rename of a complete copy. The previous binary is kept under
# runs/tbnn_verify/sparta_src_before_refactor/. Exit 0 installed, 3 pending (busy), 1 refused.
FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export FIML_ROOT
cd "$HOME" || exit 1
source "$FIML_ROOT/env/activate.sh" >/dev/null 2>&1
L=$FOAM_USER_LIBBIN
REAL=$L/libkOmegaSSTSpaRTA.so
STG=$L/libkOmegaSSTSpaRTA_staging.so
KEEP=$FIML_ROOT/runs/tbnn_verify/sparta_src_before_refactor
[ -f "$STG" ] || { echo "REFUSED: no staging library"; exit 1; }
python3 - <<'PY' || { echo "REFUSED: gate V0 has not passed"; exit 1; }
import json, pathlib, sys
p = pathlib.Path.home() / "fiml/results/tbnn_verification.json"
d = json.loads(p.read_text())
sys.exit(0 if d.get("V0", {}).get("pass") is True else 1)
PY

busy() {
  local b=0 p cwd cmd
  for p in $(pgrep -x simpleFoam); do
    cwd=$(readlink -f /proc/$p/cwd 2>/dev/null)
    cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
    case "$cwd $cmd" in *periodic_hills/*_SST*) echo "busy: simpleFoam $p cwd=$cwd cmd=$cmd"; b=1 ;; esac
  done
  for m in $(grep -ls "libkOmegaSSTSpaRTA\.so$" /proc/[0-9]*/maps 2>/dev/null); do
    echo "busy: $(dirname "$m") has libkOmegaSSTSpaRTA.so mapped"; b=1
  done
  return $b
}

if ! busy; then echo "PENDING: library in use, not installed"; exit 3; fi
mkdir -p "$KEEP"
[ -f "$KEEP/libkOmegaSSTSpaRTA.so.before_refactor" ] || cp -p "$REAL" "$KEEP/libkOmegaSSTSpaRTA.so.before_refactor"
cp "$STG" "$REAL.tmp_install" || { echo "REFUSED: copy failed"; exit 1; }
if ! busy; then rm -f "$REAL.tmp_install"; echo "PENDING: became busy during the copy"; exit 3; fi
mv -f "$REAL.tmp_install" "$REAL"
echo "installed at $(date -Is)"
md5sum "$KEEP/libkOmegaSSTSpaRTA.so.before_refactor" "$STG" "$REAL"
