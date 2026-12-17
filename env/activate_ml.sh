# Source this to get the Python environment for the FIML drivers.
# FIML_VENV, if set, is a virtual environment to activate first.
export FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[ -n "$FIML_VENV" ] && source "$FIML_VENV/bin/activate"
export PYTHONPATH="$FIML_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
