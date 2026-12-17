# Source this to put OpenFOAM v2412 (ESI, OpenCFD) on the path, set FIML_ROOT, and
# point the four custom libraries at build/lib (where `wmake libso` installs them).
# OPENFOAM_BASHRC overrides the default Ubuntu package location.
export FIML_ROOT="${FIML_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${OPENFOAM_BASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}"
export FOAM_USER_LIBBIN="$FIML_ROOT/build/lib"
mkdir -p "$FOAM_USER_LIBBIN"
export LD_LIBRARY_PATH="$FOAM_USER_LIBBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
