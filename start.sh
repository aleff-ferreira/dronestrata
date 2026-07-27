#!/usr/bin/env bash
# Install when needed, then start the dronestrata UI. Arguments are passed to the
# launcher, e.g. ./start.sh --host 0.0.0.0 --allow-insecure-lan --port 9000 --no-open
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$HERE/.venv/bin/python" ] \
    || ! "$HERE/.venv/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
    printf 'dronestrata needs a compatible runtime; creating its private environment now.\n'
    "$HERE/install.sh" --no-test
fi
cd "$HERE"

# Preserve an existing portable checkout. Clean clones and installed wheels use
# DRONESTRATA_HOME/XDG_DATA_HOME unless the operator chooses another location.
if [ -z "${DRONESTRATA_HOME:-}" ] && { [ -d "$HERE/.dronestrata_ops" ] || [ -d "$HERE/.dronestrata_tools" ]; }; then
    export DRONESTRATA_HOME="$HERE"
fi

if ! "$HERE/.venv/bin/python" -P -c '
from importlib.metadata import version
expected = {"Pillow": "12.3.0", "ExifRead": "3.5.1", "numpy": "2.5.1"}
raise SystemExit(0 if all(version(name) == wanted for name, wanted in expected.items()) else 1)
' >/dev/null 2>&1; then
    printf 'The local environment is incomplete; repairing it now.\n'
    "$HERE/install.sh" --no-test
fi

TOOLS_ROOT="$("$HERE/.venv/bin/python" -c 'from dronestrata.paths import MANAGED_TOOLS_ROOT; print(MANAGED_TOOLS_ROOT)')"
export PATH="$TOOLS_ROOT/env/bin:$TOOLS_ROOT/env_micmac_build/bin:$TOOLS_ROOT/env_colmap/bin:$TOOLS_ROOT/micmac/bin:$PATH"
export MAMBA_ROOT_PREFIX="$TOOLS_ROOT/mamba_root"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec "$HERE/.venv/bin/python" -c \
    'import sys; from dronestrata.safe_ops import launcher_main; raise SystemExit(launcher_main(sys.argv[1:]))' \
    "$@"
