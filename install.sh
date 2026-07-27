#!/usr/bin/env bash
# One-command installer for dronestrata.
#
#   ./install.sh              install the runtime into ./.venv
#   ./install.sh --with-test  also install the developer test runner
#
# Designed to survive the common fresh-machine problems:
#   - Ubuntu/Debian/WSL without python3-venv (no ensurepip): pip is
#     bootstrapped from the official get-pip.py instead of failing.
#   - Re-running is always safe; a broken .venv is rebuilt.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
VENV="$HERE/.venv"
say()  { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# Do not strand tools/projects created by older portable checkouts. A clean
# clone still follows XDG_DATA_HOME unless the operator sets DRONESTRATA_HOME.
if [ -z "${DRONESTRATA_HOME:-}" ] && { [ -d "$HERE/.dronestrata_ops" ] || [ -d "$HERE/.dronestrata_tools" ]; }; then
    export DRONESTRATA_HOME="$HERE"
fi

EXTRAS=""
for argument in "$@"; do
    case "$argument" in
        --with-test) EXTRAS="[test]" ;;
        --no-test) ;; # Backward-compatible runtime-only spelling.
        -h|--help)
            printf 'Usage: %s [--with-test]\n' "$0"
            exit 0
            ;;
        *) fail "Unknown install option: $argument" ;;
    esac
done

# Managed MicMac/COLMAP artifacts are verified only for Linux x86-64. Do not
# silently install a binary for a merely similar platform.
SYSTEM="$(uname -s)"
MACHINE="$(uname -m)"
if [ "$SYSTEM" != "Linux" ] || { [ "$MACHINE" != "x86_64" ] && [ "$MACHINE" != "amd64" ]; }; then
    say "The UI supports $SYSTEM $MACHINE; automatic map-engine installation is not verified on this platform"
    say "You can still start dronestrata and connect a compatible MicMac, COLMAP, or ODM engine"
fi

# Leave enough room for the application, wheel build, and normal runtime state.
AVAILABLE_KB="$(df -Pk "$HERE" | awk 'NR==2 {print $4}')"
MIN_INSTALL_KB=$((768 * 1024))
[ "${AVAILABLE_KB:-0}" -ge "$MIN_INSTALL_KB" ] \
    || fail "At least 768 MiB free is required for the application environment; only $(( ${AVAILABLE_KB:-0} / 1024 )) MiB is available. Map-engine installs perform their own larger preflight."

# --- 1. Find a suitable Python ---------------------------------------------
PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 \
        && "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        PYTHON="$(command -v "$candidate")"
        break
    fi
done
[ -n "$PYTHON" ] || fail "Python 3.11+ was not found. Install a user-accessible Python from python.org or your OS package manager, then re-run."
say "Using $($PYTHON --version) at $PYTHON"

# --- 2. Create (or repair) the virtual environment --------------------------
if [ -x "$VENV/bin/python" ] \
    && ! "$VENV/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
    say "Replacing incompatible $($VENV/bin/python --version 2>&1) environment"
    rm -rf "$VENV"
fi
if [ ! -x "$VENV/bin/python" ]; then
    rm -rf "$VENV"
    say "Creating virtual environment at .venv"
    if ! "$PYTHON" -m venv "$VENV" >/dev/null 2>&1; then
        say "python3-venv/ensurepip is not available; bootstrapping pip manually"
        "$PYTHON" -m venv --without-pip "$VENV" \
            || fail "Could not create a local virtual environment with this Python installation."
        GETPIP="$VENV/get-pip.py"
        GETPIP_URL="https://bootstrap.pypa.io/get-pip.py"
        GETPIP_SHA256="a341e1a43e38001c551a1508a73ff23636a11970b61d901d9a1cad2a18f57055"
        if command -v curl >/dev/null 2>&1; then
            curl -fsSL "$GETPIP_URL" -o "$GETPIP"
        elif command -v wget >/dev/null 2>&1; then
            wget -qO "$GETPIP" "$GETPIP_URL"
        else
            fail "Neither curl nor wget is available to download the checksum-pinned pip bootstrap."
        fi
        ACTUAL_SHA256="$($PYTHON -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$GETPIP")"
        [ "$ACTUAL_SHA256" = "$GETPIP_SHA256" ] \
            || fail "The pip bootstrap checksum changed; refusing to execute unverified downloaded code."
        "$VENV/bin/python" "$GETPIP" "pip==26.1.2" --quiet
        rm -f "$GETPIP"
    fi
fi

# Ensure pip works inside the venv even if the venv pre-existed without it.
if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    say "Repairing pip inside .venv"
    GETPIP_URL="https://bootstrap.pypa.io/get-pip.py"
    GETPIP_SHA256="a341e1a43e38001c551a1508a73ff23636a11970b61d901d9a1cad2a18f57055"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$GETPIP_URL" -o "$VENV/get-pip.py"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$VENV/get-pip.py" "$GETPIP_URL"
    else
        fail "Neither curl nor wget is available to repair pip."
    fi
    ACTUAL_SHA256="$($PYTHON -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$VENV/get-pip.py")"
    [ "$ACTUAL_SHA256" = "$GETPIP_SHA256" ] \
        || fail "The pip bootstrap checksum changed; refusing to execute unverified downloaded code."
    "$VENV/bin/python" "$VENV/get-pip.py" "pip==26.1.2" --quiet
    rm -f "$VENV/get-pip.py"
fi

# --- 3. Install dronestrata ----------------------------------------------------
say "Installing dronestrata${EXTRAS} into .venv"
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check --no-cache-dir ".${EXTRAS:+$EXTRAS}" \
    || fail "Python package installation failed. Check the network connection and the messages above, then re-run this command."

# --- 4. Verify and report ----------------------------------------------------
VERIFY_DIR="$(mktemp -d)"
trap 'rm -rf "$VERIFY_DIR"' EXIT
(
cd "$VERIFY_DIR"
PYTHONPATH="" "$VENV/bin/python" -P - <<PYEOF
from pathlib import Path
import dronestrata
from dronestrata.dependency_doctor import dependency_status
from dronestrata.paths import DEFAULT_PROFILE_PATH, LEGACY_ORTHO_ROOT, LEGACY_PLANNER_WEB, SUITE_WEB

venv = Path("$VENV").resolve()
module_path = Path(dronestrata.__file__).resolve()
if not module_path.is_relative_to(venv):
    raise SystemExit(f"Wheel verification imported dronestrata from {module_path}, not the private environment {venv}.")

required_assets = [
    SUITE_WEB / "index.html",
    DEFAULT_PROFILE_PATH,
    LEGACY_PLANNER_WEB / "index.html",
    LEGACY_ORTHO_ROOT / "pipeline.py",
]
missing_assets = [str(path) for path in required_assets if not path.exists()]
if missing_assets:
    raise SystemExit("Installed wheel is incomplete; missing runtime assets: " + ", ".join(missing_assets))

data = dependency_status()
print()
print("System check:")
for check in data["checks"]:
    mark = {"ok": "+", "fixable": "!", "missing": "!" if check["required"] else "-", "unavailable": "-"}.get(check["status"], "?")
    optional = "" if check["required"] else " (optional)"
    print(f"  [{mark}] {check['label']}{optional}: {check['detail']}")
print()
print(data["summary"])
PYEOF
)
rm -rf "$VERIFY_DIR"
trap - EXIT

say "Install complete."
echo
echo "Start the suite with:   ./start.sh        (the browser opens automatically)"
echo "Run the test suite:     .venv/bin/python -m pytest"
echo "Anything still marked [!] above can be repaired from the UI's System check panel."
