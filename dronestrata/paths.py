# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import os
from pathlib import Path


# The wheel contains three sibling packages.  Keep their immutable assets tied
# to the distribution location; never derive them from cwd or the writable data
# directory.  PACKAGE_ROOT is retained as a compatibility alias for callers.
DISTRIBUTION_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = DISTRIBUTION_ROOT
SOURCE_CHECKOUT = (DISTRIBUTION_ROOT / "pyproject.toml").is_file()


def _resolved_env_path(name: str) -> Path | None:
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve(strict=False) if raw else None


# Legacy pre-rename variables remain readable so existing installations keep
# their state after upgrading; new deployments should set DRONESTRATA_*.
_configured_home = _resolved_env_path("DRONESTRATA_HOME") or _resolved_env_path("DRONESUIT_HOME")
_xdg_data_home = Path(
    os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")
).expanduser().resolve(strict=False)
_legacy_source_state = SOURCE_CHECKOUT and any(
    (DISTRIBUTION_ROOT / name).exists()
    for name in (".dronestrata_ops", ".dronestrata_tools", ".dronesuit_ops", ".dronesuit_tools")
)

if _configured_home is not None:
    RUNTIME_ROOT = _configured_home
elif (
    os.environ.get("DRONESTRATA_PORTABLE") == "1"
    or os.environ.get("DRONESUIT_PORTABLE") == "1"
    or _legacy_source_state
):
    # Preserve existing portable/source state.  A clean clone uses XDG by
    # default, so cloning or upgrading the application cannot delete projects.
    RUNTIME_ROOT = DISTRIBUTION_ROOT
else:
    RUNTIME_ROOT = (_xdg_data_home / "dronestrata").resolve(strict=False)

_configured_workspace = _resolved_env_path("DRONESTRATA_WORKSPACE")
if _configured_workspace is not None:
    WORKSPACE_ROOT = _configured_workspace
elif SOURCE_CHECKOUT:
    WORKSPACE_ROOT = DISTRIBUTION_ROOT
else:
    # An installed command works on the folder it was launched from while all
    # managed state remains under RUNTIME_ROOT.
    WORKSPACE_ROOT = Path.cwd().resolve(strict=False)

LEGACY_MISSION_ROOT = DISTRIBUTION_ROOT / "drone_mission_gen_codex"
LEGACY_ORTHO_ROOT = DISTRIBUTION_ROOT / "orthoGEN"
LEGACY_PLANNER_WEB = LEGACY_MISSION_ROOT / "web"
OP_LOG_DIR = RUNTIME_ROOT / ".dronestrata_ops"
PROFILE_SEED_PATH = LEGACY_MISSION_ROOT / "profiles" / "mini5_candidate.json"
# Compatibility profiles are operator-derived state.  The packaged candidate is
# an immutable seed; verified controller evidence is written only below the
# private runtime root so wheel/source upgrades cannot overwrite it.
ACTIVE_PROFILE_PATH = OP_LOG_DIR / "planner" / "profiles" / "active.json"
# Legacy asset checks imported this name before mutable runtime state existed.
# New code must use ACTIVE_PROFILE_PATH for writes.
DEFAULT_PROFILE_PATH = PROFILE_SEED_PATH
SUITE_WEB = Path(__file__).resolve().parent / "web"
MANAGED_TOOLS_ROOT = RUNTIME_ROOT / ".dronestrata_tools"
MANAGED_MICMAC_ROOT = MANAGED_TOOLS_ROOT / "micmac"
