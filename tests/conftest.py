# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MISSION_ROOT = ROOT / "drone_mission_gen_codex"

for path in (ROOT, MISSION_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
