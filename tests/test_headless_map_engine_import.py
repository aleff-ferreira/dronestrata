# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import sys

from dronestrata.paths import LEGACY_ORTHO_ROOT


def test_headless_map_engine_imports_declared_metadata_dependencies() -> None:
    if str(LEGACY_ORTHO_ROOT) not in sys.path:
        sys.path.insert(0, str(LEGACY_ORTHO_ROOT))

    import exifread  # noqa: F401
    from pipeline import MicMacPipeline

    assert MicMacPipeline.__name__ == "MicMacPipeline"
