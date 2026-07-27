# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dronestrata.dense_ablation import ABLATION_SCHEMA, _record_terminal_failure


def test_terminal_failure_updates_primary_ablation_manifest(tmp_path: Path) -> None:
    output = tmp_path / "ablation"
    output.mkdir()
    (output / "ablation_manifest.json").write_text(
        json.dumps({
            "schema": ABLATION_SCHEMA,
            "status": "running",
            "started_at": "2026-07-16T20:00:00Z",
            "timings_seconds": {"dense_stereo_and_fusion": 91.5},
        }),
        encoding="utf-8",
    )

    failure, exit_code = _record_terminal_failure(
        output,
        tmp_path / "source",
        RuntimeError("surface continuity rejected"),
    )

    failure_bytes = (output / "ablation_failure.json").read_bytes()
    manifest = json.loads((output / "ablation_manifest.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert failure["status"] == "failed"
    assert manifest["status"] == "failed"
    assert manifest["failure"]["error"] == "surface continuity rejected"
    assert manifest["failure"]["sha256"] == hashlib.sha256(failure_bytes).hexdigest()
    assert manifest["timings_seconds"] == {"dense_stereo_and_fusion": 91.5}
    assert manifest["elapsed_seconds"] >= 0
