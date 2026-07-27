# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from dronestrata import colmap_engine, odm_engine, photo_map_engine


def test_colmap_canonical_progress_keys_match_orchestrator_contract() -> None:
    assert colmap_engine._CANONICAL_PROGRESS_STAGES == frozenset(
        photo_map_engine.PROGRESS_RANGES
    )


def test_colmap_stream_preserves_status_and_emits_explicit_stage(tmp_path: Path) -> None:
    updates = colmap_engine._stream(
        ["colmap", "feature_extractor"],
        "COLMAP feature extraction (GPU)",
        tmp_path,
        progress_stage="match_photos",
    )
    first = next(updates)
    updates.close()

    assert first["status"] == "COLMAP feature extraction (GPU)"
    assert first["stage"] == "match_photos"
    assert first["log"] == "$ colmap feature_extractor"


def test_colmap_stream_rejects_noncanonical_stage(tmp_path: Path) -> None:
    updates = colmap_engine._stream(
        ["colmap", "mapper"],
        "COLMAP mapper",
        tmp_path,
        progress_stage="mapping",
    )
    with pytest.raises(ValueError, match="Unknown canonical progress stage"):
        next(updates)


@pytest.mark.parametrize("module", [colmap_engine, odm_engine])
def test_engine_dict_updates_always_declare_progress_stage(module: object) -> None:
    source_path = Path(module.__file__ or "")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    missing: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Yield) or not isinstance(node.value, ast.Dict):
            continue
        keys = {
            key.value
            for key in node.value.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        if "stage" not in keys:
            missing.append(node.lineno)
    assert missing == []


def test_every_colmap_subprocess_declares_canonical_progress_stage() -> None:
    source_path = Path(colmap_engine.__file__ or "")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    missing: list[int] = []
    invalid: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_stream"
        ):
            continue
        keyword = next(
            (item for item in node.keywords if item.arg == "progress_stage"),
            None,
        )
        if keyword is None:
            missing.append(node.lineno)
        elif isinstance(keyword.value, ast.Constant):
            value = str(keyword.value.value)
            if value not in photo_map_engine.PROGRESS_RANGES:
                invalid.append((node.lineno, value))
    assert missing == []
    assert invalid == []


def test_aliked_recovery_uses_the_refinement_progress_stage() -> None:
    source = Path(colmap_engine.__file__ or "").read_text(encoding="utf-8")
    recovery = source[source.index("def _run_aliked_recovery("):source.index("@dataclass(frozen=True)", source.index("def _run_aliked_recovery("))]

    assert 'progress_stage="solve_cameras"' not in recovery
    assert recovery.count('progress_stage="refine_alignment"') == 3

    orchestration = source[source.index("needs_aliked_recovery = ("):source.index("all_candidates.sort", source.index("needs_aliked_recovery = (") + 1)]
    # Two emissions belong to ALIKED orchestration; the GPS-prior alignment
    # refinement block that follows it reuses the same canonical stage for
    # its status and containment yields.
    assert orchestration.count('"stage": "refine_alignment"') == 4


def test_odm_log_phase_decoder_is_monotonic() -> None:
    stage = "prepare_dataset"
    stages = []
    for line in (
        "Running OpenSfM detect_features",
        "Running reconstruct.py",
        "Running OpenMVS dense point cloud",
        "Running odm_georeferencing stage",
        "Running odm_orthophoto stage",
    ):
        stage = odm_engine._odm_progress_stage(line, stage)
        stages.append(stage)

    assert stages == [
        "match_photos",
        "solve_cameras",
        "build_surface",
        "build_surface",
        "build_orthomosaic",
    ]
    assert odm_engine._odm_progress_stage(
        "Running odm_georeferencing stage",
        "solve_cameras",
    ) == "georeference"
