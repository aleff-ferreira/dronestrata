# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from dronestrata import photo_map_engine
from orthoGEN import pipeline as micmac_pipeline


SOURCE_PATH = Path(micmac_pipeline.__file__ or "")


def _status_text(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else "{}"
            for value in node.values
        )
    return None


def _declared_status_transitions() -> set[tuple[str, str]]:
    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"))
    transitions: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_set_status"
            and len(node.args) >= 2
        ):
            continue
        status = _status_text(node.args[0])
        stage_node = node.args[1]
        if status is not None and isinstance(stage_node, ast.Constant) and isinstance(stage_node.value, str):
            transitions.add((status, stage_node.value))
    return transitions


def test_micmac_state_always_emits_a_valid_explicit_stage() -> None:
    pipeline = micmac_pipeline.MicMacPipeline()

    assert pipeline._state()["stage"] == "prepare_dataset"
    pipeline._set_status("Tawny (mosaic)", "build_orthomosaic")
    assert pipeline._state()["stage"] == "build_orthomosaic"

    with pytest.raises(ValueError, match="Unknown canonical progress stage"):
        pipeline._set_status("Ambiguous work", "processing")


def test_micmac_stage_vocabulary_matches_the_orchestrator_contract() -> None:
    expected = set(photo_map_engine.PROGRESS_RANGES) - {"ready", "stopped", "failed"}
    assert micmac_pipeline.CANONICAL_PROGRESS_STAGES == frozenset(expected)


def test_micmac_status_transitions_cover_each_canonical_pipeline_phase() -> None:
    transitions = _declared_status_transitions()
    expected = {
        ("Preparing dataset", "prepare_dataset"),
        ("Tapioca (standard)", "match_photos"),
        ("Tapas calibration ({})", "calibrate_camera"),
        ("Tapas (standard)", "solve_cameras"),
        ("Global Tapioca for stitching", "merge_alignment"),
        ("Campari refinement", "refine_alignment"),
        ("Georeferencing", "georeference"),
        ("Malt Ortho (dense)", "build_surface"),
        ("Tawny (mosaic)", "build_orthomosaic"),
        ("Shared raster and overlap QA", "inspect_outputs"),
        ("Validating product integrity", "inspect_outputs"),
    }
    assert expected <= transitions


def test_micmac_status_changes_cannot_bypass_the_stage_contract() -> None:
    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"))
    direct_writes = []
    invalid_stages = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Attribute) and target.attr == "current_status" for target in targets):
                direct_writes.append(node.lineno)
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_set_status"
            and len(node.args) >= 2
        ):
            continue
        stage_node = node.args[1]
        if isinstance(stage_node, ast.Constant) and stage_node.value not in micmac_pipeline.CANONICAL_PROGRESS_STAGES:
            invalid_stages.append((node.lineno, stage_node.value))

    # Initialization and the validated helper assignment are the only direct writes.
    assert len(direct_writes) == 2
    assert invalid_stages == []
