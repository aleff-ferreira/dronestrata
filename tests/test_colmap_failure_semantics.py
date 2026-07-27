# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dronestrata import colmap_engine, georeference, hardware
from dronestrata.photo_map_engine import MapBuildManager, config_from_payload


def _gpu_option(command: list[str], option: str) -> str:
    return command[command.index(option) + 1]


def test_hardware_selected_nonzero_gpu_becomes_the_only_visible_logical_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    profile = {
        "engine_gpu": {
            "selected_gpu_index": 3,
            "selected_gpu": {"index": "3", "name": "GPU three"},
        },
        "recommended": {"gpu_index": 2},
    }

    routing = colmap_engine._resolve_cuda_routing(environ={}, hardware_profile=profile)
    token = colmap_engine._CUDA_ROUTING_CONTEXT.set(routing)
    try:
        child_env = colmap_engine._base_env()
    finally:
        colmap_engine._CUDA_ROUTING_CONTEXT.reset(token)

    assert routing["source"] == "hardware_detection"
    assert routing["selection_field"] == "engine_gpu.selected_gpu_index"
    assert routing["visible_devices"] == "3"
    assert routing["logical_gpu_index"] == 0
    assert routing["exclusive_visibility"] is True
    assert child_env["CUDA_VISIBLE_DEVICES"] == "3"
    assert "CUDA_VISIBLE_DEVICES" not in colmap_engine.os.environ


def test_operator_cuda_visibility_takes_precedence_without_hardware_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        hardware,
        "detect_hardware",
        lambda: pytest.fail("explicit CUDA visibility must bypass hardware probing"),
    )

    routing = colmap_engine._resolve_cuda_routing(
        environ={"CUDA_VISIBLE_DEVICES": "GPU-operator-choice"},
    )

    assert routing["source"] == "operator_environment"
    assert routing["operator_override"] is True
    assert routing["visible_devices"] == "GPU-operator-choice"
    assert routing["selected_device_selector"] == "GPU-operator-choice"
    assert routing["logical_gpu_index"] == 0


def test_every_colmap_cuda_command_uses_logical_gpu_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    standard_extractor = colmap_engine._feature_extractor_command(
        "colmap",
        tmp_path / "standard.db",
        tmp_path / "images",
        tiepoint_profile="standard",
    )
    standard_matcher = colmap_engine._matcher_command(
        "colmap",
        "spatial_matcher",
        tmp_path / "standard.db",
        tiepoint_profile="standard",
    )
    aliked_extractor = colmap_engine._aliked_feature_extractor_command(
        "colmap",
        tmp_path / "aliked.db",
        tmp_path / "images",
        model_path=tmp_path / "extractor.onnx",
    )
    aliked_matcher = colmap_engine._aliked_matcher_command(
        "colmap",
        "spatial_matcher",
        tmp_path / "aliked.db",
        model_path=tmp_path / "matcher.onnx",
    )
    observed: list[list[str]] = []

    def fake_stream(command, *_args, **_kwargs):
        observed.append(command)
        yield {"running": True}

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    dense = colmap_engine._dense(
        "colmap",
        tmp_path / "images",
        tmp_path / "model",
        tmp_path / "dense",
        tmp_path,
    )
    next(dense)
    next(dense)
    dense.close()

    assert _gpu_option(standard_extractor, "--FeatureExtraction.gpu_index") == "0"
    assert _gpu_option(standard_matcher, "--FeatureMatching.gpu_index") == "0"
    assert _gpu_option(aliked_extractor, "--FeatureExtraction.gpu_index") == "0"
    assert _gpu_option(aliked_matcher, "--FeatureMatching.gpu_index") == "0"
    patch_match = next(command for command in observed if "patch_match_stereo" in command)
    assert _gpu_option(patch_match, "--PatchMatchStereo.gpu_index") == "0"


def test_georeference_error_retains_original_code_context_and_evidence_paths(tmp_path: Path) -> None:
    qa = tmp_path / "QA"
    qa.mkdir()
    for name in ("georeference.json", "georeference_preflight.json", "registration.json"):
        (qa / name).write_text("{}", encoding="utf-8")
    error = georeference.GeoreferenceError(
        "insufficient_3d_gps_controls",
        "Only four photos have complete 3D GPS metadata",
        {"complete_3d_fix_count": 4, "minimum_3d_fix_count": 6},
    )

    failure = colmap_engine._unexpected_pipeline_failure(error, run_dir=tmp_path)

    assert failure["schema"] == "dronestrata.pipeline-failure/v1"
    assert failure["status"] == "action_required"
    assert failure["category"] == "georeference"
    assert failure["stage"] == "georeference"
    assert failure["code"] == error.code
    assert failure["retryable"] is False
    assert failure["overrideable"] is False
    assert failure["evidence"]["original_error"] == error.to_json()
    assert failure["evidence"]["context"] == error.context
    assert failure["evidence"]["georeference_manifest_path"] == str(qa / "georeference.json")
    assert all(action["code"] != "retry" for action in failure["actions"])


def test_global_raster_footprint_mismatch_is_a_nonretryable_placement_rejection() -> None:
    error = georeference.GeoreferenceError(
        "raster_footprint_mismatch",
        "The raster does not overlap the GPS footprint",
        {
            "gps_footprint": [410000.0, 9100000.0, 410400.0, 9100400.0],
            "overlaps_expected_gps_footprint": False,
        },
    )

    failure = colmap_engine._unexpected_pipeline_failure(error)

    assert failure["status"] == "rejected"
    assert failure["category"] == "georeference"
    assert failure["code"] == "raster_footprint_mismatch"
    assert failure["retryable"] is False
    assert "Global map placement failed validation" in failure["summary"]
    assert [action["code"] for action in failure["actions"]] == [
        "inspect_georeference_evidence",
        "review_photo_gps",
    ]


def test_run_emits_original_georeference_failure_instead_of_generic_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(6):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    output = tmp_path / "run"
    error = georeference.GeoreferenceError(
        "controls_inconsistent",
        "Camera and GPS controls disagree",
        {"inliers": 3, "controls": 6, "minimum": 6},
    )

    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(colmap_engine, "colmap_recovery_preflight", lambda _mode: {"ok": True})
    monkeypatch.setattr(
        colmap_engine,
        "_resolve_cuda_routing",
        lambda: {
            "schema": "dronestrata.cuda-routing/v1",
            "status": "selected",
            "source": "test",
            "operator_override": False,
            "visible_devices": "2",
            "selected_device_selector": "2",
            "logical_gpu_index": 0,
            "exclusive_visibility": True,
        },
    )

    def fail_preflight(_paths, evidence_path):
        colmap_engine._write_json_atomic(evidence_path, {
            "schema": "dronestrata.georeference-preflight/v1",
            "ok": False,
            "status": "failed",
            "failure": error.to_json(),
            "extraction_issues": [],
        })
        raise error

    monkeypatch.setattr(colmap_engine, "_global_georeference_preflight", fail_preflight)

    updates = list(colmap_engine.run_colmap(photos, output, require_utm=True))
    failure = updates[-1]["failure"]

    assert updates[-1]["status"] == "action_required"
    assert updates[-1]["stage"] == "georeference"
    assert failure["code"] == "controls_inconsistent"
    assert failure["category"] == "georeference"
    assert failure["retryable"] is False
    assert failure["evidence"]["original_error"] == error.to_json()
    assert json.loads((output / "QA" / "georeference.json").read_text(encoding="utf-8"))["failure"] == error.to_json()


def test_prepare_dataset_catch_preserves_typed_failure_status_and_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(2):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    error = georeference.GeoreferenceError(
        "gps_missing",
        "The selected files contain no complete GPS fixes",
        {"complete_3d_fix_count": 0},
    )

    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(colmap_engine, "colmap_recovery_preflight", lambda _mode: {"ok": True})
    monkeypatch.setattr(colmap_engine, "_source_manifest", lambda *_args, **_kwargs: (_ for _ in ()).throw(error))

    final = list(colmap_engine.run_colmap(photos, tmp_path / "run", require_utm=True))[-1]

    assert final["status"] == "action_required"
    assert final["stage"] == "georeference"
    assert final["failure"]["code"] == "gps_missing"
    assert final["failure"]["retryable"] is False


def test_map_manager_persists_nonretryable_georeference_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    error = georeference.GeoreferenceError(
        "raster_footprint_mismatch",
        "The generated map does not overlap the accepted GPS footprint",
        {"overlaps_expected_gps_footprint": False},
    )
    failure = colmap_engine._georeference_pipeline_failure(error)
    assert failure is not None

    def rejected_run(_photos, output, **_kwargs):
        run_dir = Path(output)
        (run_dir / "QA").mkdir(parents=True)
        yield {
            "status": failure["status"],
            "stage": failure["stage"],
            "running": False,
            "ok": False,
            "run_dir": str(run_dir),
            "failure": failure,
            "log": failure["summary"],
        }

    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(colmap_engine, "run_colmap", rejected_run)
    config = config_from_payload({
        "engine": "colmap",
        "output_root": str(tmp_path / "runs"),
        "recovery_matching": "off",
    })
    manager = MapBuildManager()

    assert manager.start(str(photos), config)["ok"] is True
    assert manager.wait(timeout=3) is True
    snapshot = manager.snapshot()

    assert snapshot["status"] == "rejected"
    assert snapshot["stage"] == "georeference"
    assert snapshot["failure"]["code"] == "raster_footprint_mismatch"
    assert snapshot["failure"]["retryable"] is False
