# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Callable, Iterator

import pytest

from dronestrata import colmap_engine


def _write_model_count(model: Path, count: int) -> None:
    model.mkdir(parents=True)
    (model / "images.bin").write_bytes(struct.pack("<Q", count))


def _write_binary_ply_coordinates(
    path: Path,
    count: int,
    coordinate_for_index: Callable[[int], tuple[float, float, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        for index in range(count):
            x, y, z = coordinate_for_index(index)
            stream.write(struct.pack("<6f3B", x, y, z, 0.0, 0.0, 1.0, 40, 80, 20))


def _write_binary_ply(path: Path, count: int, *, collapsed: bool = False) -> None:
    _write_binary_ply_coordinates(
        path,
        count,
        lambda index: (
            0.0 if collapsed else float(index % 400) * 0.2,
            0.0 if collapsed else float(index // 400) * 0.2,
            12.0,
        ),
    )


def _drain(generator: Iterator[dict]) -> tuple[list[dict], Path]:
    updates: list[dict] = []
    while True:
        try:
            updates.append(next(generator))
        except StopIteration as stopped:
            return updates, stopped.value


def _install_fusion_outputs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    primary_points: int,
    recovery_points: int,
) -> list[tuple[str, list[str]]]:
    calls: list[tuple[str, list[str]]] = []

    def fake_stream(command, stage, run_dir, *, progress_stage, stop_event=None):
        calls.append((stage, command))
        if "stereo_fusion" in command:
            output = Path(command[command.index("--output_path") + 1])
            canopy = "--StereoFusion.min_num_pixels" in command
            _write_binary_ply(output, recovery_points if canopy else primary_points)
        yield {"status": stage, "running": True, "run_dir": str(run_dir)}

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    return calls


def test_filtered_surface_resolves_legacy_versioned_policy_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qa = tmp_path / "QA"
    qa.mkdir()
    (qa / "dense_fusion.json").write_text(json.dumps({
        "selected_strategy": "policy_composite(2026-07-18.1)",
        "attempts": [{
            "strategy": "policy_composite",
            "policy_version": "2026-07-18.1",
            "audit": {
                "point_count": 2_775_893,
                "thresholds": {"minimum_point_count": 247_947},
            },
        }],
    }), encoding="utf-8")
    monkeypatch.setattr(
        colmap_engine,
        "guarded_run",
        lambda *_args, **_kwargs: type("Result", (), {
            "stdout": json.dumps({"summary": {"metadata": {"count": 2_729_250}}}),
        })(),
    )

    evidence = colmap_engine._validate_filtered_dense_surface(
        "pdal",
        tmp_path / "dense" / "clean.las",
        tmp_path,
    )

    assert evidence is not None
    assert evidence["status"] == "passed"
    assert evidence["selected_strategy"] == "policy_composite"
    assert evidence["selected_strategy_version"] == "2026-07-18.1"
    assert evidence["prefilter_point_count"] == 2_775_893
    assert evidence["filtered_point_count"] == 2_729_250


def test_surface_recovery_records_exact_composite_attempt_identity_and_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dronestrata import dense_support

    dense = tmp_path / "dense"
    qa = tmp_path / "QA"
    dense.mkdir()
    qa.mkdir()
    fused = dense / "fused.ply"
    fused.write_bytes(b"geometric")
    (qa / "dense_fusion.json").write_text(json.dumps({
        "schema": "dronestrata.dense-fusion/v1",
        "expected_footprint_area_m2": 20_000.0,
        "attempts": [{
            "strategy": "geometric_consistency",
            "audit": {"point_count": 400_000},
        }],
    }), encoding="utf-8")
    monkeypatch.setattr(dense_support, "audit_depth_products", lambda *_args, **_kwargs: {
        "fusion_only_recovery_eligible": True,
        "registered_image_count": 10,
        "photometric_view_count": 10,
        "geometric_view_count": 10,
        "paired_view_count": 10,
        "photometric_valid_fraction": {"median": 0.99},
        "geometric_valid_fraction": {"median": 0.2},
        "geometric_views_below_25_percent_valid": 8,
        "geometric_consistency_spatial_risk": True,
    })

    def fake_stream(command, stage, run_dir, *, progress_stage, stop_event=None):
        del stage, run_dir, progress_stage, stop_event
        output = Path(command[command.index("--output_path") + 1])
        output.write_bytes(b"photometric")
        yield {"running": True}

    composite_path = dense / "fused.policy_composite.candidate.ply"
    composite_path.write_bytes(b"composite")
    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_compose_policy_candidate", lambda *_args: {
        "output": composite_path,
        "report": {
            "policy_version": "2026-07-18.1",
            "summary": {},
            "composite": {},
            "method_raster": "fusion_method.tif",
        },
    })
    monkeypatch.setattr(
        colmap_engine,
        "_audit_dense_fusion_candidate",
        lambda path, **_kwargs: {
            "status": "passed",
            "accepted": True,
            "point_count": 2_775_893 if "policy_composite" in Path(path).name else 3_060_365,
            "thresholds": {"minimum_point_count": 247_947},
        },
    )

    _updates, selected = _drain(colmap_engine._surface_support_recovery(
        fused,
        run_dir=tmp_path,
        recovery_workspace=None,
        registered_images=10,
        crop_bounds_xyz=None,
        stop_event=None,
    ))

    assert selected == fused
    report = json.loads((qa / "dense_fusion.json").read_text())
    assert report["selected_strategy"] == "policy_composite"
    assert report["selected_strategy_version"] == "2026-07-18.1"
    assert report["selected_attempt"] == {
        "strategy": "policy_composite",
        "version": "2026-07-18.1",
    }
    assert report["selected_point_count"] == 2_775_893


def test_saved_depth_recovery_detects_archived_surface_preflight(tmp_path: Path) -> None:
    sidecar = (
        tmp_path / "QA" / "dense_surface_attempts" / "01-geometric-spatially-incomplete"
        / "ortho_debug" / "stage_result.json"
    )
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps({
        "schema": "dronestrata.stage-result/v1",
        "component": "orthorectify",
        "code": "ortho.dsm_support",
    }), encoding="utf-8")

    assert colmap_engine._source_run_needs_saved_depth_recovery(tmp_path) is True


def test_saved_depth_recovery_is_resolved_only_by_the_bound_recovered_checkpoint(
    tmp_path: Path,
) -> None:
    sidecar = (
        tmp_path / "QA" / "dense_surface_attempts" / "01-geometric-spatially-incomplete"
        / "ortho_debug" / "stage_result.json"
    )
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps({
        "schema": "dronestrata.stage-result/v1",
        "component": "orthorectify",
        "code": "ortho.dsm_support",
    }), encoding="utf-8")
    checkpoint = tmp_path / "checkpoints" / "post_dense" / "checkpoint.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(json.dumps({"checkpoint_id": "post-dense-recovered"}), encoding="utf-8")
    recovery = tmp_path / "QA" / "dense_surface_recovery.json"
    recovery.write_text(json.dumps({
        "status": "surface_recovered_product_candidate",
        "global_surface_binding": {
            "status": "passed",
            "new_checkpoint_id": "post-dense-other",
        },
    }), encoding="utf-8")

    assert colmap_engine._source_run_needs_saved_depth_recovery(tmp_path) is True

    recovery.write_text(json.dumps({
        "status": "surface_recovered_product_candidate",
        "global_surface_binding": {
            "status": "passed",
            "new_checkpoint_id": "post-dense-recovered",
        },
    }), encoding="utf-8")

    assert colmap_engine._source_run_needs_saved_depth_recovery(tmp_path) is False


def test_sparse_geometric_fusion_recovers_with_bounded_canopy_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model"
    dense = tmp_path / "dense"
    dense.mkdir()
    _write_model_count(model, 12)
    calls = _install_fusion_outputs(
        monkeypatch,
        primary_points=1_550,
        recovery_points=50_000,
    )

    updates, selected = _drain(colmap_engine._dense(
        "colmap",
        tmp_path / "images",
        model,
        dense,
        tmp_path,
        geom_consistency=True,
        expected_footprint_area_m2=20_000.0,
    ))

    assert selected == dense / "fused.ply"
    assert selected.is_file()
    assert (dense / "fused.geometric_consistency.candidate.ply").is_file()
    assert any(update["status"] == "Recovering dense forest surface" for update in updates)
    assert any(update["status"] == "Dense forest surface recovered" for update in updates)

    fusion_commands = [command for _stage, command in calls if "stereo_fusion" in command]
    assert len(fusion_commands) == 2
    patch_match = next(command for _stage, command in calls if "patch_match_stereo" in command)
    assert patch_match[patch_match.index("--default_random_seed") + 1] == "0"
    recovery = fusion_commands[1]
    assert recovery[recovery.index("--input_type") + 1] == "photometric"
    assert recovery[-8:] == [
        "--StereoFusion.min_num_pixels",
        "2",
        "--StereoFusion.max_reproj_error",
        "4",
        "--StereoFusion.max_depth_error",
        "0.05",
        "--StereoFusion.max_normal_error",
        "30",
    ]

    evidence = json.loads((tmp_path / "QA" / "dense_fusion.json").read_text())
    assert evidence["status"] == "passed"
    assert evidence["selected_strategy"] == "canopy_tolerant_photometric"
    assert evidence["selected_point_count"] == 50_000
    assert evidence["attempts"][0]["audit"]["point_count"] == 1_550
    assert evidence["attempts"][0]["audit"]["accepted"] is False
    assert evidence["attempts"][1]["audit"]["accepted"] is True
    assert evidence["comparison"]["recovery_point_count_multiplier"] == pytest.approx(
        50_000 / 1_550
    )


def test_adequate_requested_fusion_is_preserved_without_relaxation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model"
    dense = tmp_path / "dense"
    dense.mkdir()
    _write_model_count(model, 12)
    calls = _install_fusion_outputs(
        monkeypatch,
        primary_points=50_000,
        recovery_points=0,
    )

    _updates, selected = _drain(colmap_engine._dense(
        "colmap",
        tmp_path / "images",
        model,
        dense,
        tmp_path,
        geom_consistency=True,
        expected_footprint_area_m2=20_000.0,
    ))

    fusion_commands = [command for _stage, command in calls if "stereo_fusion" in command]
    assert len(fusion_commands) == 1
    assert selected == dense / "fused.ply"
    evidence = json.loads((tmp_path / "QA" / "dense_fusion.json").read_text())
    assert evidence["selected_strategy"] == "geometric_consistency"
    assert evidence["automatic_recovery"]["attempted"] is False
    assert evidence["comparison"] == {"recovery_required": False}


def test_native_detail_primary_fusion_records_the_exact_geometric_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model"
    dense = tmp_path / "dense"
    dense.mkdir()
    _write_model_count(model, 12)
    calls = _install_fusion_outputs(
        monkeypatch,
        primary_points=0,
        recovery_points=50_000,
    )

    _updates, selected = _drain(colmap_engine._dense(
        "colmap",
        tmp_path / "images",
        model,
        dense,
        tmp_path,
        geom_consistency=True,
        expected_footprint_area_m2=20_000.0,
        primary_profile_name="native_detail_geometric",
    ))

    fusion_commands = [command for _stage, command in calls if "stereo_fusion" in command]
    assert len(fusion_commands) == 1
    assert fusion_commands[0][fusion_commands[0].index("--input_type") + 1] == "geometric"
    assert fusion_commands[0][-8:] == [
        "--StereoFusion.min_num_pixels", "2",
        "--StereoFusion.max_reproj_error", "3",
        "--StereoFusion.max_depth_error", "0.03",
        "--StereoFusion.max_normal_error", "20",
    ]
    assert selected == dense / "fused.ply"
    evidence = json.loads((tmp_path / "QA" / "dense_fusion.json").read_text())
    assert evidence["selected_strategy"] == "native_detail_geometric"
    assert evidence["attempts"][0]["profile_name"] == "native_detail_geometric"
    assert evidence["attempts"][0]["profile"]["min_num_pixels"] == 2


def test_dense_fusion_fails_closed_when_recovery_remains_sparse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model"
    dense = tmp_path / "dense"
    dense.mkdir()
    _write_model_count(model, 12)
    _install_fusion_outputs(
        monkeypatch,
        primary_points=1_550,
        recovery_points=9_302,
    )

    with pytest.raises(RuntimeError, match="dense_fusion_structurally_inadequate"):
        _drain(colmap_engine._dense(
            "colmap",
            tmp_path / "images",
            model,
            dense,
            tmp_path,
            geom_consistency=True,
            expected_footprint_area_m2=20_000.0,
        ))

    assert not (dense / "fused.ply").exists()
    evidence = json.loads((tmp_path / "QA" / "dense_fusion.json").read_text())
    assert evidence["status"] == "rejected"
    assert evidence["accepted"] is False
    assert evidence["failure"]["code"] == "dense_fusion_structurally_inadequate"
    assert evidence["failure"]["overrideable"] is False
    assert evidence["comparison"]["primary_point_count"] == 1_550
    assert evidence["comparison"]["recovery_point_count"] == 9_302


def test_dense_candidate_audit_rejects_truncation_and_collapsed_geometry(
    tmp_path: Path,
) -> None:
    truncated = tmp_path / "truncated.ply"
    _write_binary_ply(truncated, 12_000)
    truncated.write_bytes(truncated.read_bytes()[:-100])

    collapsed = tmp_path / "collapsed.ply"
    _write_binary_ply(collapsed, 12_000, collapsed=True)

    truncated_audit = colmap_engine._audit_dense_fusion_candidate(
        truncated,
        registered_images=10,
        expected_footprint_area_m2=10_000.0,
    )
    collapsed_audit = colmap_engine._audit_dense_fusion_candidate(
        collapsed,
        registered_images=10,
        expected_footprint_area_m2=10_000.0,
    )

    assert truncated_audit["accepted"] is False
    assert truncated_audit["reason_codes"] == ["invalid_or_incomplete_ply"]
    assert "truncated PLY vertex payload" in truncated_audit["message"]
    assert collapsed_audit["accepted"] is False
    assert "collapse in the horizontal plane" in collapsed_audit["message"]


def test_unreferenced_dense_audit_does_not_treat_colmap_area_as_square_metres(
    tmp_path: Path,
) -> None:
    candidate = tmp_path / "arbitrary-scale.ply"
    _write_binary_ply_coordinates(
        candidate,
        12_000,
        lambda index: (
            float(index % 400) * 100_000.0,
            float(index // 400) * 100_000.0,
            12.0,
        ),
    )

    audit = colmap_engine._audit_dense_fusion_candidate(
        candidate,
        registered_images=10,
        expected_footprint_area_m2=None,
    )

    assert audit["accepted"] is True
    assert audit["sampled_robust_xy_area_m2"] > 1_000_000_000_000.0
    assert audit["thresholds"]["density_reference_area_m2"] is None
    assert audit["points_per_density_reference_square_metre"] is None


def test_dense_audit_uses_only_points_retained_by_the_surface_crop(
    tmp_path: Path,
) -> None:
    candidate = tmp_path / "mostly-outside-crop.ply"
    retained_points = 2_500
    source_points = 20_000
    _write_binary_ply_coordinates(
        candidate,
        source_points,
        lambda index: (
            float(index % 50),
            float((index // 50) % 50),
            0.0 if index < retained_points else 100.0,
        ),
    )

    audit = colmap_engine._audit_dense_fusion_candidate(
        candidate,
        registered_images=1,
        expected_footprint_area_m2=1_000.0,
        crop_bounds_xyz=((-1.0, 50.0), (-1.0, 50.0), (-1.0, 1.0)),
    )

    assert audit["accepted"] is False
    assert "too_few_points" in audit["reason_codes"]
    assert audit["source_point_count"] == source_points
    assert audit["point_count"] == retained_points
    assert audit["crop_retained_point_count"] == retained_points
    assert audit["crop_retained_fraction"] == pytest.approx(retained_points / source_points)


def test_dense_crop_contract_uses_gps_footprint_and_robust_sparse_elevation(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    records = []
    for index in range(240):
        x = -90.0 + (index % 24) * 8.0
        y = -70.0 + (index // 24) * 14.0
        z = -82.0 + (index % 9) * 0.7
        records.append(f"{index + 1} {x} {y} {z} 0 0 0 1 1 0")
    records.extend([
        "1001 4000 0 -3000 0 0 0 1 1 0",
        "1002 0 -5000 2500 0 0 0 1 1 0",
    ])
    (model / "points3D.txt").write_text("\n".join(records) + "\n")
    manifest = tmp_path / "georeference.json"
    manifest.write_text(json.dumps({
        "schema": "dronestrata.georeference/v1",
        "status": "accepted",
        "ok": True,
        "anchor": {"x": 500_000.0, "y": 9_000_000.0, "z": 180.0},
        "projected_gps_footprint": [499_900.0, 8_999_920.0, 500_100.0, 9_000_080.0],
        "expected_horizontal_accuracy_m": 5.0,
    }))

    contract = colmap_engine._dense_crop_contract(model, manifest)

    assert contract["source"] == "gps_footprint_union_robust_sparse_support"
    assert contract["bounds_local"]["x"] == [-130.0, 130.0]
    assert contract["bounds_local"]["y"] == [-110.0, 110.0]
    assert contract["vertical_half_span_m"] == 30.0
    assert contract["bounds_local"]["z"][0] < -105.0
    assert contract["bounds_local"]["z"][1] > -55.0
    assert "[4000" not in contract["pdal_bounds"]


def test_dense_crop_contract_unions_gps_camera_bounds_with_sparse_scene_support(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    records = []
    for index in range(480):
        x = -220.0 + (index % 24) * 20.0
        y = -95.0 + (index // 24) * 10.0
        z = -82.0 + (index % 7) * 0.6
        records.append(f"{index + 1} {x} {y} {z} 0 0 0 1 1 0")
    records.extend([
        "1001 9000 0 -3000 0 0 0 1 1 0",
        "1002 0 -9000 3000 0 0 0 1 1 0",
    ])
    (model / "points3D.txt").write_text("\n".join(records) + "\n")
    manifest = tmp_path / "georeference.json"
    manifest.write_text(json.dumps({
        "schema": "dronestrata.georeference/v1",
        "status": "accepted",
        "ok": True,
        "anchor": {"x": 500_000.0, "y": 9_000_000.0, "z": 180.0},
        "projected_gps_footprint": [499_980.0, 8_999_980.0, 500_020.0, 9_000_020.0],
        "expected_horizontal_accuracy_m": 5.0,
    }))

    contract = colmap_engine._dense_crop_contract(model, manifest)

    # The camera footprint alone would produce [-50, 50] in both axes. The
    # reconstructed ground support is wider and must not be clipped to flight lines.
    assert contract["bounds_local"]["x"][0] <= -200.0
    assert contract["bounds_local"]["x"][1] >= 220.0
    assert contract["bounds_local"]["y"][0] <= -85.0
    assert contract["bounds_local"]["y"][1] >= 85.0
    assert contract["sparse_points_inside_xy"] >= 450


def test_dense_failure_retains_external_process_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model"
    dense = tmp_path / "dense"
    dense.mkdir()
    _write_model_count(model, 12)
    primary_log = tmp_path / "QA" / "process_logs" / "primary.log"
    recovery_log = tmp_path / "QA" / "process_logs" / "recovery.log"

    def fake_stream(command, stage, run_dir, *, progress_stage, stop_event=None):
        if stage == "COLMAP fusion":
            raise colmap_engine.ExternalProcessFailure(
                stage,
                17,
                command,
                ("primary diagnostic", "primary failed"),
                progress_stage=progress_stage,
                process_log=primary_log,
            )
        if stage == "COLMAP canopy-tolerant fusion recovery":
            raise colmap_engine.ExternalProcessFailure(
                stage,
                23,
                command,
                ("recovery diagnostic", "recovery failed"),
                progress_stage=progress_stage,
                process_log=recovery_log,
            )
        yield {"status": stage, "running": True, "run_dir": str(run_dir)}

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)

    with pytest.raises(colmap_engine.PipelineStageFailure) as caught:
        _drain(colmap_engine._dense(
            "colmap",
            tmp_path / "images",
            model,
            dense,
            tmp_path,
            expected_footprint_area_m2=20_000.0,
        ))

    report = json.loads((tmp_path / "QA" / "dense_fusion.json").read_text())
    primary_failure = report["attempts"][0]["process_failure"]
    recovery_failure = report["attempts"][1]["process_failure"]
    assert primary_failure["exit_code"] == 17
    assert primary_failure["output_tail"] == ["primary diagnostic", "primary failed"]
    assert primary_failure["process_log_path"] == str(primary_log)
    assert "stereo_fusion" in primary_failure["command"]
    assert recovery_failure["exit_code"] == 23
    assert recovery_failure["output_tail"] == ["recovery diagnostic", "recovery failed"]
    assert recovery_failure["process_log_path"] == str(recovery_log)

    final_evidence = json.dumps(caught.value.failure["evidence"])
    assert "primary diagnostic" in final_evidence
    assert "recovery diagnostic" in final_evidence
    assert str(primary_log) in final_evidence
    assert str(recovery_log) in final_evidence
    assert "17" in final_evidence
    assert "23" in final_evidence


def test_dense_crop_rejects_a_failed_georeference_manifest(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "points3D.txt").write_text("\n".join(
        f"{index + 1} {index % 20} {index // 20} {-80 + index % 4} 0 0 0 1 1 0"
        for index in range(120)
    ))
    manifest = tmp_path / "georeference.json"
    manifest.write_text(json.dumps({
        "schema": "dronestrata.georeference/v1",
        "status": "failed",
        "ok": False,
        "anchor": {"x": 500_000.0, "y": 9_000_000.0, "z": 180.0},
        "projected_gps_footprint": [499_900.0, 8_999_900.0, 500_100.0, 9_000_100.0],
    }))

    with pytest.raises(RuntimeError, match="not an accepted"):
        colmap_engine._dense_crop_contract(model, manifest)
