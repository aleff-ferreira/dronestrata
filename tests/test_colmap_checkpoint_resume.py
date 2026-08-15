# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest
from PIL import Image

from dronestrata import app_server, colmap_engine
from dronestrata.photo_map_engine import MapBuildConfig, MapBuildManager, config_from_payload, inspect_photo_set
from dronestrata.project_store import ProjectStore


def _config(**updates: object) -> dict[str, object]:
    value = colmap_engine.post_dense_checkpoint_config(
        dense_quality="balanced",
        require_utm=True,
        matching_strategy="auto",
        tiepoint_profile="standard",
        recovery_matching="boosted",
        sequential_overlap=None,
        spatial_max_distance_m=None,
        spatial_max_num_neighbors=None,
        min_registration_ratio=0.8,
        min_aoi_extent_ratio=0.8,
    )
    value.update(updates)
    return value


def _write_checkpoint_inputs(run: Path, dataset_digest: str) -> None:
    documents = {
        "QA/dense_fusion.json": {"status": "passed", "accepted": True, "selected_output": "dense/fused.ply"},
        "QA/dense_crop.json": {
            "pdal_bounds": "([-1,1],[-1,1],[-1,1])",
            "bounds_local": {"x": [-100.0, 100.0], "y": [-80.0, 80.0], "z": [-20.0, 10.0]},
        },
        "QA/registration.json": {"dataset_fingerprint": dataset_digest},
        "QA/georeference.json": {"ok": True, "accepted": True, "dataset_digest": dataset_digest},
        "QA/sparse_frame.json": {"status": "passed"},
        ".staging/DenseCloud.validation.json": {
            "status": "passed",
            "point_count": 200_000,
            "structural_support": {"status": "passed", "minimum_point_count": 12_000},
        },
        ".staging/SparseModel/georeference.json": {"accepted": True},
    }
    for relative, document in documents.items():
        path = run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
    payloads = {
        "dense/fused.ply": b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nend_header\npoint",
        "model_txt/cameras.txt": b"1 PINHOLE 100 100 50 50 50 50\n",
        "model_txt/images.txt": b"1 1 0 0 0 0 0 0 1 image.jpg\n\n",
        "model_txt/points3D.txt": b"1 0 0 0 255 255 255 0.1\n",
        "geo/cameras.bin": b"camera-model",
        "geo/images.bin": b"camera-poses",
        "geo/points3D.bin": b"sparse-points",
        ".staging/SparseModel/cameras.bin": b"global-camera-model",
        ".staging/SparseModel/images.bin": b"global-camera-poses",
        ".staging/SparseModel/points3D.bin": b"global-sparse-points",
        ".staging/DenseCloud.laz": b"global-dense-cloud",
    }
    for relative, payload in payloads.items():
        path = run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def test_post_dense_checkpoint_is_future_only_and_content_addressed(tmp_path: Path) -> None:
    historical = tmp_path / "historical"
    _write_checkpoint_inputs(historical, "a" * 64)

    assert colmap_engine.restart_support(historical)["supported"] is False
    with pytest.raises(colmap_engine.CheckpointValidationError, match="predates"):
        colmap_engine.validate_post_dense_checkpoint(
            historical,
            expected_dataset_digest="a" * 64,
            expected_upstream_config=_config(),
        )

    document = colmap_engine._create_post_dense_checkpoint(
        historical,
        dataset_digest="a" * 64,
        upstream_config=_config(),
    )

    support = colmap_engine.restart_support(historical)
    assert support["supported"] is True
    assert support["mode"] == "resume_post_dense"
    assert support["checkpoint_id"] == document["checkpoint_id"]
    assert support["retained_products"]["fused_dense_surface"] == "content_bound_checkpoint"
    assert support["retained_products"]["patchmatch_depth_products"] == "not_stored_in_surface_checkpoint"
    assert support["retained_stages"][-1] == "dense_stereo_reconstruction"
    assert "build_surface" not in support["retained_stages"]
    assert support["pending_stages"] == [
        "checkpoint_integrity_verification",
        "checkpoint_materialization",
        "checkpoint_recommit",
        "dense_cloud_crop_and_outlier_filtering",
        "dsm_rasterization",
        "orthomosaic_generation",
        "product_qa_and_validation",
    ]
    validated = colmap_engine.validate_post_dense_checkpoint(
        historical,
        expected_dataset_digest="a" * 64,
        expected_upstream_config=_config(),
    )
    assert validated["document"]["manifest_sha256"] == document["manifest_sha256"]
    assert validated["checkpoint_content_sha256"] == document["content_sha256"]
    saved_fused = historical / "checkpoints" / "post_dense" / "assets" / "dense" / "fused.ply"
    assert saved_fused.stat().st_ino != (historical / "dense" / "fused.ply").stat().st_ino


def test_hierarchy_checkpoint_requires_and_retains_acquisition_evidence(tmp_path: Path) -> None:
    run = tmp_path / "hierarchy"
    digest = "7" * 64
    _write_checkpoint_inputs(run, digest)
    hierarchy_config = _config(acquisition_manifest_sha256="a" * 64)

    with pytest.raises(colmap_engine.CheckpointValidationError) as missing:
        colmap_engine._create_post_dense_checkpoint(
            run,
            dataset_digest=digest,
            upstream_config=hierarchy_config,
        )
    assert missing.value.code == "checkpoint_acquisition_evidence_incomplete"

    for relative in colmap_engine._POST_DENSE_ACQUISITION_TARGETS:
        path = run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"hierarchy-evidence")
    document = colmap_engine._create_post_dense_checkpoint(
        run,
        dataset_digest=digest,
        upstream_config=hierarchy_config,
    )

    targets = {item["target"] for item in document["artifacts"]}
    assert colmap_engine._POST_DENSE_ACQUISITION_TARGETS <= targets


def test_checkpoint_content_identity_ignores_administrative_recommit_fields(tmp_path: Path) -> None:
    document = {
        "dataset_digest": "a" * 64,
        "upstream_config_sha256": "b" * 64,
        "checkpoint_id": "first",
        "created_at": "2026-01-01T00:00:00Z",
        "artifacts": [{"target": "dense/fused.ply", "sha256": "c" * 64, "size_bytes": 42}],
    }
    first = colmap_engine.post_dense_checkpoint_content_digest(document)
    document.update({"checkpoint_id": "second", "created_at": "2026-01-02T00:00:00Z"})

    assert colmap_engine.post_dense_checkpoint_content_digest(document) == first


def test_replacement_checkpoint_is_built_without_displacing_active_checkpoint(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    digest = "b" * 64
    _write_checkpoint_inputs(run, digest)
    active = colmap_engine._create_post_dense_checkpoint(
        run,
        dataset_digest=digest,
        upstream_config=_config(),
    )
    replacement_dir = run / "checkpoints" / ".post_dense.recovered-test"

    replacement = colmap_engine._create_post_dense_checkpoint(
        run,
        dataset_digest=digest,
        upstream_config=_config(),
        checkpoint_directory=replacement_dir,
    )

    assert colmap_engine.post_dense_checkpoint_identity(run)["checkpoint_id"] == active["checkpoint_id"]
    assert json.loads((replacement_dir / "checkpoint.json").read_text())["checkpoint_id"] == replacement["checkpoint_id"]


def test_restart_support_distinguishes_saved_depth_repair_from_known_repeat(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    digest = "7" * 64
    _write_checkpoint_inputs(run, digest)
    colmap_engine._create_post_dense_checkpoint(
        run,
        dataset_digest=digest,
        upstream_config=_config(),
    )
    archived = (
        run / "QA" / "dense_surface_attempts" / "01-geometric-spatially-incomplete"
        / "ortho_debug" / "stage_result.json"
    )
    archived.parent.mkdir(parents=True)
    archived.write_text(json.dumps({
        "schema": "dronestrata.stage-result/v1",
        "component": "orthorectify",
        "code": "ortho.dsm_support",
    }), encoding="utf-8")
    audit_path = run / "QA" / "depth_product_integrity.json"
    audit_path.write_text(json.dumps({
        "fusion_only_recovery_eligible": True,
        "photometric_view_count": 1,
        "required_photometric_view_count_for_recovery": 1,
    }), encoding="utf-8")
    depth_dir = run / "dense" / "stereo" / "depth_maps"
    normal_dir = run / "dense" / "stereo" / "normal_maps"
    depth_dir.mkdir(parents=True)
    normal_dir.mkdir(parents=True)
    (depth_dir / "DJI_0001.JPG.photometric.bin").write_bytes(b"candidate-depth")
    (normal_dir / "DJI_0001.JPG.photometric.bin").write_bytes(b"candidate-normal")

    repair = colmap_engine.restart_support(run)

    assert repair["supported"] is True
    assert repair["recommended"] is True
    assert repair["recovery_mode"] == "saved_depth_candidate"
    assert repair["depth_recovery_verification"] == "pending"
    assert repair["retained_products"]["patchmatch_depth_products"] == "candidate_external_workspace_verification_pending"
    assert repair["label"] == "Verify and repair from saved depths"
    assert "conditional_conservative_depth_fusion" in repair["pending_stages"]

    (depth_dir / "DJI_0001.JPG.photometric.bin").unlink()
    missing = colmap_engine.restart_support(run)
    assert missing["recommended"] is False
    assert missing["recovery_mode"] == "repeat_incomplete_surface"

    audit_path.write_text(json.dumps({
        "fusion_only_recovery_eligible": False,
        "photometric_view_count": 0,
    }), encoding="utf-8")

    repeat = colmap_engine.restart_support(run)

    assert repeat["supported"] is True
    assert repeat["recommended"] is False
    assert repeat["recovery_mode"] == "repeat_incomplete_surface"
    assert repeat["label"] == "Retry unchanged saved surface"
    assert "expected to reproduce" in str(repeat["reason"])


def test_new_checkpoint_records_code_provenance_without_rejecting_legacy_manifest(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_checkpoint_inputs(run, "9" * 64)

    document = colmap_engine._create_post_dense_checkpoint(
        run,
        dataset_digest="9" * 64,
        upstream_config=_config(),
    )

    provenance = document["code_provenance"]
    assert provenance["schema"] == colmap_engine.CODE_PROVENANCE_SCHEMA
    assert provenance["evidence_sha256"] == colmap_engine._code_provenance_digest(provenance)
    module = provenance["modules"]["dronestrata/colmap_engine.py"]
    assert module["status"] == "recorded"
    assert len(module["sha256"]) == 64
    assert provenance["git"]["dirty"] in {True, False, None}
    assert provenance["random_seeds"]["colmap_default_random_seed"] == 0

    # Provenance is signed evidence for new checkpoints, not a compatibility
    # requirement retroactively imposed on checkpoints created before it existed.
    checkpoint_path = colmap_engine._checkpoint_path(run)
    legacy_document = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    legacy_document.pop("code_provenance")
    legacy_document["manifest_sha256"] = colmap_engine._checkpoint_document_digest(legacy_document)
    checkpoint_path.write_text(json.dumps(legacy_document), encoding="utf-8")

    validated = colmap_engine.validate_post_dense_checkpoint(
        run,
        expected_dataset_digest="9" * 64,
        expected_upstream_config=_config(),
    )
    assert "code_provenance" not in validated["document"]
    assert colmap_engine.restart_support(run)["supported"] is True


def test_checkpoint_integrity_operations_report_determinate_artifact_progress(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    destination.mkdir()
    _write_checkpoint_inputs(source, "8" * 64)
    recommit_progress: list[dict[str, object]] = []
    document = colmap_engine._create_post_dense_checkpoint(
        source,
        dataset_digest="8" * 64,
        upstream_config=_config(),
        progress_callback=lambda update: recommit_progress.append(dict(update)),
    )

    verify_progress: list[dict[str, object]] = []
    validation = colmap_engine.validate_post_dense_checkpoint(
        source,
        expected_dataset_digest="8" * 64,
        expected_upstream_config=_config(),
        progress_callback=lambda update: verify_progress.append(dict(update)),
    )
    restore_progress: list[dict[str, object]] = []
    colmap_engine._materialize_post_dense_checkpoint(
        destination,
        validation,
        progress_callback=lambda update: restore_progress.append(dict(update)),
    )

    artifact_count = len(document["artifacts"])
    for updates, subphase in (
        (recommit_progress, "checkpoint_recommit"),
        (verify_progress, "checkpoint_verify"),
        (restore_progress, "checkpoint_materialize"),
    ):
        assert updates[0]["completed_units"] == 0
        assert updates[-1]["completed_units"] == artifact_count
        assert {update["total_units"] for update in updates} == {artifact_count}
        assert {update["unit"] for update in updates} == {"saved artifacts"}
        assert {update["subphase"] for update in updates} == {subphase}
        assert all(update["current_item"] for update in updates)


def test_checkpoint_rejects_changed_bytes_dataset_and_upstream_settings(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_checkpoint_inputs(run, "b" * 64)
    colmap_engine._create_post_dense_checkpoint(run, dataset_digest="b" * 64, upstream_config=_config())

    with pytest.raises(colmap_engine.CheckpointValidationError) as dataset_error:
        colmap_engine.validate_post_dense_checkpoint(
            run,
            expected_dataset_digest="c" * 64,
            expected_upstream_config=_config(),
        )
    assert dataset_error.value.code == "checkpoint_dataset_changed"

    with pytest.raises(colmap_engine.CheckpointValidationError) as config_error:
        colmap_engine.validate_post_dense_checkpoint(
            run,
            expected_dataset_digest="b" * 64,
            expected_upstream_config=_config(dense_quality="high"),
        )
    assert config_error.value.code == "checkpoint_settings_changed"

    with pytest.raises(colmap_engine.CheckpointValidationError) as gate_error:
        colmap_engine.validate_post_dense_checkpoint(
            run,
            expected_dataset_digest="b" * 64,
            expected_upstream_config=_config(min_registration_ratio=0.9),
        )
    assert gate_error.value.code == "checkpoint_settings_changed"

    fused = run / "checkpoints" / "post_dense" / "assets" / "dense" / "fused.ply"
    payload = fused.read_bytes()
    fused.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    with pytest.raises(colmap_engine.CheckpointValidationError) as artifact_error:
        colmap_engine.validate_post_dense_checkpoint(
            run,
            expected_dataset_digest="b" * 64,
            expected_upstream_config=_config(),
        )
    assert artifact_error.value.code == "checkpoint_artifact_changed"


def test_checkpoint_restore_keeps_mutable_sparse_reports_isolated(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    destination.mkdir()
    _write_checkpoint_inputs(source, "d" * 64)
    colmap_engine._create_post_dense_checkpoint(source, dataset_digest="d" * 64, upstream_config=_config())
    validation = colmap_engine.validate_post_dense_checkpoint(
        source,
        expected_dataset_digest="d" * 64,
        expected_upstream_config=_config(),
    )

    colmap_engine._materialize_post_dense_checkpoint(destination, validation)

    saved_report = source / "checkpoints" / "post_dense" / "assets" / ".staging" / "SparseModel" / "georeference.json"
    restored_report = destination / ".staging" / "SparseModel" / "georeference.json"
    assert saved_report.stat().st_ino != restored_report.stat().st_ino
    restored_report.write_text('{"accepted": false}', encoding="utf-8")
    assert json.loads(saved_report.read_text(encoding="utf-8"))["accepted"] is True
    restored_fused = destination / "dense" / "fused.ply"
    saved_fused = source / "checkpoints" / "post_dense" / "assets" / "dense" / "fused.ply"
    assert restored_fused.stat().st_ino != saved_fused.stat().st_ino


def test_checkpoint_copy_fallback_is_cancelable_and_never_commits_partial_surface(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "run"
    _write_checkpoint_inputs(run, "f" * 64)
    monkeypatch.setattr(
        colmap_engine,
        "_clone_checkpoint_file_verified",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("reflink unavailable")),
    )
    cancelled = threading.Event()
    cancelled.set()

    with pytest.raises(colmap_engine.EngineCancelled):
        colmap_engine._create_post_dense_checkpoint(
            run,
            dataset_digest="f" * 64,
            upstream_config=_config(),
            stop_event=cancelled,
        )

    assert not colmap_engine._checkpoint_path(run).exists()
    assert not any((run / "checkpoints").glob(".post_dense.tmp-*"))


def test_restore_revalidates_checkpoint_bytes_after_prior_validation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    destination.mkdir()
    _write_checkpoint_inputs(source, "1" * 64)
    colmap_engine._create_post_dense_checkpoint(source, dataset_digest="1" * 64, upstream_config=_config())
    validation = colmap_engine.validate_post_dense_checkpoint(
        source,
        expected_dataset_digest="1" * 64,
        expected_upstream_config=_config(),
        verify_files=False,
    )
    saved = source / "checkpoints" / "post_dense" / "assets" / "dense" / "fused.ply"
    payload = saved.read_bytes()
    saved.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])

    with pytest.raises(colmap_engine.CheckpointValidationError) as caught:
        colmap_engine._materialize_post_dense_checkpoint(destination, validation)

    assert caught.value.code == "checkpoint_artifact_changed"
    assert not any(path.is_file() for path in destination.rglob("*"))


def test_resume_storage_plan_scales_with_checkpoint_and_output_resolution(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_checkpoint_inputs(run, "2" * 64)
    colmap_engine._create_post_dense_checkpoint(run, dataset_digest="2" * 64, upstream_config=_config())
    validation = colmap_engine.validate_post_dense_checkpoint(
        run,
        expected_dataset_digest="2" * 64,
        expected_upstream_config=_config(),
        verify_files=False,
    )

    coarse = colmap_engine.estimate_post_dense_resume_storage(validation, ortho_resolution_m=0.2)
    fine = colmap_engine.estimate_post_dense_resume_storage(validation, ortho_resolution_m=0.1)

    assert coarse["artifact_bytes"] > 0
    assert coarse["restore_and_checkpoint_bytes"] == coarse["artifact_bytes"] * 2
    assert coarse["canvas_estimate_available"] is True
    assert fine["required_bytes"] > coarse["required_bytes"]
    assert fine["canvas_px"] == [2000, 1600]


def test_storage_preflight_uses_checkpoint_plan_instead_of_fixed_resume_allowance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = {
        "required_bytes": 3_456_789,
        "artifact_bytes": 456_000,
        "scratch_bytes": 2_000_000,
        "output_and_intermediate_bytes": 500_000,
    }
    monkeypatch.setattr(
        app_server.shutil,
        "disk_usage",
        lambda _path: type("Usage", (), {"free": 9_000_000})(),
    )

    report = app_server._map_storage_preflight(
        str(tmp_path),
        photo_bytes=999_999_999,
        engine="colmap",
        resume_plan=plan,
    )

    assert report["estimated_working_bytes"] == plan["required_bytes"]
    assert report["estimate_basis"]["mode"] == "resume_post_dense"
    assert report["estimate_basis"]["checkpoint"] == plan


def test_run_colmap_refuses_historical_resume_without_running_photogrammetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        (photos / f"image-{index}.jpg").write_bytes(f"photo-{index}".encode())
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(colmap_engine, "colmap_resume_preflight", lambda **_kwargs: {"ok": True})
    monkeypatch.setattr(colmap_engine, "colmap_recovery_preflight", lambda _profile: {"ok": True})

    updates = list(colmap_engine.run_colmap(
        photos,
        tmp_path / "new-run",
        resume_run_dir=tmp_path / "historical-run",
    ))

    final = updates[-1]
    assert final["status"] == "action_required"
    assert final["failure"]["code"] == "checkpoint_missing"
    assert final["failure"]["actions"] == [{"code": "fresh_rebuild", "label": "Rebuild from photos"}]
    assert final["restart_support"]["supported"] is False


def test_verified_resume_skips_full_reconstruction_recovery_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(2):
        (photos / f"image-{index}.jpg").write_bytes(f"photo-{index}".encode())
    source_run = tmp_path / "source-run"
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(colmap_engine, "colmap_resume_preflight", lambda **_kwargs: {"ok": True})
    monkeypatch.setattr(
        colmap_engine,
        "restart_support",
        lambda _run=None: {"supported": True, "mode": "resume_post_dense"},
    )
    monkeypatch.setattr(
        colmap_engine,
        "post_dense_checkpoint_identity",
        lambda _run: {
            "checkpoint_id": "post-dense-test",
            "checkpoint_content_sha256": "c" * 64,
            "document": {
                "checkpoint_id": "post-dense-test",
                "content_sha256": "c" * 64,
                "manifest_sha256": "m" * 64,
                "upstream_config_sha256": "u" * 64,
            },
        },
    )
    monkeypatch.setattr(
        colmap_engine,
        "colmap_recovery_preflight",
        lambda _profile: pytest.fail("resume must not require unused full-rebuild recovery models"),
    )

    def fake_resume(*_args, **_kwargs):
        yield {"status": "complete", "running": False, "ok": True}

    monkeypatch.setattr(colmap_engine, "_run_post_dense_resume", fake_resume)

    updates = list(colmap_engine.run_colmap(
        photos,
        tmp_path / "resumed-run",
        resume_run_dir=source_run,
    ))

    assert updates[-1]["status"] == "complete"
    provenance_path = tmp_path / "resumed-run" / "QA" / "code_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["schema"] == colmap_engine.CODE_PROVENANCE_SCHEMA
    assert provenance["evidence_sha256"] == colmap_engine._code_provenance_digest(provenance)
    assert provenance["modules"]["dronestrata/orthorectify.py"]["status"] == "recorded"


def test_resume_exposes_cache_hit_retained_work_and_live_checkpoint_operations(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    destination.mkdir()
    photos = tmp_path / "photos"
    photos.mkdir()
    images = destination / "images"
    images.mkdir()
    dataset_digest = "7" * 64
    _write_checkpoint_inputs(source, dataset_digest)
    source_checkpoint = colmap_engine._create_post_dense_checkpoint(
        source,
        dataset_digest=dataset_digest,
        upstream_config=_config(),
    )

    resume = colmap_engine._run_post_dense_resume(
        source,
        photos=photos,
        run_dir=destination,
        images_dir=images,
        source_manifest={"dataset_fingerprint": dataset_digest, "dataset": {}},
        source_manifest_path=destination / "source_manifest.json",
        upstream_config=_config(),
        ortho_resolution_m=0.1,
        dsm_fill_distance_m=None,
        require_utm=True,
        qa_overrides=None,
        stop_event=threading.Event(),
    )
    updates: list[dict[str, object]] = []
    try:
        for update in resume:
            updates.append(update)
            if update.get("subphase") == "checkpoint_ready":
                break
    finally:
        resume.close()

    cache_hit = updates[0]
    assert cache_hit["status"] == "Saved surface cache found"
    assert cache_hit["cache_hit"] is True
    assert cache_hit["checkpoint_id"] == source_checkpoint["checkpoint_id"]
    assert cache_hit["checkpoint_bytes"] > 0
    assert cache_hit["checkpoint_artifacts"] == len(source_checkpoint["artifacts"])
    assert cache_hit["retained_stages"][-1] == "dense_stereo_reconstruction"
    assert "build_surface" not in cache_hit["retained_stages"]
    assert cache_hit["pending_stages"] == [
        "checkpoint_integrity_verification",
        "checkpoint_materialization",
        "checkpoint_recommit",
        "dense_cloud_crop_and_outlier_filtering",
        "dsm_rasterization",
        "orthomosaic_generation",
        "product_qa_and_validation",
    ]
    assert "Full reconstruction will not run" in cache_hit["log"]

    phase_pending = {
        "checkpoint_verify": cache_hit["pending_stages"],
        "checkpoint_materialize": cache_hit["pending_stages"][1:],
        "checkpoint_recommit": cache_hit["pending_stages"][2:],
    }
    for subphase in ("checkpoint_verify", "checkpoint_materialize", "checkpoint_recommit"):
        phase = [update for update in updates if update.get("subphase") == subphase]
        assert phase
        assert all(update.get("stage") == "prepare_dataset" for update in phase)
        assert phase[0]["completed_units"] == 0
        assert phase[-1]["completed_units"] == phase[-1]["total_units"]
        assert all(update.get("current_item") for update in phase)
        assert all(update.get("cache_hit") is True for update in phase)
        assert all(update.get("pending_stages") == phase_pending[subphase] for update in phase)

    ready = updates[-1]
    assert ready["subphase"] == "checkpoint_ready"
    assert ready["stage"] == "prepare_dataset"
    assert ready["cache"]["recommit_status"] == "ready"
    assert ready["restart_support"]["supported"] is True
    assert ready["checkpoint"] == {
        "checkpoint_id": ready["cache"]["recommitted_checkpoint_id"],
        "source_checkpoint_id": source_checkpoint["checkpoint_id"],
        "operation": "checkpoint_recommit",
        "status": "ready",
        "artifact_count": len(source_checkpoint["artifacts"]),
        "artifact_bytes": ready["checkpoint_bytes"],
    }
    assert ready["pending_stages"] == [
        "dense_cloud_crop_and_outlier_filtering",
        "dsm_rasterization",
        "orthomosaic_generation",
        "product_qa_and_validation",
    ]
    assert ready["cache"]["pending_stages"] == ready["pending_stages"]
    assert "were not rerun" in ready["log"]

    # photo_map_engine merges nested checkpoint state across updates. The
    # terminal event must overwrite the last operation's "running" chip.
    manager = MapBuildManager()
    for update in updates:
        manager._apply_update({key: value for key, value in update.items() if key != "run_dir"})
    assert manager.state.progress.checkpoint["status"] == "ready"
    assert manager.state.progress.checkpoint["checkpoint_id"] == ready["cache"]["recommitted_checkpoint_id"]


def test_resumed_rasterization_emits_bounded_surface_progress_before_orthorectify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    dense = run_dir / "dense"
    model_txt = run_dir / "model_txt"
    qa_dir = run_dir / "QA"
    for directory in (dense, model_txt, qa_dir):
        directory.mkdir(parents=True, exist_ok=True)
    fused = dense / "fused.ply"
    fused.write_bytes(b"ply")
    (model_txt / "cameras.txt").write_text("camera\n", encoding="utf-8")
    (model_txt / "images.txt").write_text("image\n", encoding="utf-8")

    def fake_stream(command, status, current_run_dir, *, progress_stage, stop_event=None):
        del command, stop_event
        yield {
            "status": status,
            "stage": progress_stage,
            "running": True,
            "run_dir": str(current_run_dir),
            "current_item": status,
            "log": f"stub {status}",
        }

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_validate_filtered_dense_surface", lambda *_args, **_kwargs: None)
    rasterize = colmap_engine._rasterize(
        fused,
        run_dir / ".staging" / "Orthomosaic.tif",
        run_dir,
        0.1,
        stop_event=threading.Event(),
        dsm_out=run_dir / ".staging" / "dsm.tif",
        prepared_model_txt=model_txt,
        prepared_crop_contract={"pdal_bounds": "([0, 10], [0, 10], [0, 10])"},
        dsm_fill_distance_m=5.0,
        post_dense_resume=True,
    )
    updates: list[dict[str, object]] = []
    try:
        for update in rasterize:
            updates.append(update)
            if update.get("stage") == "build_orthomosaic":
                break
    finally:
        rasterize.close()

    surface = [update for update in updates if str(update.get("subphase") or "").startswith("resume_surface_")]
    assert [update["subphase"] for update in surface] == [
        "resume_surface_filtering",
        "resume_surface_validation",
        "resume_surface_dsm",
        "resume_surface_diagnostics",
        "resume_surface_ready",
    ]
    assert [update["completed_units"] for update in surface] == [0, 1, 2, 3, 4]
    assert {update["total_units"] for update in surface} == {4}
    assert {update["unit"] for update in surface} == {"surface steps"}
    assert all(update["completed_units"] < 4 for update in surface[:-1])
    assert surface[2]["current_item"] == "Building DSM surface"
    assert updates[-1]["stage"] == "build_orthomosaic"


def test_resume_recommit_failure_is_explicit_and_never_falls_back_to_reconstruction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    destination.mkdir()
    photos = tmp_path / "photos"
    photos.mkdir()
    images = destination / "images"
    images.mkdir()
    dataset_digest = "6" * 64
    _write_checkpoint_inputs(source, dataset_digest)
    colmap_engine._create_post_dense_checkpoint(
        source,
        dataset_digest=dataset_digest,
        upstream_config=_config(),
    )

    monkeypatch.setattr(
        colmap_engine,
        "_create_post_dense_checkpoint",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            colmap_engine.CheckpointValidationError("checkpoint_write_failed", "simulated checkpoint failure")
        ),
    )
    resume = colmap_engine._run_post_dense_resume(
        source,
        photos=photos,
        run_dir=destination,
        images_dir=images,
        source_manifest={"dataset_fingerprint": dataset_digest, "dataset": {}},
        source_manifest_path=destination / "source_manifest.json",
        upstream_config=_config(),
        ortho_resolution_m=0.1,
        dsm_fill_distance_m=None,
        require_utm=True,
        qa_overrides=None,
        stop_event=threading.Event(),
    )
    updates: list[dict[str, object]] = []
    try:
        for update in resume:
            updates.append(update)
            if update.get("subphase") == "checkpoint_ready":
                break
    finally:
        resume.close()

    ready = updates[-1]
    assert ready["status"] == "Saved surface restored"
    assert ready["cache"]["status"] == "hit"
    assert ready["cache"]["recommit_status"] == "unavailable"
    assert ready["cache"]["full_reconstruction_required"] is False
    assert ready["checkpoint"] == {
        "checkpoint_id": ready["checkpoint_id"],
        "source_checkpoint_id": ready["checkpoint_id"],
        "operation": "checkpoint_recommit",
        "status": "restored_without_recommit",
        "artifact_count": ready["checkpoint_artifacts"],
        "artifact_bytes": ready["checkpoint_bytes"],
    }
    assert ready["pending_stages"] == [
        "dense_cloud_crop_and_outlier_filtering",
        "dsm_rasterization",
        "orthomosaic_generation",
        "product_qa_and_validation",
    ]
    assert ready["cache"]["pending_stages"] == ready["pending_stages"]
    assert "continue without rebuilding" in ready["log"]
    assert json.loads((destination / "QA" / "checkpoint_warning.json").read_text())["status"] == "unavailable"


def test_resume_runtime_preflight_requires_raster_tools_but_not_colmap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment = tmp_path / "env"
    binary = environment / "bin"
    binary.mkdir(parents=True)
    micromamba = tmp_path / "micromamba"
    for path in (micromamba, binary / "python", binary / "pdal", binary / "gdalinfo"):
        path.write_text("runtime", encoding="utf-8")
        path.chmod(0o700)
    commands: list[list[str]] = []

    def fake_run(command, **options):
        commands.append(list(command))
        assert options["timeout"] == 3
        return subprocess.CompletedProcess(command, 0, stdout="ready\n")

    monkeypatch.setattr(colmap_engine, "COLMAP_ENV", environment)
    monkeypatch.setattr(colmap_engine, "MICROMAMBA", micromamba)
    monkeypatch.setattr(colmap_engine.subprocess, "run", fake_run)

    report = colmap_engine.colmap_resume_preflight()

    assert report["ok"] is True
    assert len(commands) == 2
    assert all("colmap" not in " ".join(command).lower() for command in commands)


def test_manager_passes_checkpoint_source_only_to_colmap_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        Image.new("RGB", (8, 8), (index, index, index)).save(photos / f"image-{index}.jpg")
    captured: dict[str, object] = {}

    def fake_run(_photos: str, output: str, **options: object):
        captured.update(options)
        yield {
            "status": "failed",
            "running": False,
            "run_dir": output,
            "restart_support": colmap_engine.restart_support(),
            "log": "test terminal",
        }

    monkeypatch.setattr(
        colmap_engine,
        "colmap_available",
        lambda: pytest.fail("resume must not require the COLMAP/CUDA executable"),
    )
    monkeypatch.setattr(colmap_engine, "colmap_resume_preflight", lambda **_kwargs: {"ok": True})
    monkeypatch.setattr(
        colmap_engine,
        "colmap_recovery_preflight",
        lambda _profile: pytest.fail("resume must not require full-rebuild recovery dependencies"),
    )
    monkeypatch.setattr(colmap_engine, "run_colmap", fake_run)
    source_run = tmp_path / "source-run"
    manager = MapBuildManager()
    result = manager.start(
        str(photos),
        MapBuildConfig(engine="colmap", output_root=str(tmp_path / "runs"), dsm_fill_distance_m=6.0),
        resume_run_dir=source_run,
    )
    assert result["ok"] is True
    assert result["status"]["restart_support"]["supported"] is False
    assert result["status"]["restart_support"]["mode"] == "resume_in_progress"
    assert manager.wait(5)
    assert captured["resume_run_dir"] == source_run
    assert captured["dsm_fill_distance_m"] == 6.0


def test_resume_api_creates_linked_run_and_keeps_fresh_rebuild_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        Image.new("RGB", (16, 16), (index, 20, 40)).save(photos / f"image-{index}.jpg")
    inspection = inspect_photo_set(photos)
    previous_config = MapBuildConfig(engine="colmap", output_root=str(tmp_path / "runs"))
    normalized = config_from_payload(previous_config.to_json(), inspection)
    use_graph_bounds = (
        normalized.tiepoint_profile == "forest_low_texture"
        or normalized.colmap_graph_bounds_explicit
    )
    upstream = colmap_engine.post_dense_checkpoint_config(
        dense_quality=normalized.dense_quality,
        require_utm=normalized.require_utm,
        matching_strategy=normalized.colmap_matching_strategy,
        tiepoint_profile=normalized.tiepoint_profile,
        recovery_matching=normalized.recovery_matching,
        sequential_overlap=normalized.seq_m if use_graph_bounds else None,
        spatial_max_distance_m=normalized.gps_radius_m if use_graph_bounds else None,
        spatial_max_num_neighbors=normalized.gps_max_degree if use_graph_bounds else None,
        min_registration_ratio=normalized.min_registration_ratio,
        min_aoi_extent_ratio=normalized.min_aoi_extent_ratio,
    )
    from dronestrata.product_contract import fingerprint_dataset

    digest = fingerprint_dataset(photos, recursive=False)["digest"]
    source_run = tmp_path / "runs" / "source-run"
    _write_checkpoint_inputs(source_run, digest)
    colmap_engine._create_post_dense_checkpoint(source_run, dataset_digest=digest, upstream_config=upstream)
    assert not (source_run / "source_manifest.json").exists()

    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    dataset = store.set_dataset(photos, inspection=inspection.to_json(), strong=True)
    store.begin_run(
        "source-job",
        engine="colmap",
        photos_dir=str(photos),
        output_root=str(tmp_path / "runs"),
        configuration=normalized.to_json(),
        dataset=dataset,
    )
    store.update_run(
        "source-job",
        running=False,
        status="action_required",
        run_dir=str(source_run),
        restart_support=colmap_engine.restart_support(source_run),
    )
    configuration_before = store.snapshot()["configuration"]

    class FakeMaps:
        def __init__(self) -> None:
            self.resume_run_dir: object = None

        def start(self, _photos: str, _config: MapBuildConfig, **options: object) -> dict[str, object]:
            self.resume_run_dir = options.get("resume_run_dir")
            return {"ok": True, "status": {"job_id": "resumed-job", "engine": "colmap", "running": True}}

        def launch(self) -> dict[str, object]:
            return {"ok": True, "status": {"job_id": "resumed-job", "engine": "colmap", "running": True}}

        def stop(self) -> None:
            return None

    maps = FakeMaps()
    monkeypatch.setattr(app_server, "PROJECTS", store)
    monkeypatch.setattr(app_server, "MAPS", maps)
    monkeypatch.setattr(app_server, "_map_storage_preflight", lambda *_args, **_kwargs: {"ok": True})
    handler = object.__new__(app_server.DroneStrataHandler)
    handler._require_idle_map = lambda _operation: None
    handler._require_idle_dependency_install = lambda _operation: None
    response: dict[str, object] = {}
    handler._json = lambda status, payload: response.update({"http_status": status, **payload})

    handler._map_resume({"run_id": "source-job", "mode": "resume_post_dense"})

    assert maps.resume_run_dir == str(source_run)
    assert response["retry"]["mode"] == "resume_post_dense"
    resumed = store.run("resumed-job")
    assert resumed is not None
    assert resumed["resumed_from"] == "source-job"
    assert resumed["recovery_source_run_id"] == "source-job"
    assert resumed["resume_lineage_run_ids"] == ["source-job"]
    assert resumed["resume_checkpoint_id"].startswith("post-dense-")
    assert resumed.get("retry_of") is None
    assert store.snapshot()["configuration"] == configuration_before


def test_resume_resolution_recovers_depths_from_content_compatible_ancestor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = {
        "run_id": "source-job",
        "run_dir": "/runs/source",
        "engine": "colmap",
        "dataset_fingerprint": "f" * 64,
    }
    resumed = {
        "run_id": "resumed-job",
        "run_dir": "/runs/resumed",
        "engine": "colmap",
        "dataset_fingerprint": "f" * 64,
        "resumed_from": "source-job",
    }

    class Store:
        def run(self, run_id: str) -> dict[str, object] | None:
            return dict(source) if run_id == "source-job" else None

    monkeypatch.setattr(app_server, "PROJECTS", Store())
    monkeypatch.setattr(
        colmap_engine,
        "restart_support",
        lambda path: {
            "supported": True,
            "mode": "resume_post_dense",
            "checkpoint_id": "checkpoint-source" if str(path).endswith("source") else "checkpoint-resumed",
            "recovery_mode": (
                "saved_depth_candidate" if str(path).endswith("source") else "repeat_incomplete_surface"
            ),
        },
    )
    monkeypatch.setattr(
        colmap_engine,
        "post_dense_checkpoint_identity",
        lambda _path: {
            "dataset_digest": "d" * 64,
            "document": {"upstream_config_sha256": "c" * 64},
        },
    )

    resolution = app_server._colmap_resume_resolution(resumed)

    assert resolution["source_run"]["run_id"] == "source-job"
    assert resolution["lineage_run_ids"] == ["resumed-job", "source-job"]
    support = resolution["restart_support"]
    assert support["inherited_recovery"] is True
    assert support["recovery_source_run_id"] == "source-job"
    assert support["surface_run_id"] == "resumed-job"


def test_resume_resolution_rejects_incompatible_ancestor_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = {
        "run_id": "source-job",
        "run_dir": "/runs/source",
        "engine": "colmap",
        "dataset_fingerprint": "f" * 64,
    }
    resumed = {
        "run_id": "resumed-job",
        "run_dir": "/runs/resumed",
        "engine": "colmap",
        "dataset_fingerprint": "f" * 64,
        "resumed_from": "source-job",
    }

    class Store:
        def run(self, run_id: str) -> dict[str, object] | None:
            return dict(source) if run_id == "source-job" else None

    monkeypatch.setattr(app_server, "PROJECTS", Store())
    monkeypatch.setattr(
        colmap_engine,
        "restart_support",
        lambda path: {
            "supported": True,
            "mode": "resume_post_dense",
            "recovery_mode": (
                "saved_depth_candidate" if str(path).endswith("source") else "repeat_incomplete_surface"
            ),
        },
    )
    monkeypatch.setattr(
        colmap_engine,
        "post_dense_checkpoint_identity",
        lambda path: {
            "dataset_digest": "d" * 64,
            "document": {
                "upstream_config_sha256": "a" * 64 if str(path).endswith("source") else "b" * 64
            },
        },
    )

    resolution = app_server._colmap_resume_resolution(resumed)

    assert resolution["source_run"]["run_id"] == "resumed-job"
    assert resolution["restart_support"]["recovery_mode"] == "repeat_incomplete_surface"


def test_failed_retry_identity_precheck_does_not_mutate_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        Image.new("RGB", (16, 16), (index, 30, 50)).save(photos / f"image-{index}.jpg")
    inspection = inspect_photo_set(photos)
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    dataset = store.set_dataset(photos, inspection=inspection.to_json(), strong=True)
    config = MapBuildConfig(engine="colmap", output_root=str(tmp_path / "runs"))
    store.set_configuration(suggested={"engine": "colmap"}, overrides={"dense_quality": "balanced"})
    store.begin_run(
        "source-job",
        engine="colmap",
        photos_dir=str(photos),
        output_root=config.output_root,
        configuration=config.to_json(),
        dataset=dataset,
    )
    store.update_run("source-job", running=False, status="failed")
    (photos / "image-0.jpg").write_bytes((photos / "image-0.jpg").read_bytes() + b"changed")
    before = store.snapshot()

    class NeverStart:
        def start(self, *_args, **_kwargs):
            pytest.fail("identity mismatch must fail before manager state is created")

    monkeypatch.setattr(app_server, "PROJECTS", store)
    monkeypatch.setattr(app_server, "MAPS", NeverStart())
    handler = object.__new__(app_server.DroneStrataHandler)
    handler._require_idle_map = lambda _operation: None
    handler._require_idle_dependency_install = lambda _operation: None

    with pytest.raises(ValueError, match="filenames or sizes changed"):
        handler._map_resume({"run_id": "source-job", "mode": "retry_new_run"})

    assert store.snapshot() == before


def test_resume_source_hashing_is_visible_and_cancelled_in_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(2):
        (photos / f"image-{index}.jpg").write_bytes(b"photo")
    monkeypatch.setattr(
        colmap_engine,
        "restart_support",
        lambda _run=None: {"supported": True, "mode": "resume_post_dense"},
    )
    monkeypatch.setattr(colmap_engine, "colmap_resume_preflight", lambda **_kwargs: {"ok": True})
    monkeypatch.setattr(
        colmap_engine,
        "_source_manifest",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            colmap_engine.EngineCancelled("source identity check cancelled")
        ),
    )

    updates = list(colmap_engine.run_colmap(
        photos,
        tmp_path / "resumed-run",
        resume_run_dir=tmp_path / "source-run",
    ))

    assert any(update.get("status") == "Verifying source photos" for update in updates)
    assert updates[-1]["status"] == "stopped"
    assert "cancelled" in updates[-1]["log"]


def test_dsm_fill_distance_is_downstream_config_and_validated(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        Image.new("RGB", (8, 8)).save(photos / f"image-{index}.jpg")
    inspection = inspect_photo_set(photos)

    config = config_from_payload({"dsm_fill_distance_m": "6.5"}, inspection)
    assert config.dsm_fill_distance_m == 6.5
    assert "dsm_fill_distance_m" not in _config()
    with pytest.raises(ValueError, match="between 0.1 and 50"):
        config_from_payload({"dsm_fill_distance_m": 80}, inspection)


def test_project_recovery_discovers_only_committed_colmap_checkpoint(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_checkpoint_inputs(run, "e" * 64)
    colmap_engine._create_post_dense_checkpoint(run, dataset_digest="e" * 64, upstream_config=_config())
    root = tmp_path / "projects"
    store = ProjectStore(root, recover_interrupted=False)
    store.begin_run(
        "interrupted-job",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(tmp_path),
        configuration={},
    )
    store.update_run("interrupted-job", run_dir=str(run), restart_support=colmap_engine.restart_support())

    recovered = ProjectStore(root).run("interrupted-job")

    assert recovered is not None
    assert recovered["status"] == "interrupted"
    assert recovered["restart_support"]["supported"] is True
    assert "ready to resume" not in recovered["message"]  # Copy stays concise and action-oriented.
    assert "Resume verifies that surface" in recovered["message"]
