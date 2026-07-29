# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from dronestrata import colmap_engine
from dronestrata.dense_support import audit_depth_products, inspect_depth_product


def _write_colmap_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = values.shape
    with path.open("wb") as handle:
        handle.write(f"{width}&{height}&1&".encode("ascii"))
        np.asarray(values, dtype="<f4").tofile(handle)


def _drain(operation: Iterator[dict]) -> tuple[list[dict], object]:
    updates: list[dict] = []
    while True:
        try:
            updates.append(next(operation))
        except StopIteration as stopped:
            return updates, stopped.value


def test_depth_audit_distinguishes_intact_photometric_and_sparse_geometric_views(tmp_path: Path) -> None:
    depth_dir = tmp_path / "depth_maps"
    for index in range(10):
        photo = np.ones((10, 10), dtype=np.float32)
        geometry = np.zeros((10, 10), dtype=np.float32)
        geometry.flat[:20] = 5.0
        _write_colmap_array(depth_dir / f"IMG_{index:03d}.JPG.photometric.bin", photo)
        _write_colmap_array(depth_dir / f"IMG_{index:03d}.JPG.geometric.bin", geometry)

    audit = audit_depth_products(depth_dir, registered_images=10)

    assert audit["fusion_only_recovery_eligible"] is True
    assert audit["paired_view_count"] == 10
    assert audit["photometric_valid_fraction"]["median"] == 1.0
    assert audit["geometric_valid_fraction"]["median"] == 0.2
    assert audit["geometric_views_below_25_percent_valid"] == 10
    assert audit["geometric_consistency_spatial_risk"] is True


def test_depth_audit_rejects_truncated_photometric_product(tmp_path: Path) -> None:
    path = tmp_path / "IMG.JPG.photometric.bin"
    path.write_bytes(b"10&10&1&" + b"\0" * 12)

    product = inspect_depth_product(path)
    audit = audit_depth_products(tmp_path, registered_images=1)

    assert product["status"] == "invalid"
    assert "truncated" in product["error"]
    assert audit["fusion_only_recovery_eligible"] is False
    assert "insufficient_photometric_depth_views" in audit["reason_codes"]
    assert "invalid_photometric_depth_product" in audit["reason_codes"]


def test_balanced_surface_recovery_profile_retains_three_view_consensus(tmp_path: Path) -> None:
    command = colmap_engine._stereo_fusion_command(
        "colmap",
        tmp_path,
        tmp_path / "candidate.ply",
        input_type="photometric",
        canopy_tolerant=False,
        profile_name="spatially_balanced_photometric",
    )

    assert command[-8:] == [
        "--StereoFusion.min_num_pixels", "3",
        "--StereoFusion.max_reproj_error", "3",
        "--StereoFusion.max_depth_error", "0.03",
        "--StereoFusion.max_normal_error", "20",
    ]


def test_native_detail_geometric_profile_uses_two_strictly_agreeing_views(
    tmp_path: Path,
) -> None:
    command = colmap_engine._stereo_fusion_command(
        "colmap",
        tmp_path,
        tmp_path / "candidate.ply",
        input_type="geometric",
        canopy_tolerant=False,
        profile_name="native_detail_geometric",
    )

    assert command[-8:] == [
        "--StereoFusion.min_num_pixels", "2",
        "--StereoFusion.max_reproj_error", "3",
        "--StereoFusion.max_depth_error", "0.03",
        "--StereoFusion.max_normal_error", "20",
    ]


def test_native_dense_profile_does_not_change_the_66mm_workflow() -> None:
    assert (
        colmap_engine._dense_fusion_profile_for_request("balanced", 0.033)
        == "native_detail_geometric"
    )
    assert colmap_engine._dense_fusion_profile_for_request("balanced", 0.066) is None
    assert colmap_engine._dense_fusion_profile_for_request("fast", 0.033) is None

    common = {
        "dense_quality": "balanced",
        "require_utm": True,
        "matching_strategy": "auto",
        "tiepoint_profile": "standard",
        "recovery_matching": "boosted",
        "sequential_overlap": None,
        "spatial_max_distance_m": None,
        "spatial_max_num_neighbors": None,
        "min_registration_ratio": 0.8,
        "min_aoi_extent_ratio": 0.8,
    }
    legacy = colmap_engine.post_dense_checkpoint_config(**common)
    accepted_66 = colmap_engine.post_dense_checkpoint_config(
        **common,
        ortho_resolution_m=0.066,
    )
    native = colmap_engine.post_dense_checkpoint_config(
        **common,
        ortho_resolution_m=0.033,
    )
    assert accepted_66 == legacy
    assert native["dense_fusion_profile"] == "native_detail_geometric"


def test_native_publication_policy_does_not_change_the_66mm_domain() -> None:
    assert colmap_engine._publication_footprint_policy(0.033) == "observed"
    assert colmap_engine._publication_footprint_policy(0.066) == "overlap2"
    assert colmap_engine._dsm_neighborhood_window_size(0.033) == 0
    assert colmap_engine._dsm_neighborhood_window_size(0.066) == 2
    with pytest.raises(ValueError, match="positive and finite"):
        colmap_engine._publication_footprint_policy(float("nan"))
    with pytest.raises(ValueError, match="positive and finite"):
        colmap_engine._dsm_neighborhood_window_size(0.0)


def test_saved_depth_workspace_is_hashed_and_bound_to_source_checkpoint(tmp_path: Path) -> None:
    source = tmp_path / "source-run"
    destination = tmp_path / "destination-run"
    (destination / "QA").mkdir(parents=True)
    dense = source / "dense"
    _write_colmap_array(
        dense / "stereo" / "depth_maps" / "IMG.JPG.photometric.bin",
        np.ones((4, 4), dtype=np.float32),
    )
    _write_colmap_array(
        dense / "stereo" / "normal_maps" / "IMG.JPG.photometric.bin",
        np.ones((4, 4), dtype=np.float32),
    )
    (dense / "stereo" / "fusion.cfg").write_text("IMG.JPG\n", encoding="utf-8")
    (dense / "stereo" / "patch-match.cfg").write_text("IMG.JPG\n", encoding="utf-8")
    (dense / "sparse").mkdir()
    (dense / "sparse" / "cameras.bin").write_bytes(b"camera")
    (dense / "images").mkdir()
    (dense / "images" / "IMG.JPG").write_bytes(b"image")

    updates, workspace = _drain(colmap_engine._verify_saved_depth_recovery_workspace(
        source,
        destination_run_dir=destination,
        dataset_digest="a" * 64,
        source_checkpoint_id="post-dense-test",
        registered_images=1,
        stop_event=colmap_engine.threading.Event(),
    ))

    assert workspace == dense
    assert updates[-1]["completed_units"] == updates[-1]["total_units"]
    manifest = json.loads((destination / "QA" / "saved_depth_recovery_source.json").read_text())
    assert manifest["status"] == "passed"
    assert manifest["source_checkpoint_id"] == "post-dense-test"
    assert manifest["dataset_digest"] == "a" * 64
    assert all(len(item["sha256"]) == 64 for item in manifest["artifacts"])


def test_support_failure_orders_exact_infill_after_software_recovery(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "QA").mkdir(parents=True)
    (run_dir / "ortho_debug").mkdir()
    (run_dir / "QA" / "dense_surface_recovery.json").write_text(json.dumps({
        "schema": "dronestrata.dense-surface-recovery/v1",
        "status": "surface_recovered_product_candidate",
    }))
    (run_dir / "ortho_debug" / "targeted_infill_plan.json").write_text(json.dumps({
        "schema": "dronestrata.targeted-infill-plan/v1",
        "method_version": "2026-07-17.1",
        "status": "plan_required",
        "estimate": {
            "additional_photos": 36,
            "capture_time_min": 4.5,
            "battery_segments": 1,
        },
        "source_masks": {"material_component_count": 2},
        "software_recovery_precondition": {
            "required": True,
            "message": "Exhaust software recovery first.",
        },
    }))

    enriched = colmap_engine._enrich_surface_support_failure(run_dir, {
        "code": "ortho.dsm_support",
        "actions": [{"code": "review_dense_surface", "label": "Review dense surface"}],
        "evidence": {},
    })

    plan = enriched["evidence"]["targeted_infill_plan"]
    assert plan["estimate"]["additional_photos"] == 36
    action = next(item for item in enriched["actions"] if item["code"] == "review_targeted_infill")
    assert action["requires_software_recovery_exhausted"] is True
    assert action["estimated_additional_photos"] == 36
    assert action["automatic_aircraft_control"] is False
    assert not any(item["code"] == "recapture_cross_grid" for item in enriched["actions"])


def test_verified_external_depths_block_premature_infill_estimate(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "QA").mkdir(parents=True)
    (run_dir / "ortho_debug").mkdir()
    (run_dir / "QA" / "saved_depth_recovery_source.json").write_text(json.dumps({
        "schema": "dronestrata.saved-depth-recovery-source/v1",
        "status": "passed",
        "depth_product_audit": {
            "fusion_only_recovery_eligible": True,
            "photometric_view_count": 103,
            "geometric_view_count": 103,
            "paired_view_count": 103,
            "photometric_valid_fraction": {"median": 0.97},
            "geometric_valid_fraction": {"median": 0.18},
            "geometric_consistency_spatial_risk": True,
        },
    }), encoding="utf-8")
    (run_dir / "ortho_debug" / "targeted_infill_plan.json").write_text(json.dumps({
        "schema": "dronestrata.targeted-infill-plan/v1",
        "method_version": "2026-07-17.1",
        "status": "plan_required",
        "estimate": {
            "additional_photos": 1326,
            "capture_time_min": 70.6,
            "battery_segments": 5,
        },
        "source_masks": {"material_component_count": 24},
        "software_recovery_precondition": {
            "required": True,
            "message": "Exhaust software recovery first.",
        },
    }), encoding="utf-8")

    enriched = colmap_engine._enrich_surface_support_failure(run_dir, {
        "code": "ortho.dsm_support",
        "actions": [
            {"code": "review_targeted_infill", "label": "Review infill"},
            {"code": "fresh_rebuild", "label": "Rebuild"},
        ],
        "evidence": {},
    })

    recovery = enriched["evidence"]["saved_depth_recovery"]
    assert recovery["eligible"] is True
    assert recovery["source"] == "verified_external_workspace"
    assert enriched["evidence"]["software_recovery"]["state"] == "available"
    plan = enriched["evidence"]["targeted_infill_plan"]
    assert plan["status"] == "blocked_pending_software_recovery"
    assert plan["estimate"] == {}
    codes = [item["code"] for item in enriched["actions"]]
    assert codes[0] == "resume_saved_depth_recovery"
    assert "review_targeted_infill" not in codes
