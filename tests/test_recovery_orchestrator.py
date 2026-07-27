# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dronestrata.recovery_orchestrator import (
    begin_recovery_attempt,
    diagnose_surface_failure,
    find_terminal_repeat,
    finish_recovery_attempt,
    recovery_attempt_signature,
    implementation_digest,
)


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _signed(value: dict) -> dict:
    document = dict(value)
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    document["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    return document


def test_verified_saved_depths_classify_failure_as_pipeline_recoverable(tmp_path: Path) -> None:
    _write(tmp_path / "ortho_debug" / "stage_result.json", {
        "code": "ortho.dsm_support",
        "evidence": {"raw_support_fraction": 0.232, "bounded_support_fraction": 0.644},
    })
    _write(tmp_path / "QA" / "saved_depth_recovery_source.json", _signed({
        "status": "passed",
        "dataset_digest": "a" * 64,
        "depth_product_audit": {
            "status": "passed",
            "fusion_only_recovery_eligible": True,
            "registered_image_count": 103,
            "photometric_view_count": 103,
            "geometric_view_count": 103,
            "paired_view_count": 103,
        },
    }))

    decision = diagnose_surface_failure(tmp_path)

    assert decision["classification"] == "pipeline_recoverable"
    assert decision["recommended_action"] == "resume_verified_saved_depths"
    assert decision["acquisition_plan_allowed"] is False
    assert decision["measured"]["photometric_depth_view_count"] == 103


def test_acquisition_classification_requires_exhausted_recovery_and_cell_evidence(tmp_path: Path) -> None:
    _write(tmp_path / "ortho_debug" / "stage_result.json", {"code": "ortho.dsm_support"})
    _write(tmp_path / "QA" / "depth_product_integrity.json", {"fusion_only_recovery_eligible": False})
    _write(tmp_path / "QA" / "dense_surface_recovery.json", {"status": "not_eligible"})
    _write(tmp_path / "QA" / "deficit_classification.json", {"class_counts": {"evidence_limited": 3}})

    decision = diagnose_surface_failure(tmp_path)

    assert decision["classification"] == "acquisition_limited"
    assert decision["acquisition_plan_allowed"] is True


def test_product_alignment_rejection_is_not_misreported_as_unknown_or_reflight(tmp_path: Path) -> None:
    _write(tmp_path / "QA" / "product_contract.json", {
        "state": "rejected",
        "qa": {
            "failures": [{
                "code": "misregistration_evidence_incomplete",
                "overridden": False,
                "evidence": {
                    "measured_windows": 123,
                    "planned_windows": 150,
                    "measured_p90_m": 0.71,
                    "coverage_penalized_p90_m": 1.92,
                    "rejection_counts": {
                        "ambiguous_repeated_texture": 22,
                        "missing_rgb": 5,
                    },
                },
            }],
        },
    })
    _write(tmp_path / "ortho_debug" / "displacement_windows.json", {"window_count": 150})
    (tmp_path / "ortho_debug" / "displacement_windows.npz").write_bytes(b"fixed evidence")

    decision = diagnose_surface_failure(tmp_path, {"code": "product_validation_failed"})

    assert decision["classification"] == "mixed"
    assert decision["recommended_action"] == "validate_alignment_evidence"
    assert decision["acquisition_plan_allowed"] is False
    assert decision["measured"]["metrics"]["planned_windows"] == 150
    assert "22 repetitive-texture" in decision["explanation"]


def test_diagnosis_resolves_same_dataset_depth_evidence_from_recovery_lineage(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    current = runs / "current"
    source = runs / "source"
    digest = "a" * 64
    _write(current / "QA" / "product_contract.json", {
        "qa": {"failures": [{
            "code": "misregistration_evidence_incomplete",
            "evidence": {"rejection_counts": {"ambiguous_repeated_texture": 2, "missing_rgb": 1}},
        }]},
    })
    _write(current / "ortho_debug" / "stats.json", {
        "dataset_fingerprint": digest,
        "images_registered": 103,
    })
    _write(current / "QA" / "dense_fusion.json", {
        "spatial_recovery": {"decision_trace": str(source / "QA" / "dense_surface_recovery.json")},
    })
    _write(source / "source_manifest.json", {"dataset_fingerprint": digest})
    _write(source / "QA" / "dense_surface_recovery.json", {
        "status": "surface_recovered_product_candidate",
        "global_surface_binding": {"status": "passed"},
    })
    _write(source / "QA" / "saved_depth_recovery_source.json", _signed({
        "status": "passed",
        "dataset_digest": digest,
        "depth_product_audit": {
            "status": "passed",
            "fusion_only_recovery_eligible": True,
            "registered_image_count": 103,
            "photometric_view_count": 103,
            "geometric_view_count": 103,
            "paired_view_count": 103,
            "product_count": 206,
            "valid_product_count": 206,
        },
    }))

    decision = diagnose_surface_failure(current)

    assert decision["measured"]["registered_image_count"] == 103
    assert decision["measured"]["photometric_depth_view_count"] == 103
    assert decision["measured"]["paired_depth_view_count"] == 103
    assert decision["measured"]["saved_depth_recovery_status"] == "surface_recovered_product_candidate"
    assert decision["measured"]["global_surface_binding_passed"] is True
    assert any("saved_depth_recovery_source.json" in item["path"] for item in decision["artifact_references"])


def test_diagnosis_rejects_cross_dataset_recovery_lineage(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    current = runs / "current"
    source = runs / "source"
    _write(current / "ortho_debug" / "stats.json", {
        "dataset_fingerprint": "a" * 64,
        "images_registered": 17,
    })
    _write(current / "QA" / "dense_fusion.json", {
        "spatial_recovery": {"decision_trace": str(source / "QA" / "dense_surface_recovery.json")},
    })
    _write(source / "source_manifest.json", {"dataset_fingerprint": "b" * 64})
    _write(source / "QA" / "dense_surface_recovery.json", {"status": "accepted"})
    _write(source / "QA" / "saved_depth_recovery_source.json", _signed({
        "status": "passed",
        "dataset_digest": "b" * 64,
        "depth_product_audit": {
            "status": "passed",
            "product_count": 34,
            "valid_product_count": 34,
            "registered_image_count": 17,
        },
    }))

    decision = diagnose_surface_failure(current)

    assert decision["measured"]["registered_image_count"] == 17
    assert decision["measured"]["photometric_depth_view_count"] is None
    assert not any("saved_depth_recovery_source.json" in item["path"] for item in decision["artifact_references"])


def test_diagnosis_separates_retained_surface_from_pruned_depth_audit(tmp_path: Path) -> None:
    _write(tmp_path / "QA" / "product_contract.json", {
        "qa": {"failures": [{
            "code": "misregistration_evidence_incomplete",
            "evidence": {"rejection_counts": {"ambiguous_repeated_texture": 4}},
        }]},
    })
    _write(tmp_path / "ortho_debug" / "stats.json", {"images_registered": 103})
    _write(tmp_path / "QA" / "dense_fusion.json", {
        "status": "passed",
        "selected_strategy": "policy_composite",
        "selected_point_count": 2_803_510,
    })
    checkpoint_root = tmp_path / "checkpoints" / "post_dense"
    fused = checkpoint_root / "assets" / "dense" / "fused.ply"
    fusion_evidence = checkpoint_root / "assets" / "QA" / "dense_fusion.json"
    fused.parent.mkdir(parents=True, exist_ok=True)
    fusion_evidence.parent.mkdir(parents=True, exist_ok=True)
    fused.write_bytes(b"valid retained surface")
    fusion_evidence.write_text('{"status":"passed"}', encoding="utf-8")
    _write(checkpoint_root / "checkpoint.json", _signed({
        "schema": "dronestrata.colmap-post-dense-checkpoint/v1",
        "status": "ready",
        "artifacts": [
            {
                "path": "assets/dense/fused.ply",
                "target": "dense/fused.ply",
                "size_bytes": fused.stat().st_size,
                "sha256": hashlib.sha256(fused.read_bytes()).hexdigest(),
            },
            {
                "path": "assets/QA/dense_fusion.json",
                "target": "QA/dense_fusion.json",
                "size_bytes": fusion_evidence.stat().st_size,
                "sha256": hashlib.sha256(fusion_evidence.read_bytes()).hexdigest(),
            },
        ],
    }))
    _write(tmp_path / "QA" / "recovery_attempt.json", _signed({
        "schema": "dronestrata.recovery-attempt/v1",
        "status": "rejected",
        "action": "resume_post_dense_with_conditional_saved_depth_fusion",
    }))

    decision = diagnose_surface_failure(tmp_path)
    measured = decision["measured"]

    assert measured["registered_image_count"] == 103
    assert measured["photometric_depth_view_count"] is None
    assert measured["saved_depth_recovery_eligible"] is None
    assert measured["saved_depth_recovery_status"] == "surface_checkpoint_retained"
    assert measured["global_surface_binding_passed"] is None
    assert measured["depth_product_audit_available"] is False
    assert measured["surface_checkpoint_retained"] is True
    assert any("per-view depth audit is no longer retained" in item for item in decision["uncertainties"])
    paths = {item["path"] for item in decision["artifact_references"]}
    assert "QA/recovery_attempt.json" in paths
    assert "checkpoints/post_dense/checkpoint.json" in paths


def test_attempt_manifest_blocks_only_identical_terminal_repeat(tmp_path: Path) -> None:
    run = tmp_path / "run-1"
    path = begin_recovery_attempt(
        run,
        source_run_dir=tmp_path / "source",
        dataset_digest="a" * 64,
        source_checkpoint_id="post-dense-1",
        action="resume_post_dense_with_conditional_saved_depth_fusion",
        parameters={"dsm_fill_distance_m": 6.0},
        dependency_identities={"engine": "b" * 64},
    )
    terminal = finish_recovery_attempt(path, status="rejected", outcome={"failure_code": "alignment"})

    assert find_terminal_repeat([run], attempt_signature=terminal["attempt_signature"])
    changed = recovery_attempt_signature(
        dataset_digest="a" * 64,
        source_checkpoint_id="post-dense-1",
        action="resume_post_dense_with_conditional_saved_depth_fusion",
        parameters={"dsm_fill_distance_m": 4.0},
        dependency_identities={"engine": "b" * 64},
    )
    assert find_terminal_repeat([run], attempt_signature=changed) is None


def test_attempt_signature_uses_checkpoint_content_not_recommit_id() -> None:
    common = {
        "dataset_digest": "a" * 64,
        "action": "resume_post_dense_with_conditional_saved_depth_fusion",
        "parameters": {"dsm_fill_distance_m": 6.0},
        "dependency_identities": {
            "checkpoint_content_sha256": "c" * 64,
            "engine": "b" * 64,
        },
    }

    first = recovery_attempt_signature(source_checkpoint_id="post-dense-first", **common)
    recommitted = recovery_attempt_signature(source_checkpoint_id="post-dense-second", **common)

    assert recommitted == first


def test_recovery_policy_digest_excludes_advisory_diagnosis_source() -> None:
    source = Path(__file__).resolve().parents[1] / "dronestrata" / "recovery_orchestrator.py"
    text = source.read_text(encoding="utf-8")
    marker = "# ADVISORY DIAGNOSIS BOUNDARY"

    assert marker in text
    expected = hashlib.sha256(text.partition(marker)[0].encode("utf-8")).hexdigest()
    assert implementation_digest() == expected
