# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from copy import deepcopy
import io
import json
import zipfile

import pytest

from dronestrata.acquisition import (
    DEFAULT_MAX_MISSION_DISTANCE_M,
    HARD_ALTITUDE_CEILING_M,
    AcquisitionManifestError,
    bind_acquisition_manifest,
    optimize_acquisition,
    plan_adaptive_acquisition,
    simulate_acquisition_ablation,
    validate_acquisition_manifest,
)
from dronestrata.flight_package import FlightPackageService
from dronestrata.photo_map_engine import build_map_command_plan, config_from_payload
from dronestrata import app_server, capture_success, colmap_engine
from dronestrata import acquisition
from dronestrata.evidence.tiers import derive_product_tier


def _request(**updates: object) -> dict[str, object]:
    request: dict[str, object] = {
        "name": "canopy_evidence_test",
        "polygon": [
            {"lat": -3.1000, "lon": -60.0000},
            {"lat": -3.1000, "lon": -59.9982},
            {"lat": -3.0984, "lon": -59.9982},
            {"lat": -3.0984, "lon": -60.0000},
        ],
        "camera": {
            "name": "calibrated test camera",
            "image_width_px": 8064,
            "image_height_px": 6048,
            "sensor_width_mm": 13.2,
            "sensor_height_mm": 8.8,
            "focal_length_mm": 8.8,
            "provenance": "unit-test calibration certificate",
        },
        "target_product_tier": "survey",
        "target_gsd_cm_px": 2.5,
        "operational_min_altitude_m": 20,
        "operational_max_altitude_m": 120,
        "profile_max_altitude_m": 120,
        "terrain_relief_m": 4,
        "canopy_relief_m": 16,
        "minimum_clearance_m": 15,
        "expected_matchability": 0.6,
        "simulation_cells": 196,
    }
    request.update(updates)
    return request


def test_optimizer_selects_smallest_feasible_network_and_records_evidence_contract() -> None:
    result = optimize_acquisition(_request())

    assert result["ok"] is True
    manifest = result["manifest"]
    assert manifest["status"] == "optimized"
    assert manifest["search"]["feasible_candidate_count"] >= 1
    assert manifest["estimate"]["photograph_count"] == len(manifest["images"])
    assert len(manifest["levels"]) in {1, 2, 3}
    assert all(check["passed"] for check in manifest["constraint_checks"])
    assert manifest["tier_is_requested_not_awarded"] is True
    assert manifest["product_semantics"]["coarse_surface_role"] == "prior_or_qualified_fallback_only"
    assert manifest["adaptive_second_pass"]["uniform_oversampling"] is False
    assert manifest["adaptive_second_pass"]["authorization_gate"]["content_addressed_evidence_required"] is True
    assert all(image["geometry_source"] == "measured" for image in manifest["images"])
    assert validate_acquisition_manifest(manifest)["ok"] is True
    assert len(result["mission"]["waypoints"]) == len(manifest["images"])
    assert manifest["estimate"]["flight_distance_m"] <= DEFAULT_MAX_MISSION_DISTANCE_M
    assert manifest["limits"]["effective_max_mission_distance_m"] == DEFAULT_MAX_MISSION_DISTANCE_M


def test_optimizer_rejects_networks_over_the_effective_mission_distance_limit() -> None:
    result = optimize_acquisition(_request(max_mission_distance_m=25.0))

    assert result["ok"] is False
    assert result["manifest"]["status"] == "infeasible"
    assert result["manifest"]["search"]["candidate_count_rejected_by_distance_cap"] > 0
    assert any(
        check["name"] == "mission_path_distance_m" and check["passed"] is False
        for attempt in result["manifest"]["closest_attempts"]
        for check in attempt["checks"]
    )


def test_optimizer_preserves_lower_profile_mission_distance_limit() -> None:
    result = optimize_acquisition(
        _request(
            max_mission_distance_m=25_000.0,
            profile_max_mission_distance_m=9_000.0,
        )
    )

    assert result["ok"] is True
    assert result["manifest"]["limits"]["requested_max_mission_distance_m"] == 25_000.0
    assert result["manifest"]["limits"]["effective_max_mission_distance_m"] == 9_000.0
    assert result["manifest"]["estimate"]["flight_distance_m"] <= 9_000.0


def test_optimizer_never_generates_above_absolute_or_lower_profile_ceiling() -> None:
    result = optimize_acquisition(
        _request(
            target_gsd_cm_px=30,
            operational_max_altitude_m=600,
            profile_max_altitude_m=180,
            target_product_tier="reconnaissance",
        )
    )

    assert result["ok"] is True
    manifest = result["manifest"]
    assert manifest["limits"]["hard_generated_altitude_ceiling_m"] == HARD_ALTITUDE_CEILING_M
    assert manifest["limits"]["effective_generated_altitude_ceiling_m"] == 180
    assert max(image["altitude_m"] for image in manifest["images"]) <= 180


def test_optimizer_marks_large_exact_capture_sequence_for_segmentation() -> None:
    result = optimize_acquisition(
        _request(
            target_product_tier="reconnaissance",
            max_waypoints_per_mission=2,
        )
    )

    assert result["ok"] is True
    assert result["manifest"]["estimate"]["photograph_count"] > 2
    assert result["manifest"]["estimate"]["requires_mission_segmentation"] is True
    assert result["mission"]["settings"]["photo_action_strategy"] == "segmented_wpml_stop_and_shoot"


def test_target_gsd_clearance_conflict_fails_closed_without_tier_relaxation() -> None:
    result = optimize_acquisition(
        _request(
            target_gsd_cm_px=0.4,
            terrain_relief_m=30,
            canopy_relief_m=30,
            minimum_clearance_m=20,
        )
    )

    assert result["ok"] is False
    assert result["mission"] is None
    assert result["manifest"]["status"] == "infeasible"
    assert result["manifest"]["exportable"] is False
    assert "Target GSD requires" in result["manifest"]["reasons"][0]


def test_unimplemented_terrain_following_fails_closed() -> None:
    with pytest.raises(ValueError, match="verified DSM-backed"):
        optimize_acquisition(_request(altitude_reference="terrain_following"))


def test_binding_requires_exact_capture_and_detects_manifest_tampering() -> None:
    manifest = optimize_acquisition(_request())["manifest"]
    names = [f"DJI_{index:04d}.JPG" for index in range(len(manifest["images"]))]

    binding = bind_acquisition_manifest(manifest, names)

    assert binding["captured_file_count"] == len(names)
    assert set(binding["filename_by_image_id"].values()) == set(names)
    assert binding["pairs"]

    with pytest.raises(AcquisitionManifestError, match="capture count"):
        bind_acquisition_manifest(manifest, names[:-1])

    changed = deepcopy(manifest)
    changed["images"][0]["altitude_m"] += 1
    validation = validate_acquisition_manifest(changed)
    assert validation["ok"] is False
    assert any("SHA-256" in error for error in validation["errors"])

    contradictory = deepcopy(manifest)
    contradictory["limits"]["profile_max_altitude_m"] = 60
    contradictory["integrity"]["sha256"] = acquisition._digest_payload(
        contradictory,
        omit={"integrity"},
    )
    validation = validate_acquisition_manifest(contradictory)
    assert validation["ok"] is False
    assert any("lowest recorded limit" in error for error in validation["errors"])

    malformed = deepcopy(manifest)
    malformed["limits"] = []
    malformed["parent_child_graph"] = {"pairs": 7, "scaffold_image_ids": None}
    malformed["integrity"]["sha256"] = acquisition._digest_payload(
        malformed,
        omit={"integrity"},
    )
    validation = validate_acquisition_manifest(malformed)
    assert validation["ok"] is False
    assert any("limits" in error for error in validation["errors"])


def test_synthetic_records_cannot_claim_independent_observation_credit() -> None:
    manifest = optimize_acquisition(_request())["manifest"]
    changed = deepcopy(manifest)
    changed["images"][0]["geometry_source"] = "synthetic_reprojection"
    # Re-sign to prove validation is semantic, not merely integrity checking.
    from dronestrata import acquisition

    changed["integrity"]["sha256"] = acquisition._digest_payload(changed, omit={"integrity"})
    validation = validate_acquisition_manifest(changed)

    assert validation["ok"] is False
    assert any("independent measured capture" in error for error in validation["errors"])

    changed = deepcopy(manifest)
    changed["images"][0]["geometry_source"] = "synthetic_reprojection"
    changed["images"][0]["counts_as_independent_observation"] = False
    changed["integrity"]["sha256"] = acquisition._digest_payload(changed, omit={"integrity"})
    validation = validate_acquisition_manifest(changed)
    assert validation["ok"] is False
    assert any("proposal-only synthetic records" in error for error in validation["errors"])


def _javascript_number(text: str) -> int | float:
    # JSON.stringify(JSON.parse(x)) writes integral doubles without a fraction
    # ("120" for Python's 120.0, "0" for -0.0); Python then reads them as int.
    number = float(text)
    return int(number) if number.is_integer() and abs(number) < 2**53 else number


def _browser_round_trip(document: dict) -> dict:
    return json.loads(json.dumps(document), parse_float=_javascript_number)


def test_manifest_and_binding_digests_survive_a_browser_json_round_trip() -> None:
    result = optimize_acquisition(_request())
    manifest = result["manifest"]
    round_tripped = _browser_round_trip(manifest)
    # The fixture must actually exercise the encoder difference (Python would
    # write "120.0" where a browser wrote "120").
    assert json.dumps(round_tripped, sort_keys=True) != json.dumps(manifest, sort_keys=True)
    assert validate_acquisition_manifest(round_tripped)["ok"] is True
    assert acquisition.acquisition_document_digest(round_tripped) == manifest["integrity"]["sha256"]

    names = [f"DJI_{index:04d}.JPG" for index in range(1, len(manifest["images"]) + 1)]
    binding = bind_acquisition_manifest(round_tripped, names)
    assert binding["manifest_sha256"] == manifest["integrity"]["sha256"]
    assert acquisition.acquisition_document_digest(_browser_round_trip(binding)) == binding["integrity"]["sha256"]

    # Semantic edits still change the digest after normalization.
    edited = deepcopy(round_tripped)
    edited["images"][0]["altitude_m"] = float(edited["images"][0]["altitude_m"]) + 1.0
    assert validate_acquisition_manifest(edited)["ok"] is False

    # Non-finite numbers and non-string keys have no encoder-independent form.
    with pytest.raises(ValueError, match="non-finite"):
        acquisition._digest_payload({"value": float("nan")})
    with pytest.raises(ValueError, match="string object keys"):
        acquisition._digest_payload({"value": {1: "x"}})
    assert acquisition._canonical_json({"a": 1.0, "b": -0.0, "c": 2.5, "d": True}) == b'{"a":1,"b":0,"c":2.5,"d":true}'


def test_adaptive_mode_requires_content_addressed_acquisition_limited_decision() -> None:
    manifest = optimize_acquisition(_request())["manifest"]
    region = {
        "id": "gap-1",
        "deficit_class": "evidence_limited",
        "center": {"lat": -3.0992, "lon": -59.9991},
        "length_m": 50,
        "width_m": 6,
        "view_count": 1,
    }

    with pytest.raises(ValueError, match="authorization"):
        plan_adaptive_acquisition({"manifest": manifest, "regions": [region]})

    plan = plan_adaptive_acquisition({
        "manifest": manifest,
        "authorization": {
            "classification": "acquisition_limited",
            "software_recovery_exhausted": True,
            "evidence_sha256": "a" * 64,
        },
        "regions": [region],
    })

    assert plan["status"] == "plan_required"
    assert plan["estimate"]["additional_photos"] >= 2
    assert plan["estimate"]["uniform_refly_avoided"] is True
    assert plan["execution"]["automatic_aircraft_control"] is False


def test_adaptive_raster_mode_reuses_calibrated_corrective_planner_v2() -> None:
    manifest = optimize_acquisition(_request())["manifest"]
    expected = [[True] * 16 for _ in range(16)]
    supported = [[True] * 16 for _ in range(16)]
    for row in range(3, 13):
        supported[row][8] = False

    plan = plan_adaptive_acquisition({
        "manifest": manifest,
        "authorization": {
            "classification": "acquisition_limited",
            "software_recovery_exhausted": True,
            "evidence_sha256": "b" * 64,
        },
        "supported_mask": supported,
        "expected_mask": expected,
        "geotransform": [500000, 2, 0, 9600000, 0, -2],
        "epsg": 31980,
    })

    assert plan["planner"] == "existing calibrated corrective-flight planner v2"
    assert plan["quality_policy"].startswith("Existing QA thresholds remain unchanged")
    assert plan["execution"]["automatic_aircraft_control"] is False


def test_ablation_report_distinguishes_proxies_from_empirical_metrics() -> None:
    report = simulate_acquisition_ablation(_request())

    assert report["ok"] is True
    assert [arm["arm"] for arm in report["arms"]] == [
        "conventional_high_overlap_baseline",
        "equal_image_count_single_scale_control",
        "detailed_only_sparse",
        "detailed_only_60",
        "fixed_multiscale_60_percent",
        "multiscale_oblique_ties",
        "conservative_multiscale",
        "optimized",
        "adaptive_add_back",
    ]
    assert all(arm["measured_reconstruction_metrics"]["pose_error"] is None for arm in report["arms"])
    assert all(isinstance(arm["plan_arm"], dict) and arm["plan_arm"]["id"] for arm in report["arms"])
    by_arm = {arm["arm"]: arm for arm in report["arms"]}
    assert "deviation" in by_arm["detailed_only_sparse"]["plan_arm"]
    assert "preferred first field design" in by_arm["multiscale_oblique_ties"]["plan_arm"]["description"]
    assert by_arm["conservative_multiscale"]["photograph_count"] >= by_arm["multiscale_oblique_ties"]["photograph_count"]
    optimized_arm = by_arm["optimized"]
    control_arm = by_arm["equal_image_count_single_scale_control"]
    assert control_arm["photograph_count"] == optimized_arm["photograph_count"]
    assert control_arm["control_construction"]["target_photo_count"] == optimized_arm["photograph_count"]
    assert report["arms"][-1]["additional_photos_over_sparse"] >= 0


def test_audit_export_carries_validated_acquisition_manifest() -> None:
    result = optimize_acquisition(_request(target_product_tier="reconnaissance"))
    payload = {
        "mission": result["mission"],
        "acquisition_manifest": result["manifest"],
    }

    data, _filename, _content_type = FlightPackageService().build_bundle_bytes(payload, package="simulation")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        assert any(name.endswith(".acquisition_manifest.json") for name in names)
        export_name = next(name for name in names if name.endswith(".manifest.json") and not name.endswith(".acquisition_manifest.json"))
        export_manifest = __import__("json").loads(archive.read(export_name))
    assert export_manifest["acquisition"]["sha256"] == result["manifest"]["integrity"]["sha256"]

    with pytest.raises(ValueError, match="require an audit or simulation package"):
        FlightPackageService().build_bundle_bytes(payload, package="kmz")


def test_segmented_audit_binds_unique_capture_count_and_outer_manifest() -> None:
    result = optimize_acquisition(_request(target_product_tier="reconnaissance"))
    raw_mission = result["mission"]
    waypoints = list(raw_mission["waypoints"])
    split = max(3, len(waypoints) // 2 + 1)
    chunks = [waypoints[:split], waypoints[split:]]
    segments = []
    for index, chunk in enumerate(chunks, 1):
        segment = deepcopy(raw_mission)
        segment["settings"]["name"] = f"acquisition_part_{index:02d}"
        segment["waypoints"] = deepcopy(chunk)
        segments.append(segment)
    payload = {
        "mission_set": {
            "type": "segmented_wpml_stop_and_shoot",
            "original_mission_name": "acquisition",
            "segment_count": 2,
            "segment_waypoint_limit": split,
            "segment_overlap": 0,
            "exact_observation_contract": True,
            "total_capture_waypoints": len(waypoints),
            "total_executed_photo_actions": sum(len(chunk) for chunk in chunks),
        },
        "mission_segments": segments,
        "acquisition_manifest": result["manifest"],
    }

    data, _name, _content_type = FlightPackageService().build_bundle_bytes(payload, package="simulation")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        outer = json.loads(archive.read("manifest.segmented_mission_set.json"))
        full_name = "acquisition.acquisition_manifest.json"
        assert full_name in archive.namelist()
        assert json.loads(archive.read(full_name))["integrity"] == result["manifest"]["integrity"]
    assert outer["mission_set"]["acquisition"]["sha256"] == result["manifest"]["integrity"]["sha256"]

    repeated = deepcopy(payload)
    repeated["mission_segments"][1]["waypoints"].insert(
        0,
        deepcopy(repeated["mission_segments"][0]["waypoints"][-1]),
    )
    repeated["mission_set"]["segment_overlap"] = 1
    repeated["mission_set"]["exact_observation_contract"] = False
    repeated["mission_set"]["total_executed_photo_actions"] += 1
    with pytest.raises(ValueError, match="may not repeat photo actions"):
        FlightPackageService().build_bundle_bytes(repeated, package="simulation")


def test_device_storage_preserves_manifest_and_rejects_route_drift(
    tmp_path, monkeypatch
) -> None:
    result = optimize_acquisition(_request(target_product_tier="reconnaissance"))
    payload = {
        "mission": result["mission"],
        "acquisition_manifest": result["manifest"],
        "obstacle_avoidance": {"mode": "pilot_review"},
    }
    captured: dict[str, object] = {}
    handler = object.__new__(app_server.DroneStrataHandler)

    def store(concrete, _acknowledgements):
        captured["payload"] = concrete
        return {"ok": True, "payload": concrete, "sha256": "a" * 64}

    monkeypatch.setattr(handler, "_store_mission_payload", store)
    resolved = handler._resolved_mission_payload(payload)

    assert resolved["acquisition_manifest"]["integrity"] == result["manifest"]["integrity"]
    assert captured["payload"] == resolved

    service = FlightPackageService(
        payload_store_dir=tmp_path / "payloads",
        install_plan_dir=tmp_path / "install-plans",
    )
    stored = service.store_planner_payload(payload)
    loaded = service.get_planner_payload(stored["payload_id"], sha256=stored["sha256"])
    assert loaded["payload"]["acquisition_manifest"]["integrity"] == result["manifest"]["integrity"]

    changed = deepcopy(payload)
    changed["mission"]["waypoints"].pop()
    with pytest.raises(ValueError, match="observation count"):
        service.store_planner_payload(changed)
    with pytest.raises(ValueError, match="observation count"):
        service._mission_install_inputs(changed)

    reordered = deepcopy(payload)
    reordered["mission"]["waypoints"][0], reordered["mission"]["waypoints"][1] = (
        reordered["mission"]["waypoints"][1],
        reordered["mission"]["waypoints"][0],
    )
    with pytest.raises(ValueError, match="immutable manifest observation order"):
        service.store_planner_payload(reordered)


def test_manifest_selects_opt_in_hierarchy_route_without_changing_legacy_default() -> None:
    manifest = optimize_acquisition(_request(target_product_tier="reconnaissance"))["manifest"]

    legacy = config_from_payload({"engine": "colmap"})
    hierarchy = config_from_payload({"engine": "colmap", "acquisition_manifest": manifest})
    plan = build_map_command_plan(["A.JPG", "B.JPG"], hierarchy)

    assert legacy.colmap_matching_strategy == "auto"
    assert legacy.acquisition_manifest is None
    assert hierarchy.colmap_matching_strategy == "hierarchy"
    assert hierarchy.photo_selection_policy == "keep_all"
    assert plan["matching"]["strategy"] == "hierarchy"
    assert any("matches_importer" in command["cmd"] for command in plan["commands"])
    assert any("bundle_adjuster" in command["cmd"] for command in plan["commands"])


def test_hierarchy_runtime_files_bind_verified_capture_order_and_commands(
    tmp_path, monkeypatch
) -> None:
    manifest = optimize_acquisition(_request(target_product_tier="reconnaissance"))["manifest"]
    names = [f"DJI_{index + 1}.JPG" for index in range(len(manifest["images"]))]
    # Reverse lexicographic input proves the binder owns natural ordering.
    sources = []
    for name in reversed(names):
        path = tmp_path / name
        path.touch()
        sources.append(path)
    monkeypatch.setattr(
        capture_success,
        "_extract_photo_point",
        lambda path, include_quality=False: type("Capture", (), {
            "captured_at": f"2026-08-13T12:{int(path.stem.split('_')[-1]) // 60:02d}:{int(path.stem.split('_')[-1]) % 60:02d}",
            "sequence": int(path.stem.split("_")[-1]),
        })(),
    )
    qa = tmp_path / "QA"
    qa.mkdir()

    runtime = colmap_engine._prepare_acquisition_hierarchy(manifest, sources, qa)

    assert runtime["pair_count"] >= len(names) - 1
    assert (qa / "acquisition_manifest.json").is_file()
    assert (qa / "acquisition_binding.json").is_file()
    assert (qa / "acquisition_pairs.txt").read_text().strip()
    binding = json.loads((qa / "acquisition_binding.json").read_text())
    assert binding["binding_method"] == "exif_datetime_original_then_camera_sequence"
    assert binding["capture_order_evidence"]["status"] == "verified"
    assert binding["capture_order_evidence"]["ordered_records"][0]["name"] == "DJI_1.JPG"
    match_command = colmap_engine._hierarchy_matches_command(
        "colmap", tmp_path / "db.db", runtime["pairs_path"], tiepoint_profile="standard"
    )
    assert "matches_importer" in match_command
    assert match_command[match_command.index("--match_type") + 1] == "pairs"
    ba_command = colmap_engine._hierarchy_bundle_adjuster_command(
        "colmap", tmp_path / "triangulated", tmp_path / "final"
    )
    assert "bundle_adjuster" in ba_command
    assert ba_command[ba_command.index("--BundleAdjustment.refine_points3D") + 1] == "1"
    scaffold_command = colmap_engine._hierarchy_scaffold_mapper_command(
        "colmap",
        tmp_path / "db.db",
        tmp_path / "images",
        tmp_path / "scaffold",
        qa / "acquisition_scaffold.txt",
        prior_position_std_xy_m=0.05,
        prior_position_std_z_m=0.1,
        robust_prior_loss=False,
        fix_focal_length=True,
    )
    assert "pose_prior_mapper" in scaffold_command
    assert scaffold_command[scaffold_command.index("--Mapper.image_list_path") + 1].endswith("acquisition_scaffold.txt")
    assert scaffold_command[scaffold_command.index("--prior_position_std_x") + 1] == "0.05"
    weighted_bundle = colmap_engine._hierarchy_pose_prior_bundle_command(
        "colmap",
        tmp_path / "db.db",
        tmp_path / "images",
        tmp_path / "triangulated",
        tmp_path / "final",
        prior_position_std_xy_m=0.05,
        prior_position_std_z_m=0.1,
        robust_prior_loss=False,
        refine_principal_point=False,
        fix_focal_length=True,
    )
    assert "pose_prior_mapper" in weighted_bundle
    assert weighted_bundle[weighted_bundle.index("--input_path") + 1].endswith("triangulated")
    assert weighted_bundle[weighted_bundle.index("--Mapper.fix_existing_frames") + 1] == "0"


def test_hierarchy_capture_binding_refuses_ambiguous_chronology(
    tmp_path, monkeypatch
) -> None:
    images = [tmp_path / "renamed-a.jpg", tmp_path / "renamed-b.jpg"]
    for image in images:
        image.touch()
    monkeypatch.setattr(
        capture_success,
        "_extract_photo_point",
        lambda _path, include_quality=False: type("Capture", (), {
            "captured_at": "2026-08-13T12:00:00",
            "sequence": None,
        })(),
    )

    with pytest.raises(ValueError, match="chronology is ambiguous"):
        colmap_engine._acquisition_capture_order(images)


def test_requested_acquisition_tier_caps_claim_without_weakening_acceptance() -> None:
    reconnaissance = derive_product_tier(
        sparse_origin="classical",
        acquisition_target_tier="reconnaissance",
    )
    fallback = derive_product_tier(
        sparse_origin="classical",
        acquisition_target_tier="qualified_fallback",
    )

    assert reconnaissance["tier"] == "reconnaissance"
    assert reconnaissance["survey_grade"] is False
    assert fallback["tier"] == "qualified_fallback"
    assert fallback["survey_grade"] is False


def test_actual_coarse_only_geometry_caps_claim_at_qualified_fallback() -> None:
    fallback = derive_product_tier(
        sparse_origin="classical",
        acquisition_target_tier="survey",
        coarse_fallback_present=True,
    )

    assert fallback["tier"] == "qualified_fallback"
    assert fallback["survey_grade"] is False
    assert "coarse-only geometry cells present" in fallback["reasons"]

    incomplete = derive_product_tier(
        sparse_origin="classical",
        acquisition_target_tier="survey",
        fine_geometry_incomplete=True,
    )
    assert incomplete["tier"] == "qualified_fallback"
    assert any("fine measured geometry is incomplete" in reason for reason in incomplete["reasons"])


def _assert_pruned_network_is_internally_consistent(manifest: dict) -> None:
    """A pruned winner must be rebuilt as a coherent network, not a subset with dangling references."""

    images = manifest["images"]
    image_by_id = {image["image_id"]: image for image in images}
    level_index = {level["level_id"]: level["level_index"] for level in manifest["levels"]}
    assert manifest["observation_order"] == [image["image_id"] for image in images]
    for level in manifest["levels"]:
        level_ids = [image["image_id"] for image in images if image["level_id"] == level["level_id"]]
        assert level_ids == [f"{level['level_id']}-I{index:04d}" for index in range(1, len(level_ids) + 1)]
        assert level["planned_image_count"] == len(level_ids)
    for image in images:
        for parent in image["parent_image_ids"]:
            assert parent in image_by_id
            assert image_by_id[parent]["level_index"] == image["level_index"] - 1
        if image["level_index"] > 0:
            assert image["parent_image_ids"], "every lower-level image keeps at least one surviving parent"
    graph = manifest["parent_child_graph"]
    assert all(pair["image_a"] in image_by_id and pair["image_b"] in image_by_id for pair in graph["pairs"])
    assert set(graph["scaffold_image_ids"]) <= set(image_by_id)
    assert graph["global_view_graph"]["node_count"] == len(images)
    assert graph["global_view_graph"]["connected"] is True
    design = manifest["selected_design"]
    assert design["family"] == "pruned"
    assert design["pruned_image_count"] >= 1
    assert manifest["search"]["selected_candidate_kind"] == "pruned"
    assert manifest["search"]["candidate_kind_counts"]["pruned"] >= 1
    assert any(
        f"removed {design['pruned_image_count']} redundant" in decision and design["pruned_from_family"] in decision
        for decision in manifest["decisions"]
    )
    assert level_index[images[-1]["level_id"]] == len(manifest["levels"]) - 1


def test_survey_requires_finest_level_two_view_support_and_reconnaissance_only_discloses_it() -> None:
    survey = optimize_acquisition(_request())["manifest"]
    reconnaissance = optimize_acquisition(_request(target_product_tier="reconnaissance"))["manifest"]

    assert survey["criteria"]["minimum_finest_two_view_fraction"] == 0.95
    assert reconnaissance["criteria"]["minimum_finest_two_view_fraction"] == 0.0
    for manifest in (survey, reconnaissance):
        coverage = manifest["acquisition_geometry_qa"]["coverage"]
        assert 0.0 <= coverage["finest_level_two_view_fraction"] <= 1.0
        assert coverage["finest_level_two_view_fraction"] <= coverage["fine_geometry_authoritative_fraction"] + 1e-12
        assert all(
            record["finest_level_two_view_support"] is (record["fine_view_count"] >= 2)
            for record in manifest["acquisition_geometry_qa"]["cell_records"]
        )
    survey_check = next(check for check in survey["constraint_checks"] if check["name"] == "finest_level_two_view_support")
    assert survey_check["required"] == 0.95
    assert survey_check["passed"] is True
    assert survey["acquisition_geometry_qa"]["coverage"]["finest_level_two_view_fraction"] >= 0.95
    reconnaissance_check = next(
        check for check in reconnaissance["constraint_checks"] if check["name"] == "finest_level_two_view_support"
    )
    assert reconnaissance_check["required"] == 0.0
    assert reconnaissance_check["passed"] is True
    # The reconnaissance winner for this request keeps declared one-fine-ray cells;
    # the fraction is disclosed but the tier is allowed to accept it.
    assert reconnaissance["acquisition_geometry_qa"]["coverage"]["finest_level_two_view_fraction"] < 0.95


def test_multiscale_survey_winner_cannot_lean_on_near_fine_parent_rays_beyond_five_percent() -> None:
    manifest = optimize_acquisition(_request(target_gsd_cm_px=1.5, simulation_cells=256))["manifest"]

    assert len(manifest["levels"]) == 2, "1.5 cm/px under a 120 m ceiling admits an overview level"
    coverage = manifest["acquisition_geometry_qa"]["coverage"]
    records = manifest["acquisition_geometry_qa"]["cell_records"]
    fine_level = manifest["levels"][-1]["level_id"]
    near_fine_only = [
        record for record in records
        if record["fine_view_count"] == 1 and record["fine_geometry_authoritative"]
    ]
    # The near-fine loophole cells still exist and are disclosed, but the
    # search may no longer satisfy survey geometry through them.
    assert near_fine_only, "expected some declared one-fine-ray cells localised by an overview parent"
    assert all(record["finest_level_two_view_support"] is False for record in near_fine_only)
    assert len(near_fine_only) / len(records) <= 0.05 + 1e-12
    assert coverage["finest_level_two_view_fraction"] >= 0.95
    assert coverage["fine_geometry_authoritative_fraction"] >= coverage["finest_level_two_view_fraction"]
    assert sum(1 for image in manifest["images"] if image["level_id"] == fine_level) >= 2
    # The winner for this request is a prune of the best lattice; the prune
    # pass must hand back a fully rebuilt network (ids, parents, scaffold, census).
    assert manifest["selected_design"]["family"] == "pruned"
    _assert_pruned_network_is_internally_consistent(manifest)


def test_fixed_timestamp_makes_manifest_and_cli_reproducible(tmp_path) -> None:
    request = _request(created_at="2026-08-13T12:00:00-04:00")
    first = optimize_acquisition(request)
    second = optimize_acquisition(request)
    assert first["manifest"] == second["manifest"]
    assert first["manifest"]["created_at"] == "2026-08-13T16:00:00+00:00"

    request_path = tmp_path / "request.json"
    output_path = tmp_path / "result.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    assert acquisition.main(["optimize", str(request_path), "--output", str(output_path)]) == 0
    assert json.loads(output_path.read_text(encoding="utf-8")) == first
