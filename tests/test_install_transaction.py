# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import io
import os
import zipfile
from pathlib import Path

import pytest

from dronestrata.flight_package import FlightPackageService, demo_flight_payload
from mission_planner.generators import manual_waypoint_path
from mission_planner.kmz import build_kmz_bytes, sha256_data
from mission_planner.models import (
    CameraSpec,
    CompatibilityProfile,
    DroneInfo,
    MissionSettings,
    PayloadInfo,
    Point,
)
from mission_planner.profile import load_profile, save_profile


def fake_profile() -> CompatibilityProfile:
    return CompatibilityProfile(
        profile_name="test-profile",
        aircraft_name="Test Aircraft",
        dji_fly_version="test",
        verified=True,
        drone_info=DroneInfo(drone_enum_value=68, drone_sub_enum_value=0, provenance="test"),
        payload_info=PayloadInfo(payload_enum_value=None, payload_position_index=0, provenance="test"),
        camera=CameraSpec(
            name="test-camera",
            image_width_px=8000,
            image_height_px=6000,
            sensor_width_mm=13.2,
            sensor_height_mm=8.8,
            focal_length_mm=8.8,
            provenance="test",
        ),
        max_waypoints=200,
        min_speed_mps=0.1,
        max_speed_mps=15.0,
        min_altitude_m=20.0,
        max_regulatory_altitude_m=120.0,
        max_mission_distance_m=10_000.0,
        nominal_flight_time_min=25.0,
        min_battery_reserve_percent=30.0,
        action_support={"takePhoto": True},
        action_support_status={"takePhoto": "verified_from_user_files"},
        action_schema={"takePhoto": {"actionGroupModes": ["parallel"], "actionTriggerTypes": ["reachPoint"], "paramFields": ["payloadPositionIndex", "useGlobalPayloadLensIndex"]}},
        observed_fields={"droneEnumValue": "confirmed", "payloadPositionIndex": "confirmed"},
        verified_sample_hashes=["0" * 64],
    )


def make_placeholder(root: Path, profile: CompatibilityProfile) -> Path:
    folder_name = "11111111-1111-4111-8111-111111111111"
    folder = root / folder_name
    folder.mkdir(parents=True)
    mission = manual_waypoint_path(
        [Point(0, 0, 40), Point(0, 0.001, 40)],
        MissionSettings(name="placeholder", altitude_m=40, speed_mps=4, rth_height_m=60),
    )
    kmz = build_kmz_bytes(mission, profile)
    (folder / f"{folder_name}.kmz").write_bytes(kmz)
    (root / f"{folder_name}.kmz").write_bytes(kmz)
    (folder / "image").mkdir()
    (folder / "image" / "ShotSnap.json").write_text(json.dumps({"POI_POINT": {}, "WAY_POINT": {"old.jpg": 0}}), encoding="utf-8")
    preview = root / "map_preview" / folder_name
    preview.mkdir(parents=True)
    (preview / f"{folder_name}.jpg").write_bytes(b"preview")
    for item in [folder, *folder.rglob("*"), root / f"{folder_name}.kmz", preview, *preview.rglob("*")]:
        os.utime(item, (100, 100))
    return folder


def make_service(tmp_path: Path, profile: CompatibilityProfile | None = None) -> FlightPackageService:
    active = tmp_path / "private" / "profiles" / "active.json"
    active.parent.mkdir(parents=True)
    save_profile(profile or fake_profile(), active)
    return FlightPackageService(
        profile_path=active,
        profile_seed_path=active,
        payload_store_dir=tmp_path / "private" / "payloads",
        install_plan_dir=tmp_path / "private" / "install_plans",
    )


def segmented_payload(photo_count: int = 201) -> dict:
    settings = MissionSettings(
        name="consumer_drone_large_map",
        altitude_m=40,
        speed_mps=4,
        rth_height_m=60,
        capture_mode="orthomosaic",
        capture_method="waypoint",
        trigger_mode="waypoint",
        manual_interval_required=False,
    )
    points = [Point(0.0, index * 0.00001, 40) for index in range(photo_count)]
    overlap = 2
    chunks = [points[:190], points[188:]]
    missions = []
    for index, chunk in enumerate(chunks, start=1):
        segment_settings = MissionSettings(**{**settings.to_json(), "name": f"{settings.name}_part_{index:02d}"})
        mission = manual_waypoint_path(chunk, segment_settings)
        for waypoint in mission.waypoints:
            waypoint.photo = True
        missions.append(mission)
    return {
        "mission_set": {
            "type": "segmented_wpml_stop_and_shoot",
            "original_mission_name": settings.name,
            "segment_count": len(missions),
            "segment_waypoint_limit": 190,
            "segment_overlap": overlap,
            "total_capture_waypoints": photo_count,
            "total_executed_photo_actions": sum(len(mission.waypoints) for mission in missions),
        },
        "mission_segments": [mission.to_json() for mission in missions],
    }


def test_install_apply_and_rollback_restore_placeholder(tmp_path: Path) -> None:
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    (root / "capability" / "SPEEDCapability.json").write_text("{}", encoding="utf-8")
    profile = fake_profile()
    folder = make_placeholder(root, profile)
    original_hash = sha256_data((folder / f"{folder.name}.kmz").read_bytes())
    service = make_service(tmp_path, profile)

    dry = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    applied = service.apply_install_transaction(
        root,
        demo_flight_payload(),
        selector=folder.name,
        plan_id=dry["plan_id"],
    )

    assert dry["ok"] is True
    assert dry["rollback_supported"] is True
    assert dry["hash_verified"] is True
    assert dry["write_count"] == len(dry["actions"])
    assert applied["ok"] is True
    assert applied["verification"]["checks"]["capability_json_unchanged"] is True
    assert sha256_data((folder / f"{folder.name}.kmz").read_bytes()) != original_hash

    rollback = service.rollback_install(root, applied["backup_dir"])

    assert rollback["ok"] is True
    assert sha256_data((folder / f"{folder.name}.kmz").read_bytes()) == original_hash
    assert (root / "map_preview" / folder.name / f"{folder.name}.jpg").exists()

    second_preview = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    second_apply = service.apply_install_transaction(root, demo_flight_payload(), plan_id=second_preview["plan_id"])
    assert second_apply["ok"] is True
    assert second_apply["backup_dir"] != applied["backup_dir"]


def test_large_photo_job_is_stored_and_added_as_multiple_dji_missions(tmp_path: Path) -> None:
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    profile = fake_profile()
    template = make_placeholder(root, profile)
    template_hash = sha256_data((template / f"{template.name}.kmz").read_bytes())
    service = make_service(tmp_path, profile)
    payload = segmented_payload(201)

    bundle, bundle_name, content_type = service.build_bundle_bytes(payload)
    stored = service.store_planner_payload(payload)
    reference = {"payload_id": stored["payload_id"], "sha256": stored["sha256"]}
    preview = service.plan_install_transaction(root, reference, selector=template.name)
    applied = service.apply_install_transaction(
        root,
        reference,
        selector=template.name,
        plan_id=preview["plan_id"],
    )

    assert stored["validation_ok"] is True
    assert bundle_name.endswith(".segmented_mission_set.zip")
    assert content_type == "application/zip"
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        assert sum(name.startswith("missions/") and name.endswith(".kmz") for name in archive.namelist()) == 2
    assert stored["mission_summary"]["waypoint_count"] == 201
    assert stored["mission_summary"]["segment_count"] == 2
    assert preview["ok"] is True
    assert preview["install_mode"] == "add_mission_set"
    assert len(preview["planned_mission_ids"]) == 2
    assert applied["ok"] is True
    assert len(applied["added_missions"]) == 2
    assert sha256_data((template / f"{template.name}.kmz").read_bytes()) == template_hash
    assert all(len(segment["waypoints"]) <= 190 for segment in payload["mission_segments"])

    rollback = service.rollback_install(root, applied["backup_dir"])

    assert rollback["ok"] is True
    assert rollback["rollback_verified"] is True
    assert all(not (root / item["mission_id"]).exists() for item in applied["added_missions"])


def test_large_photo_job_can_initialize_an_empty_waypoint_folder(tmp_path: Path) -> None:
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    profile = fake_profile()
    service = make_service(tmp_path, profile)
    payload = segmented_payload(201)

    preview = service.plan_install_transaction(root, payload)
    applied = service.apply_install_transaction(
        root,
        payload,
        plan_id=preview["plan_id"],
    )

    assert preview["ok"] is True
    assert preview["template"] is None
    assert applied["ok"] is True
    assert len(applied["added_missions"]) == 2
    assert all((root / item["mission_id"] / item["kmz_name"]).is_file() for item in applied["added_missions"])


def test_mtp_addition_reconciles_timeout_and_resumes_missing_entries(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    class FakeMtpBridge:
        def __init__(self) -> None:
            self.export_calls = 0
            self.verify_calls = 0

        def export_changed_files(self, mtp_path, mirror, result):
            self.export_calls += 1
            if self.export_calls == 1:
                raise TimeoutError("Windows MTP size metadata stayed at zero")
            return {
                "ok": True,
                "mode": "windows_mtp_bridge",
                "install_mode": "add_mission_set",
                "added_missions": [
                    {
                        "segment": 1,
                        "resumed_existing_folder": True,
                        "root_already_present": False,
                        "ok": True,
                    }
                ],
            }

        def verify_phone_copy(self, mtp_path, result, exported):
            self.verify_calls += 1
            if self.verify_calls == 1:
                return {
                    "ok": False,
                    "details": {"mode": "mission_set_add", "missing": ["segment_001.root_kmz"]},
                }
            return {
                "ok": True,
                "details": {"mode": "mission_set_add", "segment_count": 1},
                "checks": {"segment_001": True},
            }

    class FakeLog:
        def external_write(self, *args, **kwargs):
            return None

    bridge = FakeMtpBridge()
    service.mtp_bridge = bridge
    service.log = FakeLog()
    result = service._export_apply_to_phone(
        r"This PC\Phone\Internal storage\Android\data\dji.go.v5\files\waypoint",
        "/staged/waypoint",
        {
            "ok": True,
            "mode": "apply",
            "install_mode": "add_mission_set",
            "backup_dir": "/staged/receipt",
            "added_missions": [{"segment": 1, "mission_id": "NEW", "kmz_name": "NEW.kmz"}],
            "states": {
                "mission_installed": True,
                "verification_passed": True,
                "backup_created": True,
            },
            "mtp_bridge": {"ok": True, "mode": "windows_mtp_bridge"},
        },
    )

    assert result["ok"] is True
    assert bridge.export_calls == 2
    assert bridge.verify_calls == 2
    assert result["mtp_bridge"]["phone_updated"] is True
    assert result["mtp_bridge"]["export"]["ok"] is False
    assert result["mtp_bridge"]["export_retry"]["ok"] is True
    assert result["states"]["mission_installed"] is True
    assert result["states"]["verification_passed"] is True
    assert result["rollback_supported"] is False
    assert any("reconciled" in warning for warning in result["warnings"])


def test_install_dry_run_rejects_blocking_mission_errors_before_device_scan(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    payload = demo_flight_payload()
    payload["waypoints"] = []

    result = service.plan_install_transaction(tmp_path / "missing-waypoint", payload)

    assert result["ok"] is False
    assert result["validation"]["ok"] is False
    assert any("no waypoints" in message.lower() for message in result["errors"])


def test_active_profile_is_copied_to_private_mutable_state_without_changing_seed(tmp_path: Path) -> None:
    seed = tmp_path / "package" / "seed.json"
    seed.parent.mkdir()
    save_profile(fake_profile(), seed)
    seed_bytes = seed.read_bytes()
    active = tmp_path / "runtime" / "profiles" / "active.json"

    service = FlightPackageService(
        profile_path=active,
        profile_seed_path=seed,
        payload_store_dir=tmp_path / "payloads",
        install_plan_dir=tmp_path / "plans",
    )
    changed = service.load_profile(with_default_camera=False)
    changed.profile_name = "controller-derived"
    service._save_profile_atomic(changed)

    assert seed.read_bytes() == seed_bytes
    assert load_profile(active).profile_name == "controller-derived"
    assert active.stat().st_mode & 0o077 == 0


def test_active_mini5_profile_migrates_legacy_distance_once_and_preserves_later_lower_limit(tmp_path: Path) -> None:
    active = tmp_path / "private" / "profiles" / "active.json"
    active.parent.mkdir(parents=True)
    legacy = fake_profile()
    legacy.aircraft_name = "DJI Mini 5 Pro"
    legacy.max_mission_distance_m = 5_000.0
    legacy.safety_support = {"obstacle_avoidance_encoded_in_kmz": False}
    save_profile(legacy, active)

    service = FlightPackageService(
        profile_path=active,
        profile_seed_path=tmp_path / "unused-seed.json",
        payload_store_dir=tmp_path / "payloads",
        install_plan_dir=tmp_path / "plans",
    )
    migrated = service.load_profile(with_default_camera=False)
    assert migrated.max_mission_distance_m == 18_000.0
    assert migrated.safety_support["mission_distance_policy"]["equipment_ceiling_m"] == 18_000.0
    assert migrated.safety_support["obstacle_avoidance_encoded_in_kmz"] is False
    assert active.stat().st_mode & 0o077 == 0

    migrated.max_mission_distance_m = 5_000.0
    service._save_profile_atomic(migrated)
    FlightPackageService(
        profile_path=active,
        profile_seed_path=tmp_path / "unused-seed.json",
        payload_store_dir=tmp_path / "payloads-2",
        install_plan_dir=tmp_path / "plans-2",
    )
    assert load_profile(active).max_mission_distance_m == 5_000.0


def test_apply_rejects_mission_profile_and_placeholder_drift(tmp_path: Path) -> None:
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    profile = fake_profile()
    folder = make_placeholder(root, profile)
    original = (folder / f"{folder.name}.kmz").read_bytes()
    service = make_service(tmp_path, profile)

    mission_plan = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    changed_payload = demo_flight_payload()
    changed_payload["settings"]["name"] = "different_exact_mission"
    with pytest.raises(ValueError, match="mission changed"):
        service.apply_install_transaction(root, changed_payload, plan_id=mission_plan["plan_id"])

    profile_plan = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    changed_profile = service.load_profile(with_default_camera=False)
    changed_profile.profile_name = "changed-after-preview"
    service._save_profile_atomic(changed_profile)
    with pytest.raises(ValueError, match="profile changed"):
        service.apply_install_transaction(root, demo_flight_payload(), plan_id=profile_plan["plan_id"])

    service._save_profile_atomic(profile)
    placeholder_plan = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    (folder / "image" / "ShotSnap.json").write_text('{"changed":true}', encoding="utf-8")
    result = service.apply_install_transaction(root, demo_flight_payload(), plan_id=placeholder_plan["plan_id"])

    assert result["ok"] is False
    assert result["precondition_failed"] is True
    assert (folder / f"{folder.name}.kmz").read_bytes() == original


def test_preview_binds_the_exact_hash_verified_stored_mission(tmp_path: Path) -> None:
    profile = fake_profile()
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    folder = make_placeholder(root, profile)
    service = make_service(tmp_path, profile)
    stored = service.store_planner_payload(demo_flight_payload())
    reference = {"payload_id": stored["payload_id"], "sha256": stored["sha256"]}

    preview = service.plan_install_transaction(root, reference, selector=folder.name)
    applied = service.apply_install_transaction(root, reference, plan_id=preview["plan_id"])

    assert preview["mission_sha256"] == stored["sha256"]
    assert applied["ok"] is True


def test_plan_is_expiring_one_use_and_bound_to_root(tmp_path: Path) -> None:
    profile = fake_profile()
    root = tmp_path / "waypoint"
    other_root = tmp_path / "other" / "waypoint"
    (root / "capability").mkdir(parents=True)
    (other_root / "capability").mkdir(parents=True)
    folder = make_placeholder(root, profile)
    other = make_placeholder(other_root, profile)
    service = make_service(tmp_path, profile)

    root_plan = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    with pytest.raises(ValueError, match="root changed"):
        service.apply_install_transaction(other_root, demo_flight_payload(), selector=other.name, plan_id=root_plan["plan_id"])

    expiring = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    plan_path = service._install_plan_path(expiring["plan_id"])
    record = json.loads(plan_path.read_text(encoding="utf-8"))
    record["expires_at_epoch"] = 0
    service._write_install_plan(record)
    with pytest.raises(ValueError, match="expired"):
        service.apply_install_transaction(root, demo_flight_payload(), plan_id=expiring["plan_id"])

    usable = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    applied = service.apply_install_transaction(root, demo_flight_payload(), plan_id=usable["plan_id"])
    assert applied["ok"] is True
    with pytest.raises(ValueError, match="already used"):
        service.apply_install_transaction(root, demo_flight_payload(), plan_id=usable["plan_id"])


def test_rollback_requires_untampered_manifest_and_private_apply_receipt(tmp_path: Path) -> None:
    profile = fake_profile()
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    folder = make_placeholder(root, profile)
    service = make_service(tmp_path, profile)
    preview = service.plan_install_transaction(root, demo_flight_payload(), selector=folder.name)
    applied = service.apply_install_transaction(root, demo_flight_payload(), plan_id=preview["plan_id"])
    manifest = Path(applied["backup_manifest"])
    manifest.write_text(manifest.read_text(encoding="utf-8") + " ", encoding="utf-8")

    result = service.rollback_install(root, applied["backup_dir"])

    assert result["ok"] is False
    assert result["rollback_verified"] is False
    assert "private apply receipt" in result["error"]


def test_symlinked_waypoint_or_placeholder_is_never_modified(tmp_path: Path) -> None:
    profile = fake_profile()
    real_root = tmp_path / "real" / "waypoint"
    (real_root / "capability").mkdir(parents=True)
    make_placeholder(real_root, profile)
    linked_root = tmp_path / "linked-waypoint"
    linked_root.symlink_to(real_root, target_is_directory=True)
    service = make_service(tmp_path, profile)

    with pytest.raises(ValueError, match="symbolic link"):
        service.plan_install_transaction(linked_root, demo_flight_payload())

    unsafe_root = tmp_path / "unsafe" / "waypoint"
    unsafe_root.mkdir(parents=True)
    real_mission = next(path for path in real_root.iterdir() if path.name not in {"capability", "map_preview"} and path.is_dir())
    (unsafe_root / "linked-mission").symlink_to(real_mission, target_is_directory=True)
    result = service.plan_install_transaction(unsafe_root, demo_flight_payload())
    assert result["ok"] is False
    assert "No saved DJI Fly placeholder" in result["errors"][0]


def test_windows_mtp_rollback_is_explicitly_unsupported(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    result = service.rollback_install(
        r"This PC\Phone\Internal storage\Android\data\dji.go.v5\files\waypoint",
        tmp_path / "staging-backup",
    )

    assert result["ok"] is False
    assert result["rollback_supported"] is False
    assert result["rollback_verified"] is False
