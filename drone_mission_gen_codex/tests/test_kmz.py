# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import zipfile
import io
from xml.etree import ElementTree as ET

from mission_planner.generators import manual_waypoint_path
from mission_planner.command_audit import audit_mission_commands
from mission_planner.kmz import build_kmz_bytes, build_segmented_export_bundle, export_mission_bundle, round_trip_waypoint_count, verify_kmz_structure
from mission_planner.mission_io import mission_from_dict
from mission_planner.models import MissionSettings, Point


def test_kmz_is_deterministic(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="manual", altitude_m=40, speed_mps=4, rth_height_m=60),
    )
    assert build_kmz_bytes(mission, fake_profile) == build_kmz_bytes(mission, fake_profile)


def test_kmz_structure_and_roundtrip(fake_profile, tmp_path) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="manual", altitude_m=40, speed_mps=4, rth_height_m=60),
    )
    result = export_mission_bundle(mission, fake_profile, tmp_path)
    assert not result["errors"]
    kmz = result["kmz"]
    assert verify_kmz_structure(kmz) == []
    assert round_trip_waypoint_count(kmz) == 2
    with zipfile.ZipFile(kmz) as zf:
        assert sorted(zf.namelist()) == ["wpmz/template.kml", "wpmz/waylines.wpml"]


def test_export_bundle_writes_kmz_even_with_validation_errors(fake_profile, tmp_path) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 5), Point(0.0, 0.001, 5)],
        MissionSettings(name="pilot_override", altitude_m=5, speed_mps=50, rth_height_m=0),
    )

    result = export_mission_bundle(mission, fake_profile, tmp_path)

    assert result["errors"] == []
    assert result["validation_errors"]
    assert "kmz" in result
    assert verify_kmz_structure(result["kmz"]) == []


def test_take_photo_actions_serialize_when_automatic_capture_is_selected(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="photos", altitude_m=40, speed_mps=4, rth_height_m=60, capture_method="waypoint", trigger_mode="waypoint", manual_interval_required=False),
    )
    for waypoint in mission.waypoints:
        waypoint.photo = True

    fake_profile.action_support["takePhoto"] = False
    fake_profile.wpml_namespace = "http://www.uav.com/wpmz/1.0.2"
    fake_profile.action_schema = {
        "takePhoto": {
            "actionGroupModes": ["parallel"],
            "actionTriggerTypes": ["reachPoint"],
            "paramFields": ["payloadPositionIndex", "useGlobalPayloadLensIndex"],
        }
    }
    with_actions = build_kmz_bytes(mission, fake_profile)
    with zipfile.ZipFile(io.BytesIO(with_actions)) as zf:
        waylines = zf.read("wpmz/waylines.wpml")
        assert b"takePhoto" in waylines
        assert b"http://www.uav.com/wpmz/1.0.2" in waylines
        assert b"useGlobalPayloadLensIndex" in waylines
        assert b"fileSuffix" not in waylines
        root = ET.fromstring(waylines)
        ns = "{http://www.uav.com/wpmz/1.0.2}"
        groups = list(root.iter(f"{ns}actionGroup"))
        assert [g.findtext(f"{ns}actionGroupId") for g in groups] == ["1", "2"]
        assert [g.findtext(f"{ns}actionGroupStartIndex") for g in groups] == ["0", "1"]
        assert [g.findtext(f"{ns}actionGroupMode") for g in groups] == ["parallel", "parallel"]
        assert [g.findtext(f".//{ns}actionId") for g in groups] == ["1", "2"]
        assert all(g.find(f".//{ns}actionActuatorFuncParam/{ns}payloadPositionIndex") is not None for g in groups)
        assert all(g.find(f".//{ns}actionActuatorFuncParam/{ns}useGlobalPayloadLensIndex") is not None for g in groups)


def test_gimbal_rotate_is_serialized_before_waypoint_photo_when_supported(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="photos", altitude_m=40, speed_mps=4, rth_height_m=60, capture_method="waypoint", trigger_mode="waypoint", manual_interval_required=False),
    )
    for waypoint in mission.waypoints:
        waypoint.photo = True
        waypoint.gimbal_pitch_deg = -90

    fake_profile.wpml_namespace = "http://www.uav.com/wpmz/1.0.2"
    fake_profile.action_support.update({"takePhoto": True, "gimbalRotate": True})
    fake_profile.observed_fields.update({
        "waypointGimbalHeadingParam": "verified_from_user_files",
        "waypointGimbalPitchAngle": "verified_from_user_files",
    })
    fake_profile.action_schema = {
        "takePhoto": {
            "actionGroupModes": ["parallel"],
            "actionTriggerTypes": ["reachPoint"],
            "paramFields": ["payloadPositionIndex", "useGlobalPayloadLensIndex"],
        },
        "gimbalRotate": {
            "actionGroupModes": ["parallel"],
            "actionTriggerTypes": ["reachPoint"],
            "paramFields": [
                "gimbalHeadingYawBase",
                "gimbalRotateMode",
                "gimbalPitchRotateEnable",
                "gimbalPitchRotateAngle",
                "gimbalRollRotateEnable",
                "gimbalRollRotateAngle",
                "gimbalYawRotateEnable",
                "gimbalYawRotateAngle",
                "gimbalRotateTimeEnable",
                "gimbalRotateTime",
                "payloadPositionIndex",
            ],
        },
    }

    kmz = build_kmz_bytes(mission, fake_profile)

    with zipfile.ZipFile(io.BytesIO(kmz)) as zf:
        template = ET.fromstring(zf.read("wpmz/template.kml"))
        waylines = ET.fromstring(zf.read("wpmz/waylines.wpml"))
    ns = "{http://www.uav.com/wpmz/1.0.2}"
    groups = list(waylines.iter(f"{ns}actionGroup"))
    first_actions = groups[0].findall(f"{ns}action")

    assert template.findtext(f".//{ns}gimbalPitchMode") == "usePointSetting"
    assert groups[0].findtext(f"{ns}actionGroupMode") == "sequence"
    assert [action.findtext(f"{ns}actionActuatorFunc") for action in first_actions] == ["gimbalRotate", "takePhoto"]
    assert groups[0].findtext(f".//{ns}gimbalPitchRotateAngle") == "-90"
    assert sorted({item.text for item in waylines.iter(f"{ns}waypointGimbalPitchAngle")}) == ["-90"]

    audit = audit_mission_commands(kmz, mission)
    assert audit["ready"] is True
    assert audit["encoded"]["ordered_gimbal_before_photo_count"] == 2


def test_json_waypoints_inherit_configured_gimbal_pitch_and_auto_photo_flags() -> None:
    mission = mission_from_dict({
        "settings": {
            "name": "configured_pitch",
            "altitude_m": 55,
            "speed_mps": 4,
            "gimbal_pitch_deg": -45,
            "capture_mode": "orthomosaic",
            "capture_method": "waypoint",
            "trigger_mode": "waypoint",
            "manual_interval_required": False,
        },
        "waypoints": [
            {"point": {"lat": 0.0, "lon": 0.0, "alt_m": 55}, "altitude_m": 55, "speed_mps": 4},
            {"point": {"lat": 0.0, "lon": 0.001, "alt_m": 55}, "altitude_m": 55, "speed_mps": 4},
        ],
    })

    assert [waypoint.gimbal_pitch_deg for waypoint in mission.waypoints] == [-45, -45]
    assert [waypoint.photo for waypoint in mission.waypoints] == [True, True]


def test_segmented_export_bundle_contains_numbered_kmz_files_and_manifest(fake_profile) -> None:
    settings = MissionSettings(
        name="segmented_photos",
        altitude_m=40,
        speed_mps=4,
        rth_height_m=60,
        capture_method="waypoint",
        trigger_mode="waypoint",
        manual_interval_required=False,
    )
    first = manual_waypoint_path([Point(0.0, i * 0.0001, 40) for i in range(5)], settings)
    second = manual_waypoint_path([Point(0.0, (i + 4) * 0.0001, 40) for i in range(5)], MissionSettings(**{**settings.to_json(), "name": "segmented_photos_part_02"}))
    for mission in (first, second):
        for waypoint in mission.waypoints:
            waypoint.photo = True
    fake_profile.action_support["takePhoto"] = True

    data, manifest = build_segmented_export_bundle(
        [first, second],
        fake_profile,
        mission_set={"segment_count": 2, "segment_overlap": 1},
        user_acknowledgements={"pilot-authority-missing": {"decision": "pilot-authority"}},
    )

    assert manifest["segment_count"] == 2
    assert manifest["segments"][0]["waypoint_count"] == 5
    assert manifest["segments"][1]["take_photo_count"] == 5
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = sorted(zf.namelist())
        assert "README.segmented_mission_set.html" in names
        assert "manifest.segmented_mission_set.json" in names
        assert sum(name.startswith("missions/") and name.endswith(".kmz") for name in names) == 2
        saved_manifest = zf.read("manifest.segmented_mission_set.json")
    assert b"segmented_wpml_stop_and_shoot" in saved_manifest


def test_command_audit_requires_pilot_review_without_explicit_gimbal_rotate(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="photos", altitude_m=40, speed_mps=4, rth_height_m=60, capture_method="waypoint", trigger_mode="waypoint", manual_interval_required=False),
    )
    for waypoint in mission.waypoints:
        waypoint.photo = True
    fake_profile.action_support["takePhoto"] = True
    fake_profile.action_support["gimbalRotate"] = False

    audit = audit_mission_commands(build_kmz_bytes(mission, fake_profile), mission)

    assert audit["blocking_ok"] is True
    assert audit["ready"] is False
    assert any(check["key"] == "gimbal-before-photo" for check in audit["pilot_review_required"])


def test_verify_kmz_structure_rejects_unordered_gimbal_photo_group(fake_profile, tmp_path) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40)],
        MissionSettings(name="photos", altitude_m=40, speed_mps=4, rth_height_m=60, capture_method="waypoint", trigger_mode="waypoint", manual_interval_required=False),
    )
    mission.waypoints[0].photo = True
    fake_profile.action_support.update({"takePhoto": True, "gimbalRotate": True})
    fake_profile.action_schema = {
        "takePhoto": {"actionGroupModes": ["parallel"], "actionTriggerTypes": ["reachPoint"], "paramFields": ["payloadPositionIndex"]},
        "gimbalRotate": {
            "actionGroupModes": ["parallel"],
            "actionTriggerTypes": ["reachPoint"],
            "paramFields": ["gimbalPitchRotateEnable", "gimbalPitchRotateAngle", "payloadPositionIndex"],
        },
    }
    source = build_kmz_bytes(mission, fake_profile)
    raw = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(source)) as src, zipfile.ZipFile(raw, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith((".kml", ".wpml")):
                data = data.replace(
                    b"<wpml:actionGroupMode>sequence</wpml:actionGroupMode>",
                    b"<wpml:actionGroupMode>parallel</wpml:actionGroupMode>",
                )
            dst.writestr(name, data)
    broken = raw.getvalue()
    path = tmp_path / "broken.kmz"
    path.write_bytes(broken)

    errors = verify_kmz_structure(path)

    assert any("without sequence mode" in error for error in errors)
