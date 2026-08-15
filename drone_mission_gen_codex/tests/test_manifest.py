# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from mission_planner.distance_policy import reconcile_mini5_pro_distance_policy
from mission_planner.generators import manual_waypoint_path
from mission_planner.kmz import build_export_manifest, build_kmz_bytes, sha256_data
from mission_planner.models import MissionSettings, Point
from mission_planner.validation import validate_mission


def test_export_manifest_records_clean_room_notice_and_hash(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="manifest", altitude_m=40, speed_mps=4, rth_height_m=60),
    )
    report = validate_mission(mission, fake_profile)
    kmz = build_kmz_bytes(mission, fake_profile)
    manifest = build_export_manifest(mission, fake_profile, report, kmz_sha256=sha256_data(kmz))
    assert "WaypointMap" in manifest["clean_room_notice"]
    assert manifest["kmz_sha256"] == sha256_data(kmz)
    assert manifest["profile_verified"] is True


def test_export_manifest_records_acknowledgements_and_obstacle_note(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="manifest", altitude_m=40, speed_mps=4, rth_height_m=60),
    )
    report = validate_mission(mission, fake_profile)
    manifest = build_export_manifest(
        mission,
        fake_profile,
        report,
        kmz_sha256="abc",
        user_acknowledgements={"airspace-not-checked": {"decision": "accepted-risk"}},
        obstacle_avoidance={"mode": "bypass", "confirmed_in_dji_fly": True, "encoded_in_kmz": False},
    )
    assert manifest["user_acknowledgements"]["airspace-not-checked"]["decision"] == "accepted-risk"
    assert manifest["obstacle_avoidance"]["mode"] == "bypass"
    assert manifest["pilot_review_required"]


def test_export_manifest_records_effective_mini5_distance_policy(fake_profile) -> None:
    fake_profile.aircraft_name = "DJI Mini 5 Pro"
    fake_profile.max_mission_distance_m = 5_000.0
    reconcile_mini5_pro_distance_policy(fake_profile)
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.055, 40)],
        MissionSettings(name="distance-policy", altitude_m=40, speed_mps=4, rth_height_m=60),
    )

    manifest = build_export_manifest(
        mission,
        fake_profile,
        validate_mission(mission, fake_profile),
        kmz_sha256="abc",
    )

    assert manifest["mission_distance"]["planned_path_distance_m"] > 5_000.0
    assert manifest["mission_distance"]["effective_limit_m"] == 18_000.0
    assert manifest["mission_distance"]["policy"]["planning_margin_percent"] == 10.0
