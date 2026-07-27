# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from mission_planner.generators import manual_waypoint_path
from mission_planner.mission_io import mission_from_dict
from mission_planner.models import MissionPlan, MissionSettings, Point, Waypoint
from mission_planner.validation import split_by_waypoint_limit, validate_mission


def test_unverified_profile_blocks_export(fake_profile) -> None:
    fake_profile.verified = False
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="manual", altitude_m=40, speed_mps=4),
    )
    report = validate_mission(mission, fake_profile)
    assert report.has_errors()
    assert any(issue.code == "profile-not-exportable" for issue in report.issues)


def test_altitude_limit_blocks_export(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 130), Point(0.0, 0.001, 130)],
        MissionSettings(name="manual", altitude_m=130, speed_mps=4, rth_height_m=60),
    )
    report = validate_mission(mission, fake_profile)
    assert any(issue.code == "altitude-over-regulatory-limit" for issue in report.issues)


def test_split_by_waypoint_limit(fake_profile) -> None:
    fake_profile.max_waypoints = 5
    points = [Point(0.0, i * 0.0001, 40) for i in range(12)]
    mission = manual_waypoint_path(points, MissionSettings(name="long", altitude_m=40, speed_mps=4))
    chunks = split_by_waypoint_limit(mission, fake_profile)
    assert len(chunks) == 3
    assert all(len(chunk.waypoints) <= 5 for chunk in chunks)


def test_operational_review_items_do_not_make_report_fail(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="review", altitude_m=40, speed_mps=4, rth_height_m=60),
    )
    report = validate_mission(mission, fake_profile)
    assert report.ok is True
    assert not report.has_errors()
    assert any(issue.category == "pilot_review" for issue in report.issues)


def test_automatic_photo_actions_warn_without_verified_support(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="photos", altitude_m=40, speed_mps=4, rth_height_m=60, capture_method="waypoint", trigger_mode="waypoint", manual_interval_required=False),
    )
    for waypoint in mission.waypoints:
        waypoint.photo = True
    fake_profile.action_support["takePhoto"] = False

    report = validate_mission(mission, fake_profile)
    assert report.ok is True
    assert not report.has_errors()
    assert any(issue.code == "takephoto-unverified-automatic" and issue.category == "ready" for issue in report.issues)


def test_automatic_photo_actions_are_ready_when_takephoto_is_verified(fake_profile) -> None:
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40)],
        MissionSettings(name="photos", altitude_m=40, speed_mps=4, rth_height_m=60, capture_method="waypoint", trigger_mode="waypoint", manual_interval_required=False),
    )
    for waypoint in mission.waypoints:
        waypoint.photo = True
    fake_profile.action_support["takePhoto"] = True
    fake_profile.action_support_status["takePhoto"] = "verified_from_user_files"
    fake_profile.field_tested = False

    report = validate_mission(mission, fake_profile)
    assert report.ok is True
    assert not report.has_errors()
    assert not any(issue.code == "takephoto-unverified-automatic" for issue in report.issues)



def test_missing_profile_camera_is_pilot_review_for_prebuilt_mapping_route(fake_profile) -> None:
    fake_profile.camera = None
    mission = MissionPlan(
        settings=MissionSettings(name="prebuilt", altitude_m=50, speed_mps=4, rth_height_m=70),
        waypoints=[
            Waypoint(point=Point(0.0, 0.0, 50), altitude_m=50, speed_mps=4),
            Waypoint(point=Point(0.0, 0.001, 50), altitude_m=50, speed_mps=4),
        ],
        polygon=[Point(0.0, 0.0), Point(0.0, 0.001), Point(0.001, 0.001)],
        source="polygon_grid",
    )
    report = validate_mission(mission, fake_profile)
    camera_issue = next(issue for issue in report.issues if issue.code == "camera-missing")
    assert camera_issue.category == "pilot_review"
    assert report.ok is True


def test_prebuilt_route_accepts_frontend_extra_stats_fields() -> None:
    mission = mission_from_dict(
        {
            "settings": {"name": "prebuilt", "altitude_m": 50, "speed_mps": 4},
            "waypoints": [
                {"point": {"lat": 0.0, "lon": 0.0}, "altitude_m": 50, "speed_mps": 4},
                {"point": {"lat": 0.0, "lon": 0.001}, "altitude_m": 50, "speed_mps": 4},
            ],
            "stats": {
                "gsd_cm_px": 1.2,
                "footprint_width_m": 100,
                "footprint_height_m": 80,
                "line_spacing_m": 20,
                "trigger_spacing_m": 16,
                "estimated_image_count": 4,
                "estimated_flight_time_min": 1,
                "estimated_distance_m": 100,
                "battery_segments": 1,
                "capture_spacing_m": 12,
                "capture_interval_sec": 3,
                "memory_estimate_mb": 120,
                "overlap_quality": "good",
                "battery_margin_percent": 80,
            },
            "source": "polygon_grid",
        }
    )
    assert mission.stats is not None
    assert mission.stats.estimated_image_count == 4


def test_single_orientation_grid_carries_calibration_advisory(fake_profile) -> None:
    from mission_planner import generators

    settings = MissionSettings(name="grid", altitude_m=60, speed_mps=4)
    square = [Point(0.0, 0.0, 60), Point(0.0, 0.002, 60), Point(0.002, 0.002, 60), Point(0.002, 0.0, 60)]
    grid = generators.polygon_grid_mapping(square, settings, fake_profile)
    codes = {issue.code for issue in validate_mission(grid, fake_profile).issues}
    assert "single-orientation-calibration-risk" in codes

    crosshatch = generators.crosshatch_grid_mapping(square, settings, fake_profile)
    codes = {issue.code for issue in validate_mission(crosshatch, fake_profile).issues}
    assert "single-orientation-calibration-risk" not in codes
