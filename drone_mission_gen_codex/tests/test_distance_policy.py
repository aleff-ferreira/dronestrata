# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

from mission_planner.distance_policy import (
    MINI5_PRO_MISSION_DISTANCE_CEILING_M,
    effective_mission_distance_limit_m,
    reconcile_mini5_pro_distance_policy,
)
from mission_planner.generators import manual_waypoint_path
from mission_planner.models import MissionSettings, Point
from mission_planner.profile import load_profile
from mission_planner.validation import validate_mission


def test_mini5_policy_is_90_percent_of_20_km_and_is_idempotent(fake_profile) -> None:
    fake_profile.aircraft_name = "DJI Mini 5 Pro"
    fake_profile.max_mission_distance_m = 5_000.0
    fake_profile.safety_support = {"obstacle_avoidance_encoded_in_kmz": False}

    assert reconcile_mini5_pro_distance_policy(fake_profile) is True
    assert fake_profile.max_mission_distance_m == 18_000.0
    assert effective_mission_distance_limit_m(fake_profile) == 18_000.0
    assert fake_profile.safety_support["obstacle_avoidance_encoded_in_kmz"] is False
    policy = fake_profile.safety_support["mission_distance_policy"]
    assert policy["manufacturer_max_transmission_distance_m"] == 20_000.0
    assert policy["planning_margin_percent"] == 10.0
    assert policy["equipment_ceiling_m"] == 18_000.0
    assert policy["limit_semantics"] == "total_planned_path_length"
    assert policy["signal_range_guaranteed"] is False
    assert reconcile_mini5_pro_distance_policy(fake_profile) is False


def test_mini5_policy_preserves_lower_operator_limit_after_policy_is_recorded(fake_profile) -> None:
    fake_profile.aircraft_name = "Mini 5 Pro"
    fake_profile.max_mission_distance_m = 9_000.0
    reconcile_mini5_pro_distance_policy(fake_profile)
    assert fake_profile.max_mission_distance_m == 9_000.0

    fake_profile.max_mission_distance_m = 5_000.0
    assert reconcile_mini5_pro_distance_policy(fake_profile) is True
    assert fake_profile.max_mission_distance_m == 5_000.0
    assert fake_profile.safety_support["mission_distance_policy"]["configured_operational_limit_m"] == 5_000.0


def test_mini5_equipment_ceiling_clamps_higher_profile_value_but_not_other_aircraft(fake_profile) -> None:
    fake_profile.aircraft_name = "DJI Mini 5 Pro"
    fake_profile.max_mission_distance_m = 25_000.0
    assert effective_mission_distance_limit_m(fake_profile) == 18_000.0
    assert reconcile_mini5_pro_distance_policy(fake_profile) is True
    assert fake_profile.max_mission_distance_m == 18_000.0

    fake_profile.aircraft_name = "Test Aircraft"
    fake_profile.max_mission_distance_m = 25_000.0
    assert effective_mission_distance_limit_m(fake_profile) == 25_000.0


def test_route_between_old_default_and_new_ceiling_passes_while_over_ceiling_fails(fake_profile) -> None:
    fake_profile.aircraft_name = "DJI Mini 5 Pro"
    fake_profile.max_mission_distance_m = MINI5_PRO_MISSION_DISTANCE_CEILING_M
    settings = MissionSettings(name="distance", altitude_m=40, speed_mps=4, rth_height_m=60)
    under_ceiling = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.055, 40)],
        settings,
    )
    over_ceiling = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.17, 40)],
        settings,
    )

    assert not any(issue.code == "mission-distance-limit" for issue in validate_mission(under_ceiling, fake_profile).issues)
    assert any(issue.code == "mission-distance-limit" for issue in validate_mission(over_ceiling, fake_profile).issues)


def test_packaged_mini5_profiles_record_the_distance_policy() -> None:
    profile_root = Path(__file__).parents[1] / "profiles"
    for filename in ("mini5_candidate.json", "profile_template.json"):
        profile = load_profile(profile_root / filename)
        assert profile.max_mission_distance_m == 18_000.0
        assert profile.safety_support["mission_distance_policy"]["source_url"].startswith("https://www.dji.com/")
