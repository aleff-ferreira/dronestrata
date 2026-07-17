# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import pytest

from mission_planner.models import CameraSpec, CompatibilityProfile, DroneInfo, PayloadInfo


@pytest.fixture
def fake_profile() -> CompatibilityProfile:
    return CompatibilityProfile(
        profile_name="test-profile",
        aircraft_name="Test Aircraft",
        dji_fly_version="test",
        verified=True,
        drone_info=DroneInfo(drone_enum_value=999, drone_sub_enum_value=1, provenance="test"),
        payload_info=PayloadInfo(payload_enum_value=888, payload_position_index=0, provenance="test"),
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
        min_speed_mps=1.0,
        max_speed_mps=12.0,
        min_altitude_m=20.0,
        max_regulatory_altitude_m=120.0,
        max_mission_distance_m=10_000.0,
        nominal_flight_time_min=25.0,
        min_battery_reserve_percent=30.0,
        action_support={"takePhoto": False},
        observed_fields={"droneEnumValue": "confirmed-unsafe-to-change", "payloadEnumValue": "confirmed-unsafe-to-change"},
        verified_sample_hashes=["0" * 64],
        field_tested=False,
    )
