# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from mission_planner.generators import polygon_grid_mapping
from mission_planner.models import MissionSettings, Point


def test_grid_mapping_computes_spacing(fake_profile) -> None:
    mission = polygon_grid_mapping(
        [
            Point(0.0, 0.0),
            Point(0.0, 0.001),
            Point(0.001, 0.001),
            Point(0.001, 0.0),
        ],
        MissionSettings(name="grid", altitude_m=60, speed_mps=5, side_overlap=0.7, frontal_overlap=0.8),
        fake_profile,
    )
    assert mission.stats is not None
    assert mission.stats.gsd_cm_px > 0
    assert mission.stats.line_spacing_m is not None
    assert mission.stats.trigger_spacing_m is not None
    assert mission.stats.estimated_image_count >= len(mission.waypoints)
