# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from mission_planner.geometry import grid_path_for_polygon, haversine_m, project, unproject
from mission_planner.models import Point


def test_projection_round_trip_small_area() -> None:
    origin = Point(37.7694, -122.4862)
    p = Point(37.7689, -122.4870)
    xy = project(p, origin)
    out = unproject(xy, origin)
    assert haversine_m(p, out) < 0.01


def test_polygon_grid_generates_boustrophedon_path() -> None:
    poly = [
        Point(0.0, 0.0),
        Point(0.0, 0.001),
        Point(0.001, 0.001),
        Point(0.001, 0.0),
    ]
    path = grid_path_for_polygon(poly, spacing_m=30, altitude_m=50)
    assert len(path) >= 4
    assert all(p.alt_m == 50 for p in path)
