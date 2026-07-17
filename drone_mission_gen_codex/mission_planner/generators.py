# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import math

from .geometry import (
    corridor_path,
    crosshatch_path_for_polygon,
    grid_path_for_polygon,
    orbit_points,
    path_distance_m,
)
from .models import (
    CameraSpec,
    CompatibilityProfile,
    MissionPlan,
    MissionSettings,
    PhotogrammetryStats,
    Point,
    Waypoint,
)


def _photo_stats(
    camera: CameraSpec | None,
    altitude_m: float,
    speed_mps: float,
    frontal_overlap: float,
    side_overlap: float,
    distance_m: float,
    waypoint_count: int,
    nominal_flight_time_min: float,
    reserve_percent: float,
) -> PhotogrammetryStats:
    gsd = footprint_w = footprint_h = line_spacing = trigger_spacing = None
    if camera is not None:
        gsd = camera.ground_sample_distance_cm_px(altitude_m)
        footprint_w, footprint_h = camera.footprint_m(altitude_m)
        line_spacing = footprint_w * max(0.01, 1.0 - side_overlap)
        trigger_spacing = footprint_h * max(0.01, 1.0 - frontal_overlap)
    flight_time_min = (distance_m / max(speed_mps, 0.1)) / 60.0
    usable_time = max(1.0, nominal_flight_time_min * (1.0 - reserve_percent / 100.0))
    return PhotogrammetryStats(
        gsd_cm_px=gsd,
        footprint_width_m=footprint_w,
        footprint_height_m=footprint_h,
        line_spacing_m=line_spacing,
        trigger_spacing_m=trigger_spacing,
        estimated_image_count=waypoint_count if trigger_spacing is None else max(waypoint_count, math.ceil(distance_m / trigger_spacing)),
        estimated_flight_time_min=flight_time_min,
        estimated_distance_m=distance_m,
        battery_segments=max(1, math.ceil(flight_time_min / usable_time)),
    )


def _waypoints(points: list[Point], settings: MissionSettings, *, photo: bool = False, poi: Point | None = None) -> list[Waypoint]:
    return [
        Waypoint(
            point=Point(p.lat, p.lon, p.alt_m),
            altitude_m=p.alt_m if p.alt_m is not None else settings.altitude_m,
            speed_mps=settings.speed_mps,
            heading_mode="towardPOI" if poi else "followWayline",
            poi=poi,
            gimbal_pitch_deg=settings.gimbal_pitch_deg,
            photo=photo,
        )
        for p in points
    ]


def manual_waypoint_path(points: list[Point], settings: MissionSettings) -> MissionPlan:
    mission = MissionPlan(settings=settings, waypoints=_waypoints(points, settings), source="manual")
    mission.stats = _photo_stats(None, settings.altitude_m, settings.speed_mps, settings.frontal_overlap, settings.side_overlap, path_distance_m(points), len(points), 30.0, 25.0)
    return mission


def polygon_grid_mapping(
    polygon: list[Point],
    settings: MissionSettings,
    profile: CompatibilityProfile,
    angle_deg: float = 0.0,
    margin_m: float = 0.0,
) -> MissionPlan:
    if profile.camera is None:
        raise ValueError("mapping requires a profile camera spec for overlap calculations")
    footprint_w, footprint_h = profile.camera.footprint_m(settings.altitude_m)
    spacing = footprint_w * (1.0 - settings.side_overlap)
    points = grid_path_for_polygon(polygon, spacing, settings.altitude_m, angle_deg, margin_m)
    stats = _photo_stats(
        profile.camera,
        settings.altitude_m,
        settings.speed_mps,
        settings.frontal_overlap,
        settings.side_overlap,
        path_distance_m(points),
        len(points),
        profile.nominal_flight_time_min,
        profile.min_battery_reserve_percent,
    )
    mission = MissionPlan(settings=settings, waypoints=_waypoints(points, settings, photo=True), polygon=polygon, stats=stats, source="polygon_grid")
    return mission


def crosshatch_grid_mapping(
    polygon: list[Point],
    settings: MissionSettings,
    profile: CompatibilityProfile,
    angle_deg: float = 0.0,
    margin_m: float = 0.0,
) -> MissionPlan:
    if profile.camera is None:
        raise ValueError("mapping requires a profile camera spec for overlap calculations")
    footprint_w, _ = profile.camera.footprint_m(settings.altitude_m)
    spacing = footprint_w * (1.0 - settings.side_overlap)
    points = crosshatch_path_for_polygon(polygon, spacing, settings.altitude_m, angle_deg, margin_m)
    stats = _photo_stats(
        profile.camera,
        settings.altitude_m,
        settings.speed_mps,
        settings.frontal_overlap,
        settings.side_overlap,
        path_distance_m(points),
        len(points),
        profile.nominal_flight_time_min,
        profile.min_battery_reserve_percent,
    )
    return MissionPlan(settings=settings, waypoints=_waypoints(points, settings, photo=True), polygon=polygon, stats=stats, source="crosshatch_grid")


def poi_orbit(
    poi: Point,
    radius_m: float,
    count: int,
    settings: MissionSettings,
    clockwise: bool = True,
) -> MissionPlan:
    points = orbit_points(poi, radius_m, count, settings.altitude_m, clockwise=clockwise)
    stats = _photo_stats(None, settings.altitude_m, settings.speed_mps, settings.frontal_overlap, settings.side_overlap, path_distance_m(points), len(points), 30.0, 25.0)
    return MissionPlan(settings=settings, waypoints=_waypoints(points, settings, photo=True, poi=poi), poi=poi, stats=stats, source="poi_orbit")


def corridor_mapping(
    centerline: list[Point],
    width_m: float,
    settings: MissionSettings,
    profile: CompatibilityProfile,
) -> MissionPlan:
    if profile.camera is None:
        raise ValueError("corridor mapping requires a profile camera spec")
    footprint_w, _ = profile.camera.footprint_m(settings.altitude_m)
    spacing = footprint_w * (1.0 - settings.side_overlap)
    points = corridor_path(centerline, width_m, spacing, settings.altitude_m)
    stats = _photo_stats(
        profile.camera,
        settings.altitude_m,
        settings.speed_mps,
        settings.frontal_overlap,
        settings.side_overlap,
        path_distance_m(points),
        len(points),
        profile.nominal_flight_time_min,
        profile.min_battery_reserve_percent,
    )
    return MissionPlan(settings=settings, waypoints=_waypoints(points, settings, photo=True), stats=stats, source="corridor")


def repeatable_monitoring_route(points: list[Point], settings: MissionSettings, label: str) -> MissionPlan:
    monitor_settings = MissionSettings(**settings.to_json())
    monitor_settings.name = label
    mission = manual_waypoint_path(points, monitor_settings)
    mission.source = "repeatable_monitoring"
    return mission
