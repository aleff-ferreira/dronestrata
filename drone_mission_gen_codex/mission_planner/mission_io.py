# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .generators import (
    corridor_mapping,
    crosshatch_grid_mapping,
    manual_waypoint_path,
    poi_orbit,
    polygon_grid_mapping,
    repeatable_monitoring_route,
)
from .models import MissionPlan, MissionSettings, PhotogrammetryStats, Point, Waypoint
from .profile import load_profile


def point_from_dict(data: dict[str, Any]) -> Point:
    return Point(lat=float(data["lat"]), lon=float(data["lon"]), alt_m=data.get("alt_m"))


def settings_from_dict(data: dict[str, Any]) -> MissionSettings:
    allowed = MissionSettings().__dict__.keys()
    return MissionSettings(**{k: v for k, v in data.items() if k in allowed})


def waypoint_from_dict(data: dict[str, Any], defaults: MissionSettings) -> Waypoint:
    point_data = data.get("point", data)
    point = point_from_dict(point_data)
    poi = point_from_dict(data["poi"]) if data.get("poi") else None
    return Waypoint(
        point=point,
        altitude_m=float(data.get("altitude_m", point.alt_m if point.alt_m is not None else defaults.altitude_m)),
        speed_mps=float(data["speed_mps"]) if data.get("speed_mps") is not None else defaults.speed_mps,
        heading_mode=data.get("heading_mode", "followWayline"),
        heading_deg=float(data["heading_deg"]) if data.get("heading_deg") is not None else None,
        gimbal_pitch_deg=float(data.get("gimbal_pitch_deg", defaults.gimbal_pitch_deg)),
        poi=poi,
        photo=bool(data.get("photo", False)),
        risky=bool(data.get("risky", False)),
    )


def mission_from_dict(data: dict[str, Any], profile_path: str | Path | None = None) -> MissionPlan:
    settings = settings_from_dict(data.get("settings", {}))
    generator = data.get("generator")
    if generator:
        if profile_path is None and generator in {"polygon_grid", "crosshatch_grid", "corridor"}:
            raise ValueError("profile_path is required for photogrammetry generators")
        profile = load_profile(profile_path) if profile_path is not None else None
        if generator == "manual":
            points = [point_from_dict(p) for p in data["points"]]
            return manual_waypoint_path(points, settings)
        if generator == "polygon_grid":
            return polygon_grid_mapping(
                [point_from_dict(p) for p in data["polygon"]],
                settings,
                profile,  # type: ignore[arg-type]
                angle_deg=float(data.get("angle_deg", 0.0)),
                margin_m=float(data.get("margin_m", 0.0)),
            )
        if generator in {"crosshatch_grid", "oblique_scan"}:
            mission = crosshatch_grid_mapping(
                [point_from_dict(p) for p in data["polygon"]],
                settings,
                profile,  # type: ignore[arg-type]
                angle_deg=float(data.get("angle_deg", 0.0)),
                margin_m=float(data.get("margin_m", 0.0)),
            )
            if generator == "oblique_scan":
                mission.source = "oblique_scan"
                for waypoint in mission.waypoints:
                    waypoint.gimbal_pitch_deg = settings.gimbal_pitch_deg
            return mission
        if generator == "poi_orbit":
            return poi_orbit(
                point_from_dict(data["poi"]),
                radius_m=float(data["radius_m"]),
                count=int(data.get("count", 24)),
                settings=settings,
                clockwise=bool(data.get("clockwise", True)),
            )
        if generator == "corridor":
            return corridor_mapping(
                [point_from_dict(p) for p in data["centerline"]],
                width_m=float(data["width_m"]),
                settings=settings,
                profile=profile,  # type: ignore[arg-type]
            )
        if generator == "repeatable_monitoring":
            return repeatable_monitoring_route(
                [point_from_dict(p) for p in data["points"]],
                settings=settings,
                label=data.get("label", settings.name),
            )
        raise ValueError(f"unsupported generator: {generator}")

    waypoint_payloads = list(data.get("waypoints", []))
    waypoints = [waypoint_from_dict(wp, settings) for wp in waypoint_payloads]
    if (
        settings.capture_mode == "orthomosaic"
        and settings.capture_method == "waypoint"
        and waypoints
        and not any("photo" in item for item in waypoint_payloads if isinstance(item, dict))
    ):
        for waypoint in waypoints:
            waypoint.photo = True
    stats_data = data.get("stats")
    if stats_data:
        allowed_stats = PhotogrammetryStats.__dataclass_fields__.keys()
        stats = PhotogrammetryStats(**{k: v for k, v in stats_data.items() if k in allowed_stats})
    else:
        stats = None
    return MissionPlan(
        settings=settings,
        waypoints=waypoints,
        polygon=[point_from_dict(p) for p in data.get("polygon", [])],
        poi=point_from_dict(data["poi"]) if data.get("poi") else None,
        stats=stats,
        source=data.get("source", "json"),
    )


def load_mission(path: str | Path, profile_path: str | Path | None = None) -> MissionPlan:
    return mission_from_dict(json.loads(Path(path).read_text(encoding="utf-8")), profile_path)


def write_mission(path: str | Path, mission: MissionPlan) -> None:
    Path(path).write_text(json.dumps(mission.to_json(), indent=2, sort_keys=True), encoding="utf-8")
