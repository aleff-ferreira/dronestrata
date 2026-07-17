# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import math
from dataclasses import dataclass

from .models import Point

EARTH_RADIUS_M = 6_371_008.8


@dataclass(frozen=True)
class XY:
    x: float
    y: float


def _origin(points: list[Point]) -> Point:
    if not points:
        return Point(0.0, 0.0, 0.0)
    return Point(
        lat=sum(p.lat for p in points) / len(points),
        lon=sum(p.lon for p in points) / len(points),
        alt_m=0.0,
    )


def project(point: Point, origin: Point) -> XY:
    lat0 = math.radians(origin.lat)
    x = math.radians(point.lon - origin.lon) * EARTH_RADIUS_M * math.cos(lat0)
    y = math.radians(point.lat - origin.lat) * EARTH_RADIUS_M
    return XY(x, y)


def unproject(xy: XY, origin: Point, altitude_m: float | None = None) -> Point:
    lat = origin.lat + math.degrees(xy.y / EARTH_RADIUS_M)
    lon = origin.lon + math.degrees(xy.x / (EARTH_RADIUS_M * math.cos(math.radians(origin.lat))))
    return Point(lat=lat, lon=lon, alt_m=altitude_m)


def haversine_m(a: Point, b: Point) -> float:
    lat1 = math.radians(a.lat)
    lat2 = math.radians(b.lat)
    dlat = lat2 - lat1
    dlon = math.radians(b.lon - a.lon)
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def path_distance_m(points: list[Point]) -> float:
    return sum(haversine_m(a, b) for a, b in zip(points, points[1:]))


def bearing_deg(a: Point, b: Point) -> float:
    lat1 = math.radians(a.lat)
    lat2 = math.radians(b.lat)
    dlon = math.radians(b.lon - a.lon)
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def destination_point(start: Point, bearing: float, distance_m: float, altitude_m: float | None = None) -> Point:
    brng = math.radians(bearing)
    lat1 = math.radians(start.lat)
    lon1 = math.radians(start.lon)
    angular = distance_m / EARTH_RADIUS_M
    lat2 = math.asin(
        math.sin(lat1) * math.cos(angular)
        + math.cos(lat1) * math.sin(angular) * math.cos(brng)
    )
    lon2 = lon1 + math.atan2(
        math.sin(brng) * math.sin(angular) * math.cos(lat1),
        math.cos(angular) - math.sin(lat1) * math.sin(lat2),
    )
    return Point(lat=math.degrees(lat2), lon=math.degrees(lon2), alt_m=altitude_m)


def rotate_xy(point: XY, angle_deg: float) -> XY:
    angle = math.radians(angle_deg)
    c = math.cos(angle)
    s = math.sin(angle)
    return XY(point.x * c - point.y * s, point.x * s + point.y * c)


def polygon_area_m2(points: list[Point]) -> float:
    if len(points) < 3:
        return 0.0
    origin = _origin(points)
    xy = [project(p, origin) for p in points]
    area = 0.0
    for a, b in zip(xy, xy[1:] + xy[:1]):
        area += a.x * b.y - b.x * a.y
    return abs(area) / 2.0


def _line_polygon_intersections(poly: list[XY], y: float) -> list[float]:
    xs: list[float] = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        if a.y == b.y:
            continue
        low = min(a.y, b.y)
        high = max(a.y, b.y)
        if y < low or y >= high:
            continue
        t = (y - a.y) / (b.y - a.y)
        xs.append(a.x + t * (b.x - a.x))
    xs.sort()
    return xs


def grid_path_for_polygon(
    polygon: list[Point],
    spacing_m: float,
    altitude_m: float,
    angle_deg: float = 0.0,
    margin_m: float = 0.0,
) -> list[Point]:
    if len(polygon) < 3:
        raise ValueError("polygon grid requires at least three vertices")
    if spacing_m <= 0:
        raise ValueError("spacing_m must be positive")
    origin = _origin(polygon)
    rotated = [rotate_xy(project(p, origin), -angle_deg) for p in polygon]
    min_y = min(p.y for p in rotated) - margin_m
    max_y = max(p.y for p in rotated) + margin_m
    y = min_y
    rows: list[tuple[XY, XY]] = []
    while y <= max_y + 1e-6:
        intersections = _line_polygon_intersections(rotated, y)
        for left, right in zip(intersections[0::2], intersections[1::2]):
            if right - left <= 0.5:
                continue
            rows.append((XY(left - margin_m, y), XY(right + margin_m, y)))
        y += spacing_m
    path: list[Point] = []
    for row_index, (left, right) in enumerate(rows):
        a, b = (left, right) if row_index % 2 == 0 else (right, left)
        path.append(unproject(rotate_xy(a, angle_deg), origin, altitude_m))
        path.append(unproject(rotate_xy(b, angle_deg), origin, altitude_m))
    return path


def crosshatch_path_for_polygon(
    polygon: list[Point],
    spacing_m: float,
    altitude_m: float,
    angle_deg: float = 0.0,
    margin_m: float = 0.0,
) -> list[Point]:
    first = grid_path_for_polygon(polygon, spacing_m, altitude_m, angle_deg, margin_m)
    second = grid_path_for_polygon(polygon, spacing_m, altitude_m, angle_deg + 90.0, margin_m)
    return first + second


def orbit_points(
    center: Point,
    radius_m: float,
    count: int,
    altitude_m: float,
    clockwise: bool = True,
    start_bearing_deg: float = 0.0,
) -> list[Point]:
    if radius_m <= 0:
        raise ValueError("radius_m must be positive")
    if count < 4:
        raise ValueError("orbit requires at least four points")
    step = 360.0 / count
    sign = 1.0 if clockwise else -1.0
    return [
        destination_point(center, start_bearing_deg + sign * step * i, radius_m, altitude_m)
        for i in range(count + 1)
    ]


def corridor_path(
    centerline: list[Point],
    width_m: float,
    spacing_m: float,
    altitude_m: float,
) -> list[Point]:
    if len(centerline) < 2:
        raise ValueError("corridor requires at least two centerline points")
    if width_m <= 0 or spacing_m <= 0:
        raise ValueError("width_m and spacing_m must be positive")
    passes = max(1, int(math.ceil(width_m / spacing_m)))
    offsets = [(-width_m / 2.0) + i * (width_m / max(1, passes - 1)) for i in range(passes)]
    path: list[Point] = []
    base_bearing = bearing_deg(centerline[0], centerline[-1])
    for i, offset in enumerate(offsets):
        side_bearing = base_bearing + (90.0 if offset >= 0 else -90.0)
        shifted = [
            destination_point(p, side_bearing, abs(offset), altitude_m)
            for p in centerline
        ]
        path.extend(shifted if i % 2 == 0 else list(reversed(shifted)))
    return path


def max_turn_angle_deg(points: list[Point]) -> float:
    max_angle = 0.0
    for prev, cur, nxt in zip(points, points[1:], points[2:]):
        b1 = bearing_deg(prev, cur)
        b2 = bearing_deg(cur, nxt)
        delta = abs((b2 - b1 + 180.0) % 360.0 - 180.0)
        max_angle = max(max_angle, delta)
    return max_angle


def duplicate_points(points: list[Point], tolerance_m: float = 0.05) -> list[int]:
    duplicates: list[int] = []
    for i, point in enumerate(points):
        for prior in points[:i]:
            if haversine_m(point, prior) <= tolerance_m:
                duplicates.append(i)
                break
    return duplicates
