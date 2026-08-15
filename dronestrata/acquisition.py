# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evidence-driven multiscale acquisition planning and reconstruction binding.

This module plans *observations*, not just flight lines.  It searches a bounded,
deterministic family of camera networks and keeps the smallest network that
satisfies tier-specific geometric constraints.  The resulting manifest is the
contract between flight planning, scaffold-first registration, raster evidence,
and adaptive add-back.

All quality values produced here are acquisition-geometry proxies.  They never
replace reconstruction or product QA.  Only captured camera rays marked as
``measured`` count as independent observations; synthetic/reprojected imagery
may be listed as a proposal source but cannot increase support counts.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import sys
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ACQUISITION_REQUEST_SCHEMA = "dronestrata.acquisition-request/v1"
ACQUISITION_MANIFEST_SCHEMA = "dronestrata.acquisition-manifest/v1"
ACQUISITION_BINDING_SCHEMA = "dronestrata.acquisition-binding/v1"
ACQUISITION_SIMULATION_SCHEMA = "dronestrata.acquisition-ablation/v1"
ADAPTIVE_PLAN_SCHEMA = "dronestrata.adaptive-acquisition/v1"
OPTIMIZER_VERSION = "2026-08-14.4"
HARD_ALTITUDE_CEILING_M = 250.0
DEFAULT_MAX_MISSION_DISTANCE_M = 18_000.0
# Capture-position verification tolerances for binding captured files to the
# plan.  Consumer GNSS in EXIF is coarse, so these bound gross mis-binding
# (wrong site, wrong level), not surveying accuracy.
POSITION_TOLERANCE_M = 25.0
RELATIVE_ALTITUDE_TOLERANCE_M = 20.0

_EARTH_RADIUS_M = 6_371_008.8
_TIERS = {"survey", "reconnaissance", "qualified_fallback"}
_TIER_ALIASES = {"qualified_fill": "qualified_fallback", "fallback": "qualified_fallback"}
_INDEPENDENT_GEOMETRY_SOURCES = {"measured"}


class AcquisitionManifestError(ValueError):
    """The acquisition contract is incomplete, inconsistent, or tampered with."""


@dataclass(frozen=True)
class _XY:
    x: float
    y: float


@dataclass(frozen=True)
class _Camera:
    name: str
    image_width_px: int
    image_height_px: int
    sensor_width_mm: float
    sensor_height_mm: float
    focal_length_mm: float
    provenance: str

    @property
    def horizontal_fov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.sensor_width_mm / (2.0 * self.focal_length_mm)))

    @property
    def vertical_fov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.sensor_height_mm / (2.0 * self.focal_length_mm)))

    def gsd_cm_px(self, altitude_m: float, tilt_from_nadir_deg: float = 0.0) -> float:
        nadir = altitude_m * self.sensor_width_mm * 100.0 / (self.focal_length_mm * self.image_width_px)
        cosine = max(0.25, math.cos(math.radians(abs(tilt_from_nadir_deg))))
        # Central-ray ground sampling.  The along-look direction grows faster
        # than cross-look sampling; the squared term is the conservative axis.
        return nadir / (cosine * cosine)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_time(value: Any) -> str:
    """Return a timezone-normalized timestamp, allowing reproducible fixtures."""

    if value in (None, ""):
        return _utc_now()
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("created_at must be an ISO-8601 timestamp with a timezone") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("created_at must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()


def _canonical_value(value: Any) -> Any:
    """Normalize a JSON document so its digest survives any JSON encoder.

    Contracts travel through browsers: ``JSON.stringify`` writes integral
    doubles without a fraction (``120`` for Python's ``120.0``) and Python
    reads them back as ``int``, so a digest over the raw Python types would
    reject a manifest that nothing changed.  Integral finite floats therefore
    digest as integers; non-finite numbers and non-string keys have no
    encoder-independent form and are refused.
    """

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical JSON cannot encode non-finite numbers")
        return int(value) if value.is_integer() else value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("canonical JSON requires string object keys")
        return {key: _canonical_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _digest_payload(value: Mapping[str, Any], *, omit: Iterable[str] = ()) -> str:
    clean = {key: item for key, item in value.items() if key not in set(omit)}
    return hashlib.sha256(_canonical_json(clean)).hexdigest()


def acquisition_document_digest(value: Mapping[str, Any], *, omit: Iterable[str] = ("integrity",)) -> str:
    """SHA-256 of an acquisition document's canonical content, minus ``omit`` keys.

    Every consumer that re-checks a manifest, binding, or report integrity
    record must use this exact canonical form.
    """

    return _digest_payload(value, omit=omit)


def _finite_number(value: Any, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum:g}")
    return number


def _camera_from(value: Mapping[str, Any] | None) -> _Camera:
    source = dict(value or {})
    defaults = {
        "name": "Mini-class planning estimate",
        "image_width_px": 8064,
        "image_height_px": 6048,
        "sensor_width_mm": 13.2,
        "sensor_height_mm": 8.8,
        "focal_length_mm": 8.8,
        "provenance": "Dronestrata planning fallback; replace with a calibrated camera profile.",
    }
    merged = {**defaults, **source}
    width = int(_finite_number(merged["image_width_px"], "camera.image_width_px", minimum=16))
    height = int(_finite_number(merged["image_height_px"], "camera.image_height_px", minimum=16))
    return _Camera(
        name=str(merged["name"]),
        image_width_px=width,
        image_height_px=height,
        sensor_width_mm=_finite_number(merged["sensor_width_mm"], "camera.sensor_width_mm", minimum=0.1),
        sensor_height_mm=_finite_number(merged["sensor_height_mm"], "camera.sensor_height_mm", minimum=0.1),
        focal_length_mm=_finite_number(merged["focal_length_mm"], "camera.focal_length_mm", minimum=0.1),
        provenance=str(merged["provenance"]),
    )


def _parse_polygon(payload: Mapping[str, Any]) -> list[dict[str, float]]:
    raw: Any = payload.get("polygon")
    aoi = payload.get("aoi")
    if not raw and isinstance(aoi, Mapping) and str(aoi.get("type")) == "Polygon":
        coordinates = aoi.get("coordinates")
        if isinstance(coordinates, Sequence) and coordinates:
            raw = [
                {"lon": pair[0], "lat": pair[1]}
                for pair in coordinates[0]
                if isinstance(pair, Sequence) and len(pair) >= 2
            ]
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError("polygon must contain at least three latitude/longitude vertices")
    points: list[dict[str, float]] = []
    for index, item in enumerate(raw):
        if isinstance(item, Mapping):
            lat, lon = item.get("lat"), item.get("lon")
        elif isinstance(item, Sequence) and len(item) >= 2:
            lon, lat = item[0], item[1]
        else:
            raise ValueError(f"polygon vertex {index} is not a coordinate")
        point = {
            "lat": _finite_number(lat, f"polygon[{index}].lat", minimum=-90, maximum=90),
            "lon": _finite_number(lon, f"polygon[{index}].lon", minimum=-180, maximum=180),
        }
        if not points or point != points[-1]:
            points.append(point)
    if len(points) > 3 and points[0] == points[-1]:
        points.pop()
    if len(points) < 3:
        raise ValueError("polygon must contain at least three distinct vertices")
    return points


def _origin(points: Sequence[Mapping[str, float]]) -> dict[str, float]:
    return {
        "lat": sum(float(point["lat"]) for point in points) / len(points),
        "lon": sum(float(point["lon"]) for point in points) / len(points),
    }


def _project(point: Mapping[str, float], origin: Mapping[str, float]) -> _XY:
    lat0 = math.radians(float(origin["lat"]))
    return _XY(
        math.radians(float(point["lon"]) - float(origin["lon"])) * _EARTH_RADIUS_M * math.cos(lat0),
        math.radians(float(point["lat"]) - float(origin["lat"])) * _EARTH_RADIUS_M,
    )


def _unproject(point: _XY, origin: Mapping[str, float], altitude_m: float | None = None) -> dict[str, float]:
    cos_lat = max(1e-9, math.cos(math.radians(float(origin["lat"]))))
    result = {
        "lat": float(origin["lat"]) + math.degrees(point.y / _EARTH_RADIUS_M),
        "lon": float(origin["lon"]) + math.degrees(point.x / (_EARTH_RADIUS_M * cos_lat)),
    }
    if altitude_m is not None:
        result["alt_m"] = float(altitude_m)
    return result


def _polygon_area(poly: Sequence[_XY]) -> float:
    return abs(sum(a.x * b.y - b.x * a.y for a, b in zip(poly, (*poly[1:], poly[0])))) / 2.0


def _point_in_polygon(point: _XY, polygon: Sequence[_XY]) -> bool:
    inside = False
    previous = polygon[-1]
    for current in polygon:
        if ((current.y > point.y) != (previous.y > point.y)):
            x_cross = (previous.x - current.x) * (point.y - current.y) / (previous.y - current.y) + current.x
            if point.x <= x_cross + 1e-9:
                inside = not inside
        previous = current
    return inside


def _distance_to_segment(point: _XY, a: _XY, b: _XY) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(point.x - a.x, point.y - a.y)
    t = max(0.0, min(1.0, ((point.x - a.x) * dx + (point.y - a.y) * dy) / denom))
    return math.hypot(point.x - (a.x + t * dx), point.y - (a.y + t * dy))


def _distance_to_boundary(point: _XY, polygon: Sequence[_XY]) -> float:
    return min(_distance_to_segment(point, a, b) for a, b in zip(polygon, (*polygon[1:], polygon[0])))


def _basis(heading_deg: float) -> tuple[_XY, _XY]:
    angle = math.radians(heading_deg)
    # Heading is clockwise from north.  Along and right/cross axes are unit vectors.
    return _XY(math.sin(angle), math.cos(angle)), _XY(math.cos(angle), -math.sin(angle))


def _coordinates(point: _XY, heading_deg: float) -> tuple[float, float]:
    along, cross = _basis(heading_deg)
    return point.x * along.x + point.y * along.y, point.x * cross.x + point.y * cross.y


def _world(along_value: float, cross_value: float, heading_deg: float) -> _XY:
    along, cross = _basis(heading_deg)
    return _XY(
        along_value * along.x + cross_value * cross.x,
        along_value * along.y + cross_value * cross.y,
    )


def _primary_heading(polygon: Sequence[_XY]) -> float:
    mean_x = sum(point.x for point in polygon) / len(polygon)
    mean_y = sum(point.y for point in polygon) / len(polygon)
    xx = sum((point.x - mean_x) ** 2 for point in polygon)
    yy = sum((point.y - mean_y) ** 2 for point in polygon)
    xy = sum((point.x - mean_x) * (point.y - mean_y) for point in polygon)
    if abs(xy) < 1e-12 and abs(xx - yy) < 1e-12:
        return 0.0
    east_axis = 0.5 * math.atan2(2.0 * xy, xx - yy)
    # Convert mathematical angle from east to heading clockwise from north.
    return (90.0 - math.degrees(east_axis)) % 180.0


def _sample_cells(polygon: Sequence[_XY], *, requested: int = 625) -> tuple[list[dict[str, Any]], float]:
    min_x, max_x = min(p.x for p in polygon), max(p.x for p in polygon)
    min_y, max_y = min(p.y for p in polygon), max(p.y for p in polygon)
    width, height = max_x - min_x, max_y - min_y
    if width <= 0 or height <= 0 or _polygon_area(polygon) <= 1.0:
        raise ValueError("AOI polygon must enclose more than one square metre")
    aspect = max(0.1, min(10.0, width / height))
    cols = max(6, int(round(math.sqrt(requested * aspect))))
    rows = max(6, int(round(requested / cols)))
    dx, dy = width / cols, height / rows
    cells: list[dict[str, Any]] = []
    boundary_distance = 1.75 * math.hypot(dx, dy)
    for row in range(rows):
        for col in range(cols):
            point = _XY(min_x + (col + 0.5) * dx, min_y + (row + 0.5) * dy)
            if _point_in_polygon(point, polygon):
                cells.append({
                    "id": len(cells),
                    "point": point,
                    "boundary": _distance_to_boundary(point, polygon) <= boundary_distance,
                })
    if not cells:
        centroid = _XY(
            sum(point.x for point in polygon) / len(polygon),
            sum(point.y for point in polygon) / len(polygon),
        )
        cells = [{"id": 0, "point": centroid, "boundary": True}]
    return cells, max(dx, dy)


def _ray_ground_intersection(
    camera: _Camera,
    *,
    altitude_m: float,
    heading_deg: float,
    tilt_from_nadir_deg: float,
    nx: float,
    ny: float,
) -> _XY:
    tilt = math.radians(tilt_from_nadir_deg)
    along, right = _basis(heading_deg)
    down = (math.sin(tilt) * along.x, math.sin(tilt) * along.y, -math.cos(tilt))
    vertical = (math.cos(tilt) * along.x, math.cos(tilt) * along.y, math.sin(tilt))
    tx = math.tan(math.radians(camera.horizontal_fov_deg) / 2.0)
    ty = math.tan(math.radians(camera.vertical_fov_deg) / 2.0)
    ray = (
        down[0] + nx * tx * right.x + ny * ty * vertical[0],
        down[1] + nx * tx * right.y + ny * ty * vertical[1],
        down[2] + ny * ty * vertical[2],
    )
    if ray[2] >= -1e-4:
        raise ValueError("oblique field of view intersects the horizon")
    scale = altitude_m / -ray[2]
    return _XY(ray[0] * scale, ray[1] * scale)


def _footprint_relative(
    camera: _Camera,
    *,
    altitude_m: float,
    heading_deg: float,
    gimbal_pitch_deg: float,
) -> list[_XY]:
    tilt = 90.0 + float(gimbal_pitch_deg)
    if not 0.0 <= tilt <= 45.0:
        raise ValueError("generated gimbal pitch must remain between -90 and -45 degrees")
    # Ordered around the image boundary; this remains a convex ground quad.
    return [
        _ray_ground_intersection(
            camera,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            tilt_from_nadir_deg=tilt,
            nx=nx,
            ny=ny,
        )
        for nx, ny in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    ]


def _translated_footprint(relative: Sequence[_XY], position: _XY) -> list[_XY]:
    return [_XY(position.x + point.x, position.y + point.y) for point in relative]


def _axis_positions(
    target_low: float,
    target_high: float,
    relative_low: float,
    relative_high: float,
    spacing: float,
    phase: float,
) -> list[float]:
    first = target_low - relative_low
    last = target_high - relative_high
    if first >= last:
        target_mid = 0.5 * (target_low + target_high)
        relative_mid = 0.5 * (relative_low + relative_high)
        return [target_mid - relative_mid]
    start = first - (phase % 1.0) * spacing
    values: list[float] = []
    current = start
    while True:
        values.append(current)
        if current + relative_high >= target_high - 1e-6:
            break
        # Clamp the final position to the last useful line: once the far edge
        # reaches the target span, one more spaced line past ``last`` would add
        # no target coverage and only overshoot the guard band.
        current = min(current + spacing, last)
    return values


def _level_images(
    *,
    camera: _Camera,
    polygon: Sequence[_XY],
    cells: Sequence[Mapping[str, Any]],
    level_id: str,
    level_index: int,
    altitude_m: float,
    heading_deg: float,
    forward_overlap: float,
    side_overlap: float,
    guard_band_m: float,
    phase: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    relative = _footprint_relative(
        camera,
        altitude_m=altitude_m,
        heading_deg=heading_deg,
        gimbal_pitch_deg=-90.0,
    )
    footprint_along = [_coordinates(point, heading_deg)[0] for point in relative]
    footprint_cross = [_coordinates(point, heading_deg)[1] for point in relative]
    along_low, along_high = min(footprint_along), max(footprint_along)
    cross_low, cross_high = min(footprint_cross), max(footprint_cross)
    footprint_length = along_high - along_low
    footprint_width = cross_high - cross_low
    trigger_spacing = max(0.75, footprint_length * (1.0 - forward_overlap))
    line_spacing = max(0.75, footprint_width * (1.0 - side_overlap))
    polygon_coordinates = [_coordinates(point, heading_deg) for point in polygon]
    target_along_low = min(item[0] for item in polygon_coordinates) - guard_band_m
    target_along_high = max(item[0] for item in polygon_coordinates) + guard_band_m
    target_cross_low = min(item[1] for item in polygon_coordinates) - guard_band_m
    target_cross_high = max(item[1] for item in polygon_coordinates) + guard_band_m
    along_values = _axis_positions(
        target_along_low,
        target_along_high,
        along_low,
        along_high,
        trigger_spacing,
        phase,
    )
    cross_values = _axis_positions(
        target_cross_low,
        target_cross_high,
        cross_low,
        cross_high,
        line_spacing,
        0.5 * phase,
    )
    images: list[dict[str, Any]] = []
    for row, cross_value in enumerate(cross_values):
        row_along = along_values if row % 2 == 0 else list(reversed(along_values))
        for along_value in row_along:
            position = _world(along_value, cross_value, heading_deg)
            footprint = _translated_footprint(relative, position)
            covered_cells = [
                int(cell["id"])
                for cell in cells
                if _point_in_polygon(cell["point"], footprint)
            ]
            if not covered_cells:
                continue
            images.append({
                "image_id": "",
                "level_id": level_id,
                "level_index": level_index,
                "view_role": "mapping_nadir",
                "geometry_source": "measured",
                "counts_as_independent_observation": True,
                "x_m": position.x,
                "y_m": position.y,
                "altitude_m": altitude_m,
                "heading_deg": heading_deg % 360.0,
                "gimbal_pitch_deg": -90.0,
                "effective_gsd_cm_px": camera.gsd_cm_px(altitude_m),
                "footprint": footprint,
                "covered_cells": covered_cells,
                "parent_image_ids": [],
            })
    return images, {
        "footprint_width_m": footprint_width,
        "footprint_height_m": footprint_length,
        "forward_overlap": forward_overlap,
        "side_overlap": side_overlap,
        "trigger_spacing_m": trigger_spacing,
        "line_spacing_m": line_spacing,
        "heading_deg": heading_deg % 180.0,
        "guard_band_m": guard_band_m,
        "phase_fraction": phase,
    }


def _oblique_ties(
    *,
    camera: _Camera,
    polygon: Sequence[_XY],
    cells: Sequence[Mapping[str, Any]],
    level_id: str,
    level_index: int,
    altitude_m: float,
    count: int,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    centroid = _XY(
        sum(point.x for point in polygon) / len(polygon),
        sum(point.y for point in polygon) / len(polygon),
    )
    radius = max(math.hypot(point.x - centroid.x, point.y - centroid.y) for point in polygon)
    tilt = 25.0
    optical_shift = altitude_m * math.tan(math.radians(tilt))
    images: list[dict[str, Any]] = []
    for index in range(count):
        angle = 2.0 * math.pi * index / count
        outward = _XY(math.cos(angle), math.sin(angle))
        target_radius = min(radius, max(5.0, 0.8 * radius))
        target = _XY(centroid.x + target_radius * outward.x, centroid.y + target_radius * outward.y)
        position = _XY(target.x + optical_shift * outward.x, target.y + optical_shift * outward.y)
        # Bearing from camera toward the AOI centre.
        heading = math.degrees(math.atan2(centroid.x - position.x, centroid.y - position.y)) % 360.0
        relative = _footprint_relative(
            camera,
            altitude_m=altitude_m,
            heading_deg=heading,
            gimbal_pitch_deg=-65.0,
        )
        footprint = _translated_footprint(relative, position)
        covered_cells = [
            int(cell["id"])
            for cell in cells
            if _point_in_polygon(cell["point"], footprint)
        ]
        if not covered_cells:
            continue
        images.append({
            "image_id": "",
            "level_id": level_id,
            "level_index": level_index,
            "view_role": "boundary_oblique_tie",
            "geometry_source": "measured",
            "counts_as_independent_observation": True,
            "x_m": position.x,
            "y_m": position.y,
            "altitude_m": altitude_m,
            "heading_deg": heading,
            "gimbal_pitch_deg": -65.0,
            "effective_gsd_cm_px": camera.gsd_cm_px(altitude_m, tilt),
            "footprint": footprint,
            "covered_cells": covered_cells,
            "parent_image_ids": [],
        })
    return images


def _angle_deg(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na <= 0 or nb <= 0:
        return 0.0
    cosine = max(-1.0, min(1.0, dot / (na * nb)))
    return math.degrees(math.acos(cosine))


def _components(nodes: Sequence[str], edges: Sequence[tuple[str, str]]) -> list[list[str]]:
    adjacency: dict[str, set[str]] = {node: set() for node in nodes}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    unseen = set(nodes)
    result: list[list[str]] = []
    while unseen:
        start = min(unseen)
        queue: deque[str] = deque([start])
        unseen.remove(start)
        component: list[str] = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in sorted(adjacency[current]):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    queue.append(neighbor)
        result.append(sorted(component))
    result.sort(key=lambda item: (-len(item), item[0] if item else ""))
    return result


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> bool:
        a, b = self.find(left), self.find(right)
        if a == b:
            return False
        self.parent[max(a, b)] = min(a, b)
        return True


def _bounded_pairs(
    image_by_id: Mapping[str, Mapping[str, Any]],
    shared: Mapping[tuple[str, str], int],
    *,
    degree_cap: int,
) -> list[dict[str, Any]]:
    ranked = sorted(
        shared.items(),
        key=lambda item: (
            -item[1],
            abs(int(image_by_id[item[0][0]]["level_index"]) - int(image_by_id[item[0][1]]["level_index"])),
            item[0],
        ),
    )
    selected: dict[tuple[str, str], int] = {}
    union = _UnionFind(image_by_id)
    for (left, right), count in ranked:
        if union.union(left, right):
            selected[(left, right)] = count
    degree: dict[str, int] = defaultdict(int)
    for left, right in selected:
        degree[left] += 1
        degree[right] += 1
    for (left, right), count in ranked:
        if (left, right) in selected:
            continue
        if degree[left] >= degree_cap and degree[right] >= degree_cap:
            continue
        selected[(left, right)] = count
        degree[left] += 1
        degree[right] += 1
    pairs: list[dict[str, Any]] = []
    for (left, right), count in sorted(selected.items()):
        left_level = int(image_by_id[left]["level_index"])
        right_level = int(image_by_id[right]["level_index"])
        pairs.append({
            "image_a": left,
            "image_b": right,
            "shared_simulation_cells": count,
            "pair_role": "parent_child" if left_level != right_level else "same_level",
            "proposal_source": "measured_footprint_intersection",
            "counts_as_independent_observation": False,
        })
    return pairs


def _robust_connectivity_proxy(
    nodes: Sequence[str],
    pairs: Sequence[Mapping[str, Any]],
    *,
    matchability: float,
    trials: int = 32,
) -> float:
    if len(nodes) <= 1:
        return 1.0
    rng = random.Random(17_031)
    fractions: list[float] = []
    for _ in range(trials):
        retained: list[tuple[str, str]] = []
        for pair in pairs:
            support = int(pair.get("shared_simulation_cells") or 0)
            support_bonus = min(0.22, 0.025 * support)
            cross_penalty = 0.08 if pair.get("pair_role") == "parent_child" else 0.0
            probability = max(0.08, min(0.995, 0.38 + 0.55 * matchability + support_bonus - cross_penalty))
            if rng.random() <= probability:
                retained.append((str(pair["image_a"]), str(pair["image_b"])))
        components = _components(nodes, retained)
        fractions.append(len(components[0]) / len(nodes) if components else 0.0)
    return sum(fractions) / len(fractions)


def _simulate(
    *,
    images: list[dict[str, Any]],
    cells: Sequence[Mapping[str, Any]],
    fine_level_id: str,
    target_gsd_cm_px: float,
    geometry_gsd_factor: float,
    matchability: float,
) -> dict[str, Any]:
    image_by_id = {str(image["image_id"]): image for image in images}
    observations: dict[int, list[str]] = defaultdict(list)
    image_coverage: dict[str, int] = defaultdict(int)
    for image in images:
        if (
            str(image.get("geometry_source")) not in _INDEPENDENT_GEOMETRY_SOURCES
            or image.get("counts_as_independent_observation") is not True
        ):
            continue
        for cell_id in image["covered_cells"]:
            observations[int(cell_id)].append(str(image["image_id"]))
            image_coverage[str(image["image_id"])] += 1

    shared: dict[tuple[str, str], int] = defaultdict(int)
    cell_records: list[dict[str, Any]] = []
    level_ids = sorted({str(image["level_id"]) for image in images})
    for cell in cells:
        cell_id = int(cell["id"])
        observer_ids = sorted(set(observations.get(cell_id, [])))
        for left, right in itertools.combinations(observer_ids, 2):
            a, b = image_by_id[left], image_by_id[right]
            scale_ratio = max(float(a["effective_gsd_cm_px"]), float(b["effective_gsd_cm_px"])) / max(
                1e-9, min(float(a["effective_gsd_cm_px"]), float(b["effective_gsd_cm_px"]))
            )
            allowed_scale_ratio = 1.65 + 1.35 * matchability
            if scale_ratio <= allowed_scale_ratio + 1e-9:
                shared[(left, right)] += 1
        rays: list[tuple[float, float, float]] = []
        gsds: list[float] = []
        by_level: dict[str, int] = defaultdict(int)
        point = cell["point"]
        for image_id in observer_ids:
            image = image_by_id[image_id]
            rays.append((
                float(image["x_m"]) - point.x,
                float(image["y_m"]) - point.y,
                float(image["altitude_m"]),
            ))
            gsds.append(float(image["effective_gsd_cm_px"]))
            by_level[str(image["level_id"])] += 1
        maximum_angle = max(
            (_angle_deg(left, right) for left, right in itertools.combinations(rays, 2)),
            default=0.0,
        )
        sorted_gsds = sorted(gsds)
        effective_geometry_gsd = sorted_gsds[1] if len(sorted_gsds) >= 2 else None
        uncertainty = (
            effective_geometry_gsd / max(0.05, math.sin(math.radians(maximum_angle)))
            if effective_geometry_gsd is not None else None
        )
        cross_scale = sum(1 for count in by_level.values() if count > 0) >= 2
        fine_view_count = by_level.get(fine_level_id, 0)
        cell_records.append({
            "cell_id": cell_id,
            "boundary": bool(cell["boundary"]),
            "view_count": len(observer_ids),
            "view_count_by_level": dict(sorted(by_level.items())),
            "fine_view_count": fine_view_count,
            "maximum_triangulation_angle_deg": maximum_angle,
            "effective_texture_gsd_cm_px": sorted_gsds[0] if sorted_gsds else None,
            "effective_geometry_gsd_cm_px": effective_geometry_gsd,
            "surface_uncertainty_proxy_cm": uncertainty,
            "cross_scale_support": cross_scale,
            # Near-fine semantics: one finest ray plus a coarser ray inside the
            # geometry GSD factor.  A coarse parent makes the fine image
            # locatable but cannot replace a second detailed viewpoint, so the
            # strict finest-level two-view flag is recorded separately.
            "fine_geometry_authoritative": bool(
                fine_view_count >= 1
                and effective_geometry_gsd is not None
                and effective_geometry_gsd <= geometry_gsd_factor * target_gsd_cm_px + 1e-9
            ),
            "finest_level_two_view_support": fine_view_count >= 2,
        })

    pairs = _bounded_pairs(image_by_id, shared, degree_cap=max(6, int(round(7 + 6 * (1.0 - matchability)))))
    edge_tuples = [(str(pair["image_a"]), str(pair["image_b"])) for pair in pairs]
    components = _components(sorted(image_by_id), edge_tuples)
    node_count = len(image_by_id)
    largest = len(components[0]) if components else 0
    boundary_records = [record for record in cell_records if record["boundary"]]

    def fraction(predicate: Any, records: Sequence[Mapping[str, Any]] = cell_records) -> float:
        return sum(1 for record in records if predicate(record)) / max(1, len(records))

    angles = sorted(float(record["maximum_triangulation_angle_deg"]) for record in cell_records)
    uncertainties = sorted(
        float(record["surface_uncertainty_proxy_cm"])
        for record in cell_records
        if record["surface_uncertainty_proxy_cm"] is not None
    )
    return {
        "cell_records": cell_records,
        "pairs": pairs,
        "graph": {
            "node_count": node_count,
            "edge_count": len(pairs),
            "component_count": len(components),
            "connected": len(components) == 1 and node_count > 0,
            "largest_component_fraction": largest / max(1, node_count),
            "components": components[:8],
            "edge_dropout_largest_component_fraction_mean": _robust_connectivity_proxy(
                sorted(image_by_id), pairs, matchability=matchability
            ),
        },
        "coverage": {
            "sample_cell_count": len(cell_records),
            "any_measured_view_fraction": fraction(lambda record: int(record["view_count"]) >= 1),
            "two_view_fraction": fraction(lambda record: int(record["view_count"]) >= 2),
            "three_view_fraction": fraction(lambda record: int(record["view_count"]) >= 3),
            "fine_view_fraction": fraction(lambda record: int(record["fine_view_count"]) >= 1),
            "fine_geometry_authoritative_fraction": fraction(lambda record: bool(record["fine_geometry_authoritative"])),
            "finest_level_two_view_fraction": fraction(lambda record: bool(record["finest_level_two_view_support"])),
            "cross_scale_fraction": fraction(lambda record: bool(record["cross_scale_support"])),
            "boundary_any_view_fraction": fraction(lambda record: int(record["view_count"]) >= 1, boundary_records),
            "boundary_two_view_fraction": fraction(lambda record: int(record["view_count"]) >= 2, boundary_records),
        },
        "geometry": {
            "median_maximum_triangulation_angle_deg": angles[len(angles) // 2] if angles else 0.0,
            "p10_maximum_triangulation_angle_deg": angles[max(0, int(0.1 * max(0, len(angles) - 1)))] if angles else 0.0,
            "median_surface_uncertainty_proxy_cm": uncertainties[len(uncertainties) // 2] if uncertainties else None,
            "p90_surface_uncertainty_proxy_cm": uncertainties[min(len(uncertainties) - 1, int(0.9 * len(uncertainties)))] if uncertainties else None,
        },
        "view_count_by_level": {
            level_id: sum(int(record["view_count_by_level"].get(level_id, 0)) for record in cell_records) / max(1, len(cell_records))
            for level_id in level_ids
        },
    }


def _tier_criteria(tier: str, *, relief_ratio: float) -> dict[str, Any]:
    if tier == "survey":
        return {
            "minimum_total_views": 3,
            "minimum_any_view_fraction": 0.995,
            "minimum_fine_view_fraction": 0.98,
            "minimum_fine_geometry_authoritative_fraction": 0.95,
            # Survey-tier geometry needs two finest-level rays per cell; a
            # coarse parent within the geometry GSD factor only localizes.
            "minimum_finest_two_view_fraction": 0.95,
            "minimum_boundary_two_view_fraction": 0.94,
            "minimum_consensus_view_fraction": 0.90,
            "minimum_triangulation_angle_deg": max(3.0, min(8.0, 3.0 + 4.0 * relief_ratio)),
            "minimum_angle_coverage_fraction": 0.90,
            "geometry_gsd_factor": 1.60,
            "minimum_dropout_component_fraction": 0.90,
        }
    if tier == "reconnaissance":
        return {
            "minimum_total_views": 2,
            "minimum_any_view_fraction": 0.97,
            "minimum_fine_view_fraction": 0.92,
            "minimum_fine_geometry_authoritative_fraction": 0.78,
            # Reconnaissance may declare one fine texture ray plus coarser
            # geometric rays; the strict finest two-view fraction is disclosed
            # but not enforced.
            "minimum_finest_two_view_fraction": 0.0,
            "minimum_boundary_two_view_fraction": 0.78,
            "minimum_consensus_view_fraction": 0.72,
            "minimum_triangulation_angle_deg": 2.0,
            "minimum_angle_coverage_fraction": 0.72,
            "geometry_gsd_factor": 2.50,
            "minimum_dropout_component_fraction": 0.75,
        }
    return {
        "minimum_total_views": 1,
        "minimum_any_view_fraction": 0.90,
        "minimum_fine_view_fraction": 0.75,
        "minimum_fine_geometry_authoritative_fraction": 0.0,
        "minimum_finest_two_view_fraction": 0.0,
        "minimum_boundary_two_view_fraction": 0.0,
        "minimum_consensus_view_fraction": 0.0,
        "minimum_triangulation_angle_deg": 0.0,
        "minimum_angle_coverage_fraction": 0.0,
        "geometry_gsd_factor": 4.0,
        "minimum_dropout_component_fraction": 0.55,
    }


def _evaluate(simulation: Mapping[str, Any], criteria: Mapping[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    coverage = simulation["coverage"]
    graph = simulation["graph"]
    records = simulation["cell_records"]
    angle_fraction = sum(
        float(record["maximum_triangulation_angle_deg"]) >= float(criteria["minimum_triangulation_angle_deg"])
        for record in records
    ) / max(1, len(records))
    minimum_views = int(criteria["minimum_total_views"])
    consensus_key = {
        1: "any_measured_view_fraction",
        2: "two_view_fraction",
        3: "three_view_fraction",
    }.get(minimum_views, "three_view_fraction")
    checks = [
        ("connected_global_view_graph", bool(graph["connected"]), True),
        ("measured_aoi_coverage", float(coverage["any_measured_view_fraction"]), float(criteria["minimum_any_view_fraction"])),
        (
            f"minimum_{minimum_views}_view_ray_diversity",
            float(coverage[consensus_key]),
            float(criteria["minimum_consensus_view_fraction"]),
        ),
        ("fine_resolution_support", float(coverage["fine_view_fraction"]), float(criteria["minimum_fine_view_fraction"])),
        (
            "fine_measured_geometry_authoritative",
            float(coverage["fine_geometry_authoritative_fraction"]),
            float(criteria["minimum_fine_geometry_authoritative_fraction"]),
        ),
        (
            "finest_level_two_view_support",
            float(coverage["finest_level_two_view_fraction"]),
            float(criteria["minimum_finest_two_view_fraction"]),
        ),
        (
            "boundary_ray_support",
            float(coverage["boundary_two_view_fraction"]),
            float(criteria["minimum_boundary_two_view_fraction"]),
        ),
        ("triangulation_angle_coverage", angle_fraction, float(criteria["minimum_angle_coverage_fraction"])),
        (
            "edge_dropout_connectivity_proxy",
            float(graph["edge_dropout_largest_component_fraction_mean"]),
            float(criteria["minimum_dropout_component_fraction"]),
        ),
    ]
    results = [
        {
            "name": name,
            "observed": observed,
            "required": required,
            "passed": observed is required if isinstance(required, bool) else float(observed) + 1e-12 >= float(required),
        }
        for name, observed, required in checks
    ]
    return all(bool(item["passed"]) for item in results), results


def _path_distance(images: Sequence[Mapping[str, Any]]) -> float:
    return sum(
        math.hypot(float(right["x_m"]) - float(left["x_m"]), float(right["y_m"]) - float(left["y_m"]))
        for left, right in zip(images, images[1:])
    )


def _assign_identifiers(images: list[dict[str, Any]], level_order: Sequence[str]) -> None:
    counters: dict[str, int] = defaultdict(int)
    order_index = {level: index for index, level in enumerate(level_order)}
    images.sort(key=lambda image: (order_index[str(image["level_id"])], 1 if image["view_role"] != "mapping_nadir" else 0))
    for sequence, image in enumerate(images, 1):
        level_id = str(image["level_id"])
        counters[level_id] += 1
        image["image_id"] = f"{level_id}-I{counters[level_id]:04d}"
        image["planned_sequence"] = sequence


def _assign_parents_and_scaffold(
    images: list[dict[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    level_order: Sequence[str],
) -> list[str]:
    image_by_id = {str(image["image_id"]): image for image in images}
    pair_by_node: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for pair in pairs:
        pair_by_node[str(pair["image_a"])].append(pair)
        pair_by_node[str(pair["image_b"])].append(pair)
    for image in images:
        index = int(image["level_index"])
        if index <= 0:
            continue
        parent_level = level_order[index - 1]
        candidates: list[tuple[int, str]] = []
        for pair in pair_by_node[str(image["image_id"])]:
            other = str(pair["image_b"] if pair["image_a"] == image["image_id"] else pair["image_a"])
            if str(image_by_id[other]["level_id"]) == parent_level:
                candidates.append((int(pair["shared_simulation_cells"]), other))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        image["parent_image_ids"] = [item[1] for item in candidates[:2]]

    scaffold = [str(image["image_id"]) for image in images if int(image["level_index"]) == 0]
    if len(scaffold) < min(4, len(images)):
        chosen = set(scaffold)
        remaining = [image for image in images if str(image["image_id"]) not in chosen]
        while remaining and len(scaffold) < min(4, len(images)):
            # Pad from the adjacent coarser (bridge) levels before finer ones:
            # overview-to-fine pairs exceed the cross-scale match gate, so a
            # level-blind farthest-point pad can yield a scaffold whose internal
            # planned-pair subgraph has no edges and cannot be mapped.
            coarsest = min(int(image["level_index"]) for image in remaining)
            pool = [image for image in remaining if int(image["level_index"]) == coarsest]
            if not scaffold:
                selected = pool[0]
            else:
                selected = max(
                    pool,
                    key=lambda image: min(
                        math.hypot(float(image["x_m"]) - float(image_by_id[item]["x_m"]), float(image["y_m"]) - float(image_by_id[item]["y_m"]))
                        for item in scaffold
                    ),
                )
            scaffold.append(str(selected["image_id"]))
            chosen.add(str(selected["image_id"]))
            remaining = [image for image in remaining if str(image["image_id"]) not in chosen]
    return scaffold


def _finalize_candidate(
    *,
    images: list[dict[str, Any]],
    levels: list[dict[str, Any]],
    level_ids: Sequence[str],
    cells: Sequence[Mapping[str, Any]],
    target_gsd_cm_px: float,
    criteria: Mapping[str, Any],
    matchability: float,
    design: Mapping[str, Any],
) -> dict[str, Any]:
    """Simulate, evaluate, and record one candidate network of any family."""

    _assign_identifiers(images, level_ids)
    for level in levels:
        level_images = [image for image in images if str(image["level_id"]) == str(level["level_id"])]
        ties = sum(1 for image in level_images if str(image["view_role"]) != "mapping_nadir")
        level["planned_image_count"] = len(level_images)
        if ties or "planned_oblique_tie_count" in level:
            level["planned_oblique_tie_count"] = ties
    simulation = _simulate(
        images=images,
        cells=cells,
        fine_level_id=str(level_ids[-1]),
        target_gsd_cm_px=target_gsd_cm_px,
        geometry_gsd_factor=float(criteria["geometry_gsd_factor"]),
        matchability=matchability,
    )
    feasible, checks = _evaluate(simulation, criteria)
    scaffold = _assign_parents_and_scaffold(images, simulation["pairs"], level_ids)
    child_images = [image for image in images if int(image["level_index"]) > 0]
    parent_link_fraction = (
        sum(bool(image.get("parent_image_ids")) for image in child_images) / len(child_images)
        if child_images else 1.0
    )
    parent_check = {
        "name": "parent_child_localization_links",
        "observed": parent_link_fraction,
        "required": 1.0,
        "passed": parent_link_fraction >= 1.0 - 1e-12,
    }
    checks.append(parent_check)
    scaffold_set = set(scaffold)
    scaffold_edges = [
        (str(pair["image_a"]), str(pair["image_b"]))
        for pair in simulation["pairs"]
        if str(pair["image_a"]) in scaffold_set and str(pair["image_b"]) in scaffold_set
    ]
    scaffold_connected = (
        len(scaffold) <= 1 or len(_components(sorted(scaffold_set), scaffold_edges)) == 1
    )
    scaffold_check = {
        "name": "scaffold_internal_pair_connectivity",
        "observed": bool(scaffold_connected),
        "required": True,
        "passed": bool(scaffold_connected),
    }
    checks.append(scaffold_check)
    feasible = feasible and bool(parent_check["passed"]) and bool(scaffold_check["passed"])
    return {
        "feasible": feasible,
        "checks": checks,
        "levels": levels,
        "images": images,
        "simulation": simulation,
        "scaffold_image_ids": scaffold,
        "distance_m": _path_distance(images),
        "design": dict(design),
    }


def _candidate_network(
    *,
    camera: _Camera,
    polygon: Sequence[_XY],
    cells: Sequence[Mapping[str, Any]],
    altitudes_descending: Sequence[float],
    heading_deg: float,
    forward_overlap: float,
    side_overlap: float,
    guard_band_m: float,
    phase: float,
    oblique_count: int,
    target_gsd_cm_px: float,
    criteria: Mapping[str, Any],
    matchability: float,
) -> dict[str, Any]:
    level_ids = [f"L{index:02d}" for index in range(len(altitudes_descending))]
    images: list[dict[str, Any]] = []
    levels: list[dict[str, Any]] = []
    for index, (level_id, altitude) in enumerate(zip(level_ids, altitudes_descending)):
        is_detail = index == len(level_ids) - 1
        level_forward = forward_overlap if is_detail else max(0.30, forward_overlap - 0.12)
        level_side = side_overlap if is_detail else max(0.25, side_overlap - 0.12)
        level_heading = (heading_deg + (90.0 if index % 2 else 0.0)) % 180.0
        level_images, geometry = _level_images(
            camera=camera,
            polygon=polygon,
            cells=cells,
            level_id=level_id,
            level_index=index,
            altitude_m=altitude,
            heading_deg=level_heading,
            forward_overlap=level_forward,
            side_overlap=level_side,
            guard_band_m=guard_band_m,
            # A single-scale control still needs a real lattice-offset
            # alternative.  In multiscale designs the overview remains the
            # zero-phase scaffold and alternating child levels carry offsets.
            phase=phase if len(level_ids) == 1 or index % 2 else 0.0,
        )
        images.extend(level_images)
        levels.append({
            "level_id": level_id,
            "level_index": index,
            "role": "detail" if is_detail else ("overview" if index == 0 else "bridge"),
            "altitude_m": altitude,
            "nominal_gsd_cm_px": camera.gsd_cm_px(altitude),
            "gimbal_pitch_deg": -90.0,
            "planned_image_count": len(level_images),
            **geometry,
        })
    if oblique_count:
        ties = _oblique_ties(
            camera=camera,
            polygon=polygon,
            cells=cells,
            level_id=level_ids[-1],
            level_index=len(level_ids) - 1,
            altitude_m=float(altitudes_descending[-1]),
            count=oblique_count,
        )
        images.extend(ties)
        levels[-1]["planned_oblique_tie_count"] = len(ties)
        levels[-1]["planned_image_count"] += len(ties)
    return _finalize_candidate(
        images=images,
        levels=levels,
        level_ids=level_ids,
        cells=cells,
        target_gsd_cm_px=target_gsd_cm_px,
        criteria=criteria,
        matchability=matchability,
        design={
            "family": "lattice",
            "level_count": len(levels),
            "altitudes_m": list(altitudes_descending),
            "base_heading_deg": heading_deg % 180.0,
            "detail_forward_overlap": forward_overlap,
            "detail_side_overlap": side_overlap,
            "phase_fraction": phase,
            "oblique_tie_count": oblique_count,
            "guard_band_m": guard_band_m,
        },
    )


def _greedy_add_back_images(
    *,
    base_images: Sequence[Mapping[str, Any]],
    pool_images: Sequence[Mapping[str, Any]],
    level_ids: Sequence[str],
    cells: Sequence[Mapping[str, Any]],
    target_gsd_cm_px: float,
    criteria: Mapping[str, Any],
    matchability: float,
) -> tuple[list[dict[str, Any]], int]:
    """Greedily add pool observations covering the most deficient cells.

    Deterministic: the pool order and the coverage/sequence tie-break fully
    define the result.  Stops when every check passes, the pool is exhausted,
    no pool image covers a deficient cell, or the addition bound is reached.
    """

    images = [deepcopy(image) for image in base_images]
    pool = [deepcopy(image) for image in pool_images]
    existing_positions = {
        (round(float(image["x_m"]), 3), round(float(image["y_m"]), 3), round(float(image["altitude_m"]), 3))
        for image in images
    }
    pool = [
        image for image in pool
        if (round(float(image["x_m"]), 3), round(float(image["y_m"]), 3), round(float(image["altitude_m"]), 3)) not in existing_positions
    ]
    additions = 0
    while pool and additions < max(4, len(pool_images)):
        _assign_identifiers(images, level_ids)
        current = _simulate(
            images=images,
            cells=cells,
            fine_level_id=str(level_ids[-1]),
            target_gsd_cm_px=target_gsd_cm_px,
            geometry_gsd_factor=float(criteria["geometry_gsd_factor"]),
            matchability=matchability,
        )
        passed, _ = _evaluate(current, criteria)
        if passed:
            break
        requires_finest_two_view = float(criteria["minimum_finest_two_view_fraction"]) > 0.0
        deficient = {
            int(record["cell_id"])
            for record in current["cell_records"]
            if int(record["view_count"]) < int(criteria["minimum_total_views"])
            or not bool(record["fine_geometry_authoritative"])
            or (requires_finest_two_view and not bool(record["finest_level_two_view_support"]))
            or (bool(record["boundary"]) and int(record["view_count"]) < 2)
        }
        selected = max(pool, key=lambda image: (len(deficient.intersection(image["covered_cells"])), -int(image.get("planned_sequence") or 0)))
        if not deficient.intersection(selected["covered_cells"]):
            break
        images.append(selected)
        pool.remove(selected)
        additions += 1
    _assign_identifiers(images, level_ids)
    return images, additions


def _greedy_information_gain_candidate(
    *,
    camera: _Camera,
    polygon: Sequence[_XY],
    cells: Sequence[Mapping[str, Any]],
    altitude_m: float,
    heading_deg: float,
    guard_band_m: float,
    target_gsd_cm_px: float,
    criteria: Mapping[str, Any],
    matchability: float,
    seed_forward: float = 0.48,
    seed_side: float = 0.38,
    pool_forward: float = 0.85,
    pool_side: float = 0.80,
) -> dict[str, Any]:
    """Build a single-scale candidate by greedy information-gain add-back.

    Seeded deterministically from the request: a sparse fine-altitude lattice
    is grown from a dense same-lattice pool until every check passes.
    """

    def lattice(forward: float, side: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        images, geometry = _level_images(
            camera=camera,
            polygon=polygon,
            cells=cells,
            level_id="L00",
            level_index=0,
            altitude_m=altitude_m,
            heading_deg=heading_deg % 180.0,
            forward_overlap=forward,
            side_overlap=side,
            guard_band_m=guard_band_m,
            phase=0.0,
        )
        _assign_identifiers(images, ["L00"])
        return images, geometry

    seed_images, seed_geometry = lattice(seed_forward, seed_side)
    pool_images, _pool_geometry = lattice(pool_forward, pool_side)
    images, additions = _greedy_add_back_images(
        base_images=seed_images,
        pool_images=pool_images,
        level_ids=["L00"],
        cells=cells,
        target_gsd_cm_px=target_gsd_cm_px,
        criteria=criteria,
        matchability=matchability,
    )
    level = {
        "level_id": "L00",
        "level_index": 0,
        "role": "detail",
        "altitude_m": altitude_m,
        "nominal_gsd_cm_px": camera.gsd_cm_px(altitude_m),
        "gimbal_pitch_deg": -90.0,
        "planned_image_count": len(images),
        **seed_geometry,
    }
    return _finalize_candidate(
        images=images,
        levels=[level],
        level_ids=["L00"],
        cells=cells,
        target_gsd_cm_px=target_gsd_cm_px,
        criteria=criteria,
        matchability=matchability,
        design={
            "family": "greedy_information_gain",
            "level_count": 1,
            "altitudes_m": [altitude_m],
            "base_heading_deg": heading_deg % 180.0,
            "detail_forward_overlap": seed_forward,
            "detail_side_overlap": seed_side,
            "phase_fraction": 0.0,
            "oblique_tie_count": 0,
            "guard_band_m": guard_band_m,
            "pool_forward_overlap": pool_forward,
            "pool_side_overlap": pool_side,
            "greedy_additions": additions,
        },
    )


def _pruned_variant(
    candidate: Mapping[str, Any],
    *,
    cells: Sequence[Mapping[str, Any]],
    target_gsd_cm_px: float,
    criteria: Mapping[str, Any],
    matchability: float,
) -> dict[str, Any] | None:
    """Deterministically drop redundant images while every check keeps passing.

    Each pass tries removals most-redundant-first (highest minimum view count
    over the image's covered cells, image-id tie-break) and commits the first
    feasibility-preserving drop; the loop is bounded because every pass either
    removes one image or terminates.  Removals never lengthen the capture path,
    so the recorded distance check cannot regress.  Returns ``None`` when no
    image can be removed.
    """

    if not candidate["feasible"]:
        return None
    level_ids = [str(level["level_id"]) for level in candidate["levels"]]
    best: Mapping[str, Any] = candidate
    removed = 0
    trials = 0
    while len(best["images"]) > 1:
        view_counts = {
            int(record["cell_id"]): int(record["view_count"])
            for record in best["simulation"]["cell_records"]
        }
        ranked = sorted(
            best["images"],
            key=lambda image: (
                -min((view_counts.get(int(cell), 0) for cell in image["covered_cells"]), default=0),
                str(image["image_id"]),
            ),
        )
        committed: dict[str, Any] | None = None
        for image in ranked:
            trials += 1
            trial_images = [deepcopy(item) for item in best["images"] if item is not image]
            trial = _finalize_candidate(
                images=trial_images,
                levels=deepcopy(list(best["levels"])),
                level_ids=level_ids,
                cells=cells,
                target_gsd_cm_px=target_gsd_cm_px,
                criteria=criteria,
                matchability=matchability,
                design=dict(candidate["design"]),
            )
            if trial["feasible"]:
                committed = trial
                break
        if committed is None:
            break
        best = committed
        removed += 1
    if removed == 0:
        return None
    result = dict(best)
    design = deepcopy(dict(candidate["design"]))
    design["pruned_from_family"] = str(design.get("family") or "lattice")
    design["family"] = "pruned"
    design["pruned_image_count"] = removed
    design["pruned_trial_evaluations"] = trials
    result["design"] = design
    return result


def _normalise_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    polygon = _parse_polygon(payload)
    camera = _camera_from(payload.get("camera") if isinstance(payload.get("camera"), Mapping) else None)
    tier = _TIER_ALIASES.get(str(payload.get("target_product_tier") or "survey").strip().lower(), str(payload.get("target_product_tier") or "survey").strip().lower())
    if tier not in _TIERS:
        raise ValueError(f"target_product_tier must be one of {sorted(_TIERS)}")
    requested_max = _finite_number(payload.get("operational_max_altitude_m", 120.0), "operational_max_altitude_m", minimum=5.0)
    profile_max = _finite_number(payload.get("profile_max_altitude_m", requested_max), "profile_max_altitude_m", minimum=5.0)
    effective_max = min(requested_max, profile_max, HARD_ALTITUDE_CEILING_M)
    requested_max_distance = _finite_number(
        payload.get("max_mission_distance_m", DEFAULT_MAX_MISSION_DISTANCE_M),
        "max_mission_distance_m",
        minimum=1.0,
    )
    profile_max_distance = _finite_number(
        payload.get("profile_max_mission_distance_m", requested_max_distance),
        "profile_max_mission_distance_m",
        minimum=1.0,
    )
    effective_max_distance = min(requested_max_distance, profile_max_distance)
    operational_min = _finite_number(payload.get("operational_min_altitude_m", 20.0), "operational_min_altitude_m", minimum=1.0)
    if operational_min > effective_max:
        raise ValueError("operational_min_altitude_m exceeds the effective altitude ceiling")
    matchability_raw = payload.get("expected_matchability", 0.65)
    if isinstance(matchability_raw, str):
        matchability = {"poor": 0.30, "medium": 0.60, "good": 0.85}.get(matchability_raw.strip().lower())
        if matchability is None:
            raise ValueError("expected_matchability must be poor, medium, good, or a number in [0, 1]")
    else:
        matchability = _finite_number(matchability_raw, "expected_matchability", minimum=0.0, maximum=1.0)
    terrain_relief = _finite_number(payload.get("terrain_relief_m", 0.0), "terrain_relief_m", minimum=0.0)
    canopy_relief = _finite_number(payload.get("canopy_relief_m", 0.0), "canopy_relief_m", minimum=0.0)
    altitude_reference = str(payload.get("altitude_reference") or "above_takeoff").strip().lower()
    if altitude_reference not in {"above_takeoff", "terrain_following"}:
        raise ValueError("altitude_reference must be above_takeoff or terrain_following")
    if altitude_reference == "terrain_following":
        raise ValueError(
            "terrain_following requires a verified DSM-backed per-waypoint AGL exporter; "
            "this route currently supports conservative above_takeoff planning only"
        )
    return {
        "schema": ACQUISITION_REQUEST_SCHEMA,
        "created_at": _record_time(payload.get("created_at")),
        "name": str(payload.get("name") or "evidence_driven_acquisition"),
        "polygon": polygon,
        "camera": camera,
        "tier": tier,
        "target_gsd_cm_px": _finite_number(payload.get("target_gsd_cm_px", 2.5), "target_gsd_cm_px", minimum=0.1, maximum=100.0),
        "operational_min_altitude_m": operational_min,
        "requested_operational_max_altitude_m": requested_max,
        "profile_max_altitude_m": profile_max,
        "effective_max_altitude_m": effective_max,
        "requested_max_mission_distance_m": requested_max_distance,
        "profile_max_mission_distance_m": profile_max_distance,
        "effective_max_mission_distance_m": effective_max_distance,
        "mission_distance_policy": (
            deepcopy(payload["mission_distance_policy"])
            if isinstance(payload.get("mission_distance_policy"), Mapping)
            else {"status": "not_recorded"}
        ),
        "terrain_relief_m": terrain_relief,
        "canopy_relief_m": canopy_relief,
        "altitude_reference": altitude_reference,
        "minimum_clearance_m": _finite_number(payload.get("minimum_clearance_m", 15.0), "minimum_clearance_m", minimum=2.0),
        "matchability": matchability,
        "speed_mps": _finite_number(payload.get("speed_mps", 4.0), "speed_mps", minimum=0.1, maximum=25.0),
        "capture_dwell_s": _finite_number(payload.get("capture_dwell_s", 0.0), "capture_dwell_s", minimum=0.0, maximum=30.0),
        "nominal_flight_time_min": _finite_number(payload.get("nominal_flight_time_min", 24.0), "nominal_flight_time_min", minimum=1.0),
        "battery_reserve_fraction": _finite_number(payload.get("battery_reserve_fraction", 0.30), "battery_reserve_fraction", minimum=0.0, maximum=0.8),
        "max_images": int(_finite_number(payload.get("max_images", 2500), "max_images", minimum=3, maximum=50_000)),
        "max_waypoints_per_mission": int(_finite_number(payload.get("max_waypoints_per_mission", 200), "max_waypoints_per_mission", minimum=2, maximum=10_000)),
        "estimated_image_size_mb": _finite_number(payload.get("estimated_image_size_mb", 12.0), "estimated_image_size_mb", minimum=0.1, maximum=500.0),
        "simulation_cells": int(_finite_number(payload.get("simulation_cells", 625), "simulation_cells", minimum=100, maximum=2500)),
        "preferred_heading_deg": (
            _finite_number(payload["preferred_heading_deg"], "preferred_heading_deg") % 180.0
            if payload.get("preferred_heading_deg") is not None else None
        ),
        "allow_oblique_views": payload.get("allow_oblique_views", True) is not False,
        # The manifest binds one planned observation to one captured file.
        # Free-running interval capture cannot guarantee that identity across
        # altitude/heading transitions, so optimized networks use explicit
        # waypoint observations and surface the choice for pilot review.
        "capture_method": "waypoint",
        "requested_capture_method": str(payload.get("capture_method") or "waypoint"),
        "hardware_snapshot": deepcopy(payload.get("hardware_snapshot")) if isinstance(payload.get("hardware_snapshot"), Mapping) else {"status": "not_recorded"},
        "component_readiness": deepcopy(payload.get("component_readiness")) if isinstance(payload.get("component_readiness"), Mapping) else {"status": "not_probed"},
        "source_payload": dict(payload),
    }


def _altitude_options(request: Mapping[str, Any], camera: _Camera) -> tuple[float | None, list[tuple[float, ...]], list[str]]:
    target_altitude = (
        float(request["target_gsd_cm_px"])
        * camera.focal_length_mm
        * camera.image_width_px
        / (camera.sensor_width_mm * 100.0)
    )
    relief = float(request["terrain_relief_m"]) + float(request["canopy_relief_m"])
    safety_floor = float(request["operational_min_altitude_m"])
    if request["altitude_reference"] == "above_takeoff":
        safety_floor = max(safety_floor, relief + float(request["minimum_clearance_m"]))
    effective_max = float(request["effective_max_altitude_m"])
    fine = min(target_altitude, effective_max)
    warnings: list[str] = []
    if fine + 1e-9 < safety_floor:
        if request["tier"] != "qualified_fallback":
            return None, [], [
                (
                    f"Target GSD requires at most {target_altitude:.1f} m, but terrain/canopy clearance and "
                    f"operational limits require at least {safety_floor:.1f} m."
                )
            ]
        fine = safety_floor
        warnings.append("Qualified fallback uses a coarser GSD because the requested GSD conflicts with clearance.")
    fine = max(safety_floor, fine)
    if fine > effective_max + 1e-9:
        return None, [], [f"No generated altitude can satisfy the {safety_floor:.1f} m safety floor below the {effective_max:.1f} m ceiling."]
    values = [fine]
    for ratio in (1.45, 1.90, 2.55):
        value = min(effective_max, fine * ratio)
        if value >= fine + max(8.0, 0.12 * fine) and all(abs(value - existing) >= 3.0 for existing in values):
            values.append(value)
    if effective_max >= fine + max(8.0, 0.12 * fine) and all(abs(effective_max - existing) >= 3.0 for existing in values):
        values.append(effective_max)
    values = sorted(set(round(value, 3) for value in values))
    options: list[tuple[float, ...]] = [(values[0],)]
    if len(values) >= 2:
        options.extend((values[0], value) for value in values[1:])
    if len(values) >= 3:
        options.append((values[0], values[1], values[-1]))
    # Network levels are emitted in acquisition order: overview to detail.
    unique = []
    seen: set[tuple[float, ...]] = set()
    for option in options:
        descending = tuple(sorted(option, reverse=True))
        if descending not in seen:
            seen.add(descending)
            unique.append(descending)
    return target_altitude, unique, warnings


def _mission_from_candidate(
    request: Mapping[str, Any],
    candidate: Mapping[str, Any],
    origin: Mapping[str, float],
) -> dict[str, Any]:
    images = candidate["images"]
    max_altitude = max(float(image["altitude_m"]) for image in images)
    fine_level = candidate["levels"][-1]
    speed = float(request["speed_mps"])
    distance = float(candidate["distance_m"])
    flight_time = distance / max(speed, 0.1) / 60.0 + len(images) * float(request["capture_dwell_s"]) / 60.0
    usable_battery = float(request["nominal_flight_time_min"]) * (1.0 - float(request["battery_reserve_fraction"]))
    requires_waypoint_segmentation = len(images) > int(request["max_waypoints_per_mission"])
    waypoints = []
    for image in images:
        point = _unproject(_XY(float(image["x_m"]), float(image["y_m"])), origin, float(image["altitude_m"]))
        waypoints.append({
            "point": point,
            "altitude_m": float(image["altitude_m"]),
            "speed_mps": speed,
            "gimbal_pitch_deg": float(image["gimbal_pitch_deg"]),
            "heading_mode": "fixed" if image["view_role"] == "boundary_oblique_tie" else "followWayline",
            "heading_deg": float(image["heading_deg"]),
            "photo": True,
            "risky": False,
            "acquisition_image_id": image["image_id"],
            "acquisition_level_id": image["level_id"],
            "geometry_source": "measured",
            "counts_as_independent_observation": True,
        })
    mission = {
        "settings": {
            "name": str(request["name"]),
            "mission_type": "manual",
            "altitude_m": float(fine_level["altitude_m"]),
            "speed_mps": speed,
            "takeoff_security_height_m": min(20.0, float(request["operational_min_altitude_m"])),
            "rth_height_m": min(float(request["effective_max_altitude_m"]), max_altitude),
            "finish_action": "goHome",
            "rc_lost_action": "goBack",
            "height_mode": "relativeToStartPoint",
            "min_safe_altitude_m": float(request["operational_min_altitude_m"]),
            "max_regulatory_altitude_m": float(request["effective_max_altitude_m"]),
            "frontal_overlap": float(fine_level["forward_overlap"]),
            "side_overlap": float(fine_level["side_overlap"]),
            "gimbal_pitch_deg": -90.0,
            "grid_angle_deg": float(candidate["design"]["base_heading_deg"]),
            "capture_mode": "orthomosaic",
            "capture_method": str(request["capture_method"]),
            "photo_action_strategy": (
                "segmented_wpml_stop_and_shoot"
                if request["capture_method"] == "waypoint" and requires_waypoint_segmentation
                else "wpml_stop_and_shoot"
                if request["capture_method"] == "waypoint"
                else "manual_interval"
            ),
            "trigger_mode": "waypoint" if request["capture_method"] == "waypoint" else "interval",
            "manual_interval_required": request["capture_method"] != "waypoint",
            "hover_before_photo_sec": float(request["capture_dwell_s"]),
            "battery_capacity_min": float(request["nominal_flight_time_min"]),
            "pilot_notes": (
                "Evidence-driven multiscale plan. Acquire in planned sequence (overview to detail); "
                "terrain, obstacles, airspace, and actual AGL remain pilot responsibilities."
            ),
        },
        "waypoints": waypoints,
        "polygon": request["polygon"],
        "poi": None,
        "stats": {
            "gsd_cm_px": float(fine_level["nominal_gsd_cm_px"]),
            "footprint_width_m": float(fine_level["footprint_width_m"]),
            "footprint_height_m": float(fine_level["footprint_height_m"]),
            "line_spacing_m": float(fine_level["line_spacing_m"]),
            "trigger_spacing_m": float(fine_level["trigger_spacing_m"]),
            "estimated_image_count": len(images),
            "estimated_flight_time_min": flight_time,
            "estimated_distance_m": distance,
            "battery_segments": max(1, int(math.ceil(flight_time / max(1.0, usable_battery)))),
            "flight_estimate_semantics": (
                "capture-centre path and dwell only; transit from takeoff, return, wind, obstacle routing, "
                "and maneuver overhead remain pilot planning inputs"
            ),
        },
        "source": "dronestrata_evidence_optimized",
    }
    return mission


def _serializable_image(image: Mapping[str, Any], origin: Mapping[str, float]) -> dict[str, Any]:
    result = {key: deepcopy(value) for key, value in image.items() if key not in {"footprint", "covered_cells", "x_m", "y_m"}}
    result["planned_position"] = _unproject(
        _XY(float(image["x_m"]), float(image["y_m"])), origin, float(image["altitude_m"])
    )
    result["footprint_geojson"] = {
        "type": "Polygon",
        "coordinates": [[
            [point["lon"], point["lat"]]
            for point in [
                *(_unproject(item, origin) for item in image["footprint"]),
                _unproject(image["footprint"][0], origin),
            ]
        ]],
    }
    result["provenance"] = {
        "observation_kind": "captured_camera_ray",
        "independent_observation": True,
        "synthetic_or_reprojected": False,
    }
    return result


def optimize_acquisition(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Search acquisition geometries and return a reproducible plan + manifest.

    Infeasibility is returned as a structured, non-exportable result.  Callers
    must never fall back to a looser tier or higher altitude implicitly.
    """

    request = _normalise_request(payload)
    created_at = str(request["created_at"])
    camera: _Camera = request["camera"]
    origin = _origin(request["polygon"])
    polygon_xy = [_project(point, origin) for point in request["polygon"]]
    cells, cell_spacing = _sample_cells(polygon_xy, requested=int(request["simulation_cells"]))
    area_m2 = _polygon_area(polygon_xy)
    relief = float(request["terrain_relief_m"]) + float(request["canopy_relief_m"])
    target_altitude, altitude_options, altitude_warnings = _altitude_options(request, camera)
    request_record = {
        key: deepcopy(value)
        for key, value in request.items()
        if key not in {"camera", "source_payload"}
    }
    request_record["camera"] = camera.__dict__
    request_record["hard_altitude_ceiling_m"] = HARD_ALTITUDE_CEILING_M
    request_record["target_gsd_altitude_m"] = target_altitude
    request_record["requested_operational_max_was_capped"] = (
        float(request["requested_operational_max_altitude_m"]) > float(request["effective_max_altitude_m"]) + 1e-9
    )
    if not altitude_options:
        result = {
            "schema": ACQUISITION_MANIFEST_SCHEMA,
            "optimizer_version": OPTIMIZER_VERSION,
            "status": "infeasible",
            "exportable": False,
            "created_at": created_at,
            "request": request_record,
            "aoi": {"area_m2": area_m2, "polygon": request["polygon"]},
            "reasons": altitude_warnings,
            "quality_semantics": "No tier thresholds were weakened and no flight was generated.",
        }
        result["integrity"] = {"algorithm": "sha256", "sha256": _digest_payload(result, omit={"integrity"})}
        return {"ok": False, "manifest": result, "mission": None}

    primary = request["preferred_heading_deg"]
    if primary is None:
        primary = _primary_heading(polygon_xy)
    headings = [float(primary) % 180.0, (float(primary) + 45.0) % 180.0]
    matchability = float(request["matchability"])
    relief_ratio = relief / max(1.0, float(altitude_options[0][-1]))
    criteria = _tier_criteria(str(request["tier"]), relief_ratio=relief_ratio)
    overlap_penalty = 0.16 * (1.0 - matchability) + min(0.12, 0.10 * relief_ratio)
    overlap_presets = []
    for forward, side in ((0.48, 0.38), (0.58, 0.48), (0.68, 0.58), (0.78, 0.68)):
        adjusted = (min(0.88, forward + overlap_penalty), min(0.84, side + overlap_penalty))
        if adjusted not in overlap_presets:
            overlap_presets.append(adjusted)
    # Keep the preliminary study's 60/60 design inside the feasible search
    # space as a control.  It receives no preference; if it is genuinely the
    # smallest valid network the optimizer should be allowed to select it.
    if (0.60, 0.60) not in overlap_presets:
        overlap_presets.append((0.60, 0.60))
    fine_footprint_width = altitude_options[0][-1] * camera.sensor_width_mm / camera.focal_length_mm
    guard_base = max(
        cell_spacing,
        0.04 * fine_footprint_width,
        relief * math.tan(math.radians(20.0)),
    )
    oblique_options = [0]
    if request["allow_oblique_views"]:
        oblique_options.append(8 if relief_ratio > 0.35 or matchability < 0.45 else 4)

    candidates: list[dict[str, Any]] = []
    rejected_oversize = 0
    rejected_by_distance = 0
    candidate_index = 0

    def admit(candidate: dict[str, Any], kind: str) -> None:
        nonlocal rejected_oversize, rejected_by_distance
        candidate["kind"] = kind
        if len(candidate["images"]) > int(request["max_images"]):
            rejected_oversize += 1
            return
        distance_check = {
            "name": "mission_path_distance_m",
            "observed": float(candidate["distance_m"]),
            "required": float(request["effective_max_mission_distance_m"]),
            "comparison": "at_most",
            "passed": (
                float(candidate["distance_m"])
                <= float(request["effective_max_mission_distance_m"]) + 1e-9
            ),
        }
        candidate["checks"].append(distance_check)
        candidate["feasible"] = bool(candidate["feasible"]) and bool(distance_check["passed"])
        if not distance_check["passed"]:
            rejected_by_distance += 1
        candidates.append(candidate)

    for altitudes, (forward, side), heading, phase, obliques in itertools.product(
        altitude_options,
        overlap_presets,
        headings,
        (0.0, 0.5),
        oblique_options,
    ):
        candidate_index += 1
        candidate = _candidate_network(
            camera=camera,
            polygon=polygon_xy,
            cells=cells,
            altitudes_descending=altitudes,
            heading_deg=heading,
            forward_overlap=forward,
            side_overlap=side,
            guard_band_m=guard_base,
            phase=phase,
            oblique_count=obliques,
            target_gsd_cm_px=float(request["target_gsd_cm_px"]),
            criteria=criteria,
            matchability=matchability,
        )
        candidate["candidate_id"] = f"C{candidate_index:04d}"
        admit(candidate, "lattice")

    # The lattice family alone can over-provision: a greedy information-gain
    # construction (deterministically seeded from the request) may satisfy the
    # same checks with fewer photographs, so it joins the recorded search space.
    fine_altitude = float(altitude_options[0][-1])
    for heading in headings:
        candidate_index += 1
        greedy = _greedy_information_gain_candidate(
            camera=camera,
            polygon=polygon_xy,
            cells=cells,
            altitude_m=fine_altitude,
            heading_deg=heading,
            guard_band_m=guard_base,
            target_gsd_cm_px=float(request["target_gsd_cm_px"]),
            criteria=criteria,
            matchability=matchability,
        )
        greedy["candidate_id"] = f"G{candidate_index:04d}"
        admit(greedy, "greedy_information_gain")

    def objective(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            len(candidate["images"]),
            round(float(candidate["distance_m"]), 3),
            len(candidate["levels"]),
            -float(candidate["simulation"]["geometry"]["median_maximum_triangulation_angle_deg"]),
            str(candidate["candidate_id"]),
        )

    # A deterministic feasibility-preserving prune pass over each family's best
    # passing candidate; every removal must keep every recorded check passing.
    feasible_by_kind: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        if candidate["feasible"]:
            feasible_by_kind.setdefault(str(candidate["kind"]), []).append(candidate)
    for kind in sorted(feasible_by_kind):
        best_of_kind = min(feasible_by_kind[kind], key=objective)
        pruned = _pruned_variant(
            best_of_kind,
            cells=cells,
            target_gsd_cm_px=float(request["target_gsd_cm_px"]),
            criteria=criteria,
            matchability=matchability,
        )
        if pruned is not None:
            candidate_index += 1
            pruned["candidate_id"] = f"P{candidate_index:04d}"
            admit(pruned, "pruned")

    feasible = [candidate for candidate in candidates if candidate["feasible"]]
    feasible.sort(key=objective)
    kind_counts = {
        kind: sum(1 for candidate in candidates if candidate["kind"] == kind)
        for kind in sorted({str(candidate["kind"]) for candidate in candidates})
    }
    if not feasible:
        best_attempts = sorted(
            candidates,
            key=lambda candidate: (
                -sum(bool(check["passed"]) for check in candidate["checks"]),
                len(candidate["images"]),
                float(candidate["distance_m"]),
            ),
        )[:5]
        result = {
            "schema": ACQUISITION_MANIFEST_SCHEMA,
            "optimizer_version": OPTIMIZER_VERSION,
            "status": "infeasible",
            "exportable": False,
            "created_at": created_at,
            "request": request_record,
            "aoi": {"area_m2": area_m2, "polygon": request["polygon"], "simulation_cell_count": len(cells)},
            "criteria": criteria,
            "search": {
                "candidate_count_evaluated": len(candidates),
                "candidate_count_rejected_by_image_cap": rejected_oversize,
                "candidate_count_rejected_by_distance_cap": rejected_by_distance,
                "altitude_options_m": [list(option) for option in altitude_options],
                "overlap_presets": [{"forward": item[0], "side": item[1]} for item in overlap_presets],
            },
            "closest_attempts": [
                {
                    "candidate_id": item["candidate_id"],
                    "image_count": len(item["images"]),
                    "design": item["design"],
                    "checks": item["checks"],
                }
                for item in best_attempts
            ],
            "reasons": altitude_warnings + [
                "No searched camera network passed every requested-tier acquisition constraint. "
                "The optimizer did not relax the tier or quality gates."
            ],
        }
        result["integrity"] = {"algorithm": "sha256", "sha256": _digest_payload(result, omit={"integrity"})}
        return {"ok": False, "manifest": result, "mission": None}

    selected = feasible[0]
    mission = _mission_from_candidate(request, selected, origin)
    flight_time = float(mission["stats"]["estimated_flight_time_min"])
    image_records = [_serializable_image(image, origin) for image in selected["images"]]
    level_records = deepcopy(selected["levels"])
    for level in level_records:
        level["parent_level_id"] = level_records[int(level["level_index"]) - 1]["level_id"] if int(level["level_index"]) > 0 else None
    pair_records = deepcopy(selected["simulation"]["pairs"])
    observation_order = [str(image["image_id"]) for image in selected["images"]]
    requires_segmentation = len(image_records) > int(request["max_waypoints_per_mission"])
    reasons = [
        (
            f"Selected {len(level_records)} acquisition level(s) after evaluating {len(candidates)} bounded designs; "
            f"the fixed 1+4+16/60% hierarchy was not assumed."
        ),
        "Objective order was feasible photograph count, route distance, level count, then ray-angle margin.",
        (
            "Search families were deterministic lattices, greedy information-gain add-back seeded from the "
            "request, and a feasibility-preserving prune of each family's best passing candidate: "
            + ", ".join(f"{kind}={count}" for kind, count in kind_counts.items())
            + "."
        ),
        "Overview geometry is a registration prior; accepted measured fine geometry remains authoritative.",
    ]
    if selected["kind"] == "pruned":
        reasons.append(
            f"A deterministic prune pass removed {int(selected['design']['pruned_image_count'])} redundant "
            f"photograph(s) from the best {selected['design']['pruned_from_family']} candidate after "
            f"{int(selected['design']['pruned_trial_evaluations'])} fully re-simulated trial removal(s); every "
            "acquisition check still passes."
        )
    elif selected["kind"] == "greedy_information_gain":
        reasons.append("The greedy information-gain construction produced the smallest passing network.")
    if len(level_records) == 1:
        reasons.append("A single-scale network was smaller while still passing the requested acquisition constraints.")
    else:
        reasons.append("Cross-scale levels reduced the feasible network cost while retaining parent-child connectivity.")
    manifest: dict[str, Any] = {
        "schema": ACQUISITION_MANIFEST_SCHEMA,
        "optimizer_version": OPTIMIZER_VERSION,
        "status": "optimized",
        "exportable": True,
        "created_at": created_at,
        "request": request_record,
        "target_product_tier": request["tier"],
        "tier_is_requested_not_awarded": True,
        "aoi": {
            "area_m2": area_m2,
            "polygon": request["polygon"],
            "local_origin": origin,
            "simulation_cell_count": len(cells),
            "simulation_cell_spacing_m_approx": cell_spacing,
        },
        "limits": {
            "hard_generated_altitude_ceiling_m": HARD_ALTITUDE_CEILING_M,
            "requested_operational_max_altitude_m": request["requested_operational_max_altitude_m"],
            "profile_max_altitude_m": request["profile_max_altitude_m"],
            "effective_generated_altitude_ceiling_m": request["effective_max_altitude_m"],
            "operational_min_altitude_m": request["operational_min_altitude_m"],
            "altitude_reference": request["altitude_reference"],
            "terrain_and_canopy_relief_m": relief,
            "minimum_clearance_m": request["minimum_clearance_m"],
            "requested_max_mission_distance_m": request["requested_max_mission_distance_m"],
            "profile_max_mission_distance_m": request["profile_max_mission_distance_m"],
            "effective_max_mission_distance_m": request["effective_max_mission_distance_m"],
            "mission_distance_policy": deepcopy(request["mission_distance_policy"]),
        },
        "camera": camera.__dict__,
        "selected_design": deepcopy(selected["design"]),
        "criteria": criteria,
        "constraint_checks": deepcopy(selected["checks"]),
        "levels": level_records,
        "images": image_records,
        "observation_order": observation_order,
        "parent_child_graph": {
            "pairs": pair_records,
            "scaffold_image_ids": list(selected["scaffold_image_ids"]),
            "global_view_graph": deepcopy(selected["simulation"]["graph"]),
        },
        "acquisition_geometry_qa": {
            "semantics": "deterministic planning proxy; reconstruction and product QA remain authoritative",
            "coverage": deepcopy(selected["simulation"]["coverage"]),
            "geometry": deepcopy(selected["simulation"]["geometry"]),
            "view_count_by_level_mean": deepcopy(selected["simulation"]["view_count_by_level"]),
            "cell_records": deepcopy(selected["simulation"]["cell_records"]),
        },
        "orchestration": {
            "mode": "scaffold_first_authoritative_global_bundle",
            "stages": [
                "bind captured filenames to the immutable observation order",
                "extract features once and match the bounded same-level/parent-child pair graph",
                "map the overview scaffold with GPS/pose priors",
                "register lower-level children through adjacent parent links",
                "triangulate measured rays and run one authoritative all-level bundle adjustment",
                "run unchanged dense, orthorectification, evidence, and product-contract QA",
            ],
            "optional_recovery": [
                {"component": "COLMAP ALIKED", "license_record": "COLMAP-distributed managed model; retain upstream notices", "gate": "managed CUDA environment and failed classical registration", "authoritative": False},
                {"component": "GLUEMAP", "license_record": "BSD code route recorded by existing learned-sparse policy", "gate": "explicit managed learned-recovery policy and resource preflight", "authoritative": False},
            ],
            "synthetic_observation_policy": (
                "Synthetic or reprojected images may propose pairs only. They do not add independent views, "
                "triangulation rays, or tier credit."
            ),
        },
        "adaptive_second_pass": {
            "enabled": True,
            "preliminary_reconstruction": {
                "engine": "colmap",
                "matching_strategy": "hierarchy",
                "dense_quality": "fast",
                "require_utm": True,
                "purpose": "rapid evidence classification, not final product publication",
            },
            "authorization_gate": {
                "classification": "acquisition_limited",
                "software_recovery_exhausted": True,
                "content_addressed_evidence_required": True,
            },
            "candidate_actions": [
                "perpendicular_tie_strip",
                "convergent_oblique_pair",
                "boundary_oblique_pair",
                "local_stereo_pair",
            ],
            "selection": "deterministic local set-cover approximation over authorized deficit regions",
            "uniform_oversampling": False,
            "automatic_aircraft_control": False,
            "quality_policy": "unchanged product QA; additional images may only add evidence",
        },
        "execution_environment": {
            "hardware": deepcopy(request["hardware_snapshot"]),
            "components": deepcopy(request["component_readiness"]),
            "dependency_policy": "optional, managed, hardware-gated, and recorded per run",
            "not_added_by_this_layer": [
                "hloc/LightGlue/PixSfM: no new dependency is required for the first implementation; bounded COLMAP pairs and existing ALIKED recovery are used",
                "learned geometry never bypasses classical reconstruction and product QA",
            ],
        },
        "estimate": {
            "photograph_count": len(image_records),
            "flight_distance_m": selected["distance_m"],
            "mission_distance_limit_m": request["effective_max_mission_distance_m"],
            "flight_time_min": flight_time,
            "battery_segments": mission["stats"]["battery_segments"],
            "storage_mb": len(image_records) * float(request["estimated_image_size_mb"]),
            "match_pair_count": len(pair_records),
            "requires_mission_segmentation": requires_segmentation,
            "max_waypoints_per_mission": request["max_waypoints_per_mission"],
            "flight_distance_semantics": (
                "capture-centre path only; takeoff/return transit, wind, obstacle routing, and maneuver overhead excluded"
            ),
        },
        "search": {
            "candidate_count_evaluated": len(candidates),
            "feasible_candidate_count": len(feasible),
            "candidate_count_rejected_by_image_cap": rejected_oversize,
            "candidate_count_rejected_by_distance_cap": rejected_by_distance,
            "candidate_kind_counts": kind_counts,
            "selected_candidate_id": selected["candidate_id"],
            "selected_candidate_kind": selected["kind"],
            "objective": ["minimum photographs", "minimum flight distance", "minimum levels", "maximum ray-angle margin"],
            "altitude_options_m": [list(option) for option in altitude_options],
            "headings_deg": headings,
            "overlap_presets": [{"forward": item[0], "side": item[1]} for item in overlap_presets],
            "oblique_options": oblique_options,
        },
        "decisions": reasons,
        "warnings": altitude_warnings + ([
            "Camera provenance is a planning fallback; calibrate/verify the camera before treating target GSD as defensible."
        ] if "fallback" in camera.provenance.lower() or "estimate" in camera.provenance.lower() else []) + ([
            "Explicit waypoint capture replaced free-running interval capture so every planned observation can be bound to one captured file."
        ] if request["requested_capture_method"] != "waypoint" else []),
        "product_semantics": {
            "geometry_source": "measured_camera_rays_after_accepted_bundle_adjustment",
            "texture_source": "winning_measured_source_image; overview fill only through accepted geometry",
            "effective_resolution_required": True,
            "coarse_surface_role": "prior_or_qualified_fallback_only",
            "requested_tier_does_not_bypass_product_qa": True,
        },
    }
    manifest["integrity"] = {"algorithm": "sha256", "sha256": _digest_payload(manifest, omit={"integrity"})}
    generated_validation = validate_acquisition_manifest(manifest)
    if not generated_validation["ok"]:
        raise AcquisitionManifestError(
            "Optimizer produced a non-exportable acquisition contract: "
            + "; ".join(generated_validation["errors"])
        )
    return {"ok": True, "manifest": manifest, "mission": mission}


def validate_acquisition_manifest(manifest: Mapping[str, Any], *, require_optimized: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    if manifest.get("schema") != ACQUISITION_MANIFEST_SCHEMA:
        errors.append("unsupported acquisition manifest schema")
    if require_optimized and manifest.get("status") != "optimized":
        errors.append("manifest is not an optimized, exportable acquisition")
    if str(manifest.get("target_product_tier") or "") not in _TIERS:
        errors.append("manifest has an unsupported target product tier")
    integrity = manifest.get("integrity")
    if not isinstance(integrity, Mapping) or integrity.get("algorithm") != "sha256":
        errors.append("manifest integrity record is missing")
    elif not re.fullmatch(r"[0-9a-f]{64}", str(integrity.get("sha256") or "")):
        errors.append("manifest SHA-256 is malformed")
    elif str(integrity["sha256"]) != _digest_payload(manifest, omit={"integrity"}):
        errors.append("manifest SHA-256 does not match its canonical content")
    levels = manifest.get("levels")
    images = manifest.get("images")
    if not isinstance(levels, Sequence) or isinstance(levels, (str, bytes)) or not levels:
        errors.append("manifest has no acquisition levels")
        levels = []
    if not isinstance(images, Sequence) or isinstance(images, (str, bytes)) or not images:
        errors.append("manifest has no captured observations")
        images = []
    level_ids = [str(level.get("level_id")) for level in levels if isinstance(level, Mapping)]
    if len(level_ids) != len(set(level_ids)):
        errors.append("acquisition level IDs are not unique")
    level_indexes: list[int] = []
    for level in levels:
        if not isinstance(level, Mapping):
            continue
        try:
            level_indexes.append(int(level.get("level_index", -1)))
        except (TypeError, ValueError):
            level_indexes.append(-1)
    if level_indexes != list(range(len(level_ids))):
        errors.append("acquisition levels are not in contiguous overview-to-detail order")
    level_index_by_id = {
        str(level.get("level_id")): int(level.get("level_index"))
        for level in levels
        if isinstance(level, Mapping)
        and str(level.get("level_id") or "")
        and isinstance(level.get("level_index"), int)
    }
    limits_raw = manifest.get("limits")
    if not isinstance(limits_raw, Mapping):
        errors.append("manifest altitude limits are missing or invalid")
        limits: Mapping[str, Any] = {}
    else:
        limits = limits_raw
    try:
        hard_ceiling = float(limits.get("hard_generated_altitude_ceiling_m"))
        effective_ceiling = float(limits.get("effective_generated_altitude_ceiling_m"))
        operational_minimum = float(limits.get("operational_min_altitude_m"))
        requested_ceiling = float(limits.get("requested_operational_max_altitude_m"))
        profile_ceiling = float(limits.get("profile_max_altitude_m"))
    except (TypeError, ValueError):
        hard_ceiling = effective_ceiling = operational_minimum = math.nan
        requested_ceiling = profile_ceiling = math.nan
    if not math.isfinite(hard_ceiling) or abs(hard_ceiling - HARD_ALTITUDE_CEILING_M) > 1e-9:
        errors.append("manifest hard generated altitude ceiling is absent or changed")
    if (
        not math.isfinite(effective_ceiling)
        or effective_ceiling > HARD_ALTITUDE_CEILING_M + 1e-9
        or effective_ceiling <= 0
    ):
        errors.append("effective generated altitude ceiling is absent or exceeds the hard ceiling")
    if (
        not math.isfinite(operational_minimum)
        or operational_minimum <= 0
        or operational_minimum > effective_ceiling + 1e-9
    ):
        errors.append("manifest operational minimum altitude is invalid")
    if (
        not math.isfinite(requested_ceiling)
        or requested_ceiling <= 0
        or not math.isfinite(profile_ceiling)
        or profile_ceiling <= 0
    ):
        errors.append("manifest requested or profile altitude ceiling is invalid")
    elif (
        math.isfinite(effective_ceiling)
        and abs(
            effective_ceiling
            - min(requested_ceiling, profile_ceiling, HARD_ALTITUDE_CEILING_M)
        ) > 1e-9
    ):
        errors.append("effective altitude ceiling does not equal the lowest recorded limit")
    if str(limits.get("altitude_reference") or "") != "above_takeoff":
        errors.append("manifest altitude reference is not supported by the current exporter")
    level_altitude_by_id: dict[str, float] = {}
    for level in levels:
        if not isinstance(level, Mapping):
            continue
        level_id = str(level.get("level_id") or "")
        try:
            level_altitude = float(level.get("altitude_m"))
        except (TypeError, ValueError):
            level_altitude = math.nan
        if (
            not math.isfinite(level_altitude)
            or level_altitude < operational_minimum - 1e-9
            or level_altitude > effective_ceiling + 1e-9
        ):
            errors.append(f"acquisition level {level_id!r} has an invalid altitude")
        level_altitude_by_id[level_id] = level_altitude
    selected_design = manifest.get("selected_design")
    if not isinstance(selected_design, Mapping):
        errors.append("manifest selected design is missing or invalid")
        selected_design = {}
    selected_altitudes = selected_design.get("altitudes_m")
    if not isinstance(selected_altitudes, Sequence) or isinstance(selected_altitudes, (str, bytes)):
        errors.append("selected design has no altitude sequence")
    else:
        try:
            design_altitudes = [float(value) for value in selected_altitudes]
        except (TypeError, ValueError):
            design_altitudes = []
        level_altitudes = [level_altitude_by_id.get(level_id, math.nan) for level_id in level_ids]
        if design_altitudes != level_altitudes:
            errors.append("selected design altitudes do not match the acquisition levels")
    image_ids: list[str] = []
    image_by_id: dict[str, Mapping[str, Any]] = {}
    for image in images:
        if not isinstance(image, Mapping):
            errors.append("an image record is not an object")
            continue
        image_id = str(image.get("image_id") or "")
        image_ids.append(image_id)
        image_by_id[image_id] = image
        if str(image.get("level_id")) not in level_ids:
            errors.append(f"image {image_id!r} references an unknown acquisition level")
        else:
            try:
                if int(image.get("level_index")) != level_index_by_id[str(image.get("level_id"))]:
                    errors.append(f"image {image_id!r} has an inconsistent acquisition level index")
            except (KeyError, TypeError, ValueError):
                errors.append(f"image {image_id!r} has an invalid acquisition level index")
        try:
            altitude = float(image.get("altitude_m"))
        except (TypeError, ValueError):
            altitude = math.nan
        if (
            not math.isfinite(altitude)
            or altitude > HARD_ALTITUDE_CEILING_M + 1e-9
        ):
            errors.append(f"image {image_id!r} violates the {HARD_ALTITUDE_CEILING_M:g} m generated-flight ceiling")
        elif altitude < operational_minimum - 1e-9:
            errors.append(f"image {image_id!r} is below the recorded operational minimum altitude")
        elif abs(altitude - level_altitude_by_id.get(str(image.get("level_id")), math.nan)) > 1e-9:
            errors.append(f"image {image_id!r} altitude does not match its acquisition level")
        try:
            effective_gsd = float(image.get("effective_gsd_cm_px"))
        except (TypeError, ValueError):
            effective_gsd = math.nan
        if not math.isfinite(effective_gsd) or effective_gsd <= 0:
            errors.append(f"image {image_id!r} has no finite positive effective GSD")
        position = image.get("planned_position")
        if not isinstance(position, Mapping):
            errors.append(f"image {image_id!r} has no planned position")
        else:
            try:
                latitude = float(position.get("lat"))
                longitude = float(position.get("lon"))
                position_altitude = float(position.get("alt_m"))
            except (TypeError, ValueError):
                latitude = longitude = position_altitude = math.nan
            if (
                not math.isfinite(latitude)
                or not -90.0 <= latitude <= 90.0
                or not math.isfinite(longitude)
                or not -180.0 <= longitude <= 180.0
                or not math.isfinite(position_altitude)
                or abs(position_altitude - altitude) > 1e-6
            ):
                errors.append(f"image {image_id!r} has an invalid planned position")
        independent = image.get("counts_as_independent_observation") is True
        source = str(image.get("geometry_source"))
        if source not in _INDEPENDENT_GEOMETRY_SOURCES or not independent:
            errors.append(
                f"image {image_id!r} is not an independent measured capture; "
                "proposal-only synthetic records belong outside the captured-image list"
            )
        provenance = image.get("provenance") or {}
        if (
            not isinstance(provenance, Mapping)
            or provenance.get("independent_observation") is not True
            or provenance.get("synthetic_or_reprojected") is not False
        ):
            errors.append(f"image {image_id!r} has invalid observation provenance")
    if len(image_ids) != len(set(image_ids)) or "" in image_ids:
        errors.append("image IDs are missing or not unique")
    observation_order_raw = manifest.get("observation_order")
    if not isinstance(observation_order_raw, Sequence) or isinstance(observation_order_raw, (str, bytes)):
        errors.append("observation order is missing or invalid")
        observation_order_raw = []
    observation_order = [str(value) for value in observation_order_raw]
    if len(observation_order) != len(image_ids) or set(observation_order) != set(image_ids):
        errors.append("observation order does not contain every captured image exactly once")
    for image_id, image in image_by_id.items():
        try:
            if float(image["altitude_m"]) > effective_ceiling + 1e-9:
                errors.append(f"image {image_id!r} exceeds the manifest's effective altitude ceiling")
        except (KeyError, TypeError, ValueError):
            pass
        parents_raw = image.get("parent_image_ids")
        if not isinstance(parents_raw, Sequence) or isinstance(parents_raw, (str, bytes)):
            errors.append(f"image {image_id!r} has an invalid parent list")
            parents_raw = []
        for parent in parents_raw:
            if str(parent) not in image_by_id:
                errors.append(f"image {image_id!r} references missing parent {parent!r}")
            elif int(image_by_id[str(parent)].get("level_index", -1)) != int(image.get("level_index", -1)) - 1:
                errors.append(f"image {image_id!r} references a parent outside the adjacent coarser level")
    graph_raw = manifest.get("parent_child_graph")
    if not isinstance(graph_raw, Mapping):
        errors.append("manifest parent-child graph is missing or invalid")
        graph: Mapping[str, Any] = {}
    else:
        graph = graph_raw
    graph_edges: list[tuple[str, str]] = []
    seen_graph_edges: set[tuple[str, str]] = set()
    graph_pairs = graph.get("pairs")
    if not isinstance(graph_pairs, Sequence) or isinstance(graph_pairs, (str, bytes)):
        errors.append("parent-child graph pair list is missing or invalid")
        graph_pairs = []
    for pair in graph_pairs:
        if not isinstance(pair, Mapping) or str(pair.get("image_a")) not in image_by_id or str(pair.get("image_b")) not in image_by_id:
            errors.append("parent-child graph contains a pair with an unknown image")
        else:
            edge = tuple(sorted((str(pair["image_a"]), str(pair["image_b"]))))
            if edge[0] == edge[1] or edge in seen_graph_edges:
                errors.append("parent-child graph contains a duplicate or self pair")
            seen_graph_edges.add(edge)
            graph_edges.append(edge)
    if image_ids and len(_components(image_ids, graph_edges)) != 1:
        errors.append("captured-image graph is not connected")
    scaffold_raw = graph.get("scaffold_image_ids")
    if not isinstance(scaffold_raw, Sequence) or isinstance(scaffold_raw, (str, bytes)):
        errors.append("captured-image scaffold list is missing or invalid")
        scaffold_raw = []
    scaffold_ids = [str(value) for value in scaffold_raw]
    if len(scaffold_ids) != len(set(scaffold_ids)) or len(scaffold_ids) < min(2, len(image_ids)):
        errors.append("captured-image scaffold is missing, duplicated, or too small")
    for image_id in scaffold_ids:
        if str(image_id) not in image_by_id:
            errors.append(f"scaffold references unknown image {image_id!r}")
    if (
        len(scaffold_ids) == len(set(scaffold_ids))
        and len(scaffold_ids) > 1
        and all(image_id in image_by_id for image_id in scaffold_ids)
    ):
        # The scaffold mapper can only initialize from planned pairs internal
        # to the scaffold; a scaffold that is only reachable through non-scaffold
        # images cannot seed reconstruction and is a structural defect.
        scaffold_set = set(scaffold_ids)
        scaffold_edges = [edge for edge in graph_edges if edge[0] in scaffold_set and edge[1] in scaffold_set]
        if len(_components(sorted(scaffold_set), scaffold_edges)) != 1:
            errors.append("scaffold planned-pair subgraph is not connected; the scaffold mapper cannot initialize")
    if len(level_ids) > 1:
        for image_id, image in image_by_id.items():
            try:
                lower_level = int(image.get("level_index", -1)) > 0
            except (TypeError, ValueError):
                lower_level = True
            if lower_level and not image.get("parent_image_ids"):
                errors.append(f"lower-level image {image_id!r} has no parent observation")
    checks = manifest.get("constraint_checks")
    if not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)) or not checks:
        errors.append("optimized manifest has no acquisition constraint checks")
    elif any(not isinstance(check, Mapping) or check.get("passed") is not True for check in checks):
        errors.append("optimized manifest contains a failed acquisition constraint")
    estimate_raw = manifest.get("estimate")
    if not isinstance(estimate_raw, Mapping):
        errors.append("manifest acquisition estimate is missing or invalid")
        estimate: Mapping[str, Any] = {}
    else:
        estimate = estimate_raw
    if estimate.get("photograph_count") != len(image_ids):
        errors.append("estimated photograph count does not match captured observations")
    adaptive = manifest.get("adaptive_second_pass")
    if not isinstance(adaptive, Mapping) or adaptive.get("automatic_aircraft_control") is not False:
        errors.append("adaptive second-pass policy is absent or permits automatic aircraft control")
    else:
        authorization_gate = adaptive.get("authorization_gate")
        if (
            not isinstance(authorization_gate, Mapping)
            or authorization_gate.get("content_addressed_evidence_required") is not True
        ):
            errors.append("adaptive second-pass policy does not require content-addressed evidence")
    return {
        "ok": not errors,
        "schema": ACQUISITION_MANIFEST_SCHEMA,
        "errors": list(dict.fromkeys(errors)),
        "image_count": len(image_by_id),
        "level_count": len(level_ids),
        "sha256": str((integrity or {}).get("sha256") or ""),
    }


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _verify_captured_positions(
    names: Sequence[str],
    captured_positions: Sequence[Mapping[str, Any] | None],
    filename_by_id: Mapping[str, str],
    image_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Check captured GNSS records against the planned observations.

    Horizontal positions compare in a local metric frame centred on each
    planned position.  Planned altitudes are relative-to-takeoff while EXIF
    altitudes are absolute, so altitude compares each value minus its series
    median; entries with a missing altitude are skipped.
    """

    entries = list(captured_positions)
    if len(entries) != len(names):
        raise AcquisitionManifestError(
            f"captured position count {len(entries)} does not match captured filename count {len(names)}"
        )
    id_by_filename = {filename: image_id for image_id, filename in filename_by_id.items()}
    horizontal: list[tuple[str, float]] = []
    altitude_rows: list[tuple[str, float, float]] = []
    for filename, entry in zip(names, entries):
        if entry is None:
            continue
        if not isinstance(entry, Mapping):
            raise AcquisitionManifestError("captured position entries must be mappings or None")
        image = image_by_id[id_by_filename[filename]]
        latitude = entry.get("latitude")
        longitude = entry.get("longitude")
        if latitude is not None and longitude is not None:
            offset = _project(
                {
                    "lat": _finite_number(latitude, f"captured position latitude for {filename}", minimum=-90, maximum=90),
                    "lon": _finite_number(longitude, f"captured position longitude for {filename}", minimum=-180, maximum=180),
                },
                image["planned_position"],
            )
            horizontal.append((filename, math.hypot(offset.x, offset.y)))
        altitude_value = entry.get("altitude_m")
        if altitude_value is not None:
            altitude_rows.append((
                filename,
                _finite_number(altitude_value, f"captured altitude for {filename}"),
                float(image["altitude_m"]),
            ))
    violations = [
        f"{filename}: horizontal deviation {deviation:.1f} m exceeds {POSITION_TOLERANCE_M:g} m"
        for filename, deviation in horizontal
        if deviation > POSITION_TOLERANCE_M + 1e-9
    ]
    max_relative: float | None = None
    if altitude_rows:
        captured_median = _median([row[1] for row in altitude_rows])
        planned_median = _median([row[2] for row in altitude_rows])
        for filename, captured_value, planned_value in altitude_rows:
            deviation = abs((captured_value - captured_median) - (planned_value - planned_median))
            max_relative = deviation if max_relative is None else max(max_relative, deviation)
            if deviation > RELATIVE_ALTITUDE_TOLERANCE_M + 1e-9:
                violations.append(
                    f"{filename}: median-centred relative altitude deviation {deviation:.1f} m "
                    f"exceeds {RELATIVE_ALTITUDE_TOLERANCE_M:g} m"
                )
    if violations:
        raise AcquisitionManifestError(
            "captured positions contradict the bound plan: " + "; ".join(violations)
        )
    return {
        "status": "verified",
        "checked_horizontal_count": len(horizontal),
        "checked_altitude_count": len(altitude_rows),
        "max_horizontal_deviation_m": max((deviation for _, deviation in horizontal), default=None),
        "max_relative_altitude_deviation_m": max_relative,
        "horizontal_tolerance_m": POSITION_TOLERANCE_M,
        "relative_altitude_tolerance_m": RELATIVE_ALTITUDE_TOLERANCE_M,
    }


def bind_acquisition_manifest(
    manifest: Mapping[str, Any],
    captured_filenames: Sequence[str],
    *,
    binding_method: str = "caller_supplied_exact_capture_order",
    capture_order_evidence: Mapping[str, Any] | None = None,
    captured_positions: Sequence[Mapping[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Bind a captured folder to the immutable plan, failing closed on drift."""

    validation = validate_acquisition_manifest(manifest)
    if not validation["ok"]:
        raise AcquisitionManifestError("Invalid acquisition manifest: " + "; ".join(validation["errors"]))
    names = [str(name) for name in captured_filenames]
    if not names or any(not name or Path(name).name != name or "\\" in name for name in names):
        raise AcquisitionManifestError("captured filenames must be direct, non-empty filenames")
    if len(names) != len(set(names)):
        raise AcquisitionManifestError("captured filenames are not unique")
    images = list(manifest["images"])
    explicit = [str(image.get("captured_filename") or "") for image in images]
    if any(explicit):
        if not all(explicit):
            raise AcquisitionManifestError("captured_filename must be recorded for every image or none")
        if set(explicit) != set(names):
            raise AcquisitionManifestError("captured files do not exactly match the manifest's explicit filenames")
        filename_by_id = {str(image["image_id"]): str(image["captured_filename"]) for image in images}
        method = "explicit_filename"
    else:
        if len(names) != len(images):
            raise AcquisitionManifestError(
                f"capture count {len(names)} does not match planned observation count {len(images)}; chronological binding was refused"
            )
        # Caller supplies the engine's natural chronological ordering.  The
        # binding records it so there is no later filename inference.
        filename_by_id = {
            str(image_id): filename
            for image_id, filename in zip(manifest["observation_order"], names)
        }
        method = str(binding_method or "caller_supplied_exact_capture_order")
    image_by_id = {str(image["image_id"]): image for image in images}
    if captured_positions is not None:
        position_verification = _verify_captured_positions(names, captured_positions, filename_by_id, image_by_id)
    else:
        position_verification = {
            "status": "not_available",
            "checked_horizontal_count": 0,
            "checked_altitude_count": 0,
            "max_horizontal_deviation_m": None,
            "max_relative_altitude_deviation_m": None,
            "horizontal_tolerance_m": POSITION_TOLERANCE_M,
            "relative_altitude_tolerance_m": RELATIVE_ALTITUDE_TOLERANCE_M,
        }
    pair_records = []
    for pair in (manifest.get("parent_child_graph") or {}).get("pairs") or []:
        left, right = str(pair["image_a"]), str(pair["image_b"])
        pair_records.append({
            **dict(pair),
            "filename_a": filename_by_id[left],
            "filename_b": filename_by_id[right],
        })
    scaffold = [
        filename_by_id[str(image_id)]
        for image_id in (manifest.get("parent_child_graph") or {}).get("scaffold_image_ids") or []
    ]
    binding: dict[str, Any] = {
        "schema": ACQUISITION_BINDING_SCHEMA,
        "created_at": _utc_now(),
        "manifest_sha256": manifest["integrity"]["sha256"],
        "binding_method": method,
        "captured_file_count": len(names),
        "filename_by_image_id": filename_by_id,
        "pairs": pair_records,
        "scaffold_filenames": scaffold,
        "position_verification": position_verification,
        "independent_observation_filenames": [
            filename_by_id[str(image["image_id"])]
            for image in images
            if image.get("counts_as_independent_observation") is True
            and str(image.get("geometry_source")) in _INDEPENDENT_GEOMETRY_SOURCES
        ],
        "synthetic_observation_policy": "proposal-only; never independent view credit",
    }
    if capture_order_evidence is not None:
        binding["capture_order_evidence"] = deepcopy(dict(capture_order_evidence))
    binding["integrity"] = {"algorithm": "sha256", "sha256": _digest_payload(binding, omit={"integrity"})}
    return binding


def _adaptive_authorization(payload: Mapping[str, Any]) -> dict[str, Any]:
    authorization = payload.get("authorization")
    if not isinstance(authorization, Mapping):
        raise ValueError("adaptive planning requires an acquisition-limited authorization")
    if authorization.get("classification") != "acquisition_limited" or authorization.get("software_recovery_exhausted") is not True:
        raise ValueError("adaptive planning requires software recovery to be exhausted and the deficit to be acquisition-limited")
    digest = str(authorization.get("evidence_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("adaptive planning requires a content-addressed evidence decision")
    return dict(authorization)


def plan_adaptive_acquisition(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Choose minimal local evidence actions after a rapid reconstruction.

    The input ``regions`` are already-classified acquisition-limited regions.
    This layer selects geometry; existing calibrated raster planners remain the
    source of projected line coordinates when masks/geotransforms are available.
    """

    authorization = _adaptive_authorization(payload)
    manifest = payload.get("manifest")
    if not isinstance(manifest, Mapping):
        raise ValueError("adaptive planning requires the first-pass acquisition manifest")
    validation = validate_acquisition_manifest(manifest)
    if not validation["ok"]:
        raise AcquisitionManifestError("Invalid first-pass manifest: " + "; ".join(validation["errors"]))
    supported_mask = payload.get("supported_mask")
    expected_mask = payload.get("expected_mask")
    if supported_mask is not None or expected_mask is not None:
        if supported_mask is None or expected_mask is None:
            raise ValueError("adaptive raster planning requires both supported_mask and expected_mask")
        import numpy as np

        from .evidence.planner_v2 import plan_corrective_flight
        from .infill_planning import AcquisitionAuthorization, AcquisitionEvidence

        levels = list(manifest["levels"])
        detail = levels[-1]
        corrective = plan_corrective_flight(
            np.asarray(supported_mask, dtype=bool),
            np.asarray(expected_mask, dtype=bool),
            geotransform=payload.get("geotransform") or (),
            epsg=int(payload.get("epsg") or 0),
            acquisition=AcquisitionEvidence(
                footprint_width_m=float(detail["footprint_width_m"]),
                footprint_height_m=float(detail["footprint_height_m"]),
                forward_overlap=float(detail["forward_overlap"]),
                side_overlap=float(detail["side_overlap"]),
                requested_speed_mps=float(manifest["request"]["speed_mps"]),
                minimum_capture_interval_s=max(
                    0.1,
                    float(detail["trigger_spacing_m"]) / max(0.1, float(manifest["request"]["speed_mps"])),
                ),
                nominal_flight_time_min=float(manifest["request"]["nominal_flight_time_min"]),
                battery_reserve_fraction=float(manifest["request"]["battery_reserve_fraction"]),
                minimum_consensus_views=int(manifest["criteria"]["minimum_total_views"]),
                camera_name=str(manifest["camera"]["name"]),
                provenance="bound first-pass acquisition manifest and rapid reconstruction evidence",
            ),
            authorization=AcquisitionAuthorization(
                classification=str(authorization["classification"]),
                software_recovery_exhausted=bool(authorization["software_recovery_exhausted"]),
                evidence_sha256=str(authorization["evidence_sha256"]),
                evidence_window_indexes=tuple(int(value) for value in authorization.get("evidence_window_indexes") or ()),
                policy_version=str(authorization.get("policy_version") or "dronestrata.recovery-policy/2.0.0"),
            ),
        )
        return {
            "ok": corrective.get("status") in {"plan_required", "not_required"},
            "schema": ADAPTIVE_PLAN_SCHEMA,
            "status": corrective.get("status"),
            "created_at": _utc_now(),
            "source_manifest_sha256": manifest["integrity"]["sha256"],
            "authorization": authorization,
            "planner": "existing calibrated corrective-flight planner v2",
            "corrective_plan": corrective,
            "estimate": corrective.get("estimate") or {},
            "execution": corrective.get("execution") or {
                "automatic_aircraft_control": False,
                "exportable": False,
            },
            "quality_policy": "Existing QA thresholds remain unchanged; only evidence-limited cells are eligible.",
        }

    regions_raw = payload.get("regions") or []
    if not isinstance(regions_raw, Sequence) or isinstance(regions_raw, (str, bytes)):
        raise ValueError("regions must be a list of acquisition-limited QA regions")
    regions: list[dict[str, Any]] = []
    for index, raw in enumerate(regions_raw):
        if not isinstance(raw, Mapping):
            continue
        if str(raw.get("deficit_class") or "") != "evidence_limited":
            continue
        center = raw.get("center")
        if not isinstance(center, Mapping):
            continue
        regions.append({
            **dict(raw),
            "id": str(raw.get("id") or f"region-{index + 1:03d}"),
            "center": {
                "lat": _finite_number(center.get("lat"), f"regions[{index}].center.lat", minimum=-90, maximum=90),
                "lon": _finite_number(center.get("lon"), f"regions[{index}].center.lon", minimum=-180, maximum=180),
            },
            "length_m": _finite_number(raw.get("length_m", 20.0), f"regions[{index}].length_m", minimum=1.0),
            "width_m": _finite_number(raw.get("width_m", 20.0), f"regions[{index}].width_m", minimum=1.0),
        })
    if not regions:
        return {
            "ok": True,
            "schema": ADAPTIVE_PLAN_SCHEMA,
            "status": "not_required",
            "authorization": authorization,
            "additional_observations": [],
            "estimate": {"additional_photos": 0, "flight_distance_m": 0.0},
            "automatic_aircraft_control": False,
        }

    levels = list(manifest["levels"])
    detail = levels[-1]
    altitude = float(detail["altitude_m"])
    footprint_width = float(detail["footprint_width_m"])
    footprint_height = float(detail["footprint_height_m"])
    trigger = max(1.0, float(detail["trigger_spacing_m"]))
    base_heading = float(manifest["selected_design"]["base_heading_deg"])
    additions: list[dict[str, Any]] = []
    for region in sorted(regions, key=lambda item: str(item["id"])):
        boundary = bool(region.get("boundary"))
        view_count = int(region.get("view_count") or 0)
        angle = float(region.get("triangulation_angle_deg") or 0.0)
        uncertainty = float(region.get("surface_uncertainty_cm") or 0.0)
        elongated = float(region["length_m"]) >= 2.5 * float(region["width_m"])
        if boundary:
            action = "boundary_oblique_pair"
            count = 2
            heading = (base_heading + 90.0) % 180.0
            pitch = -65.0
        elif view_count < 2 and elongated:
            action = "perpendicular_tie_strip"
            count = max(3, int(math.ceil(float(region["length_m"]) / trigger)) + 1)
            heading = (float(region.get("axis_heading_deg", base_heading)) + 90.0) % 180.0
            pitch = -90.0
        elif angle < 3.0 or uncertainty > 4.0 * float(manifest["request"]["target_gsd_cm_px"]):
            action = "convergent_oblique_pair"
            count = 2
            heading = float(region.get("axis_heading_deg", base_heading)) % 180.0
            pitch = -65.0
        else:
            action = "local_stereo_pair"
            count = 2
            heading = (base_heading + 90.0) % 180.0
            pitch = -90.0
        additions.append({
            "action_id": f"A{len(additions) + 1:03d}",
            "region_id": region["id"],
            "action": action,
            "center": region["center"],
            "altitude_m": altitude,
            "heading_deg": heading,
            "gimbal_pitch_deg": pitch,
            "additional_photos": count,
            "tie_in_buffer_m": max(footprint_height * 0.35, 3.0 * trigger),
            "reason": "minimum measured-ray addition selected from preliminary reconstruction evidence",
        })
    # Merge identical actions whose centers lie within one footprint.  This is
    # a deterministic set-cover approximation and prevents per-cell oversampling.
    origin = _origin([item["center"] for item in regions])
    kept: list[dict[str, Any]] = []
    for action in additions:
        point = _project(action["center"], origin)
        duplicate = None
        for existing in kept:
            other = _project(existing["center"], origin)
            if action["action"] == existing["action"] and math.hypot(point.x - other.x, point.y - other.y) <= 0.5 * footprint_width:
                duplicate = existing
                break
        if duplicate is None:
            kept.append(action)
        else:
            duplicate.setdefault("covered_region_ids", [duplicate["region_id"]]).append(action["region_id"])
            duplicate["additional_photos"] = max(int(duplicate["additional_photos"]), int(action["additional_photos"]))
    total_photos = sum(int(item["additional_photos"]) for item in kept)
    distance = sum(float(item["tie_in_buffer_m"]) * 2.0 + max(0, int(item["additional_photos"]) - 1) * trigger for item in kept)
    return {
        "ok": True,
        "schema": ADAPTIVE_PLAN_SCHEMA,
        "status": "plan_required",
        "created_at": _utc_now(),
        "source_manifest_sha256": manifest["integrity"]["sha256"],
        "authorization": authorization,
        "objective": "minimum local measured observations covering all authorized acquisition-limited regions",
        "additional_observations": kept,
        "estimate": {
            "additional_photos": total_photos,
            "flight_distance_m": distance,
            "uniform_refly_avoided": True,
        },
        "execution": {
            "automatic_aircraft_control": False,
            "exportable": False,
            "next_step": "convert reviewed actions through the existing calibrated corrective-flight exporter",
        },
        "excluded_region_count": len(regions_raw) - len(regions),
        "quality_policy": "Existing QA thresholds remain unchanged; this plan only adds evidence.",
    }


def _simulation_summary(
    label: str,
    candidate: Mapping[str, Any],
    *,
    estimated_image_size_mb: float,
    plan_arm: Mapping[str, Any],
) -> dict[str, Any]:
    simulation = candidate["simulation"]
    return {
        "arm": label,
        "plan_arm": dict(plan_arm),
        "photograph_count": len(candidate["images"]),
        "level_count": len(candidate["levels"]),
        "flight_distance_m": float(candidate["distance_m"]),
        "storage_mb": len(candidate["images"]) * estimated_image_size_mb,
        "match_pair_count": len(simulation["pairs"]),
        "registration_proxy": simulation["graph"]["edge_dropout_largest_component_fraction_mean"],
        "graph_connected": simulation["graph"]["connected"],
        "dsm_completeness_proxy": simulation["coverage"]["fine_geometry_authoritative_fraction"],
        "finest_level_two_view_fraction": simulation["coverage"]["finest_level_two_view_fraction"],
        "predicted_hole_fraction": 1.0 - simulation["coverage"]["any_measured_view_fraction"],
        "fine_support_fraction": simulation["coverage"]["fine_view_fraction"],
        "two_view_support_fraction": simulation["coverage"]["two_view_fraction"],
        "three_view_support_fraction": simulation["coverage"]["three_view_fraction"],
        "boundary_two_view_fraction": simulation["coverage"]["boundary_two_view_fraction"],
        "median_triangulation_angle_deg": simulation["geometry"]["median_maximum_triangulation_angle_deg"],
        "p10_triangulation_angle_deg": simulation["geometry"]["p10_maximum_triangulation_angle_deg"],
        "effective_geometry_uncertainty_proxy_cm_p90": simulation["geometry"]["p90_surface_uncertainty_proxy_cm"],
        "runtime_proxy_units": len(candidate["images"]) + 0.35 * len(simulation["pairs"]),
        **(
            {"control_construction": deepcopy(candidate["control_construction"])}
            if candidate.get("control_construction") is not None else {}
        ),
        "measured_reconstruction_metrics": {
            "pose_error": None,
            "dsm_error": None,
            "orthomosaic_displacement": None,
            "seam_score": None,
            "runtime_seconds": None,
            "peak_memory_bytes": None,
            "status": "requires controlled reconstruction benchmark",
        },
    }


def simulate_acquisition_ablation(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Run reproducible acquisition-geometry ablations without claiming map QA."""

    optimized_result = optimize_acquisition(payload)
    if not optimized_result["ok"]:
        return {
            "ok": False,
            "schema": ACQUISITION_SIMULATION_SCHEMA,
            "status": "optimizer_infeasible",
            "optimizer": optimized_result,
        }
    manifest = optimized_result["manifest"]
    request = _normalise_request(payload)
    camera: _Camera = request["camera"]
    origin = _origin(request["polygon"])
    polygon_xy = [_project(point, origin) for point in request["polygon"]]
    cells, cell_spacing = _sample_cells(polygon_xy, requested=int(request["simulation_cells"]))
    relief = float(request["terrain_relief_m"]) + float(request["canopy_relief_m"])
    _, altitude_options, _ = _altitude_options(request, camera)
    fine = altitude_options[0][-1]
    heading = float(manifest["selected_design"]["base_heading_deg"])
    criteria = _tier_criteria(str(request["tier"]), relief_ratio=relief / max(1.0, fine))
    guard = max(cell_spacing, 0.04 * fine * camera.sensor_width_mm / camera.focal_length_mm)

    def build(
        altitudes: Sequence[float],
        forward: float,
        side: float,
        phase: float = 0.0,
        obliques: int = 0,
        guard_band: float | None = None,
    ) -> dict[str, Any]:
        return _candidate_network(
            camera=camera,
            polygon=polygon_xy,
            cells=cells,
            altitudes_descending=altitudes,
            heading_deg=heading,
            forward_overlap=forward,
            side_overlap=side,
            guard_band_m=guard if guard_band is None else guard_band,
            phase=phase,
            oblique_count=obliques,
            target_gsd_cm_px=float(request["target_gsd_cm_px"]),
            criteria=criteria,
            matchability=float(request["matchability"]),
        )

    def rebuild_from_design(design: Mapping[str, Any]) -> dict[str, Any]:
        """Reproduce the exact selected network for non-lattice families.

        Greedy and pruned constructions are deterministic in their recorded
        design parameters, so the optimized arm re-derives the same images the
        manifest binds instead of approximating them with a lattice rebuild.
        """

        family = str(design.get("family") or "lattice")
        if family == "pruned":
            source_design = dict(design)
            source_design["family"] = str(design.get("pruned_from_family") or "lattice")
            source = rebuild_from_design(source_design)
            pruned = _pruned_variant(
                source,
                cells=cells,
                target_gsd_cm_px=float(request["target_gsd_cm_px"]),
                criteria=criteria,
                matchability=float(request["matchability"]),
            )
            return pruned if pruned is not None else source
        if family == "greedy_information_gain":
            return _greedy_information_gain_candidate(
                camera=camera,
                polygon=polygon_xy,
                cells=cells,
                altitude_m=float(design["altitudes_m"][-1]),
                heading_deg=float(design["base_heading_deg"]),
                guard_band_m=float(design["guard_band_m"]),
                target_gsd_cm_px=float(request["target_gsd_cm_px"]),
                criteria=criteria,
                matchability=float(request["matchability"]),
                seed_forward=float(design["detail_forward_overlap"]),
                seed_side=float(design["detail_side_overlap"]),
                pool_forward=float(design["pool_forward_overlap"]),
                pool_side=float(design["pool_side_overlap"]),
            )
        # Only reached as a pruned source: use the recorded guard band so the
        # deterministic prune replays over the exact optimizer-time lattice.
        return build(
            design["altitudes_m"],
            float(design["detail_forward_overlap"]),
            float(design["detail_side_overlap"]),
            float(design["phase_fraction"]),
            int(design["oblique_tie_count"]),
            guard_band=float(design["guard_band_m"]),
        )

    selected_family = str(manifest["selected_design"].get("family") or "lattice")
    if selected_family == "lattice":
        optimized_candidate = build(
            manifest["selected_design"]["altitudes_m"],
            float(manifest["selected_design"]["detail_forward_overlap"]),
            float(manifest["selected_design"]["detail_side_overlap"]),
            float(manifest["selected_design"]["phase_fraction"]),
            int(manifest["selected_design"]["oblique_tie_count"]),
        )
    else:
        optimized_candidate = rebuild_from_design(manifest["selected_design"])
    conventional = build((fine,), 0.85, 0.80)
    sparse = build((fine,), 0.48, 0.38)
    detailed_60 = build((fine,), 0.60, 0.60)
    fixed_altitudes = tuple(sorted({fine, min(float(request["effective_max_altitude_m"]), fine * 1.8), min(float(request["effective_max_altitude_m"]), fine * 2.8)}, reverse=True))
    fixed_multiscale = build(fixed_altitudes, 0.60, 0.60)
    multiscale_ties = build(fixed_altitudes, 0.60, 0.60, 0.0, 4)
    # Conservative hierarchy: the fine lattice is densified by extending the
    # guard band roughly one line/trigger step outside the AOI, approximating
    # the plan's 41-image-class guard-band flight under the altitude ceiling.
    fine_footprint_width_m = fine * camera.sensor_width_mm / camera.focal_length_mm
    conservative_multiscale = build(
        fixed_altitudes,
        0.60,
        0.60,
        0.0,
        4,
        guard_band=guard + 0.4 * fine_footprint_width_m,
    )
    target_count = len(optimized_candidate["images"])
    control_overlaps = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90, 0.94)
    exact_control_specs: list[tuple[float, float, float]] = []
    larger_control_specs: list[tuple[int, float, float, float]] = []
    # Count candidate lattices without running graph/ray simulation for every
    # overlap combination.  Only exact-budget designs (or the nearest larger
    # fallback) receive the full evidence simulation below.
    for forward, side, phase in itertools.product(control_overlaps, control_overlaps, (0.0, 0.5)):
        lattice_images, _ = _level_images(
            camera=camera,
            polygon=polygon_xy,
            cells=cells,
            level_id="L00",
            level_index=0,
            altitude_m=fine,
            heading_deg=heading,
            forward_overlap=forward,
            side_overlap=side,
            guard_band_m=guard,
            phase=phase,
        )
        lattice_count = len(lattice_images)
        if lattice_count == target_count:
            exact_control_specs.append((forward, side, phase))
        elif lattice_count > target_count:
            larger_control_specs.append((lattice_count, forward, side, phase))

    def control_quality(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
        simulation = candidate["simulation"]
        passed_checks = sum(bool(check["passed"]) for check in candidate["checks"])
        return (
            passed_checks,
            float(simulation["coverage"]["fine_geometry_authoritative_fraction"]),
            float(simulation["coverage"]["boundary_two_view_fraction"]),
            float(simulation["graph"]["edge_dropout_largest_component_fraction_mean"]),
            float(simulation["geometry"]["p10_maximum_triangulation_angle_deg"]),
            -float(candidate["distance_m"]),
        )

    if exact_control_specs:
        exact_controls = [
            (build((fine,), forward, side, phase), (forward, side, phase))
            for forward, side, phase in exact_control_specs
        ]
        equal_control, selected_spec = max(exact_controls, key=lambda item: control_quality(item[0]))
        equal_control["control_construction"] = {
            "method": "best_systematic_single_scale_lattice_at_exact_optimized_photo_budget",
            "target_photo_count": target_count,
            "candidate_count": len(exact_controls),
            "selected_forward_overlap": selected_spec[0],
            "selected_side_overlap": selected_spec[1],
            "selected_phase_fraction": selected_spec[2],
        }
    else:
        if not larger_control_specs:
            raise RuntimeError(
                "Could not construct a single-scale control at the optimized photograph budget"
            )
        source_count, source_forward, source_side, source_phase = min(
            larger_control_specs,
            key=lambda item: (item[0], abs(item[1] - item[2]), item[1], item[2], item[3]),
        )
        source = build((fine,), source_forward, source_side, source_phase)
        if target_count == 1:
            selected_indexes = [source_count // 2]
        else:
            selected_indexes = [
                round(index * (source_count - 1) / (target_count - 1))
                for index in range(target_count)
            ]
        equal_images = [deepcopy(source["images"][index]) for index in selected_indexes]
        equal_level_ids = [str(level["level_id"]) for level in source["levels"]]
        _assign_identifiers(equal_images, equal_level_ids)
        equal_simulation = _simulate(
            images=equal_images,
            cells=cells,
            fine_level_id=equal_level_ids[-1],
            target_gsd_cm_px=float(request["target_gsd_cm_px"]),
            geometry_gsd_factor=float(criteria["geometry_gsd_factor"]),
            matchability=float(request["matchability"]),
        )
        equal_control = {
            "images": equal_images,
            "levels": deepcopy(source["levels"]),
            "simulation": equal_simulation,
            "checks": _evaluate(equal_simulation, criteria)[1],
            "distance_m": _path_distance(equal_images),
            "control_construction": {
                "method": "deterministic_space_filling_subset_of_nearest_larger_single_scale_lattice",
                "target_photo_count": target_count,
                "source_photo_count": source_count,
                "source_forward_overlap": source_forward,
                "source_side_overlap": source_side,
                "source_phase_fraction": source_phase,
            },
        }

    # Adaptive add-back starts from the detailed-only sparse arm and greedily
    # adds conventional observations that cover the most currently deficient
    # cells.  This is a planning upper bound, not a reconstruction result.
    level_ids = [str(level["level_id"]) for level in sparse["levels"]]
    adaptive_images, additions = _greedy_add_back_images(
        base_images=sparse["images"],
        pool_images=conventional["images"],
        level_ids=level_ids,
        cells=cells,
        target_gsd_cm_px=float(request["target_gsd_cm_px"]),
        criteria=criteria,
        matchability=float(request["matchability"]),
    )
    adaptive_sim = _simulate(
        images=adaptive_images,
        cells=cells,
        fine_level_id=level_ids[-1],
        target_gsd_cm_px=float(request["target_gsd_cm_px"]),
        geometry_gsd_factor=float(criteria["geometry_gsd_factor"]),
        matchability=float(request["matchability"]),
    )
    adaptive_candidate = {
        "images": adaptive_images,
        "levels": sparse["levels"],
        "simulation": adaptive_sim,
        "distance_m": _path_distance(adaptive_images),
    }
    image_size_mb = float(request["estimated_image_size_mb"])
    arms = [
        _simulation_summary(
            "conventional_high_overlap_baseline",
            conventional,
            estimated_image_size_mb=image_size_mb,
            plan_arm={"id": "arm_1_conventional_high_overlap_baseline", "description": "single-scale ~85/80 nadir lattice baseline"},
        ),
        _simulation_summary(
            "equal_image_count_single_scale_control",
            equal_control,
            estimated_image_size_mb=image_size_mb,
            plan_arm={"id": "arm_5_equal_count_single_altitude_control", "description": "single-altitude control at the optimizer's exact photograph budget"},
        ),
        _simulation_summary(
            "detailed_only_sparse",
            sparse,
            estimated_image_size_mb=image_size_mb,
            plan_arm={
                "id": "arm_2_detailed_only",
                "description": "detailed-only sparse lattice",
                "deviation": "48/38 overlap, sparser than the plan's ~60/60 arm 2; the compliant arm is detailed_only_60",
            },
        ),
        _simulation_summary(
            "detailed_only_60",
            detailed_60,
            estimated_image_size_mb=image_size_mb,
            plan_arm={"id": "arm_2_detailed_only", "description": "detailed-only lattice at ~60/60 overlap"},
        ),
        _simulation_summary(
            "fixed_multiscale_60_percent",
            fixed_multiscale,
            estimated_image_size_mb=image_size_mb,
            plan_arm={"id": "arm_3_fixed_multiscale_nadir", "description": "fixed multiscale hierarchy at 60/60, all nadir"},
        ),
        _simulation_summary(
            "multiscale_oblique_ties",
            multiscale_ties,
            estimated_image_size_mb=image_size_mb,
            plan_arm={"id": "arm_4_multiscale_plus_oblique_ties", "description": "fixed 60/60 multiscale hierarchy plus 4 oblique ties; the plan's preferred first field design"},
        ),
        _simulation_summary(
            "conservative_multiscale",
            conservative_multiscale,
            estimated_image_size_mb=image_size_mb,
            plan_arm={
                "id": "arm_8_conservative_multiscale_guard_band",
                "description": "41-image-class conservative hierarchy: denser fine grid via an extended guard band, upper levels, and oblique ties, approximated under the altitude ceiling",
            },
        ),
        _simulation_summary(
            "optimized",
            optimized_candidate,
            estimated_image_size_mb=image_size_mb,
            plan_arm={"id": "optimizer", "description": "information-constrained minimum-observation optimizer output"},
        ),
        _simulation_summary(
            "adaptive_add_back",
            adaptive_candidate,
            estimated_image_size_mb=image_size_mb,
            plan_arm={"id": "arm_6_adaptive_add_back", "description": "sparse detailed start plus greedy evidence-driven add-back"},
        ),
    ]
    arms[-1]["additional_photos_over_sparse"] = additions
    report: dict[str, Any] = {
        "ok": True,
        "schema": ACQUISITION_SIMULATION_SCHEMA,
        "optimizer_version": OPTIMIZER_VERSION,
        "created_at": str(request["created_at"]),
        "seed": 17_031,
        "status": "geometry_simulation_complete",
        "semantics": (
            "Coverage, graph, triangulation, uncertainty, storage, and flight metrics are planning proxies. "
            "Pose/DSM/orthomosaic/seam/runtime/memory accuracy requires the controlled engine benchmark."
        ),
        "request_sha256": hashlib.sha256(_canonical_json(dict(payload))).hexdigest(),
        "optimized_manifest_sha256": manifest["integrity"]["sha256"],
        "arms": arms,
        "required_empirical_metrics": [
            "registered image ratio and components",
            "camera pose error against checkpoints/reference",
            "triangulation-angle distribution from accepted tracks",
            "DSM completeness and vertical error",
            "orthomosaic displacement, seams, and holes",
            "effective geometry/texture resolution",
            "wall runtime, peak memory, storage, flight distance, and photograph count",
        ],
    }
    report["integrity"] = {"algorithm": "sha256", "sha256": _digest_payload(report, omit={"integrity"})}
    return report


def _read_cli_json(path: str) -> Mapping[str, Any]:
    payload = sys.stdin.read() if path == "-" else Path(path).expanduser().read_text(encoding="utf-8")
    parsed = json.loads(payload)
    if not isinstance(parsed, Mapping):
        raise ValueError("input JSON must be an object")
    return parsed


def _emit_cli_json(document: Mapping[str, Any], output: str) -> None:
    encoded = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output == "-":
        sys.stdout.write(encoded)
        return
    target = Path(output).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(encoded, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Reproducible command-line entry point for planning and audit tooling."""

    parser = argparse.ArgumentParser(prog="python -m dronestrata.acquisition")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("optimize", "simulate", "adaptive", "validate"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("input", help="JSON object path, or - for stdin")
        subparser.add_argument("--output", "-o", default="-", help="JSON output path (default: stdout)")
    bind_parser = subparsers.add_parser("bind")
    bind_parser.add_argument("input", help="acquisition manifest JSON path, or - for stdin")
    bind_parser.add_argument("captured_filenames", nargs="+", help="captured basenames in chronological order")
    bind_parser.add_argument("--output", "-o", default="-", help="JSON output path (default: stdout)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        source = _read_cli_json(args.input)
        if args.command == "optimize":
            result = optimize_acquisition(source)
        elif args.command == "simulate":
            result = simulate_acquisition_ablation(source)
        elif args.command == "adaptive":
            result = plan_adaptive_acquisition(source)
        elif args.command == "validate":
            manifest = source.get("manifest", source)
            if not isinstance(manifest, Mapping):
                raise ValueError("manifest must be a JSON object")
            result = validate_acquisition_manifest(manifest)
        else:
            # Accept either a bare manifest or the optimize output wrapper.
            manifest = source.get("manifest", source)
            if not isinstance(manifest, Mapping):
                raise ValueError("manifest must be a JSON object")
            result = bind_acquisition_manifest(manifest, args.captured_filenames)
        _emit_cli_json(result, args.output)
        return 0 if result.get("ok", True) else 2
    except (AcquisitionManifestError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True) + "\n")
        return 2


__all__ = [
    "ACQUISITION_BINDING_SCHEMA",
    "ACQUISITION_MANIFEST_SCHEMA",
    "ACQUISITION_REQUEST_SCHEMA",
    "ACQUISITION_SIMULATION_SCHEMA",
    "ADAPTIVE_PLAN_SCHEMA",
    "DEFAULT_MAX_MISSION_DISTANCE_M",
    "HARD_ALTITUDE_CEILING_M",
    "AcquisitionManifestError",
    "bind_acquisition_manifest",
    "optimize_acquisition",
    "plan_adaptive_acquisition",
    "simulate_acquisition_ablation",
    "validate_acquisition_manifest",
]


if __name__ == "__main__":
    raise SystemExit(main())
