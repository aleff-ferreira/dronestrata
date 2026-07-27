# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import math
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

from PIL import Image, ImageFilter, ImageStat

from .paths import LEGACY_MISSION_ROOT
from .photo_map_engine import list_images, natural_key

if str(LEGACY_MISSION_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_MISSION_ROOT))

from mission_planner.mission_io import mission_from_dict  # noqa: E402
from mission_planner.models import MissionPlan, Point  # noqa: E402


@dataclass(frozen=True)
class PhotoPoint:
    name: str
    lat: float | None = None
    lon: float | None = None
    altitude_m: float | None = None
    # ``altitude_m`` is retained for API compatibility, but every point now
    # declares its reference. Drone GPSAltitude is an absolute elevation and
    # must never be reused as a relative-to-takeoff mission height.
    altitude_reference: str = "unknown"
    relative_altitude_m: float | None = None
    absolute_altitude_m: float | None = None
    captured_at: str | None = None
    sequence: int | None = None
    brightness: float | None = None
    edge_score: float | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GapCandidate:
    kind: str
    label: str
    lat: float
    lon: float
    altitude_m: float | None
    severity: str
    reason: str
    altitude_source: str | None = None
    source: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _distance_m(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    radius = 6_371_000.0
    phi1 = math.radians(a_lat)
    phi2 = math.radians(b_lat)
    dphi = math.radians(b_lat - a_lat)
    dlambda = math.radians(b_lon - a_lon)
    h = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.atan2(math.sqrt(h), math.sqrt(1 - h))


def _midpoint(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> tuple[float, float]:
    return ((a_lat + b_lat) / 2.0, (a_lon + b_lon) / 2.0)


def _num(value: Any) -> float | None:
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            return float(value.numerator) / float(value.denominator)
        if hasattr(value, "num") and hasattr(value, "den"):
            return float(value.num) / float(value.den)
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1])
        if isinstance(value, str) and "/" in value:
            top, bottom = value.split("/", 1)
            return float(top) / float(bottom)
        return float(value)
    except Exception:
        return None


def _dms_to_decimal(values: Any, ref: Any) -> float | None:
    if not values or len(values) < 3:
        return None
    deg = _num(values[0])
    minute = _num(values[1])
    second = _num(values[2])
    if deg is None or minute is None or second is None:
        return None
    decimal = deg + (minute / 60.0) + (second / 3600.0)
    if str(ref).upper().startswith(("S", "W")):
        decimal *= -1.0
    return decimal


def _photo_sequence(name: str) -> int | None:
    digits = "".join(ch if ch.isdigit() else " " for ch in Path(name).stem).split()
    if not digits:
        return None
    try:
        return int(digits[-1])
    except ValueError:
        return None


def _parse_capture_time(value: Any) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).isoformat()
        except ValueError:
            continue
    return None


def _tag_payload(tag: Any) -> Any:
    return getattr(tag, "values", tag)


def _first_tag_value(tag: Any) -> Any:
    value = _tag_payload(tag)
    if isinstance(value, list) and value:
        return value[0]
    return value


def _extract_dji_xmp_metadata(path: Path) -> dict[str, float | None]:
    """Read DJI's XMP altitude fields without confusing their references.

    DJI writes ``RelativeAltitude`` and ``AbsoluteAltitude`` in an APP1 XMP
    packet. ElementTree handles both attribute and element encodings and keeps
    this parser independent from a specific namespace URI or camera model.
    """

    try:
        with path.open("rb") as handle:
            data = handle.read(2 * 1024 * 1024)
    except OSError:
        return {"relative_altitude_m": None, "absolute_altitude_m": None}

    start = data.find(b"<x:xmpmeta")
    closing = b"</x:xmpmeta>"
    if start < 0:
        start = data.find(b"<xmpmeta")
        closing = b"</xmpmeta>"
    if start < 0:
        return {"relative_altitude_m": None, "absolute_altitude_m": None}
    end = data.find(closing, start)
    if end < 0:
        return {"relative_altitude_m": None, "absolute_altitude_m": None}

    try:
        root = ET.fromstring(data[start : end + len(closing)])
    except ET.ParseError:
        return {"relative_altitude_m": None, "absolute_altitude_m": None}

    values: dict[str, float | None] = {
        "relative_altitude_m": None,
        "absolute_altitude_m": None,
    }

    def local_name(value: str) -> str:
        return value.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower()

    for element in root.iter():
        candidates = list(element.attrib.items())
        if element.text:
            candidates.append((element.tag, element.text))
        for key, raw in candidates:
            name = local_name(str(key))
            if name not in {"relativealtitude", "absolutealtitude"}:
                continue
            parsed = _num(str(raw).strip().lstrip("+"))
            if parsed is None or not math.isfinite(parsed):
                continue
            output_key = "relative_altitude_m" if name == "relativealtitude" else "absolute_altitude_m"
            values[output_key] = parsed
    return values


def _extract_exifread_metadata(path: Path) -> dict[str, Any]:
    tags: dict[str, Any] = {}
    try:
        import exifread

        with path.open("rb") as handle:
            tags = exifread.process_file(handle, details=False, strict=False)
    except Exception:
        pass
    lat = _dms_to_decimal(_tag_payload(tags.get("GPS GPSLatitude")), _tag_payload(tags.get("GPS GPSLatitudeRef")))
    lon = _dms_to_decimal(_tag_payload(tags.get("GPS GPSLongitude")), _tag_payload(tags.get("GPS GPSLongitudeRef")))
    altitude = _num(_first_tag_value(tags.get("GPS GPSAltitude")))
    altitude_ref = _num(_first_tag_value(tags.get("GPS GPSAltitudeRef")))
    if altitude_ref == 1 and altitude is not None:
        altitude *= -1.0
    captured_at = _parse_capture_time(_tag_payload(tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")))
    xmp = _extract_dji_xmp_metadata(path)
    absolute_altitude = xmp.get("absolute_altitude_m")
    if absolute_altitude is None:
        absolute_altitude = altitude
    relative_altitude = xmp.get("relative_altitude_m")
    return {
        "lat": lat,
        "lon": lon,
        "altitude_m": relative_altitude if relative_altitude is not None else absolute_altitude,
        "altitude_reference": "relative_xmp" if relative_altitude is not None else "absolute_gps",
        "relative_altitude_m": relative_altitude,
        "absolute_altitude_m": absolute_altitude,
        "captured_at": captured_at,
    }


def _extract_photo_point(path: Path, *, include_quality: bool = True) -> PhotoPoint:
    if not include_quality:
        metadata = _extract_exifread_metadata(path)
        return PhotoPoint(
            name=path.name,
            lat=metadata.get("lat"),
            lon=metadata.get("lon"),
            altitude_m=metadata.get("altitude_m"),
            altitude_reference=str(metadata.get("altitude_reference") or "unknown"),
            relative_altitude_m=metadata.get("relative_altitude_m"),
            absolute_altitude_m=metadata.get("absolute_altitude_m"),
            captured_at=metadata.get("captured_at"),
            sequence=_photo_sequence(path.name),
            brightness=None,
            edge_score=None,
        )
    lat = lon = altitude = brightness = edge_score = None
    relative_altitude = absolute_altitude = None
    altitude_reference = "unknown"
    captured_at = None
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            # GPS and DateTimeOriginal live in sub-IFDs; exif.get(34853) would
            # only return the raw IFD offset, not the tag mapping.
            gps = exif.get_ifd(34853) if exif else {}
            lat = _dms_to_decimal(gps.get(2), gps.get(1)) if gps else None
            lon = _dms_to_decimal(gps.get(4), gps.get(3)) if gps else None
            absolute_altitude = _num(gps.get(6)) if gps else None
            alt_ref = gps.get(5, 0) if gps else 0
            if isinstance(alt_ref, (bytes, bytearray)):
                alt_ref = alt_ref[0] if alt_ref else 0
            if _num(alt_ref) == 1 and absolute_altitude is not None:
                absolute_altitude *= -1.0
            exif_ifd = exif.get_ifd(0x8769) if exif else {}
            captured_at = _parse_capture_time(exif_ifd.get(36867) or exif.get(306)) if exif else None
            if include_quality:
                small = img.convert("L")
                small.thumbnail((220, 220))
                brightness = round(float(ImageStat.Stat(small).mean[0]), 2)
                edges = small.filter(ImageFilter.FIND_EDGES)
                edge_score = round(float(ImageStat.Stat(edges).mean[0]), 2)
    except Exception:
        pass
    xmp = _extract_dji_xmp_metadata(path)
    relative_altitude = xmp.get("relative_altitude_m")
    if xmp.get("absolute_altitude_m") is not None:
        absolute_altitude = xmp.get("absolute_altitude_m")
    if lat is None or lon is None or absolute_altitude is None or relative_altitude is None or captured_at is None:
        fallback = _extract_exifread_metadata(path)
        lat = lat if lat is not None else fallback.get("lat")
        lon = lon if lon is not None else fallback.get("lon")
        relative_altitude = relative_altitude if relative_altitude is not None else fallback.get("relative_altitude_m")
        absolute_altitude = absolute_altitude if absolute_altitude is not None else fallback.get("absolute_altitude_m")
        captured_at = captured_at if captured_at is not None else fallback.get("captured_at")
    if relative_altitude is not None:
        altitude = relative_altitude
        altitude_reference = "relative_xmp"
    elif absolute_altitude is not None:
        altitude = absolute_altitude
        altitude_reference = "absolute_gps"
    return PhotoPoint(
        name=path.name,
        lat=lat,
        lon=lon,
        altitude_m=altitude,
        altitude_reference=altitude_reference,
        relative_altitude_m=relative_altitude,
        absolute_altitude_m=absolute_altitude,
        captured_at=captured_at,
        sequence=_photo_sequence(path.name),
        brightness=brightness,
        edge_score=edge_score,
    )


def extract_photo_points(folder: str | Path, *, quality_sample: int = 48) -> list[PhotoPoint]:
    root = Path(folder).expanduser()
    names = list_images(root)
    return [_extract_photo_point(root / name, include_quality=index < quality_sample) for index, name in enumerate(names)]


def _sorted_points(points: Sequence[PhotoPoint]) -> list[PhotoPoint]:
    return sorted(points, key=lambda item: (item.captured_at or "", item.sequence if item.sequence is not None else 10**12, natural_key(item.name)))


def _gps_points(points: Sequence[PhotoPoint]) -> list[PhotoPoint]:
    return [point for point in points if point.lat is not None and point.lon is not None]


def _time_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _path_gaps(points: Sequence[PhotoPoint]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gps = _sorted_points(_gps_points(points))
    if len(gps) < 2:
        return [], {"status": "no_gps_path", "median_spacing_m": None, "max_spacing_m": None}
    distances: list[float] = []
    time_gaps: list[float] = []
    for left, right in zip(gps, gps[1:]):
        distances.append(_distance_m(float(left.lat), float(left.lon), float(right.lat), float(right.lon)))
        lt = _time_seconds(left.captured_at)
        rt = _time_seconds(right.captured_at)
        if lt is not None and rt is not None and rt >= lt:
            time_gaps.append(rt - lt)
    med = median(distances) if distances else 0.0
    max_spacing = max(distances) if distances else 0.0
    threshold = max(65.0, med * 2.6)
    median_time = median(time_gaps) if time_gaps else None
    gaps: list[dict[str, Any]] = []
    for index, (left, right) in enumerate(zip(gps, gps[1:])):
        distance = distances[index]
        lt = _time_seconds(left.captured_at)
        rt = _time_seconds(right.captured_at)
        seconds = (rt - lt) if lt is not None and rt is not None and rt >= lt else None
        sequence_gap = None
        if left.sequence is not None and right.sequence is not None:
            sequence_gap = right.sequence - left.sequence
        spatial_gap = distance > threshold
        time_gap = median_time is not None and seconds is not None and seconds > max(180.0, median_time * 8) and distance > med * 1.5
        if spatial_gap or time_gap:
            mid_lat, mid_lon = _midpoint(float(left.lat), float(left.lon), float(right.lat), float(right.lon))
            gaps.append({
                "index": index,
                "from_image": left.name,
                "to_image": right.name,
                "distance_m": round(distance, 1),
                "time_gap_seconds": round(seconds, 1) if seconds is not None else None,
                "sequence_gap": sequence_gap,
                "midpoint": {"lat": round(mid_lat, 8), "lon": round(mid_lon, 8)},
                "reason": "Large spatial gap between consecutive geotagged photos.",
            })
    return gaps, {
        "status": "ok" if not gaps else "gaps_detected",
        "median_spacing_m": round(med, 1),
        "max_spacing_m": round(max_spacing, 1),
        "gap_threshold_m": round(threshold, 1),
    }


def _nearest_photo(point: Point, photos: Sequence[PhotoPoint]) -> tuple[PhotoPoint | None, float | None]:
    best: tuple[PhotoPoint | None, float | None] = (None, None)
    for photo in photos:
        if photo.lat is None or photo.lon is None:
            continue
        distance = _distance_m(point.lat, point.lon, float(photo.lat), float(photo.lon))
        if best[1] is None or distance < best[1]:
            best = (photo, distance)
    return best


def _photo_waypoints(mission: MissionPlan | None) -> list[tuple[int, Any]]:
    if mission is None:
        return []
    if any(waypoint.photo for waypoint in mission.waypoints):
        return [(index, waypoint) for index, waypoint in enumerate(mission.waypoints) if waypoint.photo]
    if mission.settings.capture_mode == "orthomosaic" and mission.settings.capture_method == "waypoint":
        return list(enumerate(mission.waypoints))
    return []


def _mission_matches(mission: MissionPlan | None, photos: Sequence[PhotoPoint], median_spacing_m: float | None) -> tuple[list[dict[str, Any]], list[GapCandidate], dict[str, Any]]:
    waypoints = _photo_waypoints(mission)
    gps_photos = _gps_points(photos)
    if not waypoints:
        return [], [], {"status": "no_mission", "expected_photo_waypoints": 0, "matched_photo_waypoints": 0}
    if not gps_photos:
        return [], [], {"status": "photos_not_geotagged", "expected_photo_waypoints": len(waypoints), "matched_photo_waypoints": 0}
    threshold = max(18.0, min(65.0, (median_spacing_m or 25.0) * 1.2))
    density_mismatch = len(gps_photos) > max(8, len(waypoints) * 4)
    matches: list[dict[str, Any]] = []
    retakes: list[GapCandidate] = []
    for index, waypoint in waypoints:
        photo, distance = _nearest_photo(waypoint.point, gps_photos)
        matched = distance is not None and distance <= threshold
        matches.append({
            "waypoint_index": index,
            "matched": bool(matched),
            "nearest_photo": photo.name if photo else None,
            "distance_m": round(distance, 1) if distance is not None else None,
            "threshold_m": round(threshold, 1),
            "lat": waypoint.point.lat,
            "lon": waypoint.point.lon,
        })
        if not matched and not density_mismatch:
            retakes.append(GapCandidate(
                kind="missing_waypoint_photo",
                label=f"Retake planned waypoint {index + 1}",
                lat=waypoint.point.lat,
                lon=waypoint.point.lon,
                altitude_m=waypoint.altitude_m,
                altitude_source="planned_mission_relative",
                severity="high",
                reason="No geotagged photo was found close to this planned photo waypoint.",
                source={"waypoint_index": index, "nearest_photo": photo.name if photo else None, "distance_m": round(distance, 1) if distance is not None else None},
            ))
    matched_count = sum(1 for item in matches if item["matched"])
    return matches, retakes, {
        "status": "density_mismatch_path_mode" if density_mismatch else "matched",
        "expected_photo_waypoints": len(waypoints),
        "matched_photo_waypoints": matched_count,
        "match_threshold_m": round(threshold, 1),
        "density_mismatch": density_mismatch,
        "message": (
            "The photo set is much denser than the planned waypoint list, so dronestrata evaluates GPS path coverage instead of requiring one photo per planned waypoint."
            if density_mismatch
            else "Photo waypoints were compared to nearest geotagged photos."
        ),
    }


def _quality(points: Sequence[PhotoPoint]) -> dict[str, Any]:
    brightness_values = [point.brightness for point in points if point.brightness is not None]
    edge_values = [point.edge_score for point in points if point.edge_score is not None]
    dark = sum(1 for value in brightness_values if value is not None and value < 35)
    bright = sum(1 for value in brightness_values if value is not None and value > 235)
    weak_edges = sum(1 for value in edge_values if value is not None and value < 3.5)
    sampled = max(len(brightness_values), len(edge_values))
    issues: list[str] = []
    if sampled and dark / sampled > 0.12:
        issues.append("Many sampled photos are very dark.")
    if sampled and bright / sampled > 0.12:
        issues.append("Many sampled photos are very bright or washed out.")
    if sampled and weak_edges / sampled > 0.18:
        issues.append("Many sampled photos have weak edge detail; check focus, motion blur, or low-texture scenes.")
    return {
        "sampled_images": sampled,
        "median_brightness": round(median(brightness_values), 1) if brightness_values else None,
        "median_edge_score": round(median(edge_values), 2) if edge_values else None,
        "dark_count": dark,
        "bright_count": bright,
        "weak_edge_count": weak_edges,
        "issues": issues,
    }


def _dedupe_candidates(candidates: Iterable[GapCandidate]) -> list[GapCandidate]:
    result: list[GapCandidate] = []
    seen: set[tuple[int, int, str]] = set()
    for candidate in candidates:
        key = (round(candidate.lat * 100000), round(candidate.lon * 100000), candidate.kind)
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
        if len(result) >= 80:
            break
    return result


def _retake_payload(
    mission: MissionPlan | None,
    candidates: Sequence[GapCandidate],
    *,
    altitude_decision: dict[str, Any],
) -> dict[str, Any] | None:
    if not candidates or any(candidate.altitude_m is None for candidate in candidates):
        return None
    if mission is not None:
        settings = mission.settings.to_json()
        settings["name"] = f"{settings.get('name') or 'mission'}_retake"
        settings["capture_mode"] = "orthomosaic"
        settings["capture_method"] = "waypoint"
        settings["trigger_mode"] = "waypoint"
        settings["manual_interval_required"] = False
        settings["altitude_m"] = float(candidates[0].altitude_m)
        speed = mission.settings.speed_mps
        gimbal = mission.settings.gimbal_pitch_deg
    else:
        settings = {
            "name": "dronestrata_retake_mission",
            "altitude_m": float(candidates[0].altitude_m),
            "speed_mps": 4.0,
            "rth_height_m": max(60.0, candidates[0].altitude_m + 20.0),
            "capture_mode": "orthomosaic",
            "capture_method": "waypoint",
            "trigger_mode": "waypoint",
            "manual_interval_required": False,
            "gimbal_pitch_deg": -90.0,
        }
        speed = 4.0
        gimbal = -90.0
    waypoints = []
    for candidate in candidates:
        waypoints.append({
            "point": {"lat": candidate.lat, "lon": candidate.lon, "alt_m": candidate.altitude_m},
            "altitude_m": candidate.altitude_m,
            "speed_mps": speed,
            "gimbal_pitch_deg": gimbal,
            "heading_mode": "followWayline",
            "photo": True,
            "risky": False,
        })
    payload: dict[str, Any] = {
        "mission": {"settings": settings, "waypoints": waypoints, "source": "dronestrata_capture_retake"},
        "retake_altitude": altitude_decision,
    }
    acknowledgement = altitude_decision.get("acknowledgement")
    if acknowledgement:
        payload["user_acknowledgements"] = {"retake_altitude_override": acknowledgement}
    return payload


def _override_acknowledged(value: dict[str, Any] | None) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("acknowledged") is True:
        return True
    return str(value.get("decision") or "").strip().lower() in {"override", "accepted-risk", "confirmed"}


def _choose_retake_altitude(
    points: Sequence[PhotoPoint],
    mission: MissionPlan | None,
    override_m: float | None,
    acknowledgement: dict[str, Any] | None,
) -> dict[str, Any]:
    if override_m is not None:
        try:
            altitude = float(override_m)
        except (TypeError, ValueError):
            altitude = math.nan
        if not math.isfinite(altitude) or altitude <= 0:
            return {
                "status": "invalid_override",
                "altitude_m": None,
                "source": "operator_override",
                "message": "Enter a finite relative-to-takeoff altitude greater than zero.",
            }
        if not _override_acknowledged(acknowledgement):
            return {
                "status": "acknowledgement_required",
                "altitude_m": None,
                "requested_altitude_m": altitude,
                "source": "operator_override",
                "message": "Confirm that this is a relative-to-takeoff height before generating the retake mission.",
            }
        try:
            acknowledgement_record = json.loads(
                json.dumps(acknowledgement, ensure_ascii=True, allow_nan=False, sort_keys=True)
            )
        except (TypeError, ValueError) as exc:
            return {
                "status": "invalid_acknowledgement",
                "altitude_m": None,
                "requested_altitude_m": altitude,
                "source": "operator_override",
                "message": f"The altitude acknowledgement cannot be recorded as JSON: {exc}",
            }
        return {
            "status": "ready",
            "altitude_m": altitude,
            "source": "operator_override",
            "message": "Using the operator-entered relative-to-takeoff height.",
            "acknowledgement": acknowledgement_record,
        }
    if mission is not None:
        return {
            "status": "ready",
            "altitude_m": float(mission.settings.altitude_m),
            "source": "planned_mission_relative",
            "message": "Using the relative height from the original mission.",
        }
    relative_values = []
    for point in points:
        value = point.relative_altitude_m
        if value is None and point.altitude_reference in {"relative", "relative_xmp", "operator_override"}:
            value = point.altitude_m
        if value is not None and math.isfinite(float(value)) and float(value) > 0:
            relative_values.append(float(value))
    if relative_values:
        return {
            "status": "ready",
            "altitude_m": float(median(relative_values)),
            "source": "photo_xmp_relative",
            "sample_count": len(relative_values),
            "message": "Using the median DJI RelativeAltitude from the photos.",
        }
    absolute_count = sum(
        1
        for point in points
        if point.absolute_altitude_m is not None or (point.altitude_m is not None and point.altitude_reference == "absolute_gps")
    )
    return {
        "status": "operator_input_required",
        "altitude_m": None,
        "source": None,
        "absolute_altitudes_ignored": absolute_count,
        "message": (
            "The photos contain only absolute GPS elevation, which cannot safely define a relative flight height. "
            "Enter the intended relative-to-takeoff height and confirm the override."
        ),
    }


def analyze_capture_points(
    points: Sequence[PhotoPoint],
    mission: MissionPlan | None = None,
    *,
    photos_dir: str | None = None,
    retake_altitude_m: float | None = None,
    retake_altitude_acknowledgement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ordered = _sorted_points(points)
    gps = _gps_points(ordered)
    gaps, path_summary = _path_gaps(ordered)
    mission_matches, missing_retakes, mission_summary = _mission_matches(mission, ordered, path_summary.get("median_spacing_m"))
    altitude_decision = _choose_retake_altitude(
        gps,
        mission,
        retake_altitude_m,
        retake_altitude_acknowledgement,
    )
    default_altitude = altitude_decision.get("altitude_m")
    gap_retakes = [
        GapCandidate(
            kind="coverage_gap",
            label=f"Retake gap after {gap['from_image']}",
            lat=float(gap["midpoint"]["lat"]),
            lon=float(gap["midpoint"]["lon"]),
            altitude_m=default_altitude,
            altitude_source=altitude_decision.get("source"),
            severity="medium",
            reason=gap["reason"],
            source=gap,
        )
        for gap in gaps
    ]
    retake_candidates = _dedupe_candidates([*missing_retakes, *gap_retakes])
    quality = _quality(ordered[: min(len(ordered), 120)])
    score = 100.0
    if len(ordered) < 8:
        score -= 20
    if ordered and len(gps) / len(ordered) < 0.8:
        score -= 25
    score -= min(35, len(gaps) * 12)
    expected = int(mission_summary.get("expected_photo_waypoints", 0) or 0)
    matched = int(mission_summary.get("matched_photo_waypoints", 0) or 0)
    if expected and not mission_summary.get("density_mismatch"):
        score -= min(35, round(((expected - matched) / max(1, expected)) * 35, 1))
    if quality["issues"]:
        score -= min(20, len(quality["issues"]) * 8)
    score = round(max(0.0, min(100.0, score)), 1)
    if not ordered:
        verdict = "blocked"
        next_action = "Choose or upload photos before checking capture success."
    elif len(gps) < max(2, len(ordered) * 0.5):
        verdict = "build_risky"
        next_action = "Build only if you can supply GCPs or another georeferencing method; GPS coverage is sparse."
    elif retake_candidates:
        verdict = "retake_recommended"
        next_action = (
            "Review the suggested retake mission before building the final orthomosaic."
            if altitude_decision.get("status") == "ready"
            else str(altitude_decision.get("message"))
        )
    elif score >= 78:
        verdict = "ready_to_build"
        next_action = "Proceed to Build Map with the suggested settings."
    else:
        verdict = "build_risky"
        next_action = "Inspect the photo QC cards, then build a preview or refly weak areas."
    retake_payload = _retake_payload(mission, retake_candidates, altitude_decision=altitude_decision)
    return {
        "ok": bool(ordered),
        "photos_dir": photos_dir,
        "verdict": verdict,
        "coverage_score": score,
        "next_action": next_action,
        "summary": {
            "photo_count": len(ordered),
            "gps_count": len(gps),
            "gps_ratio": round(len(gps) / max(1, len(ordered)), 3),
            "path_gap_count": len(gaps),
            "retake_waypoint_count": len(retake_candidates),
            "quality_issue_count": len(quality["issues"]),
            **mission_summary,
        },
        "path": {"gaps": gaps[:80], **path_summary},
        "quality": quality,
        "mission_matches": mission_matches[:200],
        "retake_candidates": [candidate.to_json() for candidate in retake_candidates],
        "retake_payload": retake_payload,
        "altitude_decision": altitude_decision,
        "photo_samples": [point.to_json() for point in ordered[:12]],
    }


def analyze_capture_folder(
    photos_dir: str | Path,
    mission_payload: dict[str, Any] | None = None,
    *,
    retake_altitude_m: float | None = None,
    retake_altitude_acknowledgement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mission = None
    if mission_payload:
        mission = mission_from_dict(mission_payload.get("mission", mission_payload), LEGACY_MISSION_ROOT / "profiles" / "mini5_candidate.json")
    points = extract_photo_points(photos_dir)
    return analyze_capture_points(
        points,
        mission,
        photos_dir=str(Path(photos_dir).expanduser()),
        retake_altitude_m=retake_altitude_m,
        retake_altitude_acknowledgement=retake_altitude_acknowledgement,
    )
