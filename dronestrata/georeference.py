# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evidence-backed georeferencing for COLMAP reconstructions.

The reconstruction is aligned once, in three dimensions, before dense stereo.
Dense processing uses a UTM-axis-aligned frame with a nearby numeric anchor;
published products add that exact anchor without resampling imagery.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


GEOREFERENCE_SCHEMA = "dronestrata.georeference/v1"
DEFAULT_HORIZONTAL_ACCURACY_M = 5.0
DEFAULT_VERTICAL_ACCURACY_M = 10.0
MIN_CONTROL_COUNT = 6


class GeoreferenceError(RuntimeError):
    """A structural failure that must never result in an asserted CRS."""

    def __init__(self, code: str, message: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.context = dict(context or {})

    def to_json(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "context": self.context}


@dataclass(frozen=True)
class ProjectedCRS:
    epsg: int
    zone: int
    hemisphere: str
    wkt: str


@dataclass(frozen=True)
class GeoFix:
    name: str
    latitude: float
    longitude: float
    altitude_m: float
    horizontal_accuracy_m: float = DEFAULT_HORIZONTAL_ACCURACY_M
    vertical_accuracy_m: float = DEFAULT_VERTICAL_ACCURACY_M
    altitude_source: str = "exif_gps_altitude"
    vertical_reference: str = "camera-reported WGS84 GPS altitude"
    datum: str = "WGS84"


@dataclass(frozen=True)
class ProjectedGeoFix:
    name: str
    latitude: float
    longitude: float
    east_m: float
    north_m: float
    altitude_m: float
    horizontal_accuracy_m: float
    vertical_accuracy_m: float
    altitude_source: str
    vertical_reference: str
    crs: ProjectedCRS


@dataclass(frozen=True)
class GeolocationControl:
    name: str
    source_xyz: tuple[float, float, float]
    target_xyz: tuple[float, float, float]
    latitude: float
    longitude: float
    horizontal_accuracy_m: float
    vertical_accuracy_m: float
    altitude_source: str
    vertical_reference: str
    crs: ProjectedCRS = field(repr=False)


@dataclass(frozen=True)
class Similarity3D:
    scale: float
    rotation: tuple[tuple[float, float, float], ...]
    translation: tuple[float, float, float]

    def apply(self, points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=np.float64)
        rotation = np.asarray(self.rotation, dtype=np.float64)
        translation = np.asarray(self.translation, dtype=np.float64)
        return self.scale * (values @ rotation.T) + translation

    def matrix4(self) -> list[list[float]]:
        result = np.eye(4, dtype=np.float64)
        result[:3, :3] = self.scale * np.asarray(self.rotation, dtype=np.float64)
        result[:3, 3] = np.asarray(self.translation, dtype=np.float64)
        return result.tolist()

    def to_json(self) -> dict[str, Any]:
        return {
            "scale": float(self.scale),
            "rotation": [list(row) for row in self.rotation],
            "translation": list(self.translation),
            "matrix4": self.matrix4(),
        }


@dataclass(frozen=True)
class GeoreferenceSolution:
    crs: ProjectedCRS
    global_transform: Similarity3D
    controls: tuple[GeolocationControl, ...]
    inliers: tuple[bool, ...]
    residuals_3d_m: tuple[float, ...]
    residuals_horizontal_m: tuple[float, ...]
    residuals_vertical_m: tuple[float, ...]
    validation: Mapping[str, Any]


@dataclass(frozen=True)
class CenteredGeoreference:
    crs: ProjectedCRS
    global_transform: Similarity3D
    working_transform: Similarity3D
    anchor_utm_m: tuple[float, float, float]
    controls: tuple[GeolocationControl, ...]
    inliers: tuple[bool, ...]
    residuals_3d_m: tuple[float, ...]
    residuals_horizontal_m: tuple[float, ...]
    residuals_vertical_m: tuple[float, ...]
    validation: Mapping[str, Any]


def _number(value: Any) -> float | None:
    try:
        if hasattr(value, "num") and hasattr(value, "den"):
            return float(value.num) / float(value.den)
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            return float(value.numerator) / float(value.denominator)
        if isinstance(value, str) and "/" in value:
            numerator, denominator = value.split("/", 1)
            return float(numerator) / float(denominator)
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _tag_values(tag: Any) -> Any:
    return getattr(tag, "values", tag)


def _first_tag_number(tag: Any) -> float | None:
    value = _tag_values(tag)
    if isinstance(value, list) and value:
        value = value[0]
    return _number(value)


def _dms_decimal(tag: Any, ref_tag: Any) -> float | None:
    values = _tag_values(tag)
    if not isinstance(values, (list, tuple)) or len(values) < 3:
        return None
    parts = [_number(value) for value in values[:3]]
    if any(value is None for value in parts):
        return None
    result = float(parts[0]) + float(parts[1]) / 60.0 + float(parts[2]) / 3600.0
    ref_value = _tag_values(ref_tag)
    if isinstance(ref_value, (list, tuple)) and ref_value:
        ref_value = ref_value[0]
    ref = str(ref_value).strip().upper()
    if ref.startswith(("S", "W")):
        result = -result
    return result


def _xmp_values(path: Path) -> dict[str, float]:
    try:
        data = path.read_bytes()[: 2 * 1024 * 1024].decode("utf-8", errors="ignore")
    except OSError:
        return {}
    result: dict[str, float] = {}
    names = {
        "absolutealtitude": "absolute_altitude_m",
        "gpslatitude": "latitude",
        "gpslongitude": "longitude",
        "rtkstdlat": "rtk_std_lat_m",
        "rtkstdlon": "rtk_std_lon_m",
        "rtkstdhgt": "rtk_std_height_m",
    }
    for xmp_name, key in names.items():
        patterns = (
            rf"(?:[\w.-]+:)?{xmp_name}\s*=\s*[\"']\s*([+-]?[0-9]+(?:\.[0-9]+)?)",
            rf"<(?:[\w.-]+:)?{xmp_name}\b[^>]*>\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*</",
        )
        for pattern in patterns:
            match = re.search(pattern, data, flags=re.IGNORECASE)
            if match:
                parsed = _number(match.group(1))
                if parsed is not None and math.isfinite(parsed):
                    result[key] = parsed
                    break
    return result


def extract_geo_fix(path: str | Path) -> GeoFix:
    """Extract a validated WGS84 3D camera fix from one source image."""

    image = Path(path)
    try:
        import exifread

        with image.open("rb") as handle:
            tags = exifread.process_file(handle, details=False, strict=False)
    except Exception as exc:
        raise GeoreferenceError("metadata_unreadable", f"Cannot read GPS metadata from {image.name}") from exc

    xmp = _xmp_values(image)
    latitude = _dms_decimal(tags.get("GPS GPSLatitude"), tags.get("GPS GPSLatitudeRef"))
    longitude = _dms_decimal(tags.get("GPS GPSLongitude"), tags.get("GPS GPSLongitudeRef"))
    if latitude is None:
        latitude = xmp.get("latitude")
    if longitude is None:
        longitude = xmp.get("longitude")
    if latitude is None or longitude is None:
        raise GeoreferenceError("gps_missing", f"{image.name} has no usable latitude/longitude")
    if not (-80.0 <= latitude <= 84.0) or not (-180.0 <= longitude <= 180.0):
        raise GeoreferenceError(
            "gps_out_of_utm_domain",
            f"{image.name} is outside the WGS84 UTM domain",
            {"latitude": latitude, "longitude": longitude},
        )

    datum = str(_tag_values(tags.get("GPS GPSMapDatum")) or "WGS84").strip()
    if datum and "WGS" not in datum.upper():
        raise GeoreferenceError(
            "unsupported_gps_datum",
            f"{image.name} declares unsupported GPS datum {datum!r}",
        )

    exif_altitude = _first_tag_number(tags.get("GPS GPSAltitude"))
    altitude_ref = _first_tag_number(tags.get("GPS GPSAltitudeRef"))
    if exif_altitude is not None and altitude_ref == 1:
        exif_altitude = -exif_altitude
    xmp_altitude = xmp.get("absolute_altitude_m")
    if exif_altitude is not None and xmp_altitude is not None and abs(exif_altitude - xmp_altitude) > 30.0:
        raise GeoreferenceError(
            "altitude_inconsistent",
            f"{image.name} EXIF and XMP absolute altitudes disagree",
            {"exif_m": exif_altitude, "xmp_m": xmp_altitude},
        )
    altitude = xmp_altitude if xmp_altitude is not None else exif_altitude
    if altitude is None or not math.isfinite(altitude):
        raise GeoreferenceError("absolute_altitude_missing", f"{image.name} has no absolute GPS altitude")

    horizontal_error = _first_tag_number(tags.get("GPS GPSHPositioningError"))
    rtk_components = [xmp.get("rtk_std_lat_m"), xmp.get("rtk_std_lon_m")]
    rtk_components = [value for value in rtk_components if value is not None and value > 0]
    if rtk_components:
        horizontal_error = math.hypot(*rtk_components) if len(rtk_components) == 2 else rtk_components[0]
    if horizontal_error is None or not math.isfinite(horizontal_error) or horizontal_error <= 0:
        horizontal_error = DEFAULT_HORIZONTAL_ACCURACY_M
    vertical_error = xmp.get("rtk_std_height_m")
    if vertical_error is None or not math.isfinite(vertical_error) or vertical_error <= 0:
        vertical_error = DEFAULT_VERTICAL_ACCURACY_M

    return GeoFix(
        name=image.name,
        latitude=float(latitude),
        longitude=float(longitude),
        altitude_m=float(altitude),
        horizontal_accuracy_m=float(max(horizontal_error, 0.02)),
        vertical_accuracy_m=float(max(vertical_error, 0.03)),
        altitude_source="dji_xmp_absolute_altitude" if xmp_altitude is not None else "exif_gps_altitude",
        datum="WGS84",
    )


def extract_geofixes(paths: Iterable[str | Path]) -> tuple[list[GeoFix], list[dict[str, Any]]]:
    fixes: list[GeoFix] = []
    issues: list[dict[str, Any]] = []
    for item in paths:
        path = Path(item)
        try:
            fixes.append(extract_geo_fix(path))
        except GeoreferenceError as exc:
            issues.append({"image": path.name, **exc.to_json()})
    return fixes, issues


def _utm_zone(latitude: float, longitude: float) -> int:
    longitude_for_zone = min(float(longitude), math.nextafter(180.0, -math.inf))
    if 56.0 <= latitude < 64.0 and 3.0 <= longitude_for_zone < 12.0:
        return 32
    if 72.0 <= latitude < 84.0:
        for lower, upper, zone in ((0.0, 9.0, 31), (9.0, 21.0, 33), (21.0, 33.0, 35), (33.0, 42.0, 37)):
            if lower <= longitude_for_zone < upper:
                return zone
    return max(1, min(60, int(math.floor((longitude_for_zone + 180.0) / 6.0)) + 1))


def choose_utm_crs(fixes: Sequence[GeoFix], *, wkt: str = "") -> ProjectedCRS:
    if not fixes:
        raise GeoreferenceError("gps_missing", "No images contain a complete 3D GPS fix")
    zones: set[int] = set()
    hemispheres: set[str] = set()
    for fix in fixes:
        if not (-80.0 <= fix.latitude <= 84.0) or not (-180.0 <= fix.longitude <= 180.0):
            raise GeoreferenceError("gps_out_of_utm_domain", f"{fix.name} is outside the UTM domain")
        zones.add(_utm_zone(fix.latitude, fix.longitude))
        hemispheres.add("north" if fix.latitude >= 0 else "south")
    if len(zones) != 1 or len(hemispheres) != 1:
        raise GeoreferenceError(
            "gps_crs_inconsistent",
            "Photo GPS fixes cross UTM zones or hemispheres",
            {"zones": sorted(zones), "hemispheres": sorted(hemispheres)},
        )
    zone = next(iter(zones))
    hemisphere = next(iter(hemispheres))
    epsg = (32600 if hemisphere == "north" else 32700) + zone
    return ProjectedCRS(epsg=epsg, zone=zone, hemisphere=hemisphere, wkt=str(wkt))


def _gdal_environment(gdal_bin: str | Path, env: Mapping[str, str] | None) -> dict[str, str]:
    result = dict(env or os.environ)
    root = Path(gdal_bin).resolve().parent
    result.setdefault("GDAL_DATA", str(root / "share" / "gdal"))
    result.setdefault("PROJ_LIB", str(root / "share" / "proj"))
    result.setdefault("PROJ_DATA", str(root / "share" / "proj"))
    return result


def project_fixes_to_utm(
    fixes: Sequence[GeoFix],
    *,
    gdal_bin: str | Path,
    env: Mapping[str, str] | None = None,
) -> tuple[ProjectedCRS, list[ProjectedGeoFix]]:
    crs = choose_utm_crs(fixes)
    bin_dir = Path(gdal_bin)
    command_env = _gdal_environment(bin_dir, env)
    input_text = "".join(
        f"{fix.longitude:.14g} {fix.latitude:.14g} {fix.altitude_m:.14g}\n"
        for fix in fixes
    )
    try:
        transformed = subprocess.run(
            [str(bin_dir / "gdaltransform"), "-s_srs", "EPSG:4979", "-t_srs", f"EPSG:{crs.epsg}"],
            input=input_text,
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=60,
        )
        rows = [tuple(float(value) for value in line.split()[:3]) for line in transformed.stdout.splitlines() if line.strip()]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise GeoreferenceError("gps_projection_failed", "GDAL could not project photo GPS controls") from exc
    if len(rows) != len(fixes) or any(len(row) != 3 or not all(math.isfinite(value) for value in row) for row in rows):
        raise GeoreferenceError("gps_projection_incomplete", "GDAL returned incomplete projected controls")

    try:
        wkt_result = subprocess.run(
            [str(bin_dir / "gdalsrsinfo"), "-o", "wkt2", f"EPSG:{crs.epsg}"],
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=30,
        )
        wkt = wkt_result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise GeoreferenceError("crs_wkt_failed", f"Cannot resolve EPSG:{crs.epsg} to WKT") from exc
    if "PROJCRS[" not in wkt and "PROJCS[" not in wkt:
        raise GeoreferenceError("crs_wkt_invalid", f"GDAL returned invalid WKT for EPSG:{crs.epsg}")
    crs = ProjectedCRS(crs.epsg, crs.zone, crs.hemisphere, wkt)
    projected = [
        ProjectedGeoFix(
            name=fix.name,
            latitude=fix.latitude,
            longitude=fix.longitude,
            east_m=row[0],
            north_m=row[1],
            altitude_m=row[2],
            horizontal_accuracy_m=fix.horizontal_accuracy_m,
            vertical_accuracy_m=fix.vertical_accuracy_m,
            altitude_source=fix.altitude_source,
            vertical_reference=fix.vertical_reference,
            crs=crs,
        )
        for fix, row in zip(fixes, rows)
    ]
    return crs, projected


def parse_colmap_camera_centers(images_txt: str | Path) -> dict[str, tuple[float, float, float]]:
    """Parse `images.txt` and return COLMAP camera centres `-R.T @ t`."""

    try:
        lines = Path(images_txt).read_text(encoding="utf-8", errors="strict").splitlines()
    except OSError as exc:
        raise GeoreferenceError("model_unreadable", "Cannot read COLMAP images.txt") from exc
    centers: dict[str, tuple[float, float, float]] = {}
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        parts = stripped.split()
        if len(parts) < 10:
            raise GeoreferenceError("model_invalid", f"Invalid COLMAP image record on line {index + 1}")
        try:
            quaternion = np.asarray([float(value) for value in parts[1:5]], dtype=np.float64)
            translation = np.asarray([float(value) for value in parts[5:8]], dtype=np.float64)
        except ValueError as exc:
            raise GeoreferenceError("model_invalid", f"Invalid camera pose on line {index + 1}") from exc
        norm = float(np.linalg.norm(quaternion))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise GeoreferenceError("model_invalid", f"Invalid camera quaternion on line {index + 1}")
        qw, qx, qy, qz = quaternion / norm
        rotation = np.asarray(
            [
                [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
                [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
                [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
            ],
            dtype=np.float64,
        )
        center = -(rotation.T @ translation)
        name = parts[9]
        if name in centers:
            raise GeoreferenceError("model_duplicate_image", f"Duplicate COLMAP image name: {name}")
        centers[name] = tuple(float(value) for value in center)
        index += 2  # Every pose is followed by one POINTS2D line, which may be empty.
    if not centers:
        raise GeoreferenceError("model_empty", "COLMAP images.txt contains no camera poses")
    return centers


def build_geolocation_controls(
    camera_centers: Mapping[str, Sequence[float]],
    fixes: Sequence[ProjectedGeoFix],
) -> list[GeolocationControl]:
    controls: list[GeolocationControl] = []
    for fix in fixes:
        source = camera_centers.get(fix.name)
        if source is None:
            continue
        source_xyz = tuple(float(value) for value in source)
        if len(source_xyz) != 3 or not all(math.isfinite(value) for value in source_xyz):
            continue
        controls.append(
            GeolocationControl(
                name=fix.name,
                source_xyz=source_xyz,
                target_xyz=(fix.east_m, fix.north_m, fix.altitude_m),
                latitude=fix.latitude,
                longitude=fix.longitude,
                horizontal_accuracy_m=fix.horizontal_accuracy_m,
                vertical_accuracy_m=fix.vertical_accuracy_m,
                altitude_source=fix.altitude_source,
                vertical_reference=fix.vertical_reference,
                crs=fix.crs,
            )
        )
    return controls


def _weighted_umeyama(source: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None) -> Similarity3D:
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("A 3D similarity requires at least three paired points")
    if weights is None:
        weights = np.ones(len(source), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("Similarity weights are empty")
    weights /= total
    source_mean = np.sum(source * weights[:, None], axis=0)
    target_mean = np.sum(target * weights[:, None], axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = (source_centered * weights[:, None]).T @ target_centered
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3, dtype=np.float64)
    correction[-1, -1] = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    rotation = vt.T @ correction @ u.T
    variance = float(np.sum(weights * np.sum(source_centered * source_centered, axis=1)))
    if variance <= 1e-18:
        raise ValueError("Similarity source points have no usable span")
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    translation = target_mean - scale * (rotation @ source_mean)
    if not math.isfinite(scale) or scale <= 0 or not np.all(np.isfinite(translation)):
        raise ValueError("Similarity solution is non-finite or reflected")
    return Similarity3D(
        scale=scale,
        rotation=tuple(tuple(float(value) for value in row) for row in rotation),
        translation=tuple(float(value) for value in translation),
    )


def _horizontal_span(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    extent = np.ptp(points[:, :2], axis=0)
    return float(np.hypot(extent[0], extent[1]))


def _residuals(transform: Similarity3D, source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta = transform.apply(source) - target
    horizontal = np.linalg.norm(delta[:, :2], axis=1)
    vertical = np.abs(delta[:, 2])
    return np.linalg.norm(delta, axis=1), horizontal, vertical


def estimate_similarity_3d(
    controls: Sequence[GeolocationControl],
    *,
    min_controls: int = MIN_CONTROL_COUNT,
    min_inlier_ratio: float = 0.6,
    random_seed: int = 0,
    iterations: int = 3000,
) -> GeoreferenceSolution:
    """Estimate a deterministic RANSAC + Huber-refined 3D Sim(3)."""

    if len(controls) < min_controls:
        raise GeoreferenceError(
            "insufficient_3d_controls",
            f"At least {min_controls} registered photos with complete 3D GPS are required",
            {"control_count": len(controls), "minimum": min_controls},
        )
    epsg_values = {control.crs.epsg for control in controls}
    if len(epsg_values) != 1:
        raise GeoreferenceError("gps_crs_inconsistent", "Projected controls do not share one UTM CRS")
    source = np.asarray([control.source_xyz for control in controls], dtype=np.float64)
    target = np.asarray([control.target_xyz for control in controls], dtype=np.float64)
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise GeoreferenceError("controls_nonfinite", "Georeference controls contain non-finite coordinates")
    source_singular = np.linalg.svd(source - source.mean(axis=0), compute_uv=False)
    target_singular = np.linalg.svd(target - target.mean(axis=0), compute_uv=False)
    if source_singular[0] <= 1e-9 or source_singular[1] <= source_singular[0] * 1e-4:
        raise GeoreferenceError("controls_degenerate", "COLMAP camera centres are collinear or duplicated")
    if target_singular[0] <= 1.0 or target_singular[1] <= target_singular[0] * 1e-4:
        raise GeoreferenceError("controls_degenerate", "GPS controls are collinear or duplicated")
    overall_span = _horizontal_span(target)
    if overall_span < 10.0:
        raise GeoreferenceError("controls_insufficient_span", "GPS controls span less than 10 metres")

    horizontal_accuracy = np.asarray([control.horizontal_accuracy_m for control in controls], dtype=np.float64)
    vertical_accuracy = np.asarray([control.vertical_accuracy_m for control in controls], dtype=np.float64)
    horizontal_limit = np.maximum(5.0, 2.0 * horizontal_accuracy)
    vertical_limit = np.maximum(10.0, 2.0 * vertical_accuracy)
    rng = np.random.default_rng(random_seed)
    best: tuple[tuple[int, float], Similarity3D, np.ndarray] | None = None
    candidates: Iterable[tuple[int, int, int]]
    combination_count = math.comb(len(controls), 3)
    if combination_count <= iterations:
        candidates = itertools.combinations(range(len(controls)), 3)
    else:
        candidates = (tuple(int(value) for value in rng.choice(len(controls), size=3, replace=False)) for _ in range(iterations))
    for indices in candidates:
        selected = np.asarray(indices, dtype=int)
        source_triangle = np.linalg.norm(np.cross(source[selected[1]] - source[selected[0]], source[selected[2]] - source[selected[0]]))
        target_triangle = np.linalg.norm(np.cross(target[selected[1]] - target[selected[0]], target[selected[2]] - target[selected[0]]))
        if source_triangle <= source_singular[0] * source_singular[1] * 1e-6:
            continue
        if target_triangle <= target_singular[0] * target_singular[1] * 1e-6:
            continue
        try:
            candidate = _weighted_umeyama(source[selected], target[selected])
        except (ValueError, np.linalg.LinAlgError):
            continue
        _distance, horizontal, vertical = _residuals(candidate, source, target)
        normalised = np.sqrt((horizontal / horizontal_limit) ** 2 + (vertical / vertical_limit) ** 2)
        inliers = normalised <= 1.0
        count = int(inliers.sum())
        score = (count, -float(np.median(normalised[inliers])) if count else -math.inf)
        if best is None or score > best[0]:
            best = (score, candidate, inliers)
    if best is None:
        raise GeoreferenceError("similarity_unsolved", "No stable 3D similarity hypothesis could be estimated")

    inliers = best[2]
    minimum_inliers = max(min_controls, int(math.ceil(len(controls) * min_inlier_ratio)))
    if int(inliers.sum()) < minimum_inliers:
        raise GeoreferenceError(
            "controls_inconsistent",
            "Too few camera/GPS controls agree on one 3D frame",
            {"inliers": int(inliers.sum()), "controls": len(controls), "minimum": minimum_inliers},
        )
    transform = best[1]
    for _ in range(6):
        distance, horizontal, vertical = _residuals(transform, source, target)
        normalised = np.sqrt((horizontal / horizontal_limit) ** 2 + (vertical / vertical_limit) ** 2)
        inliers = normalised <= 1.0
        if int(inliers.sum()) < minimum_inliers:
            break
        robust = np.ones(int(inliers.sum()), dtype=np.float64)
        inlier_norm = normalised[inliers]
        robust[inlier_norm > 0.5] = 0.5 / np.maximum(inlier_norm[inlier_norm > 0.5], 1e-12)
        transform = _weighted_umeyama(source[inliers], target[inliers], robust)
    distance, horizontal, vertical = _residuals(transform, source, target)
    normalised = np.sqrt((horizontal / horizontal_limit) ** 2 + (vertical / vertical_limit) ** 2)
    inliers = normalised <= 1.0
    inlier_count = int(inliers.sum())
    if inlier_count < minimum_inliers:
        raise GeoreferenceError("controls_inconsistent", "Robust refinement left too few inlier controls")
    inlier_span = _horizontal_span(target[inliers])
    span_ratio = inlier_span / overall_span if overall_span else 0.0
    if span_ratio < 0.75:
        raise GeoreferenceError(
            "controls_clustered",
            "Accepted GPS controls do not span the reconstructed survey",
            {"span_ratio": span_ratio, "minimum": 0.75},
        )

    horizontal_rmse = float(np.sqrt(np.mean(horizontal[inliers] ** 2)))
    horizontal_p95 = float(np.percentile(horizontal[inliers], 95))
    vertical_rmse = float(np.sqrt(np.mean(vertical[inliers] ** 2)))
    expected_horizontal = float(np.median(horizontal_accuracy[inliers]))
    expected_vertical = float(np.median(vertical_accuracy[inliers]))
    if horizontal_p95 > max(8.0, 2.0 * expected_horizontal) or horizontal_rmse > max(5.0, 1.5 * expected_horizontal):
        raise GeoreferenceError(
            "horizontal_accuracy_failed",
            "Camera positions do not agree with GPS within the expected horizontal accuracy",
            {"rmse_m": horizontal_rmse, "p95_m": horizontal_p95, "expected_m": expected_horizontal},
        )
    if vertical_rmse > max(15.0, 2.0 * expected_vertical):
        raise GeoreferenceError(
            "vertical_accuracy_failed",
            "Camera elevations do not agree with absolute GPS altitude",
            {"rmse_m": vertical_rmse, "expected_m": expected_vertical},
        )

    rotation = np.asarray(transform.rotation, dtype=np.float64)
    validation = {
        "control_count": len(controls),
        "inlier_count": inlier_count,
        "outlier_count": len(controls) - inlier_count,
        "inlier_ratio": inlier_count / len(controls),
        "control_span_m": overall_span,
        "inlier_span_ratio": span_ratio,
        "rmse_3d_m": float(np.sqrt(np.mean(distance[inliers] ** 2))),
        "horizontal_rmse_m": horizontal_rmse,
        "horizontal_p95_m": horizontal_p95,
        "vertical_rmse_m": vertical_rmse,
        "expected_horizontal_accuracy_m": expected_horizontal,
        "expected_vertical_accuracy_m": expected_vertical,
        "scale": transform.scale,
        "rotation_determinant": float(np.linalg.det(rotation)),
        "method": "deterministic 3-point RANSAC with weighted Umeyama and Huber refinement",
        "status": "passed",
    }
    return GeoreferenceSolution(
        crs=controls[0].crs,
        global_transform=transform,
        controls=tuple(controls),
        inliers=tuple(bool(value) for value in inliers),
        residuals_3d_m=tuple(float(value) for value in distance),
        residuals_horizontal_m=tuple(float(value) for value in horizontal),
        residuals_vertical_m=tuple(float(value) for value in vertical),
        validation=validation,
    )


def center_georeference(solution: GeoreferenceSolution) -> CenteredGeoreference:
    targets = np.asarray([control.target_xyz for control in solution.controls], dtype=np.float64)
    inliers = np.asarray(solution.inliers, dtype=bool)
    reference = targets[inliers] if inliers.any() else targets
    anchor = tuple(float(value) for value in np.median(reference, axis=0))
    global_translation = np.asarray(solution.global_transform.translation, dtype=np.float64)
    working_translation = global_translation - np.asarray(anchor, dtype=np.float64)
    working = Similarity3D(
        solution.global_transform.scale,
        solution.global_transform.rotation,
        tuple(float(value) for value in working_translation),
    )
    source = np.asarray([control.source_xyz for control in solution.controls], dtype=np.float64)
    composition_error = np.max(
        np.abs((working.apply(source) + np.asarray(anchor, dtype=np.float64)) - solution.global_transform.apply(source))
    )
    if not math.isfinite(float(composition_error)) or composition_error > 1e-7:
        raise GeoreferenceError("anchor_composition_failed", "Working and global transforms are inconsistent")
    return CenteredGeoreference(
        crs=solution.crs,
        global_transform=solution.global_transform,
        working_transform=working,
        anchor_utm_m=anchor,
        controls=solution.controls,
        inliers=solution.inliers,
        residuals_3d_m=solution.residuals_3d_m,
        residuals_horizontal_m=solution.residuals_horizontal_m,
        residuals_vertical_m=solution.residuals_vertical_m,
        validation={**dict(solution.validation), "anchor_composition_max_error_m": float(composition_error)},
    )


def _rotation_quaternion(rotation: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0:
        root = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * root
        qx = (matrix[2, 1] - matrix[1, 2]) / root
        qy = (matrix[0, 2] - matrix[2, 0]) / root
        qz = (matrix[1, 0] - matrix[0, 1]) / root
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            root = math.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
            qw, qx = (matrix[2, 1] - matrix[1, 2]) / root, 0.25 * root
            qy, qz = (matrix[0, 1] + matrix[1, 0]) / root, (matrix[0, 2] + matrix[2, 0]) / root
        elif index == 1:
            root = math.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])) * 2.0
            qw, qy = (matrix[0, 2] - matrix[2, 0]) / root, 0.25 * root
            qx, qz = (matrix[0, 1] + matrix[1, 0]) / root, (matrix[1, 2] + matrix[2, 1]) / root
        else:
            root = math.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])) * 2.0
            qw, qz = (matrix[1, 0] - matrix[0, 1]) / root, 0.25 * root
            qx, qy = (matrix[0, 2] + matrix[2, 0]) / root, (matrix[1, 2] + matrix[2, 1]) / root
    quaternion = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0:
        quaternion = -quaternion
    return tuple(float(value) for value in quaternion)


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.chmod(0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_colmap_transform(transform: Similarity3D, path: str | Path) -> Path:
    """Write COLMAP 4.x `scale qw qx qy qz tx ty tz` format atomically."""

    quaternion = _rotation_quaternion(transform.rotation)
    values = (transform.scale, *quaternion, *transform.translation)
    if not all(math.isfinite(value) for value in values) or transform.scale <= 0:
        raise GeoreferenceError("transform_invalid", "Cannot write a non-finite COLMAP transform")
    output = Path(path)
    _atomic_text(output, " ".join(f"{value:.17g}" for value in values) + "\n")
    return output


def plausible_utm_extent(epsg: int, extent: Sequence[float]) -> dict[str, Any]:
    try:
        xmin, ymin, xmax, ymax = (float(value) for value in extent)
    except (TypeError, ValueError) as exc:
        raise GeoreferenceError("utm_extent_invalid", "UTM extent must contain four numeric values") from exc
    finite = all(math.isfinite(value) for value in (xmin, ymin, xmax, ymax))
    plausible = (
        finite
        and (32601 <= int(epsg) <= 32660 or 32701 <= int(epsg) <= 32760)
        and 100_000.0 <= xmin < xmax <= 900_000.0
        and 0.0 <= ymin < ymax <= 10_000_000.0
        and xmax - xmin < 1_000_000.0
        and ymax - ymin < 1_000_000.0
    )
    return {"status": "passed" if plausible else "failed", "plausible": plausible, "extent": [xmin, ymin, xmax, ymax]}


def validate_global_footprint(
    extent: Sequence[float],
    projected_gps_footprint: Sequence[float],
    *,
    epsg: int,
    expected_accuracy_m: float,
) -> dict[str, Any]:
    plausibility = plausible_utm_extent(epsg, extent)
    xmin, ymin, xmax, ymax = (float(value) for value in extent)
    gx0, gy0, gx1, gy1 = (float(value) for value in projected_gps_footprint)
    buffer_m = max(1.0, float(expected_accuracy_m) * 3.0)
    buffered = [gx0 - buffer_m, gy0 - buffer_m, gx1 + buffer_m, gy1 + buffer_m]
    overlap_x = max(0.0, min(xmax, buffered[2]) - max(xmin, buffered[0]))
    overlap_y = max(0.0, min(ymax, buffered[3]) - max(ymin, buffered[1]))
    overlaps = overlap_x > 0 and overlap_y > 0
    status = "passed" if plausibility["plausible"] and overlaps else "failed"
    return {
        "status": status,
        "plausible_utm": plausibility,
        "gps_footprint": [gx0, gy0, gx1, gy1],
        "gps_buffer_m": buffer_m,
        "overlaps_expected_gps_footprint": overlaps,
    }


def validate_independent_checkpoints(
    observed_xy: Sequence[Sequence[float]],
    reference_xy: Sequence[Sequence[float]],
    *,
    expected_accuracy_m: float,
) -> dict[str, Any]:
    """Check optional independent basemap/GCP checkpoints without claiming them when absent."""

    if not observed_xy or not reference_xy:
        return {
            "status": "not_independently_verified",
            "reason": "No independent basemap landmark or surveyed checkpoint was supplied",
        }
    observed = np.asarray(observed_xy, dtype=np.float64)
    reference = np.asarray(reference_xy, dtype=np.float64)
    if observed.shape != reference.shape or observed.ndim != 2 or observed.shape[1] != 2:
        raise GeoreferenceError("checkpoint_invalid", "Independent checkpoint arrays must have matching Nx2 shape")
    errors = np.linalg.norm(observed - reference, axis=1)
    rmse = float(np.sqrt(np.mean(errors * errors)))
    p95 = float(np.percentile(errors, 95))
    passed = p95 <= float(expected_accuracy_m)
    return {
        "status": "passed" if passed else "failed",
        "checkpoint_count": len(errors),
        "rmse_m": rmse,
        "p95_m": p95,
        "expected_accuracy_m": float(expected_accuracy_m),
        "independent": True,
    }


# Mirrors colmap_engine._PRIOR_SURVEY_GRADE_MAX_H_ACCURACY_M: verified RTK/PPK
# positions carry ellipsoidal heights the report may assert confidently.
_SURVEY_GRADE_MAX_H_ACCURACY_M = 0.5


def _egm2008_undulation_m(
    latitude: float,
    longitude: float,
    gdal_bin: str | Path,
) -> float | None:
    """Geoid undulation N (ellipsoidal minus EGM2008 orthometric), or None.

    Advisory: reporting must never fail because a geoid grid is unavailable.
    """

    bin_dir = Path(gdal_bin)
    try:
        transformed = subprocess.run(
            [str(bin_dir / "gdaltransform"), "-s_srs", "EPSG:4979", "-t_srs", "EPSG:4326+3855"],
            input=f"{longitude:.10g} {latitude:.10g} 0\n",
            capture_output=True,
            text=True,
            env=_gdal_environment(bin_dir, None),
            check=True,
            timeout=30,
        )
        row = transformed.stdout.strip().splitlines()[0].split()
        orthometric_of_zero = float(row[2])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    undulation = -orthometric_of_zero
    return undulation if math.isfinite(undulation) and abs(undulation) < 150.0 else None


def _vertical_reference_block(
    solution: CenteredGeoreference,
    *,
    gdal_bin: str | Path | None,
) -> dict[str, Any]:
    """Honest vertical-frame statement with a measured geoid offset when possible.

    Truth validation against survey LiDAR measured a -17.8 m offset between a
    consumer product's unlabeled camera-reported frame and the WGS84
    ellipsoid; neither that frame nor EGM2008 matched it. Verified RTK-class
    positions, by contrast, carry genuine ellipsoidal heights. The block
    states which case applies and, when a geoid grid resolves, records both
    anchor heights so consumers can convert without guessing.
    """

    accuracies = [float(control.horizontal_accuracy_m) for control in solution.controls]
    accuracies.sort()
    median_accuracy = accuracies[len(accuracies) // 2] if accuracies else float("inf")
    survey_grade = median_accuracy <= _SURVEY_GRADE_MAX_H_ACCURACY_M
    block: dict[str, Any] = {
        "source": sorted({control.altitude_source for control in solution.controls}),
        "frame": (
            "wgs84_ellipsoidal_verified_rtk" if survey_grade else "camera_reported_unverified"
        ),
        "description": (
            "verified survey-grade GNSS heights on the WGS84 ellipsoid"
            if survey_grade
            else "camera-reported absolute GPS altitude; no surveyed vertical datum is asserted"
        ),
    }
    undulation = None
    if gdal_bin is not None:
        latitudes = sorted(control.latitude for control in solution.controls)
        longitudes = sorted(control.longitude for control in solution.controls)
        if latitudes and longitudes:
            undulation = _egm2008_undulation_m(
                latitudes[len(latitudes) // 2],
                longitudes[len(longitudes) // 2],
                gdal_bin,
            )
    block["egm2008_geoid_undulation_m"] = undulation
    if undulation is not None:
        block["orthometric_conversion"] = "EGM2008 height = product height - undulation"
        if survey_grade:
            anchor_z = float(solution.anchor_utm_m[2])
            block["anchor_height_ellipsoidal_m"] = anchor_z
            block["anchor_height_egm2008_m"] = anchor_z - undulation
    return block


def write_georeference_report(
    solution: CenteredGeoreference,
    path: str | Path,
    *,
    dataset_digest: str | None = None,
    independent_check: Mapping[str, Any] | None = None,
    gdal_bin: str | Path | None = None,
) -> Path:
    targets = np.asarray([control.target_xyz for control in solution.controls], dtype=np.float64)
    gps_extent = [
        float(targets[:, 0].min()),
        float(targets[:, 1].min()),
        float(targets[:, 0].max()),
        float(targets[:, 1].max()),
    ]
    expected_horizontal = float(solution.validation["expected_horizontal_accuracy_m"])
    controls_json = []
    for index, control in enumerate(solution.controls):
        controls_json.append(
            {
                "name": control.name,
                "source_xyz": list(control.source_xyz),
                "target_utm_xyz": list(control.target_xyz),
                "latitude": control.latitude,
                "longitude": control.longitude,
                "horizontal_accuracy_m": control.horizontal_accuracy_m,
                "vertical_accuracy_m": control.vertical_accuracy_m,
                "altitude_source": control.altitude_source,
                "vertical_reference": control.vertical_reference,
                "inlier": solution.inliers[index],
                "residual_3d_m": solution.residuals_3d_m[index],
                "residual_horizontal_m": solution.residuals_horizontal_m[index],
                "residual_vertical_m": solution.residuals_vertical_m[index],
            }
        )
    report = {
        "schema": GEOREFERENCE_SCHEMA,
        "ok": True,
        "accepted": True,
        "status": "accepted",
        "dataset_digest": dataset_digest,
        "epsg": solution.crs.epsg,
        "wkt": solution.crs.wkt,
        "crs": {
            "epsg": solution.crs.epsg,
            "zone": solution.crs.zone,
            "hemisphere": solution.crs.hemisphere,
            "wkt": solution.crs.wkt,
            "horizontal_datum": "WGS84",
            "linear_units": "metre",
        },
        "anchor": dict(zip(("x", "y", "z"), solution.anchor_utm_m)),
        "global_transform": solution.global_transform.to_json(),
        "working_transform": solution.working_transform.to_json(),
        "expected_horizontal_accuracy_m": expected_horizontal,
        "expected_vertical_accuracy_m": float(solution.validation["expected_vertical_accuracy_m"]),
        "projected_gps_footprint": gps_extent,
        "controls": controls_json,
        "residuals": dict(solution.validation),
        "validation": {
            "status": "passed",
            "control_geometry": "passed",
            "robust_similarity_3d": "passed",
            "utm_coordinate_plausibility": plausible_utm_extent(solution.crs.epsg, gps_extent),
            "gps_footprint_overlap": "pending_raster_publication",
        },
        "basemap_verification": dict(independent_check) if independent_check is not None else validate_independent_checkpoints([], [], expected_accuracy_m=expected_horizontal),
        "vertical_reference": _vertical_reference_block(solution, gdal_bin=gdal_bin),
    }
    output = Path(path)
    _atomic_text(output, json.dumps(report, indent=2, sort_keys=True) + "\n")
    return output
