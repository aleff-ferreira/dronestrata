# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from .paths import OP_LOG_DIR


PREFLIGHT_SCHEMA = "dronestrata.photo-preflight/v1"
SELECTION_SCHEMA = "dronestrata.photo-selection/v1"
PREFLIGHT_ALGORITHM_VERSION = 3
_THUMBNAIL_SIZE = (256, 256)


def _natural_key(name: str) -> list[Any]:
    import re

    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def photo_set_signature(root: str | Path, names: Sequence[str]) -> str:
    folder = Path(root).expanduser().resolve(strict=False)
    digest = hashlib.sha256()
    digest.update(PREFLIGHT_SCHEMA.encode("ascii"))
    digest.update(str(PREFLIGHT_ALGORITHM_VERSION).encode("ascii"))
    digest.update(str(folder).encode("utf-8", "surrogateescape"))
    for name in sorted(names, key=_natural_key):
        path = folder / name
        try:
            stat = path.stat()
            row = [name, int(stat.st_size), int(stat.st_mtime_ns)]
        except OSError:
            row = [name, None, None]
        digest.update(json.dumps(row, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    return digest.hexdigest()


def _cache_path(root: Path) -> Path:
    key = hashlib.sha256(str(root.resolve(strict=False)).encode("utf-8", "surrogateescape")).hexdigest()[:24]
    return OP_LOG_DIR / "preflight_cache" / f"{key}.json"


def _read_cache(path: Path, signature: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if payload.get("schema") != PREFLIGHT_SCHEMA or payload.get("signature") != signature:
        return None
    payload["cache_hit"] = True
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def _number(value: Any) -> float | None:
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            return float(value.numerator) / float(value.denominator)
        if hasattr(value, "num") and hasattr(value, "den"):
            return float(value.num) / float(value.den)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return float(value[0]) / float(value[1])
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _quick_file_fingerprint(path: Path) -> str | None:
    try:
        size = path.stat().st_size
        digest = hashlib.sha256()
        digest.update(str(size).encode("ascii"))
        with path.open("rb") as stream:
            digest.update(stream.read(65536))
            if size > 131072:
                stream.seek(max(0, size // 2 - 32768))
                digest.update(stream.read(65536))
                stream.seek(max(0, size - 65536))
                digest.update(stream.read(65536))
        return digest.hexdigest()
    except OSError:
        return None


def _perceptual_hash(gray: Image.Image) -> str:
    sample = gray.resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(sample, dtype=np.int16)
    bits = pixels[:, 1:] >= pixels[:, :-1]
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def _capture_timestamp(exif: Any) -> str | None:
    try:
        exif_ifd = exif.get_ifd(0x8769) if exif else {}
        raw = exif_ifd.get(36867) or exif.get(306)
    except Exception:
        raw = None
    if not raw:
        return None
    text = str(raw).strip().replace("\x00", "")
    for pattern in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text[:19], pattern).isoformat()
        except ValueError:
            continue
    return text[:32]


def _inspect_one(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": path.name,
        "readable": False,
        "bytes": None,
        "width": None,
        "height": None,
        "megapixels": None,
        "brightness": None,
        "contrast": None,
        "shadow_clipped_fraction": None,
        "highlight_clipped_fraction": None,
        "sharpness": None,
        "perceptual_hash": None,
        "quick_fingerprint": _quick_file_fingerprint(path),
        "latitude": None,
        "longitude": None,
        "relative_altitude_m": None,
        "absolute_altitude_m": None,
        "global_fix_valid": False,
        "utm_epsg": None,
        "georeference_issue": None,
        "captured_at": None,
        "camera": None,
        "focal_length_mm": None,
        "focal_length_35mm": None,
        "shutter_seconds": None,
        "iso": None,
        "issues": [],
    }
    try:
        record["bytes"] = int(path.stat().st_size)
        with Image.open(path) as image:
            width, height = int(image.width), int(image.height)
            # JPEG decoders can downsample during decode. This keeps a 48 MP
            # survey inspection bounded instead of materializing full RGB
            # frames merely to calculate a 256 px quality thumbnail.
            try:
                image.draft("L", (512, 512))
            except Exception:
                pass
            gray = image.convert("L")
            gray.thumbnail(_THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
            values = np.asarray(gray, dtype=np.float32)
            if values.shape[0] >= 3 and values.shape[1] >= 3:
                laplacian = (
                    4.0 * values[1:-1, 1:-1]
                    - values[:-2, 1:-1]
                    - values[2:, 1:-1]
                    - values[1:-1, :-2]
                    - values[1:-1, 2:]
                )
                sharpness = float(np.var(laplacian))
            else:
                sharpness = 0.0
            record.update({
                "readable": width > 0 and height > 0,
                "width": width,
                "height": height,
                "megapixels": round(width * height / 1_000_000.0, 3),
                "brightness": round(float(values.mean()), 2),
                "contrast": round(float(values.std()), 2),
                "shadow_clipped_fraction": round(float(np.mean(values <= 5)), 4),
                "highlight_clipped_fraction": round(float(np.mean(values >= 250)), 4),
                "sharpness": round(sharpness, 3),
                "perceptual_hash": _perceptual_hash(gray),
            })
            exif = image.getexif()
            exif_ifd = exif.get_ifd(0x8769) if exif else {}
            make = str(exif.get(271) or "").strip() if exif else ""
            model = str(exif.get(272) or "").strip() if exif else ""
            record["camera"] = " ".join(part for part in (make, model) if part) or None
            record["captured_at"] = _capture_timestamp(exif)
            record["focal_length_mm"] = _number(exif_ifd.get(37386))
            record["focal_length_35mm"] = _number(exif_ifd.get(41989))
            record["shutter_seconds"] = _number(exif_ifd.get(33434))
            record["iso"] = _number(exif_ifd.get(34855))
    except Exception as exc:
        record["decode_error"] = str(exc)[:240]
        return record

    # Use the established EXIF/XMP parser so DJI altitude references remain
    # identical across flight planning, georeferencing, and photo preflight.
    try:
        from .capture_success import _extract_photo_point

        point = _extract_photo_point(path, include_quality=False)
        record.update({
            "latitude": point.lat,
            "longitude": point.lon,
            "relative_altitude_m": point.relative_altitude_m,
            "absolute_altitude_m": point.absolute_altitude_m,
            "captured_at": point.captured_at or record["captured_at"],
        })
    except Exception:
        pass
    try:
        from .georeference import GeoreferenceError, choose_utm_crs, extract_geo_fix
    except Exception as exc:
        record["georeference_issue"] = {"code": "metadata_read_failed", "message": str(exc)[:180]}
    else:
        try:
            fix = extract_geo_fix(path)
            crs = choose_utm_crs([fix])
            record.update({
                "latitude": fix.latitude,
                "longitude": fix.longitude,
                "absolute_altitude_m": fix.altitude_m,
                "global_fix_valid": True,
                "utm_epsg": crs.epsg,
                "horizontal_accuracy_m": fix.horizontal_accuracy_m,
                "vertical_accuracy_m": fix.vertical_accuracy_m,
                "altitude_source": fix.altitude_source,
            })
        except GeoreferenceError as exc:
            record["georeference_issue"] = exc.to_json()
        except Exception as exc:
            record["georeference_issue"] = {"code": "metadata_read_failed", "message": str(exc)[:180]}
    return record


def _median(values: Iterable[float | None]) -> float | None:
    cleaned = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return statistics.median(cleaned) if cleaned else None


def _mad(values: Sequence[float], center: float | None = None) -> float:
    if not values:
        return 0.0
    midpoint = statistics.median(values) if center is None else center
    return statistics.median(abs(value - midpoint) for value in values)


def _hamming(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _ordered(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(records, key=lambda item: (str(item.get("captured_at") or ""), _natural_key(str(item["name"]))))


def _local_xy(records: Sequence[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    geotagged = [item for item in records if item.get("latitude") is not None and item.get("longitude") is not None]
    if not geotagged:
        return {}
    lat0 = statistics.median(float(item["latitude"]) for item in geotagged)
    lon0 = statistics.median(float(item["longitude"]) for item in geotagged)
    scale_x = 111_320.0 * max(0.01, math.cos(math.radians(lat0)))
    return {
        str(item["name"]): (
            (float(item["longitude"]) - lon0) * scale_x,
            (float(item["latitude"]) - lat0) * 110_540.0,
        )
        for item in geotagged
    }


def _footprint(record: Mapping[str, Any]) -> tuple[float, float] | None:
    altitude = _number(record.get("relative_altitude_m"))
    focal = _number(record.get("focal_length_mm"))
    focal35 = _number(record.get("focal_length_35mm"))
    width = _number(record.get("width"))
    height = _number(record.get("height"))
    if not altitude or not focal or not focal35 or not width or not height or altitude <= 0:
        return None
    sensor_width = focal * 36.0 / focal35
    sensor_height = sensor_width * height / width
    return altitude * sensor_width / focal, altitude * sensor_height / focal


def _coverage_assessment(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    positions = _local_xy(records)
    geotagged = [item for item in _ordered(records) if item["name"] in positions]
    footprints = [size for item in geotagged if (size := _footprint(item)) is not None]
    median_width = _median(size[0] for size in footprints)
    median_height = _median(size[1] for size in footprints)
    conservative_span = min(median_width or 0.0, median_height or 0.0)
    spacings: list[float] = []
    overlaps: list[float] = []
    for left, right in zip(geotagged, geotagged[1:]):
        lx, ly = positions[str(left["name"])]
        rx, ry = positions[str(right["name"])]
        distance = math.hypot(rx - lx, ry - ly)
        spacings.append(distance)
        if conservative_span > 0:
            overlaps.append(max(-1.0, min(1.0, 1.0 - distance / conservative_span)))
    median_spacing = _median(spacings)
    median_overlap = _median(overlaps)
    gap_threshold = max(
        (median_spacing or 0.0) * 3.0,
        conservative_span * 1.05,
        40.0,
    )
    gaps = [
        {
            "from_image": geotagged[index]["name"],
            "to_image": geotagged[index + 1]["name"],
            "distance_m": round(distance, 1),
        }
        for index, distance in enumerate(spacings)
        if distance > gap_threshold
    ]

    degrees: list[int] = []
    component_count = 0
    if geotagged and conservative_span > 0:
        adjacency: list[set[int]] = [set() for _ in geotagged]
        neighbor_radius = conservative_span * 0.9
        for left_index, left in enumerate(geotagged):
            lx, ly = positions[str(left["name"])]
            for right_index in range(left_index + 1, len(geotagged)):
                rx, ry = positions[str(geotagged[right_index]["name"])]
                if math.hypot(rx - lx, ry - ly) <= neighbor_radius:
                    adjacency[left_index].add(right_index)
                    adjacency[right_index].add(left_index)
        degrees = [len(neighbors) for neighbors in adjacency]
        remaining = set(range(len(adjacency)))
        while remaining:
            component_count += 1
            stack = [remaining.pop()]
            while stack:
                node = stack.pop()
                linked = adjacency[node] & remaining
                remaining.difference_update(linked)
                stack.extend(linked)

    geometry_ratio = None
    if len(positions) >= 3:
        coordinates = np.asarray(list(positions.values()), dtype=np.float64)
        covariance = np.cov(coordinates, rowvar=False)
        eigenvalues = np.sort(np.linalg.eigvalsh(covariance))
        if eigenvalues[-1] > 0:
            geometry_ratio = float(eigenvalues[0] / eigenvalues[-1])
    status = "unknown"
    if len(geotagged) >= max(3, len(records) * 0.5) and conservative_span > 0:
        status = "good"
        if (median_overlap is not None and median_overlap < 0.55) or gaps or component_count > 1:
            status = "weak"
    return {
        "status": status,
        "method": "gps_camera_footprint_prediction",
        "geotagged_images": len(geotagged),
        "footprint_images": len(footprints),
        "median_footprint_width_m": round(median_width, 2) if median_width is not None else None,
        "median_footprint_height_m": round(median_height, 2) if median_height is not None else None,
        "median_spacing_m": round(median_spacing, 2) if median_spacing is not None else None,
        "predicted_median_overlap": round(median_overlap, 3) if median_overlap is not None else None,
        "gap_count": len(gaps),
        "gaps": gaps[:30],
        "predicted_graph_components": component_count or None,
        "median_neighbor_count": round(_median(degrees), 1) if degrees else None,
        "planarity_ratio": round(geometry_ratio, 4) if geometry_ratio is not None else None,
        "limitation": "Overlap is predicted from photo GPS and camera footprint; tie-point overlap is measured during alignment.",
    }


def _motion_assessment(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ordered = _ordered(records)
    positions = _local_xy(ordered)
    samples: list[dict[str, Any]] = []
    for left, right in zip(ordered, ordered[1:]):
        if left["name"] not in positions or right["name"] not in positions:
            continue
        try:
            left_time = datetime.fromisoformat(str(left.get("captured_at") or ""))
            right_time = datetime.fromisoformat(str(right.get("captured_at") or ""))
            elapsed = (right_time - left_time).total_seconds()
        except ValueError:
            continue
        if not 0.05 <= elapsed <= 30.0:
            continue
        shutter = _number(right.get("shutter_seconds")) or _number(left.get("shutter_seconds"))
        footprint = _footprint(right) or _footprint(left)
        width = _number(right.get("width")) or _number(left.get("width"))
        height = _number(right.get("height")) or _number(left.get("height"))
        if not shutter or not footprint or not width or not height or shutter <= 0:
            continue
        lx, ly = positions[str(left["name"])]
        rx, ry = positions[str(right["name"])]
        speed = math.hypot(rx - lx, ry - ly) / elapsed
        ground_sample_m = min(footprint[0] / width, footprint[1] / height)
        if ground_sample_m <= 0:
            continue
        displacement_px = speed * shutter / ground_sample_m
        samples.append({
            "image": right["name"],
            "speed_m_s": round(speed, 2),
            "shutter_seconds": round(shutter, 7),
            "predicted_exposure_displacement_px": round(displacement_px, 2),
        })
    displacements = [float(item["predicted_exposure_displacement_px"]) for item in samples]
    risky = [item for item in samples if float(item["predicted_exposure_displacement_px"]) > 1.5]
    return {
        "status": "risk_detected" if risky else "measured" if samples else "not_observable",
        "sample_count": len(samples),
        "risk_count": len(risky),
        "p90_exposure_displacement_px": round(float(np.percentile(displacements, 90)), 2) if displacements else None,
        "maximum_exposure_displacement_px": round(max(displacements), 2) if displacements else None,
        "risk_samples": risky[:30],
        "limitation": "Exposure displacement is a GPS-speed and shutter proxy; rolling-shutter skew requires camera readout timing or measured line deformation during alignment.",
    }


def _finding(
    code: str,
    severity: str,
    title: str,
    message: str,
    action: str,
    *,
    files: Sequence[str] = (),
    measured: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "title": title,
        "message": message,
        "recommended_action": action,
        "files": list(files[:30]),
        "measured": dict(measured or {}),
    }


def _full_hash(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _duplicate_groups(root: Path, records: Sequence[dict[str, Any]]) -> tuple[list[list[str]], list[list[str]]]:
    quick: dict[tuple[int | None, str | None], list[dict[str, Any]]] = {}
    for record in records:
        quick.setdefault((record.get("bytes"), record.get("quick_fingerprint")), []).append(record)
    exact: list[list[str]] = []
    for candidates in quick.values():
        if len(candidates) < 2:
            continue
        confirmed: dict[str | None, list[str]] = {}
        for item in candidates:
            confirmed.setdefault(_full_hash(root / str(item["name"])), []).append(str(item["name"]))
        exact.extend(sorted(group, key=_natural_key) for key, group in confirmed.items() if key and len(group) > 1)

    # Near duplicates are evidence only. They are never removed automatically.
    perceptual: list[list[str]] = []
    available = [item for item in records if item.get("perceptual_hash")]
    claimed: set[str] = set(name for group in exact for name in group)
    for index, left in enumerate(available):
        if left["name"] in claimed:
            continue
        group = [str(left["name"])]
        for right in available[index + 1:]:
            if right["name"] in claimed:
                continue
            if _hamming(str(left["perceptual_hash"]), str(right["perceptual_hash"])) <= 2:
                group.append(str(right["name"]))
        if len(group) > 1:
            perceptual.append(sorted(group, key=_natural_key))
            claimed.update(group)
    return exact, perceptual


def _safe_exclusions(
    records: Sequence[dict[str, Any]],
    exact_groups: Sequence[Sequence[str]],
    severe: set[str],
    coverage: Mapping[str, Any],
) -> tuple[list[str], dict[str, str]]:
    exclusions: list[str] = []
    reasons: dict[str, str] = {}
    for group in exact_groups:
        for duplicate in group[1:]:
            exclusions.append(duplicate)
            reasons[duplicate] = f"Byte-identical repeat of {group[0]}"

    positions = _local_xy(records)
    span = min(
        float(coverage.get("median_footprint_width_m") or 0),
        float(coverage.get("median_footprint_height_m") or 0),
    )
    retained = [item for item in records if item["name"] not in exclusions and item["name"] not in severe]
    cap = max(1, int(len(records) * 0.05))
    for name in sorted(severe, key=_natural_key):
        if len(exclusions) >= cap + sum(max(0, len(group) - 1) for group in exact_groups):
            break
        if name not in positions or span <= 0:
            continue
        x, y = positions[name]
        redundant_neighbors = sum(
            1
            for item in retained
            if item["name"] in positions
            and math.hypot(positions[str(item["name"])][0] - x, positions[str(item["name"])][1] - y) <= span * 0.65
        )
        if redundant_neighbors >= 2 and len(records) - len(exclusions) > 3:
            exclusions.append(name)
            reasons[name] = "Severe image defect with overlapping neighboring coverage"
    return sorted(set(exclusions), key=_natural_key), reasons


def assess_photo_set(
    root: str | Path,
    names: Sequence[str],
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    folder = Path(root).expanduser().resolve(strict=False)
    ordered_names = sorted((str(name) for name in names), key=_natural_key)
    signature = photo_set_signature(folder, ordered_names)
    cache_path = _cache_path(folder)
    if use_cache and (cached := _read_cache(cache_path, signature)) is not None:
        return cached

    workers = min(2, max(1, len(ordered_names)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="photo-preflight") as pool:
        records = list(pool.map(lambda name: _inspect_one(folder / name), ordered_names))
    readable = [record for record in records if record.get("readable")]
    exact_groups, near_groups = _duplicate_groups(folder, readable)
    sharpness_median = _median(item.get("sharpness") for item in readable)
    contrast_median = _median(item.get("contrast") for item in readable)
    severe_blur: list[str] = []
    review_blur: list[str] = []
    severe_exposure: list[str] = []
    review_exposure: list[str] = []
    for item in readable:
        sharpness = float(item.get("sharpness") or 0)
        brightness = float(item.get("brightness") or 0)
        clipped = max(float(item.get("shadow_clipped_fraction") or 0), float(item.get("highlight_clipped_fraction") or 0))
        if sharpness_median and sharpness_median >= 12:
            if sharpness < max(3.0, sharpness_median * 0.20):
                severe_blur.append(str(item["name"]))
                item["issues"].append("severe_blur")
            elif sharpness < sharpness_median * 0.42:
                review_blur.append(str(item["name"]))
                item["issues"].append("soft_focus")
        if brightness <= 18 or brightness >= 238 or clipped >= 0.65:
            severe_exposure.append(str(item["name"]))
            item["issues"].append("severe_exposure")
        elif brightness <= 32 or brightness >= 224 or clipped >= 0.35:
            review_exposure.append(str(item["name"]))
            item["issues"].append("exposure_risk")

    coverage = _coverage_assessment(readable)
    motion = _motion_assessment(readable)
    severe = set(severe_blur) | set(severe_exposure)
    exclusions, exclusion_reasons = _safe_exclusions(readable, exact_groups, severe, coverage)
    gps = [item for item in readable if item.get("latitude") is not None and item.get("longitude") is not None]
    complete_3d_gps = [item for item in readable if item.get("global_fix_valid") is True]
    georeference_issues: dict[str, int] = {}
    for item in readable:
        issue = item.get("georeference_issue")
        if isinstance(issue, Mapping) and issue.get("code"):
            code = str(issue["code"])
            georeference_issues[code] = georeference_issues.get(code, 0) + 1
    utm_epsgs = sorted({int(item["utm_epsg"]) for item in complete_3d_gps if item.get("utm_epsg") is not None})
    timed = [item for item in readable if item.get("captured_at")]
    relative_altitudes = [float(item["relative_altitude_m"]) for item in readable if item.get("relative_altitude_m") is not None]
    altitude_median = _median(relative_altitudes)
    altitude_mad = _mad(relative_altitudes, altitude_median) if relative_altitudes else 0.0
    altitude_outliers = [
        str(item["name"])
        for item in readable
        if item.get("relative_altitude_m") is not None
        and altitude_median is not None
        and abs(float(item["relative_altitude_m"]) - altitude_median) > max(15.0, altitude_mad * 6.0)
    ]

    camera_groups: dict[str, list[str]] = {}
    for item in readable:
        key = " | ".join([
            str(item.get("camera") or "Unknown camera"),
            f"{item.get('width')}x{item.get('height')}",
            f"{float(item['focal_length_mm']):.2f}mm" if item.get("focal_length_mm") else "unknown focal",
        ])
        camera_groups.setdefault(key, []).append(str(item["name"]))

    findings: list[dict[str, Any]] = []
    if exact_groups:
        duplicate_files = [name for group in exact_groups for name in group[1:]]
        findings.append(_finding(
            "exact_duplicates", "warning", "Repeated frames found",
            f"{len(duplicate_files)} byte-identical repeat(s) add no new coverage.",
            "Use the automatic clean set, or keep every readable photo in Expert controls.",
            files=duplicate_files,
            measured={"duplicate_groups": len(exact_groups), "excluded_repeats": len(duplicate_files)},
        ))
    if severe_blur or review_blur:
        files = [*severe_blur, *review_blur]
        findings.append(_finding(
            "image_sharpness", "error" if len(severe_blur) >= max(3, len(readable) * 0.1) else "warning",
            "Soft images need attention",
            f"{len(severe_blur)} severe and {len(review_blur)} possible soft frame(s) differ from this flight's sharpness baseline.",
            "Recapture affected coverage when many adjacent frames are soft; isolated redundant frames can be excluded.",
            files=files,
            measured={"median_sharpness": round(sharpness_median or 0, 3), "severe_count": len(severe_blur), "review_count": len(review_blur)},
        ))
    if severe_exposure or review_exposure:
        files = [*severe_exposure, *review_exposure]
        findings.append(_finding(
            "image_exposure", "error" if len(severe_exposure) >= max(3, len(readable) * 0.1) else "warning",
            "Exposure limits feature detail",
            f"{len(severe_exposure)} severe and {len(review_exposure)} possible exposure issue(s) were measured.",
            "Recapture contiguous clipped areas; radiometric balancing cannot restore clipped image detail.",
            files=files,
            measured={"severe_count": len(severe_exposure), "review_count": len(review_exposure)},
        ))
    if len(gps) < len(readable):
        missing = [str(item["name"]) for item in readable if item not in gps]
        findings.append(_finding(
            "missing_gps", "error" if len(gps) < max(3, len(readable) * 0.5) else "warning",
            "Some photos have no position",
            f"GPS coordinates were read from {len(gps)} of {len(readable)} readable photos.",
            "Use GCPs for absolute positioning when photo GPS is sparse, or restore the original camera files with metadata.",
            files=missing,
            measured={"gps_count": len(gps), "photo_count": len(readable)},
        ))
    if gps and len(complete_3d_gps) < 6:
        invalid_global_fixes = [str(item["name"]) for item in readable if item.get("global_fix_valid") is not True]
        findings.append(_finding(
            "incomplete_3d_gps", "error", "Photo GPS lacks enough elevations",
            f"Only {len(complete_3d_gps)} photo(s) contain complete latitude, longitude, and absolute altitude; six are required for a robust 3D global fit.",
            "Restore the original drone files with GPS altitude, or provide surveyed ground control before building a UTM product.",
            files=invalid_global_fixes,
            measured={
                "complete_3d_gps_count": len(complete_3d_gps),
                "minimum": 6,
                "horizontal_gps_count": len(gps),
                "issue_counts": georeference_issues,
            },
        ))
    if len(utm_epsgs) > 1:
        findings.append(_finding(
            "gps_crs_inconsistent", "error", "Photo positions cross UTM zones",
            f"Valid photo fixes resolve to multiple metric coordinate systems: {', '.join(f'EPSG:{code}' for code in utm_epsgs)}.",
            "Split the flight at the coordinate-system boundary or use one suitable project CRS through a ground-control workflow.",
            measured={"epsg_codes": utm_epsgs},
        ))
    if coverage.get("status") == "weak":
        findings.append(_finding(
            "predicted_overlap", "warning", "Flight coverage may be weak",
            "GPS and camera-footprint prediction found low overlap, a path gap, or disconnected coverage.",
            "Inspect the marked flight intervals and add cross-flight imagery before the final survey when possible.",
            files=[name for gap in coverage.get("gaps", []) for name in (gap["from_image"], gap["to_image"])],
            measured={key: coverage.get(key) for key in ("predicted_median_overlap", "gap_count", "predicted_graph_components", "median_neighbor_count")},
        ))
    if motion.get("status") == "risk_detected":
        motion_files = [str(item["image"]) for item in motion.get("risk_samples", [])]
        findings.append(_finding(
            "motion_smear_risk", "warning", "Camera motion may soften detail",
            f"{motion.get('risk_count', 0)} exposure(s) have more than 1.5 px of predicted motion during the recorded shutter time.",
            "Inspect these frames at full resolution; use a faster shutter or slower flight on a recapture when the displacement is visible.",
            files=motion_files,
            measured={
                "p90_exposure_displacement_px": motion.get("p90_exposure_displacement_px"),
                "maximum_exposure_displacement_px": motion.get("maximum_exposure_displacement_px"),
            },
        ))
    if altitude_outliers:
        findings.append(_finding(
            "altitude_inconsistency", "warning", "Flight height changes abruptly",
            f"{len(altitude_outliers)} photo(s) differ strongly from the median DJI relative altitude.",
            "Confirm these frames belong to the same flight and that terrain-following height changes are intentional.",
            files=altitude_outliers,
            measured={"median_relative_altitude_m": round(altitude_median or 0, 2), "mad_m": round(altitude_mad, 2)},
        ))
    if len(camera_groups) > 1:
        findings.append(_finding(
            "camera_groups", "info", "Multiple camera calibrations required",
            f"{len(camera_groups)} camera, focal-length, or image-size group(s) were detected.",
            "DroneStrata will calibrate these groups separately; confirm mixed cameras belong to the same survey.",
            measured={"camera_group_count": len(camera_groups)},
        ))
    if near_groups:
        findings.append(_finding(
            "near_duplicates", "info", "Visually similar frames detected",
            f"{len(near_groups)} visually similar group(s) will be retained because similarity alone does not prove duplication.",
            "No action is required unless the frames are known exports of the same capture.",
            measured={"group_count": len(near_groups)},
        ))
    if sharpness_median is not None and sharpness_median < 12 and contrast_median is not None and contrast_median < 28:
        findings.append(_finding(
            "low_visual_texture", "warning", "The scene has limited feature texture",
            "The flight-wide edge and contrast measurements are low, so blur cannot be separated confidently from scene texture.",
            "Add oblique or cross-grid imagery for repetitive vegetation and let alignment measure actual tie-point support.",
            measured={"median_sharpness": round(sharpness_median, 3), "median_contrast": round(contrast_median, 3)},
        ))

    error_count = sum(1 for item in findings if item["severity"] == "error")
    warning_count = sum(1 for item in findings if item["severity"] == "warning")
    unique_count = len(readable) - sum(max(0, len(group) - 1) for group in exact_groups)
    if len(readable) < 3 or unique_count < 3:
        status = "blocked"
    elif error_count:
        status = "needs_review"
    elif exclusions or warning_count:
        status = "ready_with_adaptations"
    else:
        status = "ready"
    payload: dict[str, Any] = {
        "schema": PREFLIGHT_SCHEMA,
        "algorithm_version": PREFLIGHT_ALGORITHM_VERSION,
        "signature": signature,
        "cache_hit": False,
        "status": status,
        "summary": {
            "photo_count": len(records),
            "readable_count": len(readable),
            "usable_count": max(0, len(readable) - len(exclusions)),
            "gps_count": len(gps),
            "complete_3d_gps_count": len(complete_3d_gps),
            "datetime_count": len(timed),
            "severe_blur_count": len(severe_blur),
            "exposure_issue_count": len(severe_exposure) + len(review_exposure),
            "exact_duplicate_count": sum(max(0, len(group) - 1) for group in exact_groups),
            "recommended_exclusion_count": len(exclusions),
            "finding_count": len(findings),
        },
        "thresholds": {
            "sharpness_baseline": round(sharpness_median, 3) if sharpness_median is not None else None,
            "contrast_baseline": round(contrast_median, 3) if contrast_median is not None else None,
            "method": "flight_relative_robust_thresholds",
        },
        "coverage": coverage,
        "motion": motion,
        "georeference": {
            "status": "ready" if len(complete_3d_gps) >= 6 and len(utm_epsgs) == 1 else "insufficient_or_inconsistent",
            "complete_3d_gps_count": len(complete_3d_gps),
            "minimum_complete_3d_gps_count": 6,
            "utm_epsg": utm_epsgs[0] if len(utm_epsgs) == 1 else None,
            "utm_epsg_candidates": utm_epsgs,
            "issue_counts": georeference_issues,
            "accuracy_claim": "consumer_gnss_estimate_only",
        },
        "altitude": {
            "relative_altitude_count": len(relative_altitudes),
            "median_m": round(altitude_median, 2) if altitude_median is not None else None,
            "mad_m": round(altitude_mad, 2),
            "outlier_count": len(altitude_outliers),
            "reference": "dji_xmp_relative_to_takeoff",
        },
        "camera_groups": [
            {"calibration_group": key, "photo_count": len(group), "sample_images": group[:8]}
            for key, group in sorted(camera_groups.items())
        ],
        "findings": findings,
        "recommended_exclusions": exclusions,
        "exclusion_reasons": exclusion_reasons,
        "exact_duplicate_groups": exact_groups,
        "near_duplicate_groups": near_groups,
        "images": records,
        "observability": [
            {"check": "sharpness_exposure_duplicates", "stage": "measured_before_build"},
            {"check": "overlap_coverage_geometry", "stage": "predicted_before_build_then_measured_during_alignment"},
            {"check": "rolling_shutter", "stage": "motion_smear_proxy_only_without_camera_readout_and_imu"},
            {"check": "moving_objects", "stage": "measured_after_alignment_by_multiview_consensus"},
            {"check": "absolute_accuracy", "stage": "estimated_from_gnss_or_validated_by_gcp_checkpoints"},
        ],
    }
    _write_json_atomic(cache_path, payload)
    return payload


def prepare_selected_photo_set(
    source: str | Path,
    excluded_names: Sequence[str],
    *,
    expected_signature: str | None = None,
) -> dict[str, Any]:
    root = Path(source).expanduser().resolve(strict=False)
    names = sorted(
        (item.name for item in root.iterdir() if item.is_file() and item.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}),
        key=_natural_key,
    )
    signature = photo_set_signature(root, names)
    if expected_signature and expected_signature != signature:
        raise ValueError(
            "The photo folder changed after inspection. Inspect it again before applying automatic image exclusions."
        )
    allowed_names = set(names)
    excluded = sorted({str(name) for name in excluded_names if str(name) in allowed_names}, key=_natural_key)
    included = [name for name in names if name not in set(excluded)]
    if len(included) < 3:
        raise ValueError("Automatic image selection would leave fewer than three photos; keep all photos or recapture the survey.")
    if not excluded:
        return {
            "schema": SELECTION_SCHEMA,
            "policy": "safe_auto",
            "source": str(root),
            "effective_path": str(root),
            "source_signature": signature,
            "input_count": len(names),
            "included_count": len(names),
            "excluded_count": 0,
            "included_images": names,
            "excluded_images": [],
            "cache_hit": True,
        }

    selection_key = hashlib.sha256(
        json.dumps([signature, excluded], separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:24]
    target = OP_LOG_DIR / "photo_sets" / selection_key
    manifest_path = target / "selection.json"
    expected_manifest = {
        "schema": SELECTION_SCHEMA,
        "policy": "safe_auto",
        "source": str(root),
        "effective_path": str(target),
        "source_signature": signature,
        "input_count": len(names),
        "included_count": len(included),
        "excluded_count": len(excluded),
        "included_images": included,
        "excluded_images": excluded,
    }
    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        existing = None
    if existing == expected_manifest:
        try:
            cache_valid = all(os.path.samefile(root / name, target / name) for name in included)
        except OSError:
            cache_valid = False
        if cache_valid:
            return {**expected_manifest, "cache_hit": True}

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{selection_key}.{os.getpid()}.tmp"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(mode=0o700)
    try:
        for name in included:
            source_path = root / name
            destination = staging / name
            try:
                os.link(source_path, destination)
            except OSError:
                try:
                    destination.symlink_to(source_path)
                except OSError as exc:
                    raise RuntimeError(
                        "DroneStrata could not create the reversible filtered photo view on this filesystem. "
                        "Choose 'Keep every readable photo' or move the project to a filesystem that supports links."
                    ) from exc
        _write_json_atomic(staging / "selection.json", expected_manifest)
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {**expected_manifest, "cache_hit": False}
