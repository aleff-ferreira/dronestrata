# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared, evidence-based output contract for every reconstruction engine.

The contract deliberately separates three questions which used to be conflated:

* are the raster files real and readable;
* are they the promised geospatial products; and
* did the quality gate accept them (possibly after an explicit user override).

COLMAP, MicMac, and ODM can all emit this JSON document.  Consumers should use
``state`` rather than inferring success from filenames or log messages.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .process_guard import guarded_popen, terminate_guarded_process


PRODUCT_CONTRACT_SCHEMA = "dronestrata.product-contract/v1"
PRODUCT_CONTRACT_VERSION = 1
PRODUCT_BUNDLE_SCHEMA = "dronestrata.product-bundle/v1"
PREVIEW_RENDER_CONTRACT_SCHEMA = "dronestrata.preview-render-contract/v1"
QA_SCHEMA = "dronestrata.qa/v1"
DATASET_FINGERPRINT_SCHEMA = "dronestrata.dataset-fingerprint/v1"

PRODUCT_STATES = frozenset({"accepted", "rejected", "unreferenced", "invalid"})
QA_STATES = frozenset({"passed", "failed", "overridden"})
RASTER_STATES = frozenset({"valid", "missing", "corrupt", "incompatible"})

QA_CORE_METRICS = (
    "coverage_within_footprint_union",
    "coverage_of_canvas",
    "largest_fragment_fraction",
    "images_contributing",
    "sharpness_laplacian_var",
    "color_mean_rgb",
    "color_std_rgb",
)

# These diagnostics need independently warped source views (or the COLMAP
# winner/runner-up buffers).  ODM and some MicMac builds do not retain those
# views.  A producer must explicitly say that a diagnostic was not observable;
# simply omitting it still fails closed.
QA_OVERLAP_METRICS = (
    "seam_visibility_ratio",
    "local_displacement_p90_m",
    "overlap_color_diff_mean",
)
QA_REQUIRED_METRICS = QA_CORE_METRICS + QA_OVERLAP_METRICS
QA_EVIDENCE_STATES = frozenset({"measured", "estimated", "not_observable", "not_applicable", "error"})

PHOTO_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".tif", ".tiff", ".dng", ".png", ".heic", ".heif"}
)

_PIL_LOCK = threading.Lock()
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ProductValidationCancelled(RuntimeError):
    """Raised when the operator cancels a full raster decode/hash gate."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _issue(
    code: str,
    message: str,
    *,
    severity: str = "error",
    overrideable: bool = False,
    **context: Any,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "code": code,
        "message": message,
        "severity": severity,
        "overrideable": bool(overrideable),
    }
    if context:
        result["context"] = context
    return result


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json_copy(value: Any) -> Any:
    """Return a deep JSON copy and reject NaN, paths, and other non-JSON values."""

    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))


def _sha256_file(
    path: Path,
    chunk_size: int,
    stop_event: threading.Event | None = None,
) -> tuple[str, os.stat_result]:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            if stop_event is not None and stop_event.is_set():
                raise ProductValidationCancelled("Product integrity validation cancelled by operator")
            digest.update(chunk)
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise RuntimeError(f"Dataset file changed while it was being fingerprinted: {path}")
    return digest.hexdigest(), after


def fingerprint_dataset(
    source: str | Path | Iterable[str | Path],
    *,
    root: str | Path | None = None,
    extensions: Iterable[str] | None = PHOTO_EXTENSIONS,
    recursive: bool = True,
    chunk_size: int = 4 * 1024 * 1024,
    allow_empty: bool = False,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Hash dataset file contents and return a stable, folder-independent manifest.

    Directory inputs are filtered to common photo extensions by default.  Explicit
    file iterables are also filtered unless ``extensions=None`` is passed.  Paths,
    sizes, and per-file content hashes are included in the aggregate hash so a
    renamed, added, removed, or modified photo creates a different dataset id.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    suffixes = None if extensions is None else {
        suffix.lower() if str(suffix).startswith(".") else f".{str(suffix).lower()}"
        for suffix in extensions
    }

    if isinstance(source, (str, Path)):
        source_path = Path(source).expanduser().resolve()
        if source_path.is_dir():
            base = Path(root).expanduser().resolve() if root is not None else source_path
            iterator = source_path.rglob("*") if recursive else source_path.glob("*")
            paths = [path.resolve() for path in iterator if path.is_file()]
        elif source_path.is_file():
            base = Path(root).expanduser().resolve() if root is not None else source_path.parent
            paths = [source_path]
        else:
            raise FileNotFoundError(source_path)
    else:
        paths = [Path(path).expanduser().resolve() for path in source]
        if any(not path.is_file() for path in paths):
            missing = next(path for path in paths if not path.is_file())
            raise FileNotFoundError(missing)
        if root is not None:
            base = Path(root).expanduser().resolve()
        elif paths:
            base = Path(os.path.commonpath([str(path.parent) for path in paths]))
        else:
            base = Path.cwd().resolve()

    if suffixes is not None:
        paths = [path for path in paths if path.suffix.lower() in suffixes]
    paths = sorted(set(paths), key=lambda path: path.as_posix().casefold())
    if not paths and not allow_empty:
        raise ValueError("No dataset files matched the requested extensions")

    aggregate = hashlib.sha256()
    aggregate.update(b"dronestrata-dataset-content-v1\0")
    files: list[dict[str, Any]] = []
    total_bytes = 0
    for path in paths:
        try:
            relative = path.relative_to(base).as_posix()
        except ValueError:
            relative = path.name
        file_digest, stat = _sha256_file(path, chunk_size, stop_event)
        encoded_name = relative.encode("utf-8", errors="surrogatepass")
        aggregate.update(len(encoded_name).to_bytes(8, "big"))
        aggregate.update(encoded_name)
        aggregate.update(stat.st_size.to_bytes(8, "big"))
        aggregate.update(bytes.fromhex(file_digest))
        files.append({"path": relative, "size": stat.st_size, "sha256": file_digest})
        total_bytes += stat.st_size

    return {
        "schema": DATASET_FINGERPRINT_SCHEMA,
        "algorithm": "sha256",
        "digest": aggregate.hexdigest(),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }


def normalise_extent(extent: Any) -> tuple[float, float, float, float]:
    """Normalise ``[minx, miny, maxx, maxy]`` or an equivalent mapping."""

    if isinstance(extent, Mapping):
        key_sets = (
            ("min_x", "min_y", "max_x", "max_y"),
            ("minx", "miny", "maxx", "maxy"),
            ("west", "south", "east", "north"),
        )
        values: Sequence[Any] | None = None
        for keys in key_sets:
            if all(key in extent for key in keys):
                values = [extent[key] for key in keys]
                break
        if values is None:
            raise ValueError("Extent mapping needs min/max x/y coordinates")
    elif isinstance(extent, Sequence) and not isinstance(extent, (str, bytes)):
        values = extent
    else:
        raise ValueError("Extent must be a four-value sequence or mapping")
    if len(values) != 4 or not all(_finite_number(value) for value in values):
        raise ValueError("Extent must contain four finite numbers")
    min_x, min_y, max_x, max_y = map(float, values)
    if max_x <= min_x or max_y <= min_y:
        raise ValueError("Extent has zero or negative area")
    return min_x, min_y, max_x, max_y


def footprint_extent(footprint: Mapping[str, Any] | Sequence[Any]) -> tuple[float, float, float, float]:
    """Return an axis-aligned extent for a GeoJSON geometry or coordinate array."""

    coordinates: Any = footprint.get("coordinates") if isinstance(footprint, Mapping) else footprint
    points: list[tuple[float, float]] = []

    def visit(value: Any) -> None:
        if (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and len(value) >= 2
            and _finite_number(value[0])
            and _finite_number(value[1])
        ):
            points.append((float(value[0]), float(value[1])))
            return
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for child in value:
                visit(child)

    visit(coordinates)
    if not points:
        raise ValueError("Footprint contains no finite coordinate pairs")
    return normalise_extent(
        [min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points)]
    )


def _normalise_crs(crs: Any) -> str | None:
    if crs is None:
        return None
    if isinstance(crs, Mapping):
        epsg = crs.get("epsg")
        if isinstance(epsg, int):
            return f"EPSG:{epsg}"
        crs = crs.get("wkt") or crs.get("name")
    text = str(crs).strip()
    if not text:
        return None
    match = re.search(r"EPSG\s*[:\", ]\s*(\d+)", text, re.IGNORECASE)
    return f"EPSG:{match.group(1)}" if match else re.sub(r"\s+", " ", text).casefold()


def compare_extents(
    baseline: Any,
    candidate: Any,
    *,
    baseline_crs: Any = None,
    candidate_crs: Any = None,
    min_baseline_coverage: float = 0.995,
    min_area_ratio: float = 0.995,
) -> dict[str, Any]:
    """Compare extents, emphasizing loss of the accepted baseline footprint."""

    if not (0 <= min_baseline_coverage <= 1) or min_area_ratio < 0:
        raise ValueError("Extent thresholds are out of range")
    bx0, by0, bx1, by1 = normalise_extent(baseline)
    cx0, cy0, cx1, cy1 = normalise_extent(candidate)
    baseline_area = (bx1 - bx0) * (by1 - by0)
    candidate_area = (cx1 - cx0) * (cy1 - cy0)
    intersection = max(0.0, min(bx1, cx1) - max(bx0, cx0)) * max(0.0, min(by1, cy1) - max(by0, cy0))
    union = baseline_area + candidate_area - intersection
    baseline_coverage = intersection / baseline_area
    candidate_coverage = intersection / candidate_area
    area_ratio = candidate_area / baseline_area
    base_crs = _normalise_crs(baseline_crs)
    cand_crs = _normalise_crs(candidate_crs)
    crs_match = base_crs is None or cand_crs is None or base_crs == cand_crs
    regressed = (
        not crs_match
        or baseline_coverage < min_baseline_coverage
        or area_ratio < min_area_ratio
    )
    return {
        "baseline": [bx0, by0, bx1, by1],
        "candidate": [cx0, cy0, cx1, cy1],
        "baseline_area": baseline_area,
        "candidate_area": candidate_area,
        "intersection_area": intersection,
        "baseline_coverage": baseline_coverage,
        "candidate_coverage": candidate_coverage,
        "intersection_over_union": intersection / union if union else 0.0,
        "area_ratio": area_ratio,
        "crs_match": crs_match,
        "regressed": regressed,
    }


def compare_footprints(baseline: Any, candidate: Any, **kwargs: Any) -> dict[str, Any]:
    """Compare GeoJSON footprints through their conservative axis-aligned bounds."""

    result = compare_extents(footprint_extent(baseline), footprint_extent(candidate), **kwargs)
    result["comparison"] = "axis-aligned-footprint-bounds"
    return result


def _find_gdalinfo(explicit: str | Path | None) -> Path | None:
    from .paths import MANAGED_TOOLS_ROOT

    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() and os.access(path, os.X_OK) else None
    configured = os.environ.get("DRONESTRATA_GDALINFO")
    candidates = [Path(configured)] if configured else []
    on_path = shutil.which("gdalinfo")
    if on_path:
        candidates.append(Path(on_path))
    candidates.extend([
        MANAGED_TOOLS_ROOT / "env" / "bin" / "gdalinfo",
        MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / "gdalinfo",
        MANAGED_TOOLS_ROOT / "env_micmac_build" / "bin" / "gdalinfo",
    ])
    return next((path for path in candidates if path.is_file() and os.access(path, os.X_OK)), None)


def _epsg_from_wkt(wkt: str) -> int | None:
    codes = [int(value) for value in re.findall(r'ID\s*\[\s*"EPSG"\s*,\s*(\d+)\s*\]', wkt, re.IGNORECASE)]
    utm = next((code for code in reversed(codes) if 32601 <= code <= 32660 or 32701 <= code <= 32760), None)
    return utm if utm is not None else (codes[-1] if codes else None)


def _is_utm(epsg: int | None, wkt: str | None) -> bool:
    if epsg is not None and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        return True
    text = wkt or ""
    return bool(re.search(r"UTM\s+zone\s+\d{1,2}[NS]?", text, re.IGNORECASE)) and bool(
        re.search(r"Transverse[ _]Mercator", text, re.IGNORECASE)
    )


def _plausible_utm_extent(epsg: int | None, extent: Sequence[Any]) -> tuple[bool, str | None]:
    """Conservative UTM-domain check that rejects local coordinates with a CRS label."""

    if epsg is None or not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        return False, "The raster does not identify a WGS84 UTM zone"
    try:
        min_x, min_y, max_x, max_y = normalise_extent(extent)
    except ValueError as exc:
        return False, str(exc)
    # Standard UTM zone coordinates lie comfortably inside these deliberately
    # tolerant limits.  The easting lower bound is what catches a local COLMAP
    # canvas near zero that was merely assigned an EPSG code.
    if min_x < 100_000.0 or max_x > 900_000.0:
        return False, f"UTM easting range {min_x:.3f}..{max_x:.3f} m is implausible"
    if min_y < -100.0 or max_y > 10_000_100.0:
        return False, f"UTM northing range {min_y:.3f}..{max_y:.3f} m is implausible"
    if max_x - min_x > 1_000_000.0 or max_y - min_y > 10_000_000.0:
        return False, "Raster extent is larger than a plausible single-zone UTM product"
    return True, None


def _pixel_grid_metrics(transform: Sequence[Any]) -> dict[str, float] | None:
    if not _valid_transform(transform):
        return None
    values = [float(value) for value in transform]
    x_size = math.hypot(values[1], values[4])
    y_size = math.hypot(values[2], values[5])
    determinant = values[1] * values[5] - values[2] * values[4]
    orthogonality = abs(values[1] * values[2] + values[4] * values[5]) / max(x_size * y_size, 1e-300)
    return {
        "x_size": x_size,
        "y_size": y_size,
        "pixel_area": abs(determinant),
        "orthogonality_error": orthogonality,
    }


def _numeric_nodata(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _extent_from_transform(transform: Sequence[Any], width: int, height: int) -> list[float]:
    values = [float(value) for value in transform]
    corners = []
    for pixel, line in ((0, 0), (width, 0), (0, height), (width, height)):
        corners.append(
            (
                values[0] + pixel * values[1] + line * values[2],
                values[3] + pixel * values[4] + line * values[5],
            )
        )
    return [
        min(x for x, _ in corners),
        min(y for _, y in corners),
        max(x for x, _ in corners),
        max(y for _, y in corners),
    ]


def _valid_transform(transform: Any) -> bool:
    if not isinstance(transform, Sequence) or isinstance(transform, (str, bytes)) or len(transform) != 6:
        return False
    if not all(_finite_number(value) for value in transform):
        return False
    values = [float(value) for value in transform]
    determinant = values[1] * values[5] - values[2] * values[4]
    scale = max(abs(values[1]), abs(values[2]), abs(values[4]), abs(values[5]), 1e-300)
    return abs(determinant) > scale * scale * 1e-12


def _capture_cancellable(
    command: list[str],
    *,
    env: Mapping[str, str] | None,
    timeout: float,
    stop_event: threading.Event | None,
) -> tuple[int, str, str]:
    process = guarded_popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(env) if env is not None else None,
    )
    deadline = time.monotonic() + timeout
    while True:
        if stop_event is not None and stop_event.is_set():
            if not terminate_guarded_process(process, timeout=8):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise ProductValidationCancelled("Product integrity validation cancelled by operator")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if not terminate_guarded_process(process, timeout=8):
                process.kill()
                process.wait()
            stdout, stderr = process.communicate()
            raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
        try:
            stdout, stderr = process.communicate(timeout=min(0.25, remaining))
            return int(process.returncode or 0), stdout, stderr
        except subprocess.TimeoutExpired:
            continue


def _inspect_with_gdal(
    path: Path,
    gdalinfo: Path,
    sample_pixels: bool,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    gdal_env = dict(os.environ)
    # QA metadata belongs in the product contract, not mutable .aux.xml sidecars
    # that can be orphaned when the validated TIFF is atomically published.
    gdal_env["GDAL_PAM_ENABLED"] = "NO"
    try:
        validation_timeout = max(60.0, min(3600.0, path.stat().st_size / (10 * 1024 * 1024) + 60.0))
    except OSError:
        validation_timeout = 60.0
    returncode, stdout, stderr = _capture_cancellable(
        # Checksums force GDAL to decode every raster block.  Three point probes
        # alone can accept a truncated tiled GeoTIFF whose damaged block happens
        # not to contain a corner or centre sample.
        [str(gdalinfo), "-json", *(["-checksum", "-stats"] if sample_pixels else []), str(path)],
        env=gdal_env,
        timeout=validation_timeout,
        stop_event=stop_event,
    )
    if returncode:
        detail = (stderr or stdout).strip().splitlines()
        raise ValueError(detail[-1] if detail else f"gdalinfo exited {returncode}")
    try:
        info = json.loads(stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("gdalinfo returned invalid JSON") from exc

    size = info.get("size")
    bands = info.get("bands")
    if not isinstance(size, list) or len(size) != 2 or not isinstance(bands, list):
        raise ValueError("GDAL could not identify raster dimensions and bands")
    width, height = int(size[0]), int(size[1])
    wkt = (info.get("coordinateSystem") or {}).get("wkt")
    epsg = info.get("stac", {}).get("proj:epsg")
    if not isinstance(epsg, int) and isinstance(wkt, str):
        epsg = _epsg_from_wkt(wkt)
    transform = info.get("geoTransform")
    alpha_band_indices = [
        index
        for index, band in enumerate(bands, 1)
        if str(band.get("colorInterpretation", "")).casefold() == "alpha"
    ]
    alpha = bool(alpha_band_indices)
    alpha = alpha or any("ALPHA" in ((band.get("mask") or {}).get("flags") or []) for band in bands)
    nodata_values = [band.get("noDataValue") for band in bands if band.get("noDataValue") is not None]
    nodata_by_band = [band.get("noDataValue") for band in bands]
    mask_flags = [list((band.get("mask") or {}).get("flags") or []) for band in bands]
    checksums = [band.get("checksum") for band in bands]
    if sample_pixels and any(value is None for value in checksums):
        raise ValueError("GDAL did not return a full-band checksum")

    statistics: list[dict[str, float | None]] = []
    for band in bands:
        metadata = band.get("metadata") or {}
        stats = metadata.get("") if isinstance(metadata, Mapping) else {}
        stats = stats if isinstance(stats, Mapping) else {}

        def stat_value(name: str) -> float | None:
            value = stats.get(name)
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                return None
            return parsed if math.isfinite(parsed) else None

        valid_percent = stat_value("STATISTICS_VALID_PERCENT")
        statistics.append({
            "minimum": stat_value("STATISTICS_MINIMUM"),
            "maximum": stat_value("STATISTICS_MAXIMUM"),
            "mean": stat_value("STATISTICS_MEAN"),
            "stddev": stat_value("STATISTICS_STDDEV"),
            "valid_fraction": valid_percent / 100.0 if valid_percent is not None else None,
        })

    sampled = bool(sample_pixels and checksums and all(value is not None for value in checksums))
    location_tool = gdalinfo.with_name("gdallocationinfo")
    if sample_pixels and location_tool.is_file() and os.access(location_tool, os.X_OK) and width > 0 and height > 0:
        band_args: list[str] = []
        for index in range(1, len(bands) + 1):
            band_args.extend(["-b", str(index)])
        points = {(0, 0), (width // 2, height // 2), (width - 1, height - 1)}
        for x, y in points:
            probe_returncode, probe_stdout, probe_stderr = _capture_cancellable(
                [str(location_tool), "-valonly", *band_args, str(path), str(x), str(y)],
                env=gdal_env,
                timeout=30,
                stop_event=stop_event,
            )
            if probe_returncode:
                detail = (probe_stderr or probe_stdout).strip().splitlines()
                raise ValueError(detail[-1] if detail else f"GDAL could not decode pixel ({x}, {y})")
        sampled = True

    dataset_metadata = info.get("metadata") or {}
    default_metadata = dataset_metadata.get("") if isinstance(dataset_metadata, Mapping) else {}
    default_metadata = default_metadata if isinstance(default_metadata, Mapping) else {}
    return {
        "backend": "gdal",
        "driver": info.get("driverShortName"),
        "width": width,
        "height": height,
        "band_count": len(bands),
        "band_types": [band.get("type") for band in bands],
        "color_interpretations": [band.get("colorInterpretation") for band in bands],
        "alpha_band_indices": alpha_band_indices,
        "band_mask_flags": mask_flags,
        "geo_transform": [float(value) for value in transform] if isinstance(transform, list) else None,
        "crs_wkt": wkt if isinstance(wkt, str) else None,
        "epsg": epsg if isinstance(epsg, int) else None,
        "has_alpha": alpha,
        "has_nodata": bool(nodata_values),
        "nodata_values": nodata_values,
        "nodata_by_band": nodata_by_band,
        "area_or_point": default_metadata.get("AREA_OR_POINT"),
        "nodata_mode": default_metadata.get("DRONESTRATA_NODATA_MODE"),
        "alpha_nodata_value": default_metadata.get("DRONESTRATA_ALPHA_NODATA_VALUE"),
        "band_checksums": checksums if sample_pixels else [],
        "band_statistics": statistics,
        "pixel_samples_read": sampled,
    }


def _worldfile_transform(path: Path) -> list[float] | None:
    candidates = [path.with_suffix(".tfw"), path.with_suffix(".tifw"), path.with_suffix(".wld")]
    for sidecar in candidates:
        if not sidecar.is_file():
            continue
        try:
            values = [float(line.strip()) for line in sidecar.read_text().splitlines() if line.strip()]
        except (OSError, ValueError):
            continue
        if len(values) != 6:
            continue
        a, d, b, e, c, f = values
        return [c - a / 2 - b / 2, a, b, f - d / 2 - e / 2, d, e]
    return None


def _geokey_epsg(tags: Any) -> int | None:
    directory = tags.get(34735)
    if not isinstance(directory, (tuple, list)) or len(directory) < 4:
        return None
    try:
        key_count = int(directory[3])
        keys = [directory[4 + index * 4: 8 + index * 4] for index in range(key_count)]
        projected = next((int(value) for key, location, count, value in keys if int(key) == 3072 and int(location) == 0 and int(count) == 1), None)
        geographic = next((int(value) for key, location, count, value in keys if int(key) == 2048 and int(location) == 0 and int(count) == 1), None)
        return projected or geographic
    except (TypeError, ValueError, IndexError):
        return None


def _inspect_with_pillow(path: Path, sample_pixels: bool) -> dict[str, Any]:
    from PIL import Image

    # Pillow's decompression-bomb guard is intended for untrusted web images;
    # full-resolution orthomosaics routinely exceed it.  The lock keeps this
    # brief process-global override from leaking to another validation thread.
    with _PIL_LOCK:
        previous_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            with Image.open(path) as image:
                width, height = image.size
                bands = image.getbands()
                mode = image.mode
                tags = image.tag_v2
                pixel_scale = tags.get(33550)
                tiepoint = tags.get(33922)
                matrix = tags.get(34264)
                transform: list[float] | None = None
                if isinstance(matrix, (tuple, list)) and len(matrix) == 16:
                    values = [float(value) for value in matrix]
                    transform = [values[3], values[0], values[1], values[7], values[4], values[5]]
                elif (
                    isinstance(pixel_scale, (tuple, list))
                    and len(pixel_scale) >= 2
                    and isinstance(tiepoint, (tuple, list))
                    and len(tiepoint) >= 6
                ):
                    sx, sy = float(pixel_scale[0]), float(pixel_scale[1])
                    pixel, line, _, x, y, _ = map(float, tiepoint[:6])
                    transform = [x - pixel * sx, sx, 0.0, y + line * sy, 0.0, -sy]
                transform = transform or _worldfile_transform(path)
                epsg = _geokey_epsg(tags)
                wkt = None
                prj = path.with_suffix(".prj")
                if prj.is_file():
                    try:
                        wkt = prj.read_text().strip() or None
                    except OSError:
                        pass
                if epsg is None and wkt:
                    epsg = _epsg_from_wkt(wkt)
                extra_samples = tags.get(338) or ()
                if not isinstance(extra_samples, (tuple, list)):
                    extra_samples = (extra_samples,)
                has_alpha = "A" in bands or any(int(value) in (1, 2) for value in extra_samples)
                alpha_band_indices = [index + 1 for index, name in enumerate(bands) if name == "A"]
                nodata = tags.get(42113)
                if sample_pixels and width > 0 and height > 0:
                    for point in {(0, 0), (width // 2, height // 2), (width - 1, height - 1)}:
                        image.getpixel(point)
            return {
                "backend": "pillow",
                "driver": "GTiff" if str(image.format).upper() == "TIFF" else image.format,
                "width": width,
                "height": height,
                "band_count": len(bands),
                "band_types": [mode] * len(bands),
                "color_interpretations": list(bands),
                "alpha_band_indices": alpha_band_indices,
                "band_mask_flags": [[] for _ in bands],
                "geo_transform": transform,
                "crs_wkt": wkt,
                "epsg": epsg,
                "has_alpha": has_alpha,
                "has_nodata": nodata is not None,
                "nodata_values": [nodata] if nodata is not None else [],
                "nodata_by_band": [nodata for _ in bands],
                "area_or_point": None,
                "nodata_mode": None,
                "alpha_nodata_value": None,
                "pixel_samples_read": bool(sample_pixels),
            }
        finally:
            Image.MAX_IMAGE_PIXELS = previous_limit


def validate_raster(
    path: str | Path,
    *,
    kind: str,
    expected_size: tuple[int, int] | None = None,
    expected_bands: int | Iterable[int] | None = None,
    require_alpha: bool | None = None,
    require_nodata: bool = False,
    require_utm: bool = True,
    min_valid_fraction: float | None = None,
    sample_pixels: bool = True,
    backend: str = "auto",
    gdalinfo_path: str | Path | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Validate a raster and return a JSON-serializable evidence report.

    ``valid`` means the file is readable and meets its dimensional/band contract.
    Georeferencing is reported separately so a readable but unreferenced product
    cannot be mistaken for a corrupt one.  Missing and corrupt files are never
    valid, regardless of user overrides.
    """

    raster = Path(path).expanduser().resolve()
    report: dict[str, Any] = {
        "kind": kind,
        "path": str(raster),
        "status": "missing",
        "valid": False,
        "meets_product_contract": False,
        "issues": [],
    }
    if not raster.is_file():
        report["issues"].append(_issue("raster.missing", f"{kind} raster does not exist", path=str(raster)))
        return report
    try:
        byte_size = raster.stat().st_size
    except OSError as exc:
        report["status"] = "corrupt"
        report["issues"].append(_issue("raster.unreadable", f"Cannot stat {kind} raster: {exc}"))
        return report
    report["byte_size"] = byte_size
    if byte_size <= 0:
        report["status"] = "corrupt"
        report["issues"].append(_issue("raster.empty", f"{kind} raster is empty"))
        return report

    if backend not in {"auto", "gdal", "pillow"}:
        raise ValueError("backend must be 'auto', 'gdal', or 'pillow'")
    gdalinfo = _find_gdalinfo(gdalinfo_path) if backend in {"auto", "gdal"} else None
    if backend == "gdal" and gdalinfo is None:
        report["status"] = "corrupt"
        report["issues"].append(_issue("raster.validator_unavailable", "GDAL raster validator is unavailable"))
        return report
    try:
        if gdalinfo is not None:
            details = _inspect_with_gdal(raster, gdalinfo, sample_pixels, stop_event=stop_event)
        else:
            details = _inspect_with_pillow(raster, sample_pixels)
    except ProductValidationCancelled:
        raise
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        report["status"] = "corrupt"
        report["issues"].append(_issue("raster.unreadable", f"{kind} raster cannot be decoded: {exc}"))
        return report
    except Exception as exc:  # Pillow raises format-specific subclasses.
        report["status"] = "corrupt"
        report["issues"].append(_issue("raster.unreadable", f"{kind} raster cannot be decoded: {exc}"))
        return report

    report.update(details)
    try:
        content_sha256, final_stat = _sha256_file(raster, 8 * 1024 * 1024, stop_event=stop_event)
    except ProductValidationCancelled:
        raise
    except (OSError, RuntimeError) as exc:
        report["status"] = "corrupt"
        report["valid"] = False
        report["issues"].append(_issue("raster.changed_during_validation", str(exc)))
        return report
    report["content_sha256"] = content_sha256
    report["byte_size"] = final_stat.st_size
    width, height, band_count = details["width"], details["height"], details["band_count"]
    incompatible = False
    if width <= 0 or height <= 0 or band_count <= 0:
        incompatible = True
        report["issues"].append(_issue("raster.invalid_dimensions", f"{kind} raster dimensions or band count are zero"))
    if expected_size is not None and (width, height) != tuple(expected_size):
        incompatible = True
        report["issues"].append(
            _issue(
                "raster.unexpected_dimensions",
                f"{kind} raster is {width}x{height}; expected {expected_size[0]}x{expected_size[1]}",
                actual=[width, height],
                expected=list(expected_size),
            )
        )
    if expected_bands is None:
        expected_bands = 4 if kind == "ortho" else 1 if kind == "dsm" else None
    allowed_bands = (
        {expected_bands}
        if isinstance(expected_bands, int)
        else {int(value) for value in expected_bands} if expected_bands is not None else None
    )
    if allowed_bands is not None and band_count not in allowed_bands:
        incompatible = True
        report["issues"].append(
            _issue(
                "raster.unexpected_bands",
                f"{kind} raster has {band_count} band(s); expected {sorted(allowed_bands)}",
                actual=band_count,
                expected=sorted(allowed_bands),
            )
        )
    if require_alpha is None:
        require_alpha = kind == "ortho"
    if require_alpha and not details["has_alpha"]:
        incompatible = True
        report["issues"].append(_issue("raster.alpha_missing", "Orthomosaic has no alpha/mask band"))
    interpretations = [str(value or "").casefold() for value in details.get("color_interpretations") or []]
    aliases = {"r": "red", "g": "green", "b": "blue", "a": "alpha"}
    interpretations = [aliases.get(value, value) for value in interpretations]
    alpha_nodata_value = _numeric_nodata(details.get("alpha_nodata_value"))
    alpha_backed_nodata = bool(
        kind == "ortho"
        and band_count == 4
        and details.get("has_alpha")
        and (details.get("alpha_band_indices") or []) == [4]
        and interpretations == ["red", "green", "blue", "alpha"]
        and str(details.get("nodata_mode") or "").strip().casefold() == "alpha"
        and alpha_nodata_value is not None
        and math.isclose(alpha_nodata_value, 0.0, rel_tol=0, abs_tol=1e-6)
    )
    report["alpha_backed_nodata"] = alpha_backed_nodata
    if require_nodata and not details["has_nodata"] and not alpha_backed_nodata:
        incompatible = True
        report["issues"].append(_issue("raster.nodata_missing", f"{kind} raster has no declared nodata value"))
    if kind == "ortho" and band_count == 4:
        if interpretations != ["red", "green", "blue", "alpha"]:
            incompatible = True
            report["issues"].append(
                _issue(
                    "raster.rgba_semantics_invalid",
                    "Orthomosaic bands must be ordered Red, Green, Blue, Alpha",
                    actual=details.get("color_interpretations"),
                )
            )
        alpha_indices = details.get("alpha_band_indices") or []
        if alpha_indices and alpha_indices != [4]:
            incompatible = True
            report["issues"].append(
                _issue("raster.alpha_band_invalid", "Orthomosaic alpha must be band 4", actual=alpha_indices)
            )
        nodata_by_band = list(details.get("nodata_by_band") or [])
        if any(value is not None for value in nodata_by_band[:3]):
            incompatible = True
            report["issues"].append(
                _issue(
                    "raster.rgb_nodata_conflicts_alpha",
                    "RGB bands declare numeric NoData even though alpha is the validity mask",
                    nodata_by_band=nodata_by_band,
                )
            )
        statistics = details.get("band_statistics") or []
        if len(statistics) >= 4 and isinstance(statistics[3], Mapping):
            alpha_min = statistics[3].get("minimum")
            alpha_max = statistics[3].get("maximum")
            if (
                _finite_number(alpha_min)
                and _finite_number(alpha_max)
                and (float(alpha_min) not in {0.0, 255.0} or float(alpha_max) != 255.0)
            ):
                incompatible = True
                report["issues"].append(
                    _issue(
                        "raster.alpha_values_invalid",
                        "Orthomosaic alpha must use 0 for NoData and 255 for valid pixels",
                        minimum=alpha_min,
                        maximum=alpha_max,
                    )
                )
    if kind == "dsm" and require_nodata and details.get("has_nodata"):
        nodata_values = [_numeric_nodata(value) for value in details.get("nodata_values") or []]
        if not any(value is not None and math.isclose(value, -9999.0, rel_tol=0, abs_tol=1e-6) for value in nodata_values):
            incompatible = True
            report["issues"].append(
                _issue(
                    "raster.dsm_nodata_invalid",
                    "DSM NoData must be declared as -9999",
                    actual=details.get("nodata_values"),
                )
            )
    if min_valid_fraction is not None:
        if not 0 <= min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be between zero and one")
        statistics = details.get("band_statistics") or []
        fractions = [item.get("valid_fraction") for item in statistics if isinstance(item, Mapping)]
        observed = [float(value) for value in fractions if _finite_number(value)]
        if observed:
            report["valid_data_fraction"] = min(observed)
            if min(observed) < min_valid_fraction:
                incompatible = True
                report["issues"].append(
                    _issue(
                        "raster.valid_data_shortfall",
                        f"{kind} valid data covers only {min(observed):.1%} of its grid",
                        actual=min(observed),
                        minimum=min_valid_fraction,
                    )
                )
        elif details.get("backend") == "gdal":
            incompatible = True
            report["issues"].append(
                _issue(
                    "raster.valid_fraction_unavailable",
                    f"{kind} valid-data coverage could not be measured",
                )
            )

    transform = details.get("geo_transform")
    transform_valid = _valid_transform(transform)
    if transform is None:
        georeference_status = "unreferenced"
        report["issues"].append(_issue("raster.transform_missing", f"{kind} raster has no geotransform"))
    elif not transform_valid:
        georeference_status = "invalid"
        report["issues"].append(_issue("raster.transform_invalid", f"{kind} raster geotransform is non-finite or degenerate"))
    else:
        grid_metrics = _pixel_grid_metrics(transform)
        if grid_metrics is not None:
            report["pixel_size"] = [grid_metrics["x_size"], grid_metrics["y_size"]]
            report["pixel_area"] = grid_metrics["pixel_area"]
            if not (
                0.001 <= grid_metrics["x_size"] <= 1000.0
                and 0.001 <= grid_metrics["y_size"] <= 1000.0
            ):
                incompatible = True
                report["issues"].append(
                    _issue(
                        "raster.pixel_size_implausible",
                        f"{kind} raster pixel size is implausible for an aerial UTM product",
                        pixel_size=report["pixel_size"],
                    )
                )
            if grid_metrics["orthogonality_error"] > 1e-4:
                incompatible = True
                report["issues"].append(
                    _issue(
                        "raster.grid_skew_invalid",
                        f"{kind} raster pixel axes are unexpectedly skewed",
                        orthogonality_error=grid_metrics["orthogonality_error"],
                    )
                )
        try:
            report["extent"] = _extent_from_transform(transform, width, height)
        except (ValueError, OverflowError):
            georeference_status = "invalid"
            report["issues"].append(_issue("raster.extent_invalid", f"{kind} raster extent is non-finite or degenerate"))
        else:
            try:
                normalise_extent(report["extent"])
            except ValueError:
                georeference_status = "invalid"
                report["issues"].append(_issue("raster.extent_invalid", f"{kind} raster extent is non-finite or degenerate"))
            else:
                georeference_status = "pending_crs"

    wkt = details.get("crs_wkt")
    epsg = details.get("epsg")
    is_utm = _is_utm(epsg, wkt)
    wkt_epsg = _epsg_from_wkt(wkt) if isinstance(wkt, str) else None
    if isinstance(epsg, int) and isinstance(wkt_epsg, int) and epsg != wkt_epsg:
        incompatible = True
        georeference_status = "invalid"
        report["issues"].append(
            _issue(
                "raster.crs_authority_mismatch",
                f"Raster EPSG:{epsg} disagrees with CRS WKT authority EPSG:{wkt_epsg}",
            )
        )
    if not wkt and epsg is None:
        if georeference_status == "pending_crs":
            georeference_status = "unreferenced"
        report["issues"].append(_issue("raster.crs_missing", f"{kind} raster has no CRS"))
    elif not is_utm:
        if georeference_status == "pending_crs":
            georeference_status = "non_utm"
        if require_utm:
            report["issues"].append(_issue("raster.crs_not_utm", f"{kind} raster CRS is not UTM", epsg=epsg))
    elif georeference_status == "pending_crs":
        plausible, reason = _plausible_utm_extent(epsg, report.get("extent") or [])
        if plausible:
            georeference_status = "utm"
        else:
            georeference_status = "invalid"
            incompatible = True
            report["issues"].append(
                _issue(
                    "raster.utm_coordinates_implausible",
                    reason or f"{kind} raster coordinates are implausible for EPSG:{epsg}",
                    epsg=epsg,
                    extent=report.get("extent"),
                )
            )
    if details.get("backend") == "gdal" and (not isinstance(wkt, str) or not wkt.strip()) and epsg is not None:
        georeference_status = "invalid"
        incompatible = True
        report["issues"].append(_issue("raster.crs_wkt_missing", f"{kind} raster has EPSG metadata but no CRS WKT"))
    area_or_point = details.get("area_or_point")
    if area_or_point is not None and str(area_or_point).casefold() != "area":
        incompatible = True
        report["issues"].append(
            _issue(
                "raster.pixel_interpretation_invalid",
                f"{kind} raster must use AREA_OR_POINT=Area",
                actual=area_or_point,
            )
        )

    report["crs"] = {
        "epsg": epsg,
        "wkt": wkt,
        "is_utm": is_utm,
        "zone": epsg % 100 if isinstance(epsg, int) and is_utm else None,
        "hemisphere": "north" if isinstance(epsg, int) and 32601 <= epsg <= 32660 else (
            "south" if isinstance(epsg, int) and 32701 <= epsg <= 32760 else None
        ),
        "units": "metre" if is_utm else None,
    }
    report["georeference_status"] = georeference_status
    report["status"] = "incompatible" if incompatible else "valid"
    report["valid"] = not incompatible
    report["meets_product_contract"] = bool(
        report["valid"] and (not require_utm or georeference_status == "utm")
    )
    if not details.get("pixel_samples_read"):
        report["issues"].append(
            _issue(
                "raster.pixel_sampling_unavailable",
                "Raster metadata is readable, but no pixel decoder was available for sampling",
                severity="warning",
            )
        )
    return _json_copy(report)


def _normalise_failure(failure: str | Mapping[str, Any], index: int) -> dict[str, Any]:
    if isinstance(failure, str):
        return _issue(f"qa.failure.{index}", failure, overrideable=True)
    result = dict(failure)
    result.setdefault("code", f"qa.failure.{index}")
    result.setdefault("message", str(result["code"]))
    result.setdefault("severity", "error")
    result.setdefault("overrideable", True)
    result["code"] = str(result["code"])
    result["message"] = str(result["message"])
    result["overrideable"] = bool(result["overrideable"])
    return _json_copy(result)


def _metric_failures(
    metrics: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for metric in QA_REQUIRED_METRICS:
        value = metrics.get(metric)
        valid = (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and len(value) == 3
            and all(_finite_number(item) for item in value)
            if metric in {"color_mean_rgb", "color_std_rgb"}
            else _finite_number(value)
        )
        evidence_item = evidence.get(metric) if isinstance(evidence.get(metric), Mapping) else {}
        evidence_state = str(evidence_item.get("status") or "").casefold()
        if valid:
            if evidence_state and evidence_state not in QA_EVIDENCE_STATES:
                failures.append(
                    _issue(
                        f"qa.evidence_invalid.{metric}",
                        f"QA evidence status for '{metric}' is invalid",
                        overrideable=False,
                        metric=metric,
                    )
                )
            continue
        if metric in QA_OVERLAP_METRICS and evidence_state in {"not_observable", "not_applicable"}:
            warnings.append(
                _issue(
                    f"qa.metric_limited.{metric}",
                    f"Diagnostic '{metric}' was not observable for this engine output",
                    severity="warning",
                    overrideable=False,
                    metric=metric,
                    evidence=evidence_item,
                )
            )
        else:
            failures.append(
                _issue(
                    f"qa.metric_missing.{metric}",
                    f"Required QA metric '{metric}' is missing or invalid",
                    overrideable=True,
                    metric=metric,
                )
            )
    return failures, warnings


def _normalise_overrides(overrides: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    if overrides is None:
        return []
    if isinstance(overrides, Mapping):
        values = []
        for code, detail in overrides.items():
            if isinstance(detail, Mapping):
                item = dict(detail, code=str(code))
            else:
                item = {"code": str(code), "reason": str(detail)}
            values.append(item)
    else:
        values = [dict(item) for item in overrides]
    result = []
    for value in values:
        if not value.get("code"):
            continue
        value.setdefault("reason", "Explicit user override")
        value.setdefault("actor", "user")
        value.setdefault("created_at", _now())
        result.append(_json_copy(value))
    return result


def _apply_overrides(failures: list[dict[str, Any]], overrides: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_code = {str(item["code"]): item for item in overrides}
    result = []
    for failure in failures:
        item = dict(failure)
        override = by_code.get(str(item["code"]))
        item["overridden"] = bool(override and item.get("overrideable"))
        if item["overridden"]:
            item["override"] = override
        result.append(item)
    return result


def _derive_state(contract: Mapping[str, Any]) -> str:
    artifacts = contract.get("artifacts") or {}
    required = [artifacts.get("ortho") or {}, artifacts.get("dsm") or {}]
    if any(not artifact.get("valid") or artifact.get("status") in {"missing", "corrupt", "incompatible"} for artifact in required):
        return "invalid"
    if contract.get("contract_issues"):
        return "invalid"
    if any(artifact.get("georeference_status") != "utm" for artifact in required):
        return "unreferenced"
    failures = (contract.get("qa") or {}).get("failures") or []
    if any(not failure.get("overridden") for failure in failures):
        return "rejected"
    return "accepted"


def build_product_contract(
    *,
    engine: str,
    dataset: Mapping[str, Any] | str | Path | Iterable[str | Path],
    ortho: str | Path,
    dsm: str | Path,
    qa_metrics: Mapping[str, Any] | None,
    qa_evidence: Mapping[str, Any] | None = None,
    qa_hotspots: Iterable[Mapping[str, Any]] = (),
    qa_failures: Iterable[str | Mapping[str, Any]] = (),
    overrides: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
    run_id: str | None = None,
    tier_facts: Mapping[str, Any] | None = None,
    acquisition_evidence: Mapping[str, Any] | None = None,
    require_utm: bool = True,
    require_dsm_nodata: bool = False,
    min_dsm_coverage: float = 0.995,
    min_dsm_valid_fraction: float = 0.5,
    raster_backend: str = "auto",
    gdalinfo_path: str | Path | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Build the common COLMAP/MicMac/ODM product manifest from run evidence."""

    fingerprint = _json_copy(dataset) if isinstance(dataset, Mapping) else fingerprint_dataset(dataset)
    metrics = _json_copy(dict(qa_metrics or {}))
    evidence = _json_copy(dict(qa_evidence or metrics.get("metric_evidence") or {}))
    failures, warnings = _metric_failures(metrics, evidence)
    failures.extend(_normalise_failure(failure, index) for index, failure in enumerate(qa_failures, 1))
    normalised_overrides = _normalise_overrides(overrides)
    failures = _apply_overrides(failures, normalised_overrides)

    ortho_report = validate_raster(
        ortho,
        kind="ortho",
        require_utm=require_utm,
        backend=raster_backend,
        gdalinfo_path=gdalinfo_path,
        stop_event=stop_event,
    )
    dsm_report = validate_raster(
        dsm,
        kind="dsm",
        require_nodata=require_dsm_nodata,
        require_utm=require_utm,
        min_valid_fraction=min_dsm_valid_fraction,
        backend=raster_backend,
        gdalinfo_path=gdalinfo_path,
        stop_event=stop_event,
    )
    contract_issues: list[dict[str, Any]] = []
    if ortho_report.get("valid") and dsm_report.get("valid"):
        ortho_crs = ortho_report.get("crs") or {}
        dsm_crs = dsm_report.get("crs") or {}
        if _normalise_crs(ortho_crs) != _normalise_crs(dsm_crs):
            contract_issues.append(
                _issue("product.crs_mismatch", "Orthomosaic and DSM use different coordinate systems")
            )
        if ortho_report.get("extent") and dsm_report.get("extent"):
            comparison = compare_extents(
                ortho_report["extent"],
                dsm_report["extent"],
                baseline_crs=ortho_crs,
                candidate_crs=dsm_crs,
                min_baseline_coverage=min_dsm_coverage,
                min_area_ratio=0.0,
            )
            if comparison["baseline_coverage"] < min_dsm_coverage:
                contract_issues.append(
                    _issue(
                        "product.dsm_extent_shortfall",
                        "DSM does not cover the complete orthomosaic extent",
                        comparison=comparison,
                    )
                )
        ortho_gt = ortho_report.get("geo_transform")
        dsm_gt = dsm_report.get("geo_transform")
        if _valid_transform(ortho_gt) and _valid_transform(dsm_gt):
            ortho_x = math.hypot(float(ortho_gt[1]), float(ortho_gt[4]))
            ortho_y = math.hypot(float(ortho_gt[2]), float(ortho_gt[5]))
            dsm_x = math.hypot(float(dsm_gt[1]), float(dsm_gt[4]))
            dsm_y = math.hypot(float(dsm_gt[2]), float(dsm_gt[5]))
            resolution_ratio = max(dsm_x / max(ortho_x, 1e-12), dsm_y / max(ortho_y, 1e-12))
            if resolution_ratio > 16.01:
                contract_issues.append(
                    _issue(
                        "product.dsm_resolution_incompatible",
                        "DSM grid is too coarse to support the orthomosaic product",
                        ortho_resolution=[ortho_x, ortho_y],
                        dsm_resolution=[dsm_x, dsm_y],
                        ratio=resolution_ratio,
                    )
                )
            ortho_det = float(ortho_gt[1]) * float(ortho_gt[5]) - float(ortho_gt[2]) * float(ortho_gt[4])
            dsm_det = float(dsm_gt[1]) * float(dsm_gt[5]) - float(dsm_gt[2]) * float(dsm_gt[4])
            if ortho_det * dsm_det <= 0:
                contract_issues.append(
                    _issue("product.grid_orientation_mismatch", "Orthomosaic and DSM grids have opposite orientation")
                )
            else:
                ortho_x_axis = (float(ortho_gt[1]) / ortho_x, float(ortho_gt[4]) / ortho_x)
                ortho_y_axis = (float(ortho_gt[2]) / ortho_y, float(ortho_gt[5]) / ortho_y)
                dsm_x_axis = (float(dsm_gt[1]) / dsm_x, float(dsm_gt[4]) / dsm_x)
                dsm_y_axis = (float(dsm_gt[2]) / dsm_y, float(dsm_gt[5]) / dsm_y)
                x_alignment = sum(left * right for left, right in zip(ortho_x_axis, dsm_x_axis))
                y_alignment = sum(left * right for left, right in zip(ortho_y_axis, dsm_y_axis))
                if x_alignment < 0.999999 or y_alignment < 0.999999:
                    contract_issues.append(
                        _issue(
                            "product.grid_axis_mismatch",
                            "Orthomosaic and DSM pixel axes are not aligned",
                            x_axis_alignment=x_alignment,
                            y_axis_alignment=y_alignment,
                        )
                    )
                else:
                    delta = (float(dsm_gt[0]) - float(ortho_gt[0]), float(dsm_gt[3]) - float(ortho_gt[3]))
                    offset_x = sum(value * axis for value, axis in zip(delta, ortho_x_axis)) / max(ortho_x, 1e-12)
                    offset_y = sum(value * axis for value, axis in zip(delta, ortho_y_axis)) / max(ortho_y, 1e-12)
                    x_error = abs(offset_x - round(offset_x))
                    y_error = abs(offset_y - round(offset_y))
                    if x_error > 1e-3 or y_error > 1e-3:
                        contract_issues.append(
                            _issue(
                                "product.grid_origin_mismatch",
                                "Orthomosaic and DSM origins do not share the orthomosaic pixel grid",
                                offset_pixels=[offset_x, offset_y],
                            )
                        )

    active_failures = [failure for failure in failures if not failure.get("overridden")]
    qa_state = "failed" if active_failures else "overridden" if failures else "passed"
    contract: dict[str, Any] = {
        "schema": PRODUCT_CONTRACT_SCHEMA,
        "schema_version": PRODUCT_CONTRACT_VERSION,
        "run_id": run_id or uuid.uuid4().hex,
        "engine": str(engine).casefold(),
        "created_at": _now(),
        "dataset": fingerprint,
        "artifacts": {"ortho": ortho_report, "dsm": dsm_report},
        "qa": {
            "schema": QA_SCHEMA,
            "policy": {
                "id": "dronestrata-default-aerial/v1",
                "core_metrics": list(QA_CORE_METRICS),
                "overlap_diagnostics": list(QA_OVERLAP_METRICS),
            },
            "status": qa_state,
            "metrics": metrics,
            "evidence": evidence,
            "hotspots": [_json_copy(item) for item in qa_hotspots],
            "failures": failures,
            "warnings": warnings,
            "overrides": normalised_overrides,
        },
        "contract_issues": contract_issues,
    }
    if tier_facts is not None:
        # The tier re-scopes the CLAIM a product may make (survey /
        # reconnaissance / qualified_fill); it never relaxes or replaces a
        # gate, and acceptance state is derived without reference to it.
        from .evidence.tiers import derive_product_tier

        contract["tier"] = derive_product_tier(**dict(tier_facts))
    if acquisition_evidence is not None:
        # Optional v1 extension: old consumers can ignore it, while new
        # consumers receive a content-bound description of which acquisition
        # levels actually supplied geometry and texture.  It cannot change
        # acceptance; the unchanged QA failures above remain authoritative.
        contract["acquisition_evidence"] = _json_copy(dict(acquisition_evidence))
    contract["state"] = _derive_state(contract)
    contract["valid"] = contract["state"] != "invalid"
    contract["publishable"] = contract["state"] == "accepted"
    return _json_copy(contract)


def override_qa_failures(
    contract: Mapping[str, Any],
    codes: Iterable[str] | str,
    *,
    reason: str,
    actor: str = "user",
) -> dict[str, Any]:
    """Apply an auditable override to selected QA failures and recalculate state.

    Artifact integrity and file-format failures are deliberately outside this API.
    An override can therefore accept a blurry result, but can never turn a missing
    or corrupt raster into a valid product.
    """

    result = _json_copy(contract)
    selected = {codes} if isinstance(codes, str) else {str(code) for code in codes}
    all_codes = "*" in selected
    overrides = list((result.get("qa") or {}).get("overrides") or [])
    failures = list((result.get("qa") or {}).get("failures") or [])
    for failure in failures:
        code = str(failure.get("code"))
        if not (all_codes or code in selected) or not failure.get("overrideable"):
            continue
        override = {"code": code, "reason": reason, "actor": actor, "created_at": _now()}
        failure["overridden"] = True
        failure["override"] = override
        overrides = [item for item in overrides if item.get("code") != code]
        overrides.append(override)
    result["qa"]["failures"] = failures
    result["qa"]["overrides"] = overrides
    active = [failure for failure in failures if not failure.get("overridden")]
    result["qa"]["status"] = "failed" if active else "overridden" if failures else "passed"
    result["state"] = _derive_state(result)
    result["valid"] = result["state"] != "invalid"
    result["publishable"] = result["state"] == "accepted"
    return _json_copy(result)


def gate_against_baseline(
    contract: Mapping[str, Any],
    baseline_path: str | Path | None,
    *,
    overrides: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Append one auditable QA failure when a locked baseline regresses.

    The regression comparator supports both the versioned product contract and
    complete legacy stats documents.  This helper is engine-neutral so CPU and
    fallback products cannot bypass a baseline that the GPU path would enforce.
    """

    result = _json_copy(contract)
    if baseline_path is None:
        return result
    path = Path(baseline_path).expanduser().resolve(strict=False)
    if not path.is_file():
        return result
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        regressions = [f"locked baseline cannot be read: {exc}"]
    else:
        from .ortho_regression import compare

        candidate_document = (
            result
            if baseline.get("schema") == PRODUCT_CONTRACT_SCHEMA
            else dict((result.get("qa") or {}).get("metrics") or {})
        )
        regressions = compare(baseline, candidate_document)
    if not regressions:
        return result
    failure = _normalise_failure(
        {
            "code": "baseline_regression",
            "message": "Candidate regresses the locked quality baseline",
            "overrideable": True,
            "context": {"baseline": str(path), "failures": regressions},
        },
        1,
    )
    normalised_overrides = _normalise_overrides(overrides)
    applied = _apply_overrides([failure], normalised_overrides)[0]
    qa = result.setdefault("qa", {})
    failures = [item for item in qa.get("failures") or [] if item.get("code") != "baseline_regression"]
    failures.append(applied)
    qa["failures"] = failures
    existing = [item for item in qa.get("overrides") or [] if item.get("code") != "baseline_regression"]
    existing.extend(item for item in normalised_overrides if item.get("code") == "baseline_regression")
    qa["overrides"] = existing
    active = [item for item in failures if not item.get("overridden")]
    qa["status"] = "failed" if active else "overridden" if failures else "passed"
    result["state"] = _derive_state(result)
    result["valid"] = result["state"] != "invalid"
    result["publishable"] = result["state"] == "accepted"
    return _json_copy(result)


GOLDEN_GATE_SCHEMA = "dronestrata.golden-baseline-gate/v1"
_GOLDEN_FAILURE_CODES = (
    "golden_reference_integrity",
    "golden_common_domain_unavailable",
    "golden_common_domain_coverage",
)


def _merge_gate_failures(
    result: dict[str, Any],
    failures: list[dict[str, Any]],
    overrides: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None,
    *,
    replace_codes: Iterable[str],
) -> dict[str, Any]:
    """Append post-hoc gate failures with the same semantics as the QA gate."""

    replaced = set(replace_codes)
    normalised_overrides = _normalise_overrides(overrides)
    applied = _apply_overrides(
        [_normalise_failure(failure, index + 1) for index, failure in enumerate(failures)],
        normalised_overrides,
    )
    qa = result.setdefault("qa", {})
    kept = [item for item in qa.get("failures") or [] if item.get("code") not in replaced]
    kept.extend(applied)
    qa["failures"] = kept
    existing = [item for item in qa.get("overrides") or [] if item.get("code") not in replaced]
    existing.extend(item for item in normalised_overrides if item.get("code") in replaced)
    qa["overrides"] = existing
    active = [item for item in kept if not item.get("overridden")]
    qa["status"] = "failed" if active else "overridden" if kept else "passed"
    result["state"] = _derive_state(result)
    result["valid"] = result["state"] != "invalid"
    result["publishable"] = result["state"] == "accepted"
    return result


def gate_against_golden(
    contract: Mapping[str, Any],
    *,
    candidate_ortho: str | Path,
    dataset_digest: str | None,
    output_dir: str | Path,
    overrides: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
    registry_path: str | Path | None = None,
    coverage_tolerance: float = 0.02,
    audit_runner: Any = None,
) -> dict[str, Any]:
    """Compare the candidate against the governed golden on the common domain.

    When a golden is registered for the candidate's dataset digest, the
    common-domain audit runs and its metrics are recorded in the contract.
    Material coverage regression against the golden domain fails the contract
    (overridable, producing a qualified product); a golden whose bytes no
    longer match its registration is an integrity failure no override can
    silence.  Missing evidence is never a pass: an audit that cannot run is a
    failure, not a skip.
    """

    result = _json_copy(contract)
    section: dict[str, Any] = {"schema": GOLDEN_GATE_SCHEMA, "status": "skipped"}
    result["golden_baseline"] = section
    digest = str(dataset_digest or "").strip().lower()
    if not digest:
        section["reason"] = "dataset_digest_unavailable"
        return _json_copy(result)

    from .golden_registry import GoldenIntegrityError, active_golden

    failures: list[dict[str, Any]] = []
    try:
        golden = active_golden(digest, path=registry_path)
    except GoldenIntegrityError as exc:
        section["status"] = "failed"
        section["reason"] = "golden_reference_integrity"
        failures.append({
            "code": "golden_reference_integrity",
            "message": str(exc),
            "overrideable": False,
            "context": {"dataset_digest": digest},
        })
        return _json_copy(_merge_gate_failures(result, failures, overrides, replace_codes=_GOLDEN_FAILURE_CODES))
    if golden is None:
        section["reason"] = "no_golden_registered"
        return _json_copy(result)

    section.update({
        "golden_id": golden["golden_id"],
        "provenance_status": golden["provenance_status"],
        "method_version": golden["method_version"],
        "golden_ortho_sha256": golden["ortho_sha256"],
    })
    audit_path = Path(output_dir) / "golden_common_domain.json"
    try:
        if audit_runner is None:
            from .common_domain_audit import audit_common_domain as audit_runner  # type: ignore[no-redef]
        produced = Path(audit_runner(Path(golden["ortho_path"]), Path(candidate_ortho), audit_path))
        document = json.loads(produced.read_text(encoding="utf-8"))
        missing_fraction = float(document["candidate_missing_fraction"])
        if not math.isfinite(missing_fraction):
            raise ValueError("candidate_missing_fraction is not finite")
    except Exception as exc:  # noqa: BLE001 - any audit failure is missing evidence
        section["status"] = "failed"
        section["reason"] = "golden_common_domain_unavailable"
        failures.append({
            "code": "golden_common_domain_unavailable",
            "message": f"Common-domain audit against the golden could not run: {exc}",
            "overrideable": True,
            "context": {"golden_id": golden["golden_id"], "audit_path": str(audit_path)},
        })
        return _json_copy(_merge_gate_failures(result, failures, overrides, replace_codes=_GOLDEN_FAILURE_CODES))

    displacement = document.get("candidate_vs_baseline_fixed_domain_displacement") or {}
    quantiles = displacement.get("quantiles") or {}
    section.update({
        "tested_quantity": "relative_coverage_against_golden",
        "audit_path": str(produced),
        "candidate_valid_fraction_within_common_expected_domain": document.get(
            "candidate_valid_fraction_within_common_expected_domain"
        ),
        "candidate_missing_fraction": missing_fraction,
        "coverage_tolerance": float(coverage_tolerance),
        "displacement": {
            "status": displacement.get("status"),
            "measured_window_count": displacement.get("measured_window_count"),
            "expected_window_count": displacement.get("planned_window_count", displacement.get("expected_window_count")),
            "p90_m": quantiles.get("p90_m", displacement.get("p90_m")),
            "penalized_p90_m": displacement.get("coverage_penalized_p90_m", displacement.get("penalized_p90_m")),
        },
    })
    if missing_fraction > float(coverage_tolerance):
        section["status"] = "failed"
        failures.append({
            "code": "golden_common_domain_coverage",
            "message": (
                f"Candidate is missing {missing_fraction:.1%} of the golden common evaluation domain "
                f"(tolerance {float(coverage_tolerance):.1%})"
            ),
            "overrideable": True,
            "context": {
                "golden_id": golden["golden_id"],
                "candidate_missing_fraction": missing_fraction,
                "coverage_tolerance": float(coverage_tolerance),
                "audit_path": str(produced),
            },
        })
        return _json_copy(_merge_gate_failures(result, failures, overrides, replace_codes=_GOLDEN_FAILURE_CODES))
    section["status"] = "passed"
    return _json_copy(_merge_gate_failures(result, [], overrides, replace_codes=_GOLDEN_FAILURE_CODES))


def _acquisition_dropout_issues(dropout: Any) -> list[dict[str, Any]]:
    """Validate the recorded capture-registration dropout disclosure.

    Dropout is tolerated by the evidence builder, so the product must carry the
    exact shortfall: counts, the complete dropped filename list, and a fraction
    that agrees with those counts.  An incoherent block is refused rather than
    published, because it would understate how much of the bound acquisition
    the product actually explains.
    """

    if not isinstance(dropout, Mapping):
        return [_issue("contract.acquisition.registration_dropout", "Registration dropout disclosure must be an object")]
    issues: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for key in ("bound_image_count", "registered_image_count", "dropped_image_count"):
        value = dropout.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            issues.append(_issue(f"contract.acquisition.registration_dropout.{key}", f"Registration dropout has an invalid {key}"))
        else:
            counts[key] = value
    fraction = dropout.get("dropped_fraction")
    if (
        not isinstance(fraction, (int, float))
        or isinstance(fraction, bool)
        or not math.isfinite(float(fraction))
        or not 0.0 <= float(fraction) <= 1.0
    ):
        issues.append(
            _issue("contract.acquisition.registration_dropout.dropped_fraction", "Registration dropout fraction is invalid")
        )
        fraction = None
    filenames = dropout.get("dropped_filenames")
    if not isinstance(filenames, list) or any(not isinstance(name, str) or not name for name in filenames):
        issues.append(
            _issue("contract.acquisition.registration_dropout.dropped_filenames", "Registration dropout filenames are invalid")
        )
        filenames = None
    present = dropout.get("present")
    if not isinstance(present, bool):
        issues.append(_issue("contract.acquisition.registration_dropout.present", "Registration dropout has no explicit presence flag"))
        present = None
    if len(counts) == 3:
        bound = counts["bound_image_count"]
        dropped = counts["dropped_image_count"]
        registered = counts["registered_image_count"]
        expected_fraction = float(dropped) / float(bound) if bound else 0.0
        if dropped > bound or registered + dropped != bound:
            issues.append(
                _issue(
                    "contract.acquisition.registration_dropout.counts",
                    "Registration dropout counts do not reconcile with the bound capture count",
                )
            )
        elif fraction is not None and abs(float(fraction) - expected_fraction) > 1e-9:
            issues.append(
                _issue(
                    "contract.acquisition.registration_dropout.dropped_fraction",
                    "Registration dropout fraction disagrees with its recorded counts",
                )
            )
        if filenames is not None and len(filenames) != dropped:
            issues.append(
                _issue(
                    "contract.acquisition.registration_dropout.dropped_filenames",
                    "Registration dropout must name every dropped capture",
                )
            )
        if present is not None and present != (dropped > 0):
            issues.append(
                _issue(
                    "contract.acquisition.registration_dropout.present",
                    "Registration dropout presence flag conflicts with its counts",
                )
            )
    return issues


def validate_product_contract(contract: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate an existing manifest without touching its referenced files."""

    issues: list[dict[str, Any]] = []
    try:
        json.dumps(contract, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return [_issue("contract.not_json", f"Contract is not strict JSON: {exc}")]
    if contract.get("schema") != PRODUCT_CONTRACT_SCHEMA or contract.get("schema_version") != PRODUCT_CONTRACT_VERSION:
        issues.append(_issue("contract.schema", "Unsupported or missing product-contract schema"))
    if not contract.get("run_id") or not contract.get("engine"):
        issues.append(_issue("contract.identity", "Contract is missing run_id or engine"))
    dataset = contract.get("dataset") or {}
    if dataset.get("schema") != DATASET_FINGERPRINT_SCHEMA or not _HEX_SHA256.fullmatch(str(dataset.get("digest", ""))):
        issues.append(_issue("contract.dataset", "Contract has no valid content fingerprint"))
    artifacts = contract.get("artifacts") or {}
    for kind in ("ortho", "dsm"):
        artifact = artifacts.get(kind)
        if not isinstance(artifact, Mapping):
            issues.append(_issue(f"contract.artifact.{kind}", f"Contract has no {kind} artifact report"))
            continue
        if artifact.get("status") not in RASTER_STATES:
            issues.append(_issue(f"contract.artifact.{kind}.status", f"{kind} artifact status is invalid"))
        if artifact.get("status") in {"missing", "corrupt", "incompatible"} and artifact.get("valid"):
            issues.append(_issue(f"contract.artifact.{kind}.valid", f"Invalid {kind} artifact is marked valid"))
        digest = artifact.get("content_sha256")
        if artifact.get("valid") and not _HEX_SHA256.fullmatch(str(digest or "")):
            issues.append(_issue(f"contract.artifact.{kind}.digest", f"Valid {kind} artifact has no content hash"))
    acquisition = contract.get("acquisition_evidence")
    if acquisition is not None:
        if not isinstance(acquisition, Mapping) or acquisition.get("schema") != "dronestrata.product-acquisition-evidence/v1":
            issues.append(_issue("contract.acquisition.schema", "Product acquisition evidence has an unsupported schema"))
        else:
            for key in ("manifest_sha256", "binding_sha256"):
                if not _HEX_SHA256.fullmatch(str(acquisition.get(key) or "")):
                    issues.append(_issue(f"contract.acquisition.{key}", f"Product acquisition evidence has no valid {key}"))
            if acquisition.get("geometry_source") != "accepted_measured_camera_rays":
                issues.append(_issue("contract.acquisition.geometry", "Product geometry source is not measured camera evidence"))
            if acquisition.get("synthetic_observations_count_as_independent") is not False:
                issues.append(_issue("contract.acquisition.synthetic", "Synthetic observations must not receive independent-view credit"))
            for key in (
                "fine_measured_geometry_fraction",
                "coarse_fallback_geometry_fraction",
                "unresolved_geometry_fraction",
                "measured_texture_inversion_fraction",
            ):
                if key not in acquisition:
                    continue
                value = acquisition.get(key)
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    or not 0.0 <= float(value) <= 1.0
                ):
                    issues.append(_issue(f"contract.acquisition.{key}", f"Product acquisition evidence has an invalid {key}"))
            fractions = [
                acquisition.get("fine_measured_geometry_fraction"),
                acquisition.get("coarse_fallback_geometry_fraction"),
                acquisition.get("unresolved_geometry_fraction"),
            ]
            if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in fractions):
                if sum(float(value) for value in fractions) > 1.0 + 1e-6:
                    issues.append(_issue("contract.acquisition.geometry_fractions", "Geometry-source fractions are inconsistent"))
            raster_digest = acquisition.get("multiscale_raster_sha256")
            if raster_digest is not None and not _HEX_SHA256.fullmatch(str(raster_digest)):
                issues.append(_issue("contract.acquisition.raster", "Product acquisition evidence has no valid raster identity"))
            if acquisition.get("registration_dropout") is not None:
                issues.extend(_acquisition_dropout_issues(acquisition.get("registration_dropout")))
    bundle = contract.get("bundle")
    if bundle is not None:
        if not isinstance(bundle, Mapping) or bundle.get("schema") != PRODUCT_BUNDLE_SCHEMA:
            issues.append(_issue("contract.bundle.schema", "Published companion bundle has an unsupported schema"))
        else:
            ortho_digest = str(((artifacts.get("ortho") or {}).get("content_sha256")) or "")
            if bundle.get("run_id") != contract.get("run_id"):
                issues.append(_issue("contract.bundle.run", "Companion bundle belongs to a different run"))
            if bundle.get("source_orthomosaic_sha256") != ortho_digest:
                issues.append(_issue("contract.bundle.source", "Companion bundle is not bound to this orthomosaic"))
            preview_render = bundle.get("preview_render_contract")
            if preview_render is None:
                issues.append(
                    _issue(
                        "contract.bundle.preview_render",
                        "Published companion bundle has no decoded preview-to-raster identity record",
                    )
                )
            else:
                bundle_artifacts = bundle.get("artifacts")
                preview_artifact = (
                    (bundle_artifacts.get("preview") or {})
                    if isinstance(bundle_artifacts, Mapping)
                    else {}
                )
                dimensions = preview_render.get("dimensions_px") if isinstance(preview_render, Mapping) else None
                if (
                    not isinstance(preview_render, Mapping)
                    or preview_render.get("schema") != PREVIEW_RENDER_CONTRACT_SCHEMA
                    or preview_render.get("source_orthomosaic_sha256") != ortho_digest
                    or preview_render.get("preview_content_sha256") != preview_artifact.get("content_sha256")
                    or preview_render.get("mode") != "RGBA"
                    or preview_render.get("pixel_encoding") != "row-major-rgba8"
                    or not _HEX_SHA256.fullmatch(str(preview_render.get("rgba_pixel_sha256") or ""))
                    or not isinstance(dimensions, list)
                    or len(dimensions) != 2
                    or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in dimensions)
                ):
                    issues.append(
                        _issue(
                            "contract.bundle.preview_render",
                            "Preview render identity is incomplete or conflicts with its orthomosaic bundle",
                        )
                    )
            bundled = bundle.get("artifacts")
            if not isinstance(bundled, Mapping):
                issues.append(_issue("contract.bundle.artifacts", "Companion bundle artifacts must be an object"))
            else:
                required = {"confidence", "preview", "quality_report"}
                missing = sorted(required.difference(str(name) for name in bundled))
                if missing:
                    issues.append(
                        _issue(
                            "contract.bundle.required",
                            "Companion bundle omits a required final product artifact",
                            missing=missing,
                        )
                    )
                seen_paths: set[str] = set()
                for name, item in bundled.items():
                    if not re.fullmatch(r"[a-z][a-z0-9_]*", str(name)):
                        issues.append(_issue("contract.bundle.name", f"Unsafe companion artifact role: {name}"))
                    if not isinstance(item, Mapping):
                        issues.append(_issue("contract.bundle.artifact", f"Companion artifact '{name}' is invalid"))
                        continue
                    relative = Path(str(item.get("relative_path") or ""))
                    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                        issues.append(_issue("contract.bundle.relative_path", f"Unsafe companion path for '{name}'"))
                    path_value = str(item.get("path") or "")
                    if not path_value:
                        issues.append(_issue("contract.bundle.path", f"Companion artifact '{name}' has no path"))
                    elif path_value in seen_paths:
                        issues.append(_issue("contract.bundle.path", f"Companion artifact path is duplicated: {path_value}"))
                    seen_paths.add(path_value)
                    if not _HEX_SHA256.fullmatch(str(item.get("content_sha256") or "")):
                        issues.append(_issue("contract.bundle.digest", f"Companion artifact '{name}' has no valid hash"))
                    size = item.get("byte_size")
                    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                        issues.append(_issue("contract.bundle.size", f"Companion artifact '{name}' has an invalid size"))
                    if item.get("source_orthomosaic_sha256") != ortho_digest:
                        issues.append(
                            _issue(
                                "contract.bundle.source",
                                f"Companion artifact '{name}' is not bound to this orthomosaic",
                            )
                        )
    qa = contract.get("qa") or {}
    if qa.get("schema") != QA_SCHEMA or qa.get("status") not in QA_STATES:
        issues.append(_issue("contract.qa", "Contract has no valid QA document"))
    if contract.get("state") not in PRODUCT_STATES:
        issues.append(_issue("contract.state", "Product state is invalid"))
    evidence = qa.get("evidence") or {}
    if not isinstance(evidence, Mapping):
        issues.append(_issue("contract.qa.evidence", "QA evidence must be an object"))
    else:
        for metric, item in evidence.items():
            if not isinstance(item, Mapping) or str(item.get("status") or "").casefold() not in QA_EVIDENCE_STATES:
                issues.append(_issue("contract.qa.evidence", f"QA evidence for '{metric}' is invalid"))
    failures = qa.get("failures") or []
    if not isinstance(failures, list) or any(not isinstance(item, Mapping) for item in failures):
        issues.append(_issue("contract.qa.failures", "QA failures must be a list of objects"))
    else:
        expected_metric_failures, _expected_warnings = _metric_failures(
            qa.get("metrics") if isinstance(qa.get("metrics"), Mapping) else {},
            evidence if isinstance(evidence, Mapping) else {},
        )
        actual_codes = {str(item.get("code")) for item in failures}
        missing_codes = [item["code"] for item in expected_metric_failures if item["code"] not in actual_codes]
        if missing_codes:
            issues.append(
                _issue(
                    "contract.qa.metrics_inconsistent",
                    "QA failures omit required missing/invalid metric evidence",
                    missing_codes=missing_codes,
                )
            )
        active = [failure for failure in failures if not failure.get("overridden")]
        expected_qa_state = "failed" if active else "overridden" if failures else "passed"
        if qa.get("status") != expected_qa_state:
            issues.append(_issue("contract.qa.status_inconsistent", "QA status conflicts with its failures"))
    derived = _derive_state(contract)
    if contract.get("state") != derived:
        issues.append(
            _issue(
                "contract.state_inconsistent",
                f"Product state is '{contract.get('state')}', but evidence derives '{derived}'",
            )
        )
    if bool(contract.get("valid")) != (derived != "invalid"):
        issues.append(_issue("contract.valid_inconsistent", "Product valid flag conflicts with its evidence"))
    if bool(contract.get("publishable")) != (derived == "accepted"):
        issues.append(_issue("contract.publishable_inconsistent", "Product publishable flag conflicts with its evidence"))
    return issues


def write_product_contract(contract: Mapping[str, Any], path: str | Path) -> Path:
    """Atomically write a validated contract as strict JSON."""

    issues = validate_product_contract(contract)
    if issues:
        raise ValueError("Invalid product contract: " + "; ".join(issue["message"] for issue in issues))
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(contract, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        os.replace(temporary, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def verify_product_artifacts(
    contract: Mapping[str, Any],
    *,
    stop_event: threading.Event | None = None,
) -> list[dict[str, Any]]:
    """Re-hash the files referenced by a contract before or after publication."""

    issues = validate_product_contract(contract)
    for kind in ("ortho", "dsm"):
        artifact = ((contract.get("artifacts") or {}).get(kind) or {})
        path_value = artifact.get("path")
        if not path_value:
            issues.append(_issue(f"contract.artifact.{kind}.path", f"{kind} artifact has no path"))
            continue
        path = Path(str(path_value)).expanduser().resolve(strict=False)
        if not path.is_file():
            issues.append(_issue(f"contract.artifact.{kind}.missing", f"Published {kind} file is missing", path=str(path)))
            continue
        try:
            digest, stat = _sha256_file(path, 8 * 1024 * 1024, stop_event=stop_event)
        except ProductValidationCancelled:
            raise
        except (OSError, RuntimeError) as exc:
            issues.append(_issue(f"contract.artifact.{kind}.unreadable", str(exc), path=str(path)))
            continue
        if digest != artifact.get("content_sha256") or stat.st_size != artifact.get("byte_size"):
            issues.append(
                _issue(
                    f"contract.artifact.{kind}.identity",
                    f"Published {kind} bytes do not match the validated candidate",
                    path=str(path),
                )
            )
    bundle = contract.get("bundle")
    if isinstance(bundle, Mapping) and isinstance(bundle.get("artifacts"), Mapping):
        for name, artifact in bundle["artifacts"].items():
            if not isinstance(artifact, Mapping):
                continue
            path_value = artifact.get("path")
            if not path_value:
                continue
            path = Path(str(path_value)).expanduser().resolve(strict=False)
            if not path.is_file():
                issues.append(
                    _issue(
                        "contract.bundle.missing",
                        f"Published companion artifact '{name}' is missing",
                        path=str(path),
                    )
                )
                continue
            try:
                digest, stat = _sha256_file(path, 8 * 1024 * 1024, stop_event=stop_event)
            except ProductValidationCancelled:
                raise
            except (OSError, RuntimeError) as exc:
                issues.append(
                    _issue(
                        "contract.bundle.unreadable",
                        f"Companion artifact '{name}' cannot be verified: {exc}",
                        path=str(path),
                    )
                )
                continue
            if digest != artifact.get("content_sha256") or stat.st_size != artifact.get("byte_size"):
                issues.append(
                    _issue(
                        "contract.bundle.identity",
                        f"Published companion artifact '{name}' changed after validation",
                        path=str(path),
                    )
                )
        preview_render = bundle.get("preview_render_contract")
        preview_artifact = bundle["artifacts"].get("preview")
        if isinstance(preview_render, Mapping) and isinstance(preview_artifact, Mapping):
            preview_path = Path(str(preview_artifact.get("path") or "")).expanduser().resolve(strict=False)
            if preview_path.is_file():
                try:
                    from PIL import Image

                    with _PIL_LOCK:
                        with Image.open(preview_path) as image:
                            image.load()
                            dimensions = [int(image.width), int(image.height)]
                            mode = str(image.mode)
                            pixel_digest = hashlib.sha256(image.tobytes()).hexdigest()
                    if (
                        dimensions != preview_render.get("dimensions_px")
                        or mode != preview_render.get("mode")
                        or pixel_digest != preview_render.get("rgba_pixel_sha256")
                    ):
                        issues.append(
                            _issue(
                                "contract.bundle.preview_pixels",
                                "Published preview pixels do not match the validated raster-render record",
                                path=str(preview_path),
                            )
                        )
                except (OSError, ValueError) as exc:
                    issues.append(
                        _issue(
                            "contract.bundle.preview_pixels",
                            f"Published preview cannot be independently decoded: {exc}",
                            path=str(preview_path),
                        )
                    )
    return issues


def commit_product_directory(
    prepared_directory: str | Path,
    products_directory: str | Path,
    contract: Mapping[str, Any],
    contract_path: str | Path,
    *,
    stop_event: threading.Event | None = None,
) -> Path:
    """Publish files and their contract as one recoverable transaction.

    Directory rename makes the raster pair visible together.  Consumers treat
    the atomically-written contract as the commit marker.  If that final write
    fails, the just-published directory is immediately moved to quarantine so a
    filename-only discovery path cannot expose an uncommitted product.
    """

    prepared = Path(prepared_directory).expanduser().resolve()
    destination = Path(products_directory).expanduser().resolve()
    if (
        contract.get("state") == "accepted"
        and str(contract.get("engine") or "").casefold() == "colmap"
        and not isinstance(contract.get("bundle"), Mapping)
    ):
        raise ValueError(
            "Accepted COLMAP products require the content-bound confidence, report, and preview bundle"
        )
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing published products: {destination}")
    os.replace(prepared, destination)
    try:
        identity_issues = verify_product_artifacts(contract, stop_event=stop_event)
        if identity_issues:
            raise ValueError(
                "Published product identity check failed: "
                + "; ".join(item["message"] for item in identity_issues)
            )
        write_product_contract(contract, contract_path)
    except BaseException:
        try:
            quarantine_artifacts(
                destination,
                destination.parent / "quarantine",
                reason="contract-commit-failed",
                contract=contract,
            )
        finally:
            raise
    return destination


def create_staging_area(output_root: str | Path, run_id: str | None = None) -> Path:
    """Create a private run directory which is not discoverable as final output."""

    identifier = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id or uuid.uuid4().hex).strip("._")
    if not identifier:
        raise ValueError("run_id does not contain a safe filename character")
    stage = Path(output_root).expanduser().resolve() / ".dronestrata-staging" / identifier
    stage.mkdir(parents=True, exist_ok=False)
    return stage


def stage_artifacts(
    artifacts: Mapping[str, str | Path],
    staging_area: str | Path,
    *,
    move: bool = False,
) -> dict[str, str]:
    """Copy or move named artifacts into a staging area using stable filenames."""

    stage = Path(staging_area).expanduser().resolve()
    stage.mkdir(parents=True, exist_ok=True)
    staged: dict[str, str] = {}
    for name, source_value in artifacts.items():
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._")
        if not safe_name:
            raise ValueError(f"Unsafe artifact name: {name!r}")
        source = Path(source_value).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = stage / f"{safe_name}{source.suffix.lower()}"
        if destination.exists():
            raise FileExistsError(destination)
        if move:
            shutil.move(str(source), str(destination))
        else:
            shutil.copy2(source, destination)
        staged[str(name)] = str(destination)
    return staged


def quarantine_artifacts(
    staging_area: str | Path,
    quarantine_root: str | Path,
    *,
    reason: str,
    contract: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically remove rejected staged output from the publishable namespace."""

    source = Path(staging_area).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    root = Path(quarantine_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{source.name}-{uuid.uuid4().hex[:8]}"
    shutil.move(str(source), str(destination))
    record = {
        "schema": "dronestrata.quarantine/v1",
        "created_at": _now(),
        "reason": reason,
        "contract": _json_copy(contract) if contract is not None else None,
    }
    marker = destination / "quarantine.json"
    temporary = marker.with_name(f".{marker.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        os.replace(temporary, marker)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
