from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shutil
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image, ImageFilter, ImageStat

from .paths import LEGACY_ORTHO_ROOT, OP_LOG_DIR
from .safe_ops import OperationLog, utc_now

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
RAW_IMAGE_EXTS = {".dng"}


def natural_key(name: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def list_images(folder: str | Path) -> list[str]:
    root = Path(folder)
    if not root.exists():
        return []
    images: list[str] = []
    for item in sorted(root.iterdir(), key=lambda entry: natural_key(entry.name)):
        if item.is_file() and item.suffix.lower() in IMAGE_EXTS:
            images.append(item.name)
    return images


def _exif_tags(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            return dict(exif.items()) if exif else {}
    except Exception:
        return {}


def _has_gps(tags: Mapping[str | int, Any]) -> bool:
    return bool(tags.get(34853))


def _has_datetime(tags: Mapping[str | int, Any]) -> bool:
    return bool(tags.get(36867) or tags.get(306))


@dataclass
class PhotoSetInspection:
    path: str
    image_count: int
    total_size_bytes: int
    extensions: dict[str, int]
    sample_images: list[str]
    gps_count: int
    datetime_count: int
    mean_megapixels: float | None
    raw_photo_count: int = 0
    readable_image_count: int = 0
    unreadable_images: list[str] = field(default_factory=list)
    preflight_blockers: list[dict[str, Any]] = field(default_factory=list)
    capture_groups: list[dict[str, Any]] = field(default_factory=list)
    segment_assessment: dict[str, Any] = field(default_factory=dict)
    texture_assessment: dict[str, Any] = field(default_factory=dict)
    gsd_assessment: dict[str, Any] = field(default_factory=dict)
    survey_candidates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MapBuildConfig:
    engine: str = "micmac"  # "micmac" (bundled) or "odm" (fallback, if OpenDroneMap is installed)
    build_mode: str = "auto"
    chunk_size: int = 400
    overlap_k: int = 20
    neighbor_strategy: str = "sequential"
    seq_m: int = 8
    gps_radius_m: float = 150.0
    gps_max_degree: int = 20
    tiepoint_mode: str = "file"
    tiepoint_profile: str = "standard"
    tapioca_scale: int = 1200
    tapioca_ratio: float | None = None
    tapioca_lowres: int = 600
    tapioca_highres: int = 1800
    line_neighbors: int = 12
    line_jumps: str = "1,2,4,8"
    tapas_model: str = "RadialBasic"
    tapas_lib_foc: bool = True
    georef_mode: str = "none"
    gcp_def: str | None = None
    gcp_meas: str | None = None
    gps_sigma: float | None = None
    gcp_sigma_img: float = 0.01
    gcp_sigma_obj: float = 0.5
    generate_3d_surface: bool = True
    dense_quality: str = "balanced"
    dense_method: str = "malt"
    c3dc_mode: str = "QuickMac"
    use_gpu: bool = False
    recovery_matching: str = "boosted"
    run_schnaps: bool = False
    schnaps_min_coverage: float = 20.0
    radiom_egal: bool = False
    defcor: float | None = None
    zreg: int | None = None
    malt_zpas: float | None = None
    malt_sz_window: int | None = None
    malt_resol_ortho: float | None = None
    malt_maxflow: bool = False
    tawny_preset: str = "balanced"
    tawny_deq: int | None = None
    tawny_degrap: int | None = None
    tawny_szv: int | None = None
    tawny_corthr: float | None = None
    tawny_nb_per_image: float | None = None
    tawny_sat_thresh: float | None = None
    max_threads: int | None = None
    cleanup: bool = False
    output_root: str = str(OP_LOG_DIR / "runs")
    ortho_out: str = "Orthomosaic.tif"
    resume_from_existing: bool = False
    min_registration_ratio: float = 0.8
    min_aoi_extent_ratio: float = 0.8
    require_utm: bool = True
    colmap_matching_strategy: str = "auto"
    qa_overrides: dict[str, object] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StructuredLogEvent:
    timestamp: str
    level: str
    stage: str
    message: str


def _discover_engine_outputs(run_dir: Path) -> tuple[str | None, str | None]:
    """Locate the orthomosaic and DSM with the live engine's glob patterns.

    Reuses ``orthoGEN/outputs.discover_outputs`` so plan/status share one source
    of truth; falls back to the same patterns inline if the engine tree cannot be
    imported (e.g. discovery invoked before a build has put orthoGEN on sys.path).
    """
    try:
        if str(LEGACY_ORTHO_ROOT) not in sys.path:
            sys.path.insert(0, str(LEGACY_ORTHO_ROOT))
        from outputs import discover_outputs  # type: ignore

        return discover_outputs(str(run_dir))
    except Exception:
        ortho_patterns = (
            "Orthomosaic.tif",
            "Ortho-MEC-Malt/Orthomosaic.tif",
            "Ortho-MEC-Malt/Ort_*.tif",
            "MEC-Malt/Ortho/Ort_*.tif",
            "PIMs-*/Orthomosaic.tif",
            "PIMs-*/Orthophotomosaic.tif",
        )
        dsm_patterns = (
            "Ortho-MEC-Malt/Z_Num*_DeZoom*.tif",
            "MEC-Malt/Z_Num*_DeZoom*.tif",
            "MEC-Malt/Z_*.tif",
            "PIMs-*/Z_Num*_DeZoom*.tif",
        )

        def first(patterns: tuple[str, ...]) -> str | None:
            for pat in patterns:
                matches = sorted(run_dir.glob(pat))
                if matches:
                    return str(matches[0])
            return None

        return first(ortho_patterns), first(dsm_patterns)


@dataclass
class ArtifactRegistry:
    output_root: str
    orthomosaic: str | None = None
    dsm: str | None = None
    preview: str | None = None
    reports: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)

    @classmethod
    def discover(cls, output_root: str | Path) -> "ArtifactRegistry":
        root = Path(output_root)
        registry = cls(output_root=str(root))
        if not root.exists():
            return registry
        # Ortho/DSM come from the engine's precise glob patterns rather than a
        # loose "first .tif containing 'ortho'/'malt'" scan, which used to latch
        # onto intermediate MEC-Malt tiles or XML sidecars.
        ortho, dsm = _discover_engine_outputs(root)
        registry.orthomosaic = ortho
        registry.dsm = dsm
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            text = str(path)
            if text in {ortho, dsm}:
                continue
            lower = path.name.lower()
            # A preview is one the pipeline rendered (previews.make_preview writes
            # '<stem>_preview.jpg'); never surface a symlinked input photo, which
            # otherwise sorts first in the run directory.
            if not registry.preview and "preview" in lower and lower.endswith((".png", ".jpg", ".jpeg")):
                registry.preview = text
            elif lower.endswith((".json", ".html", ".md", ".pdf")):
                registry.reports.append(text)
            elif lower.endswith((".log", ".txt")):
                registry.logs.append(text)
        return registry

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MapBuildProgress:
    percent: float = 0.0
    stage_percent: float = 0.0
    current_stage: str = "ready"
    current_label: str = "Ready"
    stage_index: int = 0
    stage_count: int = 0
    elapsed_seconds: int = 0
    estimated_total_seconds: int | None = None
    remaining_seconds: int | None = None
    estimate_label: str = "Waiting to start"
    confidence: str = "rough"
    detail: str = "Progress will update after the map build starts."
    counters: dict[str, int] = field(default_factory=dict)


@dataclass
class MapBuildJobState:
    job_id: str | None = None
    engine: str = "micmac"
    running: bool = False
    status: str = "idle"
    stage: str = "ready"
    message: str = "Ready to build a map."
    started_at: str | None = None
    finished_at: str | None = None
    run_dir: str | None = None
    image_count: int = 0
    commands: list[dict[str, Any]] = field(default_factory=list)
    events: list[StructuredLogEvent] = field(default_factory=list)
    artifacts: ArtifactRegistry | None = None
    progress: MapBuildProgress = field(default_factory=MapBuildProgress)
    stop_requested: bool = False
    product_status: str = "not_published"
    product: dict[str, Any] | None = None
    qa_failures: list[dict[str, Any]] = field(default_factory=list)
    overrideable_failures: list[dict[str, Any]] = field(default_factory=list)
    restart_support: dict[str, Any] = field(
        default_factory=lambda: {
            "supported": False,
            "mode": "retry_new_run",
            "reason": "Retry creates a fresh run and preserves prior evidence.",
        }
    )

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def inspect_photo_set(path: str | Path) -> PhotoSetInspection:
    root = Path(path).expanduser()
    images = list_images(root)
    raw_images = (
        sorted(item.name for item in root.iterdir() if item.is_file() and item.suffix.lower() in RAW_IMAGE_EXTS)
        if root.is_dir()
        else []
    )
    gps_count = 0
    datetime_count = 0
    megapixels: list[float] = []
    ext_counts = Counter()
    dimension_counts: Counter[tuple[int, int]] = Counter()
    unreadable_images: list[str] = []
    size = 0
    for name in [*images, *raw_images]:
        p = root / name
        ext_counts[p.suffix.lower()] += 1
        try:
            size += p.stat().st_size
        except OSError:
            pass
        if name in images:
            try:
                with Image.open(p) as image:
                    if image.width <= 0 or image.height <= 0:
                        raise ValueError("zero-sized image")
                    dimension_counts[(image.width, image.height)] += 1
            except Exception:
                unreadable_images.append(name)
    # Sample EXIF evenly across the whole flight, not just the first 80 frames:
    # a GPS-less takeoff/calibration segment at the start would otherwise skew the
    # GPS ratio and silently flip auto-config to sequential/no-georeference.
    sample_cap = min(80, len(images))
    if len(images) > sample_cap > 0:
        step = len(images) / sample_cap
        sample_names = [images[int(i * step)] for i in range(sample_cap)]
    else:
        sample_names = list(images)
    for name in sample_names:
        p = root / name
        tags = _exif_tags(p)
        gps_count += 1 if _has_gps(tags) else 0
        datetime_count += 1 if _has_datetime(tags) else 0
        try:
            with Image.open(p) as img:
                megapixels.append((img.width * img.height) / 1_000_000)
        except Exception:
            pass
    if images and sample_cap:
        scale = len(images) / sample_cap
        gps_count = int(round(gps_count * scale))
        datetime_count = int(round(datetime_count * scale))
    warnings: list[str] = []
    blockers: list[dict[str, Any]] = []
    capture_groups = _capture_groups(images)
    segment_assessment = _segment_assessment(root, capture_groups)
    segment_assessment["signature"] = _segment_assessment_signature(capture_groups, segment_assessment)
    segment_assessment["decision_required"] = segment_assessment.get("recommendation") == "split_or_review"
    segment_assessment["decision_code"] = "combine_separate_surveys" if segment_assessment["decision_required"] else None
    texture_assessment = _texture_assessment(root, images)
    gsd_assessment = _gsd_assessment(root, images)
    survey_candidates = _survey_candidates(capture_groups, segment_assessment)
    if not root.exists():
        warnings.append("Photo folder does not exist.")
    readable_count = len(images) - len(unreadable_images)
    if readable_count < 3:
        blockers.append(
            {
                "code": "insufficient_readable_photos",
                "message": "At least three readable, overlapping photos are required for a georeferenced map.",
                "overrideable": False,
            }
        )
    if unreadable_images:
        blockers.append(
            {
                "code": "unreadable_photos",
                "message": f"{len(unreadable_images)} photo file(s) cannot be decoded and must be replaced or removed.",
                "overrideable": False,
                "files": unreadable_images[:20],
            }
        )
    if len(dimension_counts) > 1:
        warnings.append("Multiple image dimensions were detected; the engine will calibrate the observed camera groups independently.")
    if raw_images:
        blockers.append(
            {
                "code": "raw_conversion_required",
                "message": f"{len(raw_images)} DNG photo(s) need lossless TIFF/JPEG conversion before reconstruction.",
                "overrideable": False,
            }
        )
    if len(capture_groups) > 1 and segment_assessment.get("recommendation") == "review_before_build":
        warnings.append("Separated flight segments were detected and continuity is uncertain. Review the segment details before building.")
    if len(capture_groups) > 1 and segment_assessment.get("recommendation") == "split_or_review":
        warnings.append("Separated flight segments do not look spatially continuous. Split them unless you know they are one survey.")
    if len(images) > 1200:
        warnings.append("Large photo set: use the large-dataset build style and neighbor limits.")
    if images and gps_count / max(1, len(images)) < 0.5:
        warnings.append("GPS metadata is sparse; use flight-order or capture-time neighbors unless GCPs are available.")
    if texture_assessment.get("status") in {"vegetation_dominant", "repetitive_vegetation"}:
        warnings.append(
            "Vegetation or repetitive ground texture was detected; the automatic plan will use low-texture matching and recovery."
        )
    return PhotoSetInspection(
        path=str(root),
        image_count=len(images),
        total_size_bytes=size,
        extensions=dict(sorted(ext_counts.items())),
        sample_images=images[:12],
        gps_count=gps_count,
        datetime_count=datetime_count,
        mean_megapixels=round(sum(megapixels) / len(megapixels), 2) if megapixels else None,
        raw_photo_count=len(raw_images),
        readable_image_count=readable_count,
        unreadable_images=unreadable_images[:20],
        preflight_blockers=blockers,
        capture_groups=capture_groups,
        segment_assessment=segment_assessment,
        texture_assessment=texture_assessment,
        gsd_assessment=gsd_assessment,
        survey_candidates=survey_candidates,
        warnings=warnings,
    )


def _ratio_to_float(value: Any) -> float | None:
    try:
        if hasattr(value, "num") and hasattr(value, "den"):
            return float(value.num) / float(value.den)
        if hasattr(value, "values") and value.values:
            return _ratio_to_float(value.values[0])
        text = str(value)
        if "/" in text:
            left, right = text.split("/", 1)
            return float(left) / float(right)
        return float(text)
    except Exception:
        return None


def _gsd_assessment(root: Path, images: Sequence[str]) -> dict[str, Any]:
    samples: list[float] = []
    altitude_samples: list[float] = []
    focal_samples: list[float] = []
    sensor_samples: list[float] = []
    sample_count = min(40, len(images))
    sampled_names = [images[int(index * len(images) / sample_count)] for index in range(sample_count)] if sample_count else []
    absolute_altitudes_ignored = 0
    for name in sampled_names:
        try:
            import exifread
            from .capture_success import _extract_dji_xmp_metadata

            photo = root / name
            with photo.open("rb") as handle:
                tags = exifread.process_file(handle, details=False, strict=False)
            focal_mm = _ratio_to_float(tags.get("EXIF FocalLength"))
            focal35 = _ratio_to_float(tags.get("EXIF FocalLengthIn35mmFilm"))
            width_px = _ratio_to_float(tags.get("EXIF ExifImageWidth")) or _ratio_to_float(tags.get("Image ImageWidth"))
            altitude_m = _extract_dji_xmp_metadata(photo).get("relative_altitude_m")
            if altitude_m is None and _ratio_to_float(tags.get("GPS GPSAltitude")) is not None:
                absolute_altitudes_ignored += 1
            if not (focal_mm and focal35 and width_px and altitude_m):
                continue
            sensor_width_mm = (focal_mm * 36.0) / focal35
            gsd_cm_px = (altitude_m * sensor_width_mm / (focal_mm * width_px)) * 100.0
            if 0 < gsd_cm_px < 100:
                samples.append(gsd_cm_px)
                altitude_samples.append(altitude_m)
                focal_samples.append(focal_mm)
                sensor_samples.append(sensor_width_mm)
        except Exception:
            continue
    if not samples:
        return {
            "status": "unknown",
            "absolute_altitudes_ignored": absolute_altitudes_ignored,
            "message": "GSD needs a relative-to-takeoff height. Absolute GPS elevation was not used as flight height.",
        }
    samples_sorted = sorted(samples)
    median = samples_sorted[len(samples_sorted) // 2]
    return {
        "status": "estimated",
        "estimated_cm_per_pixel": round(median, 2),
        "sampled_images": len(samples),
        "altitude_median_m": round(sorted(altitude_samples)[len(altitude_samples) // 2], 2),
        "focal_length_median_mm": round(sorted(focal_samples)[len(focal_samples) // 2], 2),
        "sensor_width_estimate_mm": round(sorted(sensor_samples)[len(sensor_samples) // 2], 2),
        "altitude_reference": "dji_xmp_relative_to_takeoff",
        "absolute_altitudes_ignored": absolute_altitudes_ignored,
        "message": "Estimated from DJI relative altitude and camera focal metadata.",
    }


def _texture_assessment(root: Path, images: Sequence[str]) -> dict[str, Any]:
    if not images:
        return {"status": "unknown", "message": "No photos available for texture assessment."}
    sample = images[: min(40, len(images))]
    green_pixels = 0
    total_pixels = 0
    edge_means: list[float] = []
    luminance_stddevs: list[float] = []
    readable = 0
    for name in sample:
        try:
            with Image.open(root / name) as img:
                small = img.convert("RGB")
                small.thumbnail((160, 160))
                rgb = small.tobytes()
                total_pixels += len(rgb) // 3
                green_pixels += sum(
                    1
                    for offset in range(0, len(rgb) - 2, 3)
                    if rgb[offset + 1] > rgb[offset] * 1.08 and rgb[offset + 1] > rgb[offset + 2] * 1.08 and rgb[offset + 1] > 45
                )
                gray = small.convert("L")
                luminance_stddevs.append(float(ImageStat.Stat(gray).stddev[0]))
                edge = gray.filter(ImageFilter.FIND_EDGES)
                edge_means.append(float(ImageStat.Stat(edge).mean[0]))
                readable += 1
        except Exception:
            continue
    if not readable or not total_pixels:
        return {"status": "unknown", "message": "Photo texture could not be sampled."}
    vegetation_fraction = green_pixels / total_pixels
    mean_edge = sum(edge_means) / len(edge_means) if edge_means else 0.0
    mean_luma_stddev = sum(luminance_stddevs) / len(luminance_stddevs) if luminance_stddevs else 0.0
    vegetation_dominant = vegetation_fraction >= 0.42
    repetitive_vegetation = vegetation_fraction >= 0.2 and mean_edge >= 35.0 and mean_luma_stddev <= 70.0
    if vegetation_dominant:
        status = "vegetation_dominant"
        message = "Vegetation-dominant aerial imagery detected; low-texture matching may be needed for reliable tie-points."
    elif repetitive_vegetation:
        status = "repetitive_vegetation"
        message = "Repetitive vegetation texture detected; use the low-texture matching profile for a professional orthomosaic."
    else:
        status = "normal_texture"
        message = "Texture assessment does not indicate a vegetation-dominant low-texture set."
    return {
        "status": status,
        "sampled_images": readable,
        "vegetation_fraction": round(vegetation_fraction, 3),
        "mean_edge_response": round(mean_edge, 2),
        "mean_luminance_stddev": round(mean_luma_stddev, 2),
        "message": message,
    }


def create_photo_subset(
    source_dir: str | Path,
    first_image: str,
    last_image: str,
    *,
    output_root: str | Path = OP_LOG_DIR / "photo_sets",
    log: OperationLog | None = None,
) -> dict[str, Any]:
    source = Path(source_dir).expanduser().resolve(strict=False)
    images = list_images(source)
    if first_image not in images or last_image not in images:
        raise ValueError("Capture group image names were not found in the selected photo folder.")
    start = images.index(first_image)
    end = images.index(last_image)
    if start > end:
        start, end = end, start
    selected = images[start : end + 1]
    if len(selected) < 3:
        raise ValueError("A map-ready photo block must contain at least three overlapping images.")

    safe_first = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(selected[0]).stem)[:48]
    safe_last = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(selected[-1]).stem)[:48]
    target = Path(output_root) / f"{utc_now().replace(':', '').replace('-', '')}_{safe_first}_to_{safe_last}"
    target.mkdir(parents=True, exist_ok=True)
    for name in selected:
        src = source / name
        dst = target / name
        if dst.exists():
            continue
        try:
            dst.symlink_to(src)
        except OSError:
            shutil.copy2(src, dst)

    operation_log = log or OperationLog()
    operation_log.external_write(
        target,
        "Created managed photo subset for one capture group.",
        rollback=f"Delete {target} to remove this derived photo subset.",
    )
    inspection = inspect_photo_set(target)
    return {
        "ok": True,
        "path": str(target),
        "source_dir": str(source),
        "image_count": len(selected),
        "first_image": selected[0],
        "last_image": selected[-1],
        "inspection": inspection.to_json(),
    }


def _capture_groups(images: Sequence[str], *, gap_seconds: int = 120) -> list[dict[str, Any]]:
    dated: list[tuple[datetime | None, str]] = [(_timestamp_from_dji_name(name), name) for name in images]
    groups: list[list[tuple[datetime | None, str]]] = []
    current: list[tuple[datetime | None, str]] = []
    previous: datetime | None = None
    for dt, name in dated:
        if previous and dt and (dt - previous).total_seconds() > gap_seconds:
            groups.append(current)
            current = []
        current.append((dt, name))
        if dt:
            previous = dt
    if current:
        groups.append(current)
    return [
        {
            "image_count": len(group),
            "first_image": group[0][1],
            "last_image": group[-1][1],
            "start_time": group[0][0].isoformat() if group[0][0] else None,
            "end_time": group[-1][0].isoformat() if group[-1][0] else None,
        }
        for group in groups
    ]


def _segment_assessment(root: Path, groups: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if len(groups) <= 1:
        return {
            "status": "single_segment",
            "recommendation": "build_together",
            "message": "One continuous photo segment was detected.",
            "links": [],
        }

    links: list[dict[str, Any]] = []
    continuous_links = 0
    uncertain_links = 0
    for previous, current in zip(groups, groups[1:]):
        prev_name = str(previous.get("last_image") or "")
        curr_name = str(current.get("first_image") or "")
        prev_seq = _photo_sequence_number(prev_name)
        curr_seq = _photo_sequence_number(curr_name)
        sequence_gap = (curr_seq - prev_seq) if prev_seq is not None and curr_seq is not None else None
        time_gap_seconds = _time_gap_seconds(str(previous.get("end_time") or ""), str(current.get("start_time") or ""))
        prev_gps = _read_exif_gps(root / prev_name)
        curr_gps = _read_exif_gps(root / curr_name)
        distance_m = haversine_m(prev_gps[0], prev_gps[1], curr_gps[0], curr_gps[1]) if prev_gps and curr_gps else None

        sequence_continues = sequence_gap is not None and 0 < sequence_gap <= 3
        close_by_gps = distance_m is not None and distance_m <= 250
        reasonable_pause = time_gap_seconds is None or time_gap_seconds <= 45 * 60
        if close_by_gps and sequence_continues and reasonable_pause:
            verdict = "likely_pause_or_battery_swap"
            continuous_links += 1
        elif close_by_gps and reasonable_pause:
            verdict = "likely_same_area_pause"
            continuous_links += 1
        elif distance_m is None and sequence_continues and reasonable_pause:
            verdict = "sequence_continues_without_gps"
            uncertain_links += 1
        else:
            verdict = "possible_separate_flight"
        links.append(
            {
                "from": prev_name,
                "to": curr_name,
                "sequence_gap": sequence_gap,
                "time_gap_seconds": time_gap_seconds,
                "distance_m": round(distance_m, 2) if distance_m is not None else None,
                "verdict": verdict,
            }
        )

    if continuous_links == len(links):
        return {
            "status": "continuous_mapping_set",
            "recommendation": "build_together",
            "message": "Separated photo segments look spatially continuous, consistent with a pause or battery swap. Build them as one orthomosaic.",
            "links": links,
        }
    if continuous_links + uncertain_links == len(links):
        return {
            "status": "likely_continuous_mapping_set",
            "recommendation": "review_before_build",
            "message": "Photo numbering and timing suggest one paused mission, but GPS continuity could not be fully verified.",
            "links": links,
        }
    return {
        "status": "possibly_separate_flights",
        "recommendation": "split_or_review",
        "message": "Some separated segments do not look like a direct continuation of the same survey.",
        "links": links,
    }


def _survey_candidates(groups: Sequence[dict[str, Any]], assessment: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not groups:
        return []
    links = list(assessment.get("links") or [])
    candidates: list[dict[str, Any]] = []
    start = 0
    for idx, link in enumerate(links):
        if str(link.get("verdict") or "") == "possible_separate_flight":
            candidates.append(_survey_candidate(groups, start, idx))
            start = idx + 1
    candidates.append(_survey_candidate(groups, start, len(groups) - 1))
    return [candidate for candidate in candidates if candidate["image_count"] > 0]


def _segment_assessment_signature(
    groups: Sequence[Mapping[str, Any]],
    assessment: Mapping[str, Any],
) -> str:
    evidence = {
        "groups": [
            {
                "first_image": group.get("first_image"),
                "last_image": group.get("last_image"),
                "image_count": group.get("image_count"),
                "start_time": group.get("start_time"),
                "end_time": group.get("end_time"),
            }
            for group in groups
        ],
        "links": [
            {
                "from": link.get("from"),
                "to": link.get("to"),
                "verdict": link.get("verdict"),
                "distance_m": link.get("distance_m"),
                "time_gap_seconds": link.get("time_gap_seconds"),
            }
            for link in assessment.get("links") or []
            if isinstance(link, Mapping)
        ],
        "recommendation": assessment.get("recommendation"),
    }
    return hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest()


def _survey_candidate(groups: Sequence[dict[str, Any]], start: int, end: int) -> dict[str, Any]:
    selected = list(groups[start : end + 1])
    if not selected:
        return {
            "first_group": start + 1,
            "last_group": end + 1,
            "image_count": 0,
            "first_image": "",
            "last_image": "",
            "status": "empty",
            "buildable": False,
            "blocker": "At least three overlapping photos are required for a map subset.",
        }
    image_count = sum(int(group.get("image_count") or 0) for group in selected)
    buildable = image_count >= 3
    return {
        "first_group": start + 1,
        "last_group": end + 1,
        "image_count": image_count,
        "first_image": selected[0].get("first_image"),
        "last_image": selected[-1].get("last_image"),
        "start_time": selected[0].get("start_time"),
        "end_time": selected[-1].get("end_time"),
        "status": "paused_mapping_set" if len(selected) > 1 else "single_segment",
        "buildable": buildable,
        "blocker": None if buildable else "At least three overlapping photos are required for a map subset.",
    }


def _photo_sequence_number(name: str) -> int | None:
    numbers = re.findall(r"(\d+)", Path(name).stem)
    if not numbers:
        return None
    try:
        return int(numbers[-1])
    except ValueError:
        return None


def _time_gap_seconds(previous_end: str, current_start: str) -> int | None:
    try:
        previous = datetime.fromisoformat(previous_end)
        current = datetime.fromisoformat(current_start)
        return max(0, int((current - previous).total_seconds()))
    except ValueError:
        return None


def _read_exif_gps(path: Path) -> tuple[float, float] | None:
    try:
        import exifread

        with path.open("rb") as handle:
            tags = exifread.process_file(handle, details=False, strict=False)
        lat_ref = tags.get("GPS GPSLatitudeRef")
        lon_ref = tags.get("GPS GPSLongitudeRef")
        lat = tags.get("GPS GPSLatitude")
        lon = tags.get("GPS GPSLongitude")
        if not (lat and lon and lat_ref and lon_ref):
            return None

        def to_deg(values: Any) -> float:
            degrees, minutes, seconds = [float(item.num) / float(item.den) for item in values.values]
            return degrees + minutes / 60.0 + seconds / 3600.0

        lat_deg = to_deg(lat)
        lon_deg = to_deg(lon)
        if str(lat_ref.values[0]).lower() == "s":
            lat_deg *= -1
        if str(lon_ref.values[0]).lower() == "w":
            lon_deg *= -1
        return lat_deg, lon_deg
    except Exception:
        return None


def _timestamp_from_dji_name(name: str) -> datetime | None:
    match = re.search(r"DJI_(\d{14})_", name)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def suggest_map_build(inspection: PhotoSetInspection) -> MapBuildConfig:
    count = inspection.image_count
    gps_ratio = inspection.gps_count / max(1, count)
    time_ratio = inspection.datetime_count / max(1, count)
    texture_status = str(inspection.texture_assessment.get("status") or "")
    hard_texture_statuses = {"vegetation_dominant", "repetitive_vegetation"}
    vegetation_survey = texture_status in hard_texture_statuses and gps_ratio >= 0.65 and 40 <= count <= 600
    if count > 800:
        chunk_size, overlap = 400, 30
    elif count > 250:
        chunk_size, overlap = 300, 20
    else:
        chunk_size, overlap = 1_000_000, 0
    build_mode = "large_dataset" if count > 250 else "standard"
    strategy = "gps" if gps_ratio >= 0.65 else "exif_time" if time_ratio >= 0.65 else "sequential"
    dense_quality = "fast" if count > 1200 else "balanced"
    # Use every resource the host offers: all CPU cores, and the GPU whenever the
    # active engine can genuinely use it (auto mode falls back to CPU if not).
    try:
        from .hardware import detect_hardware

        rec = detect_hardware().get("recommended", {})
    except Exception:
        rec = {}
    return MapBuildConfig(
        engine=str(rec.get("engine", "micmac")),
        use_gpu=bool(rec.get("use_gpu", False)),
        max_threads=rec.get("max_threads"),
        build_mode=build_mode,
        chunk_size=chunk_size,
        overlap_k=overlap,
        neighbor_strategy=strategy,
        seq_m=16 if vegetation_survey else 10 if count > 800 else 8,
        gps_radius_m=220.0 if vegetation_survey else 150.0,
        gps_max_degree=36 if vegetation_survey and strategy == "gps" else 24 if strategy == "gps" else 20,
        tiepoint_profile="forest_low_texture" if vegetation_survey else "standard",
        tapioca_scale=1600 if vegetation_survey else 1200,
        tapioca_ratio=0.72 if vegetation_survey else None,
        tapioca_lowres=700 if vegetation_survey else 600,
        tapioca_highres=2000 if vegetation_survey else 1800,
        line_neighbors=14 if vegetation_survey else 12,
        # RadialBasic (5 params) is numerically more stable on weak/low-texture
        # vegetation networks; the higher-DOF Fraser (12) tends to diverge or hit
        # a singular normal matrix in Campari there (confirmed on the boafe canopy).
        tapas_model="RadialBasic",
        dense_quality=dense_quality,
        georef_mode="exif" if gps_ratio >= 0.65 else "none",
        gps_sigma=3.0 if gps_ratio >= 0.65 else None,
        # A map request must never silently downgrade into orientation-only work.
        # Large datasets use chunking and a faster dense tier, but still produce
        # the promised orthomosaic + DSM contract.
        generate_3d_surface=True,
        recovery_matching="flightline_multiscale" if vegetation_survey else "boosted",
        radiom_egal=vegetation_survey,
        defcor=0.25 if vegetation_survey else None,
        malt_zpas=0.35 if vegetation_survey else None,
        malt_sz_window=2 if vegetation_survey else None,
        tawny_preset="seamless" if vegetation_survey else "balanced",
        tawny_deq=2 if vegetation_survey else None,
        tawny_degrap=1 if vegetation_survey else None,
        tawny_szv=3 if vegetation_survey else None,
        tawny_corthr=0.6 if vegetation_survey else None,
        tawny_nb_per_image=60000.0 if vegetation_survey else None,
    )


def chunk_images(images: Sequence[str], chunk_size: int, overlap: int) -> list[list[str]]:
    if chunk_size <= 0 or chunk_size >= len(images):
        return [list(images)]
    overlap = min(max(overlap, 0), chunk_size - 1)
    chunks: list[list[str]] = []
    start = 0
    while start < len(images):
        end = min(start + chunk_size, len(images))
        chunks.append(list(images[start:end]))
        if end == len(images):
            break
        start = end - overlap
    return chunks


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _dense_params(quality: str) -> tuple[int, int]:
    if quality == "fast":
        return 8, 1
    if quality == "high":
        return 2, 4
    return 4, 2


def _tapioca_optional_args(config: MapBuildConfig) -> list[str]:
    args: list[str] = []
    if config.tapioca_ratio is not None and config.tapioca_ratio > 0:
        args.append(f"Ratio={config.tapioca_ratio:g}")
    return args


def _line_jump_arg(value: str | Sequence[int] | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        if cleaned.startswith("[") and cleaned.endswith("]"):
            return f"Jump={cleaned}"
        return f"Jump=[{cleaned}]"
    jumps = ",".join(str(int(item)) for item in value)
    return f"Jump=[{jumps}]" if jumps else None


def _tapioca_file_cmd(neighbor_file: str, config: MapBuildConfig) -> list[str]:
    return ["mm3d", "Tapioca", "File", neighbor_file, str(config.tapioca_scale), *_tapioca_optional_args(config)]


def _tapioca_line_cmd(pattern: str, config: MapBuildConfig) -> list[str]:
    cmd = ["mm3d", "Tapioca", "Line", pattern, str(config.tapioca_scale), str(config.line_neighbors)]
    jump_arg = _line_jump_arg(config.line_jumps)
    if jump_arg:
        cmd.append(jump_arg)
    cmd.extend(_tapioca_optional_args(config))
    return cmd


def _tapioca_mulscale_cmd(pattern: str, config: MapBuildConfig) -> list[str]:
    cmd = [
        "mm3d",
        "Tapioca",
        "MulScale",
        pattern,
        str(config.tapioca_lowres),
        str(config.tapioca_highres),
        "NbMinPt=4",
    ]
    cmd.extend(_tapioca_optional_args(config))
    return cmd


def _uses_bounded_recovery(config: MapBuildConfig) -> bool:
    return str(config.recovery_matching or "").lower() in {
        "flightline_multiscale",
        "line_multiscale",
        "bounded",
        "professional",
        "canopy",
    }


def _malt_optional_args(config: MapBuildConfig) -> list[str]:
    args: list[str] = []
    if config.malt_sz_window is not None:
        args.append(f"SzW={int(config.malt_sz_window)}")
    if config.malt_zpas is not None:
        args.append(f"ZPas={config.malt_zpas:g}")
    if config.malt_resol_ortho is not None:
        args.append(f"ResolOrtho={config.malt_resol_ortho:g}")
    if config.malt_maxflow:
        args.append("MaxFlow=1")
    return args


def _tawny_optional_args(config: MapBuildConfig) -> list[str]:
    args: list[str] = []
    preset = str(config.tawny_preset or "balanced").lower()
    deq = config.tawny_deq
    degrap = config.tawny_degrap
    szv = config.tawny_szv
    corthr = config.tawny_corthr
    nb_per_image = config.tawny_nb_per_image
    if preset == "seamless":
        deq = 2 if deq is None else deq
        degrap = 1 if degrap is None else degrap
        szv = 3 if szv is None else szv
        corthr = 0.6 if corthr is None else corthr
        nb_per_image = 60000.0 if nb_per_image is None else nb_per_image
    elif preset == "faithful":
        deq = 1 if deq is None else deq
        degrap = 0 if degrap is None else degrap
    if deq is not None:
        args.append(f"DEq={int(deq)}")
    if degrap is not None:
        args.append(f"DegRap={int(degrap)}")
    if szv is not None:
        args.append(f"SzV={int(szv)}")
    if corthr is not None:
        args.append(f"CorThr={corthr:g}")
    if nb_per_image is not None:
        args.append(f"NbPerIm={nb_per_image:g}")
    if config.tawny_sat_thresh is not None:
        args.append(f"SatThresh={config.tawny_sat_thresh:g}")
    return args


def build_georef_commands(pattern: str, ori_in: str, config: MapBuildConfig) -> list[dict[str, Any]]:
    if config.georef_mode in {"exif", "gps"}:
        commands = [
            {
                "stage": "georeference",
                "label": "Read photo GPS diagnostics",
                "cmd": ["mm3d", "XifGps2Txt", pattern],
            },
            {
                "stage": "georeference",
                "label": "Create local GPS orientation",
                "cmd": ["mm3d", "XifGps2Xml", pattern, "RAWGNSS_N"],
            },
            {
                "stage": "georeference",
                "label": "Align to photo GPS",
                "cmd": ["mm3d", "CenterBascule", pattern, ori_in, "RAWGNSS_N", "GeoInit"],
            },
        ]
        campari = [
            "mm3d", "Campari", pattern, "GeoInit", "GeoFinal",
            f"EmGPS=[RAWGNSS_N,{config.gps_sigma or 5:g}]",
        ]
        commands.append({"stage": "georeference", "label": "Refine GPS alignment", "cmd": campari})
        commands.append({
            "stage": "georeference",
            "label": "Fit and verify UTM output grid",
            "cmd": ["dronesuit", "fit-utm-controls", "GeoFinal", "EXIF-GPS", "--robust"],
        })
        return commands
    if config.georef_mode == "gcp":
        if not config.gcp_def or not config.gcp_meas:
            return []
        return [
            {
                "stage": "georeference",
                "label": "Align to ground control",
                "cmd": ["mm3d", "GCPBascule", pattern, ori_in, "GeoInit", config.gcp_def, config.gcp_meas],
            },
            {
                "stage": "georeference",
                "label": "Refine ground control",
                "cmd": [
                    "mm3d",
                    "Campari",
                    pattern,
                    "GeoInit",
                    "GeoFinal",
                    f"GCP=[{config.gcp_def},{config.gcp_sigma_img},{config.gcp_meas},{config.gcp_sigma_obj}]",
                    "AllFree=true",
                ],
            },
        ]
    return []


def _colmap_command_plan(images: Sequence[str], config: MapBuildConfig) -> dict[str, Any]:
    strategy = str(config.colmap_matching_strategy or "auto").lower()
    matcher = "auto GPS-aware spatial/sequential" if strategy == "auto" else strategy
    quality = str(config.dense_quality or "balanced")
    max_size, geometric = {
        "fast": (1000, False),
        "balanced": (1600, True),
        "high": (2400, True),
    }.get(quality, (1600, True))
    commands = [
        {"stage": "match_photos", "label": "Extract CUDA photo features", "cmd": ["colmap", "feature_extractor", "--image_path", "<staged-photos>", "--FeatureExtraction.use_gpu", "1"]},
        {"stage": "match_photos", "label": f"Match photos ({matcher})", "cmd": ["colmap", "<runtime-selected-matcher>", "--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"]},
        {"stage": "solve_cameras", "label": "Solve camera positions", "cmd": ["colmap", "mapper", "--database_path", "<run>/db.db", "--output_path", "<run>/sparse"]},
        {"stage": "solve_cameras", "label": "Recover a weak registration when needed", "cmd": ["colmap", "<bounded-expanded-matcher>", "then", "mapper", "<only-if-initial-QA-fails>"]},
        {"stage": "georeference", "label": "Fit camera centres to photo GPS", "cmd": ["colmap", "model_aligner", "--ref_is_gps", "1", "then", "robust-UTM-control-fit"]},
        {"stage": "build_surface", "label": "Prepare dense stereo", "cmd": ["colmap", "image_undistorter", "--max_image_size", str(max_size)]},
        {"stage": "build_surface", "label": "Reconstruct dense surface on CUDA", "cmd": ["colmap", "patch_match_stereo", "--PatchMatchStereo.geom_consistency", "1" if geometric else "0"]},
        {"stage": "build_surface", "label": "Fuse and clean the point cloud", "cmd": ["colmap", "stereo_fusion", "then", "pdal", "outlier-filter"]},
        {"stage": "build_orthomosaic", "label": "Build DSM and true orthomosaic", "cmd": ["pdal", "DSM", "then", "orthorectify.py", "--blend", "wta-consensus"]},
        {"stage": "inspect_outputs", "label": "Validate and atomically publish", "cmd": ["dronesuit", "product-contract", "coverage+sharpness+seams+misregistration+UTM"]},
    ]
    return {
        "engine": "colmap",
        "build_mode": "single_project",
        "requested_build_mode": config.build_mode,
        "engine_mode": "cuda",
        "image_count": len(images),
        "chunk_count": 1,
        "dense": {"enabled": True, "quality": quality, "max_image_size": max_size, "geometric_consistency": geometric},
        "georeferencing": {"mode": "EXIF GPS control fit", "required_utm": config.require_utm},
        "matching": {"strategy": strategy, "bounded_recovery": True},
        "recovery_matching": "expanded matching + new mapper attempt when registration/AOI QA fails",
        "resume_from_existing": False,
        "estimated_seconds": _estimated_total_seconds(len(images), config),
        "estimate_confidence": "rough; CUDA speed, image resolution, and scene texture dominate",
        "commands": commands,
    }


def _odm_command_plan(images: Sequence[str], config: MapBuildConfig) -> dict[str, Any]:
    commands = [
        {"stage": "prepare_dataset", "label": "Stage an immutable photo manifest", "cmd": ["dronesuit", "stage-photos", "<ODM-project>/images"]},
        {"stage": "match_photos", "label": "Run OpenDroneMap reconstruction", "cmd": ["odm", "--project-path", "<runs>", "<project>", "--orthophoto-resolution", "<auto-GSD>"]},
        {"stage": "georeference", "label": "Use ODM photo-GPS georeferencing", "cmd": ["odm", "georeferencing", "WGS84/UTM"]},
        {"stage": "build_surface", "label": "Build ODM DSM", "cmd": ["odm", "dem", "dsm.tif"]},
        {"stage": "build_orthomosaic", "label": "Build ODM orthomosaic", "cmd": ["odm", "orthophoto", "odm_orthophoto.tif"]},
        {"stage": "inspect_outputs", "label": "Measure shared raster QA", "cmd": ["dronesuit", "raster-qa", "coverage+sharpness+available-overlap-evidence"]},
        {"stage": "inspect_outputs", "label": "Validate and atomically publish", "cmd": ["dronesuit", "product-contract", "RGBA+DSM+UTM+baseline"]},
    ]
    return {
        "engine": "odm",
        "build_mode": "odm_project",
        "requested_build_mode": config.build_mode,
        "engine_mode": "native_or_container",
        "image_count": len(images),
        "chunk_count": 1,
        "dense": {"enabled": True, "quality": config.dense_quality, "implementation": "ODM"},
        "georeferencing": {"mode": "ODM EXIF GPS", "required_utm": config.require_utm},
        "matching": {"strategy": "ODM automatic"},
        "recovery_matching": "ODM internal reconstruction strategy",
        "resume_from_existing": False,
        "estimated_seconds": _estimated_total_seconds(len(images), config),
        "estimate_confidence": "rough; ODM runtime, CPU, RAM, image resolution, and scene texture dominate",
        "commands": commands,
    }


def build_map_command_plan(images: Sequence[str], config: MapBuildConfig) -> dict[str, Any]:
    engine = str(config.engine or "micmac").lower()
    if engine == "colmap":
        return _colmap_command_plan(images, config)
    if engine == "odm":
        return _odm_command_plan(images, config)
    build_mode = config.build_mode
    if build_mode == "auto":
        build_mode = "large_dataset" if len(images) > 250 else "standard"
    if build_mode == "chunked":
        build_mode = "large_dataset"
    zoomF, nbvi = _dense_params(config.dense_quality)
    pattern_all = build_pattern(images)
    commands: list[dict[str, Any]] = []
    engine_mode = "chunked" if build_mode == "large_dataset" else "standard"
    if build_mode == "standard":
        neighbor_file = "FileImagesNeighbour_GLOBAL.xml"
        commands.append(
            {
                "stage": "match_photos",
                "label": "Match overlapping photos",
                "cmd": _tapioca_file_cmd(neighbor_file, config),
            }
        )
        if _uses_bounded_recovery(config):
            commands.append(
                {
                    "stage": "match_photos",
                    "label": "Recover weak flight-line matches",
                    "cmd": _tapioca_line_cmd(pattern_all, config),
                }
            )
            commands.append(
                {
                    "stage": "match_photos",
                    "label": "Recover weak multiscale matches",
                    "cmd": _tapioca_mulscale_cmd(pattern_all, config),
                }
            )
        if config.run_schnaps:
            commands.append(
                {
                    "stage": "match_photos",
                    "label": "QC tie-point network",
                    "cmd": [
                        "mm3d",
                        "Schnaps",
                        pattern_all,
                        "ShowStats=true",
                        "NetworkExport=true",
                        "ExeWrite=false",
                        f"minPercentCoverage={config.schnaps_min_coverage:g}",
                    ],
                }
            )
        commands.append(
            {
                "stage": "solve_cameras",
                "label": "Solve camera positions",
                "cmd": [
                    "mm3d",
                    "Tapas",
                    config.tapas_model,
                    pattern_all,
                    "Out=OriRel",
                    f"LibFoc={1 if config.tapas_lib_foc else 0}",
                ],
            }
        )
        commands.append(
            {
                "stage": "refine_alignment",
                "label": "Refine alignment",
                "cmd": ["mm3d", "Campari", pattern_all, "OriRel", "OriRefined"],
            }
        )
        ori = "OriRefined"
    else:
        chunks = chunk_images(images, config.chunk_size, config.overlap_k)
        for idx, chunk in enumerate(chunks, 1):
            pattern = build_pattern(chunk)
            commands.append(
                {
                    "stage": "match_photos",
                    "label": f"Match photo group {idx}",
                    "cmd": _tapioca_file_cmd(f"FileImagesNeighbour_chunk_{idx}.xml", config),
                }
            )
            if idx == 1:
                subset = build_pattern(chunk[: max(6, min(40, len(chunk) // 2 or len(chunk)))])
                commands.append(
                    {
                        "stage": "calibrate_camera",
                        "label": "Calibrate camera",
                        "cmd": [
                            "mm3d",
                            "Tapas",
                            config.tapas_model,
                            subset,
                            "Out=CalibInit",
                            f"LibFoc={1 if config.tapas_lib_foc else 0}",
                        ],
                    }
                )
            commands.append(
                {
                    "stage": "solve_cameras",
                    "label": f"Solve camera group {idx}",
                    "cmd": [
                        "mm3d",
                        "Tapas",
                        config.tapas_model,
                        pattern,
                        "InCal=CalibInit",
                        f"Out=OriGroup{idx}",
                        f"LibFoc={1 if config.tapas_lib_foc else 0}",
                    ],
                }
            )
        commands.append(
            {
                "stage": "merge_alignment",
                "label": "Merge photo groups",
                "cmd": _tapioca_file_cmd("FileImagesNeighbour_GLOBAL.xml", config),
            }
        )
        if _uses_bounded_recovery(config):
            commands.append(
                {
                    "stage": "merge_alignment",
                    "label": "Recover weak full-survey matches",
                    "cmd": _tapioca_line_cmd(pattern_all, config),
                }
            )
        commands.append(
            {
                "stage": "solve_cameras",
                "label": "Solve full camera model",
                "cmd": [
                    "mm3d",
                    "Tapas",
                    config.tapas_model,
                    pattern_all,
                    "InCal=CalibInit",
                    "InOri=Seed",
                    "Out=GlobalRel",
                    f"LibFoc={1 if config.tapas_lib_foc else 0}",
                ],
            }
        )
        commands.append(
            {
                "stage": "refine_alignment",
                "label": "Refine full alignment",
                "cmd": ["mm3d", "Campari", pattern_all, "GlobalRel", "GlobalRel_Refined"],
            }
        )
        ori = "GlobalRel_Refined"
    georef_cmds = build_georef_commands(pattern_all, ori, config)
    commands.extend(georef_cmds)
    if georef_cmds:
        ori = "GeoFinal"
    if config.generate_3d_surface:
        if config.dense_method == "c3dc":
            c3dc = ["mm3d", "C3DC", config.c3dc_mode, pattern_all, ori, f"ZoomF={zoomF}"]
            if config.use_gpu:
                c3dc.append("UseGpu=1")
            if config.defcor is not None:
                c3dc.append(f"DefCor={config.defcor}")
            if config.zreg is not None:
                c3dc.append(f"ZReg={config.zreg}")
            commands.append({"stage": "build_surface", "label": "Build dense point cloud", "cmd": c3dc})
            tawny_src = f"PIMs-{config.c3dc_mode}"
        else:
            malt = ["mm3d", "Malt", "Ortho", pattern_all, ori, f"NbVI={nbvi}", f"ZoomF={zoomF}", "EZA=1", "DoOrtho=1"]
            malt.extend(_malt_optional_args(config))
            if config.use_gpu:
                malt.append("UseGpu=1")
            if config.defcor is not None:
                malt.append(f"DefCor={config.defcor}")
            if config.zreg is not None:
                malt.append(f"ZReg={config.zreg}")
            commands.append({"stage": "build_surface", "label": "Build elevation surface", "cmd": malt})
            tawny_src = "Ortho-MEC-Malt"
        commands.append(
            {
                "stage": "build_orthomosaic",
                "label": "Render orthomosaic",
                "cmd": [
                    "mm3d",
                    "Tawny",
                    tawny_src,
                    f"Out={config.ortho_out}",
                    f"RadiomEgal={1 if config.radiom_egal else 0}",
                    *_tawny_optional_args(config),
                ],
            }
        )
    return {
        "engine": "mm3d",
        "build_mode": build_mode,
        "engine_mode": engine_mode,
        "image_count": len(images),
        "chunk_count": len(chunk_images(images, config.chunk_size, config.overlap_k)) if build_mode == "large_dataset" else 1,
        "dense": {"enabled": config.generate_3d_surface, "quality": config.dense_quality, "zoomF": zoomF, "nbvi": nbvi},
        "georeferencing": {"mode": config.georef_mode, "commands": len(georef_cmds)},
        "tiepoint_profile": config.tiepoint_profile,
        "tapioca_ratio": config.tapioca_ratio,
        "mosaic_finish": config.tawny_preset,
        "recovery_matching": config.recovery_matching,
        "resume_from_existing": config.resume_from_existing,
        "estimated_seconds": _estimated_total_seconds(len(images), config),
        "estimate_confidence": "rough",
        "commands": commands,
    }


def build_pattern(images: Iterable[str]) -> str:
    names = [Path(img).name for img in images]
    if not names:
        return ""
    if len(names) == 1:
        return re.escape(names[0])
    # Enumerating every filename produces multi-kilobyte mm3d command lines for
    # large surveys (unreadable in the plan preview, and near the OS arg limit for
    # thousands of photos). Collapse big sets to the extension glob that is how the
    # pattern is actually passed to mm3d.
    if len(names) > 12:
        exts = {Path(n).suffix for n in names}
        if len(exts) == 1 and (ext := exts.pop()):
            return rf".*\{ext}"
        return ".*"
    return "(" + "|".join(re.escape(name) for name in names) + ")"


PROGRESS_RANGES: dict[str, tuple[float, float]] = {
    "ready": (0.0, 0.0),
    "prepare_dataset": (0.0, 8.0),
    "match_photos": (8.0, 34.0),
    "calibrate_camera": (34.0, 42.0),
    "solve_cameras": (42.0, 58.0),
    "merge_alignment": (58.0, 64.0),
    "refine_alignment": (64.0, 70.0),
    "georeference": (70.0, 78.0),
    "build_surface": (78.0, 94.0),
    "build_orthomosaic": (94.0, 99.0),
    "inspect_outputs": (99.0, 100.0),
    "stopped": (0.0, 0.0),
    "failed": (0.0, 0.0),
}

PROGRESS_LABELS: dict[str, str] = {
    "ready": "Ready",
    "prepare_dataset": "Preparing photos",
    "match_photos": "Finding photo matches",
    "calibrate_camera": "Calibrating camera",
    "solve_cameras": "Solving camera positions",
    "merge_alignment": "Merging photo groups",
    "refine_alignment": "Refining alignment",
    "georeference": "Anchoring to GPS/GCP",
    "build_surface": "Building DSM surface",
    "build_orthomosaic": "Rendering orthomosaic",
    "inspect_outputs": "Scanning outputs",
    "stopped": "Stopped",
    "failed": "Failed",
}


def _stage_from_status(status: str) -> str:
    text = status.lower()
    if "failed" in text:
        return "failed"
    if any(label in text for label in ("rejected", "unreferenced", "invalid")):
        return "inspect_outputs"
    if "stop" in text or "halted" in text:
        return "stopped"
    if "complete" in text or "finished" in text:
        return "inspect_outputs"
    # GPU (COLMAP) engine stages
    if "colmap" in text:
        if "feature" in text or "matching" in text:
            return "match_photos"
        if "mapper" in text:
            return "solve_cameras"
        if "georeference" in text:
            return "georeference"
        if "undistort" in text or "dense" in text or "fusion" in text:
            return "build_surface"
        return "prepare_dataset"
    if "orthorectifying" in text or "seamline" in text or "regression gate" in text or "georeferenced (utm)" in text:
        return "build_orthomosaic"
    if "building dsm" in text or "cleaning point cloud" in text or "exporting camera model" in text or "model qa" in text:
        return "build_surface"
    if "prepar" in text or "neighbor graph" in text or "copying" in text:
        return "prepare_dataset"
    if "calibration" in text or "calibrating" in text:
        return "calibrate_camera"
    if "global tapioca" in text or "seed" in text or "stitch" in text:
        return "merge_alignment"
    if "tapioca" in text or "sift" in text or "pastis" in text or "homol" in text:
        return "match_photos"
    if "tapas" in text or "apericloud" in text or "orientation" in text:
        return "solve_cameras"
    if "campari" in text:
        return "refine_alignment"
    if "georef" in text or "gps" in text or "gcp" in text or "centerbascule" in text or "xifgps" in text:
        return "georeference"
    if "malt" in text or "c3dc" in text or "dense" in text or "surface" in text:
        return "build_surface"
    if "tawny" in text or "mosaic" in text or "orthomosaic" in text:
        return "build_orthomosaic"
    return "prepare_dataset"


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _elapsed_seconds(started_at: str | None, finished_at: str | None = None) -> int:
    start = _parse_utc(started_at)
    if not start:
        return 0
    finish = _parse_utc(finished_at) or datetime.now(timezone.utc)
    return max(0, int((finish - start).total_seconds()))


def _estimated_total_seconds(image_count: int, config: MapBuildConfig) -> int:
    count = max(2, image_count)
    engine = str(config.engine or "micmac").lower()
    quality = str(config.dense_quality or "balanced")
    if engine == "colmap":
        strategy = str(config.colmap_matching_strategy or "auto").lower()
        feature_and_match = max(6 * 60, count * 3.2)
        if strategy == "exhaustive":
            feature_and_match += min(10 * 60 * 60, count * max(1, count - 1) * 0.12)
        elif strategy == "spatial":
            feature_and_match *= 1.15
        solve = max(4 * 60, count * 1.8)
        dense = max(12 * 60, count * {"fast": 4.0, "balanced": 7.0, "high": 12.0}.get(quality, 7.0))
        ortho_and_qa = max(8 * 60, count * 2.2)
        # Recovery is conditional. Budget an expected partial pass rather than
        # presenting its worst-case exhaustive cost as if every survey pays it.
        recovery_allowance = feature_and_match * (0.35 if strategy != "exhaustive" else 0.0)
        return int(feature_and_match + solve + dense + ortho_and_qa + recovery_allowance)
    if engine == "odm":
        threads = max(1, int(config.max_threads or 8))
        thread_factor = max(0.7, min(1.5, math.sqrt(8.0 / threads)))
        per_image = {"fast": 18.0, "balanced": 30.0, "high": 48.0}.get(quality, 30.0)
        reconstruction = max(25 * 60, (count ** 1.08) * per_image) * thread_factor
        product_qa = max(8 * 60, count * 2.0)
        return int(reconstruction + product_qa)
    build_mode = config.build_mode
    if build_mode == "auto":
        build_mode = "large_dataset" if count > 250 else "standard"
    dense_multiplier = {"fast": 5.0, "balanced": 9.0, "high": 16.0}.get(quality, 9.0)
    profile_factor = 1.0
    if config.tiepoint_profile == "forest_low_texture":
        profile_factor = 1.55
    elif config.tiepoint_profile in {"high_accuracy", "metric_accuracy"}:
        profile_factor = 1.35
    match = max(8 * 60, count * (7.5 if build_mode == "standard" else 5.5)) * profile_factor
    recovery = str(config.recovery_matching or "").lower()
    if recovery in {"flightline_multiscale", "line_multiscale", "bounded", "professional", "canopy"}:
        match += max(8 * 60, count * 7.0)
    elif recovery in {"exhaustive", "thorough", "all"}:
        match += max(30 * 60, min(12 * 60 * 60, (count * max(1, count - 1) / 2) * 0.6))
    solve = max(5 * 60, count * (2.2 if build_mode == "standard" else 3.4))
    georef = 4 * 60 if config.georef_mode != "none" else 0
    dense = max(10 * 60, count * dense_multiplier) if config.generate_3d_surface else 0
    mosaic = max(3 * 60, count * 1.3) if config.generate_3d_surface else 0
    chunk_overhead = max(0, math.ceil(count / max(1, config.chunk_size)) - 1) * 8 * 60 if build_mode == "large_dataset" else 0
    return int(match + solve + georef + dense + mosaic + chunk_overhead + 2 * 60)


def _count_xml_pairs(path: Path) -> int:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").count("<Cple>")
    except OSError:
        return 0


# A MicMac run directory holds tens of thousands of intermediate files, and
# _run_counters recursively globs it. Status polls arrive faster than those
# scans finish on big runs, so results are cached for a short window.
_COUNTERS_TTL_SECONDS = 2.0
_COUNTERS_CACHE: dict[tuple[str, int], tuple[float, dict[str, int]]] = {}
_COUNTERS_CACHE_LOCK = threading.Lock()


def _run_counters(run_dir: str | Path | None, image_count_hint: int = 0) -> dict[str, int]:
    if not run_dir:
        return {"image_count": image_count_hint}
    cache_key = (str(run_dir), image_count_hint)
    now = time.monotonic()
    with _COUNTERS_CACHE_LOCK:
        cached = _COUNTERS_CACHE.get(cache_key)
        if cached and now - cached[0] < _COUNTERS_TTL_SECONDS:
            return dict(cached[1])
    root = Path(run_dir)
    counters: dict[str, int] = {"image_count": image_count_hint}
    if not root.exists():
        return counters
    try:
        counters["working_images"] = len([p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    except OSError:
        counters["working_images"] = 0
    pastis = root / "Pastis"
    homol = root / "Homol"
    counters["feature_files"] = len(list(pastis.glob("LBPp*.dat"))) if pastis.exists() else 0
    counters["pair_attempts"] = len(list(pastis.glob("**/*.result"))) if pastis.exists() else 0
    counters["matched_pairs"] = len(list(homol.glob("**/*.dat"))) if homol.exists() else 0
    neighbor_files = sorted(root.glob("FileImagesNeighbour*.xml"))
    neighbor_pairs = max((_count_xml_pairs(path) for path in neighbor_files), default=0)
    exhaustive_pairs = (image_count_hint * (image_count_hint - 1)) // 2 if image_count_hint > 1 else 0
    counters["planned_pairs"] = max(neighbor_pairs, exhaustive_pairs if counters["pair_attempts"] > neighbor_pairs else 0)
    counters["oriented_images"] = len(list(root.glob("Ori-*/Orientation-*.xml")))
    counters["geo_images"] = len(list((root / "Ori-GeoFinal").glob("Orientation-*.xml"))) if (root / "Ori-GeoFinal").exists() else 0
    counters["dense_tiles"] = len(list(root.glob("MEC-Malt/**/*.tif"))) + len(list(root.glob("PIMs-*/*.tif")))
    depth_dir = root / "dense" / "stereo" / "depth_maps"
    counters["depth_maps"] = len(list(depth_dir.glob("*.bin"))) if depth_dir.exists() else 0
    with _COUNTERS_CACHE_LOCK:
        if len(_COUNTERS_CACHE) > 8:
            _COUNTERS_CACHE.clear()
        _COUNTERS_CACHE[cache_key] = (time.monotonic(), dict(counters))
    return counters


def _stage_fraction(stage: str, counters: Mapping[str, int], image_count: int) -> float:
    total = max(1, image_count or counters.get("image_count") or counters.get("working_images") or 1)
    if stage == "prepare_dataset":
        working = counters.get("working_images", 0)
        return min(0.95, working / total) if working else 0.15
    if stage == "match_photos":
        planned = counters.get("planned_pairs", 0)
        matched = counters.get("matched_pairs", 0)
        attempts = counters.get("pair_attempts", 0)
        features = counters.get("feature_files", 0)
        if planned:
            pair_fraction = min(0.95, matched / planned)
            attempt_fraction = min(0.9, attempts / planned) if attempts else 0.0
            feature_fraction = min(1.0, features / total)
            return max(pair_fraction, attempt_fraction, min(0.35, feature_fraction * 0.35))
        return min(0.45, features / total * 0.45) if features else 0.08
    if stage in {"calibrate_camera", "solve_cameras", "refine_alignment"}:
        oriented = counters.get("oriented_images", 0)
        return min(0.95, oriented / total) if oriented else 0.2
    if stage == "georeference":
        geo = counters.get("geo_images", 0)
        return min(0.95, geo / total) if geo else 0.35
    if stage == "build_surface":
        depth = counters.get("depth_maps", 0)
        if depth:
            # COLMAP writes up to 2 depth maps per image (photometric+geometric).
            return min(0.95, depth / max(1, 2 * total))
        return 0.75 if counters.get("dense_tiles", 0) else 0.25
    if stage == "build_orthomosaic":
        return 0.65
    if stage == "inspect_outputs":
        return 1.0
    return 0.0


def _progress_for_state(state: MapBuildJobState, *, image_count: int = 0, estimated_total: int | None = None) -> MapBuildProgress:
    counters = _run_counters(state.run_dir, image_count)
    command_stages = [str(item.get("stage") or "") for item in state.commands if item.get("stage")]
    stage_order = ["prepare_dataset"] + [stage for stage in command_stages if stage]
    current_stage = state.stage or _stage_from_status(state.status)
    if current_stage not in PROGRESS_RANGES:
        current_stage = _stage_from_status(state.status)
    stage_index = max(0, next((idx for idx, stage in enumerate(stage_order, start=1) if stage == current_stage), 0))
    if current_stage == "inspect_outputs":
        stage_index = len(stage_order) + 1
    elapsed = _elapsed_seconds(state.started_at, state.finished_at if not state.running else None)
    if estimated_total is None and state.progress.estimated_total_seconds:
        estimated_total = state.progress.estimated_total_seconds
    start, end = PROGRESS_RANGES.get(current_stage, (0.0, 0.0))
    stage_fraction = _stage_fraction(current_stage, counters, image_count)
    percent = start + ((end - start) * stage_fraction)
    if state.product_status in {"accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"}:
        percent = 100.0
        stage_fraction = 1.0
    elif current_stage == "failed":
        percent = max(1.0, state.progress.percent)
    elif current_stage == "stopped":
        percent = max(0.0, state.progress.percent)
    percent = round(max(0.0, min(100.0, percent)), 1)
    remaining: int | None = None
    confidence = "rough"
    if state.running:
        if percent >= 5 and elapsed > 0:
            observed_total = elapsed / max(0.05, percent / 100.0)
            if estimated_total:
                estimated_total = int(max(estimated_total, observed_total * 0.75))
                remaining = max(0, int(estimated_total - elapsed))
            else:
                estimated_total = int(observed_total)
                remaining = max(0, int(observed_total - elapsed))
            confidence = "adaptive"
        elif estimated_total:
            remaining = max(0, estimated_total - elapsed)
    elif state.product_status in {"accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"}:
        remaining = 0
        estimated_total = elapsed
        confidence = "actual"
    estimate_label = _format_eta(remaining, state.running)
    detail = _progress_detail(current_stage, counters)
    return MapBuildProgress(
        percent=percent,
        stage_percent=round(stage_fraction * 100, 1),
        current_stage=current_stage,
        current_label=PROGRESS_LABELS.get(current_stage, current_stage.replace("_", " ").title()),
        stage_index=stage_index,
        stage_count=max(len(stage_order), len(set(command_stages))),
        elapsed_seconds=elapsed,
        estimated_total_seconds=estimated_total,
        remaining_seconds=remaining,
        estimate_label=estimate_label,
        confidence=confidence,
        detail=detail,
        counters=counters,
    )


def _format_eta(remaining: int | None, running: bool) -> str:
    if not running:
        return "Not running"
    if remaining is None:
        return "Estimating after the first processing signals"
    if remaining < 60:
        return "Less than 1 minute remaining"
    minutes = int(round(remaining / 60))
    if minutes < 90:
        return f"About {minutes} minutes remaining"
    hours = minutes / 60
    return f"About {hours:.1f} hours remaining"


def _progress_detail(stage: str, counters: Mapping[str, int]) -> str:
    if stage == "match_photos":
        planned = counters.get("planned_pairs", 0)
        matched = counters.get("matched_pairs", 0)
        attempts = counters.get("pair_attempts", 0)
        features = counters.get("feature_files", 0)
        if attempts and planned:
            return f"{attempts} of {planned} photo-pair attempts processed; {matched} usable match files; {features} feature files ready."
        if planned:
            return f"{matched} of {planned} planned photo pairs matched; {features} feature files ready."
        return f"{features} feature files ready."
    if stage in {"solve_cameras", "refine_alignment", "georeference"}:
        return f"{counters.get('oriented_images', 0)} camera orientations written."
    if stage == "prepare_dataset":
        return f"{counters.get('working_images', 0)} photos are in the working directory."
    if stage == "build_surface":
        return f"{counters.get('dense_tiles', 0)} dense output tiles detected."
    return PROGRESS_LABELS.get(stage, stage.replace("_", " ").title())


class MapBuildManager:
    def __init__(self, log: OperationLog | None = None) -> None:
        self.log = log or OperationLog()
        self.lock = threading.RLock()
        self.thread: threading.Thread | None = None
        self.pipeline: Any = None
        self.state = MapBuildJobState()
        self.stop_requested = False
        self.stop_event = threading.Event()
        # True once the pipeline has emitted a real per-run directory. Until then
        # state.run_dir still points at the shared runs-root parent, and artifact
        # discovery against it would surface a *previous* run's outputs.
        self._run_dir_confirmed = False
        # A MicMac fatal error (e.g. aBestCam==0) and the terminal "Pipeline
        # failed" line arrive in different streamed update batches, so the
        # actionable hint has to persist across updates to reach the final message.
        self._fatal_hint = ""
        self._artifacts_cache: tuple[float, str, ArtifactRegistry] | None = None
        self._last_state_write = 0.0
        self._last_state_marker: tuple[Any, ...] | None = None

    def start(
        self,
        images_dir: str,
        config: MapBuildConfig,
        *,
        defer_start: bool = False,
    ) -> dict[str, Any]:
        with self.lock:
            if self.thread and (
                self.thread.is_alive()
                or (self.thread.ident is None and self.state.running)
            ):
                return {"ok": False, "error": "A map build is already running."}
            image_root = Path(images_dir).expanduser()
            if not image_root.is_dir():
                return {"ok": False, "error": f"Photo folder does not exist on the dronesuit server: {image_root}"}
            images = list_images(image_root)
            if len(images) < 3:
                return {
                    "ok": False,
                    "error": "Build Map needs a folder that directly contains at least three supported image files.",
                    "photo_folder": str(image_root),
                    "image_count": len(images),
                }
            output_root = Path(config.output_root).expanduser().resolve(strict=False)
            try:
                output_root.mkdir(parents=True, exist_ok=True)
                if not os.access(output_root, os.W_OK):
                    raise PermissionError(f"Output folder is not writable: {output_root}")
                try:
                    output_root.chmod(0o700)
                except OSError:
                    pass
            except OSError as exc:
                return {"ok": False, "error": f"Map output folder is unavailable: {exc}"}
            config.output_root = str(output_root)
            engine = str(config.engine or "micmac").lower()
            if engine == "colmap":
                return self._start_colmap(images_dir, config, images, defer_start=defer_start)
            if engine == "odm":
                return self._start_odm(images_dir, config, images, defer_start=defer_start)
            try:
                if str(LEGACY_ORTHO_ROOT) not in sys.path:
                    sys.path.insert(0, str(LEGACY_ORTHO_ROOT))
                from pipeline import MicMacPipeline  # type: ignore
            except Exception as exc:
                return {"ok": False, "error": f"The headless map engine is not importable: {exc}"}
            plan = build_map_command_plan(images, config)
            estimated_seconds = _estimated_total_seconds(len(images), config)
            restart_probe = getattr(sys.modules.get("pipeline"), "restart_support", None)
            restart_report = restart_probe() if callable(restart_probe) else {
                "supported": False,
                "mode": "retry_new_run",
                "reason": "Retry creates a fresh run and preserves prior evidence.",
            }
            self.pipeline = MicMacPipeline()
            self.stop_requested = False
            self.stop_event.clear()
            self._run_dir_confirmed = False
            self._fatal_hint = ""
            self._artifacts_cache = None
            self._last_state_write = 0.0
            self._last_state_marker = None
            self.state = MapBuildJobState(
                job_id=f"map-{uuid.uuid4().hex[:10]}",
                running=True,
                status="starting",
                stage="prepare_dataset",
                message="Preparing photo alignment.",
                started_at=utc_now(),
                run_dir=str(Path(config.output_root).expanduser()),
                image_count=len(images),
                commands=plan["commands"],
                events=[
                    StructuredLogEvent(
                        timestamp=utc_now(),
                        level="info",
                        stage="ready",
                        message=f"Queued {len(images)} photos using {plan['build_mode']} settings.",
                    )
                ],
                progress=MapBuildProgress(
                    percent=0.0,
                    current_stage="prepare_dataset",
                    current_label=PROGRESS_LABELS["prepare_dataset"],
                    stage_count=len(plan["commands"]) + 1,
                    estimated_total_seconds=estimated_seconds,
                    remaining_seconds=estimated_seconds,
                    estimate_label=_format_eta(estimated_seconds, True),
                    detail=f"{len(images)} photos queued for processing.",
                ),
                restart_support=restart_report,
            )
            self._write_run_state()
            self.thread = threading.Thread(target=self._run, args=(images_dir, config), daemon=True)
            if not defer_start:
                self.thread.start()
            self.log.external_write(
                config.output_root,
                "Photo map build output run started.",
                "Delete the generated run directory if the run should be discarded.",
            )
            return {"ok": True, "status": self.state.to_json()}

    def _start_colmap(
        self,
        images_dir: str,
        config: MapBuildConfig,
        images: list[str],
        *,
        defer_start: bool = False,
    ) -> dict[str, Any]:
        from . import colmap_engine

        if not colmap_engine.colmap_available():
            return {
                "ok": False,
                "error": (
                    "The GPU COLMAP engine was requested but COLMAP is not installed "
                    "(.dronesuit_tools/env_colmap missing). See the System check panel."
                ),
            }
        self.pipeline = None
        self.stop_requested = False
        self.stop_event.clear()
        self._run_dir_confirmed = False
        self._fatal_hint = ""
        self._artifacts_cache = None
        self._last_state_write = 0.0
        self._last_state_marker = None
        self.state = MapBuildJobState(
            job_id=f"map-colmap-{uuid.uuid4().hex[:8]}",
            engine="colmap",
            running=True,
            status="starting",
            stage="prepare_dataset",
            message="Preparing GPU (COLMAP) reconstruction.",
            started_at=utc_now(),
            run_dir=str(Path(config.output_root).expanduser()),
            image_count=len(images),
            events=[StructuredLogEvent(timestamp=utc_now(), level="info", stage="ready", message=f"Queued {len(images)} photos for the GPU (COLMAP) engine.")],
            restart_support=colmap_engine.restart_support(),
        )
        self._write_run_state()
        self.thread = threading.Thread(target=self._run_colmap, args=(images_dir, config), daemon=True)
        if not defer_start:
            self.thread.start()
        return {"ok": True, "status": self.state.to_json()}

    def _run_colmap(self, images_dir: str, config: MapBuildConfig) -> None:
        from . import colmap_engine

        try:
            inspection = inspect_photo_set(images_dir)
            est = inspection.gsd_assessment.get("estimated_cm_per_pixel") if isinstance(inspection.gsd_assessment, dict) else None
            # Texture is sampled from the full-resolution photos, so the ortho can
            # go to ~2x the native GSD without going soft.
            ortho_res_m = max(0.08, float(est) / 100.0 * 2.0) if est else 0.15
        except Exception:
            ortho_res_m = 0.2
        run_out = str(
            Path(config.output_root).expanduser()
            / f"colmap_{utc_now().replace(':', '').replace('-', '')}_{uuid.uuid4().hex[:8]}"
        )
        try:
            for update in colmap_engine.run_colmap(
                images_dir,
                run_out,
                ortho_resolution_m=ortho_res_m,
                dense_quality=str(config.dense_quality or "balanced"),
                stop_event=self.stop_event,
                qa_overrides=config.qa_overrides,
                min_registration_ratio=config.min_registration_ratio,
                min_aoi_extent_ratio=config.min_aoi_extent_ratio,
                require_utm=config.require_utm,
                matching_strategy=config.colmap_matching_strategy,
            ):
                with self.lock:
                    if update.get("ortho_path") and update.get("run_dir"):
                        self.state.run_dir = str(update["run_dir"])
                        self._run_dir_confirmed = True
                    elif update.get("run_dir"):
                        self.state.run_dir = str(update["run_dir"])
                        self._run_dir_confirmed = True
                    self._apply_update(update)
        except Exception as exc:
            with self.lock:
                self.state.running = False
                self.state.status = "failed"
                self.state.stage = "failed"
                self.state.message = f"GPU (COLMAP) build failed: {exc}"
                self.state.finished_at = utc_now()
                self._append_event("error", "failed", str(exc))
            return
        with self.lock:
            self.state.running = False
            if self.state.product_status in {"accepted", "accepted_with_override"}:
                self.state.status = "complete"
                self.state.stage = "inspect_outputs"
                self.state.message = "GPU map product passed validation."
            elif self.state.product_status in {"rejected", "unreferenced", "invalid"}:
                self.state.status = self.state.product_status
                self.state.stage = "inspect_outputs"
                self.state.message = "The GPU candidate was retained as QA evidence but was not published."
            elif "fail" not in self.state.status.lower() and "stop" not in self.state.status.lower():
                self.state.status = "failed"
                self.state.stage = "failed"
                self.state.message = self.state.message or "COLMAP ended without a validated map product."
            self.state.finished_at = utc_now()
            if self._run_dir_confirmed and self.state.run_dir:
                self.state.artifacts = ArtifactRegistry.discover(self.state.run_dir)
            self.state.progress = _progress_for_state(self.state, image_count=self.state.image_count)
            self._append_event("info", self.state.stage, self.state.message)

    def _start_odm(
        self,
        images_dir: str,
        config: MapBuildConfig,
        images: list[str],
        *,
        defer_start: bool = False,
    ) -> dict[str, Any]:
        from . import odm_engine

        if not odm_engine.odm_available():
            return {
                "ok": False,
                "error": (
                    "The ODM fallback engine was requested but OpenDroneMap is not installed on this host. "
                    "Install a container runtime and 'docker pull opendronemap/odm' (or run WebODM), then retry. "
                    "See the System check panel."
                ),
            }
        self.pipeline = None
        self.stop_requested = False
        self.stop_event.clear()
        self._run_dir_confirmed = False
        self._fatal_hint = ""
        self._artifacts_cache = None
        self._last_state_write = 0.0
        self._last_state_marker = None
        self.state = MapBuildJobState(
            job_id=f"map-odm-{uuid.uuid4().hex[:8]}",
            engine="odm",
            running=True,
            status="starting",
            stage="prepare_dataset",
            message="Preparing OpenDroneMap build.",
            started_at=utc_now(),
            run_dir=str(Path(config.output_root).expanduser()),
            image_count=len(images),
            events=[StructuredLogEvent(timestamp=utc_now(), level="info", stage="ready", message=f"Queued {len(images)} photos for the OpenDroneMap engine.")],
            restart_support=odm_engine.restart_support(),
        )
        self._write_run_state()
        self.thread = threading.Thread(target=self._run_odm, args=(images_dir, config), daemon=True)
        if not defer_start:
            self.thread.start()
        return {"ok": True, "status": self.state.to_json()}

    def launch(self) -> dict[str, Any]:
        """Launch a build that was prepared with ``defer_start=True``.

        The suite server uses this two-phase handoff so its durable project run
        exists before an engine can emit output or fail. Direct callers keep the
        original immediate-start behavior.
        """

        with self.lock:
            thread = self.thread
            if thread is None or not self.state.job_id:
                return {"ok": False, "error": "No prepared map build is waiting to start."}
            if thread.is_alive():
                return {"ok": True, "already_started": True, "status": self.state.to_json()}
            if thread.ident is not None:
                return {"ok": False, "error": "The prepared map worker has already exited and cannot be restarted."}
            if self.stop_event.is_set() or not self.state.running:
                return {"ok": False, "error": "The prepared map build was cancelled before launch."}
            try:
                thread.start()
            except Exception as exc:
                self.state.running = False
                self.state.status = "failed"
                self.state.stage = "failed"
                self.state.message = f"Map worker could not start: {exc}"
                self.state.finished_at = utc_now()
                self._append_event("error", "failed", self.state.message)
                return {"ok": False, "error": self.state.message, "status": self.state.to_json()}
            return {"ok": True, "status": self.state.to_json()}

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the active worker and return whether it has exited."""

        thread = self.thread
        if thread is None or thread.ident is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def _run_odm(self, images_dir: str, config: MapBuildConfig) -> None:
        from . import odm_engine

        ortho_cm: float | None = None
        try:
            inspection = inspect_photo_set(images_dir)
            est = inspection.gsd_assessment.get("estimated_cm_per_pixel") if isinstance(inspection.gsd_assessment, dict) else None
            ortho_cm = float(est) if est else None
        except Exception:
            ortho_cm = None
        try:
            for update in odm_engine.run_odm(
                images_dir,
                config.output_root,
                ortho_resolution_cm=ortho_cm,
                stop_event=self.stop_event,
                qa_overrides=config.qa_overrides,
                require_utm=config.require_utm,
                run_id=self.state.job_id,
            ):
                with self.lock:
                    if update.get("ortho_path") and update.get("run_dir"):
                        self.state.run_dir = str(update["run_dir"])
                        self._run_dir_confirmed = True
                    self._apply_update(update)
        except Exception as exc:
            with self.lock:
                self.state.running = False
                self.state.status = "failed"
                self.state.stage = "failed"
                self.state.message = f"OpenDroneMap build failed: {exc}"
                self.state.finished_at = utc_now()
                self._append_event("error", "failed", str(exc))
            return
        with self.lock:
            self.state.running = False
            if self.state.product_status in {"accepted", "accepted_with_override"}:
                self.state.status = "complete"
                self.state.stage = "inspect_outputs"
                self.state.message = "OpenDroneMap product passed validation."
            elif self.state.product_status in {"rejected", "unreferenced", "invalid"}:
                self.state.status = self.state.product_status
                self.state.stage = "inspect_outputs"
                self.state.message = "The OpenDroneMap candidate was retained as QA evidence but was not published."
            elif "fail" not in self.state.status.lower() and "stop" not in self.state.status.lower():
                self.state.status = "failed"
                self.state.stage = "failed"
                self.state.message = self.state.message or "OpenDroneMap ended without a validated map product."
            self.state.finished_at = utc_now()
            if self._run_dir_confirmed and self.state.run_dir:
                self.state.artifacts = ArtifactRegistry.discover(self.state.run_dir)
            self.state.progress = _progress_for_state(self.state, image_count=self.state.image_count)
            self._append_event("info", self.state.stage, self.state.message)

    def _run(self, images_dir: str, config: MapBuildConfig) -> None:
        assert self.pipeline is not None
        neighbor_params = {
            "m": config.seq_m,
            "radius": config.gps_radius_m,
            "max_degree": config.gps_max_degree,
            "fallback_m": config.seq_m,
        }
        try:
            for update in self.pipeline.run_chunked(
                images_dir=images_dir,
                output_root=config.output_root,
                chunk_size=config.chunk_size if config.build_mode != "standard" else 1_000_000,
                overlap_k=config.overlap_k if config.build_mode != "standard" else 0,
                tapioca_scale=config.tapioca_scale,
                neighbor_strategy=config.neighbor_strategy,
                neighbor_params=neighbor_params,
                cleanup=config.cleanup,
                pilot_count=None,
                make_sparse_cloud=True,
                georef_mode=config.georef_mode,
                gcp_def=config.gcp_def,
                gcp_meas=config.gcp_meas,
                zoomF=_dense_params(config.dense_quality)[0],
                nbvi=_dense_params(config.dense_quality)[1],
                generate_3d_surface=config.generate_3d_surface,
                tiepoint_mode=config.tiepoint_mode,
                tiepoint_profile=config.tiepoint_profile,
                tapioca_ratio=config.tapioca_ratio,
                mul_lowres=config.tapioca_lowres,
                mul_highres=config.tapioca_highres,
                line_neighbors=config.line_neighbors,
                line_jumps=config.line_jumps,
                run_schnaps=config.run_schnaps,
                schnaps_min_coverage=config.schnaps_min_coverage,
                tapas_model=config.tapas_model,
                tapas_lib_foc=config.tapas_lib_foc,
                gps_sigma=config.gps_sigma,
                gcp_sigma_img=config.gcp_sigma_img,
                gcp_sigma_obj=config.gcp_sigma_obj,
                dense_method=config.dense_method,
                c3dc_mode=config.c3dc_mode,
                c3dc_use_gpu=config.use_gpu,
                defcor=config.defcor,
                zreg=config.zreg,
                malt_zpas=config.malt_zpas,
                malt_sz_window=config.malt_sz_window,
                malt_resol_ortho=config.malt_resol_ortho,
                malt_maxflow=config.malt_maxflow,
                radiom_egal=config.radiom_egal,
                tawny_preset=config.tawny_preset,
                tawny_deq=config.tawny_deq,
                tawny_degrap=config.tawny_degrap,
                tawny_szv=config.tawny_szv,
                tawny_corthr=config.tawny_corthr,
                tawny_nb_per_image=config.tawny_nb_per_image,
                tawny_sat_thresh=config.tawny_sat_thresh,
                gpu_mode="auto" if config.use_gpu else "off",
                max_threads=config.max_threads,
                ortho_out=config.ortho_out,
                recovery_matching=config.recovery_matching,
                min_orientation_ratio=config.min_registration_ratio,
                qa_overrides=config.qa_overrides,
                require_utm=config.require_utm,
            ):
                with self.lock:
                    self._apply_update(update)
        except Exception as exc:
            with self.lock:
                self.state.running = False
                self.state.status = "failed"
                self.state.stage = "failed"
                self.state.message = self._fatal_hint or str(exc)
                self.state.finished_at = utc_now()
                self.state.progress = _progress_for_state(self.state, image_count=self.state.image_count)
                self._append_event("error", "failed", str(exc))
        else:
            # A generator ending is never product evidence. Every engine must emit
            # the common terminal contract before a map can be published.
            registry = (
                ArtifactRegistry.discover(self.state.run_dir)
                if self._run_dir_confirmed and self.state.run_dir
                else ArtifactRegistry(output_root=str(self.state.run_dir or ""))
            )
            with self.lock:
                self.state.running = False
                if self.stop_requested:
                    self.state.status = "stopped"
                    self.state.stage = "stopped"
                    self.state.message = "Map build stopped before final outputs were generated."
                elif self.state.stage == "failed" or "failed" in self.state.status.lower():
                    self.state.status = "failed"
                    self.state.stage = "failed"
                    if not self.state.message or self.state.message.lower() == "failed":
                        self.state.message = "Map build failed before final outputs were generated. Check the MicMac log."
                elif self.state.product_status in {"accepted", "accepted_with_override"}:
                    self.state.status = "complete"
                    self.state.stage = "inspect_outputs"
                    self.state.message = "Map product passed validation."
                elif self.state.product_status in {"rejected", "unreferenced", "invalid"}:
                    self.state.status = self.state.product_status
                    self.state.stage = "inspect_outputs"
                    self.state.message = "The candidate did not satisfy the product contract and was not published."
                else:
                    self.state.status = "failed"
                    self.state.stage = "failed"
                    self.state.message = (
                        "Map build ended without a validated orthomosaic and DSM contract. "
                        "Review the last engine event and retry from the preserved run evidence."
                    )
                self.state.finished_at = utc_now()
                if self._run_dir_confirmed and self.state.run_dir:
                    self.state.artifacts = registry
                self.state.progress = _progress_for_state(self.state, image_count=self.state.image_count)
                self._append_event("info", self.state.stage, self.state.message)

    def _apply_update(self, update: Mapping[str, Any]) -> None:
        if update.get("run_dir"):
            self.state.run_dir = str(update["run_dir"])
            self._run_dir_confirmed = True
        status = str(update.get("status") or self.state.status)
        self.state.status = status
        self.state.message = status.splitlines()[-1] if status else self.state.message
        self.state.running = bool(update.get("running", True))
        self.state.stage = _stage_from_status(status)
        if isinstance(update.get("product"), Mapping):
            self.state.product = dict(update["product"])
        if update.get("product_status"):
            self.state.product_status = str(update["product_status"])
        if isinstance(update.get("qa_failures"), list):
            self.state.qa_failures = [dict(item) for item in update["qa_failures"] if isinstance(item, Mapping)]
        if isinstance(update.get("overrideable_failures"), list):
            self.state.overrideable_failures = [dict(item) for item in update["overrideable_failures"] if isinstance(item, Mapping)]
        if isinstance(update.get("restart_support"), Mapping):
            self.state.restart_support = dict(update["restart_support"])
        # Once the run reaches a post-orientation stage the tie-point network was
        # successfully oriented (possibly via Martini recovery), so a stale
        # aBestCam hint must not be pinned onto a later, unrelated failure.
        if self.state.stage in {"refine_alignment", "georeference", "build_surface", "build_orthomosaic", "inspect_outputs"}:
            self._fatal_hint = ""
        if update.get("ortho_path") and self._run_dir_confirmed and self.state.run_dir:
            self.state.artifacts = ArtifactRegistry.discover(self.state.run_dir)
        log_text = str(update.get("log") or "")
        if log_text.strip():
            self.state.message = log_text.strip().splitlines()[-1]
        failure_lines: list[str] = []
        for line in log_text.splitlines()[-24:]:
            if line and not any(event.message == line for event in self.state.events[-48:]):
                self.state.events.append(StructuredLogEvent(timestamp=utc_now(), level="info", stage=self.state.stage, message=line))
            # Only terminal markers count. "Command returned non-zero" is logged by
            # the engine on the *first* try of a step it then retries and recovers
            # (Tapas RadialBasic->Fraser, chunk retries), so keying failure on it
            # transiently flipped a still-progressing run to "failed".
            if "Pipeline failed:" in line or "Georeferencing failed:" in line:
                failure_lines.append(line)
            if "aBestCam==0" in line and not self._fatal_hint:
                self._fatal_hint = (
                    "Camera positions could not be initialized from the tie-point network "
                    "(MicMac aBestCam==0). The photos matched too weakly or with too little "
                    "cross-strip overlap. Try a set with more overlap, add ground control, or "
                    "enable the Forest / low-texture profile with flight-line recovery."
                )
        if failure_lines:
            self.state.status = "failed"
            self.state.stage = "failed"
            self.state.message = self._fatal_hint or failure_lines[-1]
        self.state.events = self.state.events[-160:]
        self.state.progress = _progress_for_state(self.state, image_count=self.state.image_count)
        self._write_run_state()

    def _append_event(self, level: str, stage: str, message: str) -> None:
        self.state.events.append(StructuredLogEvent(timestamp=utc_now(), level=level, stage=stage, message=message))
        self.state.events = self.state.events[-160:]
        self._write_run_state()

    def _write_run_state(self) -> None:
        if not self.state.run_dir or not self._run_dir_confirmed:
            return
        marker = (
            self.state.running,
            self.state.status,
            self.state.stage,
            self.state.product_status,
            self.state.stop_requested,
        )
        now = time.monotonic()
        if marker == self._last_state_marker and now - self._last_state_write < 2.0:
            return
        root = Path(self.state.run_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        target = root / "dronesuit_map_run.json"
        staging = target.with_suffix(".json.tmp")
        try:
            with staging.open("w", encoding="utf-8") as handle:
                json.dump(self.state.to_json(), handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            try:
                staging.chmod(0o600)
            except OSError:
                pass
            os.replace(staging, target)
            try:
                directory_fd = os.open(root, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        finally:
            staging.unlink(missing_ok=True)
        self._last_state_write = now
        self._last_state_marker = marker

    def stop(self) -> dict[str, Any]:
        # Deliver the stop signal WITHOUT waiting for the state lock. The worker
        # can hold the lock for seconds during a large-run filesystem scan, and a
        # Stop that blocks on that lock is exactly the "I can't cancel my build"
        # complaint. pipeline.stop() only sets a thread-safe Event.
        self.stop_requested = True
        self.stop_event.set()
        if self.pipeline:
            try:
                self.pipeline.stop()
            except Exception as exc:
                self.log.record("map-stop", "pipeline.stop() raised during stop request.", error=str(exc))
        if not self.lock.acquire(timeout=0.5):
            # Signal is already delivered; the cosmetic state update can wait for
            # the next status poll rather than block the caller.
            return {
                "ok": True,
                "pending": True,
                "message": "Stop signal delivered; the active engine process is terminating cleanly.",
            }
        try:
            self.state.stop_requested = True
            self.state.status = "stop requested"
            self.state.message = "Stop requested. The active engine process is terminating cleanly."
            self.state.running = bool(self.thread and self.thread.is_alive())
            self.state.stage = "stopped" if not self.state.running else self.state.stage
            self.state.progress = _progress_for_state(self.state, image_count=self.state.image_count)
            self._append_event("warning", self.state.stage, self.state.message)
            return {"ok": True, "status": self.state.to_json()}
        finally:
            self.lock.release()

    def apply_product_override(self, run_id: str, product: Mapping[str, Any]) -> dict[str, Any]:
        """Synchronize an audited post-run QA override with the live snapshot."""
        with self.lock:
            if self.state.job_id != run_id:
                return {"ok": True, "historical": True}
            self.state.product = dict(product)
            failures = list((product.get("qa") or {}).get("failures") or [])
            self.state.qa_failures = [dict(item) for item in failures if isinstance(item, Mapping) and not item.get("overridden")]
            self.state.overrideable_failures = [dict(item) for item in self.state.qa_failures if item.get("overrideable")]
            if product.get("state") == "accepted":
                self.state.product_status = "accepted_with_override"
                self.state.status = "complete_with_override"
                self.state.stage = "inspect_outputs"
                self.state.message = "Map product published with an operator-recorded QA override."
                self.state.artifacts = ArtifactRegistry.discover(self.state.run_dir or "")
            self.state.progress = _progress_for_state(self.state, image_count=self.state.image_count)
            self._write_run_state()
            return {"ok": True, "status": self.state.to_json()}

    def snapshot(self) -> dict[str, Any]:
        if not self.lock.acquire(timeout=0.5):
            data = self.state.to_json()
            data["status_warning"] = "Map worker is busy applying an update; showing the latest cached state."
            return data
        try:
            if self._run_dir_confirmed and self.state.run_dir:
                self.state.artifacts = self._discover_artifacts(self.state.run_dir)
            self.state.progress = _progress_for_state(self.state, image_count=self.state.image_count)
            return self.state.to_json()
        finally:
            self.lock.release()

    def _discover_artifacts(self, run_dir: str) -> ArtifactRegistry:
        """Artifact discovery walks the whole run tree; cache it briefly so status polls stay cheap."""
        now = time.monotonic()
        cached = self._artifacts_cache
        if cached and cached[1] == run_dir and now - cached[0] < _COUNTERS_TTL_SECONDS and self.state.running:
            return cached[2]
        registry = ArtifactRegistry.discover(run_dir)
        self._artifacts_cache = (now, run_dir, registry)
        return registry


def config_from_payload(payload: Mapping[str, Any], inspection: PhotoSetInspection | None = None) -> MapBuildConfig:
    suggested = suggest_map_build(inspection) if inspection else MapBuildConfig()
    data = {**suggested.to_json(), **{k: v for k, v in dict(payload).items() if v is not None}}
    if "mode" in data and "build_mode" not in data:
        mode = str(data["mode"])
        data["build_mode"] = "large_dataset" if mode == "chunked" else mode
    if data.get("build_mode") == "auto" and inspection:
        data["build_mode"] = suggested.build_mode
    if data.get("georef_mode") == "gps":
        data["georef_mode"] = "exif"
    for key in [
        "chunk_size",
        "overlap_k",
        "seq_m",
        "gps_max_degree",
        "tapioca_scale",
        "tapioca_lowres",
        "tapioca_highres",
        "line_neighbors",
        "zreg",
        "malt_sz_window",
        "tawny_deq",
        "tawny_degrap",
        "tawny_szv",
        "max_threads",
    ]:
        if data.get(key) == "":
            data[key] = getattr(suggested, key, None)
        if data.get(key) == 0:
            data[key] = None if key in {"defcor", "zreg", "malt_sz_window", "tawny_deq", "tawny_degrap", "tawny_szv", "max_threads"} else data.get(key)
        if data.get(key) not in {None, ""}:
            data[key] = _coerce_number(key, data[key], int)
    for key in [
        "gps_radius_m",
        "gps_sigma",
        "gcp_sigma_img",
        "gcp_sigma_obj",
        "tapioca_ratio",
        "defcor",
        "schnaps_min_coverage",
        "malt_zpas",
        "malt_resol_ortho",
        "tawny_corthr",
        "tawny_nb_per_image",
        "tawny_sat_thresh",
        "min_registration_ratio",
        "min_aoi_extent_ratio",
    ]:
        if data.get(key) in {"", 0, "0"}:
            data[key] = None if key in {"gps_sigma", "tapioca_ratio", "malt_zpas", "malt_resol_ortho", "tawny_corthr", "tawny_nb_per_image", "tawny_sat_thresh"} else data.get(key)
        if data.get(key) not in {None, ""}:
            data[key] = _coerce_number(key, data[key], float)
    for key in ["use_gpu", "generate_3d_surface", "cleanup", "resume_from_existing", "require_utm"]:
        if key in data:
            data[key] = _coerce_bool(key, data[key])
    if not isinstance(data.get("qa_overrides"), Mapping):
        data["qa_overrides"] = {}
    else:
        data["qa_overrides"] = {str(key): value for key, value in data["qa_overrides"].items()}
    for key in ("min_registration_ratio", "min_aoi_extent_ratio"):
        if not 0 <= float(data[key]) <= 1:
            raise ValueError(f"Setting '{key}' must be between 0 and 1.")
    engine = str(data.get("engine") or "micmac").lower()
    if engine not in {"micmac", "colmap", "odm"}:
        raise ValueError(f"Unknown map engine: {engine!r}.")
    data["engine"] = engine
    matching = str(data.get("colmap_matching_strategy") or "auto").lower()
    if matching not in {"auto", "spatial", "sequential", "exhaustive"}:
        raise ValueError(f"Unknown COLMAP matching strategy: {matching!r}.")
    data["colmap_matching_strategy"] = matching
    _normalize_chunking(data)
    allowed = MapBuildConfig.__dataclass_fields__.keys()
    return MapBuildConfig(**{k: data[k] for k in allowed if k in data})


def _coerce_number(key: str, value: Any, kind: type) -> Any:
    try:
        number = kind(str(value).strip()) if not isinstance(value, (int, float)) else kind(value)
    except (TypeError, ValueError):
        raise ValueError(f"Setting '{key}' must be a number, got {value!r}.") from None
    if number < 0:
        raise ValueError(f"Setting '{key}' must not be negative, got {value!r}.")
    return number


def _coerce_bool(key: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"Setting '{key}' must be true or false, got {value!r}.")


def _normalize_chunking(data: dict[str, Any]) -> None:
    chunk_size = data.get("chunk_size")
    overlap_k = data.get("overlap_k")
    if isinstance(chunk_size, int) and chunk_size > 0:
        if chunk_size < 2:
            data["chunk_size"] = chunk_size = 2
        if isinstance(overlap_k, int) and overlap_k >= chunk_size:
            data["overlap_k"] = chunk_size - 1
