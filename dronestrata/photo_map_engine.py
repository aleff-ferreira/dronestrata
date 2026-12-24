# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shutil
import struct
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
PIPELINE_FAILURE_SCHEMA = "dronestrata.pipeline-failure/v1"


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
    photo_quality: dict[str, Any] = field(default_factory=dict)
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
    colmap_graph_bounds_explicit: bool = False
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
    ortho_resolution_m: float | None = None
    dsm_fill_distance_m: float | None = None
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
    acquisition_manifest: dict[str, object] | None = None
    qa_overrides: dict[str, object] = field(default_factory=dict)
    photo_selection_policy: str = "safe_auto"
    excluded_images: list[str] = field(default_factory=list)
    photo_preflight_signature: str | None = None
    accuracy_plan_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        if self.accuracy_plan_id is None:
            data.pop("accuracy_plan_id")
        return data


def resolve_colmap_ortho_resolution_m(
    config: MapBuildConfig,
    inspection: PhotoSetInspection | None = None,
) -> float:
    if config.ortho_resolution_m is not None:
        return float(config.ortho_resolution_m)
    assessment = inspection.gsd_assessment if inspection is not None else {}
    estimate = assessment.get("estimated_cm_per_pixel") if isinstance(assessment, Mapping) else None
    # Native camera detail by default: the photos' own ground sampling
    # distance is the highest resolution the data can support, so rendering
    # coarser discards recorded detail. Memory pressure is still handled
    # downstream (recommend_tiled_resolution_m plus the change_resolution
    # recovery action), and the operator chooses the detail level in the UI
    # before the build starts.
    try:
        return min(0.25, max(0.02, round(float(estimate) / 100.0, 3))) if estimate else 0.15
    except (TypeError, ValueError):
        return 0.2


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
    confidence: str | None = None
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
        contract: dict[str, Any] | None = None
        contract_path = root / "QA" / "product_contract.json"
        try:
            candidate_contract = json.loads(contract_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            candidate_contract = None
        if isinstance(candidate_contract, dict) and candidate_contract.get("state") == "accepted":
            contract = candidate_contract
            contract_artifacts = contract.get("artifacts") or {}
            declared_ortho = (contract_artifacts.get("ortho") or {}).get("path")
            declared_dsm = (contract_artifacts.get("dsm") or {}).get("path")
            if declared_ortho and Path(str(declared_ortho)).is_file():
                ortho = str(Path(str(declared_ortho)))
            if declared_dsm and Path(str(declared_dsm)).is_file():
                dsm = str(Path(str(declared_dsm)))
        registry.orthomosaic = ortho
        registry.dsm = dsm
        bundle = (contract or {}).get("bundle") or {}
        bundle_artifacts = bundle.get("artifacts") if isinstance(bundle, dict) else {}
        if isinstance(bundle_artifacts, dict):
            confidence_item = bundle_artifacts.get("confidence") or {}
            preview_item = bundle_artifacts.get("preview") or {}
            if confidence_item.get("path") and Path(str(confidence_item["path"])).is_file():
                registry.confidence = str(confidence_item["path"])
            if preview_item.get("path") and Path(str(preview_item["path"])).is_file():
                registry.preview = str(preview_item["path"])
        # An accepted product may expose preview/confidence only through its
        # content-bound bundle. Legacy loose debug files can belong to a prior
        # retry and are therefore usable only while no accepted contract exists.
        if contract is None:
            debug_confidence = root / "ortho_debug" / "confidence.tif"
            debug_preview = root / "ortho_debug" / "ortho_preview.png"
            if debug_confidence.is_file():
                registry.confidence = str(debug_confidence)
            if debug_preview.is_file():
                registry.preview = str(debug_preview)
            elif root.is_dir():
                loose_previews = sorted(path for path in root.glob("*preview*.png") if path.is_file())
                if loose_previews:
                    registry.preview = str(loose_previews[0])

        # Only canonical evidence is shown in the delivery UI. Archived retries
        # remain on disk, but a recursive "first preview wins" scan can mix one
        # attempt's PNG with another attempt's accepted GeoTIFF and QA metrics.
        report_candidates = [
            contract_path,
            root / "dronestrata_map_run.json",
            root / "manifest.json",
            root / "run.json",
            root / "ortho_debug" / "stats.json",
            root / "ortho_debug" / "artifact_lineage.json",
        ]
        qa_root = root / "QA"
        if qa_root.is_dir():
            report_candidates.extend(path for path in sorted(qa_root.iterdir()) if path.is_file())
        registry.reports = [
            str(path) for path in report_candidates
            if path.is_file() and path.suffix.lower() in {".json", ".html", ".md", ".pdf"}
        ]
        process_logs = root / "QA" / "process_logs"
        if process_logs.is_dir():
            registry.logs = [
                str(path) for path in sorted(process_logs.iterdir())
                if path.is_file() and path.suffix.lower() in {".log", ".txt"}
            ]
        return registry

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MapBuildProgress:
    schema: str = "dronestrata.build-progress/v2"
    percent: float = 0.0
    stage_percent: float = 0.0
    candidate_percent: float = 0.0
    current_stage: str = "ready"
    current_label: str = "Ready"
    stage_index: int = 0
    stage_count: int = 0
    stage_determinate: bool = False
    completed_units: int | float | None = None
    total_units: int | float | None = None
    unit: str | None = None
    stage_subphase: str | None = None
    stage_started_at: str | None = None
    stage_elapsed_seconds: int = 0
    stage_timings_seconds: dict[str, int] = field(default_factory=dict)
    current_item: str | None = None
    checkpoint: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    overall_determinate: bool = False
    completed_stages: list[str] = field(default_factory=list)
    overall_stage: str = "ready"
    overall_stage_index: int = 0
    elapsed_seconds: int = 0
    estimated_total_seconds: int | None = None
    remaining_seconds: int | None = None
    estimate_label: str = "Waiting to start"
    confidence: str = "rough"
    eta_low_seconds: int | None = None
    eta_high_seconds: int | None = None
    eta_basis: str = "unavailable"
    eta_range_label: str = "Waiting to start"
    detail: str = "Progress will update after the map build starts."
    counters: dict[str, int] = field(default_factory=dict)
    plan_id: str = "uninitialized"
    phase_plan: list[dict[str, Any]] = field(default_factory=list)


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
    failure: dict[str, Any] | None = None
    memory_safety: dict[str, Any] | None = None
    input_selection: dict[str, Any] | None = None
    revision: int = 0
    updated_at: str | None = None
    observed_at: str | None = None
    restart_support: dict[str, Any] = field(
        default_factory=lambda: {
            "supported": False,
            "mode": "retry_new_run",
            "reason": "Retry creates a fresh run and preserves prior evidence.",
        }
    )

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        progress = data.get("progress")
        if isinstance(progress, dict):
            progress["elapsed_seconds"] = _elapsed_seconds(
                self.started_at,
                self.finished_at if not self.running else None,
            )
            progress["stage_elapsed_seconds"] = _elapsed_seconds(
                self.progress.stage_started_at,
                self.finished_at if not self.running else None,
            )
        return data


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
    try:
        from .photo_preflight import assess_photo_set

        photo_quality = assess_photo_set(root, images)
        quality_summary = photo_quality.get("summary", {})
        gps_count = int(quality_summary.get("gps_count", gps_count))
        datetime_count = int(quality_summary.get("datetime_count", datetime_count))
        quality_megapixels = [
            float(item["megapixels"])
            for item in photo_quality.get("images", [])
            if item.get("megapixels") is not None
        ]
        if quality_megapixels:
            megapixels = quality_megapixels
    except Exception as exc:
        photo_quality = {
            "schema": "dronestrata.photo-preflight/v1",
            "status": "unavailable",
            "summary": {
                "photo_count": len(images),
                "readable_count": readable_count,
                "usable_count": readable_count,
                "gps_count": gps_count,
                "datetime_count": datetime_count,
                "recommended_exclusion_count": 0,
            },
            "findings": [{
                "code": "preflight_unavailable",
                "severity": "warning",
                "title": "Detailed image checks are unavailable",
                "message": str(exc)[:240],
                "recommended_action": "Run the system check, then inspect this folder again before a final build.",
                "files": [],
                "measured": {},
            }],
            "recommended_exclusions": [],
        }
        warnings.append("Detailed image-quality checks could not finish; the reconstruction engine will retain every readable photo.")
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
    if photo_quality.get("status") == "blocked" and readable_count >= 3:
        unique_count = readable_count - int(photo_quality.get("summary", {}).get("exact_duplicate_count", 0))
        blockers.append(
            {
                "code": "insufficient_distinct_photos",
                "message": (
                    f"Only {unique_count} distinct readable photo(s) remain after repeated frames are identified; "
                    "at least three overlapping viewpoints are required."
                ),
                "overrideable": False,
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
        photo_quality=photo_quality,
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
    quality = inspection.photo_quality if isinstance(inspection.photo_quality, Mapping) else {}
    safe_exclusions = [str(name) for name in quality.get("recommended_exclusions", [])]
    preflight_signature = str(quality.get("signature")) if quality.get("signature") else None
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
        photo_selection_policy="safe_auto",
        excluded_images=safe_exclusions,
        photo_preflight_signature=preflight_signature,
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
            "cmd": ["dronestrata", "fit-utm-controls", "GeoFinal", "EXIF-GPS", "--robust"],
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


BUILTIN_ENGINES: tuple[str, ...] = ("colmap", "micmac", "odm")

# Plugin engines registered through dronestrata.plugins.PluginRegistry. Empty in
# a plain installation, which keeps every dispatch below on its built-in path.
_PLUGIN_ENGINES: dict[str, Any] = {}


def register_plugin_engine(name: str, adapter: Any) -> str:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Plugin engine name must not be empty.")
    if key in BUILTIN_ENGINES:
        raise ValueError(f"Engine name {key!r} is reserved for a built-in engine.")
    for method in ("available", "restart_support", "run"):
        if not callable(getattr(adapter, method, None)):
            raise ValueError(f"Plugin engine {key!r} must provide a callable {method}().")
    _PLUGIN_ENGINES[key] = adapter
    return key


def plugin_engine(name: str) -> Any | None:
    return _PLUGIN_ENGINES.get(str(name).strip().lower())


def engine_names() -> list[str]:
    return [*BUILTIN_ENGINES, *sorted(_PLUGIN_ENGINES)]


def engine_working_space_multiplier(engine: str) -> int:
    key = str(engine).strip().lower()
    if key == "colmap":
        return 12
    if key == "odm":
        return 9
    adapter = _PLUGIN_ENGINES.get(key)
    if adapter is not None:
        try:
            return max(1, int(getattr(adapter, "working_space_multiplier", 7)))
        except (TypeError, ValueError):
            return 7
    return 7


def _plugin_command_plan(adapter: Any, engine: str, images: Sequence[str], config: MapBuildConfig) -> dict[str, Any]:
    plan = getattr(adapter, "command_plan", None)
    if callable(plan):
        result = dict(plan(images, config))
        result.setdefault("engine", engine)
        result.setdefault("commands", [])
        return result
    label = str(getattr(adapter, "label", engine))
    commands = [
        {"stage": "prepare_dataset", "label": "Stage an immutable photo manifest", "cmd": ["dronestrata", "stage-photos", f"<{engine}-run>"]},
        {"stage": "match_photos", "label": f"Run the {label} plugin engine", "cmd": [engine, "--photos", "<staged-photos>"]},
        {"stage": "inspect_outputs", "label": "Validate and atomically publish", "cmd": ["dronestrata", "product-contract", "RGBA+DSM+UTM+baseline"]},
    ]
    return {
        "engine": engine,
        "build_mode": "plugin_project",
        "requested_build_mode": config.build_mode,
        "engine_mode": "plugin",
        "image_count": len(images),
        "chunk_count": 1,
        "dense": {"enabled": True, "quality": config.dense_quality, "implementation": label},
        "georeferencing": {"mode": f"{label} engine georeferencing", "required_utm": config.require_utm},
        "matching": {"strategy": f"{label} automatic"},
        "recovery_matching": f"{label} internal reconstruction strategy",
        "resume_from_existing": False,
        "estimated_seconds": _estimated_total_seconds(len(images), config),
        "estimate_confidence": "rough; plugin engine runtime, hardware, and scene texture dominate",
        "commands": commands,
    }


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
        {
            "stage": "match_photos",
            "label": (
                "Match the bounded same-level and parent-child graph"
                if strategy == "hierarchy" else f"Match photos ({matcher})"
            ),
            "cmd": (
                ["colmap", "matches_importer", "--match_list_path", "<run>/QA/acquisition_pairs.txt", "--match_type", "pairs"]
                if strategy == "hierarchy" else
                ["colmap", "<runtime-selected-matcher>", "--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"]
            ),
        },
        {
            "stage": "solve_cameras",
            "label": (
                "Map overview scaffold, register children, triangulate, and bundle all measured levels"
                if strategy == "hierarchy" else "Solve camera positions"
            ),
            "cmd": (
                ["colmap", "mapper", "scaffold", "then", "image_registrator", "then", "point_triangulator", "then", "bundle_adjuster"]
                if strategy == "hierarchy" else
                ["colmap", "mapper", "--database_path", "<run>/db.db", "--output_path", "<run>/sparse"]
            ),
        },
        {"stage": "solve_cameras", "label": "Recover a weak registration when needed", "cmd": ["colmap", "<bounded-expanded-matcher>", "then", "mapper", "<only-if-initial-QA-fails>"]},
        {"stage": "georeference", "label": "Validate photo GPS and solve the 3D UTM frame", "cmd": ["dronestrata", "georeference", "--robust-similarity-3d", "--fail-on-inconsistent-controls"]},
        {"stage": "georeference", "label": "Anchor the sparse model in a precision-safe UTM frame", "cmd": ["colmap", "model_transformer", "--transform_path", "<run>/QA/working_transform.txt"]},
        {"stage": "build_surface", "label": "Prepare dense stereo", "cmd": ["colmap", "image_undistorter", "--max_image_size", str(max_size)]},
        {"stage": "build_surface", "label": "Reconstruct dense surface on CUDA", "cmd": ["colmap", "patch_match_stereo", "--PatchMatchStereo.geom_consistency", "1" if geometric else "0"]},
        {"stage": "build_surface", "label": "Fuse and clean the point cloud", "cmd": ["colmap", "stereo_fusion", "then", "pdal", "outlier-filter"]},
        {"stage": "build_orthomosaic", "label": "Build DSM and true orthomosaic without another image resample", "cmd": ["pdal", "DSM", "then", "orthorectify.py", "--blend", "wta-consensus", "--georef-manifest", "<run>/QA/georeference.json"]},
        {"stage": "inspect_outputs", "label": "Validate the GPS footprint and publish every UTM product together", "cmd": ["dronestrata", "product-contract", "coverage+sharpness+seams+misregistration+UTM+GPS-footprint"]},
    ]
    return {
        "engine": "colmap",
        "build_mode": "single_project",
        "requested_build_mode": config.build_mode,
        "engine_mode": "cuda",
        "image_count": len(images),
        "chunk_count": 1,
        "dense": {"enabled": True, "quality": quality, "max_image_size": max_size, "geometric_consistency": geometric},
        "georeferencing": {
            "mode": "robust 3D similarity from photo GPS to WGS84 / UTM",
            "working_frame": "UTM axes with a local numeric anchor",
            "publication_frame": "global UTM",
            "required_utm": config.require_utm,
        },
        "matching": {
            "strategy": strategy,
            "bounded_recovery": True,
            "acquisition_manifest_sha256": (
                ((config.acquisition_manifest or {}).get("integrity") or {}).get("sha256")
                if isinstance((config.acquisition_manifest or {}).get("integrity"), Mapping) else None
            ),
        },
        "recovery_matching": "expanded matching + new mapper attempt when registration/AOI QA fails",
        "resume_from_existing": False,
        "estimated_seconds": _estimated_total_seconds(len(images), config),
        "estimate_confidence": "rough; CUDA speed, image resolution, and scene texture dominate",
        "commands": commands,
    }


def _odm_command_plan(images: Sequence[str], config: MapBuildConfig) -> dict[str, Any]:
    commands = [
        {"stage": "prepare_dataset", "label": "Stage an immutable photo manifest", "cmd": ["dronestrata", "stage-photos", "<ODM-project>/images"]},
        {"stage": "match_photos", "label": "Run OpenDroneMap reconstruction", "cmd": ["odm", "--project-path", "<runs>", "<project>", "--orthophoto-resolution", "<auto-GSD>"]},
        {"stage": "georeference", "label": "Use ODM photo-GPS georeferencing", "cmd": ["odm", "georeferencing", "WGS84/UTM"]},
        {"stage": "build_surface", "label": "Build ODM DSM", "cmd": ["odm", "dem", "dsm.tif"]},
        {"stage": "build_orthomosaic", "label": "Build ODM orthomosaic", "cmd": ["odm", "orthophoto", "odm_orthophoto.tif"]},
        {"stage": "inspect_outputs", "label": "Measure shared raster QA", "cmd": ["dronestrata", "raster-qa", "coverage+sharpness+available-overlap-evidence"]},
        {"stage": "inspect_outputs", "label": "Validate and atomically publish", "cmd": ["dronestrata", "product-contract", "RGBA+DSM+UTM+baseline"]},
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
    plugin_adapter = _PLUGIN_ENGINES.get(engine)
    if plugin_adapter is not None:
        return _plugin_command_plan(plugin_adapter, engine, images, config)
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

PROGRESS_STAGE_ORDER = [
    "prepare_dataset",
    "match_photos",
    "calibrate_camera",
    "solve_cameras",
    "merge_alignment",
    "refine_alignment",
    "georeference",
    "build_surface",
    "build_orthomosaic",
    "inspect_outputs",
]

_PROGRESS_WEIGHTS: dict[str, dict[str, float]] = {
    # Dense stereo is intentionally dominant. It is normally the longest part of
    # reconstruction and must not begin at a misleading fixed 78% milestone.
    "colmap": {
        "prepare_dataset": 3,
        "match_photos": 12,
        "solve_cameras": 7,
        "refine_alignment": 4,
        "georeference": 5,
        "build_surface": 47,
        "build_orthomosaic": 18,
        "inspect_outputs": 4,
    },
    "colmap_post_dense_resume": {
        "prepare_dataset": 8,
        "build_surface": 7,
        "build_orthomosaic": 73,
        "inspect_outputs": 12,
    },
    "odm": {
        "prepare_dataset": 3,
        "match_photos": 18,
        "georeference": 6,
        "build_surface": 47,
        "build_orthomosaic": 21,
        "inspect_outputs": 5,
    },
    "micmac": {
        "prepare_dataset": 3,
        "match_photos": 17,
        "calibrate_camera": 5,
        "solve_cameras": 10,
        "merge_alignment": 5,
        "refine_alignment": 4,
        "georeference": 5,
        "build_surface": 42,
        "build_orthomosaic": 7,
        "inspect_outputs": 2,
    },
}


def _build_progress_plan(
    engine: str,
    estimated_total_seconds: int,
    *,
    config: MapBuildConfig | None = None,
    commands: Sequence[Mapping[str, Any]] = (),
    post_dense_resume: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    normalized_engine = str(engine or "micmac").lower()
    plan_id = "colmap_post_dense_resume" if normalized_engine == "colmap" and post_dense_resume else normalized_engine
    if plan_id not in _PROGRESS_WEIGHTS:
        plan_id = "micmac"
    weights = _PROGRESS_WEIGHTS[plan_id]
    command_stages = {
        _canonical_stage(item.get("stage"), "prepare_dataset", allow_status_inference=False)
        for item in commands
        if item.get("stage")
    }
    if plan_id in {"colmap", "colmap_post_dense_resume", "odm"}:
        included = list(weights)
    else:
        command_stages.update({"prepare_dataset", "inspect_outputs"})
        included = [stage for stage in PROGRESS_STAGE_ORDER if stage in command_stages]
        if config is not None and not config.generate_3d_surface:
            included = [stage for stage in included if stage not in {"build_surface", "build_orthomosaic"}]
    total_weight = sum(weights[stage] for stage in included) or 1.0
    total_budget = max(1, int(estimated_total_seconds))
    allocated = 0
    phases: list[dict[str, Any]] = []
    for index, stage in enumerate(included):
        normalized_weight = 100.0 * weights[stage] / total_weight
        if index == len(included) - 1:
            budget = max(1, total_budget - allocated)
        else:
            budget = max(1, int(round(total_budget * weights[stage] / total_weight)))
            allocated += budget
        phase: dict[str, Any] = {
            "stage": stage,
            "label": PROGRESS_LABELS[stage],
            "weight": round(normalized_weight, 4),
            "budget_seconds": budget,
        }
        if stage == "build_surface" and normalized_engine == "colmap" and not post_dense_resume:
            quality = str((config.dense_quality if config else "balanced") or "balanced").lower()
            phase["depth_maps_per_image"] = 1 if quality == "fast" else 2
        phases.append(phase)
    return plan_id, phases


def _initial_progress(
    engine: str,
    image_count: int,
    config: MapBuildConfig,
    *,
    commands: Sequence[Mapping[str, Any]] = (),
    post_dense_resume: bool = False,
    started_at: str | None = None,
) -> MapBuildProgress:
    estimated = (
        _estimated_post_dense_resume_seconds(image_count, config)
        if post_dense_resume
        else _estimated_total_seconds(image_count, config)
    )
    plan_id, phases = _build_progress_plan(
        engine,
        estimated,
        config=config,
        commands=commands,
        post_dense_resume=post_dense_resume,
    )
    eta_low = max(60, int(round(estimated * 0.65)))
    eta_high = max(eta_low, int(round(estimated * 1.75)))
    eta_label = _format_eta_range(eta_low, eta_high, "planning_model")
    first = phases[0] if phases else {"stage": "prepare_dataset", "label": PROGRESS_LABELS["prepare_dataset"]}
    return MapBuildProgress(
        current_stage=str(first["stage"]),
        current_label=str(first["label"]),
        stage_index=1 if phases else 0,
        stage_count=len(phases),
        stage_started_at=started_at,
        overall_stage=str(first["stage"]),
        overall_stage_index=1 if phases else 0,
        estimated_total_seconds=estimated,
        remaining_seconds=int(round((eta_low + eta_high) / 2)),
        estimate_label=eta_label,
        confidence="planning",
        eta_low_seconds=eta_low,
        eta_high_seconds=eta_high,
        eta_basis="planning_model",
        eta_range_label=eta_label,
        detail=f"{image_count} photos queued for processing.",
        counters={"image_count": image_count},
        plan_id=plan_id,
        phase_plan=phases,
    )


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
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _canonical_stage(
    value: Any,
    fallback: str = "prepare_dataset",
    *,
    allow_status_inference: bool = True,
) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return fallback if fallback in PROGRESS_RANGES and fallback not in {"failed", "stopped"} else "prepare_dataset"
    aliases = {
        "dense": "build_surface",
        "dense_cloud": "build_surface",
        "post_dense": "build_surface",
        "fusion": "build_surface",
        "surface": "build_surface",
        "feature_extraction": "match_photos",
        "matching": "match_photos",
        "triangulation": "solve_cameras",
        "prior_refinement": "solve_cameras",
        "orthorectify": "build_orthomosaic",
        "orthorectifying": "build_orthomosaic",
        "orthomosaic": "build_orthomosaic",
        "seamline_mosaic": "build_orthomosaic",
        "qa": "inspect_outputs",
        "validation": "inspect_outputs",
    }
    candidate = aliases.get(text, text)
    if candidate in PROGRESS_RANGES and candidate not in {"failed", "stopped"}:
        return candidate
    if not allow_status_inference:
        return fallback if fallback in PROGRESS_RANGES and fallback not in {"failed", "stopped"} else "prepare_dataset"
    inferred = _stage_from_status(str(value or ""))
    if inferred == "prepare_dataset" and not any(token in text for token in ("prepar", "copy", "dataset", "colmap")):
        return fallback if fallback in PROGRESS_RANGES and fallback not in {"failed", "stopped"} else "prepare_dataset"
    if inferred not in {"failed", "stopped"}:
        return inferred
    return fallback if fallback in PROGRESS_RANGES and fallback not in {"failed", "stopped"} else "prepare_dataset"


def _normalize_failure(
    value: Mapping[str, Any] | None,
    *,
    stage: str,
    message: str,
    category: str = "unexpected",
    code: str = "pipeline_failed",
) -> dict[str, Any]:
    raw = dict(value or {})
    canonical_stage = _canonical_stage(raw.get("stage"), stage, allow_status_inference=False)
    failure_message = str(raw.get("message") or raw.get("summary") or message or "The map build could not continue.")
    summary = str(raw.get("summary") or failure_message)
    evidence = raw.get("evidence")
    if not isinstance(evidence, Mapping):
        evidence = {"detail": evidence} if evidence is not None and evidence != "" else {}
    actions = raw.get("actions")
    if not isinstance(actions, list):
        actions = [actions] if isinstance(actions, (str, Mapping)) else []
    normalized = {
        **raw,
        "schema": PIPELINE_FAILURE_SCHEMA,
        "category": str(raw.get("category") or category).strip().lower(),
        "code": str(raw.get("code") or code).strip().lower(),
        "stage": canonical_stage,
        "summary": summary,
        "message": failure_message,
        "exit_code": raw.get("exit_code"),
        "retryable": bool(raw.get("retryable", True)),
        "overrideable": bool(raw.get("overrideable", False)),
        "evidence": dict(evidence),
        "actions": actions,
    }
    return normalized


def _failure_status(failure: Mapping[str, Any]) -> str:
    explicit = str(failure.get("status") or "").strip().lower()
    if explicit in {"action_required", "rejected", "failed"}:
        return explicit
    category = str(failure.get("category") or "").strip().lower()
    code = str(failure.get("code") or "").strip().lower()
    if category in {"resource", "resource_preflight", "capacity", "operator_action", "configuration"}:
        return "action_required"
    if any(token in code for token in ("memory_preflight", "disk_preflight", "resource_preflight", "capacity")):
        return "action_required"
    if category in {"qa", "quality", "quality_preflight", "quality_gate", "product_validation", "regression"}:
        return "rejected"
    return "failed"


def _failure_from_exception(exc: Exception, *, stage: str, engine: str) -> dict[str, Any]:
    payload: Mapping[str, Any] | None = None
    for attribute in ("failure", "payload"):
        candidate = getattr(exc, attribute, None)
        if isinstance(candidate, Mapping):
            payload = candidate
            break
    return _normalize_failure(
        payload,
        stage=stage,
        message=str(exc),
        category="engine",
        code=f"{engine}_build_failed",
    )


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


def _estimated_post_dense_resume_seconds(image_count: int, config: MapBuildConfig) -> int:
    """Estimate only checkpoint verification, rasterization, and product QA."""

    count = max(2, image_count)
    verify_checkpoint = max(2 * 60, count * 0.8)
    commit_checkpoint = max(60, count * 0.35)
    rasterize = max(8 * 60, count * 2.2)
    product_qa = max(3 * 60, count * 0.9)
    return int(verify_checkpoint + commit_checkpoint + rasterize + product_qa)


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


def _json_positive_int(path: Path, *keys: str) -> int:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(document, Mapping):
        return 0
    for key in keys:
        value = document.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return 0


def _colmap_registered_image_count(root: Path, image_count_hint: int = 0) -> int:
    binary = root / "dense" / "sparse" / "images.bin"
    try:
        with binary.open("rb") as stream:
            raw_count = stream.read(8)
        if len(raw_count) == 8:
            count = int(struct.unpack("<Q", raw_count)[0])
            maximum = image_count_hint if image_count_hint > 0 else 10_000_000
            if 0 < count <= maximum:
                return count
    except (OSError, struct.error):
        pass
    count = max(
        _json_positive_int(root / "QA" / "registration.json", "registered_images"),
        _json_positive_int(root / "QA" / "dense_fusion.json", "registered_image_count"),
    )
    maximum = image_count_hint if image_count_hint > 0 else 10_000_000
    return count if count <= maximum else 0


def _colmap_depth_product_counts(depth_dir: Path) -> dict[str, int]:
    """Count COLMAP depth evidence by view and algorithmic meaning."""

    photometric: set[str] = set()
    geometric: set[str] = set()
    product_count = 0
    if depth_dir.exists():
        try:
            paths = depth_dir.glob("*.bin")
            for path in paths:
                product_count += 1
                name = path.name
                if name.endswith(".photometric.bin"):
                    photometric.add(name.removesuffix(".photometric.bin"))
                elif name.endswith(".geometric.bin"):
                    geometric.add(name.removesuffix(".geometric.bin"))
        except OSError:
            pass
    return {
        "photometric_depth_views": len(photometric),
        "geometric_depth_views": len(geometric),
        "depth_views_ready": len(photometric & geometric),
        "depth_products": product_count,
    }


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
    colmap_images = root / "images"
    photo_root = colmap_images if colmap_images.is_dir() else root
    try:
        source_images = len(
            [
                path
                for path in photo_root.iterdir()
                if path.is_file() and path.suffix.lower() in (IMAGE_EXTS | RAW_IMAGE_EXTS)
            ]
        )
    except OSError:
        source_images = 0
    counters["source_images"] = source_images
    # Compatibility field used by the MicMac preparation progress model.
    counters["working_images"] = source_images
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
    depth_counts = _colmap_depth_product_counts(depth_dir)
    counters.update(depth_counts)
    # Compatibility field: one product is emitted per photometric/geometric
    # depth algorithm. UI copy must not describe this as a photo count.
    counters["depth_maps"] = depth_counts["depth_products"]
    registered_images = _colmap_registered_image_count(root, image_count_hint)
    if registered_images:
        counters["registered_images"] = registered_images
    with _COUNTERS_CACHE_LOCK:
        if len(_COUNTERS_CACHE) > 8:
            _COUNTERS_CACHE.clear()
        _COUNTERS_CACHE[cache_key] = (time.monotonic(), dict(counters))
    return counters


_ORTHO_WARPED_RE = re.compile(
    r"\[ortho\]\s+warped\s+(\d+)\s*/\s*(\d+)\s+images(?:\s*;\s*current=(.+))?",
    re.IGNORECASE,
)
_ORTHO_SEAM_EVIDENCE_RE = re.compile(
    r"\[ortho\]\s+seam evidence\s+(\d+)\s*/\s*(\d+)\s+windows(?:\s*;\s*rows=(\d+)-(\d+))?",
    re.IGNORECASE,
)
_ORTHO_SEAM_SELECTION_RE = re.compile(
    r"\[ortho\]\s+seam selection\s+(\d+)\s*/\s*(\d+)\s+windows(?:\s*;\s*rows=(\d+)-(\d+))?",
    re.IGNORECASE,
)
_ORTHO_WRITE_RE = re.compile(r"\[ortho\]\s+writing output\s+(\d+)\s*/\s*(\d+)\s+windows(?:\s*;\s*rows=(\d+)-(\d+))?", re.IGNORECASE)
_COLMAP_PROCESSED_FILE_RE = re.compile(r"Processed file\s*\[(\d+)\s*/\s*(\d+)\]", re.IGNORECASE)
_COLMAP_PROCESSING_IMAGE_RE = re.compile(r"Processing image\s*\[(\d+)\s*/\s*(\d+)\]", re.IGNORECASE)
_ORTHO_SUBPHASE_END_FRACTIONS = {
    "orthorectify_warped": 0.70,
    "orthorectify_seam_evidence": 0.82,
    "orthorectify_seam_selection": 0.95,
    "orthorectify_write": 0.99,
    "orthorectify_finalize": 1.0,
}
_ORTHO_SUBPHASE_RANK = {
    name: index for index, name in enumerate(_ORTHO_SUBPHASE_END_FRACTIONS, start=1)
}
_CHECKPOINT_SUBPHASE_BANDS = {
    "checkpoint_cache_hit": (0.00, 0.02),
    "checkpoint_verify": (0.02, 0.36),
    "checkpoint_materialize": (0.36, 0.70),
    "checkpoint_recommit": (0.70, 0.98),
    "checkpoint_ready": (0.98, 1.00),
}
_CHECKPOINT_SUBPHASE_RANK = {
    name: index for index, name in enumerate(_CHECKPOINT_SUBPHASE_BANDS, start=1)
}
_LEARNED_RECOVERY_SUBPHASE_BANDS = {
    "learned_feature_extraction": (0.00, 0.15),
    "learned_spatial_matching": (0.15, 0.65),
    "learned_sequential_matching": (0.65, 0.90),
}
_LEARNED_RECOVERY_SUBPHASE_RANK = {
    name: index for index, name in enumerate(_LEARNED_RECOVERY_SUBPHASE_BANDS, start=1)
}
_RESUME_SURFACE_SUBPHASE_RANK = {
    name: index
    for index, name in enumerate(
        (
            "resume_surface_filtering",
            "resume_surface_validation",
            "resume_surface_dsm",
            "resume_surface_diagnostics",
            "resume_surface_ready",
        ),
        start=1,
    )
}


def _progress_signal_is_stale(
    stage: str,
    signal: Mapping[str, Any] | None,
    previous: MapBuildProgress,
) -> bool:
    if signal is None or previous.current_stage != stage:
        return False
    ranks = {
        "prepare_dataset": _CHECKPOINT_SUBPHASE_RANK,
        "refine_alignment": _LEARNED_RECOVERY_SUBPHASE_RANK,
        "build_surface": _RESUME_SURFACE_SUBPHASE_RANK,
        "build_orthomosaic": _ORTHO_SUBPHASE_RANK,
    }.get(stage)
    if not ranks:
        return False
    previous_rank = ranks.get(previous.stage_subphase or "", 0)
    incoming_rank = ranks.get(str(signal.get("kind") or ""), 0)
    return previous_rank > incoming_rank


def _merge_progress_counters(previous: Mapping[str, int], observed: Mapping[str, int]) -> dict[str, int]:
    merged = {str(key): int(value) for key, value in previous.items() if isinstance(value, (int, float))}
    for key, value in observed.items():
        if isinstance(value, (int, float)):
            # Cleanup may move intermediate files. Cumulative durable evidence
            # must not move backward merely because a later scan sees less.
            merged[str(key)] = max(merged.get(str(key), 0), int(value))
    return merged


def _update_progress_signal(update: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not update:
        return None
    nested = update.get("progress")
    source = nested if isinstance(nested, Mapping) else update
    completed = source.get("completed_units")
    total = source.get("total_units")
    unit = source.get("unit")
    current_item = source.get("current_item")
    if isinstance(completed, (int, float)) and isinstance(total, (int, float)) and total > 0:
        return {
            "completed": max(0, completed),
            "total": total,
            "unit": str(unit or "units"),
            "kind": str(source.get("subphase") or "explicit"),
            **({"current_item": str(current_item)} if current_item else {}),
        }
    text = "\n".join(str(update.get(key) or "") for key in ("status", "log"))
    lowered = text.casefold()
    if "learned recovery" in lowered:
        learned_match: re.Match[str] | None = None
        learned_kind: str | None = None
        if "feature extraction" in lowered:
            learned_match = _COLMAP_PROCESSED_FILE_RE.search(text)
            learned_kind = "learned_feature_extraction"
        elif "spatial matching" in lowered:
            learned_match = _COLMAP_PROCESSING_IMAGE_RE.search(text)
            learned_kind = "learned_spatial_matching"
        elif "sequential matching" in lowered:
            learned_match = _COLMAP_PROCESSING_IMAGE_RE.search(text)
            learned_kind = "learned_sequential_matching"
        if learned_match is not None and learned_kind is not None:
            learned_completed = int(learned_match.group(1))
            learned_total = int(learned_match.group(2))
            return {
                "completed": learned_completed,
                "total": learned_total,
                "unit": "photos",
                "kind": learned_kind,
                "current_item": f"photo {learned_completed}/{learned_total}",
            }
    matches: list[tuple[int, re.Match[str], str]] = []
    for priority, pattern, kind in (
        (1, _ORTHO_WARPED_RE, "orthorectify_warped"),
        (2, _ORTHO_SEAM_EVIDENCE_RE, "orthorectify_seam_evidence"),
        (3, _ORTHO_SEAM_SELECTION_RE, "orthorectify_seam_selection"),
        (4, _ORTHO_WRITE_RE, "orthorectify_write"),
    ):
        found = list(pattern.finditer(text))
        if found:
            matches.append((priority, found[-1], kind))
    if not matches:
        return None
    _priority, match, kind = max(matches, key=lambda item: item[0])
    completed_value, total_value = int(match.group(1)), int(match.group(2))
    unit_value = (
        "photos" if kind == "orthorectify_warped"
        else "output windows" if kind == "orthorectify_write"
        else "seam windows"
    )
    parsed_item: str | None = None
    if kind == "orthorectify_warped" and match.lastindex and match.lastindex >= 3:
        parsed_item = match.group(3)
    elif kind in {"orthorectify_seam_evidence", "orthorectify_seam_selection", "orthorectify_write"} and match.lastindex and match.lastindex >= 4 and match.group(3):
        parsed_item = f"rows {match.group(3)}-{match.group(4)}"
    return {
        "completed": completed_value,
        "total": total_value,
        "unit": unit_value,
        "kind": kind,
        **({"current_item": parsed_item.strip()} if parsed_item else {}),
    }


def _stage_evidence(
    stage: str,
    counters: Mapping[str, int],
    image_count: int,
    phase: Mapping[str, Any],
    signal: Mapping[str, Any] | None,
    previous: MapBuildProgress,
    status: str,
) -> tuple[float, bool, int | float | None, int | float | None, str | None, str | None]:
    total_images = max(1, image_count or counters.get("image_count") or counters.get("working_images") or 1)

    def evidence(
        fraction: float,
        determinate: bool,
        completed: int | float | None,
        total: int | float | None,
        unit: str | None,
        subphase: str | None,
    ) -> tuple[float, bool, int | float | None, int | float | None, str | None, str | None]:
        if determinate and previous.current_stage == stage and previous.stage_determinate:
            fraction = max(fraction, previous.stage_percent / 100.0)
        return min(1.0, max(0.0, fraction)), determinate, completed, total, unit, subphase

    if signal is not None:
        completed = signal["completed"]
        total = signal["total"]
        unit = str(signal["unit"])
        kind = str(signal.get("kind") or "explicit")
        if _progress_signal_is_stale(stage, signal, previous):
            return evidence(
                previous.stage_percent / 100.0,
                True,
                previous.completed_units,
                previous.total_units,
                previous.unit,
                previous.stage_subphase,
            )
        if (
            previous.current_stage == stage
            and previous.stage_determinate
            and previous.stage_subphase == kind
            and previous.unit == unit
            and previous.total_units == total
            and previous.completed_units is not None
        ):
            completed = max(completed, previous.completed_units)
        raw_fraction = min(1.0, max(0.0, float(completed) / max(1.0, float(total))))
        if kind == "orthorectify_warped":
            fraction = 0.70 * raw_fraction
        elif kind == "orthorectify_seam_evidence":
            fraction = 0.70 + 0.12 * raw_fraction
        elif kind == "orthorectify_seam_selection":
            fraction = 0.82 + 0.13 * raw_fraction
        elif kind == "orthorectify_write":
            fraction = 0.95 + 0.04 * raw_fraction
        elif stage == "prepare_dataset" and kind in _CHECKPOINT_SUBPHASE_BANDS:
            band_start, band_end = _CHECKPOINT_SUBPHASE_BANDS[kind]
            fraction = band_start + (band_end - band_start) * raw_fraction
        elif stage == "refine_alignment" and kind in _LEARNED_RECOVERY_SUBPHASE_BANDS:
            band_start, band_end = _LEARNED_RECOVERY_SUBPHASE_BANDS[kind]
            fraction = band_start + (band_end - band_start) * raw_fraction
        else:
            fraction = raw_fraction
        return evidence(fraction, True, completed, total, unit, kind)
    if stage == "build_orthomosaic" and "orthophoto rasterized" in status.lower():
        return evidence(1.0, True, 1, 1, "orthomosaic", "orthorectify_finalize")
    if stage == "prepare_dataset":
        completed = counters.get("working_images", 0)
        if completed:
            return evidence(completed / total_images, True, completed, total_images, "photos", "copy_photos")
    elif stage == "match_photos":
        planned = counters.get("planned_pairs", 0)
        if planned:
            completed = max(counters.get("pair_attempts", 0), counters.get("matched_pairs", 0))
            return evidence(completed / planned, True, completed, planned, "photo pairs", "photo_pairs")
        featured = counters.get("feature_files", 0)
        if featured:
            return evidence(
                min(0.35, 0.35 * featured / total_images),
                True,
                featured,
                total_images,
                "feature files",
                "feature_files",
            )
    elif stage in {"calibrate_camera", "solve_cameras", "refine_alignment"}:
        completed = counters.get("oriented_images", 0)
        if completed:
            return evidence(
                completed / total_images,
                True,
                completed,
                total_images,
                "camera orientations",
                "camera_orientations",
            )
    elif stage == "georeference":
        completed = counters.get("geo_images", 0)
        if completed:
            return evidence(
                completed / total_images,
                True,
                completed,
                total_images,
                "georeferenced cameras",
                "georeferenced_cameras",
            )
    elif stage == "build_surface":
        completed = counters.get("depth_maps", 0)
        multiplier = int(phase.get("depth_maps_per_image") or 0)
        if completed and multiplier:
            registered_images = counters.get("registered_images", 0)
            dense_images = max(1, registered_images or total_images)
            total = dense_images * multiplier
            return evidence(completed / total, True, completed, total, "depth maps", "dense_depth_maps")
    if previous.current_stage == stage and previous.stage_determinate:
        # Most process output is diagnostic text between sparse counter lines.
        # Retain the last measured phase evidence until newer durable evidence arrives.
        return evidence(
            previous.stage_percent / 100.0,
            True,
            previous.completed_units,
            previous.total_units,
            previous.unit,
            previous.stage_subphase,
        )
    return 0.0, False, None, None, None, None


def _progress_for_state(
    state: MapBuildJobState,
    *,
    image_count: int = 0,
    estimated_total: int | None = None,
    update: Mapping[str, Any] | None = None,
    stable_rate: float | None = None,
    now_iso: str | None = None,
) -> MapBuildProgress:
    previous = state.progress
    nested_update = update.get("progress") if isinstance(update, Mapping) else None
    update_source = nested_update if isinstance(nested_update, Mapping) else (update or {})
    phases = [dict(item) for item in previous.phase_plan]
    if not phases:
        fallback_total = estimated_total or previous.estimated_total_seconds or 60 * 60
        plan_id, phases = _build_progress_plan(state.engine, fallback_total, commands=state.commands)
    else:
        plan_id = previous.plan_id
    stage_names = [str(item["stage"]) for item in phases]
    current_stage = _canonical_stage(state.stage, previous.current_stage or "prepare_dataset", allow_status_inference=False)
    if current_stage not in stage_names:
        legacy_stage = _stage_from_status(state.status)
        current_stage = legacy_stage if legacy_stage in stage_names else (previous.current_stage if previous.current_stage in stage_names else stage_names[0])
    stage_index = stage_names.index(current_stage) + 1
    phase = phases[stage_index - 1]
    counters = _merge_progress_counters(previous.counters, _run_counters(state.run_dir, image_count))
    signal = _update_progress_signal(update)
    stale_signal = _progress_signal_is_stale(current_stage, signal, previous)
    stage_fraction, determinate, completed, total_units, unit, stage_subphase = _stage_evidence(
        current_stage, counters, image_count, phase, signal, previous, state.status
    )
    now_iso = now_iso or utc_now()
    stage_started_at = previous.stage_started_at
    if current_stage != previous.current_stage or not stage_started_at:
        stage_started_at = now_iso
    elapsed = _elapsed_seconds(state.started_at, state.finished_at if not state.running else None)
    stage_elapsed = _elapsed_seconds(stage_started_at, state.finished_at if not state.running else None)
    stage_timings = {
        str(key): max(0, int(value))
        for key, value in previous.stage_timings_seconds.items()
        if isinstance(value, (int, float))
    }
    if current_stage != previous.current_stage and previous.current_stage not in {"", "ready"}:
        previous_elapsed = _elapsed_seconds(previous.stage_started_at, now_iso)
        stage_timings[previous.current_stage] = max(
            stage_timings.get(previous.current_stage, 0),
            previous_elapsed,
        )
    stage_timings[current_stage] = max(stage_timings.get(current_stage, 0), stage_elapsed)

    signal_item = signal.get("current_item") if isinstance(signal, Mapping) and not stale_signal else None
    explicit_item = update_source.get("current_item") if isinstance(update_source, Mapping) and not stale_signal else None
    generic_explicit_item = bool(
        explicit_item and str(explicit_item) == str(update_source.get("status") or "")
    )
    if signal_item or (explicit_item and not generic_explicit_item):
        current_item = str(signal_item or explicit_item)
    elif current_stage == previous.current_stage:
        current_item = previous.current_item
    else:
        current_item = None

    checkpoint = dict(previous.checkpoint)
    cache = dict(previous.cache)
    if isinstance(update_source, Mapping) and isinstance(update_source.get("checkpoint"), Mapping):
        checkpoint.update(dict(update_source["checkpoint"]))
    if isinstance(update_source, Mapping) and isinstance(update_source.get("cache"), Mapping):
        cache.update(dict(update_source["cache"]))

    prefix_weight = sum(float(item["weight"]) for item in phases[: stage_index - 1])
    candidate_percent = min(100.0, prefix_weight + float(phase["weight"]) * stage_fraction)
    completed_stages = [stage for stage in previous.completed_stages if stage in stage_names]
    previous_overall_index = max(0, min(len(phases), int(previous.overall_stage_index or 0)))
    overall_stage_index = max(previous_overall_index, stage_index)
    for completed_stage in stage_names[: max(0, overall_stage_index - 1)]:
        if completed_stage not in completed_stages:
            completed_stages.append(completed_stage)
    overall_stage = stage_names[overall_stage_index - 1] if overall_stage_index else "ready"
    percent = max(float(previous.percent or 0.0), candidate_percent)

    product_terminal = state.product_status in {"accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"}
    if product_terminal:
        percent = candidate_percent = 100.0
        stage_fraction = 1.0
        determinate = True
        completed = total_units = 1
        unit = "product contract"
        completed_stages = list(stage_names)
        overall_stage_index = len(stage_names)
        overall_stage = stage_names[-1]
        stage_timings[current_stage] = max(stage_timings.get(current_stage, 0), stage_elapsed)
    percent = round(max(0.0, min(100.0, percent)), 1)

    estimated_total = estimated_total or previous.estimated_total_seconds
    eta_low: int | None = None
    eta_high: int | None = None
    eta_basis = "unavailable"
    confidence = "unavailable"
    if product_terminal:
        eta_low = eta_high = 0
        eta_basis = "actual"
        confidence = "actual"
    elif state.running:
        # A recovery phase may intentionally revisit an earlier stage. Its own
        # remaining work is counted once, while future planning remains anchored
        # after the highest milestone already achieved.
        future_anchor = max(stage_index, overall_stage_index)
        later_budget = sum(int(item.get("budget_seconds") or 0) for item in phases[future_anchor:])
        current_budget = int(phase.get("budget_seconds") or 0)
        measured_tail_budget: float | None = 0.0
        if current_stage == "build_orthomosaic":
            subphase_end = _ORTHO_SUBPHASE_END_FRACTIONS.get(stage_subphase or "")
            measured_tail_budget = (
                current_budget * (1.0 - subphase_end)
                if subphase_end is not None
                else None
            )
        elif current_stage == "prepare_dataset" and stage_subphase in _CHECKPOINT_SUBPHASE_BANDS:
            _subphase_start, subphase_end = _CHECKPOINT_SUBPHASE_BANDS[stage_subphase]
            measured_tail_budget = current_budget * (1.0 - subphase_end)
        elif current_stage == "refine_alignment" and stage_subphase in _LEARNED_RECOVERY_SUBPHASE_BANDS:
            _subphase_start, subphase_end = _LEARNED_RECOVERY_SUBPHASE_BANDS[stage_subphase]
            measured_tail_budget = current_budget * (1.0 - subphase_end)
        if (
            stable_rate
            and determinate
            and completed is not None
            and total_units is not None
            and stable_rate > 0
            and measured_tail_budget is not None
        ):
            current_remaining = max(0.0, float(total_units) - float(completed)) / stable_rate
            planned_tail = measured_tail_budget + later_budget
            eta_low = max(0, int(round(current_remaining * 0.80 + planned_tail * 0.65)))
            eta_high = max(eta_low, int(round(current_remaining * 1.25 + planned_tail * 1.60)))
            eta_basis = "measured_stage_rate"
            confidence = "measured"
        elif estimated_total:
            current_remaining = current_budget * (1.0 - stage_fraction) if determinate else current_budget
            planning_remaining = max(0.0, current_remaining + later_budget)
            eta_low = max(60, int(round(planning_remaining * 0.65))) if planning_remaining else 0
            eta_high = max(eta_low, int(round(planning_remaining * 1.75)))
            eta_basis = "planning_model"
            confidence = "planning"
    eta_label = _format_eta_range(eta_low, eta_high, eta_basis)
    remaining = int(round((eta_low + eta_high) / 2)) if eta_low is not None and eta_high is not None else None
    detail = _progress_detail(current_stage, counters, completed, total_units, unit, determinate)
    if current_item:
        detail = f"{detail.rstrip('.')} - {current_item}."
    return MapBuildProgress(
        percent=percent,
        stage_percent=round(stage_fraction * 100, 1),
        candidate_percent=round(candidate_percent, 1),
        current_stage=current_stage,
        current_label=PROGRESS_LABELS.get(current_stage, current_stage.replace("_", " ").title()),
        stage_index=stage_index,
        stage_count=len(phases),
        stage_determinate=determinate,
        completed_units=completed,
        total_units=total_units,
        unit=unit,
        stage_subphase=stage_subphase,
        stage_started_at=stage_started_at,
        stage_elapsed_seconds=stage_elapsed,
        stage_timings_seconds=stage_timings,
        current_item=current_item,
        checkpoint=checkpoint,
        cache=cache,
        overall_determinate=determinate or product_terminal,
        completed_stages=completed_stages,
        overall_stage=overall_stage,
        overall_stage_index=overall_stage_index,
        elapsed_seconds=elapsed,
        estimated_total_seconds=estimated_total,
        remaining_seconds=remaining,
        estimate_label=eta_label,
        confidence=confidence,
        eta_low_seconds=eta_low,
        eta_high_seconds=eta_high,
        eta_basis=eta_basis,
        eta_range_label=eta_label,
        detail=detail,
        counters=counters,
        plan_id=plan_id,
        phase_plan=phases,
    )


def _format_duration(seconds: int) -> str:
    if seconds < 60:
        return "under 1 minute"
    minutes = max(1, int(round(seconds / 60)))
    if minutes < 90:
        return f"{minutes} minutes"
    return f"{minutes / 60:.1f} hours"


def _format_eta_range(low: int | None, high: int | None, basis: str) -> str:
    if low is None or high is None:
        return "ETA unavailable until this phase reports measurable work"
    if low == high == 0:
        return "Complete"
    prefix = "Measured range" if basis == "measured_stage_rate" else "Broad planning range"
    return f"{prefix}: {_format_duration(low)} to {_format_duration(high)} remaining"


def _format_eta(remaining: int | None, running: bool) -> str:
    """Compatibility formatter for callers outside the progress-v2 manager."""
    if not running:
        return "Not running"
    if remaining is None:
        return _format_eta_range(None, None, "unavailable")
    return f"Planning estimate: {_format_duration(remaining)} remaining"


def _progress_detail(
    stage: str,
    counters: Mapping[str, int],
    completed: int | float | None = None,
    total: int | float | None = None,
    unit: str | None = None,
    determinate: bool = False,
) -> str:
    if determinate and completed is not None and total is not None and unit:
        return f"{completed:g} of {total:g} {unit} complete."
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
        return f"{counters.get('dense_tiles', 0)} dense output tiles detected; this phase has not exposed a reliable total yet."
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
        self._throughput_key: tuple[Any, ...] | None = None
        self._throughput_samples: list[tuple[float, float]] = []

    def _reset_progress_observations(self) -> None:
        self._throughput_key = None
        self._throughput_samples = []

    def _stable_stage_rate(self, progress: MapBuildProgress) -> float | None:
        if (
            not progress.stage_determinate
            or progress.completed_units is None
            or progress.total_units is None
            or not progress.unit
        ):
            self._reset_progress_observations()
            return None
        key = (
            progress.current_stage,
            progress.stage_subphase,
            progress.unit,
            progress.total_units,
            progress.stage_started_at,
        )
        if key != self._throughput_key:
            self._throughput_key = key
            self._throughput_samples = []
        observed_at = time.monotonic()
        completed = float(progress.completed_units)
        if not self._throughput_samples or (
            observed_at > self._throughput_samples[-1][0]
            and completed != self._throughput_samples[-1][1]
        ):
            self._throughput_samples.append((observed_at, completed))
            self._throughput_samples = self._throughput_samples[-6:]
        if len(self._throughput_samples) < 3:
            return None
        duration = self._throughput_samples[-1][0] - self._throughput_samples[0][0]
        delta = self._throughput_samples[-1][1] - self._throughput_samples[0][1]
        if duration < 2.0 or delta <= 0:
            return None
        segment_rates = [
            (right_units - left_units) / (right_time - left_time)
            for (left_time, left_units), (right_time, right_units) in zip(
                self._throughput_samples,
                self._throughput_samples[1:],
            )
            if right_time > left_time and right_units > left_units
        ]
        if len(segment_rates) < 2 or min(segment_rates) <= 0:
            return None
        if max(segment_rates) / min(segment_rates) > 3.0:
            return None
        return delta / duration

    def _refresh_progress(self, update: Mapping[str, Any] | None = None) -> None:
        now_iso = utc_now()
        candidate = _progress_for_state(
            self.state,
            image_count=self.state.image_count,
            update=update,
            now_iso=now_iso,
        )
        stable_rate = self._stable_stage_rate(candidate)
        if stable_rate is not None:
            candidate = _progress_for_state(
                self.state,
                image_count=self.state.image_count,
                update=update,
                stable_rate=stable_rate,
                now_iso=now_iso,
            )
        self.state.progress = candidate

    def _mark_state_changed(self, *, engine_observed: bool = False) -> None:
        changed_at = utc_now()
        self.state.revision += 1
        self.state.updated_at = changed_at
        if engine_observed:
            self.state.observed_at = changed_at

    def start(
        self,
        images_dir: str,
        config: MapBuildConfig,
        *,
        defer_start: bool = False,
        resume_run_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if self.thread and (
                self.thread.is_alive()
                or (self.thread.ident is None and self.state.running)
            ):
                return {"ok": False, "error": "A map build is already running."}
            image_root = Path(images_dir).expanduser()
            if not image_root.is_dir():
                return {"ok": False, "error": f"Photo folder does not exist on the dronestrata server: {image_root}"}
            images = list_images(image_root)
            if len(images) < 3:
                return {
                    "ok": False,
                    "error": "Build Map needs a folder that directly contains at least three supported image files.",
                    "photo_folder": str(image_root),
                    "image_count": len(images),
                }
            try:
                from .photo_preflight import photo_set_signature, prepare_selected_photo_set

                if config.photo_selection_policy == "safe_auto":
                    input_selection = prepare_selected_photo_set(
                        image_root,
                        config.excluded_images,
                        expected_signature=config.photo_preflight_signature,
                    )
                else:
                    source_signature = photo_set_signature(image_root, images)
                    input_selection = {
                        "schema": "dronestrata.photo-selection/v1",
                        "policy": "keep_all",
                        "source": str(image_root.resolve(strict=False)),
                        "effective_path": str(image_root.resolve(strict=False)),
                        "source_signature": source_signature,
                        "input_count": len(images),
                        "included_count": len(images),
                        "excluded_count": 0,
                        "included_images": images,
                        "excluded_images": [],
                        "cache_hit": True,
                    }
            except (OSError, RuntimeError, ValueError) as exc:
                return {"ok": False, "error": str(exc), "code": "photo_selection_failed"}
            images_dir = str(input_selection["effective_path"])
            images = list_images(images_dir)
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
                return self._start_colmap(
                    images_dir,
                    config,
                    images,
                    input_selection,
                    defer_start=defer_start,
                    resume_run_dir=resume_run_dir,
                )
            if resume_run_dir is not None:
                return {"ok": False, "error": "Saved-surface resume is available only for verified COLMAP runs."}
            if engine == "odm":
                return self._start_odm(images_dir, config, images, input_selection, defer_start=defer_start)
            plugin_adapter = _PLUGIN_ENGINES.get(engine)
            if plugin_adapter is not None:
                return self._start_plugin(plugin_adapter, engine, images_dir, config, images, input_selection, defer_start=defer_start)
            try:
                if str(LEGACY_ORTHO_ROOT) not in sys.path:
                    sys.path.insert(0, str(LEGACY_ORTHO_ROOT))
                from pipeline import MicMacPipeline  # type: ignore
            except Exception as exc:
                return {"ok": False, "error": f"The headless map engine is not importable: {exc}"}
            plan = build_map_command_plan(images, config)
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
            self._reset_progress_observations()
            started_at = utc_now()
            self.state = MapBuildJobState(
                job_id=f"map-{uuid.uuid4().hex[:10]}",
                running=True,
                status="starting",
                stage="prepare_dataset",
                message="Preparing photo alignment.",
                started_at=started_at,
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
                progress=_initial_progress(
                    "micmac",
                    len(images),
                    config,
                    commands=plan["commands"],
                    started_at=started_at,
                ),
                revision=1,
                updated_at=started_at,
                observed_at=started_at,
                restart_support=restart_report,
                input_selection=input_selection,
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
        input_selection: dict[str, Any],
        *,
        defer_start: bool = False,
        resume_run_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        from . import colmap_engine

        if resume_run_dir is not None:
            resume_preflight = colmap_engine.colmap_resume_preflight(verify_runtime=False)
            if not resume_preflight.get("ok"):
                return dict(resume_preflight)
        else:
            if not colmap_engine.colmap_available():
                return {
                    "ok": False,
                    "error": (
                        "The GPU COLMAP engine was requested but COLMAP is not installed "
                        "(.dronestrata_tools/env_colmap missing). See the System check panel."
                    ),
                }
            recovery_preflight = colmap_engine.colmap_recovery_preflight(config.recovery_matching)
            if not recovery_preflight.get("ok"):
                return dict(recovery_preflight)
        self.pipeline = None
        self.stop_requested = False
        self.stop_event.clear()
        self._run_dir_confirmed = False
        self._fatal_hint = ""
        self._artifacts_cache = None
        self._last_state_write = 0.0
        self._last_state_marker = None
        self._reset_progress_observations()
        restart_report = colmap_engine.restart_support()
        if resume_run_dir is not None:
            source_support = colmap_engine.restart_support(resume_run_dir)
            restart_report = {
                **restart_report,
                "mode": "resume_in_progress",
                "reason": "The source checkpoint is being verified; this new run becomes resumable only after it commits its own checkpoint.",
                "source_checkpoint_id": source_support.get("checkpoint_id"),
            }
        plan = _colmap_command_plan(images, config)
        started_at = utc_now()
        self.state = MapBuildJobState(
            job_id=f"map-colmap-{uuid.uuid4().hex[:8]}",
            engine="colmap",
            running=True,
            status="starting",
            stage="prepare_dataset",
            message=(
                "Preparing to verify the saved dense surface."
                if resume_run_dir is not None
                else "Preparing GPU (COLMAP) reconstruction."
            ),
            started_at=started_at,
            run_dir=str(Path(config.output_root).expanduser()),
            image_count=len(images),
            commands=plan["commands"],
            events=[StructuredLogEvent(
                timestamp=utc_now(),
                level="info",
                stage="ready",
                message=(
                    f"Queued {len(images)} photos and one saved dense surface for verification."
                    if resume_run_dir is not None
                    else f"Queued {len(images)} photos for the GPU (COLMAP) engine."
                ),
            )],
            progress=_initial_progress(
                "colmap",
                len(images),
                config,
                commands=plan["commands"],
                post_dense_resume=resume_run_dir is not None,
                started_at=started_at,
            ),
            revision=1,
            updated_at=started_at,
            observed_at=started_at,
            restart_support=restart_report,
            input_selection=input_selection,
        )
        self._write_run_state()
        self.thread = threading.Thread(
            target=self._run_colmap,
            args=(images_dir, config, resume_run_dir),
            daemon=True,
        )
        if not defer_start:
            self.thread.start()
        return {"ok": True, "status": self.state.to_json()}

    def _run_colmap(
        self,
        images_dir: str,
        config: MapBuildConfig,
        resume_run_dir: str | Path | None = None,
    ) -> None:
        from . import colmap_engine

        try:
            ortho_res_m = resolve_colmap_ortho_resolution_m(config, inspect_photo_set(images_dir))
        except Exception:
            ortho_res_m = resolve_colmap_ortho_resolution_m(config)
        run_out = str(
            Path(config.output_root).expanduser()
            / f"colmap_{utc_now().replace(':', '').replace('-', '')}_{uuid.uuid4().hex[:8]}"
        )
        try:
            use_graph_bounds = (
                str(config.tiepoint_profile or "standard").lower() == "forest_low_texture"
                or bool(config.colmap_graph_bounds_explicit)
            )
            for update in colmap_engine.run_colmap(
                images_dir,
                run_out,
                ortho_resolution_m=ortho_res_m,
                dsm_fill_distance_m=config.dsm_fill_distance_m,
                dense_quality=str(config.dense_quality or "balanced"),
                stop_event=self.stop_event,
                qa_overrides=config.qa_overrides,
                min_registration_ratio=config.min_registration_ratio,
                min_aoi_extent_ratio=config.min_aoi_extent_ratio,
                require_utm=config.require_utm,
                matching_strategy=config.colmap_matching_strategy,
                tiepoint_profile=config.tiepoint_profile,
                recovery_matching=config.recovery_matching,
                sequential_overlap=config.seq_m if use_graph_bounds else None,
                spatial_max_distance_m=config.gps_radius_m if use_graph_bounds else None,
                spatial_max_num_neighbors=config.gps_max_degree if use_graph_bounds else None,
                acquisition_manifest=config.acquisition_manifest,
                resume_run_dir=resume_run_dir,
                **({"accuracy_plan_id": config.accuracy_plan_id} if config.accuracy_plan_id else {}),
            ):
                with self.lock:
                    if update.get("ortho_path") and update.get("run_dir"):
                        self.state.run_dir = str(update["run_dir"])
                        self._run_dir_confirmed = True
                    elif update.get("run_dir"):
                        self.state.run_dir = str(update["run_dir"])
                        self._run_dir_confirmed = True
                    self._apply_update(update)
        except colmap_engine.MemorySafetyStop as exc:
            with self.lock:
                stopped_at = utc_now()
                stopped_stage = self.state.stage
                if stopped_stage in {"ready", "failed", "stopped"}:
                    stopped_stage = _stage_from_status(exc.stage)
                self.state.running = False
                self.state.status = "memory_safety_stopped"
                self.state.stage = stopped_stage
                self.state.message = str(exc)
                self.state.finished_at = stopped_at
                self.state.memory_safety = exc.status_payload(
                    stage=stopped_stage,
                    stopped_at=stopped_at,
                )
                self.state.failure = _normalize_failure(
                    {
                        "status": "action_required",
                        "category": "resource",
                        "code": "memory_safety_stop",
                        "stage": stopped_stage,
                        "summary": "Build stopped safely before memory exhaustion",
                        "message": str(exc),
                        "retryable": True,
                        "overrideable": False,
                        "evidence": {
                            "reason_code": exc.reason_code,
                            "stage_label": exc.stage,
                            "diagnostic": exc.diagnostic or None,
                            "stopped_at": stopped_at,
                        },
                        "actions": [
                            {"code": "expert", "label": "Adjust settings"},
                            {"code": "retry", "label": "Retry build"},
                        ],
                    },
                    stage=stopped_stage,
                    message=str(exc),
                    category="resource",
                    code="memory_safety_stop",
                )
                self._refresh_progress()
                self._append_event("warning", stopped_stage, str(exc))
            return
        except Exception as exc:
            with self.lock:
                failed_stage = _canonical_stage(self.state.stage, "prepare_dataset")
                failure = self.state.failure or _failure_from_exception(exc, stage=failed_stage, engine="colmap")
                self.state.running = False
                self.state.failure = failure
                self.state.status = _failure_status(failure)
                self.state.stage = str(failure["stage"])
                self.state.message = str(failure["message"])
                self.state.finished_at = utc_now()
                self._refresh_progress()
                self._append_event("error", self.state.stage, self.state.message)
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
            elif self.state.failure:
                self.state.status = _failure_status(self.state.failure)
                self.state.stage = _canonical_stage(self.state.failure.get("stage"), self.state.stage)
                self.state.message = str(self.state.failure.get("message") or self.state.message)
            elif "fail" not in self.state.status.lower() and "stop" not in self.state.status.lower():
                failure = _normalize_failure(
                    None,
                    stage=_canonical_stage(self.state.stage, "prepare_dataset"),
                    message=self.state.message or "COLMAP ended without a validated map product.",
                    category="engine",
                    code="colmap_product_missing",
                )
                self.state.failure = failure
                self.state.status = "failed"
                self.state.stage = str(failure["stage"])
                self.state.message = str(failure["message"])
            self.state.finished_at = utc_now()
            if self._run_dir_confirmed and self.state.run_dir:
                self.state.artifacts = ArtifactRegistry.discover(self.state.run_dir)
            self._refresh_progress()
            self._append_event("info", self.state.stage, self.state.message)

    def _start_odm(
        self,
        images_dir: str,
        config: MapBuildConfig,
        images: list[str],
        input_selection: dict[str, Any],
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
        self._reset_progress_observations()
        plan = _odm_command_plan(images, config)
        started_at = utc_now()
        self.state = MapBuildJobState(
            job_id=f"map-odm-{uuid.uuid4().hex[:8]}",
            engine="odm",
            running=True,
            status="starting",
            stage="prepare_dataset",
            message="Preparing OpenDroneMap build.",
            started_at=started_at,
            run_dir=str(Path(config.output_root).expanduser()),
            image_count=len(images),
            commands=plan["commands"],
            events=[StructuredLogEvent(timestamp=utc_now(), level="info", stage="ready", message=f"Queued {len(images)} photos for the OpenDroneMap engine.")],
            progress=_initial_progress(
                "odm",
                len(images),
                config,
                commands=plan["commands"],
                started_at=started_at,
            ),
            revision=1,
            updated_at=started_at,
            observed_at=started_at,
            restart_support=odm_engine.restart_support(),
            input_selection=input_selection,
        )
        self._write_run_state()
        self.thread = threading.Thread(target=self._run_odm, args=(images_dir, config), daemon=True)
        if not defer_start:
            self.thread.start()
        return {"ok": True, "status": self.state.to_json()}

    def _start_plugin(
        self,
        adapter: Any,
        engine: str,
        images_dir: str,
        config: MapBuildConfig,
        images: list[str],
        input_selection: dict[str, Any],
        *,
        defer_start: bool = False,
    ) -> dict[str, Any]:
        label = str(getattr(adapter, "label", engine))
        try:
            available = bool(adapter.available())
        except Exception as exc:
            return {"ok": False, "error": f"The {label} plugin engine failed its availability check: {exc}"}
        if not available:
            return {
                "ok": False,
                "error": (
                    f"The {label} plugin engine was requested but reports that it is not usable on this host. "
                    "See the System check panel."
                ),
            }
        try:
            restart_report = dict(adapter.restart_support())
        except Exception:
            restart_report = {
                "supported": False,
                "mode": "retry_new_run",
                "reason": "Retry creates a fresh run and preserves prior evidence.",
            }
        self.pipeline = None
        self.stop_requested = False
        self.stop_event.clear()
        self._run_dir_confirmed = False
        self._fatal_hint = ""
        self._artifacts_cache = None
        self._last_state_write = 0.0
        self._last_state_marker = None
        self._reset_progress_observations()
        plan = _plugin_command_plan(adapter, engine, images, config)
        started_at = utc_now()
        self.state = MapBuildJobState(
            job_id=f"map-{engine[:12]}-{uuid.uuid4().hex[:8]}",
            engine=engine,
            running=True,
            status="starting",
            stage="prepare_dataset",
            message=f"Preparing {label} build.",
            started_at=started_at,
            run_dir=str(Path(config.output_root).expanduser()),
            image_count=len(images),
            commands=plan["commands"],
            events=[StructuredLogEvent(timestamp=utc_now(), level="info", stage="ready", message=f"Queued {len(images)} photos for the {label} engine.")],
            progress=_initial_progress(
                engine,
                len(images),
                config,
                commands=plan["commands"],
                started_at=started_at,
            ),
            revision=1,
            updated_at=started_at,
            observed_at=started_at,
            restart_support=restart_report,
            input_selection=input_selection,
        )
        self._write_run_state()
        self.thread = threading.Thread(target=self._run_plugin, args=(adapter, images_dir, config), daemon=True)
        if not defer_start:
            self.thread.start()
        return {"ok": True, "status": self.state.to_json()}

    def _run_plugin(self, adapter: Any, images_dir: str, config: MapBuildConfig) -> None:
        engine = str(self.state.engine or "plugin")
        label = str(getattr(adapter, "label", engine))
        try:
            for update in adapter.run(
                images_dir,
                config,
                stop_event=self.stop_event,
                run_id=self.state.job_id,
            ):
                with self.lock:
                    if update.get("ortho_path") and update.get("run_dir"):
                        self.state.run_dir = str(update["run_dir"])
                        self._run_dir_confirmed = True
                    self._apply_update(update)
        except Exception as exc:
            with self.lock:
                failed_stage = _canonical_stage(self.state.stage, "prepare_dataset")
                failure = self.state.failure or _failure_from_exception(exc, stage=failed_stage, engine=engine)
                self.state.running = False
                self.state.failure = failure
                self.state.status = _failure_status(failure)
                self.state.stage = str(failure["stage"])
                self.state.message = str(failure["message"])
                self.state.finished_at = utc_now()
                self._refresh_progress()
                self._append_event("error", self.state.stage, self.state.message)
            return
        with self.lock:
            self.state.running = False
            if self.state.product_status in {"accepted", "accepted_with_override"}:
                self.state.status = "complete"
                self.state.stage = "inspect_outputs"
                self.state.message = f"{label} product passed validation."
            elif self.state.product_status in {"rejected", "unreferenced", "invalid"}:
                self.state.status = self.state.product_status
                self.state.stage = "inspect_outputs"
                self.state.message = f"The {label} candidate was retained as QA evidence but was not published."
            elif self.state.failure:
                self.state.status = _failure_status(self.state.failure)
                self.state.stage = _canonical_stage(self.state.failure.get("stage"), self.state.stage)
                self.state.message = str(self.state.failure.get("message") or self.state.message)
            elif "fail" not in self.state.status.lower() and "stop" not in self.state.status.lower():
                failure = _normalize_failure(
                    None,
                    stage=_canonical_stage(self.state.stage, "prepare_dataset"),
                    message=self.state.message or f"{label} ended without a validated map product.",
                    category="engine",
                    code="plugin_product_missing",
                )
                self.state.failure = failure
                self.state.status = "failed"
                self.state.stage = str(failure["stage"])
                self.state.message = str(failure["message"])
            self.state.finished_at = utc_now()
            if self._run_dir_confirmed and self.state.run_dir:
                self.state.artifacts = ArtifactRegistry.discover(self.state.run_dir)
            self._refresh_progress()
            self._append_event("info", self.state.stage, self.state.message)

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
                failed_stage = _canonical_stage(self.state.stage, "prepare_dataset")
                failure = _normalize_failure(
                    None,
                    stage=failed_stage,
                    message=f"Map worker could not start: {exc}",
                    category="engine",
                    code="map_worker_start_failed",
                )
                self.state.running = False
                self.state.status = "failed"
                self.state.stage = failed_stage
                self.state.failure = failure
                self.state.message = str(failure["message"])
                self.state.finished_at = utc_now()
                self._append_event("error", failed_stage, self.state.message)
                return {"ok": False, "error": self.state.message, "status": self.state.to_json()}
            self._mark_state_changed()
            self._write_run_state()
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
                failed_stage = _canonical_stage(self.state.stage, "prepare_dataset")
                failure = self.state.failure or _failure_from_exception(exc, stage=failed_stage, engine="odm")
                self.state.running = False
                self.state.failure = failure
                self.state.status = _failure_status(failure)
                self.state.stage = str(failure["stage"])
                self.state.message = str(failure["message"])
                self.state.finished_at = utc_now()
                self._refresh_progress()
                self._append_event("error", self.state.stage, self.state.message)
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
            elif self.state.failure:
                self.state.status = _failure_status(self.state.failure)
                self.state.stage = _canonical_stage(self.state.failure.get("stage"), self.state.stage)
                self.state.message = str(self.state.failure.get("message") or self.state.message)
            elif "fail" not in self.state.status.lower() and "stop" not in self.state.status.lower():
                failure = _normalize_failure(
                    None,
                    stage=_canonical_stage(self.state.stage, "prepare_dataset"),
                    message=self.state.message or "OpenDroneMap ended without a validated map product.",
                    category="engine",
                    code="odm_product_missing",
                )
                self.state.failure = failure
                self.state.status = "failed"
                self.state.stage = str(failure["stage"])
                self.state.message = str(failure["message"])
            self.state.finished_at = utc_now()
            if self._run_dir_confirmed and self.state.run_dir:
                self.state.artifacts = ArtifactRegistry.discover(self.state.run_dir)
            self._refresh_progress()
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
                **({"accuracy_plan_id": config.accuracy_plan_id} if config.accuracy_plan_id else {}),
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
                failed_stage = _canonical_stage(self.state.stage, "prepare_dataset")
                failure = self.state.failure or _failure_from_exception(exc, stage=failed_stage, engine="micmac")
                self.state.running = False
                if self._fatal_hint and failure.get("code") == "micmac_build_failed":
                    failure["summary"] = self._fatal_hint
                    failure["message"] = self._fatal_hint
                self.state.failure = failure
                self.state.status = _failure_status(failure)
                self.state.stage = str(failure["stage"])
                self.state.message = str(failure["message"])
                self.state.finished_at = utc_now()
                self._refresh_progress()
                self._append_event("error", self.state.stage, self.state.message)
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
                    self.state.stage = _canonical_stage((self.state.failure or {}).get("stage"), "prepare_dataset")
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
                elif self.state.failure:
                    self.state.status = _failure_status(self.state.failure)
                    self.state.stage = _canonical_stage(self.state.failure.get("stage"), self.state.stage)
                    self.state.message = str(self.state.failure.get("message") or self.state.message)
                else:
                    failure = _normalize_failure(
                        None,
                        stage=_canonical_stage(self.state.stage, "prepare_dataset"),
                        message=(
                            "Map build ended without a validated orthomosaic and DSM contract. "
                            "Review the last engine event and retry from the preserved run evidence."
                        ),
                        category="engine",
                        code="micmac_product_missing",
                    )
                    self.state.failure = failure
                    self.state.status = "failed"
                    self.state.stage = str(failure["stage"])
                    self.state.message = str(failure["message"])
                self.state.finished_at = utc_now()
                if self._run_dir_confirmed and self.state.run_dir:
                    self.state.artifacts = registry
                self._refresh_progress()
                self._append_event("info", self.state.stage, self.state.message)

    def _apply_update(self, update: Mapping[str, Any]) -> None:
        if update.get("run_dir"):
            self.state.run_dir = str(update["run_dir"])
            self._run_dir_confirmed = True
        previous_stage = _canonical_stage(self.state.stage, "prepare_dataset")
        status = str(update.get("status") or self.state.status)
        self.state.status = status
        self.state.message = status.splitlines()[-1] if status else self.state.message
        self.state.running = bool(update.get("running", True))
        failure_value = update.get("failure")
        if isinstance(failure_value, Mapping):
            failure = _normalize_failure(
                failure_value,
                stage=previous_stage,
                message=self.state.message,
            )
            self.state.failure = failure
            self.state.status = _failure_status(failure)
            self.state.stage = str(failure["stage"])
            self.state.message = str(failure["message"])
            self.state.running = False
            self.state.finished_at = str(update.get("finished_at") or utc_now())
        else:
            explicit_stage = update.get("stage")
            if explicit_stage is not None and str(explicit_stage).strip():
                # Engine stage identifiers are authoritative. Free-form status
                # inference exists only for older emitters with no stage field.
                self.state.stage = _canonical_stage(
                    explicit_stage,
                    previous_stage,
                    allow_status_inference=False,
                )
            else:
                self.state.stage = _canonical_stage(status, previous_stage, allow_status_inference=True)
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
            failed_stage = _canonical_stage(self.state.stage, previous_stage)
            failure = self.state.failure or _normalize_failure(
                None,
                stage=failed_stage,
                message=self._fatal_hint or failure_lines[-1],
                category="engine",
                code=f"{self.state.engine}_pipeline_failed",
            )
            self.state.failure = failure
            self.state.status = _failure_status(failure)
            self.state.stage = str(failure["stage"])
            self.state.message = str(failure["message"])
            self.state.running = False
        elif self.state.failure:
            # Raw command tails are retained as events, but the concise structured
            # explanation remains the primary operator message.
            self.state.message = str(self.state.failure.get("message") or self.state.message)
        self.state.events = self.state.events[-160:]
        self._refresh_progress(update)
        self._mark_state_changed(engine_observed=True)
        self._write_run_state()

    def _append_event(self, level: str, stage: str, message: str) -> None:
        self.state.events.append(StructuredLogEvent(timestamp=utc_now(), level=level, stage=stage, message=message))
        self.state.events = self.state.events[-160:]
        self._mark_state_changed()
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
            (self.state.memory_safety or {}).get("reason_code"),
            (self.state.failure or {}).get("code"),
            self.state.finished_at,
        )
        now = time.monotonic()
        if marker == self._last_state_marker and now - self._last_state_write < 2.0:
            return
        root = Path(self.state.run_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        target = root / "dronestrata_map_run.json"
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
            self._refresh_progress()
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
                if str((self.state.failure or {}).get("category") or "") in {"qa", "quality", "quality_preflight", "quality_gate", "product_validation", "regression"}:
                    self.state.failure = None
                self.state.artifacts = ArtifactRegistry.discover(self.state.run_dir or "")
            self._refresh_progress()
            self._mark_state_changed()
            self._write_run_state()
            return {"ok": True, "status": self.state.to_json()}

    def snapshot(self) -> dict[str, Any]:
        if not self.lock.acquire(timeout=0.5):
            data = self.state.to_json()
            data["status_warning"] = "Map worker is busy applying an update; showing the latest cached state."
            return data
        try:
            data = self.state.to_json()
            if self._run_dir_confirmed and self.state.run_dir:
                data["artifacts"] = self._discover_artifacts(self.state.run_dir).to_json()
            return data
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
    raw_payload = dict(payload)
    suggested = suggest_map_build(inspection) if inspection else MapBuildConfig()
    data = {**suggested.to_json(), **{k: v for k, v in raw_payload.items() if v is not None}}
    if "colmap_graph_bounds_explicit" not in raw_payload:
        data["colmap_graph_bounds_explicit"] = any(
            key in raw_payload for key in ("seq_m", "gps_radius_m", "gps_max_degree")
        )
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
        "ortho_resolution_m",
        "dsm_fill_distance_m",
    ]:
        if data.get(key) in {"", 0, "0"}:
            data[key] = None if key in {"gps_sigma", "tapioca_ratio", "malt_zpas", "malt_resol_ortho", "tawny_corthr", "tawny_nb_per_image", "tawny_sat_thresh", "ortho_resolution_m", "dsm_fill_distance_m"} else data.get(key)
        if data.get(key) not in {None, ""}:
            data[key] = _coerce_number(key, data[key], float)
    for key in [
        "use_gpu",
        "generate_3d_surface",
        "cleanup",
        "resume_from_existing",
        "require_utm",
        "colmap_graph_bounds_explicit",
    ]:
        if key in data:
            data[key] = _coerce_bool(key, data[key])
    if not isinstance(data.get("qa_overrides"), Mapping):
        data["qa_overrides"] = {}
    else:
        data["qa_overrides"] = {str(key): value for key, value in data["qa_overrides"].items()}
    selection_policy = str(data.get("photo_selection_policy") or "safe_auto").lower()
    if selection_policy not in {"safe_auto", "keep_all"}:
        raise ValueError(f"Unknown photo selection policy: {selection_policy!r}.")
    data["photo_selection_policy"] = selection_policy
    excluded_images = data.get("excluded_images", [])
    if excluded_images is None:
        excluded_images = []
    if isinstance(excluded_images, (str, bytes)) or not isinstance(excluded_images, Sequence):
        raise ValueError("Setting 'excluded_images' must be a list of direct photo filenames.")
    normalized_exclusions: list[str] = []
    for value in excluded_images:
        name = str(value).strip()
        if not name or Path(name).name != name or "\\" in name:
            raise ValueError("Setting 'excluded_images' may contain only direct photo filenames.")
        if name not in normalized_exclusions:
            normalized_exclusions.append(name)
    data["excluded_images"] = normalized_exclusions
    signature = str(data.get("photo_preflight_signature") or "").strip().lower()
    if signature and (len(signature) != 64 or any(char not in "0123456789abcdef" for char in signature)):
        raise ValueError("Setting 'photo_preflight_signature' must be a SHA-256 signature.")
    data["photo_preflight_signature"] = signature or None
    for key in ("min_registration_ratio", "min_aoi_extent_ratio"):
        if not 0 <= float(data[key]) <= 1:
            raise ValueError(f"Setting '{key}' must be between 0 and 1.")
    if data.get("ortho_resolution_m") is not None and not 0.01 <= float(data["ortho_resolution_m"]) <= 5.0:
        raise ValueError("Setting 'ortho_resolution_m' must be between 0.01 and 5 metres per pixel.")
    if data.get("dsm_fill_distance_m") is not None and not 0.1 <= float(data["dsm_fill_distance_m"]) <= 50.0:
        raise ValueError("Setting 'dsm_fill_distance_m' must be between 0.1 and 50 metres.")
    engine = str(data.get("engine") or "micmac").lower()
    if engine not in {"micmac", "colmap", "odm"} and engine not in _PLUGIN_ENGINES:
        raise ValueError(f"Unknown map engine: {engine!r}.")
    data["engine"] = engine
    if data.get("accuracy_plan_id"):
        from . import delivery_accuracy
        if engine not in {"colmap", "micmac"}:
            raise ValueError("Delivered-map assessment requires COLMAP or MicMac")
        if data.get("gcp_def") or data.get("gcp_meas"):
            raise ValueError("Assessed builds use the roles in the frozen survey")
        if engine == "colmap" and data.get("georef_mode") == "gcp":
            raise ValueError("COLMAP uses camera georeferencing. Use MicMac for a control-only fit.")
        delivery_accuracy.admitted(data["accuracy_plan_id"])
    acquisition_manifest = data.get("acquisition_manifest")
    if acquisition_manifest is not None:
        if not isinstance(acquisition_manifest, Mapping):
            raise ValueError("Setting 'acquisition_manifest' must be a JSON object.")
        from .acquisition import validate_acquisition_manifest

        acquisition_validation = validate_acquisition_manifest(acquisition_manifest)
        if not acquisition_validation["ok"]:
            raise ValueError(
                "Acquisition manifest validation failed: "
                + "; ".join(acquisition_validation["errors"])
            )
        data["acquisition_manifest"] = dict(acquisition_manifest)
        if str(data.get("colmap_matching_strategy") or "auto").lower() == "auto":
            data["colmap_matching_strategy"] = "hierarchy"
    matching = str(data.get("colmap_matching_strategy") or "auto").lower()
    if matching not in {"auto", "spatial", "sequential", "exhaustive", "hierarchy"}:
        raise ValueError(f"Unknown COLMAP matching strategy: {matching!r}.")
    if matching == "hierarchy" and acquisition_manifest is None:
        raise ValueError("COLMAP hierarchy matching requires a validated acquisition_manifest.")
    if matching == "hierarchy" and engine != "colmap":
        raise ValueError("The scaffold-first acquisition route is currently implemented only for COLMAP.")
    if matching == "hierarchy":
        if normalized_exclusions:
            raise ValueError("Hierarchy reconstruction cannot exclude images after the acquisition manifest was bound.")
        data["photo_selection_policy"] = "keep_all"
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
