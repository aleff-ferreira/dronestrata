# SPDX-License-Identifier: AGPL-3.0-or-later
"""Site-exit sufficiency gate: verify a capture before the crew leaves.

Laptop-profile check combining the evidence already computable in the field:
per-photo quality (blur/exposure), EXIF track gaps, and an optional quick
reduced-resolution sparse reconstruction whose per-image registration and
tie-observation counts expose weak-matching areas (the canopy failure class)
minutes after landing instead of hours later at the desk.  The verdict is
advisory and conservative: it flags risk, it never certifies accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence


SITE_EXIT_SCHEMA = "dronestrata.site-exit/v1"
REPORT_NAME = ".dronestrata_site_exit.json"
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_LOW_OBSERVATION_FRACTION = 0.25
_MAX_UNREGISTERED_FRACTION = 0.05


def parse_quick_model_images(images_txt: str) -> dict[str, int]:
    """Per-image count of 2D points with a triangulated 3D track."""

    observations: dict[str, int] = {}
    lines = [
        line for line in images_txt.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    for header, points in zip(lines[0::2], lines[1::2]):
        fields = header.split()
        if len(fields) < 10:
            continue
        name = fields[9]
        values = points.split()
        tracked = sum(1 for index in range(2, len(values), 3) if values[index] != "-1")
        observations[name] = tracked
    return observations


def select_risk_photos(
    *,
    photo_names: Sequence[str],
    observations: Mapping[str, int],
    severe_blur: Sequence[str] = (),
    low_observation_fraction: float = _LOW_OBSERVATION_FRACTION,
) -> dict[str, list[str]]:
    """Classify per-photo reconstruction risk from the quick sparse model."""

    tracked = [observations[name] for name in photo_names if name in observations]
    median = sorted(tracked)[len(tracked) // 2] if tracked else 0
    threshold = max(30.0, median * low_observation_fraction)
    unregistered = [name for name in photo_names if name not in observations]
    weak = [
        name for name in photo_names
        if name in observations and observations[name] < threshold
    ]
    return {
        "unregistered": unregistered,
        "weakly_tied": weak,
        "severe_blur": [name for name in severe_blur if name in set(photo_names)],
        "median_observations": [median],
    }


def derive_verdict(
    *,
    photo_count: int,
    unreadable: int,
    capture_gap_count: int,
    risk: Mapping[str, Sequence[str]],
    quick_sparse_ran: bool,
    model_count: int = 1,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    if quick_sparse_ran and model_count > 1:
        findings.append({
            "code": "fragmented_quick_model",
            "severity": "review",
            "count": model_count,
            "message": (
                f"The quick sparse reconstruction split into {model_count} disconnected "
                "models; overlap between flight sections may be insufficient"
            ),
        })
    if unreadable:
        findings.append({
            "code": "unreadable_photos",
            "severity": "insufficient",
            "count": unreadable,
            "message": f"{unreadable} photos cannot be read from the card",
        })
    if capture_gap_count:
        findings.append({
            "code": "capture_track_gaps",
            "severity": "insufficient",
            "count": capture_gap_count,
            "message": f"{capture_gap_count} coverage gaps in the flight track",
        })
    blur = list(risk.get("severe_blur") or [])
    if blur:
        findings.append({
            "code": "severe_blur",
            "severity": "review",
            "count": len(blur),
            "message": f"{len(blur)} photos are severely blurred",
            "photos": blur[:20],
        })
    if quick_sparse_ran:
        unregistered = list(risk.get("unregistered") or [])
        if photo_count and len(unregistered) / photo_count > _MAX_UNREGISTERED_FRACTION:
            findings.append({
                "code": "registration_risk",
                "severity": "insufficient",
                "count": len(unregistered),
                "message": f"{len(unregistered)} photos failed to register in the quick sparse model",
                "photos": unregistered[:20],
            })
        elif unregistered:
            findings.append({
                "code": "registration_risk",
                "severity": "review",
                "count": len(unregistered),
                "message": f"{len(unregistered)} photos failed to register in the quick sparse model",
                "photos": unregistered[:20],
            })
        weak = list(risk.get("weakly_tied") or [])
        if weak:
            findings.append({
                "code": "weak_tie_geometry",
                "severity": "review",
                "count": len(weak),
                "message": (
                    f"{len(weak)} photos have unusually few triangulated ties; dense "
                    "reconstruction over their footprint is at risk (repetitive texture, "
                    "motion, or low overlap)"
                ),
                "photos": weak[:20],
            })
    else:
        findings.append({
            "code": "quick_sparse_unavailable",
            "severity": "review",
            "count": 0,
            "message": "Quick sparse reconstruction did not run; geometry risk is unassessed",
        })
    severities = {finding["severity"] for finding in findings}
    status = (
        "insufficient" if "insufficient" in severities
        else "review" if "review" in severities
        else "sufficient"
    )
    return {"status": status, "findings": findings}


def _quick_sparse(
    photos_dir: Path,
    *,
    max_image_size: int,
    matcher: str = "sequential",
    timeout_s: int = 1800,
) -> dict[str, Any]:
    from .colmap_engine import COLMAP_ENV, MICROMAMBA

    colmap = COLMAP_ENV / "bin" / "colmap"
    if not colmap.exists() or not MICROMAMBA.exists():
        return {"ran": False, "reason": "colmap_env_unavailable"}

    def run(arguments: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(MICROMAMBA), "run", "-p", str(COLMAP_ENV), str(colmap), *arguments],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="dronestrata-site-exit-") as scratch:
        workspace = Path(scratch)
        database = workspace / "db.db"
        sparse = workspace / "sparse"
        sparse.mkdir()
        for use_gpu in ("1", "0"):
            extract = run([
                "feature_extractor",
                "--database_path", str(database),
                "--image_path", str(photos_dir),
                # Mirror the production extraction model (colmap_engine
                # _EXTRACTION_CAMERA_MODEL) so the field self-check predicts
                # the build's actual sparse behaviour.
                "--ImageReader.camera_model", "RADIAL",
                "--ImageReader.single_camera", "1",
                "--FeatureExtraction.max_image_size", str(max_image_size),
                "--FeatureExtraction.use_gpu", use_gpu,
            ])
            if extract.returncode == 0:
                if matcher == "exhaustive":
                    match_command = ["exhaustive_matcher"]
                else:
                    # GPS-prior spatial matching mirrors the production pipeline
                    # and survives repetitive-texture scenes where sequential
                    # chaining collapses.
                    match_command = [
                        "spatial_matcher",
                        "--SpatialMatching.ignore_z", "1",
                        "--SpatialMatching.max_distance", "220",
                        "--SpatialMatching.max_num_neighbors", "36",
                    ]
                match = run([
                    *match_command,
                    "--database_path", str(database),
                    "--FeatureMatching.use_gpu", use_gpu,
                ])
                if match.returncode == 0:
                    break
            database.unlink(missing_ok=True)
        else:
            return {"ran": False, "reason": "feature_matching_failed"}
        mapper = run([
            "mapper",
            "--database_path", str(database),
            "--image_path", str(photos_dir),
            "--output_path", str(sparse),
            "--Mapper.init_min_num_inliers", "15",
            "--Mapper.abs_pose_min_num_inliers", "10",
            "--Mapper.min_num_matches", "10",
        ])
        model_dirs = sorted(item for item in sparse.iterdir() if item.is_dir())
        if mapper.returncode != 0 or not model_dirs:
            return {"ran": False, "reason": "mapper_failed"}
        observations: dict[str, int] = {}
        model_sizes: list[int] = []
        for index, model_dir in enumerate(model_dirs):
            text_dir = workspace / f"txt{index}"
            text_dir.mkdir()
            convert = run([
                "model_converter",
                "--input_path", str(model_dir),
                "--output_path", str(text_dir),
                "--output_type", "TXT",
            ])
            if convert.returncode != 0:
                continue
            model = parse_quick_model_images(
                (text_dir / "images.txt").read_text(encoding="utf-8")
            )
            model_sizes.append(len(model))
            for name, tracked in model.items():
                observations[name] = max(observations.get(name, 0), tracked)
        if not observations:
            return {"ran": False, "reason": "model_export_failed"}
    return {
        "ran": True,
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "max_image_size": max_image_size,
        "matcher": matcher,
        "model_count": len(model_sizes),
        "largest_model_images": max(model_sizes) if model_sizes else 0,
        "observations": observations,
    }


def run_site_exit_check(
    photos_dir: str | Path,
    *,
    quick_sparse: bool = True,
    max_image_size: int = 1600,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    from .capture_success import analyze_capture_points, extract_photo_points
    from .photo_preflight import assess_photo_set

    photos_dir = Path(photos_dir).expanduser().resolve(strict=True)
    names = sorted(
        item.name for item in photos_dir.iterdir()
        if item.is_file() and item.suffix.casefold() in _IMAGE_EXTS
    )
    if not names:
        raise ValueError(f"No photos found in {photos_dir}")
    started = time.monotonic()

    preflight = assess_photo_set(photos_dir, names)
    image_records = preflight.get("images") or []
    severe_blur = [
        str(record.get("name"))
        for record in image_records
        if isinstance(record, Mapping) and "severe_blur" in (record.get("issues") or [])
    ]
    unreadable = sum(
        1 for record in image_records
        if isinstance(record, Mapping) and record.get("readable") is False
    )

    points = extract_photo_points(photos_dir, quality_sample=0)
    capture = analyze_capture_points(points, photos_dir=str(photos_dir))
    gaps = (capture.get("path") or {}).get("gaps") or []

    sparse_result = (
        _quick_sparse(photos_dir, max_image_size=max_image_size)
        if quick_sparse else {"ran": False, "reason": "disabled"}
    )
    if sparse_result.get("ran"):
        registered = len(sparse_result.get("observations") or {})
        if registered < 0.5 * len(names):
            # Weak-texture scenes defeat reduced sequential matching long before
            # they defeat the full pipeline; escalate to exhaustive matching
            # before accusing the capture itself.
            escalated = _quick_sparse(
                photos_dir, max_image_size=max_image_size, matcher="exhaustive"
            )
            if escalated.get("ran") and len(escalated.get("observations") or {}) > registered:
                escalated["escalated_from"] = "spatial"
                sparse_result = escalated
    elif quick_sparse and sparse_result.get("reason") in {"mapper_failed", "model_export_failed"}:
        escalated = _quick_sparse(
            photos_dir, max_image_size=max_image_size, matcher="exhaustive"
        )
        if escalated.get("ran"):
            escalated["escalated_from"] = "spatial"
            sparse_result = escalated
    risk = select_risk_photos(
        photo_names=names,
        observations=sparse_result.get("observations") or {},
        severe_blur=severe_blur,
    ) if sparse_result.get("ran") else {"severe_blur": severe_blur}

    verdict = derive_verdict(
        photo_count=len(names),
        unreadable=unreadable,
        capture_gap_count=len(gaps) if isinstance(gaps, list) else 0,
        risk=risk,
        quick_sparse_ran=bool(sparse_result.get("ran")),
        model_count=int(sparse_result.get("model_count") or 1),
    )
    report = {
        "schema": SITE_EXIT_SCHEMA,
        "photos_dir": str(photos_dir),
        "photo_count": len(names),
        "status": verdict["status"],
        "findings": verdict["findings"],
        "capture": {
            "verdict": capture.get("verdict"),
            "retake_candidate_count": len(capture.get("retake_candidates") or []),
            "median_spacing_m": (capture.get("path") or {}).get("median_spacing_m"),
        },
        "quick_sparse": {k: v for k, v in sparse_result.items() if k != "observations"},
        "risk_photos": {k: v for k, v in risk.items() if k != "median_observations"},
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "limitations": [
            "Advisory field check; it flags risk and never certifies accuracy.",
            "Quick sparse runs at reduced resolution; weak ties are a risk signal, not a rejection.",
            "Absolute accuracy requires ground control regardless of this verdict.",
        ],
    }
    destination = Path(output_path) if output_path else photos_dir / REPORT_NAME
    staging = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos_dir", type=Path)
    parser.add_argument("--no-quick-sparse", action="store_true")
    parser.add_argument("--max-image-size", type=int, default=1600)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = run_site_exit_check(
        args.photos_dir,
        quick_sparse=not args.no_quick_sparse,
        max_image_size=args.max_image_size,
        output_path=args.output,
    )
    print(json.dumps({
        "status": report["status"],
        "findings": [
            {k: finding[k] for k in ("code", "severity", "count", "message")}
            for finding in report["findings"]
        ],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2, sort_keys=True))
    return 0 if report["status"] == "sufficient" else 2 if report["status"] == "insufficient" else 1


if __name__ == "__main__":
    raise SystemExit(main())
