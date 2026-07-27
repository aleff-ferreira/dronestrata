# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only common-grid comparison for baseline and candidate orthomosaics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, MutableMapping

import numpy as np

from .displacement_integrity import fixed_domain_displacement_metrics
from .raster_integrity import METRIC_DEFINITION_VERSION, fragmentation_metrics


SCHEMA = "dronestrata.baseline-common-domain-audit/v2"


def _configure_managed_gdal_data(
    environment: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Expose the bundled GDAL/PROJ registries before importing ``osgeo``.

    Conda-style tool environments do not reliably export these paths when their
    Python interpreter is invoked directly (notably under WSL).  Existing
    operator overrides remain authoritative.
    """

    target = os.environ if environment is None else environment
    candidates = (
        Path(sys.prefix),
        Path(sys.executable).resolve().parent.parent,
        Path(__file__).resolve().parents[1] / ".dronestrata_tools" / "env_colmap",
    )
    configured: dict[str, str] = {}
    for root in candidates:
        proj_data = root / "share" / "proj"
        gdal_data = root / "share" / "gdal"
        if not (proj_data / "proj.db").is_file():
            continue
        values = {
            "PROJ_DATA": str(proj_data),
            "PROJ_LIB": str(proj_data),
        }
        if gdal_data.is_dir():
            values["GDAL_DATA"] = str(gdal_data)
        for name, value in values.items():
            target.setdefault(name, value)
            configured[name] = target[name]
        break
    return configured


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def common_domain_metrics(
    baseline_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    baseline_valid: np.ndarray,
    candidate_valid: np.ndarray,
    expected_domain: np.ndarray,
    *,
    pixel_size_m: float,
) -> dict[str, Any]:
    """Compare coverage, continuity, color, and displacement on one fixed domain."""

    baseline = np.asarray(baseline_rgb)
    candidate = np.asarray(candidate_rgb)
    baseline_mask = np.asarray(baseline_valid, dtype=bool)
    candidate_mask = np.asarray(candidate_valid, dtype=bool)
    expected = np.asarray(expected_domain, dtype=bool) & baseline_mask
    if baseline.ndim != 3 or baseline.shape[2] != 3 or candidate.shape != baseline.shape:
        raise ValueError("Baseline and candidate RGB arrays must share one HxWx3 grid")
    if any(mask.shape != baseline.shape[:2] for mask in (baseline_mask, candidate_mask, expected)):
        raise ValueError("Common-domain masks must match the RGB grid")
    expected_count = int(expected.sum())
    if expected_count == 0:
        raise ValueError("The baseline and expected comparison domain do not overlap")
    candidate_in_domain = candidate_mask & expected
    common = candidate_mask & baseline_mask & expected
    color_difference = np.abs(candidate.astype(np.int16) - baseline.astype(np.int16)).mean(axis=2)
    common_color = color_difference[common]
    continuity = fragmentation_metrics(candidate_in_domain, expected, pixel_size_m=pixel_size_m)
    displacement = fixed_domain_displacement_metrics(
        candidate,
        baseline,
        common,
        baseline_mask,
        expected,
        pixel_size_m=pixel_size_m,
    )
    return {
        "expected_pixel_count": expected_count,
        "baseline_valid_pixel_count": int((baseline_mask & expected).sum()),
        "candidate_valid_pixel_count": int(candidate_in_domain.sum()),
        "common_valid_pixel_count": int(common.sum()),
        "candidate_valid_fraction_within_common_expected_domain": float(candidate_in_domain.sum() / expected_count),
        "candidate_missing_pixel_count": int((expected & ~candidate_mask).sum()),
        "candidate_missing_fraction": float((expected & ~candidate_mask).sum() / expected_count),
        "candidate_continuity": continuity,
        "candidate_vs_baseline_color_difference": {
            "sample_count": int(common_color.size),
            "mean_absolute_rgb_difference_mean": float(common_color.mean()) if common_color.size else None,
            "median_absolute_rgb_difference_mean": float(np.percentile(common_color, 50)) if common_color.size else None,
            "p90_absolute_rgb_difference_mean": float(np.percentile(common_color, 90)) if common_color.size else None,
        },
        "candidate_vs_baseline_fixed_domain_displacement": displacement,
    }


def _rgba(dataset: Any, gdal: Any) -> tuple[np.ndarray, np.ndarray]:
    alpha_index = next(
        (
            index
            for index in range(1, dataset.RasterCount + 1)
            if dataset.GetRasterBand(index).GetColorInterpretation() == gdal.GCI_AlphaBand
        ),
        4 if dataset.RasterCount >= 4 else None,
    )
    if alpha_index is None or dataset.RasterCount < 3:
        raise ValueError("Common-domain comparison requires an RGB orthomosaic with an alpha band")
    rgb = np.stack(
        [dataset.GetRasterBand(index).ReadAsArray() for index in range(1, 4)],
        axis=2,
    ).astype(np.uint8, copy=False)
    alpha = dataset.GetRasterBand(alpha_index).ReadAsArray()
    return rgb, np.asarray(alpha) > 0


def audit_common_domain(
    baseline_path: Path,
    candidate_path: Path,
    output_path: Path,
    *,
    expected_domain_path: Path | None = None,
) -> Path:
    """Warp a baseline to the candidate grid and persist a content-bound audit."""

    _configure_managed_gdal_data()
    from osgeo import gdal

    gdal.UseExceptions()
    baseline_path = baseline_path.expanduser().resolve(strict=True)
    candidate_path = candidate_path.expanduser().resolve(strict=True)
    candidate_ds = gdal.Open(str(candidate_path), gdal.GA_ReadOnly)
    if candidate_ds is None:
        raise ValueError(f"Cannot open candidate raster: {candidate_path}")
    transform = tuple(float(value) for value in candidate_ds.GetGeoTransform())
    if transform[2] != 0.0 or transform[4] != 0.0 or transform[1] <= 0 or transform[5] >= 0:
        raise ValueError("Candidate raster must use a north-up metric affine transform")
    width, height = candidate_ds.RasterXSize, candidate_ds.RasterYSize
    xmin = transform[0]
    ymax = transform[3]
    xmax = xmin + width * transform[1]
    ymin = ymax + height * transform[5]
    projection = candidate_ds.GetProjection()
    if not projection:
        raise ValueError("Candidate raster has no CRS")
    baseline_ds = gdal.Warp(
        "",
        str(baseline_path),
        options=gdal.WarpOptions(
            format="MEM",
            outputBounds=(xmin, ymin, xmax, ymax),
            width=width,
            height=height,
            dstSRS=projection,
            resampleAlg="near",
            srcAlpha=True,
            dstAlpha=True,
            warpOptions=["INIT_DEST=0"],
        ),
    )
    if baseline_ds is None:
        raise ValueError("GDAL could not warp the baseline onto the candidate grid")
    candidate_rgb, candidate_valid = _rgba(candidate_ds, gdal)
    baseline_rgb, baseline_valid = _rgba(baseline_ds, gdal)
    if expected_domain_path is None:
        expected = baseline_valid.copy()
    else:
        expected_ds = gdal.Open(str(expected_domain_path.expanduser().resolve(strict=True)), gdal.GA_ReadOnly)
        if expected_ds is None or (expected_ds.RasterYSize, expected_ds.RasterXSize) != candidate_valid.shape:
            raise ValueError("Expected-domain raster does not match the candidate grid")
        if not np.allclose(expected_ds.GetGeoTransform(), transform, atol=1e-9, rtol=0.0):
            raise ValueError("Expected-domain affine transform does not match the candidate grid")
        expected = expected_ds.GetRasterBand(1).ReadAsArray() > 0
        expected_ds = None
    metrics = common_domain_metrics(
        baseline_rgb,
        candidate_rgb,
        baseline_valid,
        candidate_valid,
        expected,
        pixel_size_m=abs(transform[1]),
    )
    document = {
        "schema": SCHEMA,
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "baseline": {"path": str(baseline_path), "sha256": _sha256(baseline_path)},
        "candidate": {"path": str(candidate_path), "sha256": _sha256(candidate_path)},
        "expected_domain": str(expected_domain_path.resolve()) if expected_domain_path else "warped_baseline_alpha",
        "grid": {
            "width": width,
            "height": height,
            "pixel_size_m": abs(transform[1]),
            "geo_transform": list(transform),
            "extent": [xmin, ymin, xmax, ymax],
            "projection_wkt": projection,
        },
        **metrics,
    }
    output_path = output_path.expanduser().resolve(strict=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, output_path)
    finally:
        staging.unlink(missing_ok=True)
    candidate_ds = None
    baseline_ds = None
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--expected-domain", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(audit_common_domain(args.baseline, args.candidate, args.output, expected_domain_path=args.expected_domain))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
