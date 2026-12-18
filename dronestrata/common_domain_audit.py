# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only common-grid comparison for baseline and candidate orthomosaics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any, MutableMapping

import numpy as np

from .displacement_integrity import fixed_domain_displacement_metrics
from .raster_integrity import METRIC_DEFINITION_VERSION, fragmentation_metrics


SCHEMA = "dronestrata.baseline-common-domain-audit/v3"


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


def _rgba_bands(dataset: Any, gdal: Any) -> list[int]:
    bands = range(1, dataset.RasterCount + 1)
    by_color = {dataset.GetRasterBand(i).GetColorInterpretation(): i for i in bands}
    alpha = by_color.get(gdal.GCI_AlphaBand, 4 if dataset.RasterCount >= 4 else None)
    if alpha is None or dataset.RasterCount < 4:
        raise ValueError("Common-domain comparison requires an RGB orthomosaic with an alpha band")
    colors = (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)
    rgb = [by_color[c] for c in colors] if all(c in by_color for c in colors) else [i for i in bands if i != alpha][:3]
    return [*rgb, alpha]


def _rgba(dataset: Any) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.stack(
        [dataset.GetRasterBand(index).ReadAsArray() for index in range(1, 4)],
        axis=2,
    ).astype(np.uint8, copy=False)
    alpha = dataset.GetRasterBand(4).ReadAsArray()
    return rgb, np.asarray(alpha) > 0


def audit_common_domain(
    baseline_path: Path,
    candidate_path: Path,
    output_path: Path,
    *,
    expected_domain_path: Path | None = None,
) -> Path:
    """Score both products on the supplied domain grid, or the baseline's grid."""

    _configure_managed_gdal_data()
    from osgeo import gdal

    gdal.UseExceptions()
    baseline_path = baseline_path.expanduser().resolve(strict=True)
    candidate_path = candidate_path.expanduser().resolve(strict=True)
    baseline_ds = gdal.Open(str(baseline_path), gdal.GA_ReadOnly)
    candidate_ds = gdal.Open(str(candidate_path), gdal.GA_ReadOnly)
    for dataset in (baseline_ds, candidate_ds):
        if dataset.GetSpatialRef() is None or dataset.GetGeoTransform(can_return_null=True) is None:
            raise ValueError("Both orthomosaics require a CRS and an affine transform")

    domain_ds = None
    if expected_domain_path is not None:
        expected_domain_path = expected_domain_path.expanduser().resolve(strict=True)
        domain_ds = gdal.Open(str(expected_domain_path), gdal.GA_ReadOnly)
    grid = domain_ds if domain_ds is not None else baseline_ds
    reference = grid.GetSpatialRef()
    if reference is None or not reference.IsProjected() or not math.isclose(reference.GetLinearUnits(), 1.0):
        raise ValueError("The evaluation grid requires a projected CRS in metres")
    transform = grid.GetGeoTransform(can_return_null=True)
    if (transform is None or not all(math.isfinite(v) for v in transform)
            or transform[2] != 0 or transform[4] != 0 or transform[1] <= 0
            or not math.isclose(transform[1], -transform[5], rel_tol=1e-8)):
        raise ValueError("The evaluation grid requires north-up, square metric pixels")
    width, height = grid.RasterXSize, grid.RasterYSize
    xmin, ymax = transform[0], transform[3]
    xmax, ymin = xmin + width * transform[1], ymax + height * transform[5]
    projection = grid.GetProjection()
    options = gdal.WarpOptions(
        format="VRT", outputBounds=(xmin, ymin, xmax, ymax), width=width, height=height,
        dstSRS=projection, resampleAlg="near", srcAlpha=True, dstAlpha=True,
        warpOptions=["INIT_DEST=0"],
    )

    def on_grid(dataset: Any) -> tuple[np.ndarray, np.ndarray]:
        bands = _rgba_bands(dataset, gdal)
        if any(dataset.GetRasterBand(i).DataType != gdal.GDT_Byte for i in bands):
            raise ValueError("Common-domain color and alpha metrics require byte-valued RGBA")
        if bands != [1, 2, 3, 4] or dataset.RasterCount != 4:
            dataset = gdal.Translate("", dataset, format="VRT", bandList=bands)
        if (dataset.RasterXSize == width and dataset.RasterYSize == height
                and tuple(dataset.GetGeoTransform()) == tuple(transform)
                and dataset.GetSpatialRef().IsSame(reference)):
            return _rgba(dataset)
        return _rgba(gdal.Warp("", dataset, options=options))

    baseline_rgb, baseline_valid = on_grid(baseline_ds)
    candidate_rgb, candidate_valid = on_grid(candidate_ds)
    if domain_ds is None:
        expected = baseline_valid
    else:
        band = domain_ds.GetRasterBand(1)
        expected = (band.ReadAsArray() > 0) & (band.GetMaskBand().ReadAsArray() > 0)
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
        "expected_domain": str(expected_domain_path) if expected_domain_path else "baseline_alpha",
        "expected_domain_sha256": _sha256(expected_domain_path) if expected_domain_path else None,
        "requested_area": {
            "pixel_count": int(expected.sum()),
            "baseline_valid_pixels": int((expected & baseline_valid).sum()),
            "candidate_valid_pixels": int((expected & candidate_valid).sum()),
        },
        "grid": {
            "source": "expected_domain" if expected_domain_path else "baseline",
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
