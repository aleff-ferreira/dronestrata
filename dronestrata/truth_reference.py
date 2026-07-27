# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only validation of run products against independent survey truth.

Internal QA measures self-consistency: coverage, sharpness, seam agreement,
and inter-view displacement say nothing about low-frequency block deformation
or the absolute frame.  This module compares a run's published DSM with an
independently captured reference surface (for example a survey-grade LiDAR
DSM/DTM) and decomposes the disagreement into interpretable components:

- horizontal shift (integer-cell search minimising robust spread),
- vertical datum offset (median at best alignment),
- block tilt (robust plane fit),
- radial doming (ring profile plus robust quadratic coefficient),
- residual spread after removing those systematics,
- completeness against the reference footprint, and
- stratification by the run's own DSM support classes.

The metric functions are pure numpy so they stay testable in the application
environment; raster and point-cloud IO happens lazily under the managed tool
environment where GDAL and PDAL live (see ``common_domain_audit`` for the
pattern).  The validator never mutates run artifacts and its report binds the
exact inputs by content hash.  A reference captured at a different epoch
measures the sum of pipeline error and real-world change; record that caveat
with ``--note`` so the report carries it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .common_domain_audit import _configure_managed_gdal_data
from .paths import MANAGED_TOOLS_ROOT

SCHEMA = "dronestrata.truth-validation/v1"

# Deterministic estimator constants.  Changing any of these is a metric
# definition change and must bump SCHEMA.
_IRLS_PASSES = 3
_MIN_OVERLAP_CELLS = 2000
_MIN_STRATUM_CELLS = 50
_BARE_GROUND_MAX_HEIGHT_M = 0.5
_POINT_CLOUD_SUFFIXES = {".las", ".laz"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _robust_spread_m(values: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _abs_percentiles(values: np.ndarray) -> dict[str, float]:
    magnitude = np.abs(values - np.median(values))
    return {
        "mad_m": _robust_spread_m(values),
        "p50_abs_m": float(np.percentile(magnitude, 50)),
        "p68_abs_m": float(np.percentile(magnitude, 68)),
        "p90_abs_m": float(np.percentile(magnitude, 90)),
        "p95_abs_m": float(np.percentile(magnitude, 95)),
    }


def _shifted_overlap(
    candidate: np.ndarray,
    reference: np.ndarray,
    dx: int,
    dy: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Overlapping views when candidate content is displaced (+dx, +dy) cells.

    Content truly at world position ``p`` that the candidate draws at
    ``p + (dx, dy)`` cells (``dx`` positive eastward, ``dy`` positive toward
    higher row indices, i.e. south in a north-up grid) satisfies
    ``candidate[r, c] == reference[r - dy, c - dx]``.  The returned views pair
    those aligned samples; the origin is the candidate-window corner ``(y0,
    x0)`` so masks defined on the candidate grid slice as ``mask[y0:y1,
    x0:x1]``.
    """

    height, width = candidate.shape
    x0, x1 = max(0, dx), min(width, width + dx)
    y0, y1 = max(0, dy), min(height, height + dy)
    if x1 <= x0 or y1 <= y0:
        empty = np.empty((0, 0))
        return empty, empty, (y0, x0)
    return candidate[y0:y1, x0:x1], reference[y0 - dy:y1 - dy, x0 - dx:x1 - dx], (y0, x0)


def _shift_alignment_score(difference: np.ndarray, cell_size_m: float) -> float | None:
    """Robust spread of a plane-detrended, subsampled difference window.

    Raw-difference spread goes flat under strong tilt (the tilt field moves
    with the content and dwarfs the scene relief), so each tested shift is
    scored after removing a least-squares plane from a deterministic subsample.
    """

    rows, cols = np.nonzero(np.isfinite(difference))
    if rows.size < _MIN_OVERLAP_CELLS:
        return None
    stride = max(1, int(np.sqrt(rows.size / 20000.0)))
    rows = rows[::stride]
    cols = cols[::stride]
    values = difference[rows, cols]
    east = cols * cell_size_m
    north = -rows * cell_size_m
    design = np.column_stack([east - east.mean(), north - north.mean(), np.ones_like(east)])
    plane, *_ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ plane
    return float(np.median(np.abs(residual - np.median(residual))))


def _robust_lstsq(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Deterministic IRLS least squares with a Huber-style weight."""

    weights = np.ones_like(values)
    coefficients = np.zeros(design.shape[1])
    for _ in range(_IRLS_PASSES):
        weighted = design * weights[:, None]
        coefficients, *_ = np.linalg.lstsq(weighted, values * weights, rcond=None)
        residuals = values - design @ coefficients
        scale = 1.4826 * np.median(np.abs(residuals))
        if scale <= 0:
            break
        weights = np.minimum(1.0, 2.0 * scale / np.maximum(np.abs(residuals), 1e-12))
    return coefficients


def dsm_truth_metrics(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    cell_size_m: float,
    support_classes: Mapping[str, np.ndarray] | None = None,
    max_shift_cells: int = 12,
    ring_width_m: float = 40.0,
) -> dict[str, Any]:
    """Decompose candidate-vs-reference DSM disagreement into components.

    Both arrays share one grid; invalid cells are NaN.  Raises ``ValueError``
    when the overlap is too small for a defensible decomposition.
    """

    candidate = np.asarray(candidate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if candidate.shape != reference.shape or candidate.ndim != 2:
        raise ValueError("Candidate and reference DSM arrays must share one 2D grid")
    if cell_size_m <= 0:
        raise ValueError("cell_size_m must be positive")

    reference_valid = int(np.isfinite(reference).sum())
    if reference_valid == 0:
        raise ValueError("Reference DSM has no valid cells on the shared grid")

    best: tuple[float, int, int] | None = None
    for dy in range(-max_shift_cells, max_shift_cells + 1):
        for dx in range(-max_shift_cells, max_shift_cells + 1):
            shifted, truth, _ = _shifted_overlap(candidate, reference, dx, dy)
            if shifted.size == 0:
                continue
            score = _shift_alignment_score(shifted - truth, cell_size_m)
            if score is not None and (best is None or score < best[0]):
                best = (score, dx, dy)
    if best is None:
        raise ValueError(
            "Candidate and reference DSMs share fewer than "
            f"{_MIN_OVERLAP_CELLS} comparable cells at every tested shift"
        )
    _, shift_dx, shift_dy = best

    shifted, truth, (row0, col0) = _shifted_overlap(candidate, reference, shift_dx, shift_dy)
    difference = shifted - truth
    overlap = np.isfinite(difference)
    overlap_count = int(overlap.sum())
    datum_offset = float(np.median(difference[overlap]))
    residual = difference - datum_offset

    rows, cols = np.nonzero(overlap)
    east_m = (cols + col0) * cell_size_m
    north_m = -(rows + row0) * cell_size_m  # row index grows southward
    east_m -= east_m.mean()
    north_m -= north_m.mean()
    values = residual[overlap]

    plane = _robust_lstsq(np.column_stack([east_m, north_m, np.ones_like(east_m)]), values)
    tilt_east = float(plane[0])
    tilt_north = float(plane[1])
    after_plane = values - (plane[0] * east_m + plane[1] * north_m + plane[2])

    radius = np.hypot(east_m, north_m)
    dome = _robust_lstsq(np.column_stack([radius**2, np.ones_like(radius)]), after_plane)
    dome_coefficient = float(dome[0])
    after_dome = after_plane - (dome[0] * radius**2 + dome[1])
    p95_radius = float(np.percentile(radius, 95))

    ring_profile = []
    edge = 0.0
    max_radius = float(radius.max()) if radius.size else 0.0
    while edge < max_radius:
        inside = (radius >= edge) & (radius < edge + ring_width_m)
        count = int(inside.sum())
        ring_profile.append({
            "r_min_m": float(edge),
            "r_max_m": float(edge + ring_width_m),
            "cell_count": count,
            "median_residual_m": float(np.median(after_plane[inside])) if count else None,
        })
        edge += ring_width_m

    metrics: dict[str, Any] = {
        "overlap_cell_count": overlap_count,
        "reference_valid_cell_count": reference_valid,
        "completeness_fraction_of_reference": float(overlap_count / reference_valid),
        "horizontal_shift": {
            "search_radius_cells": int(max_shift_cells),
            "east_m": float(shift_dx * cell_size_m),
            "north_m": float(-shift_dy * cell_size_m),
            "cells": [int(shift_dx), int(shift_dy)],
        },
        "vertical_datum_offset_m": datum_offset,
        "tilt": {
            "dz_de_m_per_m": tilt_east,
            "dz_dn_m_per_m": tilt_north,
            "magnitude_m_per_m": float(np.hypot(tilt_east, tilt_north)),
        },
        "dome": {
            "coefficient_m_per_m2": dome_coefficient,
            "p95_radius_m": p95_radius,
            "magnitude_at_p95_radius_m": float(dome_coefficient * p95_radius**2),
            "ring_width_m": float(ring_width_m),
            "ring_profile": ring_profile,
        },
        "residual_after_datum": _abs_percentiles(values),
        "residual_after_datum_tilt_dome": _abs_percentiles(after_dome),
    }

    if support_classes:
        strata: dict[str, Any] = {}
        full_residual = np.full(difference.shape, np.nan)
        full_residual[overlap] = after_dome
        for name in sorted(support_classes):
            mask = np.asarray(support_classes[name], dtype=bool)
            if mask.shape != candidate.shape:
                raise ValueError(f"Support mask {name!r} does not match the DSM grid")
            window = mask[row0:row0 + difference.shape[0], col0:col0 + difference.shape[1]]
            stratum = _finite(full_residual[window])
            if stratum.size < _MIN_STRATUM_CELLS:
                strata[name] = {"cell_count": int(stratum.size), "insufficient": True}
                continue
            strata[name] = {
                "cell_count": int(stratum.size),
                "median_residual_m": float(np.median(stratum)),
                "mad_m": _robust_spread_m(stratum),
                "p90_abs_m": float(np.percentile(np.abs(stratum - np.median(stratum)), 90)),
            }
        metrics["support_stratified"] = strata

    return metrics


def bare_ground_metrics(
    candidate: np.ndarray,
    reference_surface: np.ndarray,
    reference_ground: np.ndarray,
    *,
    max_vegetation_height_m: float = _BARE_GROUND_MAX_HEIGHT_M,
) -> dict[str, Any]:
    """Datum measurement restricted to reference-bare, temporally stable cells."""

    candidate = np.asarray(candidate, dtype=np.float64)
    surface = np.asarray(reference_surface, dtype=np.float64)
    ground = np.asarray(reference_ground, dtype=np.float64)
    if not (candidate.shape == surface.shape == ground.shape):
        raise ValueError("Bare-ground comparison requires one shared grid")
    bare = (
        np.isfinite(candidate)
        & np.isfinite(surface)
        & np.isfinite(ground)
        & ((surface - ground) < max_vegetation_height_m)
    )
    count = int(bare.sum())
    result: dict[str, Any] = {
        "max_vegetation_height_m": float(max_vegetation_height_m),
        "cell_count": count,
    }
    if count < _MIN_STRATUM_CELLS:
        result["insufficient"] = True
        return result
    difference = (candidate - ground)[bare]
    result["median_offset_m"] = float(np.median(difference))
    result["mad_m"] = _robust_spread_m(difference)
    return result


# --------------------------------------------------------------------------
# IO under the managed tool environment (lazy GDAL, subprocess PDAL).


def _pdal_executable() -> Path:
    sibling = Path(sys.executable).resolve().parent / "pdal"
    if sibling.is_file():
        return sibling
    managed = MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / "pdal"
    if managed.is_file():
        return managed
    raise FileNotFoundError(
        "PDAL is required to grid point-cloud references; install the COLMAP "
        "tool environment or pass a pre-gridded GeoTIFF reference instead."
    )


def _read_run_dsm(path: Path) -> tuple[np.ndarray, tuple[float, ...], str, int, int]:
    _configure_managed_gdal_data()
    from osgeo import gdal

    gdal.UseExceptions()
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"Cannot open run DSM: {path}")
    transform = tuple(float(value) for value in dataset.GetGeoTransform())
    if transform[2] != 0.0 or transform[4] != 0.0 or transform[1] <= 0 or transform[5] >= 0:
        raise ValueError("Run DSM must use a north-up metric affine transform")
    if abs(transform[1]) != abs(transform[5]):
        raise ValueError("Run DSM must use square cells")
    projection = dataset.GetProjection()
    if not projection:
        raise ValueError("Run DSM has no CRS; truth validation requires a georeferenced product")
    band = dataset.GetRasterBand(1)
    values = band.ReadAsArray().astype(np.float64)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        values[values == nodata] = np.nan
    width, height = dataset.RasterXSize, dataset.RasterYSize
    dataset = None
    return values, transform, projection, width, height


def _warp_reference_raster(
    path: Path,
    transform: tuple[float, ...],
    projection: str,
    width: int,
    height: int,
) -> np.ndarray:
    _configure_managed_gdal_data()
    from osgeo import gdal

    gdal.UseExceptions()
    xmin = transform[0]
    ymax = transform[3]
    xmax = xmin + width * transform[1]
    ymin = ymax + height * transform[5]
    warped = gdal.Warp(
        "",
        str(path),
        options=gdal.WarpOptions(
            format="MEM",
            outputBounds=(xmin, ymin, xmax, ymax),
            width=width,
            height=height,
            dstSRS=projection,
            resampleAlg="near",
            outputType=gdal.GDT_Float64,
            dstNodata=float("nan"),
        ),
    )
    if warped is None:
        raise ValueError(f"GDAL could not warp reference raster {path} onto the run grid")
    values = warped.GetRasterBand(1).ReadAsArray().astype(np.float64)
    nodata = warped.GetRasterBand(1).GetNoDataValue()
    if nodata is not None and not np.isnan(nodata):
        values[values == nodata] = np.nan
    return values


def _grid_point_cloud(
    las_path: Path,
    transform: tuple[float, ...],
    width: int,
    height: int,
    *,
    output_type: str,
    scratch_dir: Path,
) -> Path:
    """Rasterize a point-cloud reference onto the run grid via PDAL."""

    cell = transform[1]
    xmin = transform[0]
    ymax = transform[3]
    ymin = ymax + height * transform[5]
    output = scratch_dir / f"{las_path.stem}.{output_type}.tif"
    pipeline = {
        "pipeline": [
            {"type": "readers.las", "filename": str(las_path)},
            {
                "type": "filters.crop",
                "bounds": f"([{xmin - cell},{xmin + width * cell + cell}],"
                          f"[{ymin - cell},{ymax + cell}])",
            },
            {
                "type": "writers.gdal",
                "filename": str(output),
                "gdaldriver": "GTiff",
                "output_type": output_type,
                "resolution": cell,
                "origin_x": xmin,
                "origin_y": ymin,
                "width": width,
                "height": height,
                "nodata": -9999,
            },
        ]
    }
    pipeline_path = scratch_dir / f"{output.name}.pipeline.json"
    pipeline_path.write_text(json.dumps(pipeline), encoding="utf-8")
    completed = subprocess.run(
        [str(_pdal_executable()), "pipeline", str(pipeline_path)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError(
            f"PDAL failed to grid {las_path.name}: {completed.stderr.strip()[:500]}"
        )
    return output


def _load_support_classes(
    path: Path,
    transform: tuple[float, ...],
    width: int,
    height: int,
) -> dict[str, np.ndarray]:
    _configure_managed_gdal_data()
    from osgeo import gdal

    gdal.UseExceptions()
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"Cannot open support raster: {path}")
    if (dataset.RasterXSize, dataset.RasterYSize) != (width, height):
        raise ValueError("Support raster does not match the run DSM grid")
    if not np.allclose(dataset.GetGeoTransform(), transform, atol=1e-6, rtol=0.0):
        raise ValueError("Support raster affine transform does not match the run DSM grid")
    values = dataset.GetRasterBand(1).ReadAsArray()
    dataset = None
    direct = values == 1
    return {"direct_support": direct, "derived_support": ~direct}


def validate_dsm_against_truth(
    run_dsm_path: Path,
    reference_surface_path: Path,
    output_path: Path,
    *,
    reference_ground_path: Path | None = None,
    support_raster_path: Path | None = None,
    max_shift_cells: int = 12,
    notes: list[str] | None = None,
) -> Path:
    """Compare a run DSM with survey truth and persist a hash-bound report."""

    run_dsm_path = run_dsm_path.expanduser().resolve(strict=True)
    reference_surface_path = reference_surface_path.expanduser().resolve(strict=True)
    candidate, transform, projection, width, height = _read_run_dsm(run_dsm_path)
    cell_size = abs(transform[1])

    with tempfile.TemporaryDirectory(prefix="dronestrata-truth-") as scratch_name:
        scratch = Path(scratch_name)

        def load_reference(path: Path, *, output_type: str) -> tuple[np.ndarray, dict[str, Any]]:
            descriptor: dict[str, Any] = {"path": str(path), "sha256": _sha256(path)}
            if path.suffix.lower() in _POINT_CLOUD_SUFFIXES:
                gridded = _grid_point_cloud(
                    path, transform, width, height,
                    output_type=output_type, scratch_dir=scratch,
                )
                descriptor["kind"] = "point_cloud"
                descriptor["gridded_output_type"] = output_type
                values = _warp_reference_raster(gridded, transform, projection, width, height)
            else:
                descriptor["kind"] = "raster"
                values = _warp_reference_raster(path, transform, projection, width, height)
            values[values == -9999] = np.nan
            return values, descriptor

        surface, surface_descriptor = load_reference(reference_surface_path, output_type="max")
        ground = None
        ground_descriptor = None
        if reference_ground_path is not None:
            reference_ground_path = reference_ground_path.expanduser().resolve(strict=True)
            ground, ground_descriptor = load_reference(reference_ground_path, output_type="mean")

    support_classes = None
    support_descriptor = None
    if support_raster_path is not None:
        support_raster_path = support_raster_path.expanduser().resolve(strict=True)
        support_classes = _load_support_classes(support_raster_path, transform, width, height)
        support_descriptor = {"path": str(support_raster_path), "sha256": _sha256(support_raster_path)}

    surface_metrics = dsm_truth_metrics(
        candidate,
        surface,
        cell_size_m=cell_size,
        support_classes=support_classes,
        max_shift_cells=max_shift_cells,
    )
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_dsm": {"path": str(run_dsm_path), "sha256": _sha256(run_dsm_path)},
        "reference_surface": surface_descriptor,
        "reference_ground": ground_descriptor,
        "support_raster": support_descriptor,
        "grid": {
            "width": width,
            "height": height,
            "cell_size_m": cell_size,
            "geo_transform": list(transform),
            "projection_wkt": projection,
        },
        "parameters": {
            "max_shift_cells": int(max_shift_cells),
            "irls_passes": _IRLS_PASSES,
            "minimum_overlap_cells": _MIN_OVERLAP_CELLS,
        },
        "surface_comparison": surface_metrics,
        "bare_ground_comparison": (
            bare_ground_metrics(candidate, surface, ground) if ground is not None else None
        ),
        "notes": list(notes or []),
    }

    output_path = output_path.expanduser().resolve(strict=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, output_path)
    finally:
        staging.unlink(missing_ok=True)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dsm", required=True, type=Path)
    parser.add_argument("--reference-surface", required=True, type=Path,
                        help="Survey truth surface: GeoTIFF, .las, or .laz")
    parser.add_argument("--reference-ground", type=Path,
                        help="Optional ground/DTM truth for bare-ground datum measurement")
    parser.add_argument("--support", type=Path,
                        help="Optional run DSMRawSupport raster for stratified residuals")
    parser.add_argument("--max-shift-cells", type=int, default=12)
    parser.add_argument("--note", action="append", default=[],
                        help="Caveat recorded verbatim in the report (repeatable)")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(validate_dsm_against_truth(
        args.run_dsm,
        args.reference_surface,
        args.output,
        reference_ground_path=args.reference_ground,
        support_raster_path=args.support,
        max_shift_cells=args.max_shift_cells,
        notes=args.note,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
