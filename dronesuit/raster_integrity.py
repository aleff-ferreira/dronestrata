# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spatial integrity metrics for orthomosaic validity masks.

The expected survey footprint, rendered RGB validity, DSM support, confidence,
and source-winner availability are different facts.  This module deliberately
accepts separate masks and never infers the requested domain from the product
alpha that it is evaluating.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


RASTER_INTEGRITY_SCHEMA = "dronesuit.raster-integrity/v1"
METRIC_DEFINITION_VERSION = "2026-07-16.2"


@dataclass(frozen=True)
class FragmentationThresholds:
    """Conservative continuity limits for a delivery orthomosaic."""

    maximum_internal_nodata_fraction: float = 0.02
    maximum_low_density_fraction: float = 0.01
    maximum_internal_hole_area_m2: float = 4.0
    maximum_internal_hole_fraction: float = 0.001
    low_density_cutoff: float = 0.80
    interior_margin_m: float = 2.0

    def to_json(self) -> dict[str, float]:
        return {
            "maximum_internal_nodata_fraction": self.maximum_internal_nodata_fraction,
            "maximum_low_density_fraction": self.maximum_low_density_fraction,
            "maximum_internal_hole_area_m2": self.maximum_internal_hole_area_m2,
            "maximum_internal_hole_fraction": self.maximum_internal_hole_fraction,
            "low_density_cutoff": self.low_density_cutoff,
            "interior_margin_m": self.interior_margin_m,
        }


def _block_counts(mask: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Return true and total pixel counts for each padded reduction block."""

    height, width = mask.shape
    factor = max(1, int(factor))
    out_height = int(math.ceil(height / factor))
    out_width = int(math.ceil(width / factor))
    padded_height = out_height * factor
    padded_width = out_width * factor
    padded = np.zeros((padded_height, padded_width), dtype=np.uint8)
    padded[:height, :width] = np.asarray(mask, dtype=bool)
    counts = padded.reshape(out_height, factor, out_width, factor).sum(axis=(1, 3), dtype=np.uint32)
    totals = np.full((out_height, out_width), factor * factor, dtype=np.uint32)
    if height % factor:
        totals[-1, :] -= (factor - height % factor) * factor
    if width % factor:
        totals[:, -1] -= (factor - width % factor) * factor
    if height % factor and width % factor:
        totals[-1, -1] += (factor - height % factor) * (factor - width % factor)
    return counts, totals


def _binary_erode(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Eight-connected binary erosion without an optional SciPy dependency."""

    result = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        if not result.any():
            break
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        eroded = np.ones_like(result)
        for row_offset in range(3):
            for col_offset in range(3):
                eroded &= padded[
                    row_offset:row_offset + result.shape[0],
                    col_offset:col_offset + result.shape[1],
                ]
        result = eroded
    return result


def _component_areas(mask: np.ndarray) -> list[int]:
    """Return four-connected component sizes in descending order."""

    values = np.asarray(mask, dtype=bool)
    height, width = values.shape
    seen = np.zeros_like(values)
    areas: list[int] = []
    for start_row, start_col in zip(*np.nonzero(values)):
        if seen[start_row, start_col]:
            continue
        stack = [(int(start_row), int(start_col))]
        seen[start_row, start_col] = True
        area = 0
        while stack:
            row, col = stack.pop()
            area += 1
            for next_row, next_col in (
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1),
            ):
                if (
                    0 <= next_row < height
                    and 0 <= next_col < width
                    and values[next_row, next_col]
                    and not seen[next_row, next_col]
                ):
                    seen[next_row, next_col] = True
                    stack.append((next_row, next_col))
        areas.append(area)
    return sorted(areas, reverse=True)


def _analysis_masks(
    valid: np.ndarray,
    expected_footprint: np.ndarray,
    *,
    pixel_size_m: float,
    analysis_max_dimension: int,
    interior_margin_m: float,
) -> dict[str, np.ndarray | int | float]:
    valid = np.asarray(valid, dtype=bool)
    expected = np.asarray(expected_footprint, dtype=bool)
    if valid.ndim != 2 or expected.shape != valid.shape or valid.size == 0:
        raise ValueError("Validity and expected-footprint masks must be non-empty and share one 2D shape")
    if not math.isfinite(pixel_size_m) or pixel_size_m <= 0:
        raise ValueError("Pixel size must be a positive finite number")
    factor = max(1, int(math.ceil(max(valid.shape) / max(64, int(analysis_max_dimension)))))
    expected_counts, block_totals = _block_counts(expected, factor)
    valid_counts, _ = _block_counts(valid & expected, factor)
    expected_cells = expected_counts > 0
    expected_core = expected_counts * 2 >= block_totals
    density = np.divide(
        valid_counts,
        expected_counts,
        out=np.ones_like(valid_counts, dtype=np.float32),
        where=expected_counts > 0,
    )
    analysis_pixel_m = pixel_size_m * factor
    erosion_iterations = max(1, int(math.ceil(interior_margin_m / analysis_pixel_m)))
    interior = _binary_erode(expected_core, erosion_iterations)
    # Very narrow but legitimate survey strips can disappear under erosion. In
    # that case the complete expected cells remain the honest evaluation domain.
    if not interior.any():
        interior = expected_core.copy()
        erosion_iterations = 0
    return {
        "factor": factor,
        "analysis_pixel_m": analysis_pixel_m,
        "expected_counts": expected_counts,
        "valid_counts": valid_counts,
        "expected_cells": expected_cells,
        "expected_core": expected_core,
        "density": density,
        "interior": interior,
        "erosion_iterations": erosion_iterations,
    }


def fragmentation_metrics(
    valid: np.ndarray,
    expected_footprint: np.ndarray,
    *,
    pixel_size_m: float,
    thresholds: FragmentationThresholds | None = None,
    analysis_max_dimension: int = 1600,
    supporting_masks: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Measure internal continuity without penalising irregular exterior borders.

    ``supporting_masks`` may contain co-registered boolean masks named
    ``raw_dsm``, ``bounded_dsm``, ``winner``, or ``confidence``.  Their values
    are reported independently; none changes RGB validity or the denominator.
    """

    limits = thresholds or FragmentationThresholds()
    analysis = _analysis_masks(
        valid,
        expected_footprint,
        pixel_size_m=pixel_size_m,
        analysis_max_dimension=analysis_max_dimension,
        interior_margin_m=limits.interior_margin_m,
    )
    valid_mask = np.asarray(valid, dtype=bool)
    expected = np.asarray(expected_footprint, dtype=bool)
    expected_count = int(expected.sum())
    valid_expected_count = int((valid_mask & expected).sum())
    missing_expected_count = expected_count - valid_expected_count

    expected_counts = np.asarray(analysis["expected_counts"])
    valid_counts = np.asarray(analysis["valid_counts"])
    density = np.asarray(analysis["density"])
    interior = np.asarray(analysis["interior"], dtype=bool)
    interior_expected_count = int(expected_counts[interior].sum(dtype=np.uint64))
    interior_valid_count = int(valid_counts[interior].sum(dtype=np.uint64))
    internal_missing_count = max(0, interior_expected_count - interior_valid_count)
    low_density_cells = interior & (density < limits.low_density_cutoff)
    low_density_expected_count = int(expected_counts[low_density_cells].sum(dtype=np.uint64))
    fully_missing_cells = interior & (valid_counts == 0) & (expected_counts > 0)
    hole_components = _component_areas(fully_missing_cells)
    analysis_cell_area_m2 = float(analysis["analysis_pixel_m"]) ** 2
    hole_areas_m2 = [area * analysis_cell_area_m2 for area in hole_components]

    valid_cells = np.asarray(analysis["expected_core"], dtype=bool) & (density >= 0.5)
    valid_components = _component_areas(valid_cells)
    valid_component_total = sum(valid_components)
    largest_valid_fraction = (
        valid_components[0] / valid_component_total if valid_component_total else 0.0
    )

    transition_count = 0
    expected_core = np.asarray(analysis["expected_core"], dtype=bool)
    if expected_core.shape[1] > 1:
        horizontal_domain = expected_core[:, :-1] & expected_core[:, 1:]
        transition_count += int(((valid_cells[:, :-1] != valid_cells[:, 1:]) & horizontal_domain).sum())
    if expected_core.shape[0] > 1:
        vertical_domain = expected_core[:-1, :] & expected_core[1:, :]
        transition_count += int(((valid_cells[:-1, :] != valid_cells[1:, :]) & vertical_domain).sum())
    internal_fraction = internal_missing_count / max(1, interior_expected_count)
    low_density_fraction = low_density_expected_count / max(1, interior_expected_count)
    largest_hole_area_m2 = hole_areas_m2[0] if hole_areas_m2 else 0.0
    interior_area_m2 = interior_expected_count * float(pixel_size_m) ** 2
    largest_hole_fraction = largest_hole_area_m2 / max(float(pixel_size_m) ** 2, interior_area_m2)
    reason_codes: list[str] = []
    if internal_fraction > limits.maximum_internal_nodata_fraction:
        reason_codes.append("internal_nodata_fraction")
    if low_density_fraction > limits.maximum_low_density_fraction:
        reason_codes.append("low_valid_density")
    # The absolute floor rejects operationally meaningful holes without making
    # one tiny island in a large, otherwise complete survey a fatal defect.
    if (
        largest_hole_area_m2 > limits.maximum_internal_hole_area_m2
        and largest_hole_fraction > limits.maximum_internal_hole_fraction
    ):
        reason_codes.append("large_internal_nodata_island")

    support_metrics: dict[str, Any] = {}
    for name, mask in (supporting_masks or {}).items():
        support = np.asarray(mask, dtype=bool)
        if support.shape != expected.shape:
            raise ValueError(f"Supporting mask '{name}' does not match the expected-footprint grid")
        support_metrics[str(name)] = {
            "supported_pixel_count_within_expected_footprint": int((support & expected).sum()),
            "support_fraction_within_expected_footprint": float((support & expected).sum() / max(1, expected_count)),
            "rgb_valid_fraction_within_support": float(
                (valid_mask & support & expected).sum() / max(1, (support & expected).sum())
            ),
        }

    return {
        "schema": RASTER_INTEGRITY_SCHEMA,
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "status": "fragmented" if reason_codes else "passed",
        "reason_codes": reason_codes,
        "domain": "projected_registered_source_footprint_union",
        "pixel_size_m": float(pixel_size_m),
        "expected_footprint_pixel_count": expected_count,
        "valid_rgb_pixel_count_within_expected_footprint": valid_expected_count,
        "missing_rgb_pixel_count_within_expected_footprint": missing_expected_count,
        "valid_rgb_fraction_within_expected_footprint": valid_expected_count / max(1, expected_count),
        "internal_evaluation_pixel_count": interior_expected_count,
        "internal_missing_pixel_count": internal_missing_count,
        "internal_nodata_fraction": internal_fraction,
        "low_density_expected_pixel_count": low_density_expected_count,
        "low_density_fraction": low_density_fraction,
        "internal_fully_missing_component_count": len(hole_components),
        "internal_hole_count_at_least_one_square_metre": sum(area >= 1.0 for area in hole_areas_m2),
        "largest_internal_hole_area_m2": largest_hole_area_m2,
        "largest_internal_hole_fraction": largest_hole_fraction,
        "largest_valid_component_fraction": largest_valid_fraction,
        "validity_transition_count_within_expected_footprint": transition_count,
        "analysis_downsample_factor": int(analysis["factor"]),
        "analysis_pixel_size_m": float(analysis["analysis_pixel_m"]),
        "interior_margin_m": limits.interior_margin_m,
        "interior_erosion_iterations": int(analysis["erosion_iterations"]),
        "thresholds": limits.to_json(),
        "supporting_masks": support_metrics,
    }


def fragmentation_analysis_masks(
    valid: np.ndarray,
    expected_footprint: np.ndarray,
    *,
    pixel_size_m: float,
    thresholds: FragmentationThresholds | None = None,
    analysis_max_dimension: int = 1600,
) -> dict[str, np.ndarray | float | int]:
    """Return compact diagnostic masks using the same metric implementation."""

    limits = thresholds or FragmentationThresholds()
    analysis = _analysis_masks(
        valid,
        expected_footprint,
        pixel_size_m=pixel_size_m,
        analysis_max_dimension=analysis_max_dimension,
        interior_margin_m=limits.interior_margin_m,
    )
    return {
        "expected_footprint": np.asarray(analysis["expected_core"], dtype=np.uint8),
        "interior_domain": np.asarray(analysis["interior"], dtype=np.uint8),
        "valid_density": np.clip(np.rint(np.asarray(analysis["density"]) * 100), 0, 100).astype(np.uint8),
        "internal_nodata": (
            np.asarray(analysis["interior"], dtype=bool)
            & (np.asarray(analysis["valid_counts"]) == 0)
        ).astype(np.uint8),
        "analysis_downsample_factor": int(analysis["factor"]),
        "analysis_pixel_size_m": float(analysis["analysis_pixel_m"]),
    }
