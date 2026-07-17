# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed-domain overlap displacement diagnostics.

Sampling positions depend on projected source-footprint overlap, not on which
pixels a candidate happened to render. A candidate therefore cannot improve its
reported alignment by deleting difficult regions from the measurement domain.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np


DISPLACEMENT_SCHEMA = "dronesuit.fixed-domain-displacement/v1"
DISPLACEMENT_METHOD_VERSION = "2026-07-16.1"


@dataclass(frozen=True)
class DisplacementSamplingPolicy:
    maximum_windows: int = 150
    window_size_px: int = 64
    minimum_expected_overlap_fraction: float = 0.75
    minimum_valid_rgb_fraction: float = 0.90
    minimum_runner_up_fraction: float = 0.60
    minimum_texture_standard_deviation: float = 3.0
    minimum_peak_to_mean: float = 5.0
    minimum_peak_to_sidelobe: float = 1.05
    planning_oversample: int = 4


def _fixed_grid_centers(
    domain: np.ndarray,
    *,
    maximum_windows: int,
    oversample: int,
    canvas_margin_px: int = 0,
) -> list[tuple[int, int]]:
    values = np.asarray(domain, dtype=bool).copy()
    margin = max(0, int(canvas_margin_px))
    if margin:
        values[:margin, :] = False
        values[-margin:, :] = False
        values[:, :margin] = False
        values[:, -margin:] = False
    rows = np.flatnonzero(values.any(axis=1))
    cols = np.flatnonzero(values.any(axis=0))
    if rows.size == 0 or cols.size == 0 or maximum_windows <= 0:
        return []
    row_min, row_max = int(rows[0]), int(rows[-1]) + 1
    col_min, col_max = int(cols[0]), int(cols[-1]) + 1
    height = row_max - row_min
    width = col_max - col_min
    cell_target = max(maximum_windows, maximum_windows * max(1, int(oversample)))
    grid_cols = max(1, int(math.ceil(math.sqrt(cell_target * width / max(1, height)))))
    grid_rows = max(1, int(math.ceil(cell_target / grid_cols)))
    row_edges = np.linspace(row_min, row_max, grid_rows + 1, dtype=np.int64)
    col_edges = np.linspace(col_min, col_max, grid_cols + 1, dtype=np.int64)
    candidates: list[tuple[int, int]] = []
    for row_index in range(grid_rows):
        r0, r1 = int(row_edges[row_index]), int(row_edges[row_index + 1])
        if r1 <= r0:
            continue
        for col_index in range(grid_cols):
            c0, c1 = int(col_edges[col_index]), int(col_edges[col_index + 1])
            if c1 <= c0:
                continue
            local = np.argwhere(values[r0:r1, c0:c1])
            if local.size == 0:
                continue
            target = np.asarray([(r1 - r0 - 1) * 0.5, (c1 - c0 - 1) * 0.5])
            selected = local[int(np.argmin(((local - target) ** 2).sum(axis=1)))]
            candidates.append((r0 + int(selected[0]), c0 + int(selected[1])))
    if len(candidates) <= maximum_windows:
        return candidates
    indices = np.rint(np.linspace(0, len(candidates) - 1, maximum_windows)).astype(np.int64)
    return [candidates[int(index)] for index in indices]


def _phase_displacement(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    size_y, size_x = first.shape
    window = np.outer(np.hanning(size_y), np.hanning(size_x)).astype(np.float64)
    left = (first.astype(np.float64) - float(first.mean())) * window
    right = (second.astype(np.float64) - float(second.mean())) * window
    first_fft = np.fft.fft2(left)
    second_fft = np.fft.fft2(right)
    cross = first_fft * np.conj(second_fft)
    cross /= np.maximum(np.abs(cross), 1e-12)
    correlation = np.abs(np.fft.ifft2(cross))
    peak_row, peak_col = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    peak = float(correlation[peak_row, peak_col])
    sidelobes = correlation.copy()
    row_indices = [(peak_row + offset) % size_y for offset in range(-2, 3)]
    col_indices = [(peak_col + offset) % size_x for offset in range(-2, 3)]
    sidelobes[np.ix_(row_indices, col_indices)] = 0.0
    sidelobe = float(sidelobes.max(initial=0.0))
    dy = peak_row if peak_row <= size_y // 2 else peak_row - size_y
    dx = peak_col if peak_col <= size_x // 2 else peak_col - size_x
    return {
        "dx_px": float(dx),
        "dy_px": float(dy),
        "magnitude_px": float(math.hypot(dx, dy)),
        "peak_to_mean": peak / max(float(correlation.mean()), 1e-12),
        "peak_to_sidelobe": peak / max(sidelobe, 1e-12),
    }


def fixed_domain_displacement_metrics(
    best_rgb: np.ndarray,
    second_rgb: np.ndarray,
    valid_rgb: np.ndarray,
    runner_up_available: np.ndarray,
    expected_overlap: np.ndarray,
    *,
    pixel_size_m: float,
    policy: DisplacementSamplingPolicy | None = None,
) -> dict[str, Any]:
    """Measure a deterministic 150-window grid and retain rejected windows."""

    limits = policy or DisplacementSamplingPolicy()
    first = np.asarray(best_rgb)
    second = np.asarray(second_rgb)
    valid = np.asarray(valid_rgb, dtype=bool)
    runner = np.asarray(runner_up_available, dtype=bool)
    expected = np.asarray(expected_overlap, dtype=bool)
    if first.ndim != 3 or first.shape[2] != 3 or second.shape != first.shape:
        raise ValueError("Best and runner-up imagery must share one HxWx3 grid")
    if any(mask.shape != first.shape[:2] for mask in (valid, runner, expected)):
        raise ValueError("Displacement masks must match the image grid")
    if not math.isfinite(pixel_size_m) or pixel_size_m <= 0:
        raise ValueError("Pixel size must be positive and finite")
    if limits.window_size_px < 16 or limits.window_size_px % 2:
        raise ValueError("Displacement window size must be an even integer of at least 16 pixels")

    half = limits.window_size_px // 2
    centers = _fixed_grid_centers(
        expected,
        maximum_windows=limits.maximum_windows,
        oversample=limits.planning_oversample,
        canvas_margin_px=half,
    )
    windows: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    measured: list[dict[str, Any]] = []
    height, width = expected.shape
    for index, (row, col) in enumerate(centers):
        item: dict[str, Any] = {
            "index": index,
            "x_px": col,
            "y_px": row,
            "normalized_x": col / max(1, width - 1),
            "normalized_y": row / max(1, height - 1),
        }
        if row < half or col < half or row + half > height or col + half > width:
            item.update({"status": "rejected", "reason": "canvas_edge"})
        else:
            slices = (slice(row - half, row + half), slice(col - half, col + half))
            expected_fraction = float(expected[slices].mean())
            valid_fraction = float(valid[slices].mean())
            runner_fraction = float(runner[slices].mean())
            item.update({
                "expected_overlap_fraction": expected_fraction,
                "valid_rgb_fraction": valid_fraction,
                "runner_up_fraction": runner_fraction,
            })
            if expected_fraction < limits.minimum_expected_overlap_fraction:
                item.update({"status": "rejected", "reason": "overlap_domain_edge"})
            elif valid_fraction < limits.minimum_valid_rgb_fraction:
                item.update({"status": "rejected", "reason": "missing_rgb"})
            elif runner_fraction < limits.minimum_runner_up_fraction:
                item.update({"status": "rejected", "reason": "missing_runner_up"})
            else:
                left = first[slices].mean(axis=2)
                right = second[slices].mean(axis=2)
                left_texture = float(left.std())
                right_texture = float(right.std())
                item.update({
                    "winner_texture_std": left_texture,
                    "runner_up_texture_std": right_texture,
                })
                if min(left_texture, right_texture) < limits.minimum_texture_standard_deviation:
                    item.update({"status": "rejected", "reason": "low_texture"})
                else:
                    displacement = _phase_displacement(left, right)
                    item.update(displacement)
                    item["magnitude_m"] = displacement["magnitude_px"] * pixel_size_m
                    if displacement["peak_to_mean"] < limits.minimum_peak_to_mean:
                        item.update({"status": "rejected", "reason": "weak_correlation"})
                    elif displacement["peak_to_sidelobe"] < limits.minimum_peak_to_sidelobe:
                        item.update({"status": "rejected", "reason": "ambiguous_repeated_texture"})
                    else:
                        item["status"] = "measured"
                        measured.append(item)
        if item.get("status") != "measured":
            rejection_counts[str(item.get("reason") or "unknown")] += 1
        windows.append(item)

    magnitudes = np.asarray([float(item["magnitude_m"]) for item in measured], dtype=np.float64)
    quantiles = {
        "median_m": float(np.percentile(magnitudes, 50)) if magnitudes.size else None,
        "p75_m": float(np.percentile(magnitudes, 75)) if magnitudes.size else None,
        "p90_m": float(np.percentile(magnitudes, 90)) if magnitudes.size else None,
        "p95_m": float(np.percentile(magnitudes, 95)) if magnitudes.size else None,
        "maximum_m": float(magnitudes.max()) if magnitudes.size else None,
    }
    penalty_m = max(1.5, 24.0 * pixel_size_m)
    penalized = np.concatenate((magnitudes, np.full(len(windows) - len(measured), penalty_m)))
    penalized_p90 = float(np.percentile(penalized, 90)) if penalized.size else None
    quadrant_counts = {"north_west": 0, "north_east": 0, "south_west": 0, "south_east": 0}
    for item in measured:
        north = float(item["normalized_y"]) < 0.5
        west = float(item["normalized_x"]) < 0.5
        quadrant_counts[("north_" if north else "south_") + ("west" if west else "east")] += 1
    return {
        "schema": DISPLACEMENT_SCHEMA,
        "method_version": DISPLACEMENT_METHOD_VERSION,
        "status": "measured" if measured else "not_observable",
        "sampling_domain": "projected_source_footprint_overlap_at_least_two_views",
        "planned_window_count": len(windows),
        "measured_window_count": len(measured),
        "measurable_fraction": len(measured) / max(1, len(windows)),
        "rejected_window_count": len(windows) - len(measured),
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "window_size_px": limits.window_size_px,
        "maximum_window_count": limits.maximum_windows,
        "pixel_size_m": pixel_size_m,
        "measurement_noise_treatment": (
            "Hann-windowed normalized phase correlation; ambiguous repeated-texture peaks are retained as rejected evidence"
        ),
        "quantiles": quantiles,
        "missing_window_penalty_m": penalty_m,
        "coverage_penalized_p90_m": penalized_p90,
        "measured_spatial_distribution": quadrant_counts,
        "windows": windows,
    }
