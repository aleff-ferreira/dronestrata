# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed-domain overlap displacement diagnostics.

Sampling positions depend on projected source-footprint overlap, not on which
pixels a candidate happened to render. A candidate therefore cannot improve its
reported alignment by deleting difficult regions from the measurement domain.
"""

from __future__ import annotations

import math
import hashlib
import json
import os
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


DISPLACEMENT_SCHEMA = "dronestrata.fixed-domain-displacement/v1"
DISPLACEMENT_METHOD_VERSION = "2026-07-26.1"
DISPLACEMENT_EVIDENCE_SCHEMA = "dronestrata.displacement-window-evidence/v1"

# Photometric verification shared by every ambiguous-peak recovery route: an
# admitted shift must actually align the fixed 64 px core, not merely win a
# correlation contest somewhere else.
_MINIMUM_ALIGNED_CORRELATION = 0.30
_MINIMUM_ALIGNMENT_GAIN = 0.03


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
    # Ambiguous-peak escalation support. The measurement location and the
    # 64 px core are unchanged; a larger context centred on the SAME fixed
    # point is consulted only to disambiguate repeated texture, and any shift
    # it proposes must photometrically align the original core. 0 disables.
    context_window_px: int = 192
    minimum_context_available_fraction: float = 0.75
    maximum_context_shift_px: int = 32
    coarse_refine_radius_px: int = 3


def _fixed_grid_centers(
    domain: np.ndarray,
    *,
    maximum_windows: int,
    oversample: int,
    canvas_margin_px: int = 0,
    window_size_px: int = 1,
    minimum_domain_fraction: float = 0.0,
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
    if window_size_px > 1 or minimum_domain_fraction > 0:
        half = max(0, int(window_size_px) // 2)
        eligible: list[tuple[int, int]] = []
        for row, col in candidates:
            if row < half or col < half or row + half > values.shape[0] or col + half > values.shape[1]:
                continue
            window = values[row - half:row + half, col - half:col + half]
            if window.size and float(window.mean()) >= float(minimum_domain_fraction):
                eligible.append((row, col))
        candidates = eligible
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


def _aligned_correlation(first: np.ndarray, second: np.ndarray, *, dx: int, dy: int) -> float:
    """Zero-mean correlation on the non-wrapped overlap after one integer shift."""

    height, width = first.shape
    left_x0, left_x1 = max(0, dx), min(width, width + dx)
    left_y0, left_y1 = max(0, dy), min(height, height + dy)
    right_x0, right_x1 = max(0, -dx), min(width, width - dx)
    right_y0, right_y1 = max(0, -dy), min(height, height - dy)
    if left_x1 - left_x0 < 16 or left_y1 - left_y0 < 16:
        return -1.0
    left = first[left_y0:left_y1, left_x0:left_x1].astype(np.float64)
    right = second[right_y0:right_y1, right_x0:right_x1].astype(np.float64)
    left -= float(left.mean())
    right -= float(right.mean())
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float((left * right).sum() / denominator) if denominator > 1e-9 else -1.0


def _core_alignment_verified(
    core_left: np.ndarray,
    core_right: np.ndarray,
    *,
    dx: int,
    dy: int,
) -> tuple[bool, float, float]:
    """Photometric verification of a recovered shift on the unchanged core.

    A non-zero shift must beat the unshifted correlation by a margin; a zero
    shift IS the unshifted alignment, so it only has to be strong in absolute
    terms (demanding self-improvement there would reject exactly the windows
    with no displacement at all).
    """

    aligned = _aligned_correlation(core_left, core_right, dx=dx, dy=dy)
    unaligned = _aligned_correlation(core_left, core_right, dx=0, dy=0)
    if aligned < _MINIMUM_ALIGNED_CORRELATION:
        return False, aligned, unaligned
    if (dx, dy) != (0, 0) and aligned < unaligned + _MINIMUM_ALIGNMENT_GAIN:
        return False, aligned, unaligned
    return True, aligned, unaligned


def _box_downsample_2x(values: np.ndarray) -> np.ndarray:
    height, width = values.shape
    height -= height % 2
    width -= width % 2
    trimmed = values[:height, :width].astype(np.float64)
    return trimmed.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))


def _constrained_phase_peak(
    first: np.ndarray,
    second: np.ndarray,
    *,
    center_dx: float,
    center_dy: float,
    radius_px: int,
) -> dict[str, float]:
    """Phase-correlation peak restricted to a neighbourhood of a coarse shift."""

    size_y, size_x = first.shape
    window = np.outer(np.hanning(size_y), np.hanning(size_x)).astype(np.float64)
    left = (first.astype(np.float64) - float(first.mean())) * window
    right = (second.astype(np.float64) - float(second.mean())) * window
    cross = np.fft.fft2(left) * np.conj(np.fft.fft2(right))
    cross /= np.maximum(np.abs(cross), 1e-12)
    correlation = np.abs(np.fft.ifft2(cross))
    allowed = np.zeros_like(correlation, dtype=bool)
    for dy in range(int(round(center_dy)) - radius_px, int(round(center_dy)) + radius_px + 1):
        for dx in range(int(round(center_dx)) - radius_px, int(round(center_dx)) + radius_px + 1):
            allowed[dy % size_y, dx % size_x] = True
    constrained = np.where(allowed, correlation, 0.0)
    peak_row, peak_col = np.unravel_index(int(np.argmax(constrained)), constrained.shape)
    peak = float(constrained[peak_row, peak_col])
    dy = peak_row if peak_row <= size_y // 2 else peak_row - size_y
    dx = peak_col if peak_col <= size_x // 2 else peak_col - size_x
    return {
        "dx_px": float(dx),
        "dy_px": float(dy),
        "magnitude_px": float(math.hypot(dx, dy)),
        "peak_to_mean": peak / max(float(correlation.mean()), 1e-12),
    }


def _context_escalation_displacement(
    context_left: np.ndarray,
    context_right: np.ndarray,
    core_left: np.ndarray,
    core_right: np.ndarray,
    *,
    limits: "DisplacementSamplingPolicy",
) -> dict[str, Any]:
    """Disambiguate a repeated-texture core with a larger co-centred context.

    A 64 px core over canopy can be smaller than one crown-repetition period,
    which leaves two near-equal correlation peaks. A wider context centred on
    the SAME fixed point spans several periods, and a 2x coarse pass collapses
    the aliases entirely. Whatever the context proposes is admitted only when
    the shift photometrically aligns the original core (same verification as
    the spatial-subwindow consensus) and stays attributable to it
    (|shift| <= half the core). The window grid, the core, and every gate
    threshold are unchanged; ambiguity either resolves with evidence or the
    window stays a penalized rejection.
    """

    evidence: dict[str, Any] = {"context_size_px": int(context_left.shape[0])}
    context_estimate = _phase_displacement(context_left, context_right)
    evidence["context_global"] = dict(context_estimate)
    candidate: dict[str, float] | None = None
    if context_estimate["peak_to_mean"] >= limits.minimum_peak_to_mean:
        if context_estimate["peak_to_sidelobe"] >= limits.minimum_peak_to_sidelobe:
            candidate = context_estimate
            evidence["method"] = "context_phase_correlation"
    if candidate is None:
        coarse = _phase_displacement(
            _box_downsample_2x(context_left), _box_downsample_2x(context_right)
        )
        evidence["context_coarse"] = dict(coarse)
        if (
            coarse["peak_to_mean"] >= limits.minimum_peak_to_mean
            and coarse["peak_to_sidelobe"] >= limits.minimum_peak_to_sidelobe
        ):
            refined = _constrained_phase_peak(
                context_left,
                context_right,
                center_dx=2.0 * coarse["dx_px"],
                center_dy=2.0 * coarse["dy_px"],
                radius_px=limits.coarse_refine_radius_px,
            )
            evidence["context_refined"] = dict(refined)
            if refined["peak_to_mean"] >= limits.minimum_peak_to_mean:
                candidate = refined
                evidence["method"] = "context_coarse_to_fine"
    if candidate is None:
        evidence.update({"accepted": False, "reason": "context_peak_ambiguous"})
        return evidence
    dx = int(round(float(candidate["dx_px"])))
    dy = int(round(float(candidate["dy_px"])))
    if math.hypot(dx, dy) > limits.maximum_context_shift_px:
        evidence.update({
            "accepted": False,
            "reason": "context_shift_not_attributable_to_core",
            "dx_px": float(candidate["dx_px"]),
            "dy_px": float(candidate["dy_px"]),
        })
        return evidence
    verified, aligned, unaligned = _core_alignment_verified(core_left, core_right, dx=dx, dy=dy)
    evidence.update({"aligned_correlation": aligned, "unaligned_correlation": unaligned})
    if not verified:
        evidence.update({"accepted": False, "reason": "context_shift_not_photometrically_verified"})
        return evidence
    evidence.update({
        "accepted": True,
        "dx_px": float(candidate["dx_px"]),
        "dy_px": float(candidate["dy_px"]),
        "magnitude_px": float(math.hypot(candidate["dx_px"], candidate["dy_px"])),
    })
    return evidence


def _context_escalation(
    first: np.ndarray,
    second: np.ndarray,
    valid: np.ndarray,
    runner: np.ndarray,
    expected: np.ndarray,
    *,
    row: int,
    col: int,
    half: int,
    core_left: np.ndarray,
    core_right: np.ndarray,
    limits: DisplacementSamplingPolicy,
) -> dict[str, Any] | None:
    """Qualify and extract the co-centred context, then run the escalation.

    Returns None when escalation is disabled; otherwise an evidence dict whose
    ``accepted`` field states the outcome. The context must satisfy the same
    per-fraction floors as the core over its available area, and enough of the
    nominal context must exist inside the canvas at all.
    """

    context_px = int(limits.context_window_px or 0)
    if context_px < 2 * limits.window_size_px or context_px % 2:
        return None
    height, width = expected.shape
    context_half = context_px // 2
    row0, row1 = max(0, row - context_half), min(height, row + context_half)
    col0, col1 = max(0, col - context_half), min(width, col + context_half)
    available = (row1 - row0) * (col1 - col0)
    nominal = context_px * context_px
    evidence: dict[str, Any] = {
        "context_size_px": context_px,
        "context_available_fraction": available / nominal,
    }
    if available < limits.minimum_context_available_fraction * nominal:
        evidence.update({"accepted": False, "reason": "context_outside_canvas"})
        return evidence
    slices = (slice(row0, row1), slice(col0, col1))
    fractions = {
        "expected_overlap_fraction": float(expected[slices].mean()),
        "valid_rgb_fraction": float(valid[slices].mean()),
        "runner_up_fraction": float(runner[slices].mean()),
    }
    evidence.update(fractions)
    if (
        fractions["expected_overlap_fraction"] < limits.minimum_expected_overlap_fraction
        or fractions["valid_rgb_fraction"] < limits.minimum_valid_rgb_fraction
        or fractions["runner_up_fraction"] < limits.minimum_runner_up_fraction
    ):
        evidence.update({"accepted": False, "reason": "context_support_insufficient"})
        return evidence
    context_left = first[slices].mean(axis=2)
    context_right = second[slices].mean(axis=2)
    result = _context_escalation_displacement(
        context_left, context_right, core_left, core_right, limits=limits
    )
    evidence.update(result)
    return evidence


def _subwindow_consensus_displacement(
    first: np.ndarray,
    second: np.ndarray,
    global_displacement: Mapping[str, float],
) -> dict[str, Any]:
    """Cross-check an ambiguous global peak with five independent image regions.

    Repetitive canopy can produce two almost-equal FFT peaks.  A displacement is
    admitted only when at least three overlapping spatial regions independently
    agree with each other and the global estimate, and the resulting shift
    improves direct image correlation.  This adds evidence; it does not relax
    the global peak-to-sidelobe threshold.
    """

    height, width = first.shape
    tile = max(24, min(height, width) * 5 // 8)
    tile -= tile % 2
    positions = [
        (0, 0),
        (0, width - tile),
        (height - tile, 0),
        (height - tile, width - tile),
        ((height - tile) // 2, (width - tile) // 2),
    ]
    estimates: list[dict[str, float]] = []
    for row, col in positions:
        estimate = _phase_displacement(
            first[row:row + tile, col:col + tile],
            second[row:row + tile, col:col + tile],
        )
        if estimate["peak_to_mean"] >= 4.5:
            estimates.append(estimate)
    if len(estimates) < 3:
        return {"accepted": False, "reason": "too_few_textured_subwindows", "usable_subwindows": len(estimates)}

    vectors = np.asarray([[item["dx_px"], item["dy_px"]] for item in estimates], dtype=np.float64)
    consensus = np.median(vectors, axis=0)
    residuals = np.linalg.norm(vectors - consensus[None, :], axis=1)
    inliers = residuals <= 2.5
    inlier_count = int(inliers.sum())
    if inlier_count < 3:
        return {
            "accepted": False,
            "reason": "subwindow_shifts_disagree",
            "usable_subwindows": len(estimates),
            "inlier_subwindows": inlier_count,
        }
    consensus = np.median(vectors[inliers], axis=0)
    global_vector = np.asarray([
        float(global_displacement["dx_px"]), float(global_displacement["dy_px"])
    ])
    global_residual = float(np.linalg.norm(global_vector - consensus))
    if global_residual > 3.0:
        return {
            "accepted": False,
            "reason": "global_and_subwindow_shifts_disagree",
            "usable_subwindows": len(estimates),
            "inlier_subwindows": inlier_count,
            "global_consensus_residual_px": global_residual,
        }
    dx, dy = int(round(float(consensus[0]))), int(round(float(consensus[1])))
    verified, aligned, unaligned = _core_alignment_verified(first, second, dx=dx, dy=dy)
    if not verified:
        return {
            "accepted": False,
            "reason": "consensus_shift_not_photometrically_verified",
            "usable_subwindows": len(estimates),
            "inlier_subwindows": inlier_count,
            "aligned_correlation": aligned,
            "unaligned_correlation": unaligned,
        }
    return {
        "accepted": True,
        "method": "spatial_subwindow_consensus",
        "dx_px": float(consensus[0]),
        "dy_px": float(consensus[1]),
        "magnitude_px": float(np.linalg.norm(consensus)),
        "usable_subwindows": len(estimates),
        "inlier_subwindows": inlier_count,
        "subwindow_residual_median_px": float(np.median(residuals[inliers])),
        "global_consensus_residual_px": global_residual,
        "aligned_correlation": aligned,
        "unaligned_correlation": unaligned,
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
        window_size_px=limits.window_size_px,
        minimum_domain_fraction=limits.minimum_expected_overlap_fraction,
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
                        consensus = _subwindow_consensus_displacement(left, right, displacement)
                        item["ambiguous_global_peak"] = dict(displacement)
                        item["consensus_validation"] = dict(consensus)
                        if consensus.get("accepted"):
                            item.update({
                                key: value for key, value in consensus.items()
                                if key in {"method", "dx_px", "dy_px", "magnitude_px"}
                            })
                            item["magnitude_m"] = float(item["magnitude_px"]) * pixel_size_m
                            item["status"] = "measured"
                            measured.append(item)
                        else:
                            escalation = _context_escalation(
                                first, second, valid, runner, expected,
                                row=row, col=col, half=half,
                                core_left=left, core_right=right, limits=limits,
                            )
                            if escalation is not None:
                                item["context_validation"] = dict(escalation)
                            if escalation is not None and escalation.get("accepted"):
                                item.update({
                                    key: escalation[key]
                                    for key in ("method", "dx_px", "dy_px", "magnitude_px")
                                })
                                item["magnitude_m"] = float(item["magnitude_px"]) * pixel_size_m
                                item["status"] = "measured"
                                measured.append(item)
                            else:
                                item.update({"status": "rejected", "reason": "ambiguous_repeated_texture"})
                    else:
                        item["method"] = "global_phase_correlation"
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
    method_counts = Counter(str(item.get("method") or "unknown") for item in measured)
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
            "Hann-windowed normalized phase correlation; the fixed grid is prequalified on expected-overlap "
            "support, while candidate missing or ambiguous windows remain penalized evidence. Repeated-texture "
            "ambiguity may be resolved by subwindow consensus or by a co-centred wider context (direct or "
            "2x coarse-to-fine), and every recovered shift must photometrically align the unchanged 64 px core"
        ),
        "quantiles": quantiles,
        "missing_window_penalty_m": penalty_m,
        "coverage_penalized_p90_m": penalized_p90,
        "measured_spatial_distribution": quadrant_counts,
        "measurement_method_counts": dict(sorted(method_counts.items())),
        "consensus_recovered_window_count": int(method_counts.get("spatial_subwindow_consensus", 0)),
        "context_recovered_window_count": int(
            method_counts.get("context_phase_correlation", 0)
            + method_counts.get("context_coarse_to_fine", 0)
        ),
        "windows": windows,
    }


def write_displacement_window_evidence(
    path: str | Path,
    metrics: Mapping[str, Any],
    best_rgb: np.ndarray,
    second_rgb: np.ndarray,
    valid_rgb: np.ndarray,
    runner_up_available: np.ndarray,
    expected_overlap: np.ndarray,
    *,
    context_size_px: int | None = None,
) -> dict[str, Any]:
    """Persist the exact fixed-domain inputs for reproducible estimator audits."""

    target = Path(path)
    if target.suffix.lower() != ".npz":
        raise ValueError("Displacement window evidence must use the .npz format")
    windows = metrics.get("windows")
    size = int(metrics.get("window_size_px") or 0)
    if not isinstance(windows, list) or size < 16 or size % 2:
        raise ValueError("Displacement metrics do not contain valid fixed windows")
    first = np.asarray(best_rgb)
    second = np.asarray(second_rgb)
    masks = [np.asarray(value, dtype=bool) for value in (valid_rgb, runner_up_available, expected_overlap)]
    if first.ndim != 3 or first.shape[2] != 3 or second.shape != first.shape:
        raise ValueError("Displacement RGB evidence must share one HxWx3 grid")
    if any(mask.shape != first.shape[:2] for mask in masks):
        raise ValueError("Displacement evidence masks must match the RGB grid")

    count = len(windows)
    winner = np.zeros((count, size, size, 3), dtype=np.uint8)
    runner = np.zeros_like(winner)
    mask_stack = np.zeros((count, 3, size, size), dtype=np.uint8)
    centers = np.zeros((count, 2), dtype=np.int32)
    half = size // 2
    statuses: list[dict[str, Any]] = []

    context_size = int(context_size_px or size)
    if context_size < size or context_size % 2:
        raise ValueError("Displacement context size must be an even integer no smaller than the fixed window")
    context_winner = np.zeros((count, context_size, context_size, 3), dtype=np.uint8)
    context_runner = np.zeros_like(context_winner)
    context_masks = np.zeros((count, 3, context_size, context_size), dtype=np.uint8)

    def copy_centered(source: np.ndarray, row: int, col: int, output: np.ndarray) -> None:
        context_half = context_size // 2
        row0, row1 = max(0, row - context_half), min(source.shape[0], row + context_half)
        col0, col1 = max(0, col - context_half), min(source.shape[1], col + context_half)
        out_row = row0 - (row - context_half)
        out_col = col0 - (col - context_half)
        values = source[row0:row1, col0:col1]
        if output.dtype == np.uint8 and values.dtype != np.uint8:
            values = np.clip(values, 0, 255).astype(np.uint8)
        output[out_row:out_row + values.shape[0], out_col:out_col + values.shape[1]] = values

    for output_index, item in enumerate(windows):
        if not isinstance(item, Mapping):
            raise ValueError("A displacement window record is invalid")
        row, col = int(item.get("y_px") or 0), int(item.get("x_px") or 0)
        if row < half or col < half or row + half > first.shape[0] or col + half > first.shape[1]:
            raise ValueError("A displacement evidence window falls outside the canvas")
        slices = (slice(row - half, row + half), slice(col - half, col + half))
        winner[output_index] = np.clip(first[slices], 0, 255).astype(np.uint8)
        runner[output_index] = np.clip(second[slices], 0, 255).astype(np.uint8)
        for mask_index, mask in enumerate(masks):
            mask_stack[output_index, mask_index] = mask[slices].astype(np.uint8)
        copy_centered(first, row, col, context_winner[output_index])
        copy_centered(second, row, col, context_runner[output_index])
        for mask_index, mask in enumerate(masks):
            copy_centered(mask, row, col, context_masks[output_index, mask_index])
        centers[output_index] = (row, col)
        statuses.append({
            "index": int(item.get("index", output_index)),
            "status": str(item.get("status") or "unknown"),
            "reason": item.get("reason"),
            "x_px": col,
            "y_px": row,
        })

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                winner_rgb=winner,
                runner_up_rgb=runner,
                masks=mask_stack,
                centers_yx=centers,
                winner_context_rgb=context_winner,
                runner_up_context_rgb=context_runner,
                context_masks=context_masks,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = {
        "schema": DISPLACEMENT_EVIDENCE_SCHEMA,
        "method_version": metrics.get("method_version"),
        "artifact": target.name,
        "artifact_sha256": digest,
        "window_count": count,
        "window_size_px": size,
        "context_size_px": context_size,
        "array_semantics": {
            "winner_rgb": "straight RGB uint8 selected source view",
            "runner_up_rgb": "straight RGB uint8 second-ranked source view",
            "masks_0": "final valid RGB",
            "masks_1": "runner-up source available",
            "masks_2": "projected footprint overlap of at least two views",
        },
        "windows": statuses,
    }
    manifest_path = target.with_suffix(".json")
    manifest_tmp = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex}.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)
    return {
        "schema": DISPLACEMENT_EVIDENCE_SCHEMA,
        "artifact": target.name,
        "manifest": manifest_path.name,
        "sha256": digest,
        "window_count": count,
        "context_size_px": context_size,
    }
