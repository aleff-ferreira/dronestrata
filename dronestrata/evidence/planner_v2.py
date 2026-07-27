# SPDX-License-Identifier: AGPL-3.0-or-later
"""Corrective flight planner v2: oriented strips with calibrated predicted gain.

The v1 planner covers each deficit component's bounding box with a lawnmower
pattern; the calibration corpus proved that a single missing flight strip
shatters into ~24 components and v1 then prescribes ~70x the ground-truth
minimum. v2 merges nearby components into deficit clusters, fits each
cluster's principal axis, and proposes flight lines along it — recovering the
"re-fly one line through the gap" answer the withheld-strip experiments
established as ground truth. Every line is extended into supported terrain so
the new photos tie into well-textured accepted geometry, and every predicted
gain carries the run-variance floor as its minimum uncertainty.

Only evidence-limited deficits are planned. The planner refuses metric-,
control-, and scene-limited deficits by design and reports their honest
remedies instead.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Mapping, Sequence

import numpy as np

from ..infill_planning import AcquisitionAuthorization, AcquisitionEvidence, plan_targeted_infill


CORRECTIVE_PLAN_SCHEMA = "dronestrata.corrective-plan/v2"
PLANNER_VERSION = "2026-07-20.1"
_CALIBRATION_BASIS = (
    "Withheld-strip corpus 2026-07-18 (103-image Mini 5 Pro forest survey): "
    "restoring a withheld strip recovers its own deficit by construction; the "
    "repeat-fusion variance floor bounds every interval from below."
)


def _cluster_deficits(deficit: np.ndarray, merge_cells: int) -> list[np.ndarray]:
    """Connected components after dilation, returned as boolean masks."""

    grown = deficit.copy()
    for _ in range(max(0, int(merge_cells))):
        padded = grown.copy()
        padded[1:, :] |= grown[:-1, :]
        padded[:-1, :] |= grown[1:, :]
        padded[:, 1:] |= grown[:, :-1]
        padded[:, :-1] |= grown[:, 1:]
        grown = padded
    labels = np.zeros(deficit.shape, dtype=np.int32)
    current = 0
    for row, col in zip(*np.nonzero(grown)):
        if labels[row, col]:
            continue
        current += 1
        stack = [(int(row), int(col))]
        labels[row, col] = current
        while stack:
            r, c = stack.pop()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < deficit.shape[0] and 0 <= nc < deficit.shape[1]:
                    if grown[nr, nc] and not labels[nr, nc]:
                        labels[nr, nc] = current
                        stack.append((nr, nc))
    return [
        (labels == index) & deficit
        for index in range(1, current + 1)
        if ((labels == index) & deficit).any()
    ]


def _density_filter(deficit: np.ndarray, *, window: int = 7, minimum_fraction: float = 0.3) -> np.ndarray:
    """Keep deficit cells in locally dense regions; scattered consensus noise
    would otherwise bridge unrelated clusters and inflate their extents."""

    values = deficit.astype(np.float64)
    padded = np.zeros((values.shape[0] + 1, values.shape[1] + 1))
    padded[1:, 1:] = np.cumsum(np.cumsum(values, axis=0), axis=1)
    half = window // 2
    rows, cols = values.shape
    r0 = np.clip(np.arange(rows) - half, 0, rows)
    r1 = np.clip(np.arange(rows) + half + 1, 0, rows)
    c0 = np.clip(np.arange(cols) - half, 0, cols)
    c1 = np.clip(np.arange(cols) + half + 1, 0, cols)
    sums = (
        padded[np.ix_(r1, c1)] - padded[np.ix_(r0, c1)]
        - padded[np.ix_(r1, c0)] + padded[np.ix_(r0, c0)]
    )
    areas = (r1 - r0)[:, None] * (c1 - c0)[None, :]
    return deficit & (sums / np.maximum(areas, 1) >= minimum_fraction)


def _principal_axis(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.column_stack([xs, ys]).astype(np.float64)
    centered = points - points.mean(axis=0)
    covariance = centered.T @ centered / max(1, len(points) - 1)
    values, vectors = np.linalg.eigh(covariance)
    major = vectors[:, int(np.argmax(values))]
    return major / np.linalg.norm(major), points.mean(axis=0)


def plan_corrective_flight(
    supported: np.ndarray,
    expected_footprint: np.ndarray,
    *,
    geotransform: Sequence[float],
    epsg: int,
    acquisition: AcquisitionEvidence,
    merge_cells: int = 8,
    minimum_cluster_area_m2: float = 50.0,
    maximum_clusters: int = 12,
    variance_floor_fraction: float = 0.02,
    added_view_spacing_fraction: float = 0.6,
    density_window_cells: int = 7,
    density_minimum_fraction: float = 0.3,
    dsm: np.ndarray | None = None,
    include_v1_comparison: bool = True,
    original_capture_dates: Sequence[str] = (),
    maximum_epoch_gap_days: int = 14,
    authorization: AcquisitionAuthorization | None = None,
) -> dict[str, Any]:
    """Plan oriented corrective strips over evidence-limited support deficits."""

    acquisition.validate()
    support = np.asarray(supported, dtype=bool)
    expected = np.asarray(expected_footprint, dtype=bool)
    if support.shape != expected.shape or support.ndim != 2 or support.size == 0:
        raise ValueError("Support and expected-footprint masks must share one non-empty 2D grid")
    gt = tuple(float(value) for value in geotransform)
    if len(gt) != 6 or gt[2] != 0 or gt[4] != 0 or gt[1] <= 0 or gt[5] >= 0:
        raise ValueError("Corrective planning requires a north-up projected geotransform")
    if int(epsg) < 2000:
        raise ValueError("Corrective planning requires a projected metric EPSG CRS")

    cell_m = gt[1]
    pixel_area = abs(gt[1] * gt[5])
    deficit = expected & ~support
    expected_count = int(expected.sum())
    dense_deficit = _density_filter(
        deficit, window=density_window_cells, minimum_fraction=density_minimum_fraction
    )
    clusters = [
        mask for mask in _cluster_deficits(dense_deficit, merge_cells)
        if mask.sum() * pixel_area >= minimum_cluster_area_m2
    ]
    clusters.sort(key=lambda mask: -int(mask.sum()))
    dropped_clusters = max(0, len(clusters) - maximum_clusters)
    clusters = clusters[:maximum_clusters]
    if clusters and authorization is None:
        return {
            "schema": CORRECTIVE_PLAN_SCHEMA,
            "planner_version": PLANNER_VERSION,
            "status": "blocked_pending_acquisition_evidence",
            "crs": {"epsg": int(epsg), "units": "metre"},
            "deficit": {
                "expected_cell_count": expected_count,
                "deficit_cell_count": int(deficit.sum()),
                "dense_deficit_cell_count": int(dense_deficit.sum()),
                "scattered_cell_count": int(deficit.sum() - dense_deficit.sum()),
                "clustered_cell_count": int(sum(int(mask.sum()) for mask in clusters)),
                "clusters_planned": 0,
                "clusters_dropped_by_cap": dropped_clusters,
            },
            "estimate": {},
            "components": [],
            "execution": {
                "automatic_aircraft_control": False,
                "exportable": False,
                "recommended_workflow": "complete_software_and_deficit_validation",
                "reason": (
                    "The deficit mask has not been bound to an acquisition-limited decision after software recovery."
                ),
            },
        }
    if authorization is not None:
        authorization.validate()

    trigger_spacing = max(0.5, acquisition.footprint_height_m * (1.0 - acquisition.forward_overlap))
    # Corrective lines add views to cells that already have partial coverage;
    # full-survey side overlap is not required. Spacing at a footprint fraction
    # still gives every covered cell several new along-track views.
    line_spacing = max(0.5, acquisition.footprint_width_m * added_view_spacing_fraction)
    coverage_half_width = 0.5 * acquisition.footprint_width_m
    tie_in = max(
        acquisition.minimum_consensus_views * trigger_spacing,
        0.35 * acquisition.footprint_height_m,
    )
    safe_speed = min(
        acquisition.requested_speed_mps,
        trigger_spacing / acquisition.minimum_capture_interval_s,
    )

    components: list[dict[str, Any]] = []
    total_photos = 0
    total_distance = 0.0
    total_minutes = 0.0
    covered = np.zeros(deficit.shape, dtype=bool)
    rows_grid, cols_grid = np.mgrid[0 : deficit.shape[0], 0 : deficit.shape[1]]
    for index, mask in enumerate(clusters, start=1):
        rows, cols = np.nonzero(mask)
        xs = gt[0] + (cols + 0.5) * gt[1]
        ys = gt[3] + (rows + 0.5) * gt[5]
        axis, centroid = _principal_axis(xs, ys)
        along = np.column_stack([xs, ys]) @ axis
        across_axis = np.asarray([-axis[1], axis[0]])
        across = np.column_stack([xs, ys]) @ across_axis
        along_lo, along_hi = float(along.min()) - tie_in, float(along.max()) + tie_in
        across_lo, across_hi = float(across.min()), float(across.max())
        width = max(0.0, across_hi - across_lo)
        line_count = max(1, int(math.ceil(width / line_spacing)))
        offsets = (
            np.linspace(across_lo + 0.5 * width / line_count,
                        across_hi - 0.5 * width / line_count, line_count)
            if line_count > 1 else np.asarray([0.5 * (across_lo + across_hi)])
        )
        line_length = along_hi - along_lo
        photos_per_line = max(
            acquisition.minimum_consensus_views,
            int(math.ceil(line_length / trigger_spacing)) + 1,
        )
        lines = []
        for line_index, offset in enumerate(offsets):
            start = axis * along_lo + across_axis * float(offset)
            end = axis * along_hi + across_axis * float(offset)
            if line_index % 2:
                start, end = end, start
            lines.append([start.tolist(), end.tolist()])

        cell_xs = gt[0] + (cols_grid + 0.5) * gt[1]
        cell_ys = gt[3] + (rows_grid + 0.5) * gt[5]
        cell_across = cell_xs * across_axis[0] + cell_ys * across_axis[1]
        cell_along = cell_xs * axis[0] + cell_ys * axis[1]
        near_line = np.zeros(deficit.shape, dtype=bool)
        for offset in offsets:
            near_line |= np.abs(cell_across - float(offset)) <= coverage_half_width
        near_line &= (cell_along >= along_lo) & (cell_along <= along_hi)
        cluster_covered = mask & near_line
        covered |= cluster_covered

        clearance = {"status": "not_checked"}
        if dsm is not None and np.asarray(dsm).shape == deficit.shape:
            corridor = np.asarray(dsm, dtype=np.float64)[near_line]
            finite = corridor[np.isfinite(corridor) & (corridor > -9000)]
            if finite.size:
                clearance = {
                    "status": "measured",
                    "corridor_max_surface_m": float(finite.max()),
                    "corridor_p95_surface_m": float(np.percentile(finite, 95)),
                }

        distance = line_count * line_length + max(0, line_count - 1) * line_spacing
        minutes = distance / max(safe_speed, 0.1) / 60.0
        photos = photos_per_line * line_count
        total_photos += photos
        total_distance += distance
        total_minutes += minutes
        components.append({
            "id": f"cluster-{index:02d}",
            "deficit_cell_count": int(mask.sum()),
            "deficit_area_m2": float(mask.sum() * pixel_area),
            "axis_heading_deg": float(math.degrees(math.atan2(axis[1], axis[0])) % 180.0),
            "flight_lines_projected": lines,
            "capture": {
                "line_count": line_count,
                "line_spacing_m": line_spacing if line_count > 1 else None,
                "trigger_spacing_m": trigger_spacing,
                "tie_in_buffer_m": tie_in,
                "photos_per_line": photos_per_line,
                "estimated_photos": photos,
                "estimated_distance_m": distance,
                "recommended_speed_mps": safe_speed,
                "estimated_capture_time_min": minutes,
            },
            "predicted_gain": {
                "covered_deficit_cell_count": int(cluster_covered.sum()),
                "covered_fraction_of_cluster": float(cluster_covered.sum() / max(1, mask.sum())),
                "support_gain_fraction_of_expected": float(cluster_covered.sum() / max(1, expected_count)),
                "interval_fraction": float(variance_floor_fraction),
            },
            "terrain_clearance": clearance,
        })

    usable_battery = acquisition.nominal_flight_time_min * (1.0 - acquisition.battery_reserve_fraction)
    result: dict[str, Any] = {
        "schema": CORRECTIVE_PLAN_SCHEMA,
        "planner_version": PLANNER_VERSION,
        "status": "plan_required" if components else "not_required",
        "crs": {"epsg": int(epsg), "units": "metre"},
        "deficit": {
            "expected_cell_count": expected_count,
            "deficit_cell_count": int(deficit.sum()),
            "dense_deficit_cell_count": int(dense_deficit.sum()),
            "scattered_cell_count": int(deficit.sum() - dense_deficit.sum()),
            "clustered_cell_count": int(sum(int(mask.sum()) for mask in clusters)),
            "clusters_planned": len(components),
            "clusters_dropped_by_cap": dropped_clusters,
        },
        "acquisition_evidence": {
            "camera_name": acquisition.camera_name,
            "camera_mode": acquisition.camera_mode,
            "provenance": acquisition.provenance,
        },
        "authorization": asdict(authorization) if authorization is not None else None,
        "estimate": {
            "additional_photos": total_photos,
            "flight_distance_m": total_distance,
            "capture_time_min": total_minutes,
            "battery_segments": int(math.ceil(total_minutes / max(usable_battery, 1.0))) if components else 0,
            "predicted_deficit_coverage_fraction": float(covered.sum() / max(1, dense_deficit.sum())),
            "predicted_support_gain_fraction_of_expected": float(covered.sum() / max(1, expected_count)),
            "gain_interval_fraction": float(variance_floor_fraction),
        },
        "calibration_basis": _CALIBRATION_BASIS,
        "acquisition_epoch": {
            "original_capture_dates": sorted(set(str(item)[:10] for item in original_capture_dates))[:8],
            "maximum_epoch_gap_days": int(maximum_epoch_gap_days),
            "clause": (
                "A corrective flight more than "
                f"{int(maximum_epoch_gap_days)} days after the original capture merges evidence "
                "across scene states (growth, moisture, shadows); the merged product must be "
                "delivered as qualified with its capture-date range stated."
            ),
        },
        "registration_anchor": (
            f"Every line extends {tie_in:.1f} m beyond the deficit into supported terrain so new "
            "photos tie into accepted geometry; the existing camera network remains the reference."
        ),
        "components": components,
        "execution": {
            "automatic_aircraft_control": False,
            "reason": (
                "Route geometry is planning evidence only. The pilot must verify terrain, canopy "
                "clearance, obstacles, airspace, weather, controller compatibility, and battery "
                "margins before export or flight."
            ),
            "recommended_workflow": "review_then_export_compatible_route",
        },
        "limitations": [
            "Only evidence-limited deficits are planned; metric-, control-, and scene-limited deficits keep their honest remedies.",
            "Predicted gain is calibrated on withheld-strip experiments of this dataset class; it is a bounded expectation, not a guarantee.",
            "Absolute accuracy still requires ground control regardless of this plan.",
        ],
    }
    if include_v1_comparison:
        try:
            v1 = plan_targeted_infill(
                support,
                expected,
                geotransform=gt,
                epsg=int(epsg),
                acquisition=acquisition,
                authorization=authorization,
            )
            result["v1_comparison"] = {
                "additional_photos": (v1.get("estimate") or {}).get("additional_photos"),
                "capture_time_min": (v1.get("estimate") or {}).get("capture_time_min"),
                "material_component_count": (v1.get("source_masks") or {}).get("material_component_count"),
            }
        except (ValueError, RuntimeError) as exc:
            result["v1_comparison"] = {"error": str(exc)}
    return result
