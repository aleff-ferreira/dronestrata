# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evidence-driven targeted acquisition plans for unresolved map gaps.

This module deliberately consumes an expected survey mask and a separately
measured support mask.  It cannot turn unsupported pixels into product data;
it only describes the minimum additional image geometry that could supply the
missing evidence on a later flight.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


INFILL_PLAN_SCHEMA = "dronestrata.targeted-infill-plan/v1"
INFILL_METHOD_VERSION = "2026-07-20.1"


@dataclass(frozen=True)
class AcquisitionEvidence:
    footprint_width_m: float
    footprint_height_m: float
    forward_overlap: float = 0.85
    side_overlap: float = 0.80
    requested_speed_mps: float = 4.0
    minimum_capture_interval_s: float = 2.0
    nominal_flight_time_min: float = 21.0
    battery_reserve_fraction: float = 0.25
    minimum_consensus_views: int = 3
    camera_name: str = "DJI Mini 5 Pro planning profile"
    camera_mode: str = "12 MP timed photo"
    provenance: str = "dataset-calibrated footprint and manufacturer capture constraints"

    def validate(self) -> None:
        for name in (
            "footprint_width_m",
            "footprint_height_m",
            "requested_speed_mps",
            "minimum_capture_interval_s",
            "nominal_flight_time_min",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("forward_overlap", "side_overlap", "battery_reserve_fraction"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if int(self.minimum_consensus_views) < 2:
            raise ValueError("minimum_consensus_views must be at least two")


@dataclass(frozen=True)
class AcquisitionAuthorization:
    """Deterministic proof that software recovery was exhausted first."""

    classification: str
    software_recovery_exhausted: bool
    evidence_sha256: str
    evidence_window_indexes: tuple[int, ...] = ()
    policy_version: str = "dronestrata.recovery-policy/2.0.0"

    def validate(self, *, alignment: bool = False) -> None:
        if self.classification != "acquisition_limited" or self.software_recovery_exhausted is not True:
            raise ValueError("Acquisition planning requires a verified acquisition-limited decision")
        if not re.fullmatch(r"[0-9a-f]{64}", self.evidence_sha256):
            raise ValueError("Acquisition planning requires a content-addressed evidence decision")
        if alignment and not self.evidence_window_indexes:
            raise ValueError("Alignment planning requires explicitly classified evidence-limited windows")


def _blocked_plan(
    *,
    plan_type: str,
    epsg: int,
    acquisition: AcquisitionEvidence,
    source_masks: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    return {
        "schema": INFILL_PLAN_SCHEMA,
        "method_version": INFILL_METHOD_VERSION,
        "status": "blocked_pending_acquisition_evidence",
        "plan_type": plan_type,
        "crs": {"epsg": int(epsg), "units": "metre"},
        "source_masks": source_masks,
        "acquisition_evidence": asdict(acquisition),
        "estimate": {},
        "components": [],
        "execution": {
            "automatic_aircraft_control": False,
            "exportable": False,
            "recommended_workflow": "complete_software_and_deficit_validation",
            "reason": reason,
        },
        "software_recovery_precondition": {
            "required": True,
            "satisfied": False,
            "message": reason,
        },
    }


def dominant_undirected_heading(points: Sequence[Sequence[float]]) -> float | None:
    """Estimate the dominant strip heading, treating reciprocal legs as equal."""

    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[0] < 2 or coordinates.shape[1] != 2:
        return None
    steps = np.diff(coordinates, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    valid = np.isfinite(steps).all(axis=1) & np.isfinite(lengths) & (lengths > 1.0)
    if not valid.any():
        return None
    angles = np.mod(np.degrees(np.arctan2(steps[valid, 1], steps[valid, 0])), 180.0)
    weights = lengths[valid]
    bins = np.linspace(0.0, 180.0, 37)
    histogram, _ = np.histogram(angles, bins=bins, weights=weights)
    mode = 0.5 * (bins[int(np.argmax(histogram))] + bins[int(np.argmax(histogram)) + 1])
    difference = np.abs(((angles - mode + 90.0) % 180.0) - 90.0)
    selected = difference <= 15.0
    if not selected.any():
        selected = np.ones_like(difference, dtype=bool)
    doubled = np.radians(2.0 * angles[selected])
    x = float(np.sum(np.cos(doubled) * weights[selected]))
    y = float(np.sum(np.sin(doubled) * weights[selected]))
    if abs(x) + abs(y) <= 1e-12:
        return float(mode)
    return float((0.5 * math.degrees(math.atan2(y, x))) % 180.0)


def plan_targeted_alignment_infill(
    risk_points: Sequence[dict[str, Any]],
    *,
    epsg: int,
    acquisition: AcquisitionEvidence,
    existing_flight_heading_deg: float,
    authorization: AcquisitionAuthorization | None = None,
) -> dict[str, Any]:
    """Cover fixed-domain QA failures with minimum perpendicular tie strips."""

    acquisition.validate()
    if int(epsg) < 2000:
        raise ValueError("Alignment infill planning requires a projected metric EPSG CRS")
    if not math.isfinite(existing_flight_heading_deg):
        raise ValueError("Existing flight heading must be finite")
    points: list[dict[str, Any]] = []
    for item in risk_points:
        x = item.get("projected_x")
        y = item.get("projected_y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            continue
        if not math.isfinite(float(x)) or not math.isfinite(float(y)):
            continue
        points.append({**item, "projected_x": float(x), "projected_y": float(y)})

    reason_counts = dict(sorted({
        reason: sum(str(item.get("reason") or "unknown") == reason for item in points)
        for reason in {str(item.get("reason") or "unknown") for item in points}
    }.items()))
    if points and authorization is None:
        return _blocked_plan(
            plan_type="fixed_domain_alignment_evidence",
            epsg=epsg,
            acquisition=acquisition,
            source_masks={
                "targeted_window_count": len(points),
                "material_component_count": 0,
                "target_reason_counts": reason_counts,
            },
            reason=(
                "Alignment ambiguity is not proof that more photographs are needed. Validate the preserved windows "
                "with an independent estimator and classify acquisition-limited windows before creating a route."
            ),
        )
    if authorization is not None:
        authorization.validate(alignment=True)
        allowed_indexes = set(int(value) for value in authorization.evidence_window_indexes)
        points = [
            item for item in points
            if isinstance(item.get("window_index"), int) and int(item["window_index"]) in allowed_indexes
        ]

    new_heading_deg = (float(existing_flight_heading_deg) + 90.0) % 180.0
    radians = math.radians(new_heading_deg)
    along = np.asarray([math.cos(radians), math.sin(radians)], dtype=np.float64)
    across = np.asarray([-along[1], along[0]], dtype=np.float64)
    trigger_spacing = max(0.5, acquisition.footprint_height_m * (1.0 - acquisition.forward_overlap))
    coverage_half_width = max(10.0, 0.40 * min(
        acquisition.footprint_width_m,
        acquisition.footprint_height_m,
    ))
    safe_speed = min(
        acquisition.requested_speed_mps,
        trigger_spacing / acquisition.minimum_capture_interval_s,
    )
    projected = np.asarray(
        [[item["projected_x"], item["projected_y"]] for item in points],
        dtype=np.float64,
    ) if points else np.empty((0, 2), dtype=np.float64)
    along_values = projected @ along if points else np.empty(0)
    across_values = projected @ across if points else np.empty(0)
    remaining = set(range(len(points)))
    components: list[dict[str, Any]] = []
    total_photos = 0
    total_distance_m = 0.0
    total_capture_time_min = 0.0
    tie_in_buffer = max(
        acquisition.minimum_consensus_views * trigger_spacing,
        0.35 * acquisition.footprint_height_m,
    )
    while remaining:
        first = min(remaining, key=lambda index: (float(across_values[index]), index))
        centre_across = float(across_values[first]) + coverage_half_width
        covered = sorted(
            index for index in remaining
            if abs(float(across_values[index]) - centre_across) <= coverage_half_width + 1e-9
        )
        if not covered:
            covered = [first]
        for index in covered:
            remaining.remove(index)
        start_along = float(min(along_values[index] for index in covered)) - tie_in_buffer
        end_along = float(max(along_values[index] for index in covered)) + tie_in_buffer
        start = along * start_along + across * centre_across
        end = along * end_along + across * centre_across
        line_length = max(0.0, end_along - start_along)
        photos = max(
            acquisition.minimum_consensus_views,
            int(math.ceil(line_length / trigger_spacing)) + 1,
        )
        capture_time_min = line_length / max(safe_speed, 0.1) / 60.0
        total_photos += photos
        total_distance_m += line_length
        total_capture_time_min += capture_time_min
        target_records = [points[index] for index in covered]
        xs = [item["projected_x"] for item in target_records]
        ys = [item["projected_y"] for item in target_records]
        components.append({
            "id": f"alignment-strip-{len(components) + 1:02d}",
            "classification": "fixed_domain_alignment_uncertainty",
            "target_window_count": len(covered),
            "target_reasons": dict(sorted({
                reason: sum(str(item.get("reason") or "unknown") == reason for item in target_records)
                for reason in {str(item.get("reason") or "unknown") for item in target_records}
            }.items())),
            "projected_bounds": [min(xs), min(ys), max(xs), max(ys)],
            "flight_lines_projected": [[start.tolist(), end.tolist()]],
            "capture": {
                "line_count": 1,
                "line_spacing_m": None,
                "trigger_spacing_m": trigger_spacing,
                "tie_in_buffer_m": tie_in_buffer,
                "photos_per_line": photos,
                "estimated_photos": photos,
                "estimated_distance_m": line_length,
                "recommended_speed_mps": safe_speed,
                "estimated_capture_time_min": capture_time_min,
                "line_heading_deg": new_heading_deg,
                "cross_track_evidence_width_m": 2.0 * coverage_half_width,
            },
            "target_windows": target_records,
        })

    usable_battery_min = acquisition.nominal_flight_time_min * (1.0 - acquisition.battery_reserve_fraction)
    battery_segments = (
        int(math.ceil(total_capture_time_min / max(usable_battery_min, 1.0)))
        if components else 0
    )
    reason_counts = dict(sorted({
        reason: sum(str(item.get("reason") or "unknown") == reason for item in points)
        for reason in {str(item.get("reason") or "unknown") for item in points}
    }.items()))
    return {
        "schema": INFILL_PLAN_SCHEMA,
        "method_version": INFILL_METHOD_VERSION,
        "status": "plan_required" if components else "not_required",
        "plan_type": "fixed_domain_alignment_evidence",
        "crs": {"epsg": int(epsg), "units": "metre"},
        "source_masks": {
            "targeted_window_count": len(points),
            "material_component_count": len(components),
            "target_reason_counts": reason_counts,
        },
        "acquisition_evidence": asdict(acquisition),
        "authorization": asdict(authorization) if authorization is not None else None,
        "existing_flight_heading_deg": float(existing_flight_heading_deg) % 180.0,
        "infill_heading_deg": new_heading_deg,
        "objective": (
            "Add the fewest perpendicular tie strips that cover every fixed-domain QA location lacking "
            "defensible alignment evidence, while retaining the accepted camera network as the tie reference."
        ),
        "estimate": {
            "additional_photos": total_photos,
            "flight_distance_m": total_distance_m,
            "capture_time_min": total_capture_time_min,
            "battery_segments": battery_segments,
            "usable_minutes_per_battery": usable_battery_min,
            "targeted_window_count": len(points),
        },
        "components": components,
        "execution": {
            "automatic_aircraft_control": False,
            "reason": (
                "Route geometry is planning evidence only. The pilot must verify terrain, canopy clearance, "
                "obstacles, airspace, weather, controller compatibility, and battery margins before export or flight."
            ),
            "recommended_workflow": "review_then_export_compatible_route",
        },
        "software_recovery_precondition": {
            "required": False,
            "satisfied": authorization is not None,
            "message": (
                "A content-addressed deterministic decision classified these exact windows as acquisition-limited."
            ),
        },
        "limitations": [
            "The estimate targets missing alignment evidence; it does not guarantee independent absolute accuracy.",
            "A field thumbnail and overlap check must confirm each planned strip before leaving the site.",
            "No terrain, obstacle, regulatory, or direct-aircraft-control authority is inferred.",
        ],
    }


def _component_records(
    missing: np.ndarray,
    footprint: np.ndarray,
    *,
    geotransform: Sequence[float],
) -> list[dict[str, Any]]:
    values = np.asarray(missing, dtype=bool) & np.asarray(footprint, dtype=bool)
    domain = np.asarray(footprint, dtype=bool)
    height, width = values.shape
    seen = np.zeros_like(values)
    gt = tuple(float(value) for value in geotransform)
    pixel_area_m2 = abs(gt[1] * gt[5])
    records: list[dict[str, Any]] = []
    for start_row, start_col in zip(*np.nonzero(values)):
        if seen[start_row, start_col]:
            continue
        stack = [(int(start_row), int(start_col))]
        seen[start_row, start_col] = True
        count = 0
        row_min = row_max = int(start_row)
        col_min = col_max = int(start_col)
        touches_boundary = False
        while stack:
            row, col = stack.pop()
            count += 1
            row_min, row_max = min(row_min, row), max(row_max, row)
            col_min, col_max = min(col_min, col), max(col_max, col)
            for next_row, next_col in (
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1),
            ):
                if not (0 <= next_row < height and 0 <= next_col < width):
                    touches_boundary = True
                    continue
                if not domain[next_row, next_col]:
                    touches_boundary = True
                    continue
                if values[next_row, next_col] and not seen[next_row, next_col]:
                    seen[next_row, next_col] = True
                    stack.append((next_row, next_col))

        x0 = gt[0] + col_min * gt[1]
        x1 = gt[0] + (col_max + 1) * gt[1]
        y0 = gt[3] + row_min * gt[5]
        y1 = gt[3] + (row_max + 1) * gt[5]
        records.append({
            "cell_count": count,
            "area_m2": count * pixel_area_m2,
            "classification": "footprint_edge_gap" if touches_boundary else "internal_gap",
            "pixel_bounds": [col_min, row_min, col_max + 1, row_max + 1],
            "projected_bounds": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
        })
    records.sort(key=lambda item: (-float(item["area_m2"]), item["projected_bounds"]))
    return records


def _component_flight_lines(
    bounds: Sequence[float],
    evidence: AcquisitionEvidence,
) -> tuple[list[list[list[float]]], dict[str, float | int]]:
    xmin, ymin, xmax, ymax = (float(value) for value in bounds)
    width = max(0.0, xmax - xmin)
    height = max(0.0, ymax - ymin)
    horizontal = width >= height
    long_extent = width if horizontal else height
    short_extent = height if horizontal else width
    footprint_along = evidence.footprint_height_m
    footprint_across = evidence.footprint_width_m
    trigger_spacing = max(0.5, footprint_along * (1.0 - evidence.forward_overlap))
    line_spacing = max(0.5, footprint_across * (1.0 - evidence.side_overlap))
    # At least two adjacent strips keep every target tied laterally into the
    # accepted model; along-track overlap supplies the third or later views.
    line_count = max(2, int(math.ceil(short_extent / line_spacing)) + 1)
    tie_in_buffer = max(
        evidence.minimum_consensus_views * trigger_spacing,
        0.25 * footprint_along,
    )
    line_length = long_extent + 2.0 * tie_in_buffer
    photos_per_line = max(
        evidence.minimum_consensus_views,
        int(math.ceil(line_length / trigger_spacing)) + 1,
    )
    safe_speed = min(
        evidence.requested_speed_mps,
        trigger_spacing / evidence.minimum_capture_interval_s,
    )
    offsets = np.linspace(-0.5 * short_extent, 0.5 * short_extent, line_count)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    lines: list[list[list[float]]] = []
    for index, offset in enumerate(offsets):
        if horizontal:
            line = [[xmin - tie_in_buffer, cy + float(offset)], [xmax + tie_in_buffer, cy + float(offset)]]
        else:
            line = [[cx + float(offset), ymin - tie_in_buffer], [cx + float(offset), ymax + tie_in_buffer]]
        if index % 2:
            line.reverse()
        lines.append(line)
    connection_distance = max(0, line_count - 1) * line_spacing
    distance_m = line_count * line_length + connection_distance
    return lines, {
        "line_count": line_count,
        "line_spacing_m": line_spacing,
        "trigger_spacing_m": trigger_spacing,
        "tie_in_buffer_m": tie_in_buffer,
        "photos_per_line": photos_per_line,
        "estimated_photos": photos_per_line * line_count,
        "estimated_distance_m": distance_m,
        "recommended_speed_mps": safe_speed,
        "estimated_capture_time_min": distance_m / max(safe_speed, 0.1) / 60.0,
    }


def plan_targeted_infill(
    supported: np.ndarray,
    expected_footprint: np.ndarray,
    *,
    geotransform: Sequence[float],
    epsg: int,
    acquisition: AcquisitionEvidence,
    minimum_component_area_m2: float = 25.0,
    maximum_components: int = 24,
    authorization: AcquisitionAuthorization | None = None,
) -> dict[str, Any]:
    """Return a minimal multi-view plan for material unresolved support gaps."""

    acquisition.validate()
    support = np.asarray(supported, dtype=bool)
    expected = np.asarray(expected_footprint, dtype=bool)
    if support.ndim != 2 or support.shape != expected.shape or support.size == 0:
        raise ValueError("Support and expected-footprint masks must be one shared non-empty 2D grid")
    gt = tuple(float(value) for value in geotransform)
    if len(gt) != 6 or gt[2] != 0 or gt[4] != 0 or gt[1] <= 0 or gt[5] >= 0:
        raise ValueError("Infill planning requires a north-up projected geotransform")
    if int(epsg) < 2000:
        raise ValueError("Infill planning requires a projected metric EPSG CRS")
    if not math.isfinite(minimum_component_area_m2) or minimum_component_area_m2 < 0:
        raise ValueError("minimum_component_area_m2 must be finite and non-negative")

    missing = expected & ~support
    expected_count = int(expected.sum())
    missing_count = int(missing.sum())
    all_components = _component_records(missing, expected, geotransform=gt)
    material = [
        component for component in all_components
        if float(component["area_m2"]) >= minimum_component_area_m2
    ][:max(1, int(maximum_components))]
    if material and authorization is None:
        return _blocked_plan(
            plan_type="surface_support_gaps",
            epsg=epsg,
            acquisition=acquisition,
            source_masks={
                "expected_footprint_cells": expected_count,
                "supported_cells": int((support & expected).sum()),
                "unsupported_cells": missing_count,
                "unsupported_fraction": missing_count / max(1, expected_count),
                "material_component_count": len(material),
                "all_component_count": len(all_components),
            },
            reason=(
                "A support gap is not yet an acquisition diagnosis. Verify saved depths, fusion, raster alignment, "
                "and a content-addressed cell-level deficit classification before creating a flight route."
            ),
        )
    if authorization is not None:
        authorization.validate()
    component_plans: list[dict[str, Any]] = []
    total_photos = 0
    total_distance_m = 0.0
    total_capture_time_min = 0.0
    for index, component in enumerate(material, start=1):
        lines, estimate = _component_flight_lines(component["projected_bounds"], acquisition)
        total_photos += int(estimate["estimated_photos"])
        total_distance_m += float(estimate["estimated_distance_m"])
        total_capture_time_min += float(estimate["estimated_capture_time_min"])
        component_plans.append({
            "id": f"gap-{index:02d}",
            **component,
            "flight_lines_projected": lines,
            "capture": estimate,
        })

    usable_battery_min = acquisition.nominal_flight_time_min * (1.0 - acquisition.battery_reserve_fraction)
    battery_segments = (
        int(math.ceil(total_capture_time_min / max(usable_battery_min, 1.0)))
        if component_plans else 0
    )
    planned_area_m2 = sum(float(component["area_m2"]) for component in material)
    unplanned_small_gap_area_m2 = max(
        0.0,
        sum(float(component["area_m2"]) for component in all_components) - planned_area_m2,
    )
    return {
        "schema": INFILL_PLAN_SCHEMA,
        "method_version": INFILL_METHOD_VERSION,
        "status": "plan_required" if component_plans else "not_required",
        "crs": {"epsg": int(epsg), "units": "metre"},
        "source_masks": {
            "expected_footprint_cells": expected_count,
            "supported_cells": int((support & expected).sum()),
            "unsupported_cells": missing_count,
            "unsupported_fraction": missing_count / max(1, expected_count),
            "material_component_count": len(component_plans),
            "all_component_count": len(all_components),
            "planned_gap_area_m2": planned_area_m2,
            "unplanned_small_or_capped_gap_area_m2": unplanned_small_gap_area_m2,
        },
        "acquisition_evidence": asdict(acquisition),
        "authorization": asdict(authorization) if authorization is not None else None,
        "objective": (
            "Acquire the smallest targeted set that supplies at least three overlapping views across each "
            "material unsupported region while tying every strip into the existing reconstruction."
        ),
        "estimate": {
            "additional_photos": total_photos,
            "flight_distance_m": total_distance_m,
            "capture_time_min": total_capture_time_min,
            "battery_segments": battery_segments,
            "usable_minutes_per_battery": usable_battery_min,
            "potential_support_gain_fraction": planned_area_m2 / max(
                abs(gt[1] * gt[5]),
                expected_count * abs(gt[1] * gt[5]),
            ),
        },
        "components": component_plans,
        "execution": {
            "automatic_aircraft_control": False,
            "reason": (
                "Route geometry is planning evidence only. The pilot must verify terrain, canopy clearance, "
                "obstacles, airspace, weather, controller compatibility, and battery margins before export or flight."
            ),
            "recommended_workflow": "review_then_export_compatible_route",
        },
        "limitations": [
            "Predicted recovery is not a guarantee; field thumbnail and overlap validation must pass before leaving the site.",
            "No terrain or obstacle model is inferred from unsupported pixels.",
            "The plan never authorizes flight outside the operator's requested area or legal operating constraints.",
        ],
    }
