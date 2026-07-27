# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from dronestrata.infill_planning import (
    AcquisitionAuthorization,
    AcquisitionEvidence,
    dominant_undirected_heading,
    plan_targeted_alignment_infill,
    plan_targeted_infill,
)


def _evidence() -> AcquisitionEvidence:
    return AcquisitionEvidence(
        footprint_width_m=100.0,
        footprint_height_m=75.0,
        forward_overlap=0.85,
        side_overlap=0.80,
        requested_speed_mps=6.0,
        minimum_capture_interval_s=2.0,
        nominal_flight_time_min=21.0,
        battery_reserve_fraction=0.25,
    )


def _authorization(*indexes: int) -> AcquisitionAuthorization:
    return AcquisitionAuthorization(
        classification="acquisition_limited",
        software_recovery_exhausted=True,
        evidence_sha256="a" * 64,
        evidence_window_indexes=tuple(indexes),
    )


def test_targeted_plan_separates_edge_and_internal_gaps_and_limits_speed() -> None:
    expected = np.ones((100, 120), dtype=bool)
    supported = expected.copy()
    supported[30:70, :20] = False
    supported[45:65, 55:75] = False

    plan = plan_targeted_infill(
        supported,
        expected,
        geotransform=(442_000.0, 0.5, 0.0, 9_111_100.0, 0.0, -0.5),
        epsg=32720,
        acquisition=_evidence(),
        minimum_component_area_m2=25.0,
        authorization=_authorization(),
    )

    assert plan["status"] == "plan_required"
    assert plan["source_masks"]["material_component_count"] == 2
    assert {item["classification"] for item in plan["components"]} == {
        "footprint_edge_gap",
        "internal_gap",
    }
    assert plan["estimate"]["additional_photos"] > 0
    assert plan["estimate"]["battery_segments"] >= 1
    for component in plan["components"]:
        capture = component["capture"]
        assert capture["line_count"] >= 2
        assert capture["recommended_speed_mps"] <= capture["trigger_spacing_m"] / 2.0 + 1e-9
        assert len(component["flight_lines_projected"]) == capture["line_count"]


def test_small_noise_is_reported_but_does_not_create_a_reflight_route() -> None:
    expected = np.ones((80, 80), dtype=bool)
    supported = expected.copy()
    supported[40:42, 40:42] = False

    plan = plan_targeted_infill(
        supported,
        expected,
        geotransform=(0.0, 0.5, 0.0, 40.0, 0.0, -0.5),
        epsg=32720,
        acquisition=_evidence(),
        minimum_component_area_m2=25.0,
    )

    assert plan["status"] == "not_required"
    assert plan["estimate"]["additional_photos"] == 0
    assert plan["source_masks"]["unsupported_cells"] == 4
    assert plan["source_masks"]["unplanned_small_or_capped_gap_area_m2"] == pytest.approx(1.0)


def test_complete_support_never_recommends_more_images() -> None:
    expected = np.ones((32, 32), dtype=bool)

    plan = plan_targeted_infill(
        expected,
        expected,
        geotransform=(0.0, 1.0, 0.0, 32.0, 0.0, -1.0),
        epsg=32720,
        acquisition=_evidence(),
    )

    assert plan["status"] == "not_required"
    assert plan["components"] == []
    assert plan["estimate"]["battery_segments"] == 0


def test_alignment_infill_uses_perpendicular_minimum_strips() -> None:
    points = [
        {"window_index": index, "projected_x": 442_000.0 + x, "projected_y": 9_111_000.0 + y, "reason": reason}
        for index, (x, y, reason) in enumerate((
            (0, 0, "ambiguous_repeated_texture"),
            (40, 5, "ambiguous_repeated_texture"),
            (80, 10, "missing_rgb"),
            (10, 90, "ambiguous_repeated_texture"),
        ))
    ]

    plan = plan_targeted_alignment_infill(
        points,
        epsg=32720,
        acquisition=_evidence(),
        existing_flight_heading_deg=90.0,
        authorization=_authorization(0, 1, 2, 3),
    )

    assert plan["status"] == "plan_required"
    assert plan["plan_type"] == "fixed_domain_alignment_evidence"
    assert plan["infill_heading_deg"] == pytest.approx(0.0)
    assert plan["source_masks"]["targeted_window_count"] == 4
    assert plan["source_masks"]["target_reason_counts"]["missing_rgb"] == 1
    assert sum(item["target_window_count"] for item in plan["components"]) == 4
    assert plan["estimate"]["additional_photos"] > 0
    assert plan["software_recovery_precondition"]["satisfied"] is True
    assert plan["execution"]["automatic_aircraft_control"] is False


def test_material_gap_is_not_a_flight_plan_without_acquisition_evidence() -> None:
    expected = np.ones((80, 80), dtype=bool)
    supported = expected.copy()
    supported[20:60, 25:55] = False

    plan = plan_targeted_infill(
        supported,
        expected,
        geotransform=(0.0, 1.0, 0.0, 80.0, 0.0, -1.0),
        epsg=32720,
        acquisition=_evidence(),
    )

    assert plan["status"] == "blocked_pending_acquisition_evidence"
    assert plan["components"] == []
    assert plan["estimate"] == {}
    assert plan["execution"]["exportable"] is False


def test_dominant_heading_treats_reciprocal_flight_legs_as_one_direction() -> None:
    heading = dominant_undirected_heading([
        (0.0, 0.0),
        (100.0, 2.0),
        (100.0, 12.0),
        (0.0, 10.0),
        (0.0, 20.0),
        (100.0, 22.0),
    ])

    assert heading is not None
    assert min(abs(heading), abs(heading - 180.0)) < 3.0


@pytest.mark.parametrize(
    "geotransform",
    [
        (0.0, -1.0, 0.0, 1.0, 0.0, -1.0),
        (0.0, 1.0, 0.1, 1.0, 0.0, -1.0),
    ],
)
def test_planner_rejects_non_metric_or_rotated_grid(geotransform: tuple[float, ...]) -> None:
    mask = np.ones((8, 8), dtype=bool)
    with pytest.raises(ValueError, match="north-up"):
        plan_targeted_infill(
            mask,
            mask,
            geotransform=geotransform,
            epsg=32720,
            acquisition=_evidence(),
        )
