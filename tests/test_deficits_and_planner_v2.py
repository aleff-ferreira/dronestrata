# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from dronestrata.evidence.deficits import (
    CONTROL_LIMITED,
    EVIDENCE_LIMITED,
    METRIC_LIMITED,
    SCENE_LIMITED,
    classify_deficits,
    classify_window,
    recommend_checkpoint_positions,
)
from dronestrata.evidence.planner_v2 import plan_corrective_flight
from dronestrata.infill_planning import AcquisitionAuthorization, AcquisitionEvidence


def test_window_classes_follow_measured_rejection_reasons() -> None:
    assert classify_window({"reason": "missing_rgb", "status": "rejected"})["deficit_class"] == EVIDENCE_LIMITED
    assert classify_window({"reason": "ambiguous_repeated_texture", "status": "rejected"})["deficit_class"] == METRIC_LIMITED
    scene = classify_window(
        {"reason": "ambiguous_repeated_texture", "status": "rejected"},
        geometric_spatial_risk=True,
    )
    assert scene["deficit_class"] == SCENE_LIMITED


def test_absolute_accuracy_is_control_limited_without_ground_control() -> None:
    result = classify_deficits(contract={"qa": {"failures": []}}, has_ground_control=False)
    codes = {item["code"]: item for item in result["contract_failures"]}
    assert codes["absolute_accuracy_unvalidated"]["deficit_class"] == CONTROL_LIMITED
    with_control = classify_deficits(contract={"qa": {"failures": []}}, has_ground_control=True)
    assert not with_control["contract_failures"]


def test_plannable_windows_are_only_evidence_limited() -> None:
    windows = [
        {"index": 1, "status": "rejected", "reason": "missing_rgb"},
        {"index": 2, "status": "rejected", "reason": "ambiguous_repeated_texture"},
        {"index": 3, "status": "measured"},
    ]
    result = classify_deficits(displacement_windows=windows)
    assert result["plannable_window_indexes"] == [1]


def test_checkpoint_recommendations_sit_on_expected_ground() -> None:
    expected = np.zeros((20, 20), dtype=bool)
    expected[5:15, 5:15] = True
    gt = (100.0, 1.0, 0.0, 200.0, 0.0, -1.0)
    points = recommend_checkpoint_positions(expected, geotransform=gt, count=5)
    assert len(points) == 5
    for point in points:
        col = int((point["projected_x"] - gt[0]) / gt[1])
        row = int((point["projected_y"] - gt[3]) / gt[5])
        assert expected[row, col]


def _acquisition() -> AcquisitionEvidence:
    return AcquisitionEvidence(footprint_width_m=40.0, footprint_height_m=30.0)


def _authorization() -> AcquisitionAuthorization:
    return AcquisitionAuthorization(
        classification="acquisition_limited",
        software_recovery_exhausted=True,
        evidence_sha256="b" * 64,
    )


def test_planner_v2_recovers_a_strip_shaped_deficit_with_one_line() -> None:
    expected = np.ones((200, 200), dtype=bool)
    supported = expected.copy()
    supported[:, 90:110] = False  # 20-cell-wide corridor, full height
    gt = (0.0, 1.0, 0.0, 200.0, 0.0, -1.0)
    plan = plan_corrective_flight(
        supported, expected, geotransform=gt, epsg=32720,
        acquisition=_acquisition(), include_v1_comparison=True,
        authorization=_authorization(),
    )
    assert plan["status"] == "plan_required"
    assert plan["deficit"]["clusters_planned"] == 1
    cluster = plan["components"][0]
    assert cluster["capture"]["line_count"] == 1
    assert 85 <= cluster["axis_heading_deg"] <= 95
    assert plan["estimate"]["predicted_deficit_coverage_fraction"] > 0.95
    v1 = plan["v1_comparison"]["additional_photos"]
    assert plan["estimate"]["additional_photos"] < v1


def test_planner_v2_ignores_scattered_noise_cells() -> None:
    expected = np.ones((120, 120), dtype=bool)
    supported = expected.copy()
    rng = np.random.default_rng(3)
    noise = rng.random(expected.shape) < 0.02
    supported[noise] = False
    plan = plan_corrective_flight(
        supported, expected, geotransform=(0.0, 1.0, 0.0, 120.0, 0.0, -1.0),
        epsg=32720, acquisition=_acquisition(), include_v1_comparison=False,
    )
    assert plan["status"] == "not_required"
    assert plan["deficit"]["scattered_cell_count"] > 0


def test_planner_v2_records_epoch_clause_and_refusal_surface() -> None:
    expected = np.ones((60, 60), dtype=bool)
    supported = expected.copy()
    supported[10:50, 20:32] = False
    plan = plan_corrective_flight(
        supported, expected, geotransform=(0.0, 1.0, 0.0, 60.0, 0.0, -1.0),
        epsg=32720, acquisition=_acquisition(), include_v1_comparison=False,
        original_capture_dates=["2026-05-02T09:29:11", "2026-05-02T09:41:02"],
        authorization=_authorization(),
    )
    assert plan["acquisition_epoch"]["original_capture_dates"] == ["2026-05-02"]
    assert "qualified" in plan["acquisition_epoch"]["clause"]
    assert any("evidence-limited" in item for item in plan["limitations"])
    assert plan["execution"]["automatic_aircraft_control"] is False


def test_planner_v2_rejects_geographic_nonsense() -> None:
    expected = np.ones((10, 10), dtype=bool)
    with pytest.raises(ValueError, match="projected metric"):
        plan_corrective_flight(
            expected, expected, geotransform=(0.0, 1.0, 0.0, 10.0, 0.0, -1.0),
            epsg=999, acquisition=_acquisition(),
        )


def test_planner_v2_does_not_export_an_unclassified_deficit() -> None:
    expected = np.ones((80, 80), dtype=bool)
    supported = expected.copy()
    supported[:, 35:45] = False

    plan = plan_corrective_flight(
        supported,
        expected,
        geotransform=(0.0, 1.0, 0.0, 80.0, 0.0, -1.0),
        epsg=32720,
        acquisition=_acquisition(),
        include_v1_comparison=False,
    )

    assert plan["status"] == "blocked_pending_acquisition_evidence"
    assert plan["components"] == []
    assert plan["execution"]["exportable"] is False
