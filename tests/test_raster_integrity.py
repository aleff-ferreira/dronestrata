# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from dronestrata.raster_integrity import _block_counts, fragmentation_analysis_masks, fragmentation_metrics


def test_partial_bottom_right_block_uses_its_true_unsigned_safe_area() -> None:
    counts, totals = _block_counts(np.ones((5, 6), dtype=bool), factor=4)

    assert counts.tolist() == [[16, 8], [4, 2]]
    assert totals.tolist() == [[16, 8], [4, 2]]
    assert int(totals.max()) <= 16


def test_irregular_exterior_nodata_is_not_internal_fragmentation() -> None:
    rows, cols = np.ogrid[:240, :320]
    expected = ((rows - 120) / 92) ** 2 + ((cols - 160) / 138) ** 2 <= 1
    valid = expected.copy()

    result = fragmentation_metrics(valid, expected, pixel_size_m=0.08, analysis_max_dimension=320)

    assert result["status"] == "passed"
    assert result["valid_rgb_fraction_within_expected_footprint"] == 1.0
    assert result["internal_nodata_fraction"] == 0.0
    assert result["largest_internal_hole_area_m2"] == 0.0


def test_connected_web_around_internal_holes_fails_fragmentation_contract() -> None:
    expected = np.zeros((320, 320), dtype=bool)
    expected[20:300, 20:300] = True
    valid = expected.copy()
    for row in range(48, 280, 46):
        for col in range(48, 280, 46):
            valid[row:row + 22, col:col + 22] = False

    result = fragmentation_metrics(valid, expected, pixel_size_m=0.25, analysis_max_dimension=320)

    assert result["status"] == "fragmented"
    assert result["largest_valid_component_fraction"] > 0.99
    assert result["internal_fully_missing_component_count"] >= 25
    assert result["largest_internal_hole_area_m2"] > 4.0
    assert "large_internal_nodata_island" in result["reason_codes"]


def test_absolute_hole_limit_cannot_be_diluted_by_a_large_survey() -> None:
    expected = np.ones((2000, 2000), dtype=bool)
    valid = expected.copy()
    valid[980:1020, 980:1020] = False

    result = fragmentation_metrics(valid, expected, pixel_size_m=0.1, analysis_max_dimension=2000)

    assert result["largest_internal_hole_area_m2"] == pytest.approx(16.0)
    assert result["largest_internal_hole_fraction"] < 0.001
    assert result["status"] == "fragmented"
    assert "large_internal_nodata_island" in result["reason_codes"]


def test_axis_aligned_tile_hole_is_reported_as_rectangular() -> None:
    expected = np.ones((256, 256), dtype=bool)
    valid = expected.copy()
    valid[80:144, 96:160] = False

    result = fragmentation_metrics(
        valid,
        expected,
        pixel_size_m=0.1,
        analysis_max_dimension=256,
    )

    assert result["status"] == "fragmented"
    assert result["axis_aligned_rectangular_internal_hole_count"] == 1
    assert result["largest_internal_hole_rectangularity"] == pytest.approx(1.0)


def test_irregular_hole_is_not_misclassified_as_tile_shaped() -> None:
    expected = np.ones((192, 192), dtype=bool)
    valid = expected.copy()
    valid[70:122, 80:112] = False
    valid[90:104, 60:132] = False

    result = fragmentation_metrics(
        valid,
        expected,
        pixel_size_m=0.1,
        analysis_max_dimension=192,
    )

    assert result["axis_aligned_rectangular_internal_hole_count"] == 0
    assert result["largest_internal_hole_rectangularity"] < 0.9


def test_material_island_fails_on_area_and_domain_fraction() -> None:
    expected = np.ones((1000, 1000), dtype=bool)
    valid = expected.copy()
    valid[400:600, 400:600] = False

    result = fragmentation_metrics(valid, expected, pixel_size_m=0.1, analysis_max_dimension=1000)

    assert result["largest_internal_hole_area_m2"] == pytest.approx(400.0)
    assert result["largest_internal_hole_fraction"] > 0.001
    assert result["status"] == "fragmented"
    assert "large_internal_nodata_island" in result["reason_codes"]


def test_rgb_dsm_and_winner_support_remain_independent_measurements() -> None:
    expected = np.ones((100, 100), dtype=bool)
    rgb = expected.copy()
    raw_dsm = np.zeros_like(expected)
    raw_dsm[:, :30] = True
    bounded_dsm = np.zeros_like(expected)
    bounded_dsm[:, :90] = True
    winner = expected.copy()

    result = fragmentation_metrics(
        rgb,
        expected,
        pixel_size_m=0.1,
        supporting_masks={"raw_dsm": raw_dsm, "bounded_dsm": bounded_dsm, "winner": winner},
    )

    assert result["status"] == "passed"
    assert result["valid_rgb_fraction_within_expected_footprint"] == 1.0
    assert result["supporting_masks"]["raw_dsm"]["support_fraction_within_expected_footprint"] == 0.3
    assert result["supporting_masks"]["bounded_dsm"]["support_fraction_within_expected_footprint"] == 0.9
    assert result["supporting_masks"]["winner"]["support_fraction_within_expected_footprint"] == 1.0


def test_analysis_masks_use_the_same_interior_domain_as_metrics() -> None:
    expected = np.ones((80, 80), dtype=bool)
    valid = expected.copy()
    valid[30:50, 30:50] = False

    result = fragmentation_metrics(valid, expected, pixel_size_m=0.5, analysis_max_dimension=80)
    masks = fragmentation_analysis_masks(valid, expected, pixel_size_m=0.5, analysis_max_dimension=80)

    assert int(masks["internal_nodata"].sum()) == result["internal_fully_missing_component_count"] * 400
    assert masks["valid_density"][40, 40] == 0


def test_deep_edge_notch_is_reported_as_boundary_shortfall_not_internal_hole() -> None:
    expected = np.ones((200, 240), dtype=bool)
    valid = expected.copy()
    valid[60:140, :90] = False

    result = fragmentation_metrics(valid, expected, pixel_size_m=0.5, analysis_max_dimension=240)
    masks = fragmentation_analysis_masks(valid, expected, pixel_size_m=0.5, analysis_max_dimension=240)

    assert result["valid_rgb_fraction_within_expected_footprint"] < 0.9
    assert result["internal_missing_pixel_count"] == 0
    assert result["internal_fully_missing_component_count"] == 0
    assert result["boundary_connected_missing_pixel_count"] == 80 * 90
    assert result["largest_boundary_connected_gap_area_m2"] == pytest.approx(80 * 90 * 0.25)
    assert int(masks["internal_nodata"].sum()) == 0
    assert int(masks["boundary_connected_nodata"].sum()) == 80 * 90


def test_enclosed_hole_remains_fatal_when_boundary_shortfall_also_exists() -> None:
    expected = np.ones((300, 300), dtype=bool)
    valid = expected.copy()
    valid[80:220, :35] = False
    valid[110:190, 110:190] = False

    result = fragmentation_metrics(valid, expected, pixel_size_m=0.25, analysis_max_dimension=300)

    assert result["boundary_connected_missing_pixel_count"] == 140 * 35
    assert result["internal_fully_missing_component_count"] == 1
    assert result["largest_internal_hole_area_m2"] == pytest.approx(80 * 80 * 0.25**2)
    assert "large_internal_nodata_island" in result["reason_codes"]


def test_enclosed_gap_inside_edge_margin_is_not_reported_as_an_internal_hole() -> None:
    expected = np.ones((100, 100), dtype=bool)
    valid = expected.copy()
    valid[1:3, 40:60] = False

    result = fragmentation_metrics(valid, expected, pixel_size_m=0.5, analysis_max_dimension=100)

    assert result["internal_missing_pixel_count"] == 0
    assert result["internal_fully_missing_component_count"] == 0
    assert result["largest_internal_hole_area_m2"] == 0.0
