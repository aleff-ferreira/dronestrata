# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from dronestrata.evidence_map import (
    CLASS_NEEDS_NEW_PHOTOS,
    CLASS_NONE,
    CLASS_QUALIFIED,
    CLASS_SOFTWARE_PATH,
    CLASS_SUPPORTED,
    EVIDENCE_CLASS_LEGEND,
    compose_evidence_classes,
    nearest_resample_bool,
    render_evidence_rgba,
    summarize_evidence_classes,
)


def _grids() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    expected = np.zeros((10, 10), dtype=bool)
    expected[1:9, 1:9] = True
    raw = np.zeros_like(expected)
    raw[1:5, 1:9] = True
    bounded = raw.copy()
    bounded[5:7, 1:9] = True
    rgb = expected.copy()
    return expected, raw, bounded, rgb


def test_class_precedence_supported_qualified_deficit() -> None:
    expected, raw, bounded, rgb = _grids()
    classes = compose_evidence_classes(expected, raw, bounded, rgb)
    assert classes[0, 0] == CLASS_NONE
    assert classes[2, 2] == CLASS_SUPPORTED
    assert classes[5, 2] == CLASS_QUALIFIED
    assert classes[7, 2] == CLASS_SOFTWARE_PATH
    assert not ((classes != CLASS_NONE) & ~expected).any()


def test_invalid_rgb_is_a_deficit_even_with_dsm_support() -> None:
    expected, raw, bounded, rgb = _grids()
    rgb[2, 2] = False
    classes = compose_evidence_classes(expected, raw, bounded, rgb)
    assert classes[2, 2] == CLASS_SOFTWARE_PATH


def test_infill_components_turn_deficits_red_but_never_supported_cells() -> None:
    expected, raw, bounded, rgb = _grids()
    classes = compose_evidence_classes(
        expected, raw, bounded, rgb,
        infill_component_pixel_bounds=[[1, 1, 9, 9]],
    )
    assert classes[7, 2] == CLASS_NEEDS_NEW_PHOTOS
    assert classes[2, 2] == CLASS_SUPPORTED
    assert classes[5, 2] == CLASS_QUALIFIED


def test_component_bounds_are_clipped_and_malformed_bounds_ignored() -> None:
    expected, raw, bounded, rgb = _grids()
    classes = compose_evidence_classes(
        expected, raw, bounded, rgb,
        infill_component_pixel_bounds=[[-5, -5, 500, 500], [1, 2], "junk"],
    )
    assert (classes == CLASS_NEEDS_NEW_PHOTOS).sum() == (
        compose_evidence_classes(expected, raw, bounded, rgb) == CLASS_SOFTWARE_PATH
    ).sum()


def test_rgb_mask_on_finer_grid_is_resampled() -> None:
    expected, raw, bounded, rgb = _grids()
    fine_rgb = np.repeat(np.repeat(rgb, 4, axis=0), 4, axis=1)
    classes = compose_evidence_classes(expected, raw, bounded, fine_rgb)
    assert classes[2, 2] == CLASS_SUPPORTED
    assert nearest_resample_bool(fine_rgb, expected.shape).shape == expected.shape


def test_summary_fractions_cover_expected_domain_exactly() -> None:
    expected, raw, bounded, rgb = _grids()
    classes = compose_evidence_classes(
        expected, raw, bounded, rgb,
        infill_component_pixel_bounds=[[1, 7, 9, 9]],
    )
    summary = summarize_evidence_classes(classes)
    assert summary["expected_cell_count"] == int(expected.sum())
    fractions = summary["class_fractions_of_expected"]
    assert fractions.keys() == EVIDENCE_CLASS_LEGEND.keys()
    assert sum(fractions.values()) == pytest.approx(1.0)
    assert summary["class_cell_counts"]["needs_new_photos"] > 0


def test_render_uses_legend_colors_and_transparent_outside() -> None:
    expected, raw, bounded, rgb = _grids()
    rgba = render_evidence_rgba(compose_evidence_classes(expected, raw, bounded, rgb))
    assert rgba[0, 0].tolist() == [0, 0, 0, 0]
    assert rgba[2, 2].tolist() == EVIDENCE_CLASS_LEGEND["supported"]["color_rgba"]
    assert rgba[7, 2].tolist() == EVIDENCE_CLASS_LEGEND["software_path"]["color_rgba"]
