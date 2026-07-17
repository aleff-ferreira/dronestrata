# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from dronesuit.displacement_integrity import (
    DisplacementSamplingPolicy,
    fixed_domain_displacement_metrics,
)


def _textured_pair() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(19)
    gray = rng.normal(120, 35, size=(320, 360)).clip(0, 255).astype(np.float32)
    shifted = np.roll(gray, shift=(3, -2), axis=(0, 1))
    return np.repeat(gray[:, :, None], 3, axis=2), np.repeat(shifted[:, :, None], 3, axis=2)


def test_fixed_domain_displacement_recovers_known_shift() -> None:
    first, second = _textured_pair()
    mask = np.ones(first.shape[:2], dtype=bool)
    result = fixed_domain_displacement_metrics(
        first,
        second,
        mask,
        mask,
        mask,
        pixel_size_m=0.1,
        policy=DisplacementSamplingPolicy(maximum_windows=40),
    )

    assert result["planned_window_count"] == 40
    assert result["measured_window_count"] >= 30
    assert result["quantiles"]["p90_m"] == pytest.approx(0.360555, rel=1e-3)


def test_missing_candidate_pixels_remain_as_penalized_fixed_windows() -> None:
    first, second = _textured_pair()
    expected = np.ones(first.shape[:2], dtype=bool)
    valid = expected.copy()
    valid[:, 150:] = False
    result = fixed_domain_displacement_metrics(
        first,
        second,
        valid,
        expected,
        expected,
        pixel_size_m=0.08,
        policy=DisplacementSamplingPolicy(maximum_windows=50),
    )

    assert result["rejection_counts"]["missing_rgb"] > 0
    assert result["measurable_fraction"] < 0.6
    assert result["coverage_penalized_p90_m"] == result["missing_window_penalty_m"]


def test_planning_domain_uses_overlap_not_rendered_validity() -> None:
    first, second = _textured_pair()
    expected_overlap = np.zeros(first.shape[:2], dtype=bool)
    expected_overlap[40:280, 50:310] = True
    none_valid = np.zeros(first.shape[:2], dtype=bool)
    result = fixed_domain_displacement_metrics(
        first,
        second,
        none_valid,
        none_valid,
        expected_overlap,
        pixel_size_m=0.1,
        policy=DisplacementSamplingPolicy(maximum_windows=30),
    )

    assert result["planned_window_count"] == 30
    assert result["measured_window_count"] == 0
    assert result["rejection_counts"]["missing_rgb"] > 0
