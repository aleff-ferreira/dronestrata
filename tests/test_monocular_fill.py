# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from dronestrata.evidence.monocular_fill import (
    apply_metric_scale,
    compose_monocular_fill,
    fit_metric_scale,
)
from dronestrata.evidence.tiers import TIER_QUALIFIED_FILL, derive_product_tier
from dronestrata.fusion_policy import METHOD_LEGEND, METHOD_MONOCULAR


def _scene(size: int = 40):
    """Relative depth linearly related to a known metric surface."""
    rows = np.linspace(0.0, 1.0, size)[:, None] * np.ones((1, size))
    relative = rows * 2.0 + 0.5
    metric = 3.0 * relative + 12.0  # scale 3, shift 12
    anchor = np.zeros((size, size), dtype=bool)
    anchor[:, : size // 2] = True  # left half is measured
    return relative, metric, anchor


def test_fit_recovers_scale_and_shift_from_trusted_geometry() -> None:
    relative, metric, anchor = _scene()
    fit = fit_metric_scale(relative, metric, anchor)
    assert fit["usable"] is True
    assert fit["scale"] == pytest.approx(3.0, rel=1e-6)
    assert fit["shift"] == pytest.approx(12.0, rel=1e-6)
    scaled = apply_metric_scale(relative, fit)
    assert np.allclose(scaled, metric)


def test_fit_fails_closed_without_enough_anchor_overlap() -> None:
    relative, metric, _ = _scene()
    tiny = np.zeros(relative.shape, dtype=bool)
    tiny[0, :5] = True
    fit = fit_metric_scale(relative, metric, tiny)
    assert fit["usable"] is False
    assert fit["reason"] == "insufficient_anchor_overlap"
    with pytest.raises(ValueError, match="rejected fit"):
        apply_metric_scale(relative, fit)


def test_fit_rejected_when_prediction_does_not_describe_the_surface() -> None:
    relative, metric, anchor = _scene()
    rng = np.random.default_rng(5)
    corrupted = metric + rng.normal(0, 8.0, metric.shape)
    fit = fit_metric_scale(relative, corrupted, anchor)
    assert fit["usable"] is False
    # Heavy noise destroys explained variance before it inflates the residual
    # ratio, so that gate fires first — either verdict is a refusal.
    assert fit["reason"] in {
        "prediction_explains_no_measured_relief",
        "fit_does_not_describe_measured_surface",
    }


def test_degenerate_relative_depth_is_refused() -> None:
    flat = np.full((30, 30), 2.0)
    metric = np.full((30, 30), 50.0)
    anchor = np.ones((30, 30), dtype=bool)
    fit = fit_metric_scale(flat, metric, anchor)
    assert fit["usable"] is False
    assert fit["reason"] == "degenerate_relative_depth"


def test_fill_never_displaces_measured_support() -> None:
    size = 20
    expected = np.ones((size, size), dtype=bool)
    direct = np.zeros_like(expected)
    direct[:5, :] = True
    bounded = np.zeros_like(expected)
    bounded[5:8, :] = True
    depth = np.full((size, size), 42.0)
    valid = np.ones_like(expected)

    result = compose_monocular_fill(
        expected=expected, direct_support=direct, bounded_support=bounded,
        candidate_depth=depth, candidate_valid=valid,
    )
    fill = result["fill_mask"]
    assert not (fill & (direct | bounded)).any()
    assert fill[8:, :].all()
    assert result["summary"]["filled_cell_count"] == size * (size - 8)
    assert result["summary"]["still_unresolved_cell_count"] == 0


def test_cells_without_candidate_depth_stay_unresolved() -> None:
    expected = np.ones((10, 10), dtype=bool)
    none = np.zeros_like(expected)
    depth = np.full((10, 10), np.nan)
    result = compose_monocular_fill(
        expected=expected, direct_support=none, bounded_support=none,
        candidate_depth=depth, candidate_valid=np.ones_like(expected),
    )
    assert result["summary"]["filled_cell_count"] == 0
    assert result["summary"]["still_unresolved_cell_count"] == 100


def test_monocular_presence_caps_the_product_tier() -> None:
    tier = derive_product_tier(
        sparse_origin="classical", photo_count=103,
        survey_minimum_photos=60, monocular_fill_present=True,
    )
    assert tier["tier"] == TIER_QUALIFIED_FILL
    assert tier["survey_grade"] is False


def test_method_class_is_declared_in_the_fusion_legend() -> None:
    assert METHOD_MONOCULAR == 4
    assert "predicted" in METHOD_LEGEND[METHOD_MONOCULAR]


def test_no_skill_prediction_is_refused_even_when_residual_looks_small() -> None:
    """Regression from real canopy data: a model predicting a near-constant
    depth scored residual/range = 0.14 (inside tolerance) while explaining
    R^2 = 0.004 of the variance. Explained variance must be the gate."""

    rng = np.random.default_rng(11)
    # Depth range dominated by a perspective ramp; the "prediction" is noise.
    metric = np.linspace(80.0, 97.0, 4000) + rng.normal(0, 0.4, 4000)
    relative = rng.normal(0, 1.0, 4000)
    fit = fit_metric_scale(
        relative[None, :], metric[None, :], np.ones((1, 4000), dtype=bool)
    )
    assert fit["usable"] is False
    assert fit["reason"] in {
        "prediction_explains_no_measured_relief",
        "degenerate_fit",
    }
    assert fit["explained_variance"] < 0.1
