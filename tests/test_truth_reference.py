# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit coverage for the truth-reference validator's pure metric core."""

from __future__ import annotations

import numpy as np
import pytest

from dronestrata.truth_reference import bare_ground_metrics, dsm_truth_metrics


CELL = 0.5


def _scene(height: int = 300, width: int = 320, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return (
        90.0
        + 3.0 * np.sin(x / 17.0)
        + 2.5 * np.cos(y / 23.0)
        + 0.01 * x
        + rng.normal(0.0, 0.05, (height, width))
    )


def _displace(reference: np.ndarray, dx_cells: int, dy_cells: int) -> np.ndarray:
    """Candidate whose content sits (+dx east, +dy south) of truth."""

    candidate = np.full_like(reference, np.nan)
    height, width = reference.shape
    dst_rows = slice(max(0, dy_cells), min(height, height + dy_cells))
    dst_cols = slice(max(0, dx_cells), min(width, width + dx_cells))
    src_rows = slice(max(0, -dy_cells), min(height, height - dy_cells))
    src_cols = slice(max(0, -dx_cells), min(width, width - dx_cells))
    candidate[dst_rows, dst_cols] = reference[src_rows, src_cols]
    return candidate


def test_pure_shift_is_recovered_exactly_with_signs() -> None:
    reference = _scene()
    candidate = _displace(reference, dx_cells=2, dy_cells=3)
    metrics = dsm_truth_metrics(candidate, reference, cell_size_m=CELL, max_shift_cells=6)
    assert metrics["horizontal_shift"]["cells"] == [2, 3]
    assert metrics["horizontal_shift"]["east_m"] == pytest.approx(1.0)
    assert metrics["horizontal_shift"]["north_m"] == pytest.approx(-1.5)
    assert metrics["vertical_datum_offset_m"] == pytest.approx(0.0, abs=0.02)
    assert metrics["residual_after_datum"]["mad_m"] < 0.02


def test_datum_tilt_dome_and_noise_are_decomposed() -> None:
    rng = np.random.default_rng(11)
    reference = _scene()
    height, width = reference.shape
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    east = x * CELL
    north = -y * CELL
    east -= east.mean()
    north -= north.mean()
    radius = np.hypot(east, north)

    datum = -17.8
    tilt_east, tilt_north = 0.012, 0.040
    dome_a = -1.2e-4
    distortion = datum + tilt_east * east + tilt_north * north + dome_a * radius**2
    candidate = _displace(reference + distortion + rng.normal(0.0, 0.15, reference.shape),
                          dx_cells=-2, dy_cells=1)
    candidate[:40, :50] = np.nan  # simulate nodata

    metrics = dsm_truth_metrics(candidate, reference, cell_size_m=CELL, max_shift_cells=5)

    assert metrics["horizontal_shift"]["cells"] == [-2, 1]
    assert metrics["horizontal_shift"]["east_m"] == pytest.approx(-1.0)
    assert metrics["horizontal_shift"]["north_m"] == pytest.approx(-0.5)
    assert metrics["vertical_datum_offset_m"] == pytest.approx(datum, abs=1.0)
    assert metrics["tilt"]["dz_de_m_per_m"] == pytest.approx(tilt_east, rel=0.25)
    assert metrics["tilt"]["dz_dn_m_per_m"] == pytest.approx(tilt_north, rel=0.25)
    assert metrics["dome"]["coefficient_m_per_m2"] == pytest.approx(dome_a, rel=0.4)
    assert 0.10 < metrics["residual_after_datum_tilt_dome"]["mad_m"] < 0.25
    # Systematics removed: residual spread must be far below the raw spread.
    assert (
        metrics["residual_after_datum_tilt_dome"]["p90_abs_m"]
        < 0.5 * metrics["residual_after_datum"]["p90_abs_m"]
    )
    assert metrics["completeness_fraction_of_reference"] < 1.0
    ring_medians = [
        ring["median_residual_m"]
        for ring in metrics["dome"]["ring_profile"]
        if ring["median_residual_m"] is not None and ring["cell_count"] > 500
    ]
    assert ring_medians[0] > ring_medians[-1]  # dome bends downward outward


def test_support_stratification_reports_named_classes() -> None:
    reference = _scene()
    candidate = _displace(reference, dx_cells=0, dy_cells=0)
    direct = np.zeros_like(reference, dtype=bool)
    direct[:, : reference.shape[1] // 2] = True
    metrics = dsm_truth_metrics(
        candidate,
        reference,
        cell_size_m=CELL,
        max_shift_cells=2,
        support_classes={"direct_support": direct, "derived_support": ~direct},
    )
    strata = metrics["support_stratified"]
    assert set(strata) == {"direct_support", "derived_support"}
    assert strata["direct_support"]["cell_count"] > 1000
    assert abs(strata["direct_support"]["median_residual_m"]) < 0.05


def test_insufficient_overlap_raises() -> None:
    reference = _scene(60, 60)
    candidate = np.full_like(reference, np.nan)
    candidate[:5, :5] = reference[:5, :5]
    with pytest.raises(ValueError):
        dsm_truth_metrics(candidate, reference, cell_size_m=CELL, max_shift_cells=3)


def test_reference_without_valid_cells_raises() -> None:
    reference = np.full((100, 100), np.nan)
    candidate = np.zeros((100, 100))
    with pytest.raises(ValueError):
        dsm_truth_metrics(candidate, reference, cell_size_m=CELL)


def test_mismatched_grids_raise() -> None:
    with pytest.raises(ValueError):
        dsm_truth_metrics(np.zeros((10, 10)), np.zeros((10, 12)), cell_size_m=CELL)


def test_bare_ground_datum_measurement() -> None:
    rng = np.random.default_rng(3)
    ground = _scene(120, 140, seed=5)
    surface = ground.copy()
    surface[:, 70:] += 18.0  # forested half: excluded from bare comparison
    candidate = ground + 2.5 + rng.normal(0.0, 0.1, ground.shape)
    result = bare_ground_metrics(candidate, surface, ground)
    assert result["cell_count"] == 120 * 70
    assert result["median_offset_m"] == pytest.approx(2.5, abs=0.05)
    assert result["mad_m"] < 0.2


def test_bare_ground_insufficient_cells_flagged() -> None:
    ground = _scene(40, 40, seed=9)
    surface = ground + 5.0  # nothing bare
    result = bare_ground_metrics(ground, surface, ground)
    assert result.get("insufficient") is True
