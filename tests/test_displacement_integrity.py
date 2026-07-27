# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import math

import numpy as np
import pytest

import dronestrata.displacement_integrity as displacement_module
from dronestrata.displacement_integrity import (
    DisplacementSamplingPolicy,
    _phase_displacement,
    _subwindow_consensus_displacement,
    fixed_domain_displacement_metrics,
    write_displacement_window_evidence,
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


def test_irregular_overlap_boundary_is_not_misclassified_as_candidate_failure() -> None:
    first, second = _textured_pair()
    expected = np.zeros(first.shape[:2], dtype=bool)
    expected[30:290, 30:330] = True
    expected[30:145, 180:330] = False

    result = fixed_domain_displacement_metrics(
        first,
        second,
        expected,
        expected,
        expected,
        pixel_size_m=0.08,
        policy=DisplacementSamplingPolicy(maximum_windows=50),
    )

    assert result["planned_window_count"] == 50
    assert "overlap_domain_edge" not in result["rejection_counts"]
    assert all(
        item.get("expected_overlap_fraction", 1.0) >= 0.75
        for item in result["windows"]
    )


def test_ambiguous_global_peak_requires_independent_spatial_consensus(monkeypatch) -> None:
    first, second = _textured_pair()
    mask = np.ones(first.shape[:2], dtype=bool)
    original = displacement_module._phase_displacement
    calls = 0

    def ambiguous_once(left, right):
        nonlocal calls
        calls += 1
        result = original(left, right)
        if calls == 1:
            result["peak_to_sidelobe"] = 1.0
        return result

    monkeypatch.setattr(displacement_module, "_phase_displacement", ambiguous_once)
    result = fixed_domain_displacement_metrics(
        first,
        second,
        mask,
        mask,
        mask,
        pixel_size_m=0.1,
        policy=DisplacementSamplingPolicy(maximum_windows=1),
    )

    assert result["planned_window_count"] == 1
    assert result["measured_window_count"] == 1
    assert result["consensus_recovered_window_count"] == 1
    assert result["windows"][0]["method"] == "spatial_subwindow_consensus"


def test_conflicting_subwindow_shifts_remain_rejected(monkeypatch) -> None:
    rng = np.random.default_rng(71)
    first = rng.normal(size=(64, 64))
    second = np.roll(first, shift=(3, -2), axis=(0, 1))
    shifts = iter([(2, -3), (-9, 8), (11, -7), (-6, -10), (8, 9)])

    def conflicting(_left, _right):
        dx, dy = next(shifts)
        return {
            "dx_px": float(dx), "dy_px": float(dy),
            "magnitude_px": float(np.hypot(dx, dy)),
            "peak_to_mean": 8.0, "peak_to_sidelobe": 1.01,
        }

    monkeypatch.setattr(displacement_module, "_phase_displacement", conflicting)
    result = _subwindow_consensus_displacement(
        first,
        second,
        _phase_displacement(first, second),
    )

    assert result["accepted"] is False
    assert result["reason"] == "subwindow_shifts_disagree"


def test_fixed_windows_can_be_replayed_from_content_hashed_evidence(tmp_path) -> None:
    first, second = _textured_pair()
    mask = np.ones(first.shape[:2], dtype=bool)
    result = fixed_domain_displacement_metrics(
        first,
        second,
        mask,
        mask,
        mask,
        pixel_size_m=0.1,
        policy=DisplacementSamplingPolicy(maximum_windows=12),
    )

    evidence = write_displacement_window_evidence(
        tmp_path / "windows.npz", result, first, second, mask, mask, mask, context_size_px=96
    )
    with np.load(tmp_path / "windows.npz", allow_pickle=False) as archive:
        assert archive["winner_rgb"].shape == (12, 64, 64, 3)
        assert archive["runner_up_rgb"].shape == (12, 64, 64, 3)
        assert archive["masks"].shape == (12, 3, 64, 64)
        assert archive["winner_context_rgb"].shape == (12, 96, 96, 3)
        assert archive["context_masks"].shape == (12, 3, 96, 96)
    manifest = json.loads((tmp_path / "windows.json").read_text(encoding="utf-8"))
    assert manifest["artifact_sha256"] == evidence["sha256"]
    assert manifest["window_count"] == 12


def _blob_field(size: int, seed: int, cutoff: int = 6) -> np.ndarray:
    """Deterministic large-scale structure: random low-frequency spectrum."""

    rng = np.random.default_rng(seed)
    spectrum = np.zeros((size, size), dtype=np.complex128)
    for row in range(-cutoff, cutoff + 1):
        for col in range(-cutoff, cutoff + 1):
            if row == 0 and col == 0:
                continue
            spectrum[row % size, col % size] = rng.normal() + 1j * rng.normal()
    field = np.real(np.fft.ifft2(spectrum))
    return field / max(field.std(), 1e-9)


def _periodic(size: int, period: float = 16.0) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    return np.sin(2 * np.pi * x / period) * np.sin(2 * np.pi * y / period)


def _core_of(context: np.ndarray, core: int = 64) -> np.ndarray:
    half = context.shape[0] // 2
    return context[half - core // 2:half + core // 2, half - core // 2:half + core // 2]


def test_context_escalation_resolves_repeated_texture_to_true_shift() -> None:
    size, shift = 192, (6, -3)  # (dx, dy)
    pad = size + 64
    blobs = np.repeat(np.repeat(_blob_field(pad // 2, seed=5), 2, axis=0), 2, axis=1)[:pad, :pad]
    # Canopy-like regime: the fixed core sees only repetition; the wider
    # context carries irregular structure (gaps, crown boundaries).
    y, x = np.mgrid[0:pad, 0:pad].astype(np.float64)
    radius = np.hypot(y - pad / 2, x - pad / 2)
    ramp = np.clip((radius - 40.0) / 30.0, 0.0, 1.0)
    scene = 40.0 * _periodic(pad) + 14.0 * blobs * ramp + 128.0
    first = scene[32:32 + size, 32:32 + size]
    second = scene[32 - shift[1]:32 - shift[1] + size, 32 - shift[0]:32 - shift[0] + size]
    core_first, core_second = _core_of(first), _core_of(second)
    ambiguous = displacement_module._phase_displacement(core_first, core_second)
    assert ambiguous["peak_to_sidelobe"] < 1.05  # the core alone cannot decide
    result = displacement_module._context_escalation_displacement(
        first, second, core_first, core_second,
        limits=displacement_module.DisplacementSamplingPolicy(),
    )
    assert result["accepted"] is True
    assert result["method"] in {"context_phase_correlation", "context_coarse_to_fine"}
    # The true shift (magnitude 6.7 px) versus its nearest period-16 aliases
    # (magnitude >= 10.4 px): magnitude alone identifies the honest peak.
    assert result["magnitude_px"] == pytest.approx(math.hypot(*shift), abs=1.0)


def test_context_escalation_reports_zero_for_aligned_repeated_texture() -> None:
    size = 192
    scene = 40.0 * _periodic(size) + 9.0 * np.repeat(
        np.repeat(_blob_field(size // 2, seed=11), 2, axis=0), 2, axis=1
    )[:size, :size] + 128.0
    core = _core_of(scene)
    result = displacement_module._context_escalation_displacement(
        scene, scene.copy(), core, core.copy(),
        limits=displacement_module.DisplacementSamplingPolicy(),
    )
    assert result["accepted"] is True
    assert abs(result["dx_px"]) <= 0.5 and abs(result["dy_px"]) <= 0.5


def test_context_shift_beyond_core_attribution_is_rejected() -> None:
    size, shift = 192, (40, 0)  # resolvable by the context, too large for a 64 px core
    pad = size + 128
    blobs = np.repeat(np.repeat(_blob_field(pad // 2, seed=5), 2, axis=0), 2, axis=1)[:pad, :pad]
    y, x = np.mgrid[0:pad, 0:pad].astype(np.float64)
    radius = np.hypot(y - pad / 2, x - pad / 2)
    ramp = np.clip((radius - 40.0) / 30.0, 0.0, 1.0)
    scene = 40.0 * _periodic(pad) + 14.0 * blobs * ramp + 128.0
    first = scene[64:64 + size, 64:64 + size]
    second = scene[64 - shift[1]:64 - shift[1] + size, 64 - shift[0]:64 - shift[0] + size]
    result = displacement_module._context_escalation_displacement(
        first, second, _core_of(first), _core_of(second),
        limits=displacement_module.DisplacementSamplingPolicy(),
    )
    assert result["accepted"] is False
    assert result["reason"] in {
        "context_shift_not_attributable_to_core",
        # A 40 px true shift may also surface as an unverifiable core: both
        # refusals keep the window penalized rather than mis-measured.
        "context_shift_not_photometrically_verified",
        "context_peak_ambiguous",
    }
    assert result.get("magnitude_px") is None or result.get("accepted") is False


def test_context_shift_must_align_the_actual_core() -> None:
    size = 192
    rng = np.random.default_rng(31)
    ring = 25.0 * np.repeat(
        np.repeat(_blob_field(size // 2, seed=17), 2, axis=0), 2, axis=1
    )[:size, :size] + 128.0
    first = ring.copy()
    second = np.roll(ring, (2, 5), axis=(0, 1))
    # Replace both cores with unrelated content: the context proposes a shift,
    # but nothing in the fixed core supports it.
    noise_a = rng.normal(128, 20, (64, 64))
    noise_b = rng.normal(128, 20, (64, 64))
    first[64:128, 64:128] = noise_a
    second[64:128, 64:128] = noise_b
    result = displacement_module._context_escalation_displacement(
        first, second, noise_a, noise_b,
        limits=displacement_module.DisplacementSamplingPolicy(),
    )
    assert result["accepted"] is False
    assert result["reason"] == "context_shift_not_photometrically_verified"


def test_escalation_is_deterministic_and_method_version_bumped() -> None:
    assert displacement_module.DISPLACEMENT_METHOD_VERSION == "2026-07-26.1"
    size = 192
    scene = 40.0 * _periodic(size) + 9.0 * np.repeat(
        np.repeat(_blob_field(size // 2, seed=5), 2, axis=0), 2, axis=1
    )[:size, :size] + 128.0
    core = _core_of(scene)
    limits = displacement_module.DisplacementSamplingPolicy()
    first = displacement_module._context_escalation_displacement(
        scene, scene.copy(), core, core.copy(), limits=limits
    )
    second = displacement_module._context_escalation_displacement(
        scene, scene.copy(), core, core.copy(), limits=limits
    )
    assert first == second
