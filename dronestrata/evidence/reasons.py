# SPDX-License-Identifier: AGPL-3.0-or-later
"""Confidence-scored reason classification for evidence-deficient cells.

Pure numpy. Every rule is a measurement-backed heuristic and says so through
its confidence: high for direct observations (never observed, no mosaic
source), lower for inferences (occlusion, motion). ``occluded`` is never
claimed outright — without a trusted surface to ray-cast against, the code is
``suspected_occlusion`` with deliberately low confidence.
"""

from __future__ import annotations

import numpy as np

from .schema import (
    REASON_DEPTH_CONFLICT,
    REASON_INSUFFICIENT_GEOMETRY,
    REASON_NEVER_OBSERVED,
    REASON_NONE,
    REASON_NO_MOSAIC_SOURCE,
    REASON_OUTSIDE_FOOTPRINT,
    REASON_PHOTOMETRIC_REJECTED,
    REASON_SUSPECTED_MOTION_OR_REPETITIVE,
    REASON_SUSPECTED_OCCLUSION,
    RECOVERY_NEEDS_NEW_PHOTOS,
    RECOVERY_NOT_APPLICABLE,
    RECOVERY_SOFTWARE_PATH,
    RECOVERY_SUPPORTED,
    SUPPORT_BOUNDED_FILL,
    SUPPORT_DIRECT,
    SUPPORT_NONE,
    SUPPORT_OUTSIDE,
)


def classify_reasons(
    *,
    expected: np.ndarray,
    raw_support: np.ndarray,
    bounded_support: np.ndarray,
    view_count: np.ndarray,
    fused_count: np.ndarray,
    rgb_valid: np.ndarray | None = None,
    steep_neighbor: np.ndarray | None = None,
    geometric_spatial_risk: bool = False,
    minimum_consensus_views: int = 3,
) -> dict[str, np.ndarray]:
    """Classify every cell; returns reason, confidence, support, recoverability."""

    domain = np.asarray(expected, dtype=bool)
    raw = np.asarray(raw_support, dtype=bool)
    bounded = np.asarray(bounded_support, dtype=bool)
    views = np.asarray(view_count)
    fused = np.asarray(fused_count)
    for name, grid in (("raw_support", raw), ("bounded_support", bounded),
                       ("view_count", views), ("fused_count", fused)):
        if grid.shape != domain.shape:
            raise ValueError(f"{name} grid does not match the expected-footprint grid")

    reason = np.zeros(domain.shape, dtype=np.uint8)
    confidence = np.zeros(domain.shape, dtype=np.uint8)

    def assign(mask: np.ndarray, code: int, score: int) -> None:
        target = mask & (reason == REASON_NONE)
        reason[target] = code
        confidence[target] = score

    outside = ~domain
    assign(outside, REASON_OUTSIDE_FOOTPRINT, 100)

    deficit = domain & ~raw
    assign(deficit & (views == 0), REASON_NEVER_OBSERVED, 95)
    assign(deficit & (views < minimum_consensus_views), REASON_INSUFFICIENT_GEOMETRY, 80)
    assign(deficit & (fused > 0), REASON_DEPTH_CONFLICT, 60)
    if steep_neighbor is not None:
        assign(deficit & np.asarray(steep_neighbor, dtype=bool), REASON_SUSPECTED_OCCLUSION, 45)
    if geometric_spatial_risk:
        assign(deficit, REASON_SUSPECTED_MOTION_OR_REPETITIVE, 70)
    else:
        assign(deficit, REASON_PHOTOMETRIC_REJECTED, 55)

    if rgb_valid is not None:
        no_source = domain & raw & ~np.asarray(rgb_valid, dtype=bool)
        reason[no_source] = REASON_NO_MOSAIC_SOURCE
        confidence[no_source] = 85

    support = np.full(domain.shape, SUPPORT_OUTSIDE, dtype=np.uint8)
    support[domain & raw] = SUPPORT_DIRECT
    support[domain & ~raw & bounded] = SUPPORT_BOUNDED_FILL
    support[domain & ~raw & ~bounded] = SUPPORT_NONE

    recoverability = np.full(domain.shape, RECOVERY_NOT_APPLICABLE, dtype=np.uint8)
    recoverability[domain & raw] = RECOVERY_SUPPORTED
    software = domain & ~raw & (
        (views >= minimum_consensus_views) | bounded
    )
    recoverability[software] = RECOVERY_SOFTWARE_PATH
    recoverability[domain & ~raw & ~software] = RECOVERY_NEEDS_NEW_PHOTOS

    return {
        "reason": reason,
        "confidence": confidence,
        "support_class": support,
        "recoverability": recoverability,
    }


def steep_neighbor_mask(dsm: np.ndarray, *, cell_size_m: float, slope_threshold_deg: float = 45.0) -> np.ndarray:
    """Cells adjacent (within one cell) to slopes steeper than the threshold."""

    surface = np.asarray(dsm, dtype=np.float64)
    finite = np.isfinite(surface)
    filled = np.where(finite, surface, np.nan)
    gy, gx = np.gradient(filled, cell_size_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    steep = np.nan_to_num(slope, nan=0.0) > slope_threshold_deg
    grown = steep.copy()
    grown[1:, :] |= steep[:-1, :]
    grown[:-1, :] |= steep[1:, :]
    grown[:, 1:] |= steep[:, :-1]
    grown[:, :-1] |= steep[:, 1:]
    return grown
