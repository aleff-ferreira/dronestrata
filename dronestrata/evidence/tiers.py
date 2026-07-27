# SPDX-License-Identifier: AGPL-3.0-or-later
"""Product tier derivation for sparse-photo and learned-evidence products.

The tier is derived from recorded facts, never chosen: a product built on
learned registration, or from fewer photos than the calibrated survey
threshold, or containing monocular-filled cells, cannot present itself as
survey grade. Tiers are monotone — any single downgrade condition caps the
whole product.
"""

from __future__ import annotations

from typing import Any, Mapping


TIER_SCHEMA = "dronestrata.product-tier/v1"

TIER_SURVEY = "survey"
TIER_RECONNAISSANCE = "reconnaissance"
TIER_QUALIFIED_FILL = "qualified_fill"

_TIER_ORDER = {TIER_SURVEY: 0, TIER_RECONNAISSANCE: 1, TIER_QUALIFIED_FILL: 2}

TIER_STATEMENTS = {
    TIER_SURVEY: (
        "Classical registration and dense evidence throughout; standard contract "
        "gates apply. Absolute accuracy still requires ground control."
    ),
    TIER_RECONNAISSANCE: (
        "Registration and/or photo count below the survey threshold; geometry is "
        "relative-accuracy class (metre-level expectations from the sparse-photo "
        "calibration), suitable for orientation and planning, not for measurement "
        "deliverables."
    ),
    TIER_QUALIFIED_FILL: (
        "Contains cells whose only evidence is a learned single-photo prior; those "
        "cells are advisory imagery, not measured surface."
    ),
}


def derive_product_tier(
    *,
    sparse_origin: str = "classical",
    photo_count: int | None = None,
    survey_minimum_photos: int | None = None,
    monocular_fill_present: bool = False,
) -> dict[str, Any]:
    """Derive the tier and its reasons from recorded build facts."""

    reasons: list[str] = []
    tier = TIER_SURVEY
    if str(sparse_origin) != "classical":
        tier = TIER_RECONNAISSANCE
        reasons.append(f"sparse_origin={sparse_origin}")
    if (
        photo_count is not None
        and survey_minimum_photos is not None
        and photo_count < survey_minimum_photos
    ):
        tier = max(tier, TIER_RECONNAISSANCE, key=lambda item: _TIER_ORDER[item])
        reasons.append(
            f"photo_count {photo_count} below survey threshold {survey_minimum_photos}"
        )
    if monocular_fill_present:
        tier = TIER_QUALIFIED_FILL
        reasons.append("monocular-filled cells present")
    return {
        "schema": TIER_SCHEMA,
        "tier": tier,
        "reasons": reasons or ["classical evidence throughout"],
        "statement": TIER_STATEMENTS[tier],
        "survey_grade": tier == TIER_SURVEY,
    }
