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
TIER_QUALIFIED_FALLBACK = "qualified_fallback"

_TIER_ORDER = {
    TIER_SURVEY: 0,
    TIER_RECONNAISSANCE: 1,
    TIER_QUALIFIED_FILL: 2,
    TIER_QUALIFIED_FALLBACK: 2,
}

# Accepted spellings of a *requested* acquisition tier. "fallback" is the
# acquisition manifest's historical alias for qualified_fallback. Anything else
# is a caller error: silently ignoring it would publish an un-narrowed claim
# for a request nobody honoured.
_REQUESTED_TIERS = frozenset({
    TIER_SURVEY,
    TIER_RECONNAISSANCE,
    TIER_QUALIFIED_FILL,
    TIER_QUALIFIED_FALLBACK,
    "fallback",
})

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
    TIER_QUALIFIED_FALLBACK: (
        "Contains explicitly qualified fallback areas and/or coarse-scale support; "
        "effective geometry and texture resolution must be inspected cell by cell."
    ),
}


def derive_product_tier(
    *,
    sparse_origin: str = "classical",
    photo_count: int | None = None,
    survey_minimum_photos: int | None = None,
    monocular_fill_present: bool = False,
    coarse_fallback_present: bool = False,
    fine_geometry_incomplete: bool = False,
    capture_registration_dropout: bool = False,
    acquisition_target_tier: str | None = None,
) -> dict[str, Any]:
    """Derive the tier and its reasons from recorded build facts.

    ``capture_registration_dropout`` is the recorded fact that bound captures
    were absent from the registered model, so the evidence describes only the
    registered subset of the planned acquisition.  Like every other fact here
    it narrows the claim and nothing else: acceptance is derived elsewhere,
    from unchanged QA gates (the overridable partial-registration gate included).
    """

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
    if coarse_fallback_present:
        # Coarse rays are still measured evidence, but they cannot inherit the
        # fine-level survey claim.  Preserve the more specific learned-fill
        # label if both downgrade conditions are present.
        if tier != TIER_QUALIFIED_FILL:
            tier = TIER_QUALIFIED_FALLBACK
        reasons.append("coarse-only geometry cells present")
    if fine_geometry_incomplete:
        if tier != TIER_QUALIFIED_FILL:
            tier = TIER_QUALIFIED_FALLBACK
        reasons.append("fine measured geometry is incomplete over the expected product footprint")
    if capture_registration_dropout:
        if tier != TIER_QUALIFIED_FILL:
            tier = TIER_QUALIFIED_FALLBACK
        reasons.append(
            "bound captures dropped out of registration; evidence covers the registered subset only"
        )
    requested = str(acquisition_target_tier or "").strip().lower()
    if requested and requested not in _REQUESTED_TIERS:
        raise ValueError(
            f"Unrecognized acquisition target tier {acquisition_target_tier!r}; "
            f"expected one of {sorted(_REQUESTED_TIERS)}"
        )
    if requested in {TIER_RECONNAISSANCE}:
        tier = max(tier, TIER_RECONNAISSANCE, key=lambda item: _TIER_ORDER[item])
        reasons.append("acquisition target caps claim at reconnaissance")
    elif requested in {TIER_QUALIFIED_FALLBACK, TIER_QUALIFIED_FILL, "fallback"}:
        if tier != TIER_QUALIFIED_FILL:
            tier = TIER_QUALIFIED_FALLBACK
        reasons.append("acquisition target requires qualified fallback reporting")
    return {
        "schema": TIER_SCHEMA,
        "tier": tier,
        "reasons": reasons or ["classical evidence throughout"],
        "statement": TIER_STATEMENTS[tier],
        "survey_grade": tier == TIER_SURVEY,
    }
