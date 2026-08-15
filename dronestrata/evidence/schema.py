# SPDX-License-Identifier: AGPL-3.0-or-later
"""Observation evidence store schema: bands, reason taxonomy, bindings."""

from __future__ import annotations


EVIDENCE_STORE_SCHEMA = "dronestrata.observation-evidence/v1"
EVIDENCE_STORE_RASTER = "evidence_store.tif"
EVIDENCE_STORE_SIDECAR = "evidence_store.json"
MULTISCALE_EVIDENCE_SCHEMA = "dronestrata.multiscale-raster-evidence/v1"
MULTISCALE_EVIDENCE_RASTER = "multiscale_evidence.tif"
MULTISCALE_EVIDENCE_SIDECAR = "multiscale_evidence.json"

# Builder/contract revision. The wire schema identifiers above stay at /v1 as
# long as band layout and required keys remain readable by existing consumers;
# this marker advances whenever the builder changes what the same /v1 document
# is allowed to mean (added disclosure blocks, tolerated registration dropout,
# stricter co-registration).  Consumers that must distinguish those meanings
# compare this string; the loader records the revision it validated under.
EVIDENCE_CONTRACT_REVISION = "2026-08-14.1"

# Reason codes for cells lacking direct dense support (0 = no deficit).
REASON_NONE = 0
REASON_OUTSIDE_FOOTPRINT = 1
REASON_NEVER_OBSERVED = 2
REASON_INSUFFICIENT_GEOMETRY = 3
REASON_PHOTOMETRIC_REJECTED = 4
REASON_DEPTH_CONFLICT = 5
REASON_SUSPECTED_OCCLUSION = 6
REASON_SUSPECTED_MOTION_OR_REPETITIVE = 7
REASON_BLURRED_SOURCE = 8
REASON_NO_MOSAIC_SOURCE = 9

REASON_LEGEND: dict[int, dict[str, str]] = {
    REASON_NONE: {
        "name": "none",
        "meaning": "Directly supported by fused dense geometry; no deficit",
    },
    REASON_OUTSIDE_FOOTPRINT: {
        "name": "outside_footprint",
        "meaning": "Outside the registered-camera footprint union; never expected",
    },
    REASON_NEVER_OBSERVED: {
        "name": "never_observed",
        "meaning": "No registered camera observes this cell",
    },
    REASON_INSUFFICIENT_GEOMETRY: {
        "name": "insufficient_geometry",
        "meaning": "Fewer than three observing views; crossing-ray consensus impossible",
    },
    REASON_PHOTOMETRIC_REJECTED: {
        "name": "photometric_rejected",
        "meaning": "Enough views but no depth estimate survived photometric checks",
    },
    REASON_DEPTH_CONFLICT: {
        "name": "depth_conflict",
        "meaning": "Fused geometry existed here but was rejected by surface filtering",
    },
    REASON_SUSPECTED_OCCLUSION: {
        "name": "suspected_occlusion",
        "meaning": "Adjacent steep relief plausibly blocks the observing rays (heuristic)",
    },
    REASON_SUSPECTED_MOTION_OR_REPETITIVE: {
        "name": "suspected_motion_or_repetitive",
        "meaning": "Geometric consistency spatially over-pruned; scene motion or repetitive texture suspected",
    },
    REASON_BLURRED_SOURCE: {
        "name": "blurred_source",
        "meaning": "Reserved: observing sources fail the sharpness prior",
    },
    REASON_NO_MOSAIC_SOURCE: {
        "name": "no_mosaic_source",
        "meaning": "Defensible geometry exists but no rendered source image covers the cell",
    },
}

# Support classes (band 6).
SUPPORT_OUTSIDE = 0
SUPPORT_DIRECT = 1
SUPPORT_BOUNDED_FILL = 2
SUPPORT_NONE = 3

# Recoverability classes (band 7); mirrors the evidence-map split.
RECOVERY_NOT_APPLICABLE = 0
RECOVERY_SUPPORTED = 1
RECOVERY_SOFTWARE_PATH = 2
RECOVERY_NEEDS_NEW_PHOTOS = 3

# Band layout of the uint8 evidence raster. Angle bands are whole degrees;
# 255 in a source-id band means "no source".
EVIDENCE_BANDS: tuple[dict[str, str], ...] = (
    {"name": "reason_code", "unit": "code"},
    {"name": "reason_confidence", "unit": "percent"},
    {"name": "fused_source_count", "unit": "count"},
    {"name": "view_count", "unit": "count"},
    {"name": "max_triangulation_angle_deg", "unit": "degree"},
    {"name": "best_incidence_deg", "unit": "degree"},
    {"name": "support_class", "unit": "code"},
    {"name": "recoverability", "unit": "code"},
    {"name": "source_id_1", "unit": "image_index"},
    {"name": "source_id_2", "unit": "image_index"},
    {"name": "source_id_3", "unit": "image_index"},
    {"name": "source_id_4", "unit": "image_index"},
)
NO_SOURCE = 255
