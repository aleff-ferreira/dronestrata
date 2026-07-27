# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deficit classification: what kind of fix can honestly change each verdict.

Every unresolved QA deficit is classed by the only remedy that can address it:

- ``evidence_limited``   — more photographic evidence fixes it (a flight helps)
- ``metric_limited``     — the measurement itself cannot decide here regardless
                            of new photos (e.g. phase correlation over
                            repetitive canopy); qualification or a different
                            evidence type is the honest path
- ``control_limited``    — only ground control/checkpoints fix it (absolute
                            accuracy); no flight without control changes it
- ``scene_limited``      — the scene violates the static assumption (wind-blown
                            canopy, water); a reflight helps only under
                            different conditions
- ``unknown``            — insufficient evidence to classify; treated as
                            not plannable rather than optimistically flyable

The planner consumes only ``evidence_limited`` deficits. Everything else is
reported with its honest remedy so the corrective plan can never promise what
acquisition cannot deliver.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


DEFICIT_SCHEMA = "dronestrata.deficit-classification/v1"

EVIDENCE_LIMITED = "evidence_limited"
METRIC_LIMITED = "metric_limited"
CONTROL_LIMITED = "control_limited"
SCENE_LIMITED = "scene_limited"
UNKNOWN = "unknown"

_REMEDIES = {
    EVIDENCE_LIMITED: "targeted corrective flight",
    METRIC_LIMITED: "qualified acceptance or a different evidence type (e.g. ground checkpoints)",
    CONTROL_LIMITED: "ground control points / independent checkpoints",
    SCENE_LIMITED: "reflight under calmer conditions, time-synchronized capture, or qualification",
    UNKNOWN: "manual review",
}

# Window rejection reasons from the fixed-domain displacement metric
# (vocabulary of displacement_integrity's window records).
_WINDOW_CLASSES = {
    "missing_rgb": (EVIDENCE_LIMITED, 85),
    "missing_candidate_rgb": (EVIDENCE_LIMITED, 85),
    "missing_common_rgb": (EVIDENCE_LIMITED, 80),
    "insufficient_texture": (METRIC_LIMITED, 70),
    "ambiguous_repeated_texture": (METRIC_LIMITED, 65),
    "weak_correlation": (METRIC_LIMITED, 55),
    "edge_window": (EVIDENCE_LIMITED, 60),
}

# Contract failure codes with a structurally known remedy.
_FAILURE_CLASSES = {
    "georeference_residual": (CONTROL_LIMITED, 85),
    "georeference_scale": (CONTROL_LIMITED, 80),
    "georeference_control_fit": (CONTROL_LIMITED, 90),
    "coverage": (EVIDENCE_LIMITED, 80),
    "aoi_coverage": (EVIDENCE_LIMITED, 85),
    "partial_registration": (EVIDENCE_LIMITED, 70),
    "golden_common_domain_coverage": (EVIDENCE_LIMITED, 75),
}


def classify_window(
    window: Mapping[str, Any],
    *,
    geometric_spatial_risk: bool = False,
) -> dict[str, Any]:
    """Classify one fixed-domain QA window by its measured rejection reason."""

    status = str(window.get("status") or "")
    reason = str(window.get("rejection_reason") or window.get("reason") or status)
    deficit_class, confidence = _WINDOW_CLASSES.get(reason, (UNKNOWN, 30))
    if deficit_class == METRIC_LIMITED and reason == "ambiguous_repeated_texture" and geometric_spatial_risk:
        # The depth audit already proved scene-wide repetitive/motion pruning:
        # correlation ambiguity here is a scene property, not a sampling accident.
        deficit_class, confidence = SCENE_LIMITED, 70
    return {
        "index": window.get("index"),
        "normalized_x": window.get("normalized_x"),
        "normalized_y": window.get("normalized_y"),
        "reason": reason,
        "deficit_class": deficit_class,
        "confidence": confidence,
        "remedy": _REMEDIES[deficit_class],
    }


def classify_contract_failures(failures: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for failure in failures:
        if failure.get("overridden"):
            continue
        code = str(failure.get("code") or "")
        deficit_class, confidence = _FAILURE_CLASSES.get(code, (UNKNOWN, 30))
        records.append({
            "code": code,
            "deficit_class": deficit_class,
            "confidence": confidence,
            "remedy": _REMEDIES[deficit_class],
        })
    return records


def classify_deficits(
    *,
    contract: Mapping[str, Any] | None = None,
    displacement_windows: Sequence[Mapping[str, Any]] = (),
    geometric_spatial_risk: bool = False,
    has_ground_control: bool = False,
) -> dict[str, Any]:
    """Full deficit classification for one candidate product."""

    window_records = [
        classify_window(window, geometric_spatial_risk=geometric_spatial_risk)
        for window in displacement_windows
        if str(window.get("status") or "") not in {"measured", ""}
    ]
    failure_records = classify_contract_failures(
        ((contract or {}).get("qa") or {}).get("failures") or []
    )
    if not has_ground_control:
        failure_records.append({
            "code": "absolute_accuracy_unvalidated",
            "deficit_class": CONTROL_LIMITED,
            "confidence": 95,
            "remedy": _REMEDIES[CONTROL_LIMITED],
            "note": (
                "No checkpoints or ground control supplied; absolute accuracy is an "
                "expectation, not a validated result, regardless of additional photos."
            ),
        })
    counts: dict[str, int] = {}
    for record in [*window_records, *failure_records]:
        counts[record["deficit_class"]] = counts.get(record["deficit_class"], 0) + 1
    return {
        "schema": DEFICIT_SCHEMA,
        "windows": window_records,
        "contract_failures": failure_records,
        "class_counts": counts,
        "plannable_window_indexes": [
            record["index"] for record in window_records
            if record["deficit_class"] == EVIDENCE_LIMITED and record.get("index") is not None
        ],
        "remedies": _REMEDIES,
    }


def recommend_checkpoint_positions(
    expected: Any,
    *,
    geotransform: Sequence[float],
    count: int = 5,
) -> list[dict[str, float]]:
    """Recommend ground-checkpoint positions for the control-limited deficit.

    Heuristic v1: the four footprint extremes plus the centroid — the classic
    high-leverage layout for a similarity-fit check. Positions are cell centres
    of expected cells nearest each target, so every recommendation is on
    surveyed ground.
    """

    import numpy as np

    domain = np.asarray(expected, dtype=bool)
    rows, cols = np.nonzero(domain)
    if rows.size == 0:
        return []
    gt = tuple(float(value) for value in geotransform)
    xs = gt[0] + (cols + 0.5) * gt[1]
    ys = gt[3] + (rows + 0.5) * gt[5]
    targets = [
        (xs.min(), ys[np.argmin(xs)]),
        (xs.max(), ys[np.argmax(xs)]),
        (xs[np.argmin(ys)], ys.min()),
        (xs[np.argmax(ys)], ys.max()),
        (float(xs.mean()), float(ys.mean())),
    ][: max(1, int(count))]
    recommendations = []
    for tx, ty in targets:
        nearest = int(np.argmin((xs - tx) ** 2 + (ys - ty) ** 2))
        recommendations.append({
            "projected_x": float(xs[nearest]),
            "projected_y": float(ys[nearest]),
        })
    return recommendations
