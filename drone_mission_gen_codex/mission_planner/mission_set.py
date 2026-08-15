# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .mission_io import mission_from_dict
from .models import CompatibilityProfile, MissionPlan, Waypoint
from .validation import validate_mission


MISSION_SET_TYPE = "segmented_wpml_stop_and_shoot"


def is_segmented_mission_payload(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("mission_set"), dict)
        and isinstance(payload.get("mission_segments"), list)
    )


def missions_from_segmented_payload(
    payload: dict[str, Any],
    profile_path: str | Path | None = None,
) -> tuple[dict[str, Any], list[MissionPlan]]:
    if not is_segmented_mission_payload(payload):
        raise ValueError("Planner payload is not a segmented mission set.")
    metadata = dict(payload["mission_set"])
    segments = payload["mission_segments"]
    if not all(isinstance(segment, dict) for segment in segments):
        raise ValueError("Every mission segment must be a JSON object.")
    return metadata, [mission_from_dict(segment, profile_path) for segment in segments]


def _issue(code: str, message: str, field: str) -> dict[str, Any]:
    return {
        "severity": "error",
        "code": code,
        "message": message,
        "category": "blocking",
        "acknowledgement_id": None,
        "reviewed": False,
        "solution": None,
        "consequence": None,
        "field": field,
        "waypoint_index": None,
    }


def _metadata_integer(
    metadata: dict[str, Any],
    key: str,
    default: int,
    issues: list[dict[str, Any]],
) -> int:
    raw = metadata.get(key, default)
    if isinstance(raw, bool):
        issues.append(
            _issue(
                "mission-set-metadata-invalid",
                f"Mission set field '{key}' must be an integer.",
                f"mission_set.{key}",
            )
        )
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        issues.append(
            _issue(
                "mission-set-metadata-invalid",
                f"Mission set field '{key}' must be an integer.",
                f"mission_set.{key}",
            )
        )
        return default
    if isinstance(raw, float) and not raw.is_integer():
        issues.append(
            _issue(
                "mission-set-metadata-invalid",
                f"Mission set field '{key}' must not contain a fractional value.",
                f"mission_set.{key}",
            )
        )
        return default
    return value


def _same_optional_number(left: float | None, right: float | None, tolerance: float) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=tolerance)


def _same_waypoint(left: Waypoint, right: Waypoint) -> bool:
    return (
        math.isclose(left.point.lat, right.point.lat, rel_tol=0.0, abs_tol=1e-9)
        and math.isclose(left.point.lon, right.point.lon, rel_tol=0.0, abs_tol=1e-9)
        and _same_optional_number(left.point.alt_m, right.point.alt_m, 1e-4)
        and math.isclose(left.altitude_m, right.altitude_m, rel_tol=0.0, abs_tol=1e-4)
        and _same_optional_number(left.speed_mps, right.speed_mps, 1e-4)
        and left.heading_mode == right.heading_mode
        and _same_optional_number(left.heading_deg, right.heading_deg, 1e-4)
        and math.isclose(left.gimbal_pitch_deg, right.gimbal_pitch_deg, rel_tol=0.0, abs_tol=1e-4)
        and left.photo == right.photo
        and left.risky == right.risky
    )


def validate_segmented_mission_set(
    missions: list[MissionPlan],
    metadata: dict[str, Any],
    profile: CompatibilityProfile,
    *,
    require_exportable_profile: bool = True,
) -> dict[str, Any]:
    """Validate each DJI-sized file and the continuity of the aggregate job."""

    aggregate_issues: list[dict[str, Any]] = []
    segment_reports: list[dict[str, Any]] = []
    if metadata.get("type") != MISSION_SET_TYPE:
        aggregate_issues.append(
            _issue(
                "mission-set-type-invalid",
                f"Mission set type must be '{MISSION_SET_TYPE}'.",
                "mission_set.type",
            )
        )
    if not missions:
        aggregate_issues.append(
            _issue("mission-set-empty", "Mission set has no mission segments.", "mission_segments")
        )

    declared_count = _metadata_integer(metadata, "segment_count", 0, aggregate_issues)
    if declared_count != len(missions):
        aggregate_issues.append(
            _issue(
                "mission-set-count-mismatch",
                f"Mission set declares {declared_count} segments but contains {len(missions)}.",
                "mission_set.segment_count",
            )
        )

    declared_limit = _metadata_integer(
        metadata,
        "segment_waypoint_limit",
        profile.max_waypoints,
        aggregate_issues,
    )
    if declared_limit < 2 or declared_limit > profile.max_waypoints:
        aggregate_issues.append(
            _issue(
                "mission-set-limit-invalid",
                f"Per-file waypoint limit must be between 2 and the verified profile limit of {profile.max_waypoints}.",
                "mission_set.segment_waypoint_limit",
            )
        )
    overlap = _metadata_integer(metadata, "segment_overlap", 0, aggregate_issues)
    exact_observation_contract = metadata.get("exact_observation_contract", False)
    if not isinstance(exact_observation_contract, bool):
        aggregate_issues.append(
            _issue(
                "mission-set-exact-observation-contract-invalid",
                "Mission-set exact_observation_contract must be a boolean.",
                "mission_set.exact_observation_contract",
            )
        )
        exact_observation_contract = False
    if len(missions) > 1 and overlap < 1 and not exact_observation_contract:
        aggregate_issues.append(
            _issue(
                "mission-set-overlap-required",
                "A multi-file mission set must repeat at least one boundary waypoint so continuity can be verified.",
                "mission_set.segment_overlap",
            )
        )
    if exact_observation_contract and overlap != 0:
        aggregate_issues.append(
            _issue(
                "mission-set-exact-observation-overlap",
                "An exact observation contract requires zero segment overlap so no shutter action is repeated.",
                "mission_set.segment_overlap",
            )
        )
    if overlap < 0 or overlap >= max(1, declared_limit):
        aggregate_issues.append(
            _issue(
                "mission-set-overlap-invalid",
                "Segment overlap must be non-negative and smaller than the per-file waypoint limit.",
                "mission_set.segment_overlap",
            )
        )

    names: set[str] = set()
    invariant_settings = (
        "capture_mode",
        "capture_method",
        "trigger_mode",
        "manual_interval_required",
        "height_mode",
        "finish_action",
        "rc_lost_action",
    )
    baseline_settings = missions[0].settings if missions else None
    for index, mission in enumerate(missions):
        report = validate_mission(
            mission,
            profile,
            require_exportable_profile=require_exportable_profile,
        ).to_json()
        segment_reports.append(report)
        if len(mission.waypoints) > min(declared_limit, profile.max_waypoints):
            aggregate_issues.append(
                _issue(
                    "mission-segment-too-large",
                    f"Segment {index + 1} has {len(mission.waypoints)} waypoints; each DJI mission file may contain at most {min(declared_limit, profile.max_waypoints)}.",
                    f"mission_segments[{index}].waypoints",
                )
            )
        if index > 0 and len(mission.waypoints) <= overlap:
            aggregate_issues.append(
                _issue(
                    "mission-segment-no-progress",
                    f"Segment {index + 1} contains no new waypoint after its declared overlap.",
                    f"mission_segments[{index}].waypoints",
                )
            )
        name = mission.settings.name.strip()
        if not name or name in names:
            aggregate_issues.append(
                _issue(
                    "mission-segment-name-duplicate",
                    "Every mission segment must have a non-empty unique name.",
                    f"mission_segments[{index}].settings.name",
                )
            )
        names.add(name)
        if baseline_settings is not None and any(
            getattr(mission.settings, field) != getattr(baseline_settings, field)
            for field in invariant_settings
        ):
            aggregate_issues.append(
                _issue(
                    "mission-set-settings-mismatch",
                    f"Segment {index + 1} changes capture, height, finish, or signal-loss behavior within one aggregate job.",
                    f"mission_segments[{index}].settings",
                )
            )
        for issue in report.get("categories", {}).get("blocking_errors", []):
            copied = dict(issue)
            copied["segment_index"] = index
            copied["field"] = f"mission_segments[{index}].{issue.get('field') or ''}".rstrip(".")
            aggregate_issues.append(copied)

    overlap_ok = True
    if overlap > 0:
        for index, (left, right) in enumerate(zip(missions, missions[1:])):
            if len(left.waypoints) < overlap or len(right.waypoints) < overlap:
                overlap_ok = False
            else:
                overlap_ok = all(
                    _same_waypoint(a, b)
                    for a, b in zip(left.waypoints[-overlap:], right.waypoints[:overlap])
                )
            if not overlap_ok:
                aggregate_issues.append(
                    _issue(
                        "mission-set-overlap-mismatch",
                        f"Segments {index + 1} and {index + 2} do not share the declared {overlap}-waypoint boundary exactly.",
                        f"mission_segments[{index + 1}].waypoints",
                    )
                )
                break

    unique_waypoint_count = 0
    unique_photo_count = 0
    executed_photo_action_count = 0
    for index, mission in enumerate(missions):
        start = overlap if index > 0 else 0
        unique_waypoint_count += max(0, len(mission.waypoints) - start)
        unique_photo_count += sum(1 for waypoint in mission.waypoints[start:] if waypoint.photo)
        executed_photo_action_count += sum(1 for waypoint in mission.waypoints if waypoint.photo)

    declared_captures = _metadata_integer(
        metadata,
        "total_capture_waypoints",
        0,
        aggregate_issues,
    )
    if declared_captures != unique_photo_count:
        aggregate_issues.append(
            _issue(
                "mission-set-photo-count-mismatch",
                f"Mission set declares {declared_captures} unique capture waypoints but reconstructs to {unique_photo_count}.",
                "mission_set.total_capture_waypoints",
            )
        )
    if metadata.get("total_executed_photo_actions") is not None:
        declared_executed = _metadata_integer(
            metadata,
            "total_executed_photo_actions",
            0,
            aggregate_issues,
        )
        if declared_executed != executed_photo_action_count:
            aggregate_issues.append(
                _issue(
                    "mission-set-executed-photo-count-mismatch",
                    f"Mission set declares {declared_executed} executed photo actions but its files contain {executed_photo_action_count}.",
                    "mission_set.total_executed_photo_actions",
                )
            )

    ok = not aggregate_issues
    return {
        "ok": ok,
        "type": MISSION_SET_TYPE,
        "segment_count": len(missions),
        "segment_waypoint_limit": declared_limit,
        "segment_overlap": overlap,
        "exact_observation_contract": exact_observation_contract,
        "unique_waypoint_count": unique_waypoint_count,
        "unique_photo_count": unique_photo_count,
        "executed_photo_action_count": executed_photo_action_count,
        "issues": aggregate_issues,
        "categories": {
            "blocking_errors": aggregate_issues,
            "pilot_review_required": [
                {**issue, "segment_index": index}
                for index, report in enumerate(segment_reports)
                for issue in report.get("categories", {}).get("pilot_review_required", [])
            ],
            "ready": [
                {**issue, "segment_index": index}
                for index, report in enumerate(segment_reports)
                for issue in report.get("categories", {}).get("ready", [])
            ],
        },
        "segment_reports": segment_reports,
        "dangerous_assumptions": list(
            dict.fromkeys(
                assumption
                for report in segment_reports
                for assumption in report.get("dangerous_assumptions", [])
            )
        ),
    }
