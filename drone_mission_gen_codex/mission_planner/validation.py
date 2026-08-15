# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import math
from dataclasses import replace

from .distance_policy import effective_mission_distance_limit_m
from .geometry import duplicate_points, haversine_m, max_turn_angle_deg, path_distance_m
from .models import CompatibilityProfile, IssueCategory, MissionPlan, ValidationIssue, ValidationReport
from .wpml import photo_actions_enabled


def _issue(
    severity: str,
    code: str,
    message: str,
    field: str | None = None,
    waypoint_index: int | None = None,
    *,
    category: IssueCategory | None = None,
    solution: str | None = None,
    consequence: str | None = None,
) -> ValidationIssue:
    issue_category = category or ("blocking" if severity == "error" else "pilot_review" if severity == "warning" else "ready")
    return ValidationIssue(
        severity=severity,  # type: ignore[arg-type]
        code=code,
        message=message,
        category=issue_category,
        acknowledgement_id=code if issue_category == "pilot_review" else None,
        solution=solution,
        consequence=consequence,
        field=field,
        waypoint_index=waypoint_index,
    )


def validate_mission(
    mission: MissionPlan,
    profile: CompatibilityProfile,
    *,
    require_exportable_profile: bool = True,
    terrain_data_available: bool = False,
) -> ValidationReport:
    issues: list[ValidationIssue] = []
    assumptions: list[str] = []
    settings = mission.settings

    if require_exportable_profile and not profile.is_exportable():
        issues.append(
            _issue(
                "error",
                "profile-not-exportable",
                "Flyable export requires a verified profile derived from user-supplied DJI Fly KMZ samples.",
                "profile.verified",
            )
        )
    if profile.verified and "droneEnumValue" not in profile.observed_fields:
        issues.append(
            _issue(
                "error",
                "profile-critical-field-unobserved",
                "Verified profile does not record observed sample provenance for droneEnumValue.",
                "profile.observed_fields.droneEnumValue",
            )
        )
    payload_enum_status = profile.observed_fields.get("payloadEnumValue", "")
    payload_position_status = profile.observed_fields.get("payloadPositionIndex", "")
    payload_enum_observed = bool(payload_enum_status) and "unconfirmed" not in payload_enum_status and "unsupported" not in payload_enum_status
    payload_position_observed = bool(payload_position_status) and "unconfirmed" not in payload_position_status and "unsupported" not in payload_position_status
    if profile.verified and not (payload_enum_observed or payload_position_observed):
        issues.append(
            _issue(
                "error",
                "profile-critical-field-unobserved",
                "Verified profile does not record observed sample provenance for payload information.",
                "profile.observed_fields.payload",
            )
        )
    if profile.payload_info.payload_position_index < 0:
        issues.append(_issue("error", "payload-position-invalid", "Payload position index cannot be negative.", "profile.payload_info.payload_position_index"))
    if profile.drone_info.drone_enum_value < 0 or (
        profile.payload_info.payload_enum_value is not None and profile.payload_info.payload_enum_value < 0
    ):
        issues.append(_issue("error", "enum-invalid", "Drone and payload enum values must be non-negative integers when present.", "profile"))
    if mission.source == "polygon_grid":
        issues.append(_issue(
            "info",
            "single-orientation-calibration-risk",
            "Single-orientation nadir grid: bundle self-calibration can trade focal "
            "length against block curvature (doming) on such flights. For "
            "calibration-grade blocks prefer the crosshatch pattern or add an "
            "oblique pass.",
            "settings.pattern",
        ))
    if profile.camera is None and mission.source in {"polygon_grid", "crosshatch_grid", "corridor"}:
        issues.append(
            _issue(
                "warning",
                "camera-missing",
                "Verified DJI Fly profile does not include camera parameters; overlap planning used the mission's editable camera estimate.",
                "profile.camera",
                category="pilot_review",
                solution="Review the camera estimate in the Photo capture card or add verified Mini 5 Pro camera values to the profile later.",
                consequence="The KMZ route can be structurally valid, but GSD, footprint, overlap, and photo count estimates are only as good as the camera estimate.",
            )
        )

    if not mission.waypoints:
        issues.append(_issue("error", "no-waypoints", "Mission has no waypoints.", "waypoints"))
    if len(mission.waypoints) > profile.max_waypoints:
        issues.append(
            _issue(
                "error",
                "too-many-waypoints",
                f"Mission has {len(mission.waypoints)} waypoints; profile limit is {profile.max_waypoints}.",
                "waypoints",
            )
        )
    if settings.hover_before_photo_sec < 0:
        issues.append(_issue("error", "hover-before-photo-negative", "Hover before photo cannot be negative.", "settings.hover_before_photo_sec"))
    if settings.capture_mode == "orthomosaic" and settings.capture_method == "waypoint":
        if not any(wp.photo for wp in mission.waypoints):
            issues.append(
                _issue(
                    "error",
                    "automatic-photo-plan-empty",
                    "Automatic WPML shutter capture is selected, but no waypoint is marked for photo capture.",
                    "waypoints.photo",
                    category="blocking",
                    solution="Generate the mapping route again after selecting Automatic WPML shutter actions, or choose Manual DJI Fly interval shooting.",
                    consequence="The KMZ would fly the route without pressing the shutter.",
                )
            )
        if not profile.action_support.get("takePhoto", False):
            issues.append(
                _issue(
                    "warning",
                    "takephoto-unverified-automatic",
                    "Automatic WPML shutter actions are selected without takePhoto evidence from imported DJI Fly files.",
                    "actions.takePhoto",
                    category="ready",
                    solution="Inspect the exported mission in DJI Fly and confirm the Take Photo actions are visible before flight, or switch to Manual DJI Fly interval shooting.",
                    consequence="The KMZ will contain official WPML takePhoto action groups, but this imported profile did not include a local DJI Fly sample proving that action.",
                )
            )
    points = [wp.point for wp in mission.waypoints]
    for idx, wp in enumerate(mission.waypoints):
        p = wp.point
        if not all(math.isfinite(v) for v in (p.lat, p.lon, wp.altitude_m)):
            issues.append(_issue("error", "nan-coordinate", "Waypoint contains NaN or infinite coordinate/altitude.", "waypoints", idx))
        if not (-90.0 <= p.lat <= 90.0 and -180.0 <= p.lon <= 180.0):
            issues.append(_issue("error", "coordinate-bounds", "Waypoint latitude/longitude is outside WGS84 bounds.", "waypoints", idx))
        speed = wp.speed_mps if wp.speed_mps is not None else settings.speed_mps
        if speed < profile.min_speed_mps or speed > profile.max_speed_mps:
            issues.append(
                _issue(
                    "error",
                    "speed-range",
                    f"Waypoint speed {speed:.2f} m/s is outside profile range {profile.min_speed_mps:.2f}-{profile.max_speed_mps:.2f} m/s.",
                    "speed_mps",
                    idx,
                )
            )
        if wp.altitude_m < profile.min_altitude_m:
            issues.append(
                _issue(
                    "error",
                    "altitude-below-minimum",
                    f"Waypoint altitude {wp.altitude_m:.1f} m is below profile minimum {profile.min_altitude_m:.1f} m.",
                    "altitude_m",
                    idx,
                )
            )
        if wp.altitude_m > profile.max_regulatory_altitude_m:
            issues.append(
                _issue(
                    "error",
                    "altitude-over-regulatory-limit",
                    f"Waypoint altitude {wp.altitude_m:.1f} m exceeds configured regulatory limit {profile.max_regulatory_altitude_m:.1f} m.",
                    "altitude_m",
                    idx,
                )
            )
        if wp.gimbal_pitch_deg < -90.0 or wp.gimbal_pitch_deg > 30.0:
            issues.append(_issue("error", "gimbal-pitch-range", "Gimbal pitch is outside conservative -90 to 30 degree range.", "gimbal_pitch_deg", idx))
        if wp.photo and not photo_actions_enabled(settings, profile):
            issues.append(
                _issue(
                    "error",
                    "photo-action-unvalidated",
                    "Waypoint photo action is present, but automatic WPML shutter capture is not selected.",
                    "actions.takePhoto",
                    idx,
                    category="blocking",
                    solution="Select Automatic WPML shutter actions or remove waypoint photo flags.",
                    consequence="The mission would contain photo waypoints without the matching capture method.",
                )
            )

    for duplicate_idx in duplicate_points(points):
        issues.append(_issue("error", "duplicate-waypoint", "Waypoint duplicates an earlier point within tolerance.", "waypoints", duplicate_idx))

    for idx, (a, b) in enumerate(zip(points, points[1:])):
        seg = haversine_m(a, b)
        if seg < 0.5:
            issues.append(_issue("error", "short-segment", f"Segment {idx}->{idx + 1} is shorter than 0.5 m.", "waypoints", idx))
        if seg > 1000.0:
            issues.append(_issue("warning", "long-segment", f"Segment {idx}->{idx + 1} is {seg:.0f} m; verify signal, battery, and airspace.", "waypoints", idx))

    distance = path_distance_m(points)
    mission_distance_limit_m = effective_mission_distance_limit_m(profile)
    if distance > mission_distance_limit_m:
        issues.append(
            _issue(
                "error",
                "mission-distance-limit",
                f"Mission path is {distance:.0f} m; effective profile limit is {mission_distance_limit_m:.0f} m.",
                "waypoints",
            )
        )
    if mission.stats:
        usable = profile.nominal_flight_time_min * (1.0 - profile.min_battery_reserve_percent / 100.0)
        if mission.stats.estimated_flight_time_min > usable:
            issues.append(
                _issue(
                    "warning",
                    "battery-segmentation-required",
                    f"Estimated flight time {mission.stats.estimated_flight_time_min:.1f} min exceeds usable single-battery budget {usable:.1f} min.",
                    "stats.estimated_flight_time_min",
                )
            )

    if max_turn_angle_deg(points) > 150.0:
        issues.append(_issue("warning", "excessive-curvature", "Route contains a turn over 150 degrees; expect stop-and-turn behavior or split the path.", "waypoints"))

    if settings.takeoff_security_height_m < settings.min_safe_altitude_m:
        issues.append(_issue("warning", "takeoff-security-height-low", "Takeoff security height is below configured minimum safe altitude.", "takeoff_security_height_m"))
    if settings.rth_height_m < settings.min_safe_altitude_m:
        issues.append(_issue("error", "rth-height-low", "Return-to-home altitude is below configured minimum safe altitude.", "rth_height_m"))
    if settings.rth_height_m > settings.max_regulatory_altitude_m:
        issues.append(_issue("error", "rth-height-over-regulatory-limit", "Return-to-home altitude exceeds configured regulatory altitude.", "rth_height_m"))
    if settings.height_mode != "relativeToStartPoint":
        issues.append(_issue("error", "unsupported-height-mode", "Only relative-to-takeoff height mode is supported by this conservative exporter.", "height_mode"))

    if settings.rc_lost_action != "goBack":
        issues.append(_issue("warning", "rc-lost-not-rth", "RC-lost action is not goBack; verify the operational risk explicitly.", "rc_lost_action"))
    if settings.finish_action != "goHome":
        issues.append(_issue("warning", "finish-not-rth", "Finish action is not goHome; verify landing and recovery plan.", "finish_action"))

    if not terrain_data_available:
        assumptions.append("Terrain elevation data are unavailable; mission is not terrain-following and clearance must be manually verified.")
    assumptions.append("Geofence and controlled-airspace status are not checked locally; verify in DJI Fly and with official airspace sources.")
    assumptions.append("Obstacle avoidance behavior is not encoded in WPML by this tool; pilot must verify OA settings and maintain visual line of sight.")
    assumptions.append("Takeoff point affects all relative altitudes; launch from the planned home point only.")
    assumptions.append("Emergency pause, abort, manual takeover, and RTH procedures must be briefed before arming.")
    if settings.manual_interval_required:
        assumptions.append("Camera trigger actions may be ignored by DJI Fly on this profile; manual interval shooting may be required.")
    if settings.capture_mode == "orthomosaic" and settings.capture_method == "interval":
        issues.append(
            _issue(
                "warning",
                "manual-interval-start-required",
                f"This KMZ does not start the camera automatically. Start DJI Fly interval shooting manually at {settings.photo_interval_sec:.1f} s before running the waypoint mission.",
                "settings.photo_interval_sec",
                category="pilot_review",
                solution="In DJI Fly, choose Photo mode, set timed/interval capture to the planned interval, confirm storage/free space, start interval shooting, then start the waypoint mission.",
                consequence="If interval shooting is not started manually, the drone can fly the route perfectly and save zero photos.",
            )
        )
    if not settings.obstacle_avoidance_confirmed or not settings.obstacle_avoidance_encoded:
        issues.append(
            _issue(
                "warning",
                "obstacle-avoidance-unverified",
                "Obstacle avoidance must be set or checked in DJI Fly before takeoff.",
                "settings.obstacle_avoidance_mode",
                category="pilot_review",
                solution="Verify Bypass, Brake, or Off in DJI Fly before starting the mission.",
                consequence="This planner does not confidently encode obstacle-avoidance behavior into KMZ.",
            )
        )

    ok = not any((issue.category or ("blocking" if issue.severity == "error" else "pilot_review")) == "blocking" for issue in issues)
    return ValidationReport(ok=ok, issues=issues, dangerous_assumptions=assumptions, stats=mission.stats)


# Checks that make a coherent KMZ impossible to serialize (or would encode a
# mission file whose geometry/identity is self-contradictory). Every other
# blocking check is an operational judgment the operator may explicitly
# override; the override is recorded in the export audit trail.
STRUCTURAL_EXPORT_CODES = frozenset(
    {
        "no-waypoints",
        "nan-coordinate",
        "coordinate-bounds",
        "unsupported-height-mode",
        "enum-invalid",
        "payload-position-invalid",
        "hover-before-photo-negative",
    }
)


def _issue_entries(report: object) -> list[dict[str, object]]:
    issues = report.get("issues", []) if isinstance(report, dict) else getattr(report, "issues", [])
    entries: list[dict[str, object]] = []
    for issue in issues:
        if isinstance(issue, dict):
            entries.append(issue)
        else:
            entries.append({"severity": issue.severity, "code": issue.code, "message": issue.message, "category": issue.category})
    return entries


def split_blocking_codes(report: object) -> tuple[list[str], list[str]]:
    """Partition a report's blocking issue codes into (structural, overridable)."""
    structural: list[str] = []
    overridable: list[str] = []
    for issue in _issue_entries(report):
        category = issue.get("category") or ("blocking" if issue.get("severity") == "error" else "pilot_review")
        if category != "blocking":
            continue
        code = str(issue.get("code") or "unclassified-blocking-check")
        bucket = structural if (code in STRUCTURAL_EXPORT_CODES or code.startswith("mission-set-")) else overridable
        if code not in bucket:
            bucket.append(code)
    return sorted(structural), sorted(overridable)


def split_by_waypoint_limit(mission: MissionPlan, profile: CompatibilityProfile, overlap_waypoints: int = 1) -> list[MissionPlan]:
    if len(mission.waypoints) <= profile.max_waypoints:
        return [mission]
    if profile.max_waypoints <= overlap_waypoints + 1:
        raise ValueError("profile.max_waypoints is too small for safe segmentation")
    chunks: list[MissionPlan] = []
    step = profile.max_waypoints - overlap_waypoints
    start = 0
    segment = 1
    while start < len(mission.waypoints):
        stop = min(len(mission.waypoints), start + profile.max_waypoints)
        settings = replace(mission.settings, name=f"{mission.settings.name}_part_{segment:02d}")
        chunk = MissionPlan(
            settings=settings,
            waypoints=mission.waypoints[start:stop],
            polygon=mission.polygon,
            poi=mission.poi,
            stats=mission.stats,
            source=f"{mission.source}_split",
        )
        chunks.append(chunk)
        if stop == len(mission.waypoints):
            break
        start += step
        segment += 1
    return chunks
