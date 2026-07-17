# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


Severity = Literal["info", "warning", "error"]
IssueCategory = Literal["blocking", "pilot_review", "ready"]


@dataclass(frozen=True)
class Point:
    lat: float
    lon: float
    alt_m: float | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Waypoint:
    point: Point
    altitude_m: float
    speed_mps: float | None = None
    heading_mode: str = "followWayline"
    heading_deg: float | None = None
    gimbal_pitch_deg: float = -90.0
    poi: Point | None = None
    photo: bool = False
    risky: bool = False

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass
class CameraSpec:
    name: str
    image_width_px: int
    image_height_px: int
    sensor_width_mm: float
    sensor_height_mm: float
    focal_length_mm: float
    provenance: str

    def ground_sample_distance_cm_px(self, altitude_m: float) -> float:
        return (altitude_m * self.sensor_width_mm * 100.0) / (
            self.focal_length_mm * self.image_width_px
        )

    def footprint_m(self, altitude_m: float) -> tuple[float, float]:
        width_m = altitude_m * self.sensor_width_mm / self.focal_length_mm
        height_m = altitude_m * self.sensor_height_mm / self.focal_length_mm
        return width_m, height_m


@dataclass
class DroneInfo:
    drone_enum_value: int
    drone_sub_enum_value: int | None
    provenance: str


@dataclass
class PayloadInfo:
    payload_enum_value: int | None
    payload_position_index: int
    payload_lens_index: str | None = None
    provenance: str = ""


@dataclass
class CompatibilityProfile:
    profile_name: str
    aircraft_name: str
    dji_fly_version: str | None
    verified: bool
    drone_info: DroneInfo
    payload_info: PayloadInfo
    camera: CameraSpec | None
    max_waypoints: int
    min_speed_mps: float
    max_speed_mps: float
    min_altitude_m: float
    max_regulatory_altitude_m: float
    max_mission_distance_m: float
    nominal_flight_time_min: float
    min_battery_reserve_percent: float
    action_support: dict[str, bool] = field(default_factory=dict)
    action_support_status: dict[str, str] = field(default_factory=dict)
    wpml_namespace: str = "http://www.dji.com/wpmz/1.0.2"
    action_schema: dict[str, Any] = field(default_factory=dict)
    safety_support: dict[str, Any] = field(default_factory=dict)
    observed_fields: dict[str, str] = field(default_factory=dict)
    verified_sample_hashes: list[str] = field(default_factory=list)
    field_tested: bool = False
    notes: list[str] = field(default_factory=list)

    def is_exportable(self) -> bool:
        return self.verified and bool(self.verified_sample_hashes)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MissionSettings:
    name: str = "mission"
    author: str = "drone-mission-gen"
    mission_type: str = "manual"
    altitude_m: float = 50.0
    speed_mps: float = 5.0
    takeoff_security_height_m: float = 20.0
    rth_height_m: float = 60.0
    finish_action: str = "goHome"
    rc_lost_action: str = "goBack"
    height_mode: str = "relativeToStartPoint"
    min_safe_altitude_m: float = 20.0
    max_regulatory_altitude_m: float = 120.0
    frontal_overlap: float = 0.75
    side_overlap: float = 0.70
    gimbal_pitch_deg: float = -90.0
    grid_angle_deg: float = 0.0
    corridor_width_m: float = 80.0
    orbit_radius_m: float = 40.0
    capture_mode: str = "orthomosaic"
    capture_method: str = "interval"
    photo_interval_sec: float = 2.0
    photo_spacing_m: float | None = None
    photo_action_strategy: str = "manual_interval"
    hover_before_photo_sec: float = 0.0
    obstacle_avoidance_mode: str = "bypass"
    obstacle_avoidance_confirmed: bool = False
    obstacle_avoidance_encoded: bool = False
    obstacle_avoidance_source: str = "not verified in imported DJI Fly files"
    trigger_mode: str = "interval"
    manual_interval_required: bool = True
    field_tested: bool = False
    pilot_notes: str = ""
    battery_capacity_min: float = 24.0
    wind_risk: str = "moderate"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PhotogrammetryStats:
    gsd_cm_px: float | None
    footprint_width_m: float | None
    footprint_height_m: float | None
    line_spacing_m: float | None
    trigger_spacing_m: float | None
    estimated_image_count: int
    estimated_flight_time_min: float
    estimated_distance_m: float
    battery_segments: int

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MissionPlan:
    settings: MissionSettings
    waypoints: list[Waypoint]
    polygon: list[Point] = field(default_factory=list)
    poi: Point | None = None
    stats: PhotogrammetryStats | None = None
    source: str = "generated"

    def to_json(self) -> dict[str, Any]:
        return {
            "settings": self.settings.to_json(),
            "waypoints": [wp.to_json() for wp in self.waypoints],
            "polygon": [p.to_json() for p in self.polygon],
            "poi": self.poi.to_json() if self.poi else None,
            "stats": self.stats.to_json() if self.stats else None,
            "source": self.source,
        }


@dataclass
class ValidationIssue:
    severity: Severity
    code: str
    message: str
    category: IssueCategory | None = None
    acknowledgement_id: str | None = None
    reviewed: bool = False
    solution: str | None = None
    consequence: str | None = None
    field: str | None = None
    waypoint_index: int | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    ok: bool
    issues: list[ValidationIssue]
    dangerous_assumptions: list[str]
    stats: PhotogrammetryStats | None = None

    def has_errors(self) -> bool:
        return any((issue.category or ("blocking" if issue.severity == "error" else "pilot_review")) == "blocking" for issue in self.issues)

    def to_json(self) -> dict[str, Any]:
        blocking = [
            issue
            for issue in self.issues
            if (issue.category or ("blocking" if issue.severity == "error" else "pilot_review")) == "blocking"
        ]
        pilot_review = [
            issue
            for issue in self.issues
            if (issue.category or ("blocking" if issue.severity == "error" else "pilot_review")) == "pilot_review"
        ]
        return {
            "ok": self.ok,
            "issues": [issue.to_json() for issue in self.issues],
            "categories": {
                "blocking_errors": [issue.to_json() for issue in blocking],
                "pilot_review_required": [issue.to_json() for issue in pilot_review],
                "ready": [issue.to_json() for issue in self.issues if issue.category == "ready"],
            },
            "dangerous_assumptions": list(self.dangerous_assumptions),
            "stats": self.stats.to_json() if self.stats else None,
        }
