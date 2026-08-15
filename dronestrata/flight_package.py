# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import time
import uuid
import zipfile
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import ACTIVE_PROFILE_PATH, LEGACY_MISSION_ROOT, OP_LOG_DIR, PROFILE_SEED_PATH
from .safe_ops import OperationLog, utc_now
from .acquisition import validate_acquisition_manifest

if str(LEGACY_MISSION_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_MISSION_ROOT))

from mission_planner.capability_probe import build_capability_probe_package  # noqa: E402
from mission_planner.dji_fly_install import (  # noqa: E402
    BACKUP_MANIFEST_NAME,
    _kmz_stats,
    apply_add_mission_set,
    apply_install,
    coerce_waypoint_root,
    detect_waypoint_roots,
    plan_install,
    plan_add_mission_set,
    preimages_match,
    rollback_install_backup,
    scan_waypoint_root,
)
from mission_planner.kmz import build_export_manifest, build_kmz_bytes, build_segmented_export_bundle, sha256_data, verify_kmz_structure  # noqa: E402
from mission_planner.mission_io import mission_from_dict  # noqa: E402
from mission_planner.mission_set import (  # noqa: E402
    is_segmented_mission_payload,
    missions_from_segmented_payload,
    validate_segmented_mission_set,
)
from mission_planner.models import CameraSpec, CompatibilityProfile, MissionSettings, Point  # noqa: E402
from mission_planner.mtp_bridge import WindowsMtpWaypointBridge, looks_like_windows_mtp_path  # noqa: E402
from mission_planner.distance_policy import reconcile_mini5_pro_distance_policy  # noqa: E402
from mission_planner.profile import ProfileVerificationError, derive_profile_from_bytes, load_profile, profile_from_dict, save_profile  # noqa: E402
from mission_planner.server import _camera_capture_note, _instructions_html, _obstacle_note  # noqa: E402
from mission_planner.validation import split_blocking_codes, validate_mission  # noqa: E402
from mission_planner.waypoint_directory import WaypointFile, analyze_waypoint_files, derive_profile_from_report  # noqa: E402
from mission_planner.analyzer import inspect_kmz_bytes  # noqa: E402
from mission_planner.command_audit import audit_mission_commands  # noqa: E402
from mission_planner.wpml import parse_wayline_points  # noqa: E402


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def _safe_filename(value: str, *, fallback: str = "file") -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value).strip("_") or fallback


# Route geometry must reproduce the sealed plan, not merely its observation IDs:
# a route that keeps every acquisition_image_id but flies elsewhere would bind
# captured files to observations that were never made.
ACQUISITION_POSITION_TOLERANCE_M = 0.5
ACQUISITION_ALTITUDE_TOLERANCE_M = 0.5
ACQUISITION_ANGLE_TOLERANCE_DEG = 0.5
_EARTH_RADIUS_M = 6_371_008.8

_ACQUISITION_ESCAPE_HATCH = (
    " The operator can export this route without evidence claims by removing the "
    "acquisition manifest, or re-optimize."
)


def _acquisition_contract_error(message: str) -> ValueError:
    """Every acquisition-contract refusal names the doctrinal escape hatch."""

    return ValueError(message + _ACQUISITION_ESCAPE_HATCH)


def _circular_angle_difference_deg(left: float, right: float) -> float:
    return abs((float(left) - float(right) + 180.0) % 360.0 - 180.0)


def _verify_acquisition_waypoint_geometry(
    raw_waypoints: list[Mapping[str, Any]],
    acquisition_manifest: Mapping[str, Any],
) -> None:
    """Verify every capture waypoint against its planned observation.

    Positions compare in a local metric frame around each planned position;
    headings compare circularly.  The first offending waypoint is named with
    its deviation so the pilot can locate the drift.
    """

    image_by_id = {
        str(image.get("image_id") or ""): image
        for image in acquisition_manifest.get("images") or []
        if isinstance(image, Mapping)
    }
    for index, waypoint in enumerate(raw_waypoints, start=1):
        image_id = str(waypoint.get("acquisition_image_id") or "")
        image = image_by_id.get(image_id)
        if image is None:
            continue
        point = waypoint.get("point") if isinstance(waypoint.get("point"), Mapping) else {}
        planned_position = image.get("planned_position") if isinstance(image.get("planned_position"), Mapping) else {}
        try:
            routed_lat = float(point.get("lat"))
            routed_lon = float(point.get("lon"))
            planned_lat = float(planned_position.get("lat"))
            planned_lon = float(planned_position.get("lon"))
            routed_altitude = float(waypoint.get("altitude_m", point.get("alt_m")))
            planned_altitude = float(image.get("altitude_m"))
            routed_heading = float(waypoint.get("heading_deg"))
            planned_heading = float(image.get("heading_deg"))
            routed_pitch = float(waypoint.get("gimbal_pitch_deg"))
            planned_pitch = float(image.get("gimbal_pitch_deg"))
        except (TypeError, ValueError):
            raise _acquisition_contract_error(
                f"Waypoint {index} ({image_id}) has no comparable planned position, altitude, heading, or gimbal pitch."
            ) from None
        north_m = math.radians(routed_lat - planned_lat) * _EARTH_RADIUS_M
        east_m = math.radians(routed_lon - planned_lon) * _EARTH_RADIUS_M * math.cos(math.radians(planned_lat))
        horizontal_m = math.hypot(east_m, north_m)
        if horizontal_m > ACQUISITION_POSITION_TOLERANCE_M + 1e-9:
            raise _acquisition_contract_error(
                f"Waypoint {index} ({image_id}) is {horizontal_m:.2f} m from its planned observation position "
                f"(tolerance {ACQUISITION_POSITION_TOLERANCE_M:g} m)."
            )
        altitude_deviation = abs(routed_altitude - planned_altitude)
        if altitude_deviation > ACQUISITION_ALTITUDE_TOLERANCE_M + 1e-9:
            raise _acquisition_contract_error(
                f"Waypoint {index} ({image_id}) altitude deviates {altitude_deviation:.2f} m from its planned "
                f"observation (tolerance {ACQUISITION_ALTITUDE_TOLERANCE_M:g} m)."
            )
        heading_deviation = _circular_angle_difference_deg(routed_heading, planned_heading)
        if heading_deviation > ACQUISITION_ANGLE_TOLERANCE_DEG + 1e-9:
            raise _acquisition_contract_error(
                f"Waypoint {index} ({image_id}) heading deviates {heading_deviation:.2f} deg from its planned "
                f"observation (tolerance {ACQUISITION_ANGLE_TOLERANCE_DEG:g} deg)."
            )
        pitch_deviation = abs(routed_pitch - planned_pitch)
        if pitch_deviation > ACQUISITION_ANGLE_TOLERANCE_DEG + 1e-9:
            raise _acquisition_contract_error(
                f"Waypoint {index} ({image_id}) gimbal pitch deviates {pitch_deviation:.2f} deg from its planned "
                f"observation (tolerance {ACQUISITION_ANGLE_TOLERANCE_DEG:g} deg)."
            )


def _validate_acquisition_observation_contract(
    payload: Mapping[str, Any],
    *,
    unique_photo_count: int,
    unique_waypoint_count: int,
    executed_photo_action_count: int | None = None,
) -> Mapping[str, Any] | None:
    """Validate an optional acquisition manifest against the flyable route.

    An optimized manifest assigns one immutable observation ID to every unique
    capture waypoint.  Transit-only waypoints or a different photo count would
    make chronological photo binding ambiguous, so acquisition-aware storage,
    export, and device installation all reject that drift.
    """

    acquisition_manifest = payload.get("acquisition_manifest")
    if acquisition_manifest is None:
        return None
    if not isinstance(acquisition_manifest, Mapping):
        raise _acquisition_contract_error("acquisition_manifest must be a JSON object.")
    validation = validate_acquisition_manifest(acquisition_manifest)
    if not validation["ok"]:
        raise _acquisition_contract_error(
            "Acquisition manifest validation failed: "
            + "; ".join(validation["errors"])
            + "."
        )
    if int(unique_waypoint_count) != int(unique_photo_count):
        raise _acquisition_contract_error(
            "Evidence-optimized routes may contain only their bound capture waypoints; "
            "an unbound transit or non-photo waypoint was found."
        )
    if int(validation["image_count"]) != int(unique_photo_count):
        raise _acquisition_contract_error(
            "Acquisition manifest observation count does not match the flyable capture sequence."
        )
    executed = unique_photo_count if executed_photo_action_count is None else executed_photo_action_count
    if int(executed) != int(unique_photo_count):
        raise _acquisition_contract_error(
            "Evidence-optimized mission segmentation may not repeat photo actions; "
            "every executed shutter action must bind to exactly one manifest observation."
        )
    raw_waypoints: list[Mapping[str, Any]] = []
    raw_segments = payload.get("mission_segments")
    if isinstance(raw_segments, list):
        overlap = int((payload.get("mission_set") or {}).get("segment_overlap") or 0)
        for segment_index, segment in enumerate(raw_segments):
            if not isinstance(segment, Mapping):
                continue
            waypoints = segment.get("waypoints")
            if not isinstance(waypoints, list):
                continue
            start = overlap if segment_index > 0 else 0
            raw_waypoints.extend(
                waypoint for waypoint in waypoints[start:] if isinstance(waypoint, Mapping)
            )
        if (payload.get("mission_set") or {}).get("exact_observation_contract") is not True:
            raise _acquisition_contract_error(
                "Acquisition-bound mission segmentation must declare an exact observation contract."
            )
    else:
        raw_mission = payload.get("mission", payload)
        if isinstance(raw_mission, Mapping) and isinstance(raw_mission.get("waypoints"), list):
            raw_waypoints = [
                waypoint
                for waypoint in raw_mission["waypoints"]
                if isinstance(waypoint, Mapping)
            ]
    planned_order = [str(value) for value in acquisition_manifest.get("observation_order") or []]
    routed_order = [str(waypoint.get("acquisition_image_id") or "") for waypoint in raw_waypoints]
    if routed_order != planned_order:
        raise _acquisition_contract_error(
            "Flyable acquisition waypoint IDs do not exactly match the immutable manifest observation order."
        )
    _verify_acquisition_waypoint_geometry(raw_waypoints, acquisition_manifest)
    return acquisition_manifest


DEFAULT_CAMERA = CameraSpec(
    name="Operator-entered Mini 5 Pro planning estimate",
    image_width_px=8064,
    image_height_px=6048,
    sensor_width_mm=13.2,
    sensor_height_mm=8.8,
    focal_length_mm=8.8,
    provenance="Planning estimate carried forward from legacy frontend defaults; replace with verified camera data when available.",
)


def _blocking_messages(report: Any) -> list[str]:
    issues = report.get("issues", []) if isinstance(report, Mapping) else getattr(report, "issues", [])
    messages: list[str] = []
    for issue in issues:
        if isinstance(issue, Mapping):
            severity, category, message = issue.get("severity"), issue.get("category"), issue.get("message")
        else:
            severity, category, message = getattr(issue, "severity", ""), getattr(issue, "category", None), getattr(issue, "message", None)
        if (category or ("blocking" if severity == "error" else "pilot_review")) == "blocking":
            messages.append(str(message or "Mission validation failed."))
    return messages


class OperatorOverrideRequired(ValueError):
    """Blocking-but-overridable checks refused because no valid override was supplied.

    Shaped like app_server.OperatorDecisionRequired (code + evidence) so the API
    can answer 422 with a machine-readable override contract instead of a bare 400.
    """

    def __init__(self, message: str, *, codes: list[str], messages: list[str]) -> None:
        super().__init__(message)
        self.code = "flight.operator_override_required"
        deduped = list(dict.fromkeys(messages))
        self.evidence = {"overridable_codes": codes, "messages": deduped}


def _require_valid_report(report: Any, *, subject: str, override: Any = None) -> dict[str, Any] | None:
    """Refuse structurally impossible exports; every other blocking check is a
    strong recommendation the operator may proceed past with an explicit,
    recorded override."""
    ok = bool(report.get("ok", False) if isinstance(report, Mapping) else getattr(report, "ok", False))
    if ok:
        return None
    structural, overridable = split_blocking_codes(report)
    summary = "; ".join(_blocking_messages(report)[:4]) or "Mission validation failed."
    if structural:
        raise ValueError(f"{subject} has structural validation errors that cannot be overridden: {summary}")
    accepted = isinstance(override, Mapping) and bool(override.get("accepted"))
    reason = str(override.get("reason") or "").strip() if isinstance(override, Mapping) else ""
    if not accepted or not reason:
        raise OperatorOverrideRequired(
            f"{subject} has blocking validation checks: {summary} "
            "DroneStrata strongly recommends resolving them; to proceed anyway, resend with "
            'operator_override={"accepted": true, "reason": "..."} and the override will be '
            "recorded with the exported mission.",
            codes=overridable,
            messages=_blocking_messages(report),
        )
    return {
        "accepted": True,
        "reason": reason,
        "overridden_codes": overridable,
        "recorded_at": utc_now(),
    }


class FlightPackageService:
    _plan_write_lock = threading.Lock()

    def __init__(
        self,
        profile_path: str | Path | None = None,
        profile_seed_path: str | Path = PROFILE_SEED_PATH,
        log: OperationLog | None = None,
        payload_store_dir: str | Path | None = None,
        install_plan_dir: str | Path | None = None,
        install_plan_ttl_seconds: int = 15 * 60,
    ) -> None:
        self.profile_path = Path(profile_path) if profile_path is not None else ACTIVE_PROFILE_PATH
        self.profile_seed_path = Path(profile_seed_path)
        self.log = log or OperationLog()
        self.payload_store_dir = Path(payload_store_dir or (OP_LOG_DIR / "planner_payloads"))
        self.install_plan_dir = Path(install_plan_dir or (OP_LOG_DIR / "dji_install_plans"))
        self.install_plan_ttl_seconds = max(60, min(int(install_plan_ttl_seconds), 60 * 60))
        self._ensure_active_profile()
        # Android phones surfaced through Windows MTP ("This PC\\Phone\\...") are
        # not real filesystem paths; the bridge stages them into one.
        self.mtp_bridge = WindowsMtpWaypointBridge(OP_LOG_DIR / "mtp_bridge")

    def _ensure_active_profile(self) -> None:
        """Initialize mutable operator profile state from the packaged seed once."""

        if self.profile_path.exists():
            if self.profile_path.is_symlink() or not self.profile_path.is_file():
                raise ValueError("Active compatibility profile must be a regular private file.")
            profile = load_profile(self.profile_path)
            if reconcile_mini5_pro_distance_policy(profile):
                self._save_profile_atomic(profile)
            try:
                self.profile_path.chmod(0o600)
            except OSError:
                pass
            return
        if not self.profile_seed_path.is_file():
            raise FileNotFoundError(f"Packaged compatibility profile seed is missing: {self.profile_seed_path}")
        # Validate before copying so corrupt distribution data never becomes
        # trusted mutable state.
        load_profile(self.profile_seed_path)
        self.profile_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.profile_path.parent.chmod(0o700)
        except OSError:
            pass
        staging = self.profile_path.with_name(f".{self.profile_path.name}.seed-{uuid.uuid4().hex}")
        try:
            with self.profile_seed_path.open("rb") as source, staging.open("xb") as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(chunk)
                target.flush()
                os.fsync(target.fileno())
            staging.chmod(0o600)
            # Another process may have won the initialization race. Its valid
            # active profile is authoritative and must not be overwritten.
            if self.profile_path.exists():
                load_profile(self.profile_path)
            else:
                os.replace(staging, self.profile_path)
                _fsync_directory(self.profile_path.parent)
            self.profile_path.chmod(0o600)
        finally:
            staging.unlink(missing_ok=True)

    def load_profile(self, *, with_default_camera: bool = True) -> CompatibilityProfile:
        profile = load_profile(self.profile_path)
        if with_default_camera and profile.camera is None:
            profile.camera = DEFAULT_CAMERA
        return profile

    def profile_json(self) -> dict[str, Any]:
        return self.load_profile().to_json()

    def flight_from_payload(self, payload: dict[str, Any]):
        payload = self.resolve_planner_payload(payload)
        if is_segmented_mission_payload(payload):
            raise ValueError("This operation requires one mission file; use the mission-set operation for segmented plans.")
        mission_payload = payload.get("mission", payload)
        return mission_from_dict(mission_payload, self.profile_path)

    def mission_set_from_payload(
        self,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], list[Any]]:
        resolved = self.resolve_planner_payload(payload)
        return missions_from_segmented_payload(resolved, self.profile_path)

    @staticmethod
    def _canonical_payload(payload: dict[str, Any]) -> bytes:
        if not isinstance(payload, dict):
            raise ValueError("Planner payload must be a JSON object.")
        try:
            return json.dumps(
                payload,
                ensure_ascii=True,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Planner payload is not finite JSON: {exc}") from exc

    @staticmethod
    def _validate_payload_id(payload_id: str) -> str:
        value = str(payload_id or "").strip()
        if not re.fullmatch(r"mission-[a-f0-9]{16}-[a-f0-9]{8}", value):
            raise ValueError("Invalid planner payload ID.")
        return value

    def _stored_payload_path(self, payload_id: str) -> Path:
        return self.payload_store_dir / f"{self._validate_payload_id(payload_id)}.json"

    def store_planner_payload(
        self,
        payload: dict[str, Any],
        *,
        operator_acknowledgements: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Validate and atomically persist the exact planner-to-installer input.

        Validation findings are stored as evidence, not used to silently alter
        the payload. This preserves operator autonomy while ensuring Preview and
        Apply can be bound to one immutable, hash-verified mission.
        """

        canonical = self._canonical_payload(payload)
        if len(canonical) > 8 * 1024 * 1024:
            raise ValueError("Planner payload exceeds the 8 MiB local storage limit.")
        if (
            (payload.get("planner_payload_id") or payload.get("payload_id"))
            and "mission" not in payload
            and "settings" not in payload
            and "mission_segments" not in payload
        ):
            raise ValueError("Store a concrete planner mission, not a reference to another stored payload.")
        stored_payload = json.loads(canonical.decode("utf-8"))
        acknowledgement_source: Any = (
            operator_acknowledgements
            if operator_acknowledgements is not None
            else payload.get("user_acknowledgements") or {}
        )
        if isinstance(acknowledgement_source, Mapping):
            acknowledgement_value: Any = dict(acknowledgement_source)
        elif isinstance(acknowledgement_source, Iterable) and not isinstance(acknowledgement_source, (str, bytes, bytearray)):
            acknowledgement_value = []
            for record in acknowledgement_source:
                if not isinstance(record, Mapping):
                    raise ValueError("Every operator acknowledgement record must be a JSON object.")
                acknowledgement_value.append(dict(record))
        else:
            raise ValueError("Operator acknowledgements must be a mapping or an iterable of record mappings.")
        try:
            acknowledgements = json.loads(
                json.dumps(acknowledgement_value, ensure_ascii=True, allow_nan=False, sort_keys=True)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Operator acknowledgements are not finite JSON: {exc}") from exc
        profile = self.load_profile()
        if is_segmented_mission_payload(stored_payload):
            mission_set, missions = missions_from_segmented_payload(stored_payload, self.profile_path)
            report = validate_segmented_mission_set(
                missions,
                mission_set,
                profile,
                require_exportable_profile=True,
            )
            _validate_acquisition_observation_contract(
                stored_payload,
                unique_photo_count=int(report["unique_photo_count"]),
                unique_waypoint_count=int(report["unique_waypoint_count"]),
                executed_photo_action_count=int(report["executed_photo_action_count"]),
            )
            mission_summary = {
                "name": str(
                    mission_set.get("original_mission_name")
                    or (missions[0].settings.name if missions else "mission_set")
                ),
                "waypoint_count": int(report["unique_waypoint_count"]),
                "photo_count": int(report["unique_photo_count"]),
                "executed_photo_action_count": int(report["executed_photo_action_count"]),
                "segment_count": len(missions),
                "segment_waypoint_limit": int(report["segment_waypoint_limit"]),
                "source": "segmented_mission_set",
            }
        else:
            mission = self.flight_from_payload(stored_payload)
            # The active-project badge represents flyable/exportable readiness, not
            # merely whether the draft can be parsed. Invalid drafts are still stored
            # verbatim as operator evidence and shown as needing review.
            report = validate_mission(mission, profile, require_exportable_profile=True).to_json()
            _validate_acquisition_observation_contract(
                stored_payload,
                unique_photo_count=sum(bool(waypoint.photo) for waypoint in mission.waypoints),
                unique_waypoint_count=len(mission.waypoints),
            )
            mission_summary = {
                "name": mission.settings.name,
                "waypoint_count": len(mission.waypoints),
                "altitude_m": mission.settings.altitude_m,
                "source": mission.source,
            }
        digest = hashlib.sha256(canonical).hexdigest()
        payload_id = f"mission-{digest[:16]}-{uuid.uuid4().hex[:8]}"
        stored_at = utc_now()
        envelope = {
            "schema": "dronestrata.planner-payload.v1",
            "payload_id": payload_id,
            "sha256": digest,
            "stored_at": stored_at,
            "payload": stored_payload,
            "operator_acknowledgements": acknowledgements,
            "validation_at_store": report,
            "mission_summary": mission_summary,
        }
        self.payload_store_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.payload_store_dir.chmod(0o700)
        destination = self._stored_payload_path(payload_id)
        staging = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex[:8]}")
        try:
            with staging.open("x", encoding="utf-8") as handle:
                json.dump(envelope, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            staging.chmod(0o600)
            os.replace(staging, destination)
            destination.chmod(0o600)
            _fsync_directory(destination.parent)
        finally:
            staging.unlink(missing_ok=True)
        self.log.record(
            "planner-payload-store",
            "Stored a hash-verified planner payload for mission export and installation.",
            payload_id=payload_id,
            sha256=digest,
            waypoint_count=mission_summary["waypoint_count"],
            segment_count=mission_summary.get("segment_count", 1),
            validation_ok=bool(report.get("ok")),
            rollback=f"Delete {destination} to remove this stored mission payload.",
        )
        return {
            "ok": True,
            "payload_id": payload_id,
            "sha256": digest,
            "stored_at": stored_at,
            "validation_ok": bool(report.get("ok")),
            "validation": report,
            "mission_summary": mission_summary,
        }

    def get_planner_payload(
        self,
        payload_id: str | None = None,
        *,
        sha256: str | None = None,
    ) -> dict[str, Any]:
        if payload_id is None:
            expected = str(sha256 or "").lower()
            if not re.fullmatch(r"[a-f0-9]{64}", expected):
                raise ValueError("A valid planner payload ID or SHA-256 is required.")
            matches = sorted(self.payload_store_dir.glob(f"mission-{expected[:16]}-*.json")) if self.payload_store_dir.exists() else []
            if not matches:
                raise FileNotFoundError("Stored planner payload hash was not found.")
            path = max(matches, key=lambda item: item.stat().st_mtime_ns)
            payload_id = path.stem
        else:
            path = self._stored_payload_path(payload_id)
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise FileNotFoundError(f"Stored planner payload '{payload_id}' was not found.") from None
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Stored planner payload '{payload_id}' is unreadable: {exc}") from exc
        if envelope.get("schema") != "dronestrata.planner-payload.v1" or envelope.get("payload_id") != payload_id:
            raise ValueError("Stored planner payload metadata is invalid.")
        payload = envelope.get("payload")
        canonical = self._canonical_payload(payload)
        actual = hashlib.sha256(canonical).hexdigest()
        recorded = str(envelope.get("sha256") or "").lower()
        if actual != recorded:
            raise ValueError("Stored planner payload failed its SHA-256 integrity check.")
        if sha256 is not None and actual != str(sha256).lower():
            raise ValueError("Stored planner payload does not match the requested SHA-256.")
        mission_summary = envelope.get("mission_summary")
        if not isinstance(mission_summary, dict):
            if is_segmented_mission_payload(payload):
                mission_set, missions = missions_from_segmented_payload(payload, self.profile_path)
                report = validate_segmented_mission_set(
                    missions,
                    mission_set,
                    self.load_profile(),
                    require_exportable_profile=True,
                )
                mission_summary = {
                    "name": str(
                        mission_set.get("original_mission_name")
                        or (missions[0].settings.name if missions else "mission_set")
                    ),
                    "waypoint_count": int(report["unique_waypoint_count"]),
                    "photo_count": int(report["unique_photo_count"]),
                    "executed_photo_action_count": int(report["executed_photo_action_count"]),
                    "segment_count": len(missions),
                    "segment_waypoint_limit": int(report["segment_waypoint_limit"]),
                    "source": "segmented_mission_set",
                }
            else:
                mission = mission_from_dict(payload.get("mission", payload), self.profile_path)
                mission_summary = {
                    "name": mission.settings.name,
                    "waypoint_count": len(mission.waypoints),
                    "altitude_m": mission.settings.altitude_m,
                    "source": mission.source,
                }
        stored_acknowledgements = envelope.get("operator_acknowledgements")
        if stored_acknowledgements is None:
            stored_acknowledgements = {}
        return {
            "ok": True,
            "payload_id": payload_id,
            "sha256": actual,
            "stored_at": envelope.get("stored_at"),
            "payload": payload,
            "operator_acknowledgements": stored_acknowledgements,
            "validation_at_store": envelope.get("validation_at_store"),
            "validation": envelope.get("validation_at_store"),
            "mission_summary": mission_summary,
        }

    def validate_stored_planner_payload(
        self,
        payload_id: str,
        *,
        sha256: str | None = None,
        require_exportable: bool = False,
    ) -> dict[str, Any]:
        stored = self.get_planner_payload(payload_id, sha256=sha256)
        current = self.validate_payload(stored["payload"], require_exportable=require_exportable)
        return {**stored, **current, "integrity_ok": True}

    def delete_planner_payload(self, payload_id: str) -> dict[str, Any]:
        path = self._stored_payload_path(payload_id)
        stored = self.get_planner_payload(payload_id)
        path.unlink()
        _fsync_directory(path.parent)
        self.log.record(
            "planner-payload-delete",
            "Deleted a stored planner payload at the operator's request.",
            payload_id=payload_id,
            sha256=stored["sha256"],
        )
        return {"ok": True, "payload_id": payload_id, "sha256": stored["sha256"]}

    def resolve_planner_payload(
        self,
        payload: dict[str, Any],
        *,
        include_stored_acknowledgements: bool = False,
    ) -> dict[str, Any]:
        """Resolve a stored-payload reference, otherwise return an inline payload."""

        if not isinstance(payload, dict):
            raise ValueError("Planner payload must be a JSON object.")
        payload_id = payload.get("planner_payload_id") or payload.get("payload_id")
        if payload_id and "mission" not in payload and "settings" not in payload:
            stored = self.get_planner_payload(str(payload_id), sha256=payload.get("payload_sha256") or payload.get("sha256"))
            resolved = stored["payload"]
            if include_stored_acknowledgements and stored.get("operator_acknowledgements") and not resolved.get("user_acknowledgements"):
                resolved = json.loads(json.dumps(resolved, allow_nan=False))
                resolved["user_acknowledgements"] = stored["operator_acknowledgements"]
            return resolved
        return payload

    def validate_payload(self, payload: dict[str, Any], *, require_exportable: bool = False) -> dict[str, Any]:
        profile = self.load_profile()
        resolved = self.resolve_planner_payload(payload)
        if is_segmented_mission_payload(resolved):
            mission_set, missions = missions_from_segmented_payload(resolved, self.profile_path)
            report = validate_segmented_mission_set(
                missions,
                mission_set,
                profile,
                require_exportable_profile=require_exportable,
            )
            _validate_acquisition_observation_contract(
                resolved,
                unique_photo_count=int(report["unique_photo_count"]),
                unique_waypoint_count=int(report["unique_waypoint_count"]),
                executed_photo_action_count=int(report["executed_photo_action_count"]),
            )
            structural, overridable = split_blocking_codes(report)
            return {
                "mission_set": mission_set,
                "mission_segments": [mission.to_json() for mission in missions],
                "validation": report,
                "override_policy": {"structural_codes": structural, "overridable_codes": overridable},
            }
        mission = self.flight_from_payload(payload)
        _validate_acquisition_observation_contract(
            resolved,
            unique_photo_count=sum(bool(waypoint.photo) for waypoint in mission.waypoints),
            unique_waypoint_count=len(mission.waypoints),
        )
        report = validate_mission(mission, profile, require_exportable_profile=require_exportable)
        structural, overridable = split_blocking_codes(report)
        return {
            "mission": mission.to_json(),
            "validation": report.to_json(),
            "override_policy": {"structural_codes": structural, "overridable_codes": overridable},
        }

    def build_bundle_bytes(self, payload: dict[str, Any], *, package: str = "audit") -> tuple[bytes, str, str]:
        payload = self.resolve_planner_payload(payload, include_stored_acknowledgements=True)
        if isinstance(payload, dict):
            probe_payload = payload.get("capability_probe")
            if isinstance(probe_payload, dict):
                return self._build_capability_probe(probe_payload)
            segments = payload.get("mission_segments")
            if isinstance(segments, list) and segments:
                return self._build_segmented_bundle(payload, segments, package=package)
        profile = self.load_profile()
        mission = self.flight_from_payload(payload)
        acquisition_manifest = _validate_acquisition_observation_contract(
            payload,
            unique_photo_count=sum(bool(waypoint.photo) for waypoint in mission.waypoints),
            unique_waypoint_count=len(mission.waypoints),
        )
        if acquisition_manifest is not None:
            if package in {"kmz", "instructions"}:
                raise ValueError(
                    "Evidence-optimized missions require an audit or simulation package so the acquisition manifest is not discarded."
                )
        report = validate_mission(mission, profile, require_exportable_profile=package != "simulation")
        override_record = _require_valid_report(report, subject="Mission export", override=payload.get("operator_override"))
        if override_record:
            self.log.record(
                "mission-export-override",
                "Operator exported a mission despite blocking validation checks.",
                codes=override_record["overridden_codes"],
                reason=override_record["reason"],
            )
        kmz = build_kmz_bytes(mission, profile)
        digest = sha256_data(kmz)
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in mission.settings.name) or "mission"
        if package == "kmz":
            return kmz, f"{name}.kmz", "application/vnd.google-earth.kmz"
        user_acknowledgements = payload.get("user_acknowledgements") or {}
        obstacle_avoidance = dict(payload.get("obstacle_avoidance", {}))
        manifest = build_export_manifest(
            mission,
            profile,
            report,
            kmz_sha256=digest,
            user_acknowledgements=user_acknowledgements,
            obstacle_avoidance=obstacle_avoidance,
        )
        if override_record:
            manifest["operator_override"] = override_record
        if acquisition_manifest is not None:
            manifest["acquisition"] = {
                "schema": acquisition_manifest["schema"],
                "sha256": acquisition_manifest["integrity"]["sha256"],
                "target_product_tier": acquisition_manifest.get("target_product_tier"),
                "photograph_count": len(acquisition_manifest["images"]),
                "audit_member": f"{name}.acquisition_manifest.json",
            }
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{name}.kmz", kmz)
            if override_record:
                zf.writestr(f"{name}.operator_override.json", json.dumps(override_record, indent=2, sort_keys=True))
            zf.writestr(f"{name}.how_to_load_in_dji_fly.html", _instructions_html(name, digest, obstacle_avoidance, mission))
            if package != "instructions":
                zf.writestr(f"{name}.manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
                zf.writestr(f"{name}.mission.json", json.dumps(mission.to_json(), indent=2, sort_keys=True))
                zf.writestr(f"{name}.validation.json", json.dumps(report.to_json(), indent=2, sort_keys=True))
                zf.writestr(f"{name}.user_acknowledgements.json", json.dumps(user_acknowledgements, indent=2, sort_keys=True))
                zf.writestr(f"{name}.obstacle_avoidance_note.txt", _obstacle_note(obstacle_avoidance))
                zf.writestr(f"{name}.camera_capture_note.txt", _camera_capture_note(mission, profile))
                zf.writestr(f"{name}.dangerous_assumptions.txt", "\n".join(report.dangerous_assumptions) + "\n")
                zf.writestr(f"{name}.checksum_manifest.json", json.dumps({"kmz_sha256": digest}, indent=2, sort_keys=True))
                if acquisition_manifest is not None:
                    zf.writestr(
                        f"{name}.acquisition_manifest.json",
                        json.dumps(acquisition_manifest, indent=2, sort_keys=True),
                    )
            zf.writestr(f"{name}.backup_instructions.txt", "\n".join(manifest["backup_instructions"]) + "\n")
        return buffer.getvalue(), f"{name}.export.zip", "application/zip"

    def _build_capability_probe(self, probe_payload: dict[str, Any]) -> tuple[bytes, str, str]:
        profile = self.load_profile()
        if not profile.is_exportable():
            raise ValueError("Capability probe export requires a verified, exportable DJI Fly profile.")
        origin_data = probe_payload.get("origin") or {}
        origin = Point(
            lat=float(origin_data.get("lat", 0.0)),
            lon=float(origin_data.get("lon", 0.0)),
            alt_m=float(origin_data["alt_m"]) if origin_data.get("alt_m") is not None else None,
        )
        data, _manifest = build_capability_probe_package(
            profile,
            origin=origin,
            altitude_m=float(probe_payload.get("altitude_m") or 35.0),
            speed_mps=float(probe_payload.get("speed_mps") or 2.5),
            distance_interval_m=float(probe_payload.get("distance_interval_m") or 15.0),
            time_interval_s=float(probe_payload.get("time_interval_s") or 3.0),
        )
        base_name = str(probe_payload.get("name") or "dronestrata_device_capability_probe")
        safe_name = _safe_filename(base_name, fallback="probe")
        return data, f"{safe_name}.zip", "application/zip"

    def _build_segmented_bundle(self, payload: dict[str, Any], segments: list[Any], *, package: str) -> tuple[bytes, str, str]:
        profile = self.load_profile()
        missions = [mission_from_dict(segment, self.profile_path) for segment in segments]
        mission_set = dict(payload.get("mission_set") or {})
        aggregate = validate_segmented_mission_set(
            missions,
            mission_set,
            profile,
            require_exportable_profile=package != "simulation",
        )
        override_record = _require_valid_report(aggregate, subject="Mission-set export", override=payload.get("operator_override"))
        if override_record:
            self.log.record(
                "mission-export-override",
                "Operator exported a segmented mission set despite blocking validation checks.",
                codes=override_record["overridden_codes"],
                reason=override_record["reason"],
            )
        base_name = str(mission_set.get("original_mission_name") or missions[0].settings.name or "mission")
        safe_name = _safe_filename(base_name, fallback="mission")
        acquisition_manifest = _validate_acquisition_observation_contract(
            payload,
            unique_photo_count=int(aggregate["unique_photo_count"]),
            unique_waypoint_count=int(aggregate["unique_waypoint_count"]),
            executed_photo_action_count=int(aggregate["executed_photo_action_count"]),
        )
        if acquisition_manifest is not None:
            mission_set["acquisition"] = {
                "schema": acquisition_manifest["schema"],
                "sha256": acquisition_manifest["integrity"]["sha256"],
                "target_product_tier": acquisition_manifest.get("target_product_tier"),
                "photograph_count": int(aggregate["unique_photo_count"]),
                "audit_member": f"{safe_name}.acquisition_manifest.json",
            }
        data, _manifest = build_segmented_export_bundle(
            missions,
            profile,
            package=package,
            mission_set=mission_set,
            user_acknowledgements=payload.get("user_acknowledgements") or {},
            obstacle_avoidance=dict(payload.get("obstacle_avoidance") or {}),
        )
        if acquisition_manifest is not None:
            source = io.BytesIO(data)
            target = io.BytesIO()
            with zipfile.ZipFile(source, "r") as existing, zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as updated:
                for info in existing.infolist():
                    updated.writestr(info, existing.read(info.filename))
                updated.writestr(
                    f"{safe_name}.acquisition_manifest.json",
                    json.dumps(acquisition_manifest, indent=2, sort_keys=True),
                )
            data = target.getvalue()
        return data, f"{safe_name}.segmented_mission_set.zip", "application/zip"

    def validate_wpml_bundle(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = self.resolve_planner_payload(payload)
        profile = self.load_profile()
        if is_segmented_mission_payload(payload):
            mission_set, missions = missions_from_segmented_payload(payload, self.profile_path)
            validation = validate_segmented_mission_set(
                missions,
                mission_set,
                profile,
                require_exportable_profile=True,
            )
            _validate_acquisition_observation_contract(
                payload,
                unique_photo_count=int(validation["unique_photo_count"]),
                unique_waypoint_count=int(validation["unique_waypoint_count"]),
                executed_photo_action_count=int(validation["executed_photo_action_count"]),
            )
            segments: list[dict[str, Any]] = []
            for index, mission in enumerate(missions, start=1):
                kmz = build_kmz_bytes(mission, profile)
                stats = _kmz_stats(kmz)
                audit = audit_mission_commands(kmz, mission)
                segments.append(
                    {
                        "segment": index,
                        "name": mission.settings.name,
                        "kmz_sha256": stats["sha256"],
                        "waypoint_count": stats["waypoint_count"],
                        "take_photo_count": stats["take_photo_count"],
                        "command_audit": audit,
                        "ok": bool(stats["valid"] and audit.get("blocking_ok")),
                    }
                )
            return {
                "ok": bool(validation["ok"] and all(segment["ok"] for segment in segments)),
                "mission_set_validation": validation,
                "segments": segments,
                "segment_count": len(segments),
                "unique_photo_count": validation["unique_photo_count"],
                "executed_photo_action_count": validation["executed_photo_action_count"],
            }
        mission = self.flight_from_payload(payload)
        _validate_acquisition_observation_contract(
            payload,
            unique_photo_count=sum(bool(waypoint.photo) for waypoint in mission.waypoints),
            unique_waypoint_count=len(mission.waypoints),
        )
        kmz = build_kmz_bytes(mission, profile)
        with zipfile.ZipFile(io.BytesIO(kmz), "r") as zf:
            waylines = zf.read("wpmz/waylines.wpml")
        errors: list[str] = []
        with io.BytesIO(kmz) as raw:
            with zipfile.ZipFile(raw):
                pass
        tmp = self._temp_kmz(kmz)
        try:
            errors = verify_kmz_structure(tmp)
            points = parse_wayline_points(waylines)
        finally:
            tmp.unlink(missing_ok=True)
        text = waylines.decode("utf-8", errors="replace")
        stats = _kmz_stats(kmz)
        command_audit = audit_mission_commands(kmz, mission)
        return {
            "ok": not errors and len(points) == len(mission.waypoints) and bool(command_audit.get("blocking_ok")),
            "errors": errors,
            "kmz_sha256": sha256_data(kmz),
            "waypoint_count": len(points),
            "expected_waypoint_count": len(mission.waypoints),
            "take_photo_count": text.count("takePhoto"),
            "gimbal_rotate_count": stats["gimbal_rotate_count"],
            "gimbal_pitch_command_deg": stats["gimbal_pitch_deg"],
            "has_shot_metadata_need": mission.settings.capture_mode == "orthomosaic" and mission.settings.capture_method == "waypoint",
            "altitude_m": sorted({round(wp.altitude_m, 3) for wp in mission.waypoints})[:20],
            "speed_mps": sorted({round((wp.speed_mps or mission.settings.speed_mps), 3) for wp in mission.waypoints})[:20],
            "gimbal_pitch_deg": sorted({round(wp.gimbal_pitch_deg, 3) for wp in mission.waypoints})[:20],
            "command_audit": command_audit,
        }

    def _temp_kmz(self, data: bytes) -> Path:
        # Unique per call: concurrent bundle validations must not share a file.
        path = OP_LOG_DIR / f"tmp_bundle_validation_{uuid.uuid4().hex}.kmz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def _save_profile_atomic(self, profile: CompatibilityProfile) -> None:
        # Concurrent load_profile calls must never observe a half-written file.
        if self.profile_path.exists() and self.profile_path.is_symlink():
            raise ValueError("Active compatibility profile cannot be a symbolic link.")
        self.profile_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = self.profile_path.with_name(f".{self.profile_path.name}.tmp-{uuid.uuid4().hex[:8]}")
        try:
            save_profile(profile, staging)
            # Reopen for an explicit durable flush; profile.save is intentionally
            # format-only and shared with browser tooling.
            with staging.open("r+b") as handle:
                handle.flush()
                os.fsync(handle.fileno())
            staging.chmod(0o600)
            os.replace(staging, self.profile_path)
            self.profile_path.chmod(0o600)
            _fsync_directory(self.profile_path.parent)
        finally:
            staging.unlink(missing_ok=True)

    def waypoint_analyze(self, files: list[dict[str, Any]], *, save_verified_profile: bool = False) -> dict[str, Any]:
        waypoint_files = []
        for item in files:
            raw = base64.b64decode(str(item.get("content_base64") or ""), validate=True)
            waypoint_files.append(
                WaypointFile(
                    path=str(item.get("path") or item.get("filename") or "uploaded"),
                    data=raw,
                    last_modified=item.get("last_modified"),
                )
            )
        report = analyze_waypoint_files(waypoint_files)
        if save_verified_profile:
            profile = derive_profile_from_report(report)
            if profile and report.get("compatibility", {}).get("profile_verified"):
                self._save_profile_atomic(profile)
                report["profile"] = profile.to_json()
        return report

    def waypoint_analyze_path(self, root: str | Path, *, save_verified_profile: bool = False) -> dict[str, Any]:
        """Analyze a waypoint folder the server can reach, including Android MTP phones."""
        install_root, imported = self._resolve_install_root(root, purpose="analyze")
        base = Path(install_root)
        if not base.is_dir():
            raise ValueError(f"Waypoint folder is not reachable from the dronestrata server: {base}")
        waypoint_files: list[WaypointFile] = []
        for item in sorted(base.rglob("*")):
            if not item.is_file():
                continue
            try:
                waypoint_files.append(
                    WaypointFile(
                        path=item.relative_to(base).as_posix(),
                        data=item.read_bytes(),
                        last_modified=item.stat().st_mtime,
                    )
                )
            except OSError:
                continue
        if not waypoint_files:
            raise ValueError(f"No readable files were found under {base}.")
        report = analyze_waypoint_files(waypoint_files)
        if save_verified_profile:
            profile = derive_profile_from_report(report)
            if profile and report.get("compatibility", {}).get("profile_verified"):
                self._save_profile_atomic(profile)
                report["profile"] = profile.to_json()
        return self._attach_bridge(report, imported)

    def import_placeholder(self, filename: str, content_base64: str) -> dict[str, Any]:
        raw = base64.b64decode(content_base64, validate=True)
        inspection = inspect_kmz_bytes(raw, filename)
        return {**inspection.to_json(), "filename": filename}

    def verify_profile_from_placeholder(self, filename: str, content_base64: str) -> dict[str, Any]:
        raw = base64.b64decode(content_base64, validate=True)
        try:
            base = self.load_profile(with_default_camera=False)
        except Exception:
            base = None
        try:
            profile, steps = derive_profile_from_bytes(raw, filename, base_profile=base)
        except ProfileVerificationError as exc:
            inspection = inspect_kmz_bytes(raw, filename)
            return {"ok": False, "error": str(exc), "placeholder": {**inspection.to_json(), "filename": filename}}
        self._save_profile_atomic(profile)
        inspection = inspect_kmz_bytes(raw, filename)
        return {"ok": True, "profile": profile.to_json(), "steps": steps, "placeholder": {**inspection.to_json(), "filename": filename}}

    def discover_waypoint_locations(self, query: str | None = None) -> dict[str, Any]:
        return self.mtp_bridge.discover_waypoint_locations(query)

    def _resolve_install_root(self, waypoint_root: str | Path | None, *, purpose: str) -> tuple[str, dict[str, Any] | None]:
        raw = str(waypoint_root or "")
        if not looks_like_windows_mtp_path(raw):
            return raw, None
        imported = self.mtp_bridge.import_waypoint(raw, purpose=purpose)
        self.log.record(
            "mtp-waypoint-import",
            "Imported Android MTP DJI Fly waypoint folder into a real staging directory.",
            mtp_path=raw,
            mirror_wsl_path=imported.get("mirror_wsl_path"),
            mirror_windows_path=imported.get("mirror_windows_path"),
            rollback="Delete the staging folder under %LOCALAPPDATA%\\DroneStrata\\mtp_waypoint_bridge; this import is a copy and does not modify the phone.",
        )
        return str(imported["mirror_wsl_path"]), imported

    @staticmethod
    def _attach_bridge(result: dict[str, Any], imported: dict[str, Any] | None) -> dict[str, Any]:
        if imported:
            result = dict(result)
            result["mtp_bridge"] = {
                "ok": True,
                "mode": "windows_mtp_bridge",
                "mtp_path": imported.get("mtp_path"),
                "mirror_wsl_path": imported.get("mirror_wsl_path"),
                "mirror_windows_path": imported.get("mirror_windows_path"),
                "item_count": imported.get("item_count"),
            }
            lines = list(result.get("plain_language") or [])
            lines.insert(0, f"Android MTP bridge active: copied phone waypoint folder to {imported.get('mirror_wsl_path')}.")
            result["plain_language"] = lines
        return result

    def scan_install_roots(self, paths: list[str] | None = None) -> dict[str, Any]:
        resolved: list[str] = []
        imports: list[dict[str, Any]] = []
        provided = [str(path) for path in (paths or []) if path]
        if not provided and self.mtp_bridge.available:
            discovery = self.mtp_bridge.discover_waypoint_locations()
            provided = [
                str(item.get("path"))
                for item in discovery.get("candidates", [])
                if item.get("kind") == "dji_waypoint_folder" and item.get("source") == "windows_mtp" and item.get("path")
            ][:1]
        for path in provided:
            if looks_like_windows_mtp_path(path):
                try:
                    mirror, imported = self._resolve_install_root(path, purpose="scan")
                except Exception as exc:
                    return {
                        "roots": [],
                        "states": {
                            "device_not_found": True,
                            "waypoint_folder_found": False,
                            "placeholder_selected": False,
                            "backup_created": False,
                            "mission_installed": False,
                            "verification_passed": False,
                            "manual_check_required": True,
                        },
                        "errors": [str(exc)],
                        "plain_language": ["The Android phone is visible through Windows MTP, but dronestrata could not copy the waypoint folder into staging."],
                        "mtp_bridge": {"ok": False, "error": str(exc), "mode": "windows_mtp_bridge"},
                    }
                resolved.append(mirror)
                imports.append(imported)
            else:
                resolved.append(path)
        result = self._scan_real_roots(resolved)
        if imports:
            result = self._attach_bridge(result, imports[0])
            result["mtp_bridge"]["imports"] = imports
        return result

    def _scan_real_roots(self, paths: list[str]) -> dict[str, Any]:
        roots = detect_waypoint_roots(paths)
        return {
            "roots": roots,
            "states": {
                "device_not_found": not roots,
                "waypoint_folder_found": bool(roots),
                "placeholder_selected": bool(roots and roots[0].get("selected_placeholder")),
                "backup_created": False,
                "mission_installed": False,
                "verification_passed": False,
                "manual_check_required": True,
            },
            "plain_language": [f"Found {len(roots)} waypoint folder candidate(s)."] if roots else [
                "No DJI Fly waypoint folder was detected automatically."
            ],
        }

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _validate_plan_id(plan_id: str) -> str:
        value = str(plan_id or "").strip()
        if not re.fullmatch(r"dji-plan-[a-f0-9]{32}", value):
            raise ValueError("A valid DJI Fly preview plan ID is required.")
        return value

    def _install_plan_path(self, plan_id: str) -> Path:
        return self.install_plan_dir / f"{self._validate_plan_id(plan_id)}.json"

    def _write_install_plan(self, record: dict[str, Any]) -> None:
        self.install_plan_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.install_plan_dir.chmod(0o700)
        except OSError:
            pass
        value = json.loads(json.dumps(record, ensure_ascii=True, allow_nan=False))
        value.pop("record_sha256", None)
        value["record_sha256"] = hashlib.sha256(self._canonical_payload(value)).hexdigest()
        destination = self._install_plan_path(str(value.get("plan_id") or ""))
        staging = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex}")
        with self._plan_write_lock:
            try:
                with staging.open("x", encoding="utf-8") as handle:
                    json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                staging.chmod(0o600)
                os.replace(staging, destination)
                destination.chmod(0o600)
                _fsync_directory(destination.parent)
            finally:
                staging.unlink(missing_ok=True)

    def _load_install_plan(self, plan_id: str, *, require_ready: bool = True) -> dict[str, Any]:
        path = self._install_plan_path(plan_id)
        if path.is_symlink():
            raise ValueError("DJI Fly preview plan cannot be a symbolic link.")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ValueError("DJI Fly preview plan was not found; preview the install again.") from None
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"DJI Fly preview plan is unreadable: {exc}") from exc
        if not isinstance(value, dict) or value.get("schema") != "dronestrata.dji-install-plan.v1" or value.get("plan_id") != plan_id:
            raise ValueError("DJI Fly preview plan metadata is invalid.")
        recorded_hash = str(value.get("record_sha256") or "")
        unhashed = dict(value)
        unhashed.pop("record_sha256", None)
        if recorded_hash != hashlib.sha256(self._canonical_payload(unhashed)).hexdigest():
            raise ValueError("DJI Fly preview plan failed its integrity check; preview again.")
        if require_ready and value.get("status") != "ready":
            raise ValueError("This DJI Fly preview plan was already used or invalidated; preview again.")
        if require_ready and float(value.get("expires_at_epoch") or 0) <= time.time():
            value["status"] = "expired"
            value["expired_at"] = utc_now()
            self._write_install_plan(value)
            raise ValueError("This DJI Fly preview expired; preview again to recheck the device files.")
        return value

    @staticmethod
    def _target_identity(raw_root: str, resolved_root: str | None = None) -> dict[str, str]:
        if looks_like_windows_mtp_path(raw_root):
            normalized = re.sub(r"/+", "/", raw_root.strip().replace("\\", "/")).rstrip("/").casefold()
            return {"kind": "windows_mtp", "identity": normalized, "operator_path": raw_root}
        root = coerce_waypoint_root(resolved_root or raw_root)
        return {"kind": "filesystem", "identity": os.path.normcase(str(root)), "resolved_root": str(root)}

    @staticmethod
    def _public_install_plan(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "plan_id": record["plan_id"],
            "status": record["status"],
            "created_at": record["created_at"],
            "expires_at": record["expires_at"],
            "mission_sha256": record["mission_sha256"],
            "profile_sha256": record["profile_sha256"],
            "target": record["target"],
            "placeholder": record["placeholder"],
            "install_mode": record.get("install_mode") or "replace_placeholder",
            "planned_mission_ids": list(record.get("planned_mission_ids") or []),
            "preimage_sha256": (record.get("preconditions") or {}).get("preimage_sha256"),
        }

    def _mission_install_inputs(
        self,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], list[Any], dict[str, Any] | None, CompatibilityProfile, str, str]:
        resolved = self.resolve_planner_payload(payload)
        canonical = self._canonical_payload(resolved)
        mission_sha256 = hashlib.sha256(canonical).hexdigest()
        if self.profile_path.is_symlink():
            raise ValueError("Active compatibility profile cannot be a symbolic link.")
        # mission_from_dict may consult the profile for generated routes. Read
        # around that operation so mission geometry and the bound profile hash
        # always describe the same immutable snapshot.
        for _attempt in range(3):
            profile_bytes = self.profile_path.read_bytes()
            if is_segmented_mission_payload(resolved):
                mission_set, missions = missions_from_segmented_payload(resolved, self.profile_path)
            else:
                mission_set = None
                missions = [mission_from_dict(resolved.get("mission", resolved), self.profile_path)]
            if self.profile_path.read_bytes() == profile_bytes:
                break
        else:
            raise RuntimeError("Active controller profile is changing; wait for verification to finish and preview again.")
        profile = profile_from_dict(json.loads(profile_bytes.decode("utf-8")))
        if profile.camera is None:
            profile.camera = DEFAULT_CAMERA
        if mission_set is not None:
            validation = validate_segmented_mission_set(
                missions,
                mission_set,
                profile,
                require_exportable_profile=True,
            )
            _validate_acquisition_observation_contract(
                resolved,
                unique_photo_count=int(validation["unique_photo_count"]),
                unique_waypoint_count=int(validation["unique_waypoint_count"]),
                executed_photo_action_count=int(validation["executed_photo_action_count"]),
            )
        else:
            mission = missions[0]
            _validate_acquisition_observation_contract(
                resolved,
                unique_photo_count=sum(bool(waypoint.photo) for waypoint in mission.waypoints),
                unique_waypoint_count=len(mission.waypoints),
            )
        profile_sha256 = hashlib.sha256(profile_bytes).hexdigest()
        return resolved, missions, mission_set, profile, mission_sha256, profile_sha256

    def _record_plan_result(self, plan: dict[str, Any], result: dict[str, Any]) -> None:
        updated = dict(plan)
        updated["status"] = "applied" if result.get("ok") else "failed"
        updated["completed_at"] = utc_now()
        updated["result"] = {
            "ok": bool(result.get("ok")),
            "backup_dir": result.get("backup_dir"),
            "backup_manifest_sha256": result.get("backup_manifest_sha256"),
            "rollback_supported": bool(result.get("rollback_supported")),
            "error": result.get("error"),
        }
        self._write_install_plan(updated)

    def plan_install_transaction(self, waypoint_root: str | Path, payload: dict[str, Any], selector: str | None = None) -> dict[str, Any]:
        raw_root = str(waypoint_root or "")
        try:
            mirror, imported = self._resolve_install_root(waypoint_root, purpose="preview")
        except Exception as exc:
            if looks_like_windows_mtp_path(str(waypoint_root or "")):
                return {"ok": False, "errors": [str(exc)], "mtp_bridge": {"ok": False, "error": str(exc), "mode": "windows_mtp_bridge"}}
            raise
        _resolved, missions, mission_set, profile, mission_sha256, profile_sha256 = self._mission_install_inputs(payload)
        if mission_set is not None:
            result = plan_add_mission_set(
                mirror,
                missions,
                profile,
                mission_set,
                template_selector=selector,
            )
        else:
            result = plan_install(mirror, missions[0], profile, placeholder_selector=selector)
        if result.get("ok"):
            now = time.time()
            expires = now + self.install_plan_ttl_seconds
            plan_id = f"dji-plan-{uuid.uuid4().hex}"
            placeholder = dict(result.get("placeholder") or {})
            record = {
                "schema": "dronestrata.dji-install-plan.v1",
                "plan_id": plan_id,
                "status": "ready",
                "created_at": utc_now(),
                "created_at_epoch": now,
                "expires_at": datetime.fromtimestamp(expires, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                "expires_at_epoch": expires,
                "mission_sha256": mission_sha256,
                "profile_sha256": profile_sha256,
                "install_mode": result.get("install_mode") or "replace_placeholder",
                "generated_kmz_sha256": (
                    [item.get("generated", {}).get("sha256") for item in result.get("planned_missions", [])]
                    if mission_set is not None
                    else (result.get("generated") or {}).get("sha256")
                ),
                "target": self._target_identity(raw_root, mirror),
                "preview_resolved_root": str(coerce_waypoint_root(mirror)),
                "placeholder": {
                    "folder_name": placeholder.get("folder_name"),
                    "mission_id": placeholder.get("mission_id"),
                    "kmz_name": placeholder.get("kmz_name"),
                },
                "preconditions": result.get("preconditions"),
                "planned_mission_ids": list(result.get("planned_mission_ids") or []),
            }
            self._write_install_plan(record)
            public = self._public_install_plan(record)
            result = {
                **result,
                "plan_id": plan_id,
                "expires_at": record["expires_at"],
                "mission_sha256": mission_sha256,
                "profile_sha256": profile_sha256,
                "placeholder_selector": record["placeholder"]["folder_name"],
                "rollback_supported": imported is None,
                "write_count": len(result.get("actions") or []),
                "hash_verified": True,
                "plan": public,
            }
        self.log.record(
            "install-dry-run",
            "DJI Fly transactional install dry-run generated.",
            waypoint_root=str(waypoint_root),
            ok=bool(result.get("ok")),
            plan_id=result.get("plan_id"),
            mission_sha256=mission_sha256,
            profile_sha256=profile_sha256,
        )
        return self._attach_bridge(result, imported)

    def apply_install_transaction(
        self,
        waypoint_root: str | Path,
        payload: dict[str, Any],
        selector: str | None = None,
        *,
        plan_id: str | None = None,
    ) -> dict[str, Any]:
        raw = str(waypoint_root or "")
        plan = self._load_install_plan(self._validate_plan_id(str(plan_id or "")))
        _resolved, missions, mission_set, profile, mission_sha256, profile_sha256 = self._mission_install_inputs(payload)
        if mission_sha256 != plan.get("mission_sha256"):
            raise ValueError("The active mission changed after preview; preview the DJI Fly install again.")
        if profile_sha256 != plan.get("profile_sha256"):
            raise ValueError("The active controller profile changed after preview; preview the DJI Fly install again.")
        current_target = self._target_identity(raw)
        if current_target.get("kind") != (plan.get("target") or {}).get("kind") or current_target.get("identity") != (plan.get("target") or {}).get("identity"):
            raise ValueError("The selected DJI Fly waypoint root changed after preview.")
        planned_placeholder = str((plan.get("placeholder") or {}).get("folder_name") or "")
        planned_mode = str(plan.get("install_mode") or "replace_placeholder")
        if (mission_set is not None) != (planned_mode == "add_mission_set"):
            raise ValueError("The mission install mode changed after preview; preview the DJI Fly import again.")
        if selector and selector != planned_placeholder:
            raise ValueError("The selected DJI Fly placeholder changed after preview.")

        applying = dict(plan)
        applying["status"] = "applying"
        applying["apply_started_at"] = utc_now()
        self._write_install_plan(applying)
        mirror: str
        imported: dict[str, Any] | None
        try:
            mirror, imported = self._resolve_install_root(raw, purpose=f"apply_{plan['plan_id'][-8:]}")
            expected_preimage = dict(plan.get("preconditions") or {})
            if imported:
                # MTP has no stable filesystem root. Re-import the phone and
                # compare content while intentionally ignoring the fresh mirror path.
                if self._sha256_file(self.profile_path) != profile_sha256:
                    raise ValueError("The active controller profile changed while reading the phone; preview again.")
                if mission_set is not None:
                    fresh = plan_add_mission_set(
                        mirror,
                        missions,
                        profile,
                        mission_set,
                        template_selector=planned_placeholder,
                        planned_mission_ids=list(plan.get("planned_mission_ids") or []),
                    )
                else:
                    fresh = plan_install(mirror, missions[0], profile, placeholder_selector=planned_placeholder)
                if not fresh.get("ok") or not preimages_match(expected_preimage, fresh.get("preconditions") or {}, ignore_root=True):
                    result = {
                        "ok": False,
                        "mode": "apply",
                        "error": "Phone waypoint data changed after preview; no phone files were modified.",
                        "precondition_failed": True,
                        "rollback_supported": False,
                    }
                    self._record_plan_result(plan, result)
                    return self._attach_bridge(result, imported)
                expected_preimage = dict(fresh["preconditions"])
            if self.profile_path.is_symlink() or self._sha256_file(self.profile_path) != profile_sha256:
                raise ValueError("The active controller profile changed during apply; no DJI files were modified.")
            if mission_set is not None:
                result = apply_add_mission_set(
                    mirror,
                    missions,
                    profile,
                    mission_set,
                    template_selector=planned_placeholder,
                    planned_mission_ids=list(plan.get("planned_mission_ids") or []),
                    expected_preimage=expected_preimage,
                )
            else:
                result = apply_install(
                    mirror,
                    missions[0],
                    profile,
                    placeholder_selector=planned_placeholder,
                    expected_preimage=expected_preimage,
                )
        except Exception as exc:
            failed = {"ok": False, "mode": "apply", "error": str(exc), "rollback_supported": False if looks_like_windows_mtp_path(raw) else True}
            self._record_plan_result(plan, failed)
            raise
        self.log.external_write(
            waypoint_root,
            "DJI Fly mission-folder transaction apply endpoint was invoked.",
            "For filesystem installs, use the returned verified backup receipt. Windows MTP installs explicitly do not claim automatic rollback support.",
        )
        result = self._attach_bridge(result, imported)
        if not imported or not result.get("ok"):
            self._record_plan_result(plan, result)
            self.log.record(
                "install-apply",
                "DJI Fly transactional install apply completed.",
                waypoint_root=str(waypoint_root),
                ok=bool(result.get("ok")),
                backup_dir=result.get("backup_dir"),
                plan_id=plan["plan_id"],
            )
            return result
        result = self._export_apply_to_phone(raw, mirror, result)
        self._record_plan_result(plan, result)
        self.log.record(
            "install-apply",
            "DJI Fly transactional install apply completed.",
            waypoint_root=str(waypoint_root),
            ok=bool(result.get("ok")),
            backup_dir=result.get("backup_dir"),
            plan_id=plan["plan_id"],
            rollback_supported=bool(result.get("rollback_supported")),
        )
        return result

    def _export_apply_to_phone(self, mtp_path: str, mirror: str, result: dict[str, Any]) -> dict[str, Any]:
        staging_backup = result.get("backup_dir")
        # A local mirror backup cannot compensate a Windows Shell/MTP write.
        # Keep it as debug evidence without presenting it as a phone rollback.
        result["staging_backup_dir"] = staging_backup
        result["backup_dir"] = None
        result["rollback_supported"] = False
        result["rollback_unavailable_reason"] = (
            "Windows MTP does not provide an atomic replace/restore primitive; dronestrata verifies the phone copy but cannot guarantee rollback."
        )
        states = result.setdefault("states", {})
        states["backup_created"] = False
        states["staging_backup_created"] = bool(staging_backup)
        bridge_state = result.setdefault("mtp_bridge", {"ok": True, "mode": "windows_mtp_bridge"})

        export_error: str | None = None
        try:
            exported = self.mtp_bridge.export_changed_files(mtp_path, mirror, result)
        except Exception as exc:
            export_error = str(exc)
            exported = {"ok": False, "error": export_error, "mode": "windows_mtp_bridge"}
        bridge_state["export"] = exported

        # A Windows Shell timeout is not an outcome: MTP may finish some or all
        # asynchronous copies after the PowerShell process loses reliable size
        # metadata. Always re-import the phone and decide from bytes and hashes.
        try:
            phone_verification = self.mtp_bridge.verify_phone_copy(mtp_path, result, exported)
        except Exception as exc:
            phone_verification = {
                "ok": False,
                "error": str(exc),
                "details": {"mode": "phone_reimport_failed"},
            }
        bridge_state["phone_verification"] = phone_verification

        # Additive mission IDs are generated by this exact content-bound plan.
        # A single retry is therefore safe and resumable: the bridge skips
        # already-present planned entries and copies only missing structure.
        retry_error: str | None = None
        if not phone_verification.get("ok") and result.get("install_mode") == "add_mission_set":
            try:
                retry = self.mtp_bridge.export_changed_files(mtp_path, mirror, result)
            except Exception as exc:
                retry_error = str(exc)
                retry = {"ok": False, "error": retry_error, "mode": "windows_mtp_bridge"}
            bridge_state["export_retry"] = retry
            try:
                phone_verification = self.mtp_bridge.verify_phone_copy(mtp_path, result, retry)
            except Exception as exc:
                phone_verification = {
                    "ok": False,
                    "error": str(exc),
                    "details": {"mode": "phone_reimport_failed_after_retry"},
                }
            bridge_state["phone_verification_after_retry"] = phone_verification
            bridge_state["phone_verification"] = phone_verification
            exported = retry

        verified = bool(phone_verification.get("ok"))
        bridge_state["phone_updated"] = verified
        if not verified:
            result["ok"] = False
            failure_parts = [
                value
                for value in (
                    f"initial export: {export_error}" if export_error else None,
                    f"retry export: {retry_error}" if retry_error else None,
                    f"phone verification: {phone_verification.get('error') or phone_verification.get('details')}",
                )
                if value
            ]
            result.setdefault("errors", []).append(
                "Local staging install succeeded, but the Android phone copy could not be verified"
                + (f" ({'; '.join(failure_parts)})" if failure_parts else ".")
            )
            states["mission_installed"] = False
            states["verification_passed"] = False
            return result

        result["ok"] = True
        states["mission_installed"] = True
        states["verification_passed"] = True
        if (
            export_error
            or retry_error
            or "export_retry" in bridge_state
            or not bool((bridge_state.get("export") or {}).get("ok"))
        ):
            result.setdefault("warnings", []).append(
                "Windows MTP reported an incomplete or timed-out transfer attempt, but DroneStrata reconciled it and independently verified the final phone bytes."
            )
        fallback = dict(exported.get("fallback_insert") or {})
        if result.get("install_mode") == "add_mission_set":
            copy_note = (
                f"Added {len(result.get('added_missions') or [])} new numbered mission folders and their root KMZ records to the Android phone through Windows MTP."
            )
        elif fallback:
            copy_note = (
                f"Windows MTP would not overwrite the existing placeholder files, so DroneStrata installed a new verified mission folder named {fallback.get('folder_name')}."
            )
        else:
            copy_note = "Copied the changed mission KMZ, root KMZ, and ShotSnap metadata back to the Android phone through Windows MTP."
        result["plain_language"] = list(result.get("plain_language") or []) + [
            copy_note,
            "Re-copied the phone waypoint folder and verified the installed phone KMZ hashes and photo metadata against the generated mission.",
        ]
        self.log.external_write(
            mtp_path,
            f"Android MTP phone waypoint folder was updated through the Windows Shell bridge. Verification mode: {phone_verification.get('details', {}).get('mode')}.",
            "Automatic rollback is unsupported for Windows MTP. Reopen DJI Fly, verify the mission, and delete/recreate it in DJI Fly if the phone copy is wrong.",
        )
        return result

    def rollback_install(self, waypoint_root: str | Path, backup_dir: str | Path) -> dict[str, Any]:
        if looks_like_windows_mtp_path(str(waypoint_root or "")):
            return {
                "ok": False,
                "rollback_supported": False,
                "rollback_verified": False,
                "error": "Automatic rollback is unavailable for Windows MTP because phone writes cannot be atomically compensated and verified.",
                "recovery": "Open DJI Fly, inspect the saved mission, and delete or recreate it in DJI Fly if it is not correct.",
            }
        root = coerce_waypoint_root(waypoint_root)
        try:
            backup = Path(backup_dir).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            return {"ok": False, "rollback_supported": True, "rollback_verified": False, "error": f"Backup is unavailable: {exc}"}
        receipt: dict[str, Any] | None = None
        if self.install_plan_dir.exists():
            for path in self.install_plan_dir.glob("dji-plan-*.json"):
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    candidate = self._load_install_plan(path.stem, require_ready=False)
                except (OSError, ValueError):
                    continue
                result = candidate.get("result") or {}
                if candidate.get("status") == "applied" and result.get("backup_dir") == str(backup):
                    receipt = candidate
                    break
        if receipt is None:
            return {
                "ok": False,
                "rollback_supported": True,
                "rollback_verified": False,
                "error": "No applied preview-plan receipt authorizes this backup for rollback.",
            }
        target = receipt.get("target") or {}
        if target.get("kind") != "filesystem" or target.get("identity") != os.path.normcase(str(root)):
            return {
                "ok": False,
                "rollback_supported": True,
                "rollback_verified": False,
                "error": "Backup receipt belongs to a different waypoint root.",
            }
        manifest = backup / BACKUP_MANIFEST_NAME
        expected_manifest_hash = str((receipt.get("result") or {}).get("backup_manifest_sha256") or "")
        if not manifest.is_file() or self._sha256_file(manifest) != expected_manifest_hash:
            return {
                "ok": False,
                "rollback_supported": True,
                "rollback_verified": False,
                "error": "Backup manifest does not match the private apply receipt; rollback was refused.",
            }
        restored = rollback_install_backup(root, backup)
        if restored.get("rollback_verified"):
            updated = dict(receipt)
            updated["status"] = "rolled_back"
            updated["rolled_back_at"] = utc_now()
            updated["rollback"] = restored
            self._write_install_plan(updated)
            self.log.rollback_note(
                (
                    "DJI Fly mission-set rollback removed the hash-verified additive entries and retained a recoverable copy."
                    if restored.get("recoverable_removed_copy")
                    else "DJI Fly install rollback restored and hash-verified the recorded preimage."
                ),
                waypoint_root=str(root),
                backup_dir=str(backup),
                restored=restored.get("restored") or restored.get("removed"),
            )
        return restored


def demo_flight_payload() -> dict[str, Any]:
    settings = MissionSettings(
        name="dronestrata_demo_mapping",
        altitude_m=70,
        speed_mps=4.5,
        rth_height_m=80,
        capture_mode="orthomosaic",
        capture_method="waypoint",
        trigger_mode="waypoint",
        manual_interval_required=False,
    )
    points = [
        Point(37.7690, -122.4870, 70).to_json(),
        Point(37.7690, -122.4860, 70).to_json(),
        Point(37.7700, -122.4860, 70).to_json(),
        Point(37.7700, -122.4870, 70).to_json(),
    ]
    return {
        "settings": settings.to_json(),
        "waypoints": [
            {
                "point": p,
                "altitude_m": 70,
                "speed_mps": 4.5,
                "gimbal_pitch_deg": -90,
                "heading_mode": "followWayline",
                "photo": True,
                "risky": False,
            }
            for p in points
        ],
        "source": "dronestrata_demo",
    }


# Backward-compatible method spelling for legacy HTTP endpoints served under /planner/.
FlightPackageService.mission_from_payload = FlightPackageService.flight_from_payload  # type: ignore[attr-defined]
