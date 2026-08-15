# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from .analyzer import NS, inspect_kmz, inspect_kmz_bytes
from .distance_policy import (
    MINI5_PRO_MISSION_DISTANCE_CEILING_M,
    reconcile_mini5_pro_distance_policy,
)
from .models import CameraSpec, CompatibilityProfile, DroneInfo, PayloadInfo


def _int_text(root: ET.Element, query: str) -> int | None:
    element = root.find(query, NS)
    if element is None or element.text is None:
        return None
    return int(element.text.strip())


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[1]
    return tag


def _namespace(tag: str) -> str | None:
    if tag.startswith("{"):
        return tag[1:].split("}", 1)[0]
    return None


def _direct_children(parent: ET.Element, local_name: str) -> list[ET.Element]:
    return [child for child in list(parent) if _local_name(child.tag) == local_name]


def _first_text(parent: ET.Element, local_name: str) -> str | None:
    for child in parent.iter():
        if _local_name(child.tag) == local_name:
            return (child.text or "").strip()
    return None


def _wpml_namespace_from_roots(roots: list[ET.Element], fallback: str = "http://www.dji.com/wpmz/1.0.2") -> str:
    counts: dict[str, int] = {}
    for root in roots:
        for element in root.iter():
            ns = _namespace(element.tag)
            if ns and ns.endswith("/wpmz/1.0.2"):
                counts[ns] = counts.get(ns, 0) + 1
    if not counts:
        return fallback
    return sorted(counts.items(), key=lambda item: item[1], reverse=True)[0][0]


def _action_schema_from_roots(roots: list[ET.Element]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, set[str] | int]] = {}
    for root in roots:
        for group in root.iter():
            if _local_name(group.tag) != "actionGroup":
                continue
            mode = _first_text(group, "actionGroupMode")
            trigger = _first_text(group, "actionTriggerType")
            for action in _direct_children(group, "action"):
                actuator = _first_text(action, "actionActuatorFunc")
                if not actuator:
                    continue
                details = merged.setdefault(
                    actuator,
                    {"occurrences": 0, "actionGroupModes": set(), "actionTriggerTypes": set(), "paramFields": set()},
                )
                details["occurrences"] = int(details["occurrences"]) + 1
                if mode:
                    details["actionGroupModes"].add(mode)  # type: ignore[union-attr]
                if trigger:
                    details["actionTriggerTypes"].add(trigger)  # type: ignore[union-attr]
                for params in _direct_children(action, "actionActuatorFuncParam"):
                    for param in list(params):
                        details["paramFields"].add(_local_name(param.tag))  # type: ignore[union-attr]
    return {
        actuator: {
            "occurrences": int(details["occurrences"]),
            "actionGroupModes": sorted(details["actionGroupModes"]),  # type: ignore[arg-type]
            "actionTriggerTypes": sorted(details["actionTriggerTypes"]),  # type: ignore[arg-type]
            "paramFields": sorted(details["paramFields"]),  # type: ignore[arg-type]
            "status": "verified_from_user_files",
        }
        for actuator, details in sorted(merged.items())
    }


def _trigger_values_from_schema(action_schema: dict[str, Any]) -> set[str]:
    return {
        str(trigger)
        for details in action_schema.values()
        if isinstance(details, dict)
        for trigger in details.get("actionTriggerTypes", [])
    }


def _first_int_by_local(root: ET.Element, field_name: str) -> int | None:
    for element in root.iter():
        if _local_name(element.tag) == field_name and element.text is not None:
            return int(element.text.strip())
    return None


def _read_roots(kmz_path: str | Path) -> list[ET.Element]:
    roots: list[ET.Element] = []
    with zipfile.ZipFile(kmz_path, "r") as zf:
        for entry in ("wpmz/template.kml", "wpmz/waylines.wpml"):
            if entry in zf.namelist():
                roots.append(ET.fromstring(zf.read(entry)))
    return roots


def profile_from_dict(data: dict[str, Any]) -> CompatibilityProfile:
    camera_data = data.get("camera")
    camera = CameraSpec(**camera_data) if camera_data else None
    payload_data = dict(data["payload_info"])
    payload_enum = payload_data.get("payload_enum_value")
    payload_data["payload_enum_value"] = int(payload_enum) if payload_enum is not None else None
    return CompatibilityProfile(
        profile_name=data["profile_name"],
        aircraft_name=data["aircraft_name"],
        dji_fly_version=data.get("dji_fly_version"),
        verified=bool(data.get("verified", False)),
        drone_info=DroneInfo(**data["drone_info"]),
        payload_info=PayloadInfo(**payload_data),
        camera=camera,
        max_waypoints=int(data["max_waypoints"]),
        min_speed_mps=float(data["min_speed_mps"]),
        max_speed_mps=float(data["max_speed_mps"]),
        min_altitude_m=float(data["min_altitude_m"]),
        max_regulatory_altitude_m=float(data["max_regulatory_altitude_m"]),
        max_mission_distance_m=float(data["max_mission_distance_m"]),
        nominal_flight_time_min=float(data["nominal_flight_time_min"]),
        min_battery_reserve_percent=float(data["min_battery_reserve_percent"]),
        action_support=dict(data.get("action_support", {})),
        action_support_status=dict(data.get("action_support_status", {})),
        wpml_namespace=str(data.get("wpml_namespace", "http://www.dji.com/wpmz/1.0.2")),
        action_schema=dict(data.get("action_schema", {})),
        safety_support=dict(data.get("safety_support", {})),
        observed_fields=dict(data.get("observed_fields", {})),
        verified_sample_hashes=list(data.get("verified_sample_hashes", [])),
        field_tested=bool(data.get("field_tested", False)),
        notes=list(data.get("notes", [])),
    )


def load_profile(path: str | Path) -> CompatibilityProfile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return profile_from_dict(data)


def save_profile(profile: CompatibilityProfile, path: str | Path) -> None:
    Path(path).write_text(json.dumps(profile.to_json(), indent=2, sort_keys=True), encoding="utf-8")


def _read_roots_from_zip(zf: zipfile.ZipFile) -> list[ET.Element]:
    roots: list[ET.Element] = []
    for entry in ("wpmz/template.kml", "wpmz/waylines.wpml"):
        if entry in zf.namelist():
            roots.append(ET.fromstring(zf.read(entry)))
    return roots


class ProfileVerificationError(ValueError):
    """Raised when a placeholder KMZ does not contain the expected DJI Fly fields."""


def derive_profile_from_bytes(
    data: bytes,
    label: str,
    base_profile: CompatibilityProfile | None = None,
) -> tuple[CompatibilityProfile, list[dict[str, Any]]]:
    """Derive (or upgrade) a CompatibilityProfile from a placeholder KMZ in memory.

    Returns the resulting profile and a per-step diagnostic list the UI can show
    as friendly progress messages.
    """
    steps: list[dict[str, Any]] = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ProfileVerificationError("file is not a valid .kmz / zip archive") from exc
    steps.append({"key": "file-loaded", "ok": True, "label": "File loaded"})

    inspection = inspect_kmz_bytes(data, label)
    if not inspection.has_template or not inspection.has_waylines:
        raise ProfileVerificationError(
            "KMZ does not look like a DJI Fly waypoint placeholder "
            "(missing wpmz/template.kml or wpmz/waylines.wpml)"
        )
    steps.append({"key": "structure", "ok": True, "label": "DJI mission structure found"})

    roots = _read_roots_from_zip(zf)
    drone_enum = drone_sub = payload_enum = payload_position = None
    for root in roots:
        drone_enum = drone_enum if drone_enum is not None else _first_int_by_local(root, "droneEnumValue")
        drone_sub = drone_sub if drone_sub is not None else _first_int_by_local(root, "droneSubEnumValue")
        payload_enum = payload_enum if payload_enum is not None else _first_int_by_local(root, "payloadEnumValue")
        payload_position = (
            payload_position
            if payload_position is not None
            else _first_int_by_local(root, "payloadPositionIndex")
        )
    if drone_enum is None or payload_position is None:
        raise ProfileVerificationError(
            "KMZ is missing the DJI fields required to verify a Mini 5 Pro profile "
            "(droneEnumValue / payloadPositionIndex)"
        )
    steps.append({"key": "fields", "ok": True, "label": "Mini 5 Pro fields detected"})

    observed_fields: dict[str, str] = {}
    for field_name, status in inspection.classification.items():
        observed_fields[field_name] = status

    base = base_profile
    wpml_namespace = _wpml_namespace_from_roots(
        roots,
        base.wpml_namespace if base else "http://www.dji.com/wpmz/1.0.2",
    )
    action_schema = dict(base.action_schema) if base and base.action_schema else {}
    action_schema.update(_action_schema_from_roots(roots))
    camera = base.camera if base else None
    action_support = (
        dict(base.action_support)
        if base and base.action_support
        else {"takePhoto": False, "gimbalRotate": False, "multipleDistance": False, "multipleTiming": False}
    )
    action_support_status = dict(base.action_support_status) if base and base.action_support_status else {}
    observed_actions = {
        str(value)
        for value in inspection.values.get("actionActuatorFunc", [])
    }
    trigger_values = _trigger_values_from_schema(action_schema)
    if "takePhoto" in observed_actions:
        action_support["takePhoto"] = True
        action_support_status["takePhoto"] = "verified_from_user_files"
    else:
        action_support.setdefault("takePhoto", False)
        action_support_status.setdefault("takePhoto", "unsupported_or_absent_in_user_files")
    for trigger_key in ("multipleDistance", "multipleTiming"):
        if trigger_key in trigger_values:
            action_support[trigger_key] = True
            action_support_status[trigger_key] = "verified_from_user_files"
        else:
            action_support.setdefault(trigger_key, False)
            action_support_status.setdefault(trigger_key, "unsupported_or_absent_in_user_files")
    notes = list(base.notes) if base and base.notes else []
    notes.append(f"Verified against placeholder {label} (sha256 {inspection.sha256[:12]}…).")
    hashes = list(base.verified_sample_hashes) if base else []
    if inspection.sha256 not in hashes:
        hashes.append(inspection.sha256)
    steps.append({"key": "actions", "ok": True, "label": "Camera and action support reviewed"})

    profile = CompatibilityProfile(
        profile_name=base.profile_name if base else "verified-mini5pro-from-dji-fly-placeholder",
        aircraft_name=base.aircraft_name if base else "DJI Mini 5 Pro",
        dji_fly_version=base.dji_fly_version if base else None,
        verified=True,
        drone_info=DroneInfo(
            drone_enum_value=drone_enum,
            drone_sub_enum_value=drone_sub,
            provenance=f"Observed in {label}",
        ),
        payload_info=PayloadInfo(
            payload_enum_value=payload_enum,
            payload_position_index=payload_position,
            payload_lens_index=base.payload_info.payload_lens_index if base else None,
            provenance=f"Observed in {label}",
        ),
        camera=camera,
        max_waypoints=base.max_waypoints if base and base.max_waypoints > 0 else 200,
        min_speed_mps=base.min_speed_mps if base and base.min_speed_mps > 0 else 1.0,
        max_speed_mps=base.max_speed_mps if base and base.max_speed_mps > 0 else 10.0,
        min_altitude_m=base.min_altitude_m if base and base.min_altitude_m > 0 else 20.0,
        max_regulatory_altitude_m=base.max_regulatory_altitude_m if base else 120.0,
        max_mission_distance_m=(
            base.max_mission_distance_m
            if base and base.max_mission_distance_m > 0
            else MINI5_PRO_MISSION_DISTANCE_CEILING_M
        ),
        nominal_flight_time_min=base.nominal_flight_time_min if base and base.nominal_flight_time_min > 0 else 24.0,
        min_battery_reserve_percent=base.min_battery_reserve_percent if base else 30.0,
        action_support=action_support,
        action_support_status=action_support_status,
        wpml_namespace=wpml_namespace,
        action_schema=action_schema,
        safety_support=dict(base.safety_support) if base else {},
        observed_fields=observed_fields,
        verified_sample_hashes=hashes,
        field_tested=base.field_tested if base else False,
        notes=notes,
    )
    reconcile_mini5_pro_distance_policy(profile)
    steps.append({"key": "fingerprint", "ok": True, "label": "Fingerprint saved"})
    return profile, steps


def derive_candidate_profile(kmz_paths: list[str | Path], output_path: str | Path) -> CompatibilityProfile:
    if not kmz_paths:
        raise ValueError("at least one DJI Fly-created KMZ sample is required")
    inspections = [inspect_kmz(path) for path in kmz_paths]
    first_roots = _read_roots(kmz_paths[0])
    all_roots = [root for path in kmz_paths for root in _read_roots(path)]
    drone_enum = drone_sub = payload_enum = payload_position = None
    for root in first_roots:
        drone_enum = drone_enum if drone_enum is not None else _first_int_by_local(root, "droneEnumValue")
        drone_sub = drone_sub if drone_sub is not None else _first_int_by_local(root, "droneSubEnumValue")
        payload_enum = payload_enum if payload_enum is not None else _first_int_by_local(root, "payloadEnumValue")
        payload_position = payload_position if payload_position is not None else _first_int_by_local(root, "payloadPositionIndex")
    if drone_enum is None or payload_position is None:
        raise ValueError("sample KMZ did not contain required droneInfo/payload position fields")
    observed_fields: dict[str, str] = {}
    for inspection in inspections:
        for field, status in inspection.classification.items():
            observed_fields[field] = status
    observed_actions = {
        str(value)
        for inspection in inspections
        for value in inspection.values.get("actionActuatorFunc", [])
    }
    action_schema = _action_schema_from_roots(all_roots)
    trigger_values = _trigger_values_from_schema(action_schema)
    profile = CompatibilityProfile(
        profile_name="candidate-mini5pro-from-dji-fly-samples",
        aircraft_name="DJI Mini 5 Pro",
        dji_fly_version=None,
        verified=False,
        drone_info=DroneInfo(
            drone_enum_value=drone_enum,
            drone_sub_enum_value=drone_sub,
            provenance=f"Observed in {Path(kmz_paths[0]).name}",
        ),
        payload_info=PayloadInfo(
            payload_enum_value=payload_enum,
            payload_position_index=payload_position,
            payload_lens_index=None,
            provenance=f"Observed in {Path(kmz_paths[0]).name}",
        ),
        camera=None,
        max_waypoints=200,
        min_speed_mps=1.0,
        max_speed_mps=10.0,
        min_altitude_m=20.0,
        max_regulatory_altitude_m=120.0,
        max_mission_distance_m=MINI5_PRO_MISSION_DISTANCE_CEILING_M,
        nominal_flight_time_min=24.0,
        min_battery_reserve_percent=30.0,
        action_support={
            "takePhoto": "takePhoto" in observed_actions,
            "gimbalRotate": "gimbalRotate" in observed_actions,
            "gimbalEvenlyRotate": "gimbalEvenlyRotate" in observed_actions,
            "zoom": "zoom" in observed_actions,
            "multipleDistance": "multipleDistance" in trigger_values,
            "multipleTiming": "multipleTiming" in trigger_values,
        },
        action_support_status={
            "takePhoto": "verified_from_user_files" if "takePhoto" in observed_actions else "unsupported_or_absent_in_user_files",
            "multipleDistance": "verified_from_user_files" if "multipleDistance" in trigger_values else "unsupported_or_absent_in_user_files",
            "multipleTiming": "verified_from_user_files" if "multipleTiming" in trigger_values else "unsupported_or_absent_in_user_files",
        },
        wpml_namespace=_wpml_namespace_from_roots(all_roots),
        action_schema=action_schema,
        safety_support={},
        observed_fields=observed_fields,
        verified_sample_hashes=[inspection.sha256 for inspection in inspections],
        field_tested=False,
        notes=[
            "Candidate profile only. Review against the DJI Fly samples, add camera specs with provenance, confirm action support evidence, then set verified=true.",
            "Default waypoint/speed/battery values are conservative placeholders until confirmed by the operator.",
        ],
    )
    reconcile_mini5_pro_distance_policy(profile)
    save_profile(profile, output_path)
    return profile
