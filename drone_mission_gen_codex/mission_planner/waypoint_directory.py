# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import PurePosixPath
from typing import Any
from xml.etree import ElementTree as ET

from .analyzer import (
    KML_NS,
    OFFICIAL_WPML_FIELDS,
    UNSAFE_WITHOUT_SAMPLE,
    WPML_NS,
    WPML_NAMESPACES,
    inspect_kmz_bytes,
)
from .distance_policy import (
    MINI5_PRO_MISSION_DISTANCE_CEILING_M,
    reconcile_mini5_pro_distance_policy,
)
from .models import CameraSpec, CompatibilityProfile, DroneInfo, PayloadInfo


UUID_RE = re.compile(
    r"^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
)
CAPABILITY_RE = re.compile(r"([A-Z_]+)Capability\.json$", re.IGNORECASE)
ZIP_TS = (1980, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class WaypointFile:
    path: str
    data: bytes
    last_modified: float | None = None


def sha256_data(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_path(path: str) -> str:
    parts = [part for part in path.replace("\\", "/").split("/") if part not in {"", "."}]
    return "/".join(parts)


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[1]
    return tag


def _namespace(tag: str) -> str | None:
    if tag.startswith("{"):
        return tag[1:].split("}", 1)[0]
    return None


def _is_wpml_namespace(ns: str | None) -> bool:
    return bool(ns and (ns in WPML_NAMESPACES or "wpmz" in ns))


def files_from_zip_bytes(data: bytes, label: str = "waypoint.zip") -> list[WaypointFile]:
    """Expand a user-supplied zipped waypoint directory in memory.

    KMZ files are returned as opaque files; ordinary zip copies are expanded.
    """
    out: list[WaypointFile] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            path = normalize_path(info.filename)
            if not path:
                continue
            out.append(WaypointFile(path=f"{label}/{path}", data=zf.read(info.filename)))
    return out


def expand_waypoint_inputs(files: list[WaypointFile]) -> list[WaypointFile]:
    expanded: list[WaypointFile] = []
    for item in files:
        suffix = PurePosixPath(item.path.lower()).suffix
        if suffix == ".zip":
            try:
                expanded.extend(files_from_zip_bytes(item.data, PurePosixPath(item.path).name))
            except zipfile.BadZipFile:
                expanded.append(item)
        else:
            expanded.append(item)
    return expanded


def _kind_for_path(path: str) -> str:
    name = PurePosixPath(path).name
    suffix = PurePosixPath(path.lower()).suffix
    if suffix == ".kmz":
        return "kmz"
    if CAPABILITY_RE.search(name):
        return "capability-json"
    if suffix == ".json":
        return "metadata-json"
    if suffix in {".jpg", ".jpeg", ".png"}:
        return "image"
    if suffix == ".zip":
        return "zip"
    return "other"


def _safe_json(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"))


def _parse_capability(path: str, data: bytes) -> dict[str, Any]:
    name = PurePosixPath(path).name
    match = CAPABILITY_RE.search(name)
    cap_type = (match.group(1).upper() if match else name).replace("_CAPABILITY", "")
    result: dict[str, Any] = {
        "path": path,
        "name": name,
        "type": cap_type,
        "status": "confirmed_from_user_files",
        "plain_language": f"Found {cap_type.lower().replace('_', ' ')} capability metadata.",
    }
    try:
        parsed = _safe_json(data)
    except Exception as exc:
        result.update({"valid": False, "error": str(exc)})
        return result
    result["valid"] = True
    result["raw"] = parsed
    if isinstance(parsed, dict):
        for key in ("min", "max", "defaultValue"):
            if key in parsed:
                result[key] = parsed[key]
    elif isinstance(parsed, list):
        result["items"] = parsed
        if all(isinstance(item, str) for item in parsed):
            result["allowed_values"] = parsed
        elif parsed and all(isinstance(item, dict) for item in parsed):
            ranges = []
            for item in parsed:
                ranges.append({
                    "type": item.get("type"),
                    "min": item.get("minValue", item.get("min")),
                    "max": item.get("maxValue", item.get("max")),
                    "default": item.get("defaultValue"),
                })
            result["ranges"] = ranges
    return result


def _values_by_local(root: ET.Element) -> dict[str, set[str]]:
    values: dict[str, set[str]] = defaultdict(set)
    for element in root.iter():
        if not _is_wpml_namespace(_namespace(element.tag)):
            continue
        text = (element.text or "").strip()
        if text and len(text) <= 160:
            values[_local_name(element.tag)].add(text)
    return values


def _xml_snippet(data: bytes, limit: int = 900) -> str:
    text = data.decode("utf-8", errors="replace")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _direct_children(parent: ET.Element, local_name: str) -> list[ET.Element]:
    return [child for child in list(parent) if _local_name(child.tag) == local_name]


def _first_text(parent: ET.Element, local_name: str) -> str | None:
    for child in parent.iter():
        if _local_name(child.tag) == local_name:
            return (child.text or "").strip()
    return None


def _extract_action_schema(root: ET.Element) -> dict[str, dict[str, Any]]:
    schema: dict[str, dict[str, set[str] | int]] = {}
    for group in root.iter():
        if _local_name(group.tag) != "actionGroup" or not _is_wpml_namespace(_namespace(group.tag)):
            continue
        group_mode = _first_text(group, "actionGroupMode")
        trigger_type = _first_text(group, "actionTriggerType")
        for action in _direct_children(group, "action"):
            actuator = _first_text(action, "actionActuatorFunc")
            if not actuator:
                continue
            item = schema.setdefault(
                actuator,
                {
                    "occurrences": 0,
                    "actionGroupModes": set(),
                    "actionTriggerTypes": set(),
                    "paramFields": set(),
                },
            )
            item["occurrences"] = int(item["occurrences"]) + 1
            if group_mode:
                item["actionGroupModes"].add(group_mode)  # type: ignore[union-attr]
            if trigger_type:
                item["actionTriggerTypes"].add(trigger_type)  # type: ignore[union-attr]
            params = _direct_children(action, "actionActuatorFuncParam")
            if params:
                for param in list(params[0]):
                    item["paramFields"].add(_local_name(param.tag))  # type: ignore[union-attr]
    return {
        actuator: {
            "occurrences": int(details["occurrences"]),
            "actionGroupModes": sorted(details["actionGroupModes"]),  # type: ignore[arg-type]
            "actionTriggerTypes": sorted(details["actionTriggerTypes"]),  # type: ignore[arg-type]
            "paramFields": sorted(details["paramFields"]),  # type: ignore[arg-type]
        }
        for actuator, details in sorted(schema.items())
    }


def _merge_action_schema(kmz_reports: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, set[str] | int]] = {}
    for report in kmz_reports:
        for actuator, details in report.get("action_schema", {}).items():
            item = merged.setdefault(
                str(actuator),
                {
                    "occurrences": 0,
                    "actionGroupModes": set(),
                    "actionTriggerTypes": set(),
                    "paramFields": set(),
                    "sources": set(),
                },
            )
            item["occurrences"] = int(item["occurrences"]) + int(details.get("occurrences", 0))
            item["actionGroupModes"].update(str(v) for v in details.get("actionGroupModes", []))  # type: ignore[union-attr]
            item["actionTriggerTypes"].update(str(v) for v in details.get("actionTriggerTypes", []))  # type: ignore[union-attr]
            item["paramFields"].update(str(v) for v in details.get("paramFields", []))  # type: ignore[union-attr]
            item["sources"].add(str(report.get("path", "")))  # type: ignore[union-attr]
    return {
        actuator: {
            "occurrences": int(details["occurrences"]),
            "actionGroupModes": sorted(details["actionGroupModes"]),  # type: ignore[arg-type]
            "actionTriggerTypes": sorted(details["actionTriggerTypes"]),  # type: ignore[arg-type]
            "paramFields": sorted(details["paramFields"]),  # type: ignore[arg-type]
            "sources": sorted(details["sources"])[:20],  # type: ignore[arg-type]
            "status": "verified_from_user_files" if int(details["occurrences"]) > 0 else "unsupported_or_absent_in_user_files",
        }
        for actuator, details in sorted(merged.items())
    }


def _preferred_wpml_namespace(kmz_reports: list[dict[str, Any]]) -> str:
    counts: Counter[str] = Counter()
    take_photo_reports = [
        report
        for report in kmz_reports
        if "takePhoto" in {str(value) for value in report.get("values", {}).get("actionActuatorFunc", [])}
    ]
    for report in take_photo_reports or kmz_reports:
        for namespace, count in report.get("namespaces", {}).items():
            counts[str(namespace)] += int(count)
    if not counts:
        return WPML_NS
    return counts.most_common(1)[0][0]


def _parse_kmz(path: str, data: bytes) -> dict[str, Any]:
    digest = sha256_data(data)
    report: dict[str, Any] = {
        "path": path,
        "filename": PurePosixPath(path).name,
        "sha256": digest,
        "size_bytes": len(data),
        "valid_zip": False,
        "has_template": False,
        "has_waylines": False,
        "entries": [],
        "namespaces": {},
        "action_schema": {},
        "wpml_fields": {},
        "values": {},
        "classification": {},
        "snippets": {},
        "waypoint_count": 0,
        "placeholder_candidate": False,
        "compatibility_score": 0,
        "blockers": [],
        "warnings": [],
    }
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            entries = sorted(zf.namelist())
            report["valid_zip"] = True
            report["entries"] = entries
            report["has_template"] = "wpmz/template.kml" in entries
            report["has_waylines"] = "wpmz/waylines.wpml" in entries
            if not report["has_template"] or not report["has_waylines"]:
                report["blockers"].append("Missing wpmz/template.kml or wpmz/waylines.wpml.")
            field_counts: Counter[str] = Counter()
            values: dict[str, set[str]] = defaultdict(set)
            namespaces: Counter[str] = Counter()
            action_schema: dict[str, dict[str, Any]] = {}
            for entry in ("wpmz/template.kml", "wpmz/waylines.wpml"):
                if entry not in entries:
                    continue
                raw_xml = zf.read(entry)
                report["snippets"][entry] = _xml_snippet(raw_xml)
                root = ET.fromstring(raw_xml)
                report["waypoint_count"] += len(root.findall(f".//{{{KML_NS}}}Placemark"))
                for element in root.iter():
                    ns = _namespace(element.tag)
                    if _is_wpml_namespace(ns):
                        namespaces[str(ns)] += 1
                        field_counts[_local_name(element.tag)] += 1
                for field, seen in _values_by_local(root).items():
                    values[field].update(seen)
                for actuator, details in _extract_action_schema(root).items():
                    target = action_schema.setdefault(
                        actuator,
                        {
                            "occurrences": 0,
                            "actionGroupModes": set(),
                            "actionTriggerTypes": set(),
                            "paramFields": set(),
                        },
                    )
                    target["occurrences"] = int(target["occurrences"]) + int(details["occurrences"])
                    target["actionGroupModes"].update(details["actionGroupModes"])
                    target["actionTriggerTypes"].update(details["actionTriggerTypes"])
                    target["paramFields"].update(details["paramFields"])
            report["namespaces"] = dict(sorted(namespaces.items()))
            report["action_schema"] = {
                actuator: {
                    "occurrences": int(details["occurrences"]),
                    "actionGroupModes": sorted(details["actionGroupModes"]),
                    "actionTriggerTypes": sorted(details["actionTriggerTypes"]),
                    "paramFields": sorted(details["paramFields"]),
                }
                for actuator, details in sorted(action_schema.items())
            }
            report["wpml_fields"] = dict(sorted(field_counts.items()))
            report["values"] = {key: sorted(seen)[:20] for key, seen in sorted(values.items())}
            report["classification"] = {
                key: _field_status(key, len(seen))
                for key, seen in sorted(values.items())
            }
    except zipfile.BadZipFile:
        report["blockers"].append("File is not a readable KMZ/zip archive.")
    except ET.ParseError as exc:
        report["blockers"].append(f"XML could not be parsed: {exc}.")
    except Exception as exc:
        report["blockers"].append(str(exc))

    score = 0
    if report["valid_zip"]:
        score += 10
    if report["has_template"] and report["has_waylines"]:
        score += 25
    if report["wpml_fields"]:
        score += 15
    if report["values"].get("droneEnumValue"):
        score += 15
    if report["values"].get("payloadEnumValue") or report["values"].get("payloadPositionIndex"):
        score += 15
    if int(report["waypoint_count"]) > 0:
        score += 10
    if WPML_NS in report["namespaces"]:
        score += 5
    if report["values"].get("actionActuatorFunc"):
        score += 5
    report["compatibility_score"] = min(100, score)
    report["placeholder_candidate"] = score >= 70 and not report["blockers"]
    if report["values"].get("payloadPositionIndex") and not report["values"].get("payloadEnumValue"):
        report["warnings"].append(
            "Payload position is present but payloadEnumValue is absent; generated output must preserve this cautiously."
        )
    for namespace in report["namespaces"]:
        if namespace != WPML_NS:
            report["warnings"].append(
                f"Observed non-DJI WPML namespace {namespace}; treat it as user-file evidence, not official documentation."
            )
    return report


def _field_status(field: str, source_count: int) -> str:
    if field in UNSAFE_WITHOUT_SAMPLE:
        return "unsafe_official_observed"
    if field in OFFICIAL_WPML_FIELDS:
        return "confirmed_official_observed"
    if source_count > 1:
        return "inferred_repeated_pattern"
    return "confirmed_user_file_only"


def _mode(values: list[str]) -> str | None:
    if not values:
        return None
    return Counter(values).most_common(1)[0][0]


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


def _field_catalog(kmz_reports: list[dict[str, Any]]) -> dict[str, Any]:
    occurrences: Counter[str] = Counter()
    sources: dict[str, set[str]] = defaultdict(set)
    values: dict[str, set[str]] = defaultdict(set)
    for report in kmz_reports:
        for field, count in report.get("wpml_fields", {}).items():
            occurrences[field] += int(count)
            sources[field].add(report["path"])
        for field, seen in report.get("values", {}).items():
            values[field].update(str(item) for item in seen)
    catalog: dict[str, Any] = {}
    for field in sorted(set(occurrences) | set(values)):
        status = _field_status(field, len(sources.get(field, set())))
        if len(sources.get(field, set())) >= 2 and status == "confirmed_user_file_only":
            status = "inferred_repeated_pattern"
        catalog[field] = {
            "status": status,
            "occurrences": occurrences[field],
            "source_count": len(sources.get(field, set())),
            "sources": sorted(sources.get(field, set()))[:20],
            "values": sorted(values.get(field, set()))[:20],
        }
    if "payloadEnumValue" not in catalog:
        catalog["payloadEnumValue"] = {
            "status": "unsupported_or_absent_in_user_files",
            "occurrences": 0,
            "source_count": 0,
            "sources": [],
            "values": [],
        }
    take_photo_sources = sorted(
        {
            str(r.get("path"))
            for r in kmz_reports
            if "takePhoto" in {str(item) for item in r.get("values", {}).get("actionActuatorFunc", [])}
        }
    )
    catalog["takePhoto"] = {
        "status": "verified_from_user_files" if take_photo_sources else "unsupported_or_absent_in_user_files",
        "occurrences": sum(
            1
            for r in kmz_reports
            for item in r.get("values", {}).get("actionActuatorFunc", [])
            if str(item) == "takePhoto"
        ),
        "source_count": len(take_photo_sources),
        "sources": take_photo_sources[:20],
        "values": ["takePhoto"] if take_photo_sources else [],
    }
    return catalog


def _saved_mission_folders(files: list[WaypointFile]) -> list[dict[str, Any]]:
    by_folder: dict[str, list[WaypointFile]] = defaultdict(list)
    for item in files:
        path = PurePosixPath(item.path)
        folder = str(path.parent)
        if folder == ".":
            continue
        by_folder[folder].append(item)
    missions: list[dict[str, Any]] = []
    for folder, items in sorted(by_folder.items()):
        name = PurePosixPath(folder).name
        if not UUID_RE.match(name):
            continue
        kmz = [item.path for item in items if item.path.lower().endswith(".kmz")]
        images = [item.path for item in items if PurePosixPath(item.path.lower()).suffix in {".jpg", ".jpeg", ".png"}]
        metadata = [item.path for item in items if item.path.lower().endswith(".json")]
        missions.append({
            "folder": folder,
            "mission_id": name.split("___", 1)[0],
            "kmz_files": kmz,
            "image_count": len(images),
            "metadata_files": metadata,
            "status": "confirmed_from_user_files" if kmz else "incomplete",
        })
    return missions


def _capability_limits(capabilities: list[dict[str, Any]]) -> dict[str, Any]:
    limits: dict[str, Any] = {}
    for cap in capabilities:
        cap_type = str(cap.get("type", "")).upper()
        if not cap.get("valid", False):
            continue
        if cap_type == "SPEED":
            limits["speed_min_mps"] = _float_or_none(cap.get("min"))
            limits["speed_max_mps"] = _float_or_none(cap.get("max"))
            limits["speed_default_mps"] = _float_or_none(cap.get("defaultValue"))
        elif cap_type == "GIMBAL_PITCH":
            limits["gimbal_pitch_min_deg"] = _float_or_none(cap.get("min"))
            limits["gimbal_pitch_max_deg"] = _float_or_none(cap.get("max"))
        elif cap_type == "GIMBAL_ROLL":
            limits["gimbal_roll_min_deg"] = _float_or_none(cap.get("min"))
            limits["gimbal_roll_max_deg"] = _float_or_none(cap.get("max"))
        elif cap_type == "LOST_ACTION":
            limits["lost_actions"] = cap.get("allowed_values", [])
        elif cap_type == "ZOOM":
            limits["zoom_ranges"] = cap.get("ranges", [])
        elif "OBSTACLE" in cap_type or "AVOID" in cap_type:
            options = cap.get("allowed_values") or cap.get("items") or []
            if isinstance(options, list):
                limits["obstacle_avoidance_options"] = [str(item) for item in options]
            limits["obstacle_avoidance_source"] = cap.get("path")
    return limits


def _primary_placeholder(kmz_reports: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [report for report in kmz_reports if report.get("placeholder_candidate")]
    if not candidates:
        return None
    return sorted(candidates, key=lambda r: (int(r.get("compatibility_score", 0)), int(r.get("waypoint_count", 0))), reverse=True)[0]


def _placeholder_report(kmz_report: dict[str, Any] | None) -> dict[str, Any] | None:
    if not kmz_report:
        return None
    return {
        "filename": kmz_report["filename"],
        "sha256": kmz_report["sha256"],
        "has_template": kmz_report["has_template"],
        "has_waylines": kmz_report["has_waylines"],
        "entries": kmz_report["entries"],
        "values": kmz_report["values"],
        "classification": kmz_report["classification"],
    }


def derive_profile_from_report(report: dict[str, Any]) -> CompatibilityProfile | None:
    primary = report.get("primary_placeholder")
    if not primary:
        return None
    catalog = report["field_catalog"]
    limits = report.get("derived_limits", {})
    all_values: dict[str, list[str]] = defaultdict(list)
    for kmz in report.get("kmz_files", []):
        for field, values in kmz.get("values", {}).items():
            all_values[field].extend(str(v) for v in values)

    drone_enum = _int_or_none(_mode(all_values.get("droneEnumValue", [])))
    if drone_enum is None:
        return None
    drone_sub = _int_or_none(_mode(all_values.get("droneSubEnumValue", [])))
    payload_enum = _int_or_none(_mode(all_values.get("payloadEnumValue", [])))
    payload_position = _int_or_none(_mode(all_values.get("payloadPositionIndex", []))) or 0

    action_values = {str(v) for v in all_values.get("actionActuatorFunc", [])}
    action_schema = _merge_action_schema(report.get("kmz_files", []))
    trigger_values = {
        str(trigger)
        for details in action_schema.values()
        for trigger in details.get("actionTriggerTypes", [])
    }
    wpml_namespace = _preferred_wpml_namespace(report.get("kmz_files", []))
    observed_fields = {
        field: str(details.get("status"))
        for field, details in catalog.items()
        if int(details.get("occurrences", 0)) > 0 or field in {"takePhoto", "payloadEnumValue"}
    }
    speed_min = _float_or_none(limits.get("speed_min_mps"))
    speed_max = _float_or_none(limits.get("speed_max_mps"))
    hashes = [item["sha256"] for item in report.get("kmz_files", []) if item.get("placeholder_candidate")]
    notes = [
        f"Mini 5 Pro profile verified from DJI Fly waypoint folder on {date.today().isoformat()}.",
        "Derived only from local user-provided files; no controller storage was modified.",
        "Waypoint limit was not found in capability metadata; using a conservative planning cap.",
    ]
    if payload_enum is None:
        notes.append("payloadEnumValue was absent in the inspected DJI Fly files; payloadPositionIndex was used as the observed payload hint.")
    if "takePhoto" not in action_values:
        notes.append("No takePhoto waypoint action was observed; automatic takePhoto export remains available as a user-selected WPML action with pilot review.")
    else:
        notes.append("takePhoto waypoint action support was observed in the imported DJI Fly waypoint files.")
        take_photo_schema = action_schema.get("takePhoto", {})
        notes.append(
            "Observed takePhoto schema: "
            f"group modes={take_photo_schema.get('actionGroupModes', [])}, "
            f"triggers={take_photo_schema.get('actionTriggerTypes', [])}, "
            f"params={take_photo_schema.get('paramFields', [])}."
        )
    if "multipleDistance" in trigger_values:
        notes.append("multipleDistance interval trigger evidence was observed in imported DJI Fly waypoint files.")
    if "multipleTiming" in trigger_values:
        notes.append("multipleTiming interval trigger evidence was observed in imported DJI Fly waypoint files.")

    profile = CompatibilityProfile(
        profile_name=f"mini5pro-verified-from-waypoint-folder-{date.today().isoformat()}",
        aircraft_name="DJI Mini 5 Pro",
        dji_fly_version=None,
        verified=True,
        drone_info=DroneInfo(
            drone_enum_value=drone_enum,
            drone_sub_enum_value=drone_sub,
            provenance=f"Observed repeatedly in {len(hashes)} waypoint KMZ candidate(s).",
        ),
        payload_info=PayloadInfo(
            payload_enum_value=payload_enum,
            payload_position_index=payload_position,
            payload_lens_index=None,
            provenance="Observed in user-provided waypoint folder.",
        ),
        camera=None,
        max_waypoints=200,
        min_speed_mps=speed_min if speed_min is not None and speed_min > 0 else 1.0,
        max_speed_mps=speed_max if speed_max is not None and speed_max > 0 else 10.0,
        min_altitude_m=20.0,
        max_regulatory_altitude_m=120.0,
        max_mission_distance_m=MINI5_PRO_MISSION_DISTANCE_CEILING_M,
        nominal_flight_time_min=24.0,
        min_battery_reserve_percent=30.0,
        action_support={
            "takePhoto": "takePhoto" in action_values,
            "gimbalRotate": "gimbalRotate" in action_values,
            "gimbalEvenlyRotate": "gimbalEvenlyRotate" in action_values,
            "zoom": "zoom" in action_values,
            "multipleDistance": "multipleDistance" in trigger_values,
            "multipleTiming": "multipleTiming" in trigger_values,
        },
        action_support_status={
            "takePhoto": "verified_from_user_files" if "takePhoto" in action_values else "unsupported_or_absent_in_user_files",
            "gimbalRotate": "verified_from_user_files" if "gimbalRotate" in action_values else "unsupported_or_absent_in_user_files",
            "gimbalEvenlyRotate": "verified_from_user_files" if "gimbalEvenlyRotate" in action_values else "unsupported_or_absent_in_user_files",
            "zoom": "verified_from_user_files" if "zoom" in action_values else "unsupported_or_absent_in_user_files",
            "multipleDistance": "verified_from_user_files" if "multipleDistance" in trigger_values else "unsupported_or_absent_in_user_files",
            "multipleTiming": "verified_from_user_files" if "multipleTiming" in trigger_values else "unsupported_or_absent_in_user_files",
        },
        wpml_namespace=wpml_namespace,
        action_schema=action_schema,
        safety_support={
            "obstacle_avoidance_options": limits.get("obstacle_avoidance_options", []),
            "obstacle_avoidance_source": limits.get("obstacle_avoidance_source"),
            "obstacle_avoidance_encoded_in_kmz": False,
        },
        observed_fields=observed_fields,
        verified_sample_hashes=sorted(set(hashes)),
        field_tested=False,
        notes=notes,
    )
    reconcile_mini5_pro_distance_policy(profile)
    return profile


def _compatibility(report: dict[str, Any]) -> dict[str, Any]:
    score = 0
    blockers: list[str] = []
    warnings: list[str] = []
    if report["summary"]["kmz_count"]:
        score += 15
    else:
        blockers.append("No KMZ waypoint mission files were found.")
    if report.get("primary_placeholder"):
        score += 25
    else:
        blockers.append("No valid DJI Fly placeholder mission candidate was found.")
    if report["summary"]["capability_file_count"] >= 3:
        score += 20
    elif report["summary"]["capability_file_count"]:
        score += 10
        warnings.append("Only some capability files were found.")
    else:
        warnings.append("No capability JSON files were found.")
    catalog = report["field_catalog"]
    if int(catalog.get("droneEnumValue", {}).get("occurrences", 0)) > 0:
        score += 15
    else:
        blockers.append("No droneEnumValue was found in the waypoint files.")
    if int(catalog.get("payloadPositionIndex", {}).get("occurrences", 0)) > 0 or int(catalog.get("payloadEnumValue", {}).get("occurrences", 0)) > 0:
        score += 10
    else:
        warnings.append("No payload hint was found in the waypoint files.")
    limits = report.get("derived_limits", {})
    if limits.get("speed_min_mps") is not None and limits.get("speed_max_mps") is not None:
        score += 10
    if limits.get("gimbal_pitch_min_deg") is not None and limits.get("gimbal_pitch_max_deg") is not None:
        score += 5
    if limits.get("lost_actions"):
        score += 5
    score = min(100, score)
    return {
        "score": score,
        "level": "high" if score >= 80 and not blockers else "medium" if score >= 55 else "low",
        "profile_verified": score >= 70 and not blockers,
        "export_ready": False,
        "blockers": blockers,
        "warnings": warnings,
    }


def analyze_waypoint_files(files: list[WaypointFile], *, root_label: str = "waypoint") -> dict[str, Any]:
    expanded = expand_waypoint_inputs(files)
    normalized = [
        WaypointFile(path=normalize_path(item.path), data=item.data, last_modified=item.last_modified)
        for item in expanded
        if normalize_path(item.path)
    ]
    file_index = []
    capabilities: list[dict[str, Any]] = []
    kmz_reports: list[dict[str, Any]] = []
    metadata_reports: list[dict[str, Any]] = []
    for item in normalized:
        kind = _kind_for_path(item.path)
        file_index.append({
            "path": item.path,
            "name": PurePosixPath(item.path).name,
            "kind": kind,
            "size_bytes": len(item.data),
            "sha256": sha256_data(item.data),
        })
        if kind == "capability-json":
            capabilities.append(_parse_capability(item.path, item.data))
        elif kind == "kmz":
            kmz_reports.append(_parse_kmz(item.path, item.data))
        elif kind == "metadata-json":
            try:
                parsed = _safe_json(item.data)
                metadata_reports.append({
                    "path": item.path,
                    "status": "parsed",
                    "keys": sorted(parsed.keys()) if isinstance(parsed, dict) else [],
                    "summary": parsed if len(item.data) <= 2048 else None,
                })
            except Exception as exc:
                metadata_reports.append({"path": item.path, "status": "malformed", "error": str(exc)})

    saved_missions = _saved_mission_folders(normalized)
    field_catalog = _field_catalog(kmz_reports)
    derived_limits = _capability_limits(capabilities)
    primary = _primary_placeholder(kmz_reports)
    duplicate_hashes = [
        {"sha256": sha, "paths": paths}
        for sha, paths in _duplicates(file_index).items()
        if len(paths) > 1
    ]

    summary = {
        "root_label": root_label,
        "file_count": len(file_index),
        "kmz_count": len(kmz_reports),
        "capability_file_count": len(capabilities),
        "metadata_file_count": len(metadata_reports),
        "saved_mission_count": len([m for m in saved_missions if m["kmz_files"]]),
        "valid_placeholder_count": len([k for k in kmz_reports if k.get("placeholder_candidate")]),
        "duplicate_hash_group_count": len(duplicate_hashes),
    }
    report: dict[str, Any] = {
        "clean_room_notice": (
            "This report was produced by reading only local user-provided DJI Fly waypoint files. "
            "No controller storage was modified and no mission data was uploaded to a third party."
        ),
        "field_status_legend": {
            "confirmed_official_observed": "Field is in public DJI WPML documentation and was observed in user files.",
            "unsafe_official_observed": "Field is official and observed, but changing it can affect compatibility or safety.",
            "confirmed_from_user_files": "Capability or metadata was observed in local user files.",
            "verified_from_user_files": "The specific action or field value was observed in local DJI Fly waypoint missions.",
            "confirmed_user_file_only": "Field appears in user files but is not in this tool's public WPML field list.",
            "inferred_repeated_pattern": "Undocumented field appears repeatedly across user files.",
            "unsupported_or_absent_in_user_files": "Expected or requested behavior was not observed in the user files.",
        },
        "summary": summary,
        "plain_language": [],
        "files": file_index,
        "saved_missions": saved_missions,
        "capabilities": capabilities,
        "metadata": metadata_reports,
        "kmz_files": kmz_reports,
        "action_schema": _merge_action_schema(kmz_reports),
        "wpml_namespace": _preferred_wpml_namespace(kmz_reports),
        "primary_placeholder": primary,
        "placeholder": _placeholder_report(primary),
        "field_catalog": field_catalog,
        "derived_limits": derived_limits,
        "duplicate_hashes": duplicate_hashes,
        "states": {},
        "tutorials": _tutorials(),
    }
    profile = derive_profile_from_report(report)
    if profile:
        report["profile"] = profile.to_json()
    compatibility = _compatibility(report)
    report["compatibility"] = compatibility
    report["states"] = {
        "folder_analyzed": {
            "complete": summary["file_count"] > 0,
            "missing": [] if summary["file_count"] > 0 else ["Choose the waypoint folder or a zip copy."],
            "next_action": "Review findings" if summary["file_count"] > 0 else "Choose waypoint folder",
        },
        "profile_verified": {
            "complete": bool(profile) and compatibility["profile_verified"],
            "missing": compatibility["blockers"],
            "next_action": "Use verified profile" if profile else "Create and import a tiny DJI Fly waypoint mission",
        },
        "export_ready": {
            "complete": False,
            "missing": [
                "Generate a mission in the planner.",
                "Complete critical WPML/KMZ validation.",
                "Complete the preflight checklist.",
            ],
            "next_action": "Plan mission and complete preflight",
        },
    }
    report["plain_language"] = _plain_language(report)
    return report


def _duplicates(file_index: list[dict[str, Any]]) -> dict[str, list[str]]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for item in file_index:
        by_hash[str(item["sha256"])].append(str(item["path"]))
    return by_hash


def _plain_language(report: dict[str, Any]) -> list[str]:
    summary = report["summary"]
    messages = [
        f"We found {summary['saved_mission_count']} saved DJI Fly waypoint mission"
        f"{'' if summary['saved_mission_count'] == 1 else 's'}.",
    ]
    if summary["capability_file_count"]:
        messages.append("We found waypoint capability files from this controller.")
    else:
        messages.append("We found no waypoint capability files.")
    limits = report.get("derived_limits", {})
    if limits.get("speed_min_mps") is not None and limits.get("speed_max_mps") is not None:
        messages.append(
            f"We found speed limits from this controller: {limits['speed_min_mps']} to {limits['speed_max_mps']} m/s."
        )
    actions = sorted({
        value
        for kmz in report.get("kmz_files", [])
        for value in kmz.get("values", {}).get("actionActuatorFunc", [])
    })
    if actions:
        messages.append(f"We found camera/gimbal action support evidence: {', '.join(actions)}.")
    else:
        messages.append("We found no waypoint action support evidence.")
    if summary["valid_placeholder_count"]:
        messages.append(f"We found {summary['valid_placeholder_count']} valid placeholder mission candidate(s).")
    else:
        messages.append("We found no valid placeholder mission yet.")
    if not summary["kmz_count"] or not summary["capability_file_count"]:
        messages.append("This folder looks incomplete.")
    return messages


def _tutorials() -> dict[str, Any]:
    return {
        "find-waypoint-folder": {
            "title": "Find the DJI Fly waypoint folder",
            "steps": [
                "Connect the controller or phone to this computer by USB.",
                "Open its storage and look for Android/data/dji.go.v5/files/waypoint.",
                "If Android blocks direct access, use the controller file manager to copy or zip the waypoint folder first.",
                "Do not edit files in this folder manually.",
            ],
        },
        "create-placeholder": {
            "title": "Create a placeholder mission in DJI Fly",
            "steps": [
                "Open DJI Fly with the same Mini 5 Pro/controller environment.",
                "Create a tiny waypoint mission with two or three points in a safe area.",
                "Save it, reconnect the controller, then import the waypoint folder again.",
            ],
        },
        "zip-folder": {
            "title": "Zip the waypoint directory",
            "steps": [
                "Select the entire waypoint folder, not just one KMZ.",
                "Create a zip copy on the controller, phone, or computer.",
                "Choose the zip here. The app scans it locally.",
            ],
        },
        "recover-incomplete-folder": {
            "title": "Recover from an incomplete folder",
            "steps": [
                "If no KMZ files appear, Android scoped storage probably hid the folder contents.",
                "Copy the folder through USB file transfer, the controller file manager, or a manually created zip.",
                "Import the full waypoint folder again.",
            ],
        },
    }
