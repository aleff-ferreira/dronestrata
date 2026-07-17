# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import zipfile
from typing import Any
from xml.etree import ElementTree as ET

from .analyzer import KML_NS, WPML_NAMESPACES
from .models import MissionPlan


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[1]
    return tag


def _namespace(tag: str) -> str | None:
    if tag.startswith("{"):
        return tag[1:].split("}", 1)[0]
    return None


def _is_wpml(tag: str) -> bool:
    ns = _namespace(tag)
    return ns in WPML_NAMESPACES or "wpmz" in str(ns)


def _direct_children(parent: ET.Element, local_name: str) -> list[ET.Element]:
    return [child for child in list(parent) if _local_name(child.tag) == local_name and _is_wpml(child.tag)]


def _first_text(parent: ET.Element | None, local_name: str) -> str | None:
    if parent is None:
        return None
    for child in parent.iter():
        if _local_name(child.tag) == local_name and _is_wpml(child.tag):
            text = (child.text or "").strip()
            return text if text else None
    return None


def _float_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 3)
    except ValueError:
        return None


def _float_values(parent: ET.Element, names: set[str]) -> list[float]:
    values: list[float] = []
    for element in parent.iter():
        if _local_name(element.tag) not in names or not _is_wpml(element.tag):
            continue
        parsed = _float_or_none((element.text or "").strip())
        if parsed is not None:
            values.append(parsed)
    return values


def _check(key: str, label: str, ok: bool, detail: str, severity: str = "blocking") -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "ok": bool(ok),
        "severity": severity,
        "detail": detail,
    }


def _action_name(action: ET.Element) -> str | None:
    return _first_text(action, "actionActuatorFunc")


def _action_pitch(action: ET.Element) -> float | None:
    return _float_or_none(_first_text(action, "gimbalPitchRotateAngle"))


def _audit_action_group(group: ET.Element) -> dict[str, Any]:
    mode = _first_text(group, "actionGroupMode")
    actions = _direct_children(group, "action")
    sequence = [_action_name(action) or "" for action in actions]
    gimbal_before_photo = False
    pitch_before_photo: float | None = None
    for index, name in enumerate(sequence):
        if name != "takePhoto":
            continue
        for prior in actions[:index]:
            if _action_name(prior) == "gimbalRotate":
                pitch_before_photo = _action_pitch(prior)
                gimbal_before_photo = pitch_before_photo is not None
                break
    return {
        "mode": mode,
        "sequence": [item for item in sequence if item],
        "gimbal_before_photo": gimbal_before_photo,
        "gimbal_pitch_before_photo": pitch_before_photo,
        "requires_sequence": "gimbalRotate" in sequence and "takePhoto" in sequence,
        "sequence_mode_ok": not ("gimbalRotate" in sequence and "takePhoto" in sequence) or mode == "sequence",
    }


def audit_mission_commands(kmz_bytes: bytes, mission: MissionPlan) -> dict[str, Any]:
    """Compare operator intent with the actual WPML commands inside a generated KMZ."""
    with zipfile.ZipFile(io.BytesIO(kmz_bytes)) as zf:
        waylines = ET.fromstring(zf.read("wpmz/waylines.wpml"))
        template = ET.fromstring(zf.read("wpmz/template.kml")) if "wpmz/template.kml" in zf.namelist() else None

    placemarks = waylines.findall(f".//{{{KML_NS}}}Placemark")
    photo_expected = [index for index, waypoint in enumerate(mission.waypoints) if waypoint.photo]
    expected_pitches = sorted({round(waypoint.gimbal_pitch_deg, 3) for waypoint in mission.waypoints})
    expected_altitudes = sorted({round(waypoint.altitude_m, 3) for waypoint in mission.waypoints})
    expected_speeds = sorted({round((waypoint.speed_mps or mission.settings.speed_mps), 3) for waypoint in mission.waypoints})

    encoded_altitudes = sorted(set(_float_values(waylines, {"executeHeight"})))
    encoded_speeds = sorted(set(_float_values(waylines, {"waypointSpeed"})))
    encoded_pitch_values = sorted(set(_float_values(waylines, {"gimbalPitchAngle", "waypointGimbalPitchAngle", "gimbalPitchRotateAngle"})))
    template_pitch_mode = _first_text(template, "gimbalPitchMode")

    photo_command_count = 0
    gimbal_rotate_count = 0
    ordered_gimbal_count = 0
    sequence_mode_errors = 0
    per_waypoint: list[dict[str, Any]] = []
    for index, placemark in enumerate(placemarks):
        groups = _direct_children(placemark, "actionGroup")
        group_audits = [_audit_action_group(group) for group in groups]
        action_names = [name for group in group_audits for name in group["sequence"]]
        waypoint_pitch_values = _float_values(placemark, {"gimbalPitchAngle", "waypointGimbalPitchAngle", "gimbalPitchRotateAngle"})
        photo_count = action_names.count("takePhoto")
        rotate_count = action_names.count("gimbalRotate")
        photo_command_count += photo_count
        gimbal_rotate_count += rotate_count
        ordered = any(group["gimbal_before_photo"] for group in group_audits)
        ordered_gimbal_count += 1 if ordered else 0
        sequence_mode_errors += sum(1 for group in group_audits if not group["sequence_mode_ok"])
        expected_pitch = round(mission.waypoints[index].gimbal_pitch_deg, 3) if index < len(mission.waypoints) else None
        per_waypoint.append({
            "index": index,
            "expects_photo": index in photo_expected,
            "take_photo_count": photo_count,
            "gimbal_rotate_count": rotate_count,
            "gimbal_before_photo": ordered,
            "expected_gimbal_pitch_deg": expected_pitch,
            "encoded_gimbal_pitch_deg": sorted(set(waypoint_pitch_values)),
            "pitch_matches_intent": expected_pitch is None or expected_pitch in {round(value, 3) for value in waypoint_pitch_values},
            "action_groups": group_audits,
        })

    photo_points = [item for item in per_waypoint if item["expects_photo"]]
    photo_points_with_photo = [item for item in photo_points if item["take_photo_count"] > 0]
    photo_points_with_pitch = [item for item in photo_points if item["pitch_matches_intent"]]
    photo_points_with_ordered_gimbal = [item for item in photo_points if item["gimbal_before_photo"]]

    checks = [
        _check(
            "waypoint-count",
            "Waypoint count",
            len(placemarks) == len(mission.waypoints),
            f"{len(placemarks)} encoded / {len(mission.waypoints)} planned.",
        ),
        _check(
            "altitude-encoded",
            "Altitude commands",
            encoded_altitudes == expected_altitudes,
            f"Encoded {encoded_altitudes or '-'} / planned {expected_altitudes or '-'}.",
        ),
        _check(
            "speed-encoded",
            "Speed commands",
            encoded_speeds == expected_speeds,
            f"Encoded {encoded_speeds or '-'} / planned {expected_speeds or '-'}.",
        ),
        _check(
            "photo-actions",
            "Photo actions",
            len(photo_points_with_photo) == len(photo_expected),
            f"{len(photo_points_with_photo)} photo waypoint(s) command shutter / {len(photo_expected)} planned.",
        ),
        _check(
            "gimbal-pitch-encoded",
            "Gimbal pitch",
            len(photo_points_with_pitch) == len(photo_expected),
            f"Encoded pitch values {encoded_pitch_values or '-'} / planned {expected_pitches or '-'}.",
        ),
        _check(
            "gimbal-mode",
            "Point gimbal mode",
            not photo_expected or template_pitch_mode == "usePointSetting",
            f"Template mode is {template_pitch_mode or 'missing'}.",
            "pilot_review",
        ),
        _check(
            "gimbal-before-photo",
            "Gimbal before photo",
            not photo_expected or len(photo_points_with_ordered_gimbal) == len(photo_expected),
            f"{len(photo_points_with_ordered_gimbal)} photo waypoint(s) rotate gimbal before shutter / {len(photo_expected)} planned.",
            "pilot_review",
        ),
        _check(
            "action-order",
            "Action order",
            sequence_mode_errors == 0,
            "Sequential gimbal/photo groups are ordered." if sequence_mode_errors == 0 else f"{sequence_mode_errors} action group(s) combine gimbal/photo without sequence mode.",
        ),
    ]
    blocking_ok = all(check["ok"] for check in checks if check["severity"] == "blocking")
    ready = all(check["ok"] for check in checks)
    return {
        "ready": ready,
        "blocking_ok": blocking_ok,
        "pilot_review_required": [check for check in checks if check["severity"] == "pilot_review" and not check["ok"]],
        "checks": checks,
        "intent": {
            "photo_waypoint_count": len(photo_expected),
            "gimbal_pitch_deg": expected_pitches,
            "altitude_m": expected_altitudes,
            "speed_mps": expected_speeds,
        },
        "encoded": {
            "waypoint_count": len(placemarks),
            "take_photo_count": photo_command_count,
            "gimbal_rotate_count": gimbal_rotate_count,
            "ordered_gimbal_before_photo_count": ordered_gimbal_count,
            "gimbal_pitch_deg": encoded_pitch_values,
            "altitude_m": encoded_altitudes,
            "speed_mps": encoded_speeds,
            "template_gimbal_pitch_mode": template_pitch_mode,
        },
        "per_waypoint": per_waypoint[:200],
    }
