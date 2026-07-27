# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import json
import zipfile
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from .analyzer import KML_NS, WPML_NAMESPACES
from .geometry import destination_point
from .kmz import build_kmz_bytes, sha256_data
from .models import CompatibilityProfile, MissionPlan, MissionSettings, Point, Waypoint

ZIP_TS = (1980, 1, 1, 0, 0, 0)


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, ZIP_TS)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    return info


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value).strip("_") or "probe"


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


def _child(parent: ET.Element, local_name: str) -> ET.Element | None:
    for item in list(parent):
        if _local_name(item.tag) == local_name:
            return item
    return None


def _text(parent: ET.Element, local_name: str, value: str | int | float) -> None:
    item = _child(parent, local_name)
    if item is not None:
        item.text = str(value)


def _wpml_tag(root: ET.Element, local_name: str) -> str:
    for item in root.iter():
        ns = _namespace(item.tag)
        if _is_wpml_namespace(ns):
            return f"{{{ns}}}{local_name}"
    return f"{{http://www.dji.com/wpmz/1.0.2}}{local_name}"


def _force_probe_profile(profile: CompatibilityProfile, *, gimbal: bool) -> CompatibilityProfile:
    probe = deepcopy(profile)
    probe.action_support["takePhoto"] = True
    probe.action_support_status["takePhoto"] = probe.action_support_status.get("takePhoto", "probe_package_requested")
    probe.action_schema.setdefault("takePhoto", {
        "occurrences": 1,
        "actionGroupModes": ["parallel"],
        "actionTriggerTypes": ["reachPoint"],
        "paramFields": ["payloadPositionIndex", "useGlobalPayloadLensIndex"],
        "status": "probe_package_requested",
    })
    if gimbal:
        probe.action_support["gimbalRotate"] = True
        probe.action_support_status["gimbalRotate"] = probe.action_support_status.get("gimbalRotate", "probe_package_requested")
        probe.action_schema.setdefault("gimbalRotate", {
            "occurrences": 1,
            "actionGroupModes": ["sequence"],
            "actionTriggerTypes": ["reachPoint"],
            "paramFields": [
                "gimbalHeadingYawBase",
                "gimbalRotateMode",
                "gimbalPitchRotateEnable",
                "gimbalPitchRotateAngle",
                "gimbalRollRotateEnable",
                "gimbalRollRotateAngle",
                "gimbalYawRotateEnable",
                "gimbalYawRotateAngle",
                "gimbalRotateTimeEnable",
                "gimbalRotateTime",
                "payloadPositionIndex",
            ],
            "status": "probe_package_requested",
        })
    else:
        probe.action_support["gimbalRotate"] = False
    return probe


def _probe_points(origin: Point, altitude_m: float, length_m: float = 45.0) -> list[Point]:
    start = Point(lat=origin.lat, lon=origin.lon, alt_m=altitude_m)
    return [start, destination_point(start, 90.0, length_m, altitude_m)]


def _probe_mission(name: str, profile: CompatibilityProfile, origin: Point, *, altitude_m: float, speed_mps: float, gimbal_pitch_deg: float = -90.0, first_waypoint_only: bool = False) -> MissionPlan:
    points = _probe_points(origin, altitude_m)
    settings = MissionSettings(
        name=name,
        author="dronestrata-capability-probe",
        mission_type="manual",
        altitude_m=altitude_m,
        speed_mps=speed_mps,
        takeoff_security_height_m=max(20.0, min(altitude_m, 30.0)),
        rth_height_m=max(altitude_m + 10.0, 60.0),
        capture_mode="orthomosaic",
        capture_method="waypoint",
        trigger_mode="waypoint",
        manual_interval_required=False,
        photo_action_strategy="device_capability_probe",
        gimbal_pitch_deg=gimbal_pitch_deg,
        min_safe_altitude_m=max(20.0, profile.min_altitude_m),
        max_regulatory_altitude_m=profile.max_regulatory_altitude_m,
        hover_before_photo_sec=0.0,
    )
    waypoints = [
        Waypoint(
            point=point,
            altitude_m=altitude_m,
            speed_mps=speed_mps,
            heading_mode="followWayline",
            gimbal_pitch_deg=gimbal_pitch_deg,
            photo=(index == 0 or not first_waypoint_only),
            risky=False,
        )
        for index, point in enumerate(points)
    ]
    return MissionPlan(settings=settings, waypoints=waypoints, source="dronestrata_device_capability_probe")


def _with_interval_trigger(kmz: bytes, trigger_type: str, trigger_param: float) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(kmz), "r") as src, zipfile.ZipFile(output, "w") as dst:
        for entry in src.namelist():
            data = src.read(entry)
            if entry in {"wpmz/template.kml", "wpmz/waylines.wpml"}:
                root = ET.fromstring(data)
                trigger_param_tag = _wpml_tag(root, "actionTriggerParam")
                trigger_type_tag = _wpml_tag(root, "actionTriggerType")
                for group in root.iter():
                    if _local_name(group.tag) != "actionGroup":
                        continue
                    _text(group, "actionGroupStartIndex", 0)
                    _text(group, "actionGroupEndIndex", 1)
                    trigger = _child(group, "actionTrigger")
                    if trigger is None:
                        continue
                    for child in list(trigger):
                        trigger.remove(child)
                    type_element = ET.SubElement(trigger, trigger_type_tag)
                    type_element.text = trigger_type
                    param_element = ET.SubElement(trigger, trigger_param_tag)
                    param_element.text = f"{trigger_param:.3f}".rstrip("0").rstrip(".")
                ET.indent(root, space="  ")
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            dst.writestr(_zip_info(entry), data)
    return output.getvalue()


def _readme_html(manifest: dict[str, Any]) -> str:
    rows = "\n".join(
        f"<tr><td>{probe['order']}</td><td>{probe['label']}</td><td>{probe['purpose']}</td><td><code>{probe['kmz_sha256']}</code></td></tr>"
        for probe in manifest["probes"]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>DroneStrata Device Capability Probe</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; max-width: 920px; margin: 32px auto; padding: 0 18px; line-height: 1.5; color: #17201b; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 18px; }}
    th, td {{ border: 1px solid #d7ded8; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f3f7f4; }}
    code {{ font-size: 12px; word-break: break-all; }}
    .notice {{ background: #fff8e8; border: 1px solid #e4c66a; border-radius: 8px; padding: 12px; }}
  </style>
</head>
<body>
  <h1>Device Capability Probe</h1>
  <p class="notice">Bench-load these tiny KMZ files in DJI Fly to see what this controller actually accepts and displays. Do not fly a probe unless the operator has deliberately placed it in a safe open area and inspected every setting.</p>
  <ol>
    <li>Import or load the numbered KMZ files one at a time in DJI Fly.</li>
    <li>For each probe, record whether DJI Fly opens it, preserves the camera action, shows the gimbal command, or rejects the route.</li>
    <li>After DJI Fly saves any accepted probe, analyze the full waypoint folder again in DroneStrata.</li>
    <li>Use the normal mission export only after support is verified from DJI Fly behavior.</li>
  </ol>
  <table>
    <thead><tr><th>Order</th><th>Probe</th><th>Purpose</th><th>SHA-256</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</body>
</html>
"""


def build_capability_probe_package(
    profile: CompatibilityProfile,
    *,
    origin: Point | None = None,
    altitude_m: float | None = None,
    speed_mps: float | None = None,
    distance_interval_m: float = 15.0,
    time_interval_s: float = 3.0,
) -> tuple[bytes, dict[str, Any]]:
    safe_altitude = max(profile.min_altitude_m, min(float(altitude_m or 35.0), profile.max_regulatory_altitude_m))
    safe_speed = min(max(float(speed_mps or 2.5), profile.min_speed_mps), profile.max_speed_mps)
    origin = origin or Point(lat=0.0, lon=0.0, alt_m=safe_altitude)
    probes: list[tuple[str, str, str, bytes]] = []

    reachpoint_profile = _force_probe_profile(profile, gimbal=False)
    reachpoint = _probe_mission("probe_01_reachpoint_take_photo", reachpoint_profile, origin, altitude_m=safe_altitude, speed_mps=safe_speed)
    probes.append((
        "reachpoint_take_photo",
        "Reach-point Take Photo",
        "Confirms DJI Fly preserves standard per-waypoint Take Photo actions.",
        build_kmz_bytes(reachpoint, reachpoint_profile),
    ))

    gimbal_profile = _force_probe_profile(profile, gimbal=True)
    gimbal = _probe_mission("probe_02_gimbal_then_take_photo", gimbal_profile, origin, altitude_m=safe_altitude, speed_mps=safe_speed)
    probes.append((
        "gimbal_then_take_photo",
        "Gimbal then Take Photo",
        "Checks whether DJI Fly preserves an explicit gimbalRotate command before Take Photo.",
        build_kmz_bytes(gimbal, gimbal_profile),
    ))

    interval_mission = _probe_mission(
        "probe_03_distance_interval_take_photo",
        reachpoint_profile,
        origin,
        altitude_m=safe_altitude,
        speed_mps=safe_speed,
        first_waypoint_only=True,
    )
    probes.append((
        "distance_interval_take_photo",
        "Distance interval Take Photo",
        "Experimental check for multipleDistance/actionTriggerParam interval capture between two waypoints.",
        _with_interval_trigger(build_kmz_bytes(interval_mission, reachpoint_profile), "multipleDistance", max(1.0, distance_interval_m)),
    ))

    timing_mission = replace(interval_mission, settings=replace(interval_mission.settings, name="probe_04_time_interval_take_photo"))
    probes.append((
        "time_interval_take_photo",
        "Time interval Take Photo",
        "Experimental check for multipleTiming/actionTriggerParam interval capture between two waypoints.",
        _with_interval_trigger(build_kmz_bytes(timing_mission, reachpoint_profile), "multipleTiming", max(0.5, time_interval_s)),
    ))

    manifest_probes: list[dict[str, Any]] = []
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for index, (key, label, purpose, kmz) in enumerate(probes, start=1):
            name = f"missions/{index:02d}-{_safe_name(key)}.kmz"
            zf.writestr(_zip_info(name), kmz)
            manifest_probes.append({
                "order": index,
                "key": key,
                "label": label,
                "purpose": purpose,
                "kmz_path": name,
                "kmz_sha256": sha256_data(kmz),
            })
        manifest: dict[str, Any] = {
            "tool": "dronestrata",
            "manifest_version": 1,
            "package_type": "device_capability_probe",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "profile_name": profile.profile_name,
            "aircraft_name": profile.aircraft_name,
            "origin": origin.to_json(),
            "altitude_m": safe_altitude,
            "speed_mps": safe_speed,
            "distance_interval_m": max(1.0, distance_interval_m),
            "time_interval_s": max(0.5, time_interval_s),
            "probes": manifest_probes,
            "operator_checklist": [
                "Bench-load only first; do not fly until the probe is placed in a safe open area.",
                "Record whether DJI Fly opens each KMZ, preserves camera actions, and shows gimbal commands.",
                "Analyze the DJI Fly waypoint folder again after DJI Fly saves accepted probes.",
                "Do not edit global DJI capability JSON files.",
            ],
        }
        zf.writestr(_zip_info("manifest.device_capability_probe.json"), json.dumps(manifest, indent=2, sort_keys=True))
        zf.writestr(_zip_info("README.device_capability_probe.html"), _readme_html(manifest))
        zf.writestr(_zip_info("manual_results_template.json"), json.dumps({
            "package_type": "device_capability_probe_results",
            "profile_name": profile.profile_name,
            "results": [
                {"key": probe["key"], "dji_fly_opened": None, "action_visible": None, "notes": ""}
                for probe in manifest_probes
            ],
        }, indent=2, sort_keys=True))
    return buffer.getvalue(), manifest
