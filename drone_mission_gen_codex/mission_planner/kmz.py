# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import hashlib
import io
import shutil
import zipfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from .analyzer import KML_NS, WPML_NAMESPACES, sha256_file
from .distance_policy import effective_mission_distance_limit_m
from .geometry import path_distance_m
from .models import CompatibilityProfile, MissionPlan, ValidationReport
from .validation import validate_mission
from .wpml import parse_wayline_points, photo_actions_enabled, template_kml, waylines_wpml

ZIP_TS = (1980, 1, 1, 0, 0, 0)


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, ZIP_TS)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    return info


def build_kmz_bytes(mission: MissionPlan, profile: CompatibilityProfile) -> bytes:
    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(_zip_info("wpmz/template.kml"), template_kml(mission, profile))
        zf.writestr(_zip_info("wpmz/waylines.wpml"), waylines_wpml(mission, profile))
    return buffer.getvalue()


def sha256_data(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_") or "mission"


def build_export_manifest(
    mission: MissionPlan,
    profile: CompatibilityProfile,
    report: ValidationReport,
    *,
    kmz_sha256: str | None,
    user_acknowledgements: dict[str, object] | None = None,
    obstacle_avoidance: dict[str, object] | None = None,
) -> dict[str, object]:
    automatic_photo_actions = any(waypoint.photo for waypoint in mission.waypoints) and photo_actions_enabled(mission.settings, profile)
    return {
        "tool": "drone-mission-gen",
        "manifest_version": 1,
        "clean_room_notice": (
            "Generated from independently written code, public DJI WPML/KMZ documentation, "
            "and operator-provided DJI Fly placeholder/profile data. No WaypointMap code, private APIs, branding, or assets are used."
        ),
        "mission_name": mission.settings.name,
        "aircraft_name": profile.aircraft_name,
        "profile_name": profile.profile_name,
        "profile_verified": profile.verified,
        "profile_sample_hashes": profile.verified_sample_hashes,
        "mission_distance": {
            "planned_path_distance_m": round(
                path_distance_m([waypoint.point for waypoint in mission.waypoints]),
                3,
            ),
            "configured_profile_limit_m": profile.max_mission_distance_m,
            "effective_limit_m": effective_mission_distance_limit_m(profile),
            "policy": profile.safety_support.get("mission_distance_policy"),
        },
        "kmz_sha256": kmz_sha256,
        "validation_ok": report.ok,
        "blocking_errors": [
            issue.to_json()
            for issue in report.issues
            if (issue.category or ("blocking" if issue.severity == "error" else "pilot_review")) == "blocking"
        ],
        "pilot_review_required": [
            issue.to_json()
            for issue in report.issues
            if (issue.category or ("blocking" if issue.severity == "error" else "pilot_review")) == "pilot_review"
        ],
        "validation_errors": [issue.to_json() for issue in report.issues if issue.severity == "error"],
        "validation_warnings": [issue.to_json() for issue in report.issues if issue.severity == "warning"],
        "user_acknowledgements": user_acknowledgements or {},
        "obstacle_avoidance": obstacle_avoidance or {
            "mode": mission.settings.obstacle_avoidance_mode,
            "confirmed_in_dji_fly": mission.settings.obstacle_avoidance_confirmed,
            "encoded_in_kmz": mission.settings.obstacle_avoidance_encoded,
            "source": mission.settings.obstacle_avoidance_source,
        },
        "camera_capture": {
            "capture_mode": mission.settings.capture_mode,
            "capture_method": mission.settings.capture_method,
            "photo_action_strategy": mission.settings.photo_action_strategy,
            "hover_before_photo_sec": mission.settings.hover_before_photo_sec,
            "takePhoto_support_status": profile.action_support_status.get("takePhoto", "unknown"),
            "takePhoto_profile_verified": bool(profile.action_support.get("takePhoto", False)),
            "photo_interval_sec": mission.settings.photo_interval_sec,
            "automatic_waypoint_photo_actions_encoded": automatic_photo_actions,
            "manual_interval_required": mission.settings.capture_mode == "orthomosaic"
            and mission.settings.capture_method == "interval"
            and not automatic_photo_actions,
            "operator_instruction": (
                "This KMZ contains no automatic photo trigger. Start DJI Fly interval shooting before the waypoint mission."
                if mission.settings.capture_mode == "orthomosaic"
                and mission.settings.capture_method == "interval"
                and not automatic_photo_actions
                else (
                    "Automatic WPML takePhoto waypoint actions are encoded from official WPML structure and profile/user settings; the imported folder did not contain local takePhoto evidence, so inspect camera actions in DJI Fly before flight."
                    if not profile.action_support.get("takePhoto", False)
                    else "Automatic WPML takePhoto waypoint actions are encoded; inspect the camera actions, storage, gimbal, route, and safety settings in DJI Fly before flight."
                )
            ),
        },
        "pilot_authority_notice": (
            "Software assists planning only. The pilot is responsible for checking airspace, weather, "
            "visibility, obstacles, terrain clearance, local regulations, battery margin, and DJI Fly behavior before flight."
        ),
        "dangerous_assumptions": report.dangerous_assumptions,
        "backup_instructions": [
            "Do not overwrite controller files silently.",
            "Keep the original DJI Fly placeholder KMZ filename if using a replacement workflow.",
            "Make a timestamped backup of the original placeholder before copying any generated KMZ.",
            "Verify SHA-256 hashes before and after replacement.",
            "Open DJI Fly and inspect every waypoint, altitude, speed, RTH, signal-loss, and camera setting before arming."
        ],
    }


def _segmented_instructions_html(manifest: dict[str, object]) -> str:
    segments = manifest.get("segments", [])
    rows = "\n".join(
        f"<tr><td>{item.get('order')}</td><td>{item.get('kmz_path')}</td><td>{item.get('waypoint_count')}</td><td>{item.get('take_photo_count')}</td><td><code>{item.get('kmz_sha256')}</code></td></tr>"
        for item in segments
        if isinstance(item, dict)
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Segmented DJI Fly Mission Set</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; max-width: 920px; margin: 32px auto; padding: 0 18px; line-height: 1.5; color: #17201b; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 18px; }}
    th, td {{ border: 1px solid #d7ded8; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f3f7f4; }}
    code {{ font-size: 12px; word-break: break-all; }}
    .notice {{ background: #eef7f1; border: 1px solid #b9dcc5; border-radius: 8px; padding: 12px; }}
  </style>
</head>
<body>
  <h1>Segmented DJI Fly Mission Set</h1>
  <p class="notice">This package keeps automatic Take Photo waypoint actions under the DJI Fly waypoint limit by splitting one mapping job into numbered missions. Fly the KMZ files in order. All photos still belong to the same orthomosaic dataset, including photos captured before and after battery swaps.</p>
  <ol>
    <li>Copy or import the KMZ files from the <strong>missions</strong> folder into DJI Fly in numeric order.</li>
    <li>Open each mission in DJI Fly and inspect route, altitude, speed, RTH, gimbal, and every Take Photo action before flight.</li>
    <li>Fly the parts in order. Battery swaps between parts are expected.</li>
    <li>Process the complete photo folder together in DroneStrata Build Map.</li>
  </ol>
  <table>
    <thead><tr><th>Order</th><th>KMZ</th><th>Waypoints</th><th>Take Photo</th><th>SHA-256</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</body>
</html>
"""


def build_segmented_export_bundle(
    missions: list[MissionPlan],
    profile: CompatibilityProfile,
    *,
    package: str = "audit",
    mission_set: dict[str, object] | None = None,
    user_acknowledgements: dict[str, object] | None = None,
    obstacle_avoidance: dict[str, object] | None = None,
) -> tuple[bytes, dict[str, object]]:
    if not missions:
        raise ValueError("at least one mission segment is required")
    user_acknowledgements = user_acknowledgements or {}
    obstacle_avoidance = obstacle_avoidance or {}
    segment_entries: list[dict[str, object]] = []
    rendered: list[tuple[str, MissionPlan, ValidationReport, dict[str, object], bytes]] = []
    for index, mission in enumerate(missions, start=1):
        report = validate_mission(mission, profile, require_exportable_profile=package != "simulation")
        kmz = build_kmz_bytes(mission, profile)
        digest = sha256_data(kmz)
        name = _safe_filename(mission.settings.name)
        kmz_path = f"missions/{index:02d}-{name}.kmz"
        manifest = build_export_manifest(
            mission,
            profile,
            report,
            kmz_sha256=digest,
            user_acknowledgements=user_acknowledgements,
            obstacle_avoidance=obstacle_avoidance,
        )
        take_photo_count = sum(1 for waypoint in mission.waypoints if waypoint.photo)
        entry = {
            "order": index,
            "mission_name": mission.settings.name,
            "kmz_path": kmz_path,
            "kmz_sha256": digest,
            "waypoint_count": len(mission.waypoints),
            "take_photo_count": take_photo_count,
            "validation_ok": report.ok,
            "blocking_errors": [
                issue.to_json()
                for issue in report.issues
                if (issue.category or ("blocking" if issue.severity == "error" else "pilot_review")) == "blocking"
            ],
        }
        segment_entries.append(entry)
        rendered.append((kmz_path, mission, report, manifest, kmz))
    set_manifest: dict[str, object] = {
        "tool": "dronestrata",
        "manifest_version": 1,
        "mission_set_type": "segmented_wpml_stop_and_shoot",
        "profile_name": profile.profile_name,
        "aircraft_name": profile.aircraft_name,
        "profile_verified": profile.verified,
        "mission_distance_policy": profile.safety_support.get("mission_distance_policy"),
        "mission_set": mission_set or {},
        "segment_count": len(missions),
        "segments": segment_entries,
        "operator_instructions": [
            "Fly the numbered KMZ missions in order.",
            "All photos belong to one orthomosaic dataset; battery swaps between mission parts are normal.",
            "Open each segment in DJI Fly and inspect waypoint count, altitude, speed, gimbal angle, camera settings, and Take Photo actions before flight.",
            "Process the complete photo set together in DroneStrata Build Map.",
        ],
        "user_acknowledgements": user_acknowledgements,
        "obstacle_avoidance": obstacle_avoidance,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(_zip_info("README.segmented_mission_set.html"), _segmented_instructions_html(set_manifest))
        zf.writestr(_zip_info("manifest.segmented_mission_set.json"), json.dumps(set_manifest, indent=2, sort_keys=True))
        for index, (kmz_path, mission, report, manifest, kmz) in enumerate(rendered, start=1):
            zf.writestr(_zip_info(kmz_path), kmz)
            if package != "instructions":
                stem = Path(kmz_path).with_suffix("").name
                zf.writestr(_zip_info(f"reports/{index:02d}-{stem}.manifest.json"), json.dumps(manifest, indent=2, sort_keys=True))
                zf.writestr(_zip_info(f"reports/{index:02d}-{stem}.mission.json"), json.dumps(mission.to_json(), indent=2, sort_keys=True))
                zf.writestr(_zip_info(f"reports/{index:02d}-{stem}.validation.json"), json.dumps(report.to_json(), indent=2, sort_keys=True))
    return buffer.getvalue(), set_manifest


def verify_kmz_structure(kmz_path: str | Path) -> list[str]:
    errors: list[str] = []
    with zipfile.ZipFile(kmz_path, "r") as zf:
        names = sorted(zf.namelist())
        if names != ["wpmz/template.kml", "wpmz/waylines.wpml"]:
            errors.append(f"Unexpected KMZ entries: {names}")
        for entry in ("wpmz/template.kml", "wpmz/waylines.wpml"):
            if entry not in names:
                continue
            root = ET.fromstring(zf.read(entry))
            if not root.tag.startswith(f"{{{KML_NS}}}"):
                errors.append(f"{entry} root is not in KML namespace")
            wpml_elements = [
                element
                for element in root.iter()
                if _namespace(element.tag) in WPML_NAMESPACES and _local_name(element.tag) == "missionConfig"
            ]
            if not wpml_elements:
                errors.append(f"{entry} has no wpml:missionConfig")
            _verify_action_groups(root, entry, errors)
    return errors


def _child_text(parent: ET.Element, local_name: str) -> str | None:
    for child in parent.iter():
        if child.tag.endswith(f"}}{local_name}"):
            return (child.text or "").strip()
    return None


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[1]
    return tag


def _namespace(tag: str) -> str | None:
    if tag.startswith("{"):
        return tag[1:].split("}", 1)[0]
    return None


def _direct_children(parent: ET.Element, local_name: str) -> list[ET.Element]:
    return [child for child in list(parent) if child.tag.endswith(f"}}{local_name}")]


def _verify_action_groups(root: ET.Element, entry: str, errors: list[str]) -> None:
    placemark_count = len(root.findall(f".//{{{KML_NS}}}Placemark"))
    seen_group_ids: set[str] = set()
    seen_action_ids: set[str] = set()
    for group in (
        element
        for element in root.iter()
        if _namespace(element.tag) in WPML_NAMESPACES and _local_name(element.tag) == "actionGroup"
    ):
        group_id = _child_text(group, "actionGroupId")
        start = _child_text(group, "actionGroupStartIndex")
        end = _child_text(group, "actionGroupEndIndex")
        trigger_type = _child_text(group, "actionTriggerType")
        if group_id is None:
            errors.append(f"{entry} actionGroup is missing actionGroupId")
        elif group_id in seen_group_ids:
            errors.append(f"{entry} duplicate actionGroupId {group_id}")
        else:
            seen_group_ids.add(group_id)
        for label, value in (("actionGroupStartIndex", start), ("actionGroupEndIndex", end)):
            try:
                parsed = int(str(value))
            except (TypeError, ValueError):
                errors.append(f"{entry} actionGroup has invalid {label}: {value}")
                continue
            if parsed < 0 or parsed >= placemark_count:
                errors.append(f"{entry} actionGroup {label} {parsed} is outside waypoint range")
        if trigger_type != "reachPoint":
            errors.append(f"{entry} unsupported generated actionTriggerType {trigger_type}")
        group_mode = _child_text(group, "actionGroupMode")
        actuators = [
            _child_text(action, "actionActuatorFunc")
            for action in _direct_children(group, "action")
        ]
        if "gimbalRotate" in actuators and "takePhoto" in actuators and group_mode != "sequence":
            errors.append(f"{entry} actionGroup combines gimbalRotate and takePhoto without sequence mode")
        for action in _direct_children(group, "action"):
            action_id = _child_text(action, "actionId")
            actuator = _child_text(action, "actionActuatorFunc")
            if action_id is None:
                errors.append(f"{entry} action is missing actionId")
            elif action_id in seen_action_ids:
                errors.append(f"{entry} duplicate actionId {action_id}")
            else:
                seen_action_ids.add(action_id)
            if actuator == "takePhoto":
                params = _direct_children(action, "actionActuatorFuncParam")
                if not params:
                    errors.append(f"{entry} takePhoto action is missing actionActuatorFuncParam")
                elif _child_text(params[0], "payloadPositionIndex") is None:
                    errors.append(f"{entry} takePhoto action is missing payloadPositionIndex")
            if actuator == "gimbalRotate":
                params = _direct_children(action, "actionActuatorFuncParam")
                if not params:
                    errors.append(f"{entry} gimbalRotate action is missing actionActuatorFuncParam")
                    continue
                for field in ("gimbalPitchRotateEnable", "gimbalPitchRotateAngle", "payloadPositionIndex"):
                    if _child_text(params[0], field) is None:
                        errors.append(f"{entry} gimbalRotate action is missing {field}")


def round_trip_waypoint_count(kmz_path: str | Path) -> int:
    with zipfile.ZipFile(kmz_path, "r") as zf:
        points = parse_wayline_points(zf.read("wpmz/waylines.wpml"))
    return len(points)


def export_mission_bundle(
    mission: MissionPlan,
    profile: CompatibilityProfile,
    output_dir: str | Path,
    *,
    simulation_only: bool = False,
) -> dict[str, str | list[str]]:
    report = validate_mission(mission, profile, require_exportable_profile=not simulation_only)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = "".join(c if c.isalnum() or c in "-_" else "_" for c in mission.settings.name).strip("_") or "mission"
    mission_json = out / f"{base}.mission.json"
    validation_json = out / f"{base}.validation.json"
    assumptions_txt = out / f"{base}.dangerous_assumptions.txt"
    manifest_json = out / f"{base}.manifest.json"
    mission_json.write_text(json.dumps(mission.to_json(), indent=2, sort_keys=True), encoding="utf-8")
    validation_json.write_text(json.dumps(report.to_json(), indent=2, sort_keys=True), encoding="utf-8")
    assumptions_txt.write_text("\n".join(report.dangerous_assumptions) + "\n", encoding="utf-8")
    manifest_json.write_text(
        json.dumps(build_export_manifest(mission, profile, report, kmz_sha256=None), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    result: dict[str, str | list[str]] = {
        "mission_json": str(mission_json),
        "validation_json": str(validation_json),
        "dangerous_assumptions": str(assumptions_txt),
        "manifest_json": str(manifest_json),
        "validation_errors": [issue.message for issue in report.issues if issue.severity == "error"],
        "errors": [],
    }
    if simulation_only:
        summary = out / f"{base}.simulation.json"
        summary.write_text(
            json.dumps(
                {
                    "mission": mission.to_json(),
                    "profile": profile.to_json(),
                    "validation": report.to_json(),
                    "flyable_file_written": False,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        result["simulation_json"] = str(summary)
        return result
    kmz_path = out / f"{base}.kmz"
    kmz_path.write_bytes(build_kmz_bytes(mission, profile))
    structure_errors = verify_kmz_structure(kmz_path)
    if structure_errors:
        kmz_path.unlink(missing_ok=True)
        result["errors"] = list(result["errors"]) + structure_errors  # type: ignore[operator]
        return result
    if round_trip_waypoint_count(kmz_path) != len(mission.waypoints):
        kmz_path.unlink(missing_ok=True)
        result["errors"] = list(result["errors"]) + ["Round-trip waypoint count mismatch"]  # type: ignore[operator]
        return result
    result["kmz"] = str(kmz_path)
    result["kmz_sha256"] = sha256_file(kmz_path)
    manifest_json.write_text(
        json.dumps(build_export_manifest(mission, profile, report, kmz_sha256=str(result["kmz_sha256"])), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return result


def install_over_placeholder(
    generated_kmz: str | Path,
    placeholder_kmz: str | Path,
    *,
    confirm: bool,
) -> dict[str, str]:
    if not confirm:
        raise PermissionError("installer mode requires confirm=True after operator review")
    generated = Path(generated_kmz)
    placeholder = Path(placeholder_kmz)
    if generated.name != placeholder.name:
        raise ValueError("generated KMZ filename must match the placeholder mission filename before install")
    if not generated.exists() or not placeholder.exists():
        raise FileNotFoundError("generated and placeholder KMZ files must both exist")
    backup = placeholder.with_suffix(placeholder.suffix + f".backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    before_hash = sha256_file(placeholder)
    after_hash = sha256_file(generated)
    shutil.copy2(placeholder, backup)
    shutil.copy2(generated, placeholder)
    written_hash = sha256_file(placeholder)
    if written_hash != after_hash:
        shutil.copy2(backup, placeholder)
        raise IOError("installed file hash mismatch; original placeholder was restored from backup")
    return {
        "backup": str(backup),
        "placeholder": str(placeholder),
        "placeholder_before_sha256": before_hash,
        "generated_sha256": after_hash,
        "written_sha256": written_hash,
    }
