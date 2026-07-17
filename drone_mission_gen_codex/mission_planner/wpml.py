# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from xml.etree import ElementTree as ET

from .analyzer import KML_NS, WPML_NS
from .models import CompatibilityProfile, MissionPlan, MissionSettings, Waypoint

ET.register_namespace("", KML_NS)
ET.register_namespace("wpml", WPML_NS)


def _kml(tag: str) -> str:
    return f"{{{KML_NS}}}{tag}"


def _wpml(tag: str, ns: str = WPML_NS) -> str:
    return f"{{{ns}}}{tag}"


def _sub(parent: ET.Element, tag: str, text: str | int | float | None = None, *, wpml: bool = True, ns: str = WPML_NS) -> ET.Element:
    element = ET.SubElement(parent, _wpml(tag, ns) if wpml else _kml(tag))
    if text is not None:
        if isinstance(text, float):
            element.text = f"{text:.8f}".rstrip("0").rstrip(".")
        else:
            element.text = str(text)
    return element


def _profile_wpml_ns(profile: CompatibilityProfile) -> str:
    return profile.wpml_namespace or WPML_NS


def _schema_values(profile: CompatibilityProfile, actuator: str, key: str) -> list[str]:
    details = profile.action_schema.get(actuator, {}) if isinstance(profile.action_schema, dict) else {}
    values = details.get(key, []) if isinstance(details, dict) else []
    return [str(item) for item in values] if isinstance(values, list) else []


def _schema_fields(profile: CompatibilityProfile, actuator: str) -> set[str]:
    return set(_schema_values(profile, actuator, "paramFields"))


def _profile_observed(profile: CompatibilityProfile, *fields: str) -> bool:
    return any(field in profile.observed_fields for field in fields)


def _mission_config(parent: ET.Element, mission: MissionPlan, profile: CompatibilityProfile, ns: str) -> None:
    settings = mission.settings
    config = _sub(parent, "missionConfig", ns=ns)
    _sub(config, "flyToWaylineMode", "safely", ns=ns)
    _sub(config, "finishAction", settings.finish_action, ns=ns)
    _sub(config, "exitOnRCLost", "executeLostAction", ns=ns)
    _sub(config, "executeRCLostAction", settings.rc_lost_action, ns=ns)
    _sub(config, "takeOffSecurityHeight", settings.takeoff_security_height_m, ns=ns)
    _sub(config, "globalTransitionalSpeed", settings.speed_mps, ns=ns)
    _sub(config, "globalRTHHeight", settings.rth_height_m, ns=ns)
    drone = _sub(config, "droneInfo", ns=ns)
    _sub(drone, "droneEnumValue", profile.drone_info.drone_enum_value, ns=ns)
    if profile.drone_info.drone_sub_enum_value is not None:
        _sub(drone, "droneSubEnumValue", profile.drone_info.drone_sub_enum_value, ns=ns)
    payload = _sub(config, "payloadInfo", ns=ns)
    if profile.payload_info.payload_enum_value is not None:
        _sub(payload, "payloadEnumValue", profile.payload_info.payload_enum_value, ns=ns)
    _sub(payload, "payloadPositionIndex", profile.payload_info.payload_position_index, ns=ns)
    if profile.payload_info.payload_lens_index:
        _sub(payload, "payloadLensIndex", profile.payload_info.payload_lens_index, ns=ns)


def _coordinate_params(parent: ET.Element, mission: MissionPlan, ns: str) -> None:
    params = _sub(parent, "waylineCoordinateSysParam", ns=ns)
    _sub(params, "coordinateMode", "WGS84", ns=ns)
    _sub(params, "heightMode", mission.settings.height_mode, ns=ns)
    _sub(params, "positioningType", "GPS", ns=ns)
    _sub(params, "surfaceFollowModeEnable", 0, ns=ns)


def _heading(parent: ET.Element, wp: Waypoint, mission: MissionPlan, ns: str) -> None:
    heading = _sub(parent, "waypointHeadingParam", ns=ns)
    if wp.heading_mode == "towardPOI" and wp.poi:
        _sub(heading, "waypointHeadingMode", "towardPOI", ns=ns)
        _sub(heading, "waypointPoiPoint", f"{wp.poi.lon:.8f},{wp.poi.lat:.8f},{mission.settings.altitude_m:.2f}", ns=ns)
    elif wp.heading_deg is not None:
        _sub(heading, "waypointHeadingMode", "fixed", ns=ns)
        _sub(heading, "waypointHeadingAngle", wp.heading_deg, ns=ns)
    else:
        _sub(heading, "waypointHeadingMode", "followWayline", ns=ns)
    _sub(heading, "waypointHeadingPathMode", "followBadArc", ns=ns)


def _turn(parent: ET.Element, ns: str) -> None:
    turn = _sub(parent, "waypointTurnParam", ns=ns)
    _sub(turn, "waypointTurnMode", "toPointAndStopWithDiscontinuityCurvature", ns=ns)
    _sub(turn, "waypointTurnDampingDist", 0, ns=ns)
    _sub(parent, "useStraightLine", 1, ns=ns)


def photo_actions_enabled(settings: MissionSettings, profile: CompatibilityProfile) -> bool:
    return (
        settings.capture_mode == "orthomosaic"
        and settings.capture_method == "waypoint"
    )


def gimbal_rotate_actions_enabled(settings: MissionSettings, profile: CompatibilityProfile) -> bool:
    return photo_actions_enabled(settings, profile) and bool(profile.action_support.get("gimbalRotate", False))


def _param(parent: ET.Element, fields: set[str], tag: str, text: str | int | float, ns: str) -> None:
    if not fields or tag in fields:
        _sub(parent, tag, text, ns=ns)


def _gimbal_rotate_action(action_group: ET.Element, action_id: int, wp: Waypoint, profile: CompatibilityProfile, ns: str) -> None:
    fields = _schema_fields(profile, "gimbalRotate")
    action = _sub(action_group, "action", ns=ns)
    _sub(action, "actionId", action_id, ns=ns)
    _sub(action, "actionActuatorFunc", "gimbalRotate", ns=ns)
    params = _sub(action, "actionActuatorFuncParam", ns=ns)
    _param(params, fields, "gimbalHeadingYawBase", "aircraft", ns)
    _param(params, fields, "gimbalRotateMode", "absoluteAngle", ns)
    _param(params, fields, "gimbalPitchRotateEnable", 1, ns)
    _param(params, fields, "gimbalPitchRotateAngle", wp.gimbal_pitch_deg, ns)
    _param(params, fields, "gimbalRollRotateEnable", 0, ns)
    _param(params, fields, "gimbalRollRotateAngle", 0, ns)
    _param(params, fields, "gimbalYawRotateEnable", 0, ns)
    _param(params, fields, "gimbalYawRotateAngle", 0, ns)
    _param(params, fields, "gimbalRotateTimeEnable", 0, ns)
    _param(params, fields, "gimbalRotateTime", 0, ns)
    _param(params, fields, "payloadPositionIndex", profile.payload_info.payload_position_index, ns)


def _take_photo_action(action_group: ET.Element, action_id: int, group_id: int, profile: CompatibilityProfile, ns: str) -> None:
    param_fields = _schema_fields(profile, "takePhoto")
    action = _sub(action_group, "action", ns=ns)
    _sub(action, "actionId", action_id, ns=ns)
    _sub(action, "actionActuatorFunc", "takePhoto", ns=ns)
    params = _sub(action, "actionActuatorFuncParam", ns=ns)
    if "fileSuffix" in param_fields:
        _sub(params, "fileSuffix", f"photo_{group_id:04d}", ns=ns)
    _sub(params, "payloadPositionIndex", profile.payload_info.payload_position_index, ns=ns)
    if "useGlobalPayloadLensIndex" in param_fields:
        _sub(params, "useGlobalPayloadLensIndex", 0, ns=ns)
    if profile.payload_info.payload_lens_index and ("payloadLensIndex" in param_fields or not param_fields):
        _sub(params, "payloadLensIndex", profile.payload_info.payload_lens_index, ns=ns)


def _action(parent: ET.Element, wp: Waypoint, index: int, mission: MissionPlan, profile: CompatibilityProfile, ns: str) -> None:
    if not wp.photo:
        return
    group_id = index + 1
    group_modes = _schema_values(profile, "takePhoto", "actionGroupModes")
    trigger_types = _schema_values(profile, "takePhoto", "actionTriggerTypes")
    rotate_gimbal = gimbal_rotate_actions_enabled(mission.settings, profile)
    group = _sub(parent, "actionGroup", ns=ns)
    _sub(group, "actionGroupId", group_id, ns=ns)
    _sub(group, "actionGroupStartIndex", index, ns=ns)
    _sub(group, "actionGroupEndIndex", index, ns=ns)
    _sub(group, "actionGroupMode", "sequence" if rotate_gimbal else group_modes[0] if group_modes else "parallel", ns=ns)
    trigger = _sub(group, "actionTrigger", ns=ns)
    _sub(trigger, "actionTriggerType", trigger_types[0] if trigger_types else "reachPoint", ns=ns)
    if rotate_gimbal:
        _gimbal_rotate_action(group, group_id * 2 - 1, wp, profile, ns)
        _take_photo_action(group, group_id * 2, group_id, profile, ns)
    else:
        _take_photo_action(group, group_id, group_id, profile, ns)


def _gimbal(parent: ET.Element, wp: Waypoint, profile: CompatibilityProfile, ns: str) -> None:
    _sub(parent, "gimbalPitchAngle", wp.gimbal_pitch_deg, ns=ns)
    if _profile_observed(profile, "waypointGimbalHeadingParam", "waypointGimbalPitchAngle"):
        heading = _sub(parent, "waypointGimbalHeadingParam", ns=ns)
        _sub(heading, "waypointGimbalPitchAngle", wp.gimbal_pitch_deg, ns=ns)
        _sub(heading, "waypointGimbalYawAngle", 0, ns=ns)


def _placemark(parent: ET.Element, wp: Waypoint, index: int, mission: MissionPlan, profile: CompatibilityProfile, *, template: bool, ns: str) -> None:
    placemark = ET.SubElement(parent, _kml("Placemark"))
    point = ET.SubElement(placemark, _kml("Point"))
    coords = ET.SubElement(point, _kml("coordinates"))
    coords.text = f"{wp.point.lon:.8f},{wp.point.lat:.8f}"
    _sub(placemark, "index", index, ns=ns)
    if template:
        _sub(placemark, "ellipsoidHeight", wp.altitude_m, ns=ns)
        _sub(placemark, "height", wp.altitude_m, ns=ns)
    else:
        _sub(placemark, "executeHeight", wp.altitude_m, ns=ns)
        _sub(placemark, "waypointSpeed", wp.speed_mps if wp.speed_mps is not None else mission.settings.speed_mps, ns=ns)
    _heading(placemark, wp, mission, ns)
    _turn(placemark, ns)
    _gimbal(placemark, wp, profile, ns)
    _sub(placemark, "isRisky", 1 if wp.risky else 0, ns=ns)
    if photo_actions_enabled(mission.settings, profile):
        _action(placemark, wp, index, mission, profile, ns)


def _document_root(ns: str) -> tuple[ET.Element, ET.Element]:
    ET.register_namespace("wpml", ns)
    root = ET.Element(_kml("kml"))
    document = ET.SubElement(root, _kml("Document"))
    return root, document


def template_kml(mission: MissionPlan, profile: CompatibilityProfile) -> bytes:
    ns = _profile_wpml_ns(profile)
    root, document = _document_root(ns)
    _sub(document, "author", mission.settings.author, ns=ns)
    _sub(document, "createTime", 0, ns=ns)
    _sub(document, "updateTime", 0, ns=ns)
    _mission_config(document, mission, profile, ns)
    folder = ET.SubElement(document, _kml("Folder"))
    _sub(folder, "templateType", "waypoint", ns=ns)
    _sub(folder, "templateId", 0, ns=ns)
    _coordinate_params(folder, mission, ns)
    _sub(folder, "autoFlightSpeed", mission.settings.speed_mps, ns=ns)
    _sub(folder, "gimbalPitchMode", "usePointSetting", ns=ns)
    _sub(folder, "globalShootHeight", mission.settings.altitude_m, ns=ns)
    _sub(folder, "globalWaypointTurnMode", "toPointAndStopWithDiscontinuityCurvature", ns=ns)
    _sub(folder, "globalUseStraightLine", 1, ns=ns)
    for index, wp in enumerate(mission.waypoints):
        _placemark(folder, wp, index, mission, profile, template=True, ns=ns)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def waylines_wpml(mission: MissionPlan, profile: CompatibilityProfile) -> bytes:
    ns = _profile_wpml_ns(profile)
    root, document = _document_root(ns)
    _mission_config(document, mission, profile, ns)
    folder = ET.SubElement(document, _kml("Folder"))
    _sub(folder, "templateId", 0, ns=ns)
    _sub(folder, "waylineId", 0, ns=ns)
    _sub(folder, "executeHeightMode", mission.settings.height_mode, ns=ns)
    _sub(folder, "autoFlightSpeed", mission.settings.speed_mps, ns=ns)
    for index, wp in enumerate(mission.waypoints):
        _placemark(folder, wp, index, mission, profile, template=False, ns=ns)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def parse_wayline_points(waylines_bytes: bytes) -> list[tuple[float, float, float]]:
    root = ET.fromstring(waylines_bytes)
    points: list[tuple[float, float, float]] = []
    for placemark in root.findall(".//{http://www.opengis.net/kml/2.2}Placemark"):
        coords = placemark.find(".//{http://www.opengis.net/kml/2.2}coordinates")
        height = next((child for child in placemark if child.tag.endswith("}executeHeight")), None)
        if coords is None or coords.text is None or height is None or height.text is None:
            continue
        lon_text, lat_text, *_ = coords.text.split(",")
        points.append((float(lat_text), float(lon_text), float(height.text)))
    return points
