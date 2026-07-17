# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import json
import zipfile

from mission_planner.waypoint_directory import WaypointFile, analyze_waypoint_files


def _kmz_bytes(namespace: str = "http://www.uav.com/wpmz/1.0.2", *, take_photo: bool = False) -> bytes:
    action = """
        <wpml:actionGroup>
          <wpml:actionGroupId>1</wpml:actionGroupId>
          <wpml:actionGroupStartIndex>0</wpml:actionGroupStartIndex>
          <wpml:actionGroupEndIndex>0</wpml:actionGroupEndIndex>
          <wpml:actionGroupMode>parallel</wpml:actionGroupMode>
          <wpml:actionTrigger><wpml:actionTriggerType>reachPoint</wpml:actionTriggerType></wpml:actionTrigger>
          <wpml:action>
            <wpml:actionId>1</wpml:actionId>
            <wpml:actionActuatorFunc>takePhoto</wpml:actionActuatorFunc>
            <wpml:actionActuatorFuncParam><wpml:payloadPositionIndex>0</wpml:payloadPositionIndex><wpml:useGlobalPayloadLensIndex>0</wpml:useGlobalPayloadLensIndex></wpml:actionActuatorFuncParam>
          </wpml:action>
        </wpml:actionGroup>
""" if take_photo else ""
    template = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="{namespace}">
  <Document>
    <wpml:author>fly</wpml:author>
    <wpml:createTime>1776542570350</wpml:createTime>
    <wpml:updateTime>1776542570350</wpml:updateTime>
    <wpml:missionConfig>
      <wpml:flyToWaylineMode>safely</wpml:flyToWaylineMode>
      <wpml:finishAction>goHome</wpml:finishAction>
      <wpml:exitOnRCLost>executeLostAction</wpml:exitOnRCLost>
      <wpml:executeRCLostAction>goBack</wpml:executeRCLostAction>
      <wpml:globalTransitionalSpeed>2.5</wpml:globalTransitionalSpeed>
      <wpml:droneInfo><wpml:droneEnumValue>68</wpml:droneEnumValue><wpml:droneSubEnumValue>0</wpml:droneSubEnumValue></wpml:droneInfo>
    </wpml:missionConfig>
  </Document>
</kml>"""
    waylines = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="{namespace}">
  <Document>
    <wpml:missionConfig>
      <wpml:flyToWaylineMode>safely</wpml:flyToWaylineMode>
      <wpml:finishAction>goHome</wpml:finishAction>
      <wpml:exitOnRCLost>executeLostAction</wpml:exitOnRCLost>
      <wpml:executeRCLostAction>goBack</wpml:executeRCLostAction>
      <wpml:globalTransitionalSpeed>2.5</wpml:globalTransitionalSpeed>
      <wpml:droneInfo><wpml:droneEnumValue>68</wpml:droneEnumValue><wpml:droneSubEnumValue>0</wpml:droneSubEnumValue></wpml:droneInfo>
    </wpml:missionConfig>
    <Folder>
      <wpml:templateId>0</wpml:templateId>
      <wpml:waylineId>0</wpml:waylineId>
      <wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode>
      <wpml:autoFlightSpeed>2.5</wpml:autoFlightSpeed>
      <Placemark>
        <Point><coordinates>-105.0,40.0</coordinates></Point>
        <wpml:index>0</wpml:index>
        <wpml:executeHeight>50</wpml:executeHeight>
        <wpml:waypointSpeed>2.5</wpml:waypointSpeed>
        <wpml:payloadPositionIndex>0</wpml:payloadPositionIndex>
{action}
      </Placemark>
      <Placemark>
        <Point><coordinates>-105.001,40.001</coordinates></Point>
        <wpml:index>1</wpml:index>
        <wpml:executeHeight>50</wpml:executeHeight>
        <wpml:waypointSpeed>2.5</wpml:waypointSpeed>
        <wpml:payloadPositionIndex>0</wpml:payloadPositionIndex>
      </Placemark>
    </Folder>
  </Document>
</kml>"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("wpmz/template.kml", template)
        zf.writestr("wpmz/waylines.wpml", waylines)
    return buffer.getvalue()


def test_analyzes_waypoint_folder_with_capabilities_and_alt_namespace() -> None:
    files = [
        WaypointFile("waypoint/capability/SPEEDCapability.json", json.dumps({"min": 0.1, "max": 15.0, "defaultValue": 2.5}).encode()),
        WaypointFile("waypoint/capability/GIMBAL_PITCHCapability.json", json.dumps({"min": -90, "max": 55}).encode()),
        WaypointFile("waypoint/capability/LOST_ACTIONCapability.json", json.dumps(["RTH", "Hover"]).encode()),
        WaypointFile("waypoint/00000000-0000-4000-8000-000000000001/00000000-0000-4000-8000-000000000001.kmz", _kmz_bytes()),
    ]
    report = analyze_waypoint_files(files)
    assert report["summary"]["kmz_count"] == 1
    assert report["summary"]["capability_file_count"] == 3
    assert report["summary"]["valid_placeholder_count"] == 1
    assert report["profile"]["drone_info"]["drone_enum_value"] == 68
    assert report["profile"]["payload_info"]["payload_enum_value"] is None
    assert report["derived_limits"]["speed_max_mps"] == 15.0
    assert report["compatibility"]["profile_verified"] is True


def test_expands_zipped_waypoint_directory() -> None:
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("waypoint/capability/SPEEDCapability.json", json.dumps({"min": 1, "max": 8, "defaultValue": 2.5}))
        zf.writestr("waypoint/test/test.kmz", _kmz_bytes("http://www.dji.com/wpmz/1.0.2"))
    report = analyze_waypoint_files([WaypointFile("waypoint.zip", zip_buffer.getvalue())])
    assert report["summary"]["kmz_count"] == 1
    assert report["kmz_files"][0]["namespaces"]["http://www.dji.com/wpmz/1.0.2"] > 0


def test_take_photo_action_support_is_verified_from_user_files() -> None:
    report = analyze_waypoint_files([
        WaypointFile("waypoint/capability/SPEEDCapability.json", json.dumps({"min": 0.1, "max": 15.0}).encode()),
        WaypointFile("waypoint/test/test.kmz", _kmz_bytes("http://www.dji.com/wpmz/1.0.2", take_photo=True)),
    ])
    assert report["field_catalog"]["takePhoto"]["status"] == "verified_from_user_files"
    assert report["profile"]["action_support"]["takePhoto"] is True
    assert report["profile"]["action_support_status"]["takePhoto"] == "verified_from_user_files"
    assert report["profile"]["wpml_namespace"] == "http://www.dji.com/wpmz/1.0.2"
    assert report["profile"]["action_schema"]["takePhoto"]["actionGroupModes"] == ["parallel"]
    assert report["profile"]["action_schema"]["takePhoto"]["actionTriggerTypes"] == ["reachPoint"]
    assert "useGlobalPayloadLensIndex" in report["profile"]["action_schema"]["takePhoto"]["paramFields"]


def test_reports_recovery_when_no_kmz_exists() -> None:
    report = analyze_waypoint_files([
        WaypointFile("waypoint/capability/SPEEDCapability.json", json.dumps({"min": 1, "max": 8}).encode())
    ])
    assert report["summary"]["kmz_count"] == 0
    assert report["compatibility"]["profile_verified"] is False
    assert any("No KMZ" in item for item in report["compatibility"]["blockers"])
