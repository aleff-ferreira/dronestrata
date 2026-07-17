# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import json
import zipfile
from xml.etree import ElementTree as ET

from mission_planner.capability_probe import build_capability_probe_package
from mission_planner.models import Point
from mission_planner.waypoint_directory import WaypointFile, analyze_waypoint_files


def _waylines_from_package(package: bytes, key: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(package)) as package_zip:
        kmz_name = next(name for name in package_zip.namelist() if key in name and name.endswith(".kmz"))
        with zipfile.ZipFile(io.BytesIO(package_zip.read(kmz_name))) as kmz_zip:
            return kmz_zip.read("wpmz/waylines.wpml")


def test_capability_probe_package_contains_standard_and_interval_kmzs(fake_profile) -> None:
    data, manifest = build_capability_probe_package(
        fake_profile,
        origin=Point(37.7694, -122.4862, 35),
        altitude_m=35,
        speed_mps=2.5,
        distance_interval_m=12,
        time_interval_s=2.5,
    )

    assert manifest["package_type"] == "device_capability_probe"
    assert [probe["key"] for probe in manifest["probes"]] == [
        "reachpoint_take_photo",
        "gimbal_then_take_photo",
        "distance_interval_take_photo",
        "time_interval_take_photo",
    ]
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = sorted(zf.namelist())
        assert "README.device_capability_probe.html" in names
        assert "manifest.device_capability_probe.json" in names
        assert "manual_results_template.json" in names
        assert sum(name.startswith("missions/") and name.endswith(".kmz") for name in names) == 4

    distance_wpml = _waylines_from_package(data, "distance_interval")
    timing_wpml = _waylines_from_package(data, "time_interval")
    assert b"multipleDistance" in distance_wpml
    assert b"<wpml:actionTriggerParam>12</wpml:actionTriggerParam>" in distance_wpml
    assert b"multipleTiming" in timing_wpml
    assert b"<wpml:actionTriggerParam>2.5</wpml:actionTriggerParam>" in timing_wpml


def test_waypoint_folder_analysis_promotes_observed_interval_triggers(fake_profile) -> None:
    data, _manifest = build_capability_probe_package(
        fake_profile,
        origin=Point(37.7694, -122.4862, 35),
        altitude_m=35,
        speed_mps=2.5,
    )
    with zipfile.ZipFile(io.BytesIO(data)) as package_zip:
        distance_kmz = package_zip.read(next(name for name in package_zip.namelist() if "distance_interval" in name))
        timing_kmz = package_zip.read(next(name for name in package_zip.namelist() if "time_interval" in name))

    report = analyze_waypoint_files([
        WaypointFile("waypoint/11111111-1111-4111-8111-111111111111/11111111-1111-4111-8111-111111111111.kmz", distance_kmz),
        WaypointFile("waypoint/22222222-2222-4222-8222-222222222222/22222222-2222-4222-8222-222222222222.kmz", timing_kmz),
    ])

    assert report["profile"]["action_support"]["multipleDistance"] is True
    assert report["profile"]["action_support"]["multipleTiming"] is True
    assert report["profile"]["action_support_status"]["multipleDistance"] == "verified_from_user_files"
    assert report["profile"]["action_support_status"]["multipleTiming"] == "verified_from_user_files"
    schema = report["profile"]["action_schema"]["takePhoto"]
    assert "multipleDistance" in schema["actionTriggerTypes"]
    assert "multipleTiming" in schema["actionTriggerTypes"]
    serialized = json.dumps(report["profile"], sort_keys=True)
    assert "multipleDistance interval trigger evidence" in serialized
