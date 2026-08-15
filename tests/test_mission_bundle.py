# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import zipfile

import pytest

from dronestrata.flight_package import FlightPackageService, demo_flight_payload


def test_wpml_bundle_validation_reports_photo_actions() -> None:
    service = FlightPackageService()

    result = service.validate_wpml_bundle(demo_flight_payload())

    assert result["ok"] is True
    assert result["waypoint_count"] == 4
    assert result["expected_waypoint_count"] == 4
    assert result["take_photo_count"] == 4
    assert result["gimbal_rotate_count"] == 4
    assert result["gimbal_pitch_command_deg"] == [-90]
    assert result["command_audit"]["ready"] is True
    assert result["command_audit"]["encoded"]["ordered_gimbal_before_photo_count"] == 4
    assert result["altitude_m"] == [70]
    assert result["speed_mps"] == [4.5]
    assert result["gimbal_pitch_deg"] == [-90]


def test_export_audit_package_contains_kmz_and_report_files() -> None:
    service = FlightPackageService()

    data, filename, content_type = service.build_bundle_bytes(demo_flight_payload(), package="audit")

    assert filename.endswith(".export.zip")
    assert content_type == "application/zip"
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
    assert any(name.endswith(".kmz") for name in names)
    assert any(name.endswith(".manifest.json") for name in names)


def test_flyable_export_rejects_blocking_mission_errors() -> None:
    service = FlightPackageService()
    payload = demo_flight_payload()
    payload["waypoints"] = []

    with pytest.raises(ValueError, match="structural validation errors that cannot be overridden"):
        service.build_bundle_bytes(payload, package="kmz")
