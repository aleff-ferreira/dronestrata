# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import pytest

from dronestrata.capture_success import _extract_dji_xmp_metadata, _extract_photo_point
from dronestrata.capture_success import PhotoPoint, analyze_capture_points
from dronestrata.flight_package import FlightPackageService
from mission_planner.mission_io import mission_from_dict


def _point(name: str, lon_offset: float, minute: int) -> PhotoPoint:
    return PhotoPoint(
        name=name,
        lat=37.7694,
        lon=-122.4862 + lon_offset,
        altitude_m=70.0,
        altitude_reference="relative",
        captured_at=f"2030-01-01T12:{minute:02d}:00",
        sequence=int(name.split("_")[-1].split(".")[0]),
    )


def _mission_payload(lon_offsets: list[float]) -> dict:
    return {
        "settings": {
            "name": "coverage_check",
            "altitude_m": 70.0,
            "speed_mps": 4.0,
            "rth_height_m": 90.0,
            "capture_mode": "orthomosaic",
            "capture_method": "waypoint",
            "trigger_mode": "waypoint",
            "manual_interval_required": False,
            "gimbal_pitch_deg": -90.0,
        },
        "waypoints": [
            {
                "point": {"lat": 37.7694, "lon": -122.4862 + offset, "alt_m": 70.0},
                "altitude_m": 70.0,
                "speed_mps": 4.0,
                "gimbal_pitch_deg": -90.0,
            }
            for offset in lon_offsets
        ],
    }


def test_capture_analysis_handles_battery_swap_without_false_gap() -> None:
    points = [
        _point("DJI_0001.JPG", 0.0000, 0),
        _point("DJI_0002.JPG", 0.0001, 1),
        _point("DJI_0003.JPG", 0.0002, 2),
        _point("DJI_0004.JPG", 0.0003, 45),
        _point("DJI_0005.JPG", 0.0004, 46),
    ]

    result = analyze_capture_points(points)

    assert result["verdict"] == "ready_to_build"
    assert result["summary"]["path_gap_count"] == 0
    assert result["retake_payload"] is None


def test_capture_reader_uses_exif_fallback_for_dji_gps() -> None:
    reference_dir = Path("references/DCIM/DJI_001")
    try:
        sample = next(reference_dir.glob("*.JPG"))
    except StopIteration:
        pytest.skip("Reference DJI photos are not available in this checkout.")

    point = _extract_photo_point(sample, include_quality=False)

    assert point.lat is not None
    assert point.lon is not None
    assert point.altitude_m is not None
    assert point.captured_at is not None


def test_capture_analysis_detects_spatial_gap_and_builds_retake_payload() -> None:
    points = [
        _point("DJI_0001.JPG", 0.0000, 0),
        _point("DJI_0002.JPG", 0.0001, 1),
        _point("DJI_0003.JPG", 0.0002, 2),
        _point("DJI_0004.JPG", 0.0020, 3),
        _point("DJI_0005.JPG", 0.0021, 4),
        _point("DJI_0006.JPG", 0.0022, 5),
    ]

    result = analyze_capture_points(points)

    assert result["verdict"] == "retake_recommended"
    assert result["summary"]["path_gap_count"] == 1
    assert result["summary"]["retake_waypoint_count"] == 1
    assert result["retake_candidates"][0]["kind"] == "coverage_gap"
    assert result["retake_payload"]["mission"]["waypoints"][0]["photo"] is True


def test_capture_analysis_matches_mission_and_marks_missing_waypoint() -> None:
    mission = mission_from_dict(_mission_payload([0.0000, 0.0010, 0.0020]))
    points = [
        _point("DJI_0001.JPG", 0.0000, 0),
        _point("DJI_0002.JPG", 0.0020, 1),
    ]

    result = analyze_capture_points(points, mission)
    retake_kinds = {candidate["kind"] for candidate in result["retake_candidates"]}

    assert result["verdict"] == "retake_recommended"
    assert "missing_waypoint_photo" in retake_kinds
    assert result["summary"]["expected_photo_waypoints"] == 3
    assert result["summary"]["matched_photo_waypoints"] == 2
    assert result["retake_payload"]["mission"]["settings"]["name"] == "coverage_check_retake"


def test_retake_payload_builds_valid_photo_waypoint_kmz() -> None:
    mission = mission_from_dict(_mission_payload([0.0000, 0.0010, 0.0020]))
    points = [
        _point("DJI_0001.JPG", 0.0000, 0),
        _point("DJI_0002.JPG", 0.0020, 1),
    ]

    result = analyze_capture_points(points, mission)
    bundle = FlightPackageService().validate_wpml_bundle(result["retake_payload"])

    assert bundle["ok"] is True
    assert bundle["waypoint_count"] == result["summary"]["retake_waypoint_count"]
    assert bundle["take_photo_count"] == result["summary"]["retake_waypoint_count"]
    assert bundle["command_audit"]["encoded"]["ordered_gimbal_before_photo_count"] == result["summary"]["retake_waypoint_count"]
    assert bundle["gimbal_pitch_command_deg"] == [-90.0]


def test_dense_photo_set_uses_path_coverage_instead_of_waypoint_one_to_one() -> None:
    mission = mission_from_dict(_mission_payload([0.0000, 0.0010]))
    points = [_point(f"DJI_{index:04d}.JPG", index * 0.0001, index) for index in range(1, 11)]

    result = analyze_capture_points(points, mission)

    assert result["verdict"] == "ready_to_build"
    assert result["summary"]["status"] == "density_mismatch_path_mode"
    assert result["summary"]["density_mismatch"] is True
    assert result["summary"]["retake_waypoint_count"] == 0


def test_dji_xmp_keeps_relative_and_absolute_altitude_separate(tmp_path: Path) -> None:
    photo = tmp_path / "DJI_0001.JPG"
    photo.write_bytes(
        b"jpeg-prefix"
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/" xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/">'
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description drone-dji:RelativeAltitude="+99.900" drone-dji:AbsoluteAltitude="171.823"/>'
        b"</rdf:RDF></x:xmpmeta>"
    )

    metadata = _extract_dji_xmp_metadata(photo)
    point = _extract_photo_point(photo, include_quality=False)

    assert metadata == {"relative_altitude_m": 99.9, "absolute_altitude_m": 171.823}
    assert point.altitude_m == 99.9
    assert point.altitude_reference == "relative_xmp"
    assert point.relative_altitude_m == 99.9
    assert point.absolute_altitude_m == 171.823


def test_absolute_gps_altitude_is_never_used_as_retake_height() -> None:
    points = [
        PhotoPoint(
            name=f"DJI_{index:04d}.JPG",
            lat=37.7694,
            lon=-122.4862 + offset,
            altitude_m=171.823,
            altitude_reference="absolute_gps",
            absolute_altitude_m=171.823,
            captured_at=f"2030-01-01T12:{index:02d}:00",
            sequence=index,
        )
        for index, offset in enumerate((0.0, 0.0001, 0.0002, 0.0020, 0.0021, 0.0022))
    ]

    result = analyze_capture_points(points)

    assert result["summary"]["path_gap_count"] == 1
    assert result["altitude_decision"]["status"] == "operator_input_required"
    assert result["altitude_decision"]["absolute_altitudes_ignored"] == len(points)
    assert result["retake_candidates"][0]["altitude_m"] is None
    assert result["retake_payload"] is None


def test_retake_altitude_override_requires_and_preserves_acknowledgement() -> None:
    points = [
        PhotoPoint(
            name=f"DJI_{index:04d}.JPG",
            lat=37.7694,
            lon=-122.4862 + offset,
            altitude_m=171.823,
            altitude_reference="absolute_gps",
            absolute_altitude_m=171.823,
            sequence=index,
        )
        for index, offset in enumerate((0.0, 0.0001, 0.0002, 0.0020, 0.0021, 0.0022))
    ]

    unacknowledged = analyze_capture_points(points, retake_altitude_m=82.5)
    assert unacknowledged["altitude_decision"]["status"] == "acknowledgement_required"
    assert unacknowledged["retake_payload"] is None

    acknowledgement = {
        "acknowledged": True,
        "decision": "override",
        "label": "82.5 m is relative to this takeoff point",
        "created_at": "2030-01-01T13:00:00Z",
    }
    accepted = analyze_capture_points(
        points,
        retake_altitude_m=82.5,
        retake_altitude_acknowledgement=acknowledgement,
    )
    assert accepted["altitude_decision"]["source"] == "operator_override"
    assert accepted["retake_payload"]["mission"]["waypoints"][0]["altitude_m"] == 82.5
    assert accepted["retake_payload"]["user_acknowledgements"]["retake_altitude_override"] == acknowledgement
