# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from dronestrata.flight_package import FlightPackageService, OperatorOverrideRequired, demo_flight_payload
from dronestrata.safe_ops import OperationLog
from mission_planner.validation import STRUCTURAL_EXPORT_CODES, split_blocking_codes


def _service(tmp_path: Path) -> FlightPackageService:
    return FlightPackageService(
        profile_path=tmp_path / "active_profile.json",
        log=OperationLog(tmp_path / "logs"),
        payload_store_dir=tmp_path / "payloads",
    )


def _overridable_payload() -> dict:
    payload = demo_flight_payload()
    for waypoint in payload["waypoints"]:
        waypoint["speed_mps"] = 99.0
    return payload


def test_split_blocking_codes_partitions_structural_and_operational() -> None:
    report = {
        "ok": False,
        "issues": [
            {"severity": "error", "code": "no-waypoints", "message": "x", "category": "blocking"},
            {"severity": "error", "code": "too-many-waypoints", "message": "x", "category": None},
            {"severity": "error", "code": "mission-set-count-mismatch", "message": "x", "category": "blocking"},
            {"severity": "warning", "code": "long-segment", "message": "x", "category": "pilot_review"},
        ],
    }

    structural, overridable = split_blocking_codes(report)

    assert structural == ["mission-set-count-mismatch", "no-waypoints"]
    assert overridable == ["too-many-waypoints"]
    assert "no-waypoints" in STRUCTURAL_EXPORT_CODES


def test_export_refuses_overridable_blockers_without_override(tmp_path: Path) -> None:
    service = _service(tmp_path)
    with pytest.raises(OperatorOverrideRequired, match="operator_override") as excinfo:
        service.build_bundle_bytes(_overridable_payload(), package="audit")
    assert excinfo.value.code == "flight.operator_override_required"
    assert "speed-range" in excinfo.value.evidence["overridable_codes"]
    assert excinfo.value.evidence["messages"]
    assert len(excinfo.value.evidence["messages"]) == len(set(excinfo.value.evidence["messages"]))


def test_export_with_operator_override_records_the_decision(tmp_path: Path) -> None:
    service = _service(tmp_path)
    payload = _overridable_payload()
    payload["operator_override"] = {"accepted": True, "reason": "Test range flight over private land; speed accepted."}

    data, filename, content_type = service.build_bundle_bytes(payload, package="audit")

    assert filename.endswith(".export.zip")
    assert content_type == "application/zip"
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        names = bundle.namelist()
        override_name = next(name for name in names if name.endswith(".operator_override.json"))
        record = json.loads(bundle.read(override_name))
        manifest_name = next(name for name in names if name.endswith(".manifest.json"))
        manifest = json.loads(bundle.read(manifest_name))
    assert record["accepted"] is True
    assert record["reason"].startswith("Test range flight")
    assert "speed-range" in record["overridden_codes"]
    assert manifest["operator_override"]["overridden_codes"] == record["overridden_codes"]


def test_bare_kmz_export_honors_the_same_override(tmp_path: Path) -> None:
    service = _service(tmp_path)
    payload = _overridable_payload()
    payload["operator_override"] = {"accepted": True, "reason": "Speed limit accepted for this test."}

    data, filename, content_type = service.build_bundle_bytes(payload, package="kmz")

    assert filename.endswith(".kmz")
    assert content_type == "application/vnd.google-earth.kmz"
    assert data[:2] == b"PK"


def test_structural_failures_cannot_be_overridden(tmp_path: Path) -> None:
    service = _service(tmp_path)
    payload = demo_flight_payload()
    payload["waypoints"][0]["point"]["lat"] = 200.0
    payload["operator_override"] = {"accepted": True, "reason": "Please export anyway."}

    with pytest.raises(ValueError, match="cannot be overridden"):
        service.build_bundle_bytes(payload, package="audit")


def test_override_without_reason_is_rejected(tmp_path: Path) -> None:
    service = _service(tmp_path)
    payload = _overridable_payload()
    payload["operator_override"] = {"accepted": True, "reason": "   "}

    with pytest.raises(OperatorOverrideRequired, match="operator_override"):
        service.build_bundle_bytes(payload, package="audit")


def test_validate_payload_reports_override_policy(tmp_path: Path) -> None:
    service = _service(tmp_path)

    result = service.validate_payload(_overridable_payload(), require_exportable=True)

    policy = result["override_policy"]
    assert "speed-range" in policy["overridable_codes"]
    assert policy["structural_codes"] == []
