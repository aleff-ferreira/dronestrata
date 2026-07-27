# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import stat
import io
import zipfile
from pathlib import Path

import pytest

from dronestrata import app_server
from dronestrata.flight_package import FlightPackageService, demo_flight_payload
from dronestrata.safe_ops import OperationLog


def _service(tmp_path: Path) -> FlightPackageService:
    return FlightPackageService(
        log=OperationLog(tmp_path / "logs"),
        payload_store_dir=tmp_path / "payloads",
    )


def test_planner_payload_round_trip_is_hash_bound_and_resolvable(tmp_path: Path) -> None:
    service = _service(tmp_path)
    payload = {"mission": demo_flight_payload(), "user_acknowledgements": {"terrain": {"decision": "reviewed"}}}

    stored = service.store_planner_payload(payload)
    loaded = service.get_planner_payload(stored["payload_id"], sha256=stored["sha256"])
    validated = service.validate_stored_planner_payload(stored["payload_id"], sha256=stored["sha256"])
    resolved = service.flight_from_payload(
        {"planner_payload_id": stored["payload_id"], "payload_sha256": stored["sha256"]}
    )

    assert loaded["payload"] == payload
    assert validated["integrity_ok"] is True
    assert validated["mission"]["settings"]["name"] == "dronestrata_demo_mapping"
    assert resolved.settings.name == "dronestrata_demo_mapping"
    assert stored["mission_summary"]["waypoint_count"] == 4
    assert loaded["mission_summary"] == stored["mission_summary"]
    assert stat.S_IMODE(service.payload_store_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((service.payload_store_dir / f"{stored['payload_id']}.json").stat().st_mode) == 0o600


def test_planner_payload_preserves_ordered_acknowledgement_records(tmp_path: Path) -> None:
    service = _service(tmp_path)
    acknowledgements = [
        {"id": "terrain", "decision": "reviewed"},
        {"id": "altitude", "decision": "override", "value_m": 82.5},
    ]

    stored = service.store_planner_payload(
        demo_flight_payload(),
        operator_acknowledgements=acknowledgements,
    )
    loaded = service.get_planner_payload(stored["payload_id"])
    bundle, _name, _content_type = service.build_bundle_bytes(
        {
            "planner_payload_id": stored["payload_id"],
            "payload_sha256": stored["sha256"],
        }
    )
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        acknowledgement_report = json.loads(
            next(
                archive.read(name)
                for name in archive.namelist()
                if name.endswith(".user_acknowledgements.json")
            )
        )

    assert loaded["operator_acknowledgements"] == acknowledgements
    assert loaded["validation"] == loaded["validation_at_store"]
    assert acknowledgement_report == acknowledgements

    empty = service.store_planner_payload(demo_flight_payload(), operator_acknowledgements=[])
    assert service.get_planner_payload(empty["payload_id"])["operator_acknowledgements"] == []


def test_planner_payload_tampering_is_rejected(tmp_path: Path) -> None:
    service = _service(tmp_path)
    stored = service.store_planner_payload(demo_flight_payload())
    path = service.payload_store_dir / f"{stored['payload_id']}.json"
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["payload"]["settings"]["altitude_m"] = 999
    path.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(ValueError, match="integrity"):
        service.get_planner_payload(stored["payload_id"])


def test_stored_payload_can_be_deleted_without_path_injection(tmp_path: Path) -> None:
    service = _service(tmp_path)
    stored = service.store_planner_payload(demo_flight_payload())

    deleted = service.delete_planner_payload(stored["payload_id"])

    assert deleted["ok"] is True
    with pytest.raises(FileNotFoundError):
        service.get_planner_payload(stored["payload_id"])
    with pytest.raises(ValueError, match="Invalid"):
        service.get_planner_payload("../../profile")


def test_demo_install_override_is_exact_mission_bound(tmp_path: Path, monkeypatch) -> None:
    service = _service(tmp_path)
    stored = service.store_planner_payload(demo_flight_payload())
    monkeypatch.setattr(app_server, "FLIGHT", service)
    handler = object.__new__(app_server.DroneStrataHandler)
    request = {"payload_id": stored["payload_id"], "mission_sha256": stored["sha256"]}

    with pytest.raises(app_server.OperatorDecisionRequired) as blocked:
        handler._resolved_mission_payload(request, require_acknowledged_demo=True)
    assert blocked.value.code == "demo_coordinates_review"

    request["acknowledgements"] = [{
        "code": "allow_demo_mission",
        "confirmed": True,
        "mission_sha256": "0" * 64,
        "acknowledgement": "LOAD DEMO COORDINATES",
        "reason": "Verified route",
    }]
    with pytest.raises(app_server.OperatorDecisionRequired):
        handler._resolved_mission_payload(request, require_acknowledged_demo=True)

    request["acknowledgements"][0]["mission_sha256"] = stored["sha256"]
    resolved = handler._resolved_mission_payload(request, require_acknowledged_demo=True)
    assert resolved["settings"]["name"] == "dronestrata_demo_mapping"
