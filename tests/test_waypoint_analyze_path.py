# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from dronestrata.flight_package import FlightPackageService
from dronestrata.safe_ops import OperationLog
from mission_planner.mtp_bridge import _postprocess_discovery_candidates


def _service(tmp_path: Path) -> FlightPackageService:
    return FlightPackageService(
        profile_path=tmp_path / "active_profile.json",
        log=OperationLog(tmp_path / "logs"),
        payload_store_dir=tmp_path / "payloads",
    )


def _tiny_kmz() -> bytes:
    waylines = b"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.uav.com/wpmz/1.0.2">
  <Document>
    <Folder>
      <Placemark>
        <Point><coordinates>-105.0,40.0</coordinates></Point>
        <wpml:index>0</wpml:index>
        <wpml:executeHeight>100</wpml:executeHeight>
        <wpml:waypointSpeed>7</wpml:waypointSpeed>
        <wpml:action><wpml:actionActuatorFunc>takePhoto</wpml:actionActuatorFunc></wpml:action>
      </Placemark>
    </Folder>
  </Document>
</kml>"""
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as zf:
        zf.writestr("wpmz/template.kml", b"<kml/>")
        zf.writestr("wpmz/waylines.wpml", waylines)
    return raw.getvalue()


def _write_waypoint_folder(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "WaypointMap_20260418_143655.kmz").write_bytes(_tiny_kmz())
    (root / "mission_note.json").write_text("{}", encoding="utf-8")


def test_waypoint_analyze_path_reads_a_server_reachable_folder(tmp_path: Path) -> None:
    folder = tmp_path / "waypoint"
    _write_waypoint_folder(folder)
    service = _service(tmp_path)

    report = service.waypoint_analyze_path(folder)

    assert report["summary"]["file_count"] == 2
    assert report["summary"]["kmz_count"] == 1
    assert "mtp_bridge" not in report


def test_waypoint_analyze_path_rejects_an_unreachable_folder(tmp_path: Path) -> None:
    service = _service(tmp_path)
    with pytest.raises(ValueError, match="not reachable"):
        service.waypoint_analyze_path(tmp_path / "missing")


def test_waypoint_analyze_path_rejects_an_empty_folder(tmp_path: Path) -> None:
    empty = tmp_path / "waypoint"
    empty.mkdir()
    service = _service(tmp_path)
    with pytest.raises(ValueError, match="No readable files"):
        service.waypoint_analyze_path(empty)


def test_waypoint_analyze_path_stages_mtp_paths_through_the_bridge(tmp_path: Path, monkeypatch) -> None:
    staged = tmp_path / "mtp_mirror" / "waypoint"
    _write_waypoint_folder(staged)
    service = _service(tmp_path)
    mtp_path = "This PC\\Aleff's A55\\Internal storage\\Android\\data\\dji.go.v5\\files\\waypoint"

    def fake_import(raw_path: str, *, purpose: str = "working") -> dict[str, object]:
        assert raw_path == mtp_path
        assert purpose == "analyze"
        return {
            "ok": True,
            "mtp_path": raw_path,
            "mirror_wsl_path": str(staged),
            "mirror_windows_path": "C:\\Users\\aleff\\AppData\\Local\\DroneStrata\\mtp_waypoint_bridge\\staged",
            "item_count": 2,
        }

    monkeypatch.setattr(service.mtp_bridge, "import_waypoint", fake_import)

    report = service.waypoint_analyze_path(mtp_path)

    assert report["summary"]["file_count"] == 2
    assert report["mtp_bridge"]["ok"] is True
    assert report["mtp_bridge"]["mirror_wsl_path"] == str(staged)
    assert any("MTP bridge" in line for line in report["plain_language"])


def test_single_discovery_candidate_object_is_treated_as_a_list() -> None:
    lone = {
        "label": "DJI Fly waypoint folder",
        "path": "This PC\\Phone\\Internal storage\\Android\\data\\dji.go.v5\\files\\waypoint",
        "kind": "dji_waypoint_folder",
        "source": "windows_mtp",
    }

    processed = _postprocess_discovery_candidates(dict(lone))

    assert len(processed) == 1
    assert processed[0]["kind"] == "dji_waypoint_folder"
    assert processed[0]["selectable"] is True
