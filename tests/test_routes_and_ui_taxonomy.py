# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

from dronestrata.app_server import PRIMARY_ROUTES


ROOT = Path(__file__).resolve().parents[1]


def test_primary_routes_use_native_lifecycle_names() -> None:
    all_routes = "\n".join(PRIMARY_ROUTES["GET"] + PRIMARY_ROUTES["POST"])

    assert "/api/project/status" in all_routes
    assert "/api/photos/inspect" in all_routes
    assert "/api/capture/analyze" in all_routes
    assert "/api/capture/retake-export" in all_routes
    assert "/api/files/locations" in all_routes
    assert "/api/files/list" in all_routes
    assert "/api/files/upload" in all_routes
    assert "/api/photos/subset" in all_routes
    assert "/api/map/command-plan" in all_routes
    assert "/api/dji-fly/preview-load" in all_routes
    assert "/api/package/export" in all_routes
    assert "/media/dronestrata_icon.png" in PRIMARY_ROUTES["GET"]
    assert "/media/orthomosaic-canopy.png" in PRIMARY_ROUTES["GET"]
    assert "/api/micmac/plan" not in all_routes
    assert "/api/dataset/analyze" not in all_routes
    assert "/api/report/export" not in all_routes


def test_main_ui_media_route_is_exactly_allowlisted() -> None:
    server = (ROOT / "dronestrata" / "app_server.py").read_text(encoding="utf-8")

    assert 'parsed.path == "/media/dronestrata_icon.png"' in server
    assert 'parsed.path == "/media/orthomosaic-canopy.png"' in server
    assert 'parsed.path.startswith("/media/")' not in server


def test_native_ui_does_not_use_old_primary_labels_or_routes() -> None:
    index = (ROOT / "dronestrata" / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "dronestrata" / "web" / "app.js").read_text(encoding="utf-8")
    combined = index + "\n" + script

    for label in [
        "Design Flight",
        "Load into DJI Fly",
        "Import Photos",
        "Check capture success",
        "Export retake mission",
        "Build Map",
        "Inspect Results",
        "Export Package",
        "Build progress",
    ]:
        assert label in combined

    assert "Process Dataset" not in combined
    assert "Install / Verify" not in combined
    assert "/api/micmac/" not in combined
    assert "/api/dataset/analyze" not in combined


def test_native_ui_exposes_independent_task_modes() -> None:
    index = (ROOT / "dronestrata" / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "dronestrata" / "web" / "app.js").read_text(encoding="utf-8")
    combined = index + "\n" + script

    for label in ["Mission Only", "Orthomosaic Only", "Full Workflow"]:
        assert label in combined

    assert "Just plan a flight" in index
    assert "Just build an orthomosaic" in index
    assert "No mission file is required" in index
    assert 'steps: ["design_flight", "load_into_dji_fly"]' in script
    assert 'steps: ["import_photos", "build_map", "inspect_results", "export_package"]' in script


def test_native_ui_explains_remote_and_browser_file_sources() -> None:
    index = (ROOT / "dronestrata" / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "dronestrata" / "web" / "app.js").read_text(encoding="utf-8")

    for text in [
        "Browse server",
        "Upload photo folder",
        "Upload selected photos",
        "Use reference photos",
        "server-visible waypoint folder",
        "Upload from this browser",
    ]:
        assert text in index + script

    assert "/api/files/list" in script
    assert "/api/files/upload" in script
    assert "/api/photos/subset" in script
    assert "activityPanel" in index
    assert "apiFormWithProgress" in script
    assert "Uploading ${files.length} file(s)" in script
    assert "progressFill" in index
    assert "renderProgress" in script
    assert "Use survey" in script
    assert "Use block" in script
    assert "Pause or battery swap recognized" in script


def test_native_ui_exposes_capture_success_without_requiring_mission_design() -> None:
    index = (ROOT / "dronestrata" / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "dronestrata" / "web" / "app.js").read_text(encoding="utf-8")
    combined = index + "\n" + script

    assert "Compare against a planned mission" in index
    assert "This is optional" in index
    assert "/api/capture/analyze" in script
    assert "/api/capture/retake-export" in script
    assert "parseCaptureMissionPayload" in script
    assert "lastCaptureAnalysis" in script
    assert "Proceed to Build Map" in combined
