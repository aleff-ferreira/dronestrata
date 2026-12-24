# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import re
import shutil
import socket
import sys
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qs, urlparse

from . import __version__
from .capture_success import analyze_capture_folder
from .acquisition import (
    optimize_acquisition,
    plan_adaptive_acquisition,
    simulate_acquisition_ablation,
    validate_acquisition_manifest,
)
from .dependency_doctor import (
    activate_tools_env,
    cancel_dependency_install,
    cleanup_dependency_cache,
    dependency_install_status,
    dependency_status,
    install_dependency,
    uninstall_dependency,
)
from .file_access import FileAccessService, parse_multipart_upload
from .flight_package import FlightPackageService, OperatorOverrideRequired
from mission_planner.distance_policy import effective_mission_distance_limit_m
from .local_security import ServerSecurity
from .operator_journey import ProjectLifecycle, readiness_cards, transition
from .paths import LEGACY_MISSION_ROOT, LEGACY_PLANNER_WEB, OP_LOG_DIR, RUNTIME_ROOT, SUITE_WEB, WORKSPACE_ROOT
from .photo_map_engine import (
    MapBuildManager,
    build_map_command_plan,
    config_from_payload,
    create_photo_subset,
    engine_names,
    engine_working_space_multiplier,
    inspect_photo_set,
    list_images,
    resolve_colmap_ortho_resolution_m,
    suggest_map_build,
)
from . import plugins as plugin_seam
from .colmap_engine import baseline_path_for
from .paths import LEGACY_ORTHO_ROOT
from .product_contract import validate_product_contract, verify_product_artifacts
from .project_store import ProjectStore
from .safe_ops import OperationLog, RuntimeInstanceLock, environment_summary

# Files the UI may register from map-run directories (previews, deliverables, QA).
ARTIFACT_EXTS = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".json", ".geojson",
    ".txt", ".log", ".ply", ".las", ".laz", ".wkt", ".csv", ".zip", ".html", ".md",
}


LOG = OperationLog()
PROJECTS = ProjectStore(recover_interrupted=False)
SECURITY = ServerSecurity()
FLIGHT = FlightPackageService(log=LOG)
MAPS = MapBuildManager(log=LOG)
FILES = FileAccessService(log=LOG)
JOURNEY = ProjectLifecycle()
JOURNEY_LOCK = threading.Lock()
PERSIST_LOCK = threading.Lock()
PERSIST_MARKERS: dict[str, tuple[float, tuple[Any, ...]]] = {}
WORKFLOW_LOCK = threading.RLock()
DEPENDENCY_THREAD_LOCK = threading.Lock()
DEPENDENCY_THREAD: threading.Thread | None = None
SHUTTING_DOWN = threading.Event()


class WorkflowConflict(RuntimeError):
    """A requested project transition conflicts with an active local job."""


class OperatorDecisionRequired(ValueError):
    """A structurally valid action needs an explicit, evidence-bound choice."""

    def __init__(self, code: str, message: str, **evidence: Any) -> None:
        super().__init__(message)
        self.code = code
        self.evidence = evidence

def _acquisition_request_from_profile(payload: Mapping[str, Any], profile: Any) -> dict[str, Any]:
    """Merge an acquisition request with the loaded profile's authority.

    Profile ceilings are force-assigned: a client-supplied value can never
    raise the recorded profile altitude or mission-distance limit.
    """

    request = dict(payload)
    if request.get("camera") is None and profile.camera is not None:
        request["camera"] = profile.camera.to_json()
    request["profile_max_altitude_m"] = profile.max_regulatory_altitude_m
    request.setdefault("operational_min_altitude_m", profile.min_altitude_m)
    request.setdefault("operational_max_altitude_m", profile.max_regulatory_altitude_m)
    request.setdefault("nominal_flight_time_min", profile.nominal_flight_time_min)
    request.setdefault("battery_reserve_fraction", profile.min_battery_reserve_percent / 100.0)
    request.setdefault("max_waypoints_per_mission", profile.max_waypoints)
    profile_distance_limit_m = effective_mission_distance_limit_m(profile)
    request.setdefault("max_mission_distance_m", profile_distance_limit_m)
    request["profile_max_mission_distance_m"] = profile_distance_limit_m
    request["mission_distance_policy"] = dict(
        profile.safety_support.get("mission_distance_policy") or {}
    )
    return request


PRIMARY_ROUTES = {
    "GET": [
        "/api/session",
        "/api/project/status",
        "/api/projects/current",
        "/api/projects",
        "/api/project/mission",
        "/api/runs/history",
        "/api/events",
        "/api/dependencies/status",
        "/api/dependencies/install-status",
        "/api/map/status",
        "/api/map/artifact",
        "/api/assistant/status",
        "/api/files/locations",
        "/planner/",
        "/",
        "/app.js",
        "/styles.css",
        "/media/dronestrata_icon.png",
        "/media/orthomosaic-canopy.png",
    ],
    "POST": [
        "/api/projects/current",
        "/api/project/mission",
        "/api/journey/event",
        "/api/map/report",
        "/api/map/accuracy-plan",
        "/api/map/accuracy-review",
        "/api/map/evidence-disposition",
        "/api/waypoint/discover",
        "/api/waypoint/analyze",
        "/api/placeholder/import",
        "/api/profile/verify",
        "/api/flight/validate",
        "/api/flight/export",
        "/api/flight/bundle-check",
        "/api/dji-fly/scan",
        "/api/dji-fly/preview-load",
        "/api/dji-fly/load",
        "/api/dji-fly/rollback",
        "/api/photos/inspect",
        "/api/photos/subset",
        "/api/capture/analyze",
        "/api/capture/retake-export",
        "/api/acquisition/optimize",
        "/api/acquisition/simulate",
        "/api/acquisition/adaptive",
        "/api/acquisition/validate",
        "/api/map/command-plan",
        "/api/map/start",
        "/api/map/stop",
        "/api/map/baseline",
        "/api/map/accept-override",
        "/api/map/resume",
        "/api/assistant/diagnose",
        "/api/package/export",
        "/api/files/list",
        "/api/files/upload",
        "/api/dependencies/install",
        "/api/dependencies/cancel",
        "/api/dependencies/cache-cleanup",
        "/api/dependencies/uninstall",
    ],
}


class DroneStrataHandler(BaseHTTPRequestHandler):
    server_version = f"dronestrata/{__version__}"
    protocol_version = "HTTP/1.1"

    _response_started = False

    def setup(self) -> None:
        super().setup()
        # Bound stalled uploads/downloads so graceful shutdown can drain all
        # request threads instead of waiting forever on an abandoned socket.
        self.connection.settimeout(120.0)

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        headers: dict[str, str] | None = None,
        *,
        planner_network: bool = False,
    ) -> None:
        self._response_started = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Permissions-Policy", "geolocation=(self)")
        self.send_header("Referrer-Policy", "no-referrer")
        if planner_network:
            csp = (
                "default-src 'self'; img-src 'self' data: blob: https://server.arcgisonline.com "
                "https://*.tile.opentopomap.org https://stamen-tiles.a.ssl.fastly.net https://tiles.openfreemap.org; "
                "style-src 'self' 'unsafe-inline'; script-src 'self'; font-src 'self' data: https://demotiles.maplibre.org; "
                "connect-src 'self' https://server.arcgisonline.com https://*.tile.opentopomap.org "
                "https://stamen-tiles.a.ssl.fastly.net https://tiles.openfreemap.org https://demotiles.maplibre.org "
                "https://nominatim.openstreetmap.org; worker-src 'self' blob:; frame-src 'self'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'self'"
            )
        else:
            csp = (
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
                "font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; frame-src 'self'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'self'"
            )
        self.send_header("Content-Security-Policy", csp)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _json(self, status: int, data: object) -> None:
        self._send(status, json.dumps(data, indent=2, sort_keys=True).encode("utf-8"), "application/json")

    def _payload(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 8 * 1024 * 1024:
            raise ValueError("JSON request exceeds the 8 MB control-plane limit.")
        media_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            raise ValueError("API requests must use Content-Type: application/json.")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    @property
    def _client_ip(self) -> str:
        return str(self.client_address[0]) if self.client_address else ""

    def _authorized(self, parsed) -> bool:
        if parsed.path == "/api/session":
            return True
        if not parsed.path.startswith("/api/"):
            return True
        if SECURITY.authorize(self._client_ip, self.headers, self.path):
            return True
        self._json(HTTPStatus.UNAUTHORIZED, {"error": "Pair this browser with the dronestrata server before using its API."})
        return False

    def _stream_file(
        self,
        path: Path,
        *,
        content_type: str | None = None,
        download_name: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        size = path.stat().st_size
        start, end = 0, max(0, size - 1)
        status = HTTPStatus.OK
        range_header = self.headers.get("Range", "")
        if range_header.startswith("bytes=") and size:
            raw_start, _, raw_end = range_header[6:].partition("-")
            try:
                if raw_start:
                    start = int(raw_start)
                    end = int(raw_end) if raw_end else end
                elif raw_end:
                    count = int(raw_end)
                    start = max(0, size - count)
                if start < 0 or end < start or start >= size:
                    raise ValueError
                end = min(end, size - 1)
                status = HTTPStatus.PARTIAL_CONTENT
            except ValueError:
                self._send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, b"", "application/octet-stream", {"Content-Range": f"bytes */{size}"})
                return
        length = max(0, end - start + 1)
        self._response_started = True
        self.send_response(status)
        self.send_header("Content-Type", content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            safe_name = download_name.replace('"', "_").replace("\r", "_").replace("\n", "_")
            self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.close_connection = True
        try:
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining:
                    chunk = handle.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:  # noqa: N802
        self._response_started = False
        parsed = urlparse(self.path)
        if not self._authorized(parsed):
            return
        if parsed.path == "/api/session":
            if not SECURITY.can_issue_session(self._client_ip, self.headers, self.path):
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "The pairing token is missing or invalid."})
                return
            self._send(
                HTTPStatus.OK,
                json.dumps({"ok": True, "token": SECURITY.token, "loopback": SECURITY.loopback_bind}).encode("utf-8"),
                "application/json",
                headers={"Set-Cookie": SECURITY.cookie_header()},
            )
            return
        if parsed.path == "/api/profile":
            self._json(HTTPStatus.OK, FLIGHT.profile_json())
            return
        if parsed.path in {"/api/project/status", "/api/dronestrata/status"}:
            self._json(HTTPStatus.OK, _project_status())
            return
        if parsed.path == "/api/projects/current":
            self._json(HTTPStatus.OK, {"ok": True, "project": _client_project_snapshot()})
            return
        if parsed.path == "/api/projects":
            self._json(HTTPStatus.OK, {"ok": True, "projects": PROJECTS.list_projects()})
            return
        if parsed.path == "/api/runs/history":
            self._json(HTTPStatus.OK, {"ok": True, "runs": _client_run_history()})
            return
        if parsed.path == "/api/project/mission":
            reference = PROJECTS.snapshot().get("mission")
            stored = None
            if reference and hasattr(FLIGHT, "get_planner_payload"):
                try:
                    stored = FLIGHT.get_planner_payload(reference.get("payload_id"), sha256=reference.get("sha256"))
                except (OSError, ValueError) as exc:
                    stored = {"ok": False, "error": str(exc)}
            self._json(
                HTTPStatus.OK,
                {"ok": bool(reference and isinstance(stored, dict) and stored.get("ok")), "mission": reference, "stored": stored},
            )
            return
        if parsed.path in {"/api/map/status", "/api/micmac/status"}:
            status = MAPS.snapshot()
            _persist_map_snapshot(status)
            self._json(HTTPStatus.OK, _with_artifact_capabilities(status))
            return
        if parsed.path == "/api/assistant/status":
            from .local_ai import runtime_status

            self._json(
                HTTPStatus.OK,
                runtime_status(map_running=bool(MAPS.snapshot().get("running"))),
            )
            return
        if parsed.path == "/api/events":
            self._event_stream()
            return
        if parsed.path == "/api/map/artifact":
            params = parse_qs(parsed.query)
            artifact_id = params.get("id", [""])[0]
            if not artifact_id:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "A registered artifact capability ID is required."})
                return
            target = PROJECTS.resolve_artifact(artifact_id)
            if target is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Artifact capability not found in the current project."})
                return
            context = PROJECTS.artifact_context(artifact_id)
            if context and not _artifact_identity_is_current(
                context["run"],
                target,
                record=context.get("record"),
            ):
                self._json(
                    HTTPStatus.CONFLICT,
                    {"error": "This accepted artifact changed after validation and is no longer downloadable as a trusted product."},
                )
                return
            content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            download = target.name if target.suffix.lower() not in {".png", ".jpg", ".jpeg"} else None
            if target.suffix.lower() == ".html":
                content_type = "application/octet-stream"
            self._stream_file(target, content_type=content_type, download_name=download)
            return
        if parsed.path == "/api/files/locations":
            self._json(HTTPStatus.OK, FILES.locations())
            return
        if parsed.path == "/api/dependencies/status":
            self._json(HTTPStatus.OK, _dependency_status_payload())
            return
        if parsed.path == "/api/dependencies/install-status":
            requested = parse_qs(parsed.query).get("id", [""])[0]
            status = dependency_install_status()
            pending_handoff = requested.startswith("dependency-pending-") and status.get("running")
            if requested and status.get("job_id") and requested != status.get("job_id") and not pending_handoff:
                self._json(HTTPStatus.NOT_FOUND, {"error": "That dependency install is no longer the current local job."})
                return
            response: dict[str, Any] = {"ok": True, "job": _dependency_job_payload(status)}
            if not status.get("running"):
                response["dependencies"] = _dependency_status_payload()
            self._json(HTTPStatus.OK, response)
            return
        if parsed.path in {"/planner", "/planner/"}:
            self._serve_file(LEGACY_PLANNER_WEB / "index.html")
            return
        if parsed.path.startswith("/assets/"):
            self._serve_file(LEGACY_PLANNER_WEB / parsed.path.lstrip("/"))
            return
        if parsed.path in {"/", "/index.html"}:
            self._serve_file(SUITE_WEB / "index.html")
            return
        if parsed.path in {"/app.js", "/styles.css"}:
            self._serve_file(SUITE_WEB / parsed.path.lstrip("/"))
            return
        if parsed.path == "/media/orthomosaic-canopy.png":
            self._serve_file(SUITE_WEB / "media" / "orthomosaic-canopy.png")
            return
        if parsed.path == "/media/dronestrata_icon.png":
            self._serve_file(SUITE_WEB / "media" / "dronestrata_icon.png")
            return
        plugin_route = plugin_seam.REGISTRY.routes_get.get(parsed.path)
        if plugin_route is not None:
            try:
                plugin_route(self, parsed, None)
            except Exception as exc:
                if not self._response_started:
                    self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Plugin route failed: {exc}"})
            return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        self._response_started = False
        parsed = urlparse(self.path)
        if SHUTTING_DOWN.is_set():
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "dronestrata is shutting down; no new changes are being accepted."})
            return
        if not self._authorized(parsed):
            return
        try:
            if parsed.path == "/api/files/upload":
                self._file_upload()
                return
            payload = self._payload()
            if parsed.path == "/api/projects/current":
                self._project_update(payload)
                return
            if parsed.path == "/api/project/mission":
                with WORKFLOW_LOCK:
                    self._project_mission(payload)
                return
            if parsed.path in {"/api/journey/event", "/api/workflow/event"}:
                self._journey_event(payload)
                return
            if parsed.path == "/api/map/accuracy-plan":
                from .delivery_accuracy import admit
                raw = base64.b64decode(str(payload.get("survey_base64") or ""), validate=True)
                self._json(HTTPStatus.OK, admit(raw, payload.get("plan", {})))
                return
            if parsed.path == "/api/map/accuracy-review":
                with WORKFLOW_LOCK:
                    self._map_accuracy_review(payload)
                return
            if parsed.path == "/api/map/report":
                self._map_compliance_report(payload)
                return
            if parsed.path == "/api/map/evidence-disposition":
                self._evidence_disposition(payload)
                return
            if parsed.path == "/api/files/list":
                self._json(HTTPStatus.OK, FILES.list_directory(payload.get("path"), kind=str(payload.get("kind") or "any")))
                return
            if parsed.path == "/api/dependencies/install":
                with WORKFLOW_LOCK:
                    self._start_dependency_install(str(payload.get("name") or ""))
                return
            if parsed.path == "/api/dependencies/cancel":
                requested_job = str(payload.get("job_id") or "")
                current_job = dependency_install_status()
                if not requested_job or requested_job != str(current_job.get("job_id") or ""):
                    self._json(
                        HTTPStatus.CONFLICT,
                        {"error": "That install is no longer the active managed dependency job."},
                    )
                    return
                result = cancel_dependency_install()
                self._json(HTTPStatus.ACCEPTED if result.get("ok") else HTTPStatus.CONFLICT, result)
                return
            if parsed.path == "/api/dependencies/cache-cleanup":
                with WORKFLOW_LOCK:
                    self._require_idle_map("clean dependency caches")
                    self._require_idle_dependency_install("clean dependency caches")
                    result = cleanup_dependency_cache(log=LOG)
                self._json(HTTPStatus.OK if result.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY, result)
                return
            if parsed.path == "/api/dependencies/uninstall":
                with WORKFLOW_LOCK:
                    self._require_idle_map("remove a managed dependency")
                    self._require_idle_dependency_install("remove a managed dependency")
                    result = uninstall_dependency(str(payload.get("name") or ""), log=LOG)
                self._json(HTTPStatus.OK if result.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY, result)
                return
            if parsed.path in {"/api/waypoint/discover", "/api/windows/waypoint-locations"}:
                self._json(HTTPStatus.OK, FLIGHT.discover_waypoint_locations(payload.get("query")))
                return
            if parsed.path == "/api/waypoint/analyze":
                if payload.get("waypoint_root"):
                    report = FLIGHT.waypoint_analyze_path(
                        str(payload["waypoint_root"]),
                        save_verified_profile=bool(payload.get("save_profile")),
                    )
                else:
                    report = FLIGHT.waypoint_analyze(payload.get("files", []), save_verified_profile=bool(payload.get("save_profile")))
                self._json(HTTPStatus.OK, report)
                return
            if parsed.path == "/api/placeholder/import":
                report = FLIGHT.import_placeholder(str(payload.get("filename") or "uploaded.kmz"), str(payload.get("content_base64") or ""))
                self._json(HTTPStatus.OK, report)
                return
            if parsed.path == "/api/profile/verify":
                report = FLIGHT.verify_profile_from_placeholder(str(payload.get("filename") or "uploaded.kmz"), str(payload.get("content_base64") or ""))
                status = HTTPStatus.OK if report.get("ok", True) else HTTPStatus.UNPROCESSABLE_ENTITY
                self._json(status, report)
                return
            if parsed.path in {"/api/flight/validate", "/api/validate"}:
                self._json(HTTPStatus.OK, FLIGHT.validate_payload(payload, require_exportable=False))
                return
            if parsed.path in {"/api/flight/export", "/api/export"}:
                with WORKFLOW_LOCK:
                    self._flight_export(parsed, payload)
                return
            if parsed.path in {"/api/flight/bundle-check", "/api/mission/bundle/validate"}:
                self._json(HTTPStatus.OK, FLIGHT.validate_wpml_bundle(payload))
                return
            if parsed.path in {"/api/dji-fly/scan", "/api/install/scan"}:
                paths = []
                if payload.get("waypoint_root"):
                    paths.append(str(payload["waypoint_root"]))
                paths.extend(str(item) for item in payload.get("extra_paths", []) if item)
                self._json(HTTPStatus.OK, FLIGHT.scan_install_roots(paths))
                return
            if parsed.path in {"/api/dji-fly/preview-load", "/api/install/dry-run"}:
                with WORKFLOW_LOCK:
                    mission_payload = self._resolved_mission_payload(payload)
                    result = FLIGHT.plan_install_transaction(
                        str(payload.get("waypoint_root") or ""),
                        mission_payload,
                        selector=str(payload.get("placeholder_selector")) if payload.get("placeholder_selector") else None,
                    )
                self._json(HTTPStatus.OK, result)
                return
            if parsed.path in {"/api/dji-fly/load", "/api/install/apply"}:
                with WORKFLOW_LOCK:
                    mission_payload = self._resolved_mission_payload(payload, require_acknowledged_demo=True)
                    result = FLIGHT.apply_install_transaction(
                        str(payload.get("waypoint_root") or ""),
                        mission_payload,
                        selector=str(payload.get("placeholder_selector")) if payload.get("placeholder_selector") else None,
                        plan_id=str(payload.get("plan_id") or ""),
                    )
                self._json(HTTPStatus.OK, result)
                return
            if parsed.path in {"/api/dji-fly/rollback", "/api/install/rollback"}:
                with WORKFLOW_LOCK:
                    result = FLIGHT.rollback_install(str(payload.get("waypoint_root") or ""), str(payload.get("backup_dir") or ""))
                self._json(HTTPStatus.OK, result)
                return
            if parsed.path in {"/api/photos/inspect", "/api/dataset/analyze"}:
                with WORKFLOW_LOCK:
                    self._require_idle_map("select another photo dataset")
                    inspection = inspect_photo_set(str(payload.get("photos_dir") or payload.get("images_dir") or payload.get("path") or ""))
                    suggestion = suggest_map_build(inspection)
                    dataset = PROJECTS.set_dataset(
                        inspection.path,
                        inspection=inspection.to_json(),
                        suggestion=suggestion.to_json(),
                        strong=bool(payload.get("strong_fingerprint", False)),
                    )
                    _reset_idle_map_manager()
                self._json(
                    HTTPStatus.OK,
                    {
                        "inspection": inspection.to_json(),
                        "suggestion": suggestion.to_json(),
                        "dataset": dataset,
                        "preflight": _map_storage_preflight(suggestion.output_root, inspection.total_size_bytes, suggestion.engine),
                        "georeference_preflight": _map_georeference_preflight(suggestion, inspection),
                    },
                )
                return
            if parsed.path == "/api/photos/subset":
                result = create_photo_subset(
                    str(payload.get("photos_dir") or payload.get("images_dir") or payload.get("path") or ""),
                    str(payload.get("first_image") or ""),
                    str(payload.get("last_image") or ""),
                    log=LOG,
                )
                self._json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/capture/analyze":
                mission_payload = payload.get("mission_payload") or payload.get("mission") or payload.get("flight")
                if not isinstance(mission_payload, dict):
                    reference = PROJECTS.snapshot().get("mission") or {}
                    if reference.get("payload_id") and hasattr(FLIGHT, "get_planner_payload"):
                        try:
                            stored = FLIGHT.get_planner_payload(reference["payload_id"], sha256=reference.get("sha256"))
                            if stored.get("ok"):
                                mission_payload = stored.get("payload")
                        except (OSError, ValueError):
                            mission_payload = None
                result = analyze_capture_folder(
                    str(payload.get("photos_dir") or payload.get("images_dir") or payload.get("path") or ""),
                    mission_payload if isinstance(mission_payload, dict) else None,
                    retake_altitude_m=payload.get("retake_altitude_m"),
                    retake_altitude_acknowledgement=(
                        payload.get("retake_altitude_acknowledgement")
                        if isinstance(payload.get("retake_altitude_acknowledgement"), dict)
                        else None
                    ),
                )
                self._json(HTTPStatus.OK, result)
                return
            if parsed.path == "/api/capture/retake-export":
                retake_payload = payload.get("retake_payload")
                if not isinstance(retake_payload, dict):
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "No retake_payload was provided. Run capture analysis first."})
                    return
                with WORKFLOW_LOCK:
                    data, filename, content_type = FLIGHT.build_bundle_bytes(retake_payload, package=str(payload.get("package") or "kmz"))
                    stored_retake = self._store_mission_payload(
                        retake_payload,
                        [retake_payload["retake_altitude"].get("acknowledgement")]
                        if isinstance(retake_payload.get("retake_altitude"), dict) and retake_payload["retake_altitude"].get("acknowledgement")
                        else [],
                    )
                self._send(
                    HTTPStatus.OK,
                    data,
                    content_type,
                    headers={
                        "Content-Disposition": f'attachment; filename="{filename}"',
                        "X-DroneStrata-Mission-Id": str(stored_retake.get("payload_id") or ""),
                    },
                )
                return
            if parsed.path in {"/api/acquisition/optimize", "/api/acquisition/simulate"}:
                request = _acquisition_request_from_profile(payload, FLIGHT.load_profile())
                if "hardware_snapshot" not in request:
                    request["hardware_snapshot"] = environment_summary().get("hardware") or {"status": "unavailable"}
                if "component_readiness" not in request:
                    dependency_report = dependency_status()
                    selected_components = {
                        str(item.get("name")): {
                            "status": item.get("status"),
                            "version": item.get("version"),
                            "capability_probe": item.get("capability_probe"),
                            "learned_recovery_probe": item.get("learned_recovery_probe"),
                        }
                        for item in dependency_report.get("checks") or []
                        if isinstance(item, Mapping) and item.get("name") in {"colmap", "mm3d", "odm", "gdal", "pdal"}
                    }
                    request["component_readiness"] = {
                        "recommended_engine": (dependency_report.get("engine_readiness") or {}).get("recommended_engine"),
                        "components": selected_components,
                    }
                if parsed.path == "/api/acquisition/simulate":
                    result = simulate_acquisition_ablation(request)
                else:
                    result = optimize_acquisition(request)
                self._json(HTTPStatus.OK if result.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY, result)
                return
            if parsed.path == "/api/acquisition/adaptive":
                result = plan_adaptive_acquisition(payload)
                self._json(
                    HTTPStatus.OK if result.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY,
                    result,
                )
                return
            if parsed.path == "/api/acquisition/validate":
                manifest = payload.get("manifest", payload)
                if not isinstance(manifest, Mapping):
                    raise ValueError("An acquisition manifest object is required.")
                result = validate_acquisition_manifest(manifest)
                self._json(HTTPStatus.OK if result.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY, result)
                return
            if parsed.path in {"/api/map/command-plan", "/api/micmac/plan"}:
                photos_dir = str(payload.get("photos_dir") or payload.get("images_dir") or "")
                inspection = inspect_photo_set(photos_dir)
                config = config_from_payload(payload.get("config", payload), inspection)
                images = list_images(photos_dir)
                reference_preflight = _map_georeference_preflight(config, inspection)
                self._json(
                    HTTPStatus.OK,
                    {
                        "inspection": inspection.to_json(),
                        "config": config.to_json(),
                        "plan": build_map_command_plan(images, config),
                        "preflight": _map_storage_preflight(
                            config.output_root,
                            inspection.total_size_bytes,
                            config.engine,
                        ),
                        "georeference_preflight": reference_preflight,
                    },
                )
                return
            if parsed.path in {"/api/map/start", "/api/micmac/run"}:
                with WORKFLOW_LOCK:
                    self._map_start(payload)
                return
            if parsed.path in {"/api/map/stop", "/api/micmac/stop"}:
                self._json(HTTPStatus.OK, MAPS.stop())
                return
            if parsed.path == "/api/map/baseline":
                with WORKFLOW_LOCK:
                    self._map_baseline(payload)
                return
            if parsed.path == "/api/map/accept-override":
                with WORKFLOW_LOCK:
                    self._map_accept_override(payload)
                return
            if parsed.path == "/api/map/resume":
                with WORKFLOW_LOCK:
                    self._map_resume(payload)
                return
            if parsed.path == "/api/assistant/diagnose":
                from .local_ai import diagnose_run

                # A managed model exists only for this request.  Sharing the
                # workflow lock prevents a map from starting after the idle
                # check but before the model has been unloaded.
                with WORKFLOW_LOCK:
                    run_id = str(payload.get("run_id") or PROJECTS.snapshot().get("active_run_id") or "")
                    run = PROJECTS.run(run_id)
                    if not run:
                        raise ValueError("Run was not found.")
                    run_dir = Path(str(run.get("run_dir") or "")).resolve(strict=False)
                    result = diagnose_run(
                        run,
                        map_running=bool(MAPS.snapshot().get("running")),
                        use_model=payload.get("use_model") is not False,
                    )
                    PROJECTS.register_artifacts(
                        run_id,
                        run_dir,
                        [run_dir / "QA" / "assistant_diagnosis.json", run_dir / "QA" / "assistant_audit.jsonl"],
                    )
                self._json(HTTPStatus.OK, result)
                return
            if parsed.path in {"/api/package/export", "/api/report/export"}:
                with WORKFLOW_LOCK:
                    self._package_export(payload)
                return
            plugin_route = plugin_seam.REGISTRY.routes_post.get(parsed.path)
            if plugin_route is not None:
                plugin_route(self, parsed, payload)
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as exc:
            if self._response_started:
                # Headers already went out (e.g. client disconnected mid-download);
                # a second response would corrupt the stream.
                self.log_message("request failed after response started: %s", exc)
                return
            client_errors = (ValueError, KeyError, TypeError, json.JSONDecodeError)
            if isinstance(exc, (OperatorDecisionRequired, OperatorOverrideRequired)):
                self._json(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    {
                        "error": str(exc),
                        "error_code": exc.code,
                        "overrideable": True,
                        "evidence": exc.evidence,
                    },
                )
                return
            if isinstance(exc, WorkflowConflict):
                status = HTTPStatus.CONFLICT
            else:
                status = HTTPStatus.BAD_REQUEST if isinstance(exc, client_errors) else HTTPStatus.INTERNAL_SERVER_ERROR
            self._json(status, {"error": str(exc)})

    def _file_upload(self) -> None:
        content_type = self.headers.get("Content-Type", "")
        if not content_type.startswith("multipart/form-data"):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Expected multipart/form-data upload."})
            return
        length = int(self.headers.get("Content-Length", "0"))
        max_gib = float(os.environ.get("DRONESTRATA_UPLOAD_MAX_GIB", "64"))
        maximum = max(1, int(max_gib * 1024**3))
        if length <= 0:
            self._json(HTTPStatus.LENGTH_REQUIRED, {"error": "A finite Content-Length is required for survey uploads."})
            return
        if length > maximum:
            self._json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"This upload exceeds the configured {max_gib:g} GiB browser-upload limit. Choose the mounted folder directly or raise DRONESTRATA_UPLOAD_MAX_GIB."},
            )
            return
        free = shutil.disk_usage(FILES.upload_root).free
        required = length * 2 + 512 * 1024**2
        if free < required:
            self._json(
                HTTPStatus.INSUFFICIENT_STORAGE,
                {"error": "There is not enough free disk space to spool and commit this upload.", "required_bytes": required, "free_bytes": free},
            )
            return
        spool_root = FILES.upload_root / ".spool" / uuid.uuid4().hex
        spool_root.mkdir(parents=True, exist_ok=False)
        try:
            spool_root.chmod(0o700)
        except OSError:
            pass
        try:
            fields, items = parse_multipart_upload(
                self.rfile,
                content_type,
                length,
                spool_dir=spool_root,
                max_file_bytes=max(1, int(float(os.environ.get("DRONESTRATA_UPLOAD_MAX_FILE_GIB", "4")) * 1024**3)),
            )
            role = fields.get("role", "files")
            result = FILES.save_uploaded_files(role, items)
        finally:
            shutil.rmtree(spool_root, ignore_errors=True)
        self._json(HTTPStatus.OK, result)

    def _event_stream(self) -> None:
        self._response_started = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        last_payload = ""
        last_project_identity = ""
        last_running: bool | None = None
        try:
            for tick in range(30):
                if SHUTTING_DOWN.is_set():
                    break
                status = MAPS.snapshot()
                _persist_map_snapshot(status)
                running = bool(status.get("running"))
                project = _client_project_snapshot()
                project_identity = _project_event_identity(project)
                event = {
                    "project": project if project_identity != last_project_identity else None,
                    "map": _with_artifact_capabilities(status),
                    "dependencies": _dependency_status_payload() if tick == 0 or (last_running is True and not running) else None,
                }
                encoded = json.dumps(event, separators=(",", ":"), sort_keys=True)
                if encoded != last_payload:
                    self.wfile.write(f"event: snapshot\ndata: {encoded}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    last_payload = encoded
                elif tick % 10 == 9:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                last_project_identity = project_identity
                last_running = running
                time.sleep(1)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return
        finally:
            self.close_connection = True

    def _project_update(self, payload: dict) -> None:
        action = str(payload.get("action") or "status")
        if action == "new":
            with WORKFLOW_LOCK:
                self._require_idle_map("create a new project")
                project = PROJECTS.new_project(str(payload.get("name") or ""))
                _reset_idle_map_manager()
            self._json(HTTPStatus.CREATED, {"ok": True, "project": _client_project_snapshot(project)})
            return
        if action == "open":
            with WORKFLOW_LOCK:
                self._require_idle_map("open another project")
                project = PROJECTS.open_project(str(payload.get("project_id") or ""))
                _reset_idle_map_manager()
            self._json(HTTPStatus.OK, {"ok": True, "project": _client_project_snapshot(project)})
            return
        if action == "select_dataset":
            with WORKFLOW_LOCK:
                self._require_idle_map("select another photo dataset")
                photos_dir = str(payload.get("photos_dir") or payload.get("path") or "")
                inspection = inspect_photo_set(photos_dir)
                suggestion = suggest_map_build(inspection)
                dataset = PROJECTS.set_dataset(
                    photos_dir,
                    inspection=inspection.to_json(),
                    suggestion=suggestion.to_json(),
                    strong=bool(payload.get("strong_fingerprint", False)),
                )
                _reset_idle_map_manager()
            self._json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "project": _client_project_snapshot(),
                    "dataset": dataset,
                    "inspection": inspection.to_json(),
                    "suggestion": suggestion.to_json(),
                    "preflight": _map_storage_preflight(suggestion.output_root, inspection.total_size_bytes, suggestion.engine),
                    "georeference_preflight": _map_georeference_preflight(suggestion, inspection),
                },
            )
            return
        if action == "configure":
            with WORKFLOW_LOCK:
                self._require_idle_map("change build settings")
                configuration = PROJECTS.set_configuration(
                    suggested=payload.get("suggested") if isinstance(payload.get("suggested"), dict) else None,
                    overrides=payload.get("overrides") if isinstance(payload.get("overrides"), dict) else None,
                    acknowledgements=payload.get("acknowledgements") if isinstance(payload.get("acknowledgements"), list) else [],
                )
            self._json(HTTPStatus.OK, {"ok": True, "configuration": configuration, "project": _client_project_snapshot()})
            return
        self._json(HTTPStatus.OK, {"ok": True, "project": _client_project_snapshot()})

    @staticmethod
    def _require_idle_map(action: str) -> None:
        status = MAPS.snapshot()
        if status.get("running"):
            raise WorkflowConflict(
                f"Stop the active map build before you {action}. Its run identity and evidence must remain attached until the engine exits."
            )

    @staticmethod
    def _require_idle_dependency_install(action: str) -> None:
        status = dependency_install_status()
        with DEPENDENCY_THREAD_LOCK:
            thread_running = bool(DEPENDENCY_THREAD and DEPENDENCY_THREAD.is_alive())
        if status.get("running") or thread_running:
            raise WorkflowConflict(
                f"Wait for the active dependency install to finish before you {action}. Its verified local environment is being updated."
            )

    def _start_dependency_install(self, name: str) -> None:
        global DEPENDENCY_THREAD
        self._require_idle_map("install a dependency")
        self._require_idle_dependency_install("start another dependency install")
        checks = dependency_status().get("checks") or []
        selected = next((item for item in checks if isinstance(item, dict) and item.get("name") == name), None)
        if not selected:
            raise ValueError("Choose a dependency reported by the local system check.")
        install = selected.get("install") if isinstance(selected, dict) else None
        if not isinstance(install, dict) or install.get("requires_approval") is not True:
            raise ValueError(f"{selected.get('label') or name} has no approved managed install action in its current state.")

        published = threading.Event()
        first_status: dict[str, Any] = {}

        def progress(status: dict[str, Any]) -> None:
            if not first_status:
                first_status.update(status)
                published.set()

        def worker() -> None:
            install_dependency(name, log=LOG, progress=progress)

        previous_id = dependency_install_status().get("job_id")
        with DEPENDENCY_THREAD_LOCK:
            DEPENDENCY_THREAD = threading.Thread(
                target=worker,
                name=f"dronestrata-install-{name}",
                daemon=True,
            )
            DEPENDENCY_THREAD.start()
        # Let the worker publish its durable job identity without ever waiting on
        # the installation itself. A slow scheduler simply yields a queued shell.
        published.wait(timeout=2.0)
        status: dict[str, Any] = first_status or dependency_install_status()
        if not status.get("running") or status.get("dependency") != name:
            status = {
                "schema": "dronestrata.dependency-install.v1",
                "job_id": f"dependency-pending-{uuid.uuid4().hex}",
                "state": "queued",
                "running": True,
                "dependency": name,
                "phase": "queued",
                "progress_pct": 0,
                "message": f"{selected.get('label') or name} install is queued in the local worker.",
            }
        elif previous_id and status.get("job_id") == previous_id:
            raise RuntimeError("The dependency worker started without publishing a new durable job identity.")
        self._json(HTTPStatus.ACCEPTED, {"ok": True, "job": _dependency_job_payload(status)})

    def _map_start(self, payload: dict) -> None:
        self._require_idle_map("start another map build")
        self._require_idle_dependency_install("start a map build")
        photos_dir = str(payload.get("photos_dir") or payload.get("images_dir") or "")
        inspection = inspect_photo_set(photos_dir)
        if inspection.preflight_blockers:
            self._json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"ok": False, "error": inspection.preflight_blockers[0]["message"], "preflight_blockers": inspection.preflight_blockers},
            )
            return
        config_payload = dict(payload.get("config", payload))
        if payload.get("output_root") and "output_root" not in config_payload:
            config_payload["output_root"] = payload["output_root"]
        if "acquisition_manifest" not in config_payload:
            acquisition_manifest = (
                payload.get("acquisition_manifest")
                if "acquisition_manifest" in payload else None
            )
            if acquisition_manifest is None:
                mission_reference = PROJECTS.snapshot().get("mission") or {}
                if mission_reference.get("payload_id") and hasattr(FLIGHT, "get_planner_payload"):
                    try:
                        stored_mission = FLIGHT.get_planner_payload(
                            mission_reference["payload_id"],
                            sha256=mission_reference.get("sha256"),
                        )
                        stored_payload = stored_mission.get("payload") if stored_mission.get("ok") else None
                        if isinstance(stored_payload, Mapping):
                            acquisition_manifest = stored_payload.get("acquisition_manifest")
                    except (OSError, ValueError):
                        acquisition_manifest = None
            if acquisition_manifest is not None:
                config_payload["acquisition_manifest"] = (
                    dict(acquisition_manifest)
                    if isinstance(acquisition_manifest, Mapping)
                    else acquisition_manifest
                )
        config = config_from_payload(config_payload, inspection)
        reference_preflight = _map_georeference_preflight(config, inspection)
        if not reference_preflight["ok"]:
            self._json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {
                    "ok": False,
                    "error_code": "georeference_preflight",
                    "error": reference_preflight["message"],
                    "georeference_preflight": reference_preflight,
                },
            )
            return
        acknowledgements = payload.get("acknowledgements") or config_payload.get("acknowledgements") or []
        acknowledgements = acknowledgements if isinstance(acknowledgements, list) else []
        if not _segment_decision_accepted(inspection.to_json(), acknowledgements):
            self._json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {
                    "ok": False,
                    "error_code": "separate_surveys_review",
                    "error": "Separate surveys were detected. Choose one survey or explicitly confirm that every segment belongs in one reconstruction.",
                    "overrideable": True,
                    "inspection": inspection.to_json(),
                    "segment_assessment": inspection.segment_assessment,
                },
            )
            return
        storage = _map_storage_preflight(config.output_root, inspection.total_size_bytes, config.engine)
        if not storage["ok"] and not _storage_risk_accepted(acknowledgements, storage):
            self._json(
                HTTPStatus.INSUFFICIENT_STORAGE,
                {
                    "ok": False,
                    "error_code": "low_disk_space",
                    "error": "The selected output disk is below the conservative working-space estimate.",
                    "preflight": storage,
                    "overrideable": True,
                },
            )
            return
        suggestion = suggest_map_build(inspection)
        dataset = PROJECTS.set_dataset(
            photos_dir,
            inspection=inspection.to_json(),
            suggestion=suggestion.to_json(),
            strong=bool(payload.get("strong_fingerprint", True)),
        )
        PROJECTS.set_configuration(
            suggested=suggestion.to_json(),
            overrides=config_payload,
            acknowledgements=acknowledgements,
        )
        result = MAPS.start(photos_dir, config, defer_start=True)
        status = result.get("status") if isinstance(result, dict) else None
        if result.get("ok") and isinstance(status, dict) and status.get("job_id"):
            try:
                PROJECTS.begin_run(
                    str(status["job_id"]),
                    engine=str(status.get("engine") or config.engine),
                    photos_dir=photos_dir,
                    output_root=config.output_root,
                    configuration=config.to_json(),
                    dataset=dataset,
                )
            except Exception:
                MAPS.stop()
                raise
            launched = MAPS.launch()
            if not launched.get("ok"):
                PROJECTS.update_run(
                    str(status["job_id"]),
                    running=False,
                    status="failed",
                    message=str(launched.get("error") or "The local map worker could not start."),
                )
                result = launched
            else:
                result["status"] = launched.get("status") or status
        self._json(HTTPStatus.ACCEPTED if result.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY, result)

    @staticmethod
    def _operator_acknowledgements(payload: dict) -> Any:
        value = payload.get("acknowledgements")
        if value is None:
            value = payload.get("user_acknowledgements")
        return value if isinstance(value, (dict, list)) else []

    def _store_mission_payload(self, payload: dict, acknowledgements: Any = None) -> dict[str, Any]:
        if not hasattr(FLIGHT, "store_planner_payload"):
            validation = FLIGHT.validate_wpml_bundle(payload)
            if not validation.get("ok"):
                raise ValueError("Mission validation failed; it cannot become the active project mission.")
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            result = {
                "ok": True,
                "payload_id": f"payload-{digest[:16]}",
                "sha256": digest,
                "validation_ok": bool(validation.get("ok")),
                "validation": validation,
                "payload": payload,
            }
        else:
            result = FLIGHT.store_planner_payload(payload, operator_acknowledgements=acknowledgements or [])
        if not result.get("ok"):
            raise ValueError(str(result.get("error") or "Mission validation failed."))
        reference = {
            "payload_id": result.get("payload_id"),
            "sha256": result.get("sha256"),
            "validation_ok": bool(result.get("validation_ok", (result.get("validation") or {}).get("ok"))),
            "validation": result.get("validation"),
            "mission_summary": result.get("mission_summary"),
        }
        PROJECTS.set_mission_reference(reference)
        return result

    def _project_mission(self, payload: dict) -> None:
        action = str(payload.get("action") or "store")
        if action == "delete":
            reference = PROJECTS.snapshot().get("mission") or {}
            payload_id = str(payload.get("payload_id") or reference.get("payload_id") or "")
            if not payload_id or not hasattr(FLIGHT, "delete_planner_payload"):
                raise ValueError("A stored planner payload_id is required.")
            result = FLIGHT.delete_planner_payload(payload_id)
            if reference.get("payload_id") == payload_id:
                PROJECTS.clear_mission_reference()
            self._json(HTTPStatus.OK, {"ok": True, "deleted": result, "project": _client_project_snapshot()})
            return
        if action == "select":
            payload_id = str(payload.get("payload_id") or "")
            sha256 = str(payload.get("sha256") or "") or None
            if not payload_id or not hasattr(FLIGHT, "get_planner_payload"):
                raise ValueError("A stored planner payload_id is required.")
            try:
                stored = FLIGHT.get_planner_payload(payload_id, sha256=sha256)
            except (OSError, ValueError) as exc:
                raise ValueError(str(exc)) from exc
            if not stored.get("ok"):
                raise ValueError(str(stored.get("error") or "Stored mission was not found."))
            PROJECTS.set_mission_reference(
                {
                    "payload_id": stored.get("payload_id"),
                    "sha256": stored.get("sha256"),
                    "validation_ok": bool((stored.get("validation") or {}).get("ok")),
                    "validation": stored.get("validation"),
                    "mission_summary": stored.get("mission_summary"),
                }
            )
            self._json(HTTPStatus.OK, {"ok": True, "mission": PROJECTS.snapshot().get("mission"), "stored": stored})
            return
        mission_payload = payload.get("payload") or payload.get("mission_payload")
        if not isinstance(mission_payload, dict):
            mission_payload = {"mission": payload.get("mission")} if isinstance(payload.get("mission"), dict) else payload
        acknowledgements = self._operator_acknowledgements(payload)
        stored = self._store_mission_payload(mission_payload, acknowledgements)
        self._json(HTTPStatus.CREATED, {"ok": True, "mission": PROJECTS.snapshot().get("mission"), "stored": stored})

    def _resolved_mission_payload(self, request: dict, *, require_acknowledged_demo: bool = False) -> dict:
        payload_id = str(request.get("payload_id") or request.get("mission_payload_id") or "")
        expected_hash = str(request.get("mission_sha256") or "") or None
        stored: dict[str, Any] | None = None
        if payload_id and hasattr(FLIGHT, "get_planner_payload"):
            try:
                stored = FLIGHT.get_planner_payload(payload_id, sha256=expected_hash)
            except (OSError, ValueError) as exc:
                raise ValueError(str(exc)) from exc
            if not stored.get("ok"):
                raise ValueError(str(stored.get("error") or "Stored mission identity did not match."))
        elif isinstance(request.get("mission"), dict):
            acknowledgements = self._operator_acknowledgements(request)
            concrete_payload = {
                "mission": request["mission"],
                "user_acknowledgements": acknowledgements,
            }
            if "acquisition_manifest" in request:
                concrete_payload["acquisition_manifest"] = request["acquisition_manifest"]
            if isinstance(request.get("obstacle_avoidance"), Mapping):
                concrete_payload["obstacle_avoidance"] = dict(request["obstacle_avoidance"])
            stored = self._store_mission_payload(
                concrete_payload,
                acknowledgements,
            )
        elif isinstance(request.get("mission_set"), dict) and isinstance(request.get("mission_segments"), list):
            acknowledgements = self._operator_acknowledgements(request)
            stored = self._store_mission_payload(
                {
                    "mission_set": request["mission_set"],
                    "mission_segments": request["mission_segments"],
                    "user_acknowledgements": acknowledgements,
                    "obstacle_avoidance": request.get("obstacle_avoidance") or {},
                    **(
                        {"acquisition_manifest": request["acquisition_manifest"]}
                        if "acquisition_manifest" in request else {}
                    ),
                },
                acknowledgements,
            )
        else:
            reference = PROJECTS.snapshot().get("mission") or {}
            if reference.get("payload_id") and hasattr(FLIGHT, "get_planner_payload"):
                try:
                    stored = FLIGHT.get_planner_payload(reference["payload_id"], sha256=reference.get("sha256"))
                except (OSError, ValueError) as exc:
                    raise ValueError(str(exc)) from exc
        if not stored or not stored.get("ok") or not isinstance(stored.get("payload"), dict):
            raise ValueError("Choose or export the exact planner mission before loading DJI Fly.")
        mission_payload = dict(stored["payload"])
        if isinstance(mission_payload.get("mission_segments"), list):
            sources = [
                str(segment.get("source") or "").lower()
                for segment in mission_payload["mission_segments"]
                if isinstance(segment, dict)
            ]
        else:
            sources = [str((mission_payload.get("mission") or mission_payload).get("source") or "").lower()]
        if require_acknowledged_demo and any("demo" in source for source in sources):
            acknowledgement_value = self._operator_acknowledgements(request)
            acknowledgements = list(acknowledgement_value.values()) if isinstance(acknowledgement_value, dict) else acknowledgement_value
            mission_sha256 = str(stored.get("sha256") or expected_hash or "")
            allowed = any(
                isinstance(item, dict)
                and item.get("code") == "allow_demo_mission"
                and item.get("confirmed") is True
                and item.get("mission_sha256") == mission_sha256
                and item.get("acknowledgement") == "LOAD DEMO COORDINATES"
                and len(str(item.get("reason") or "").strip()) >= 8
                for item in acknowledgements
            )
            if not allowed:
                raise OperatorDecisionRequired(
                    "demo_coordinates_review",
                    "This mission is marked as demo data and may contain fixed example coordinates. Confirm the exact mission identity before loading it into DJI Fly.",
                    mission_sha256=mission_sha256,
                    required_phrase="LOAD DEMO COORDINATES",
                )
        return mission_payload

    def _map_accept_override(self, payload: dict) -> None:
        run_id = str(payload.get("run_id") or PROJECTS.snapshot().get("active_run_id") or "")
        code = str(payload.get("code") or "")
        acknowledgement = str(payload.get("acknowledgement") or "").strip()
        reason = str(payload.get("reason") or "Operator chose to publish an overrideable rejected candidate.").strip()
        if not run_id or not code or len(acknowledgement) < 8:
            raise ValueError("run_id, rejection code, and an explicit acknowledgement are required.")
        run = PROJECTS.run(run_id)
        if not run:
            raise ValueError("Run was not found.")
        if run.get("running"):
            raise WorkflowConflict("Wait for the selected run to finish before overriding its QA result.")
        overrideable = run.get("overrideable_failures") or []
        allowed_codes = {str(item.get("code") if isinstance(item, dict) else item) for item in overrideable}
        if code not in allowed_codes:
            raise ValueError("That failure is structural or was not marked overrideable; corrupt or missing products cannot be published.")
        product = run.get("product")
        if not isinstance(product, dict):
            raise ValueError("The rejected run has no product contract to override.")
        from .product_contract import (
            commit_product_directory,
            override_qa_failures,
            validate_product_contract,
            verify_product_artifacts,
            write_product_contract,
        )

        identity_issues = verify_product_artifacts(product)
        if identity_issues:
            raise ValueError(
                "The retained candidate changed after validation and cannot be promoted: "
                + "; ".join(str(item.get("message")) for item in identity_issues)
            )

        overridden = override_qa_failures(product, code, reason=acknowledgement, actor="local_operator")
        issues = validate_product_contract(overridden)
        if issues:
            raise ValueError("The overridden product contract is invalid: " + "; ".join(str(item.get("message")) for item in issues))
        run_root = Path(str(run.get("run_dir") or "")).expanduser().resolve(strict=False)
        if not run.get("run_dir") or not run_root.is_dir():
            raise ValueError("The rejected run directory is unavailable; its candidate cannot be promoted.")
        contract_path = run_root / "QA" / "product_contract.json"
        published = overridden.get("state") == "accepted"
        if published:
            product_dir = run_root / "products"
            if product_dir.exists():
                raise ValueError("This run already has a published product directory.")
            staging = run_root / f".products-override-{uuid.uuid4().hex[:8]}"
            staging.mkdir(parents=True)
            originals: list[Path] = []
            quarantine_root: Path | None = None
            try:
                for kind, filename in (("ortho", "Orthomosaic.tif"), ("dsm", "DSM.tif")):
                    artifact = (overridden.get("artifacts") or {}).get(kind) or {}
                    source = Path(str(artifact.get("path") or "")).expanduser().resolve(strict=False)
                    if not source.is_file() or run_root not in source.parents or "quarantine" not in {part.lower() for part in source.parts}:
                        raise ValueError(f"The quarantined {kind} candidate is missing; structural product failures cannot be overridden.")
                    destination = staging / filename
                    try:
                        os.link(source, destination)
                    except OSError:
                        shutil.copy2(source, destination)
                    originals.append(source)
                    quarantine_root = source.parent if quarantine_root is None else quarantine_root
                    if source.parent != quarantine_root:
                        raise ValueError("The quarantined raster pair comes from different candidate attempts.")
                    artifact["path"] = str(product_dir / filename)
                publication_bundle = quarantine_root / "PublicationBundle" if quarantine_root else None
                if publication_bundle is not None and publication_bundle.is_dir():
                    for name in ("DenseCloud.laz", "DenseCloud.validation.json"):
                        source = quarantine_root / name
                        if source.is_file():
                            try:
                                os.link(source, staging / name)
                            except OSError:
                                shutil.copy2(source, staging / name)
                    sparse_model = quarantine_root / "SparseModel"
                    if sparse_model.is_dir():
                        shutil.copytree(sparse_model, staging / "SparseModel", copy_function=shutil.copy2)
                    for source in sorted(publication_bundle.rglob("*")):
                        if not source.is_file():
                            continue
                        relative = source.relative_to(publication_bundle)
                        destination = staging / relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            os.link(source, destination)
                        except OSError:
                            shutil.copy2(source, destination)
                    required = [staging / name for name in ("Confidence.tif", "Preview.png", "QualityReport.json")]
                    if not all(path.is_file() for path in required):
                        raise ValueError("The quarantined candidate has an incomplete preview, confidence, or QA bundle.")
                    try:
                        quality_report = json.loads((staging / "QualityReport.json").read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        raise ValueError(f"The quarantined quality report is unreadable: {exc}") from exc
                    from .colmap_engine import _build_publication_bundle

                    overridden["bundle"] = _build_publication_bundle(
                        staging,
                        product_dir,
                        overridden,
                        metric_definition_version=(
                            str(quality_report.get("metric_definition_version"))
                            if quality_report.get("metric_definition_version") is not None
                            else None
                        ),
                        stop_event=None,
                    )
                # Validate the final JSON shape before making the product visible.
                issues = validate_product_contract(overridden)
                if issues:
                    raise ValueError("The promoted product contract is invalid.")
                commit_product_directory(staging, product_dir, overridden, contract_path)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        else:
            write_product_contract(overridden, contract_path)
        active_failures = [item for item in (overridden.get("qa") or {}).get("failures") or [] if not item.get("overridden")]
        active_overrideable = [item for item in active_failures if item.get("overrideable")]
        product_status = "accepted_with_override" if published else str(overridden.get("state") or "rejected")
        status = "complete_with_override" if published else product_status
        try:
            updated = PROJECTS.update_run(
                run_id,
                product=overridden,
                product_status=product_status,
                status=status,
                running=False,
                qa=overridden.get("qa"),
                qa_failures=active_failures,
                overrideable_failures=active_overrideable,
                failure=None if published else run.get("failure"),
            )
            record = PROJECTS.record_override(run_id, code=code, reason=reason, acknowledgement=acknowledgement)
        except Exception:
            if published:
                shutil.rmtree(run_root / "products", ignore_errors=True)
            write_product_contract(product, contract_path)
            PROJECTS.update_run(
                run_id,
                product=product,
                product_status=run.get("product_status"),
                status=run.get("status"),
                running=False,
                qa=run.get("qa"),
                qa_failures=run.get("qa_failures") or [],
                overrideable_failures=run.get("overrideable_failures") or [],
                failure=run.get("failure"),
            )
            raise
        if published:
            for original in originals:
                original.unlink(missing_ok=True)
        if run_root.is_dir():
            paths = [contract_path]
            paths.extend(str(item.get("path")) for item in (overridden.get("artifacts") or {}).values() if isinstance(item, dict) and item.get("path"))
            PROJECTS.register_artifacts(run_id, run_root, paths)
        manager_result = MAPS.apply_product_override(run_id, overridden) if hasattr(MAPS, "apply_product_override") else {"ok": True}
        self._json(
            HTTPStatus.OK,
            {"ok": True, "published": published, "remaining_failures": active_failures, "override": record, "run": updated, "manager": manager_result},
        )

    def _map_resume(self, payload: dict) -> None:
        self._require_idle_map("retry another map build")
        self._require_idle_dependency_install("retry a map build")
        run_id = str(payload.get("run_id") or PROJECTS.snapshot().get("active_run_id") or "")
        previous = PROJECTS.run(run_id)
        if not previous:
            raise ValueError("Run was not found.")
        previous_failure = previous.get("failure")
        if isinstance(previous_failure, dict) and previous_failure.get("retryable") is False:
            raise ValueError(
                "This run is marked non-retryable. Review its preserved evidence or start a new build from the photo set."
            )
        requested_mode = str(payload.get("mode") or "retry_new_run").strip().lower()
        if requested_mode not in {"retry_new_run", "resume_post_dense"}:
            raise ValueError("Unknown build restart mode.")
        config_payload = dict(previous.get("configuration") or {})
        config_payload.update(payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {})
        config_payload["resume_from_existing"] = requested_mode == "resume_post_dense"
        photos_dir = str(previous.get("photos_dir") or "")
        metadata_check = PROJECTS.compare_dataset_metadata(
            photos_dir,
            expected_fingerprint=str(previous.get("dataset_fingerprint") or ""),
        )
        if metadata_check.get("matches") is False:
            raise ValueError(
                "The photo folder's filenames or sizes changed after the selected run. "
                "Inspect it as a new dataset before building again."
            )
        inspection = inspect_photo_set(photos_dir)
        if requested_mode != "resume_post_dense" and inspection.preflight_blockers:
            raise ValueError(str(inspection.preflight_blockers[0].get("message") or "The photo set is not buildable."))
        config = config_from_payload(config_payload, inspection)
        reference_preflight = _map_georeference_preflight(config, inspection)
        if requested_mode != "resume_post_dense" and not reference_preflight["ok"]:
            self._json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {
                    "ok": False,
                    "error_code": "georeference_preflight",
                    "error": reference_preflight["message"],
                    "georeference_preflight": reference_preflight,
                },
            )
            return
        resume_run_dir: str | None = None
        resume_resolution: dict[str, Any] | None = None
        checkpoint_validation: dict[str, Any] | None = None
        recovery_attempt_signature: str | None = None
        repeated_recovery: dict[str, Any] | None = None
        if requested_mode == "resume_post_dense":
            if str(previous.get("engine") or "").lower() != "colmap":
                raise ValueError("Saved-surface resume is available only for COLMAP runs. Choose Rebuild from photos.")
            resume_resolution = _colmap_resume_resolution(previous)
            recovery_source = resume_resolution["source_run"]
            previous_run_dir = str(recovery_source.get("run_dir") or "")
            if not previous_run_dir:
                raise ValueError("This run has no saved surface directory. Choose Rebuild from photos.")
            from . import colmap_engine

            support = resume_resolution["restart_support"]
            if not support.get("supported") or support.get("mode") != "resume_post_dense":
                raise ValueError(
                    "This run has no verified post-dense checkpoint. Choose Rebuild from photos; historical loose files are never reused."
                )
            use_graph_bounds = (
                str(config.tiepoint_profile or "standard").lower() == "forest_low_texture"
                or bool(config.colmap_graph_bounds_explicit)
            )
            upstream_config = colmap_engine.post_dense_checkpoint_config(
                dense_quality=str(config.dense_quality or "balanced"),
                require_utm=bool(config.require_utm),
                matching_strategy=str(config.colmap_matching_strategy or "auto"),
                tiepoint_profile=str(config.tiepoint_profile or "standard"),
                recovery_matching=str(config.recovery_matching or "boosted"),
                sequential_overlap=config.seq_m if use_graph_bounds else None,
                spatial_max_distance_m=config.gps_radius_m if use_graph_bounds else None,
                spatial_max_num_neighbors=config.gps_max_degree if use_graph_bounds else None,
                min_registration_ratio=config.min_registration_ratio,
                min_aoi_extent_ratio=config.min_aoi_extent_ratio,
                ortho_resolution_m=resolve_colmap_ortho_resolution_m(config, inspection),
            )
            try:
                checkpoint_identity = colmap_engine.post_dense_checkpoint_identity(previous_run_dir)
                checkpoint_validation = colmap_engine.validate_post_dense_checkpoint(
                    previous_run_dir,
                    expected_dataset_digest=str(checkpoint_identity["dataset_digest"]),
                    expected_upstream_config=upstream_config,
                    verify_files=False,
                )
            except colmap_engine.CheckpointValidationError as exc:
                raise ValueError(f"Saved surface cannot be resumed: {exc}") from exc
            resume_run_dir = previous_run_dir
            from .recovery_orchestrator import find_terminal_repeat, recovery_attempt_signature as make_signature

            checkpoint_document = (checkpoint_validation or {}).get("document") or {}
            recovery_parameters = {
                "ortho_resolution_m": float(resolve_colmap_ortho_resolution_m(config, inspection)),
                "dsm_fill_distance_m": (
                    float(config.dsm_fill_distance_m)
                    if config.dsm_fill_distance_m is not None else None
                ),
                "require_utm": bool(config.require_utm),
                "qa_overrides": dict(config.qa_overrides or {}),
            }
            recovery_attempt_signature = make_signature(
                dataset_digest=str(checkpoint_document.get("dataset_digest") or ""),
                source_checkpoint_id=str(checkpoint_document.get("checkpoint_id") or ""),
                action="resume_post_dense_with_conditional_saved_depth_fusion",
                parameters=recovery_parameters,
                dependency_identities={
                    "checkpoint_content_sha256": checkpoint_validation.get("checkpoint_content_sha256"),
                    "upstream_config_sha256": checkpoint_document.get("upstream_config_sha256"),
                    "recovery_implementation_sha256": colmap_engine.post_dense_recovery_implementation_digest(),
                },
            )
            repeated_recovery = find_terminal_repeat(
                (
                    str(item.get("run_dir"))
                    for item in PROJECTS.history()
                    if isinstance(item, dict) and item.get("run_dir")
                ),
                attempt_signature=recovery_attempt_signature,
            )
            if repeated_recovery is not None and not _repeated_recovery_accepted(
                acknowledgements=payload.get("acknowledgements") or [],
                signature=recovery_attempt_signature,
            ):
                self._json(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    {
                        "ok": False,
                        "error_code": "known_recovery_repeat",
                        "error": (
                            "These exact inputs, settings, checkpoint, and recovery implementation already "
                            "produced the same terminal failure. DroneStrata stopped before repeating the cost."
                        ),
                        "overrideable": True,
                        "required_phrase": "REPEAT RECOVERY",
                        "evidence": {
                            "attempt_signature": recovery_attempt_signature,
                            "previous_attempt_id": repeated_recovery.get("attempt_id"),
                            "previous_status": repeated_recovery.get("status"),
                            "previous_outcome": repeated_recovery.get("outcome"),
                            "recommended_action": (
                                "Change a justified recovery input, inspect the preserved evidence, or explicitly "
                                "confirm the unchanged repeat with an operational reason."
                            ),
                        },
                    },
                )
                return
        acknowledgements = payload.get("acknowledgements") if isinstance(payload.get("acknowledgements"), list) else []
        if requested_mode != "resume_post_dense" and not _segment_decision_accepted(
            inspection.to_json(), acknowledgements
        ):
            self._json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {
                    "ok": False,
                    "error_code": "separate_surveys_review",
                    "error": "Separate surveys were detected. Choose one survey or explicitly confirm that every segment belongs in one reconstruction.",
                    "overrideable": True,
                    "inspection": inspection.to_json(),
                    "segment_assessment": inspection.segment_assessment,
                },
            )
            return
        resume_storage_plan: dict[str, Any] | None = None
        if requested_mode == "resume_post_dense":
            from . import colmap_engine

            resume_storage_plan = colmap_engine.estimate_post_dense_resume_storage(
                checkpoint_validation or {},
                ortho_resolution_m=resolve_colmap_ortho_resolution_m(config, inspection),
            )
        storage = _map_storage_preflight(
            config.output_root,
            inspection.total_size_bytes,
            config.engine,
            resume_plan=resume_storage_plan,
        )
        if not storage["ok"] and not _storage_risk_accepted(acknowledgements, storage):
            self._json(
                HTTPStatus.INSUFFICIENT_STORAGE,
                {
                    "ok": False,
                    "error_code": "low_disk_space",
                    "error": "The selected output disk is below the conservative working-space estimate.",
                    "preflight": storage,
                    "overrideable": True,
                },
            )
            return
        suggestion = suggest_map_build(inspection)
        if requested_mode == "resume_post_dense":
            # The worker performs the only strong checkpoint/source comparison,
            # with cancellation and visible progress. Do not rewrite current
            # project dataset/configuration before that trust decision.
            dataset = {"fingerprint": previous.get("dataset_fingerprint")}
        else:
            dataset_evidence = PROJECTS.fingerprint_dataset(photos_dir, strong=True)
            if dataset_evidence.get("fingerprint") != previous.get("dataset_fingerprint"):
                raise ValueError("The photo folder changed after the selected run. Inspect it as a new dataset before building again.")
            dataset = PROJECTS.set_dataset_evidence(
                dataset_evidence,
                inspection=inspection.to_json(),
                suggestion=suggestion.to_json(),
            )
            PROJECTS.set_configuration(
                suggested=suggestion.to_json(),
                overrides=config_payload,
                acknowledgements=acknowledgements,
            )
        if resume_run_dir is not None:
            result = MAPS.start(
                photos_dir,
                config,
                defer_start=True,
                resume_run_dir=resume_run_dir,
            )
        else:
            result = MAPS.start(photos_dir, config, defer_start=True)
        status = result.get("status") or {}
        if result.get("ok") and status.get("job_id"):
            try:
                new_run = PROJECTS.begin_run(
                    str(status["job_id"]), engine=str(status.get("engine") or config.engine), photos_dir=photos_dir,
                    output_root=config.output_root, configuration=config.to_json(), dataset=dataset,
                )
            except Exception:
                MAPS.stop()
                raise
            relationship = (
                {
                    "resumed_from": run_id,
                    "recovery_source_run_id": str(
                        ((resume_resolution or {}).get("source_run") or {}).get("run_id") or run_id
                    ),
                    "resume_lineage_run_ids": list(
                        (resume_resolution or {}).get("lineage_run_ids") or [run_id]
                    ),
                    "resume_checkpoint_id": str(((checkpoint_validation or {}).get("document") or {}).get("checkpoint_id") or ""),
                    "recovery_attempt_signature": recovery_attempt_signature,
                    **(
                        {"repeated_recovery_override": True}
                        if repeated_recovery is not None else {}
                    ),
                    "restart_mode": "resume_post_dense",
                }
                if requested_mode == "resume_post_dense"
                else {"retry_of": run_id, "restart_mode": "retry_new_run"}
            )
            PROJECTS.update_run(str(status["job_id"]), **relationship)
            result["run"] = {**new_run, **relationship}
            launched = MAPS.launch()
            if not launched.get("ok"):
                PROJECTS.update_run(
                    str(status["job_id"]),
                    running=False,
                    status="failed",
                    message=str(launched.get("error") or "The local map worker could not start."),
                )
                result = {**result, **launched}
            else:
                result["status"] = launched.get("status") or status
        result["retry"] = {
            "previous_run_id": run_id,
            "mode": requested_mode,
            "message": (
                "The verified dense surface is being reused in a new run; the source run remains unchanged."
                if requested_mode == "resume_post_dense"
                else "A fresh run was started from the source photos; the previous run and its QA evidence remain unchanged."
            ),
        }
        self._json(HTTPStatus.ACCEPTED if result.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY, result)

    def _map_baseline(self, payload: dict) -> None:
        """Lock/clear/inspect the per-photoset orthomosaic quality baseline.

        Once locked, every rebuild of the same photo folder is auto-gated by
        ortho_regression — a run that regresses quality fails instead of shipping.
        """
        run_id = str(payload.get("run_id") or PROJECTS.snapshot().get("active_run_id") or "")
        run = PROJECTS.run(run_id) if run_id else None
        photos_dir = str(payload.get("photos_dir") or (run or {}).get("photos_dir") or "")
        action = str(payload.get("action") or "status")
        if not photos_dir:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "photos_dir is required."})
            return
        target = baseline_path_for(photos_dir)
        if action == "lock":
            from .product_contract import fingerprint_dataset, validate_product_contract, write_product_contract

            if not run or run.get("product_status") not in {"accepted", "accepted_with_override"}:
                raise ValueError("Only an accepted map product can become the quality baseline.")
            contract = run.get("product")
            if not isinstance(contract, dict) or contract.get("state") != "accepted":
                raise ValueError("The selected run has no accepted product contract.")
            issues = validate_product_contract(contract)
            if issues:
                raise ValueError("The selected product contract is invalid: " + "; ".join(str(item.get("message")) for item in issues))
            from .product_contract import verify_product_artifacts

            identity_issues = verify_product_artifacts(contract)
            if identity_issues:
                raise ValueError(
                    "The selected product changed after validation and cannot become a baseline: "
                    + "; ".join(str(item.get("message")) for item in identity_issues)
                )
            current_fingerprint = fingerprint_dataset(photos_dir)
            if (contract.get("dataset") or {}).get("digest") != current_fingerprint.get("digest"):
                raise ValueError("The photo dataset has changed since this map was built; it cannot be locked as this dataset's baseline.")
            write_product_contract(contract, target)
            LOG.external_write(target, "Locked orthomosaic quality baseline for this photo set.",
                               rollback=f"Delete {target} to stop gating rebuilds of this photo set.")
            self._json(HTTPStatus.OK, {"ok": True, "action": "lock", "baseline": str(target), "run_id": run_id, "dataset_digest": current_fingerprint["digest"]})
            return
        if action == "clear":
            existed = target.exists()
            target.unlink(missing_ok=True)
            self._json(HTTPStatus.OK, {"ok": True, "action": "clear", "removed": existed})
            return
        self._json(HTTPStatus.OK, {"ok": True, "action": "status", "locked": target.is_file(), "baseline": str(target) if target.is_file() else None})

    def _resolve_run_root(self, payload: dict) -> tuple[str, Path] | None:
        run_id = str(payload.get("run_id") or "")
        run = PROJECTS.run(run_id) if run_id else None
        run_dir = Path(str((run or {}).get("run_dir") or ""))
        if not run or not run_dir.is_dir():
            self._json(HTTPStatus.NOT_FOUND, {"error": "Unknown run or missing run directory"})
            return None
        return run_id, run_dir

    def _map_accuracy_review(self, payload: dict) -> None:
        from . import delivery_accuracy as assessment
        resolved = self._resolve_run_root(payload)
        if resolved is None:
            return
        run_id, root = resolved
        run = PROJECTS.run(run_id)
        if run.get("running"):
            raise WorkflowConflict("Complete the map build before assessing its delivery")
        contract = run.get("product") or {}
        if not contract.get("accuracy_plan_id"):
            self._json(HTTPStatus.OK, {"state": "not_tested"})
            return
        if "marks_base64" in payload:
            marks = base64.b64decode(str(payload["marks_base64"]), validate=True)
            report = assessment.review(root, contract, marks)
            PROJECTS.register_artifacts(run_id, root, [root / assessment.REPORT])
        else:
            report = assessment.read_current(root, contract)
        if not report:
            self._json(HTTPStatus.OK, {"state":"insufficient_evidence","reason":contract.get("accuracy_unavailable")})
            return
        self._json(HTTPStatus.OK, assessment.receipt(root, contract, report))

    def _map_compliance_report(self, payload: dict) -> None:
        resolved = self._resolve_run_root(payload)
        if resolved is None:
            return
        run_id, run_dir = resolved
        from .compliance_report import generate_compliance_report

        try:
            report = generate_compliance_report(run_dir)
        except (OSError, ValueError) as exc:
            self._json(HTTPStatus.CONFLICT, {"error": f"Report inputs unavailable: {exc}"})
            return
        digest = report.with_suffix(report.suffix + ".sha256")
        PROJECTS.register_artifacts(run_id, run_dir, [report, digest])
        run = PROJECTS.run(run_id) or {}
        record = next(
            (item for item in run.get("artifacts") or []
             if isinstance(item, dict) and str(item.get("name")) == report.name),
            None,
        )
        self._json(HTTPStatus.OK, {
            "report": {
                "name": report.name,
                "artifact_id": (record or {}).get("artifact_id"),
                "url": f"/api/map/artifact?id={record['artifact_id']}" if record and record.get("artifact_id") else None,
                "sha256": digest.read_text(encoding="utf-8").strip() if digest.is_file() else None,
            },
        })

    def _evidence_disposition(self, payload: dict) -> None:
        resolved = self._resolve_run_root(payload)
        if resolved is None:
            return
        run_id, run_dir = resolved
        disposition = str(payload.get("disposition") or "")
        if disposition not in {"agree", "dispute"}:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "disposition must be agree or dispute"})
            return
        record = {
            "schema": "dronestrata.evidence-disposition/v1",
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_id": run_id,
            "classification": str(payload.get("classification") or "")[:64],
            "disposition": disposition,
            "note": str(payload.get("note") or "")[:2000],
            "actor": "operator",
        }
        destination = run_dir / "QA" / "evidence_dispositions.jsonl"
        destination.parent.mkdir(exist_ok=True)
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._json(HTTPStatus.OK, {"recorded": record})

    def _journey_event(self, payload: dict) -> None:
        global JOURNEY
        with JOURNEY_LOCK:
            JOURNEY = transition(JOURNEY, str(payload.get("event", "")))
            journey = JOURNEY
        self._json(HTTPStatus.OK, {"journey": journey.to_json(), "readiness": readiness_cards(journey)})

    def _flight_export(self, parsed, payload: dict) -> None:
        params = parse_qs(parsed.query)
        package = params.get("package", [""])[0] or str(payload.get("export_package") or "kmz")
        if package not in {"kmz", "instructions", "audit"}:
            plugin_exporter = plugin_seam.REGISTRY.exporters.get(str(package).lower())
            if plugin_exporter is not None:
                plugin_exporter(self, payload, None)
                return
            package = "kmz"
        acknowledgements = self._operator_acknowledgements(payload)
        data, filename, content_type = FLIGHT.build_bundle_bytes(payload, package=package)
        stored = self._store_mission_payload(payload, acknowledgements)
        self._send(
            HTTPStatus.OK,
            data,
            content_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-DroneStrata-Mission-Id": str(stored.get("payload_id") or ""),
            },
        )

    def _package_export(self, payload: dict) -> None:
        _persist_map_snapshot(MAPS.snapshot())
        run_id = str(payload.get("run_id") or PROJECTS.snapshot().get("active_run_id") or "")
        run = PROJECTS.run(run_id)
        if not run:
            raise ValueError("Choose a completed map run before exporting a package.")
        if run.get("running"):
            raise WorkflowConflict("Wait for the selected map build to finish before exporting its package.")
        include_rejected = bool(payload.get("include_rejected_debug", False))
        if run.get("product_status") not in {"accepted", "accepted_with_override"} and not include_rejected:
            raise ValueError("This run has no accepted map product. Export its QA evidence explicitly as a rejected debug package instead.")
        product_contract = run.get("product")
        if isinstance(product_contract, dict):
            from .product_contract import verify_product_artifacts

            identity_issues = verify_product_artifacts(product_contract)
            if identity_issues:
                raise ValueError(
                    "The selected product bytes changed after validation; export is blocked until the run is rebuilt: "
                    + "; ".join(str(item.get("message")) for item in identity_issues)
                )

        from . import delivery_accuracy as assessment
        measured = None
        if isinstance(product_contract, dict) and product_contract.get("accuracy_plan_id"):
            measured = assessment.read_current(Path(run["run_dir"]), product_contract)
        if payload.get("require_measured_accuracy") and (not measured or measured["state"] != "measured_pass"):
            raise ValueError("Measured delivery requires a passing independent assessment for these exact products")
        if payload.get("require_measured_accuracy") and measured.get("evidence_kind") != "field":
            raise ValueError("Measured field delivery requires a plan registered as field evidence")
        if payload.get("require_measured_accuracy") and run.get("product_status") != "accepted":
            raise ValueError("Measured field delivery requires a product accepted without a QA override")
        accuracy_bytes = assessment.encoded(measured) if measured else None

        delivery_format = str(payload.get("format") or "").strip().lower()
        if delivery_format:
            plugin_exporter = plugin_seam.REGISTRY.exporters.get(delivery_format)
            if plugin_exporter is not None:
                # Runs only after the product-identity gate above; a plugin
                # exporter can never deliver bytes that failed verification.
                plugin_exporter(self, payload, {"run": run, "project": PROJECTS.snapshot(), "accuracy": measured})
                return

        project = PROJECTS.snapshot()
        report = {
            "schema": "dronestrata.delivery/v1",
            "project": _delivery_safe(project),
            "selected_run": _delivery_safe(run),
            "project_lifecycle": JOURNEY.to_json(),
            "readiness": readiness_cards(JOURNEY),
            "flight_profile": FLIGHT.profile_json(),
            "map_status": _delivery_safe(MAPS.snapshot()),
            "environment": _delivery_safe(environment_summary()),
            "operator_notes": payload.get("operator_notes", ""),
        }
        report["measured_accuracy"] = ({
            "state":measured["state"], "scope":measured["claim"], "evidence_kind":measured["evidence_kind"], "report_sha256":assessment.digest(accuracy_bytes),
            "report":"qa/accuracy_report.json", "survey_sha256":measured["survey_sha256"],
            "marks_sha256":measured["marks_sha256"], "raster_sha256":measured["raster_sha256"],
        } if measured else {"state":"not_tested"})
        export_root = (OP_LOG_DIR / "exports").resolve(strict=False)
        export_root.mkdir(parents=True, exist_ok=True)
        safe_project = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(project.get("name") or "dronestrata"))[:56]
        destination = export_root / f"{safe_project or 'dronestrata'}_{run_id}_{uuid.uuid4().hex[:8]}.zip"
        staging = destination.with_suffix(".zip.tmp")
        checksums: list[str] = []
        used_names: set[str] = set()
        artifact_files: list[tuple[dict[str, Any], Path]] = []
        for record in run.get("artifacts") or []:
            if not isinstance(record, dict):
                continue
            path = PROJECTS.resolve_artifact(str(record.get("artifact_id") or ""))
            if path is None or (not include_rejected and "quarantine" in {part.lower() for part in path.parts}):
                continue
            if ".accuracy" in path.parts or (accuracy_bytes and path.resolve() == (Path(run["run_dir"])/assessment.REPORT).resolve()):
                continue
            artifact_files.append((record, path))
        expected_bytes = {}
        if isinstance(product_contract, dict):
            for group in (product_contract.get("artifacts") or {}, (product_contract.get("bundle") or {}).get("artifacts") or {}):
                for item in group.values():
                    if isinstance(item, dict) and item.get("path") and item.get("content_sha256"):
                        expected_bytes[Path(item["path"]).resolve()] = item["content_sha256"]
        if accuracy_bytes:
            selected = {p.resolve() for _,p in artifact_files}
            root = Path(run["run_dir"]).resolve()
            for path in expected_bytes:
                if path not in selected:
                    if root not in path.parents:
                        raise ValueError("Product artifact is outside the selected run")
                    artifact_files.append(({},path))
        source_bytes = sum(path.stat().st_size for _, path in artifact_files)
        export_free = shutil.disk_usage(export_root).free
        if export_free < source_bytes + 512 * 1024**2:
            raise ValueError("The delivery disk does not have enough free space for the selected products and QA evidence.")

        def arcname_for(record: dict[str, Any], path: Path) -> str:
            name = path.name
            product = run.get("product") or {}
            product_paths = {
                Path(str(item.get("path"))).resolve(strict=False): kind
                for kind, item in (product.get("artifacts") or {}).items()
                if isinstance(item, dict) and item.get("path")
            }
            resolved = path.resolve(strict=False)
            if resolved in product_paths:
                stem = "Orthomosaic" if product_paths[resolved] == "ortho" else "DSM"
                candidate = f"products/{stem}{path.suffix.lower()}"
            elif "qa" in {part.lower() for part in path.parts} or "debug" in {part.lower() for part in path.parts}:
                candidate = f"qa/{name}"
            else:
                candidate = f"evidence/{name}"
            if candidate in used_names:
                candidate = f"{Path(candidate).parent.as_posix()}/{Path(candidate).stem}_{record.get('artifact_id', '')[:8]}{path.suffix.lower()}"
            used_names.add(candidate)
            return candidate

        try:
            with zipfile.ZipFile(staging, "w", allowZip64=True) as bundle:
                bundle.writestr("delivery.json", json.dumps(report, indent=2, sort_keys=True))
                if accuracy_bytes:
                    name = "qa/accuracy_report.json"
                    used_names.add(name)
                    bundle.writestr(name, accuracy_bytes)
                    checksums.append(f"{assessment.digest(accuracy_bytes)}  {name}")
                for record, path in artifact_files:
                    arcname = arcname_for(record, path)
                    entry = zipfile.ZipInfo.from_file(path, arcname)
                    entry.compress_type = zipfile.ZIP_STORED if path.suffix.lower() in {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".zip"} else zipfile.ZIP_DEFLATED
                    hashed = hashlib.sha256()
                    with path.open("rb") as source, bundle.open(entry, "w", force_zip64=True) as archived:
                        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                            hashed.update(block)
                            archived.write(block)
                    value = hashed.hexdigest()
                    if path.resolve() in expected_bytes and value != expected_bytes[path.resolve()]:
                        raise ValueError("Archived product bytes changed after validation")
                    checksums.append(f"{value}  {arcname}")
                bundle.writestr("checksums.sha256", "\n".join(checksums) + ("\n" if checksums else ""))
            os.replace(staging, destination)
        finally:
            staging.unlink(missing_ok=True)
        LOG.external_write(destination, "Exported an auditable dronestrata delivery package.", rollback=f"Delete {destination} to remove this export.")
        self._stream_file(destination, content_type="application/zip", download_name=destination.name)

    def _serve_file(self, path: Path) -> None:
        target = path.resolve(strict=False)
        allowed = [SUITE_WEB.resolve(strict=False), LEGACY_PLANNER_WEB.resolve(strict=False)]
        if not any(target == base or base in target.parents for base in allowed) or not target.exists() or not target.is_file():
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix == ".js":
            content_type = "application/javascript"
        planner_root = LEGACY_PLANNER_WEB.resolve(strict=False)
        self._send(
            HTTPStatus.OK,
            target.read_bytes(),
            content_type,
            planner_network=target == planner_root or planner_root in target.parents,
        )

    def log_message(self, fmt: str, *args: object) -> None:
        message = fmt % args
        message = re.sub(r"([?&]token=)[^&\s\"]+", r"\1<redacted>", message)
        sys.stdout.write(f"{self.address_string()} - {message}\n")


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_identity_is_current(
    run: dict[str, Any],
    target: Path,
    *,
    record: Mapping[str, Any] | None = None,
) -> bool:
    resolved = target.resolve(strict=False)
    try:
        stat = resolved.stat()
    except OSError:
        return False
    if isinstance(record, Mapping):
        if Path(str(record.get("path") or "")).expanduser().resolve(strict=False) != resolved:
            return False
        if record.get("run_id") != run.get("run_id") or record.get("size_bytes") != stat.st_size:
            return False
        expected_capability_digest = str(record.get("content_sha256") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", expected_capability_digest):
            return False
        if _sha256_path(resolved) != expected_capability_digest:
            return False
    if run.get("product_status") not in {"accepted", "accepted_with_override"}:
        return True
    contract = run.get("product")
    if not isinstance(contract, dict):
        return False
    if validate_product_contract(contract):
        return False
    declared: dict[Path, Mapping[str, Any]] = {}
    for item in (contract.get("artifacts") or {}).values():
        if isinstance(item, Mapping) and item.get("path"):
            declared[Path(str(item["path"])).expanduser().resolve(strict=False)] = item
    bundle = contract.get("bundle")
    if isinstance(bundle, Mapping):
        for item in (bundle.get("artifacts") or {}).values():
            if isinstance(item, Mapping) and item.get("path"):
                declared[Path(str(item["path"])).expanduser().resolve(strict=False)] = item
    expected = declared.get(resolved)
    if expected is None:
        return False
    return (
        expected.get("byte_size") == stat.st_size
        and expected.get("content_sha256") == _sha256_path(resolved)
    )


def _delivery_safe(value: Any, *, key: str = "") -> Any:
    """Remove machine-local path prefixes from a shareable delivery manifest."""
    if isinstance(value, dict):
        return {str(child_key): _delivery_safe(child, key=str(child_key)) for child_key, child in value.items()}
    if isinstance(value, list):
        return [_delivery_safe(child, key=key) for child in value]
    path_keys = {
        "path", "photos_dir", "output_root", "run_dir", "cwd", "workspace", "workspace_root",
        "runtime_root", "operation_log", "executable", "baseline", "target", "filesystem_probe", "backup_dir",
    }
    if isinstance(value, str) and key in path_keys and value:
        path = Path(value)
        tail = "/".join(path.parts[-2:]) if len(path.parts) > 1 else path.name
        return f"<local>/{tail}" if tail else "<local>"
    return value


def _segment_decision_accepted(inspection: dict[str, Any], acknowledgements: Iterable[Any]) -> bool:
    assessment = inspection.get("segment_assessment") if isinstance(inspection, dict) else {}
    if not isinstance(assessment, dict) or not assessment.get("decision_required"):
        return True
    signature = str(assessment.get("signature") or "")
    for item in acknowledgements:
        if not isinstance(item, dict) or item.get("code") != "combine_separate_surveys":
            continue
        accepted = item.get("confirmed") is True and str(item.get("decision") or "").lower() in {
            "override", "accepted-risk", "confirmed",
        }
        if accepted and signature and item.get("segment_signature") == signature and str(item.get("reason") or "").strip():
            return True
    return False


def _storage_risk_accepted(acknowledgements: Iterable[Any], report: dict[str, Any]) -> bool:
    basis = report.get("estimate_basis") if isinstance(report.get("estimate_basis"), dict) else {}
    tolerance = 64 * 1024**2
    for item in acknowledgements:
        if not isinstance(item, dict) or item.get("code") != "low_disk_space":
            continue
        if item.get("confirmed") is not True or str(item.get("decision") or "").lower() != "accepted-risk":
            continue
        try:
            acknowledged_free = int(item.get("free_bytes"))
            acknowledged_required = int(item.get("estimated_working_bytes"))
        except (TypeError, ValueError):
            continue
        if (
            item.get("storage_signature") == report.get("signature")
            and item.get("output_root") == report.get("output_root")
            and str(item.get("engine") or "").lower() == str(basis.get("engine") or "").lower()
            and acknowledged_required == int(report.get("estimated_working_bytes") or 0)
            and int(report.get("free_bytes") or 0) + tolerance >= acknowledged_free
        ):
            return True
    return False


def _repeated_recovery_accepted(*, acknowledgements: Iterable[Any], signature: str) -> bool:
    """Require an evidence-bound reason before rerunning an identical failure."""

    for item in acknowledgements:
        if not isinstance(item, dict) or item.get("code") != "known_recovery_repeat":
            continue
        if (
            item.get("confirmed") is True
            and str(item.get("decision") or "").lower() == "accepted-risk"
            and item.get("attempt_signature") == signature
            and str(item.get("reason") or "").strip()
            and str(item.get("acknowledgement") or "").strip().upper() == "REPEAT RECOVERY"
        ):
            return True
    return False


def _map_georeference_preflight(config: Any, inspection: Any) -> dict[str, Any]:
    mode = str(getattr(config, "georef_mode", "none") or "none").lower()
    require_utm = bool(getattr(config, "require_utm", True))
    if not require_utm:
        return {
            "ok": True,
            "status": "unreferenced_diagnostic_allowed",
            "message": "UTM publication is disabled by an explicit expert override.",
        }
    if mode == "gcp" and getattr(config, "accuracy_plan_id", None):
        from . import delivery_accuracy as assessment
        points, _ = assessment.admitted(config.accuracy_plan_id)
        assessment.control_files(points)
        return {"ok": True, "status":"frozen_ground_control", "message":"Only surveyed controls will be fitted"}
    if mode == "gcp":
        missing = [
            label
            for label, raw in (
                ("GCP coordinates", getattr(config, "gcp_def", None)),
                ("GCP image measurements", getattr(config, "gcp_meas", None)),
            )
            if not raw or not Path(str(raw)).expanduser().is_file()
        ]
        if missing:
            return {
                "ok": False,
                "status": "ground_control_missing",
                "code": "georeference_preflight",
                "message": f"Ground-control georeferencing needs readable {' and '.join(missing)} files before reconstruction.",
                "recommended_action": "Choose both ground-control XML files in Expert controls.",
            }
        return {"ok": True, "status": "ground_control_supplied", "message": "Ground-control files are available."}
    if mode != "exif":
        return {
            "ok": False,
            "status": "global_reference_missing",
            "code": "georeference_preflight",
            "message": "A UTM product requires complete photo GPS or supplied ground control before reconstruction.",
            "recommended_action": "Use original geotagged drone photos or choose Ground control in Expert controls.",
        }
    quality = inspection.photo_quality if isinstance(getattr(inspection, "photo_quality", None), Mapping) else {}
    summary = quality.get("summary") if isinstance(quality.get("summary"), Mapping) else {}
    strict_count = summary.get("complete_3d_gps_count")
    if strict_count is None:
        return {
            "ok": True,
            "status": "deferred_to_engine",
            "message": "Complete 3D GPS count was not observable during photo inspection.",
        }
    count = int(strict_count)
    if count < 6:
        georeference = quality.get("georeference") if isinstance(quality.get("georeference"), Mapping) else {}
        return {
            "ok": False,
            "status": "insufficient_3d_controls",
            "code": "georeference_preflight",
            "message": f"Only {count} photos have validated latitude, longitude, and absolute altitude; UTM fitting requires at least 6.",
            "measured": {
                "complete_3d_gps_count": count,
                "minimum": 6,
                "issue_counts": dict(georeference.get("issue_counts") or {}),
            },
            "recommended_action": "Restore original drone metadata or provide surveyed ground control before building.",
        }
    georeference = quality.get("georeference") if isinstance(quality.get("georeference"), Mapping) else {}
    if georeference.get("utm_epsg") is None:
        return {
            "ok": False,
            "status": "gps_crs_inconsistent",
            "code": "georeference_preflight",
            "message": "The validated photo positions do not resolve to one consistent UTM coordinate system.",
            "measured": {"utm_epsg_candidates": list(georeference.get("utm_epsg_candidates") or [])},
            "recommended_action": "Split a cross-zone survey or use an appropriate ground-control coordinate workflow.",
        }
    return {
        "ok": True,
        "status": "photo_gps_ready",
        "message": f"{count} complete 3D photo controls resolve to EPSG:{georeference['utm_epsg']}.",
        "complete_3d_gps_count": count,
        "utm_epsg": georeference["utm_epsg"],
    }


def _map_storage_preflight(
    output_root: str,
    photo_bytes: int,
    engine: str,
    *,
    resume_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    target = Path(output_root).expanduser().resolve(strict=False)
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.exists():
        probe = OP_LOG_DIR
    free = shutil.disk_usage(probe).free
    multiplier = engine_working_space_multiplier(engine)
    if resume_plan is not None:
        required = int(resume_plan.get("required_bytes") or 0)
        if required <= 0:
            raise ValueError("Resume storage plan has no positive capacity requirement")
        basis = {
            "photo_bytes": int(photo_bytes),
            "engine": str(engine).lower(),
            "multiplier": 0,
            "mode": "resume_post_dense",
            "checkpoint": dict(resume_plan),
        }
    else:
        required = max(8 * 1024**3, int(max(0, photo_bytes) * multiplier + 2 * 1024**3))
        basis = {
            "photo_bytes": int(photo_bytes),
            "engine": str(engine).lower(),
            "multiplier": multiplier,
            "mode": "full_rebuild",
        }
    signature = hashlib.sha256(
        json.dumps(
            {"output_root": str(target), "estimated_working_bytes": required, "estimate_basis": basis},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "ok": free >= required,
        "code": "storage_ready" if free >= required else "low_disk_space",
        "overrideable": free < required,
        "output_root": str(target),
        "free_bytes": free,
        "estimated_working_bytes": required,
        "shortfall_bytes": max(0, required - free),
        "signature": signature,
        "estimate_basis": basis,
    }


def _dependency_job_payload(status: dict[str, Any]) -> dict[str, Any]:
    state = str(status.get("state") or "idle")
    result = status.get("result") if isinstance(status.get("result"), dict) else {}
    payload = {
        "job_id": status.get("job_id"),
        "name": status.get("dependency"),
        "dependency": status.get("dependency"),
        "status": state,
        "state": state,
        "running": bool(status.get("running")),
        "retryable": bool(status.get("retryable")),
        "message": status.get("message"),
        "started_at": status.get("started_at"),
        "updated_at": status.get("updated_at"),
        "finished_at": status.get("finished_at"),
        "progress": {
            "percent": status.get("progress_pct"),
            "stage": status.get("phase") or state,
        },
    }
    if result:
        payload["ok"] = bool(result.get("ok"))
        if result.get("error"):
            payload["error"] = result.get("error")
        if result.get("output"):
            payload["output"] = result.get("output")
    elif state in {"failed", "blocked", "interrupted"}:
        payload["ok"] = False
        payload["error"] = status.get("message")
    elif state == "completed":
        payload["ok"] = True
    return payload


def _dependency_status_payload() -> dict[str, Any]:
    result = dict(dependency_status())
    install = dependency_install_status()
    job = _dependency_job_payload(install)
    result["install_job"] = job
    result["active_install"] = job if install.get("running") else None
    return result


def _reset_idle_map_manager() -> None:
    """Drop stale live status when durable project/dataset scope changes."""
    global MAPS
    if MAPS.snapshot().get("running"):
        raise WorkflowConflict("The active map build must stop before its project scope changes.")
    MAPS = MapBuildManager(log=LOG)


def _flatten_artifact_paths(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        if Path(value).suffix.lower() in ARTIFACT_EXTS:
            yield value
        return
    if isinstance(value, dict):
        for child in value.values():
            yield from _flatten_artifact_paths(child)
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            yield from _flatten_artifact_paths(child)


def _persist_map_snapshot_locked(status: dict[str, Any]) -> None:
    """Persist live engine evidence and register only intentional artifacts."""
    run_id = str(status.get("job_id") or "")
    current_run = PROJECTS.run(run_id) if run_id else None
    if not run_id or current_run is None:
        return
    incoming_revision = status.get("revision")
    current_revision = current_run.get("revision")
    if current_revision is not None:
        # Once revisioned snapshots exist, a revisionless legacy response is not
        # allowed to replace them. Equal revisions are replays, not new state.
        if incoming_revision is None:
            return
        try:
            if int(incoming_revision) <= int(current_revision):
                return
        except (TypeError, ValueError):
            return
    current_product_status = str(current_run.get("product_status") or "")
    incoming_product_status = str(
        status.get("product_status")
        or ((status.get("product") or {}).get("state") if isinstance(status.get("product"), dict) else "")
        or "not_published"
    )
    if current_product_status in {"accepted", "accepted_with_override"} and incoming_product_status not in {
        "accepted",
        "accepted_with_override",
    }:
        return
    running = bool(status.get("running"))
    marker = (
        running,
        status.get("status"),
        status.get("stage"),
        status.get("product_status"),
        status.get("run_dir"),
        bool(status.get("stop_requested")),
        (status.get("memory_safety") or {}).get("reason_code")
        if isinstance(status.get("memory_safety"), dict)
        else None,
        (status.get("failure") or {}).get("code")
        if isinstance(status.get("failure"), dict)
        else None,
        status.get("finished_at"),
    )
    now = time.monotonic()
    with PERSIST_LOCK:
        previous = PERSIST_MARKERS.get(run_id)
        if previous and marker == previous[1]:
            if not running or now - previous[0] < 5.0:
                return
        PERSIST_MARKERS[run_id] = (now, marker)
    run_dir_text = str(status.get("run_dir") or "")
    run_dir = Path(run_dir_text).expanduser().resolve(strict=False) if run_dir_text else None
    product = status.get("product") if isinstance(status.get("product"), dict) else None
    product_status = str(status.get("product_status") or (product or {}).get("state") or "not_published")
    updates: dict[str, Any] = {
        "engine": status.get("engine"),
        "revision": status.get("revision"),
        "updated_at": status.get("updated_at") or status.get("observed_at"),
        "status": status.get("status"),
        "stage": status.get("stage"),
        "message": status.get("message"),
        "running": running,
        "finished_at": status.get("finished_at"),
        "run_dir": str(run_dir) if run_dir else None,
        "product_status": product_status,
        "product": product,
        "qa": (product or {}).get("qa") if product else None,
        "qa_failures": status.get("qa_failures") or [],
        "overrideable_failures": status.get("overrideable_failures") or [],
        "memory_safety": status.get("memory_safety")
        if isinstance(status.get("memory_safety"), dict)
        else None,
        "failure": status.get("failure")
        if isinstance(status.get("failure"), dict)
        else None,
        "events": status.get("events") if isinstance(status.get("events"), list) else [],
        "restart_support": status.get("restart_support")
        if isinstance(status.get("restart_support"), dict)
        else None,
        "progress": status.get("progress"),
        "stop_requested": bool(status.get("stop_requested")),
    }
    PROJECTS.update_run(run_id, **updates)
    if not run_dir or not run_dir.is_dir():
        return

    accepted_product = product_status in {"accepted", "accepted_with_override"}
    candidates = set(_flatten_artifact_paths(product or {}))
    if not accepted_product:
        candidates.update(_flatten_artifact_paths(status.get("artifacts") or {}))
    if (product or {}).get("accuracy_plan_id") and (run_dir / "QA/accuracy_report.json").is_file():
        candidates.add(str(run_dir / "QA/accuracy_report.json"))
    for name in ("dronestrata_map_run.json", "manifest.json", "run.json"):
        path = run_dir / name
        if path.is_file():
            candidates.add(str(path))
    # Live manager snapshots already carry their discovered artifact registry.
    # Reserve the recursive evidence walk for the single terminal transition so
    # status persistence cannot compete with reconstruction for disk I/O.
    if not running and not accepted_product:
        for dirname in ("QA", "qa", "ortho_debug", "debug", "products", "quarantine"):
            root = run_dir / dirname
            if not root.is_dir():
                continue
            for path in root.rglob("*"):
                relative_parts = path.relative_to(run_dir).parts
                if "orthorectify_attempts" in relative_parts:
                    continue
                if path.is_file() and path.suffix.lower() in ARTIFACT_EXTS:
                    candidates.add(str(path))
    PROJECTS.register_artifacts(run_id, run_dir, sorted(candidates), replace=accepted_product)


def _persist_map_snapshot(status: dict[str, Any]) -> None:
    """Serialize live evidence with project switches and other workflow writes."""

    with WORKFLOW_LOCK:
        _persist_map_snapshot_locked(status)


def _run_marker_for(run: dict[str, Any]) -> tuple[Path, dict[str, Any]] | None:
    """Find a run's own state marker without recursively walking arbitrary output trees."""

    output_text = str(run.get("output_root") or "")
    if not output_text:
        return None
    output_root = Path(output_text).expanduser().resolve(strict=False)
    candidates: set[Path] = set()
    run_dir_text = str(run.get("run_dir") or "")
    if run_dir_text:
        candidates.add(Path(run_dir_text).expanduser().resolve(strict=False) / "dronestrata_map_run.json")
    candidates.add(output_root / "dronestrata_map_run.json")
    try:
        for child in output_root.iterdir():
            if child.is_dir() and not child.is_symlink():
                candidates.add(child / "dronestrata_map_run.json")
    except OSError:
        pass
    matches: list[tuple[int, Path, dict[str, Any]]] = []
    for marker in candidates:
        try:
            marker = marker.resolve(strict=True)
            if marker.name != "dronestrata_map_run.json" or not marker.is_file():
                continue
            run_root = marker.parent.resolve(strict=True)
            if run_root != output_root and not run_root.is_relative_to(output_root):
                continue
            value = json.loads(marker.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or str(value.get("job_id") or "") != str(run.get("run_id") or ""):
                continue
            reported_root = Path(str(value.get("run_dir") or run_root)).expanduser().resolve(strict=False)
            if reported_root != run_root:
                continue
            matches.append((marker.stat().st_mtime_ns, marker, value))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    if not matches:
        return None
    _, marker, value = max(matches, key=lambda item: item[0])
    return marker, value


def _reconcile_product_contract(run: dict[str, Any], run_root: Path) -> bool:
    """Commit terminal product evidence left between engine and project writes."""

    contract_path = run_root / "QA" / "product_contract.json"
    if not contract_path.is_file():
        return False
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(contract, dict):
        return False
    contract_state = str(contract.get("state") or "invalid")
    current_status = str(run.get("product_status") or "not_published")
    needs_commit = bool(run.get("running")) or contract_state not in current_status
    if not needs_commit:
        return False
    issues = validate_product_contract(contract)
    if contract_state == "accepted" and not issues:
        for artifact in (contract.get("artifacts") or {}).values():
            if not isinstance(artifact, dict) or not artifact.get("path"):
                continue
            artifact_path = Path(str(artifact["path"])).expanduser().resolve(strict=False)
            if artifact_path != run_root and not artifact_path.is_relative_to(run_root):
                issues.append(
                    {
                        "code": "contract.artifact.outside_run",
                        "message": "An accepted artifact points outside its recorded run directory.",
                        "severity": "error",
                        "overrideable": False,
                    }
                )
        if not issues:
            issues.extend(verify_product_artifacts(contract))
    if issues:
        PROJECTS.update_run(
            str(run["run_id"]),
            running=False,
            status="invalid",
            product_status="invalid",
            product=contract,
            qa=contract.get("qa"),
            qa_failures=issues,
            overrideable_failures=[],
            run_dir=str(run_root),
            message="Recovered product evidence failed its schema or byte-identity check and was not trusted.",
        )
        PROJECTS.register_artifacts(str(run["run_id"]), run_root, [contract_path])
        return True
    qa = contract.get("qa") if isinstance(contract.get("qa"), dict) else {}
    failures = [item for item in qa.get("failures") or [] if isinstance(item, dict) and not item.get("overridden")]
    product_status = (
        "accepted_with_override"
        if contract_state == "accepted" and qa.get("status") == "overridden"
        else contract_state
    )
    status = "complete_with_override" if product_status == "accepted_with_override" else "complete" if contract_state == "accepted" else contract_state
    PROJECTS.update_run(
        str(run["run_id"]),
        running=False,
        status=status,
        product_status=product_status,
        product=contract,
        qa=qa,
        qa_failures=failures,
        overrideable_failures=[item for item in failures if item.get("overrideable")],
        failure=None if contract_state == "accepted" else run.get("failure"),
        run_dir=str(run_root),
        message=(
            "Recovered and verified the completed map product from its atomic contract."
            if contract_state == "accepted"
            else "Recovered the engine's terminal QA decision; no map product was published."
        ),
    )
    paths = [contract_path]
    paths.extend(_flatten_artifact_paths(contract))
    PROJECTS.register_artifacts(str(run["run_id"]), run_root, paths)
    return True


def _reconcile_project_runs() -> None:
    """Recover terminal worker evidence before orphaned runs are interrupted."""

    with WORKFLOW_LOCK:
        for run in PROJECTS.history():
            marker_result = _run_marker_for(run)
            if marker_result is None:
                continue
            marker, status = marker_result
            _persist_map_snapshot_locked(status)
            _reconcile_product_contract(PROJECTS.run(str(run.get("run_id") or "")) or run, marker.parent)


def _map_persistence_loop(stop_event: threading.Event) -> None:
    """Persist build state independently of browser polling and SSE clients."""

    last_error = ""
    last_error_log = 0.0
    while not stop_event.is_set():
        try:
            _persist_map_snapshot(MAPS.snapshot())
            last_error = ""
        except Exception as exc:
            message = str(exc)
            now = time.monotonic()
            if message != last_error or now - last_error_log >= 60.0:
                try:
                    LOG.record("map-state-persist-failed", "Could not persist the current map snapshot.", error=message)
                except OSError:
                    pass
                last_error = message
                last_error_log = now
        stop_event.wait(1.0)


def _client_project_snapshot(project: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return project workflow state without duplicating run history indexes."""

    result = dict(PROJECTS.snapshot() if project is None else project)
    runs = result.pop("runs", [])
    result.pop("artifacts", None)
    run_records = [item for item in runs if isinstance(item, Mapping)] if isinstance(runs, list) else []
    result["run_count"] = len(run_records)
    result["accepted_run_count"] = sum(
        1
        for item in run_records
        if item.get("product_status") in {"accepted", "accepted_with_override"}
    )
    return result


def _colmap_resume_resolution(run: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve a content-compatible ancestor when a resumed surface lost repair depths."""

    from . import colmap_engine

    initial = dict(run)
    initial_id = str(initial.get("run_id") or "")
    lineage: list[str] = []
    visited: set[str] = set()
    current = initial
    initial_identity: tuple[str, str] | None = None
    initial_support: dict[str, Any] | None = None

    for _ in range(16):
        current_id = str(current.get("run_id") or "")
        if not current_id or current_id in visited:
            break
        visited.add(current_id)
        lineage.append(current_id)
        current_dir = str(current.get("run_dir") or "")
        support = dict(colmap_engine.restart_support(current_dir)) if current_dir else {}
        if initial_support is None:
            initial_support = support
        try:
            identity = colmap_engine.post_dense_checkpoint_identity(current_dir)
            identity_key = (
                str(identity.get("dataset_digest") or ""),
                str((identity.get("document") or {}).get("upstream_config_sha256") or ""),
            )
        except (colmap_engine.CheckpointValidationError, OSError, ValueError):
            break
        if initial_identity is None:
            initial_identity = identity_key
        elif identity_key != initial_identity:
            break

        recovery_mode = str(support.get("recovery_mode") or "")
        inherited = current_id != initial_id
        if recovery_mode != "repeat_incomplete_surface" and (
            not inherited or recovery_mode == "saved_depth_candidate"
        ):
            if current_id != initial_id:
                support.update({
                    "inherited_recovery": True,
                    "surface_run_id": initial_id,
                    "recovery_source_run_id": current_id,
                    "lineage_run_ids": list(lineage),
                    "label": "Verify and repair from retained depths",
                    "reason": (
                        "This run's saved surface already failed spatial support, but a content-compatible "
                        "ancestor retains the candidate PatchMatch workspace. DroneStrata will verify every "
                        "ancestor artifact before reuse, repair the surface, and keep all final QA gates unchanged."
                    ),
                })
            return {
                "source_run": current,
                "restart_support": support,
                "lineage_run_ids": lineage,
            }

        parent_id = str(current.get("resumed_from") or "")
        parent = PROJECTS.run(parent_id) if parent_id else None
        if (
            not parent
            or str(parent.get("engine") or "").lower() != "colmap"
            or str(parent.get("dataset_fingerprint") or "")
            != str(initial.get("dataset_fingerprint") or "")
        ):
            break
        current = parent

    support = dict(initial_support or {})
    if support.get("recovery_mode") == "repeat_incomplete_surface":
        support["lineage_checked"] = True
        support["lineage_run_ids"] = lineage
    return {
        "source_run": initial,
        "restart_support": support,
        "lineage_run_ids": lineage or ([initial_id] if initial_id else []),
    }


def _client_run_history() -> list[dict[str, Any]]:
    """Expose inherited recovery capability without mutating durable run evidence."""

    result: list[dict[str, Any]] = []
    for stored in PROJECTS.history():
        run = dict(stored)
        if str(run.get("engine") or "").lower() == "colmap" and run.get("run_dir"):
            try:
                run["restart_support"] = _colmap_resume_resolution(run)["restart_support"]
            except Exception:
                pass
        result.append(run)
    return result


def _project_event_identity(project: Mapping[str, Any]) -> str:
    """Ignore run-progress timestamps when deciding whether project state changed."""

    stable = {key: value for key, value in project.items() if key != "updated_at"}
    return hashlib.sha256(
        json.dumps(stable, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _with_artifact_capabilities(status: dict[str, Any]) -> dict[str, Any]:
    result = dict(status)
    run = PROJECTS.run(str(status.get("job_id") or ""))
    if run and not status.get("running") and str(run.get("engine") or "").lower() == "colmap":
        try:
            result["restart_support"] = _colmap_resume_resolution(run)["restart_support"]
        except Exception:
            pass
    records_by_path: dict[str, dict[str, Any]] = {}
    for record in (run or {}).get("artifacts") or []:
        if not isinstance(record, dict) or not record.get("artifact_id"):
            continue
        path_key = str(record.get("path") or record["artifact_id"])
        records_by_path[path_key] = record
    capabilities = []
    for record in records_by_path.values():
        capabilities.append(
            {
                "artifact_id": record["artifact_id"],
                "run_id": record.get("run_id"),
                "name": record.get("name"),
                "size_bytes": record.get("size_bytes"),
                "content_sha256": record.get("content_sha256"),
                "url": f"/api/map/artifact?id={record['artifact_id']}",
            }
        )
    result["artifact_capabilities"] = capabilities
    return result


def _project_status() -> dict[str, object]:
    environment = environment_summary()
    hardware = environment.get("hardware") if isinstance(environment.get("hardware"), dict) else {}
    recommended = hardware.get("recommended") if isinstance(hardware.get("recommended"), dict) else {}
    return {
        "version": __version__,
        "license": "AGPL-3.0-or-later",
        "source_url": "https://github.com/aleff-ferreira/dronestrata",
        "workspace": str(WORKSPACE_ROOT),
        "runtime_root": str(RUNTIME_ROOT),
        "journey": JOURNEY.to_json(),
        "readiness": readiness_cards(JOURNEY),
        "environment": environment,
        "project": _client_project_snapshot(),
        "map": MAPS.snapshot(),
        "engines": {
            "flight_package": str(LEGACY_MISSION_ROOT),
            "map_build": {
                "recommended_engine": recommended.get("engine", "micmac"),
                "use_gpu": bool(recommended.get("use_gpu")),
                "headless": True,
                "available_engines": engine_names(),
            },
        },
        "routes": PRIMARY_ROUTES,
    }


def serve(
    host: str = "127.0.0.1",
    port: int = 8877,
    *,
    instance_lock: RuntimeInstanceLock | None = None,
    allow_insecure_lan: bool = False,
) -> ThreadingHTTPServer:
    if not ServerSecurity.is_loopback(host) and not allow_insecure_lan:
        raise ValueError(
            "Plaintext LAN control is disabled. Start on 127.0.0.1 or explicitly pass --allow-insecure-lan on a trusted network."
        )
    instance = instance_lock or RuntimeInstanceLock()
    if not instance.acquired and not instance.acquire():
        raise RuntimeError("Another dronestrata server already owns this runtime data directory.")
    try:
        # MAPS is rebound by _reset_idle_map_manager, so every getter resolves
        # the live module global at call time instead of capturing a snapshot.
        plugin_seam.install_context(
            log=lambda: LOG,
            projects=lambda: PROJECTS,
            security=lambda: SECURITY,
            flight=lambda: FLIGHT,
            files=lambda: FILES,
            maps=lambda: MAPS,
        )
        plugin_seam.load_plugins()
        _reconcile_project_runs()
        PROJECTS.recover_interrupted_runs()
        os.chdir(WORKSPACE_ROOT)
        server = ThreadingHTTPServer((host, port), DroneStrataHandler)
    except Exception:
        instance.release()
        raise
    persistence_stop = threading.Event()
    persistence_thread = threading.Thread(
        target=_map_persistence_loop,
        args=(persistence_stop,),
        name="dronestrata-map-state",
        daemon=True,
    )
    try:
        SHUTTING_DOWN.clear()
        actual_port = int(server.server_address[1])
        SECURITY.configure(host, actual_port)
        LOG.record("server-start", "dronestrata local server starting.", host=host, port=actual_port)
        instance.publish(host, actual_port)
        server.daemon_threads = False
        server.block_on_close = True
        activate_tools_env()
        deps = dependency_status()
        if not deps["ok"]:
            print(f"WARNING: {deps['summary']}")
            print("Use the System check panel in the suite UI to review and approve installs/repairs.")
        print(f"dronestrata running at http://{host}:{actual_port}")
        print(f"Paired browser URL: {SECURITY.paired_url()}")
        if host in {"0.0.0.0", "::"}:
            print("WARNING: plaintext LAN control was explicitly enabled; pairing credentials are visible to trusted-network observers.")
            try:
                addresses = {
                    item[4][0]
                    for item in socket.getaddrinfo(socket.gethostname(), actual_port, type=socket.SOCK_STREAM)
                    if item[4] and not ServerSecurity.is_loopback(str(item[4][0]))
                }
            except OSError:
                addresses = set()
            for address in sorted(addresses):
                display = f"[{address}]" if ":" in address else address
                print(f"LAN paired URL: {SECURITY.paired_url(display)}")
        print("Design Flight uses the embedded flight planner at /planner/ inside the same suite.")
        persistence_thread.start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        SHUTTING_DOWN.set()
        try:
            # Wait for an already-entered project/install transaction to finish
            # its atomic handoff, then prevent it from racing the stop snapshot.
            with WORKFLOW_LOCK:
                status = MAPS.snapshot()
                if status.get("running"):
                    MAPS.stop()
                cancel_dependency_install()
            worker_exited = MAPS.wait(timeout=30.0)
            with DEPENDENCY_THREAD_LOCK:
                dependency_thread = DEPENDENCY_THREAD
            if dependency_thread and dependency_thread.is_alive():
                # Covers the narrow handoff where shutdown raced the worker
                # before it published its install context.
                cancel_dependency_install()
                dependency_thread.join(timeout=30.0)
            persistence_stop.set()
            if persistence_thread.is_alive():
                persistence_thread.join(timeout=3.0)
            status = MAPS.snapshot()
            if worker_exited:
                _persist_map_snapshot(status)
            elif status.get("job_id"):
                PROJECTS.update_run(
                    str(status["job_id"]),
                    running=False,
                    status="interrupted",
                    message="The server stopped before the map engine confirmed termination. Retry starts a fresh run and preserves this evidence.",
                )
            if dependency_thread and dependency_thread.is_alive():
                LOG.record(
                    "dependency-shutdown-timeout",
                    "The managed dependency worker did not confirm termination before server shutdown.",
                    job_id=dependency_install_status().get("job_id"),
                )
        except Exception as exc:
            LOG.record("server-shutdown-warning", "A supervised worker did not close cleanly.", error=str(exc))
        finally:
            persistence_stop.set()
            server.server_close()
            instance.release()
    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dronestrata", description="Native drone flight design and map building workflow.")
    parser.add_argument("command", choices=["serve"], nargs="?", default="serve")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8877)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
