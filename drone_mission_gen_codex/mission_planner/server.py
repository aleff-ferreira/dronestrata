# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import base64
import html
import io
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .analyzer import inspect_kmz_bytes
from .dji_fly_install import detect_waypoint_roots
from .kmz import build_export_manifest, build_kmz_bytes, sha256_data
from .mission_io import mission_from_dict
from .profile import (
    ProfileVerificationError,
    derive_profile_from_bytes,
    load_profile,
    save_profile,
)
from .validation import validate_mission
from .waypoint_directory import WaypointFile, analyze_waypoint_files, derive_profile_from_report
from .wpml import photo_actions_enabled

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _obstacle_note(obstacle_avoidance: dict[str, object]) -> str:
    mode = obstacle_avoidance.get("mode", "unknown")
    confirmed = obstacle_avoidance.get("confirmed_in_dji_fly", False)
    encoded = obstacle_avoidance.get("encoded_in_kmz", False)
    source = obstacle_avoidance.get("source", "not provided")
    return (
        f"Obstacle avoidance mode planned: {mode}\n"
        f"Checked in DJI Fly: {confirmed}\n"
        f"Encoded in generated KMZ with confidence: {encoded}\n"
        f"Evidence/source: {source}\n\n"
        "This planner may not encode every DJI Fly safety setting into KMZ. "
        "The pilot must verify obstacle-avoidance behavior in DJI Fly before starting the mission.\n"
    )


def _camera_capture_note(mission, profile) -> str:
    automatic = any(waypoint.photo for waypoint in mission.waypoints) and photo_actions_enabled(mission.settings, profile)
    if mission.settings.capture_mode == "orthomosaic" and mission.settings.capture_method == "interval" and not automatic:
        return (
            "Camera capture mode: orthomosaic\n"
            "Capture method: DJI Fly interval shooting, manual start required\n"
            f"Planned interval: {mission.settings.photo_interval_sec:.1f} seconds\n"
            "Automatic waypoint photo actions encoded in KMZ: false\n\n"
            "The executed KMZ will fly the route but will not press the shutter. "
            "Before starting the waypoint mission in DJI Fly, choose Photo mode, set timed/interval capture to the planned interval, "
            "confirm the storage location and free space, start interval shooting, and verify the photo counter increments.\n"
        )
    return (
        f"Camera capture mode: {mission.settings.capture_mode}\n"
        f"Capture method: {mission.settings.capture_method}\n"
        f"Photo action strategy: {mission.settings.photo_action_strategy}\n"
        f"Hover before photo: {mission.settings.hover_before_photo_sec:.1f} seconds\n"
        f"Automatic waypoint photo actions encoded in KMZ: {str(automatic).lower()}\n"
        "Before flight, open the mission in DJI Fly, inspect the camera behavior, and confirm the expected photos are stored.\n"
    )


def _instructions_html(name: str, kmz_sha256: str, obstacle_avoidance: dict[str, object], mission) -> str:
    mode = html.escape(str(obstacle_avoidance.get("mode", "check in DJI Fly")))
    interval = html.escape(f"{mission.settings.photo_interval_sec:.1f}")
    capture_warning = ""
    if mission.settings.capture_mode == "orthomosaic" and mission.settings.capture_method == "interval":
        capture_warning = (
            f"<p class=\"warn\"><strong>Photo capture is manual.</strong> This KMZ contains no automatic photo trigger. "
            f"Set DJI Fly timed/interval shooting to <strong>{interval} s</strong>, start interval shooting, then start the waypoint mission. "
            "If you skip this, the drone can fly correctly and save zero photos.</p>"
        )
    elif mission.settings.capture_mode == "orthomosaic" and mission.settings.capture_method == "waypoint":
        capture_warning = (
            "<p class=\"warn\"><strong>Automatic shutter actions are encoded.</strong> "
            "Before operational use, load the mission in DJI Fly, inspect the Take Photo actions, and fly a 3-5 waypoint open-area test to confirm photos are stored.</p>"
        )
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>How to load {html.escape(name)} in DJI Fly</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:900px;margin:32px auto;padding:0 20px;line-height:1.5;color:#16202a}}
h1,h2{{line-height:1.15}} code{{background:#eef2f6;padding:2px 5px;border-radius:4px}}
.tab{{border:1px solid #cfd7df;border-radius:8px;padding:16px;margin:14px 0}}
.warn{{background:#fff8e6;border-left:4px solid #d48b00;padding:12px}}
label{{display:block;margin:8px 0}}
</style></head>
<body>
<h1>How to load this mission in DJI Fly</h1>
<p>KMZ SHA-256: <code>{html.escape(kmz_sha256)}</code></p>
<p class="warn">Do not edit capability JSON files directly. Back up the original placeholder KMZ before replacing anything.</p>
{capture_warning}
<h2>DJI RC 2 via USB</h2>
<div class="tab"><ol>
<li>Create a small temporary waypoint mission in DJI Fly and save it.</li>
<li>Connect the controller/device by USB and navigate to <code>Android/data/dji.go.v5/files/waypoint</code>.</li>
<li>Find the newest random-ID mission folder and back up the original KMZ.</li>
<li>Rename the generated KMZ to match the placeholder KMZ filename, then replace only that KMZ.</li>
<li>Reopen DJI Fly and load the saved waypoint mission so the preview updates.</li>
</ol></div>
<h2>microSD/file manager</h2>
<div class="tab"><ol>
<li>Use the controller file manager to copy or zip the waypoint directory.</li>
<li>Move files through microSD or USB storage if Android scoped storage hides the folder.</li>
<li>If DJI Fly still shows the old preview, close DJI Fly and open the saved mission again.</li>
</ol></div>
<h2>phone/tablet DJI Fly</h2>
<div class="tab"><ol>
<li>Use the same phone/tablet environment that supplied the verified waypoint folder.</li>
<li>If the waypoint folder is hidden, copy through USB, file manager, or a manually created zip.</li>
</ol></div>
<h2>Before flight checklist</h2>
<label><input type="checkbox"> Altitude, speed, route, and gimbal checked in DJI Fly</label>
<label><input type="checkbox"> Camera storage target and free space checked</label>
<label><input type="checkbox"> DJI Fly interval shooting set to {interval} s and started before waypoint mission if using manual interval capture</label>
<label><input type="checkbox"> If using automatic WPML shutter actions, each Take Photo action is visible in DJI Fly preview</label>
<label><input type="checkbox"> Obstacle avoidance checked in DJI Fly; planned mode: {mode}</label>
<label><input type="checkbox"> RTH, battery, airspace, weather, VLOS, and terrain clearance checked</label>
<label><input type="checkbox"> First operational run planned as a low-risk mission with manual abort available</label>
</body></html>"""


class PlannerHandler(BaseHTTPRequestHandler):
    profile_path: str
    flight_service: Any

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: object) -> None:
        self._send(status, json.dumps(data, indent=2, sort_keys=True).encode("utf-8"), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/profile":
            profile = load_profile(self.profile_path)
            self._json(HTTPStatus.OK, profile.to_json())
            return
        rel = "index.html" if parsed.path == "/" else parsed.path.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.exists():
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        ctype = {
            ".html": "text/html",
            ".css": "text/css",
            ".js": "application/javascript",
            ".map": "application/json",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".json": "application/json",
        }.get(target.suffix, "application/octet-stream")
        self._send(HTTPStatus.OK, target.read_bytes(), ctype)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if parsed.path == "/api/waypoint/analyze":
                files = []
                for item in payload.get("files", []):
                    filename = str(item.get("path") or item.get("filename") or "uploaded")
                    raw = base64.b64decode(str(item.get("content_base64") or ""), validate=True)
                    files.append(WaypointFile(path=filename, data=raw, last_modified=item.get("last_modified")))
                if not files:
                    self._json(HTTPStatus.UNPROCESSABLE_ENTITY, {
                        "error": "Choose the waypoint folder or a zipped copy before analyzing."
                    })
                    return
                report = analyze_waypoint_files(files, root_label=str(payload.get("root_label") or "waypoint"))
                if bool(payload.get("save_profile")):
                    profile = derive_profile_from_report(report)
                    if profile is not None and report.get("compatibility", {}).get("profile_verified"):
                        save_profile(profile, self.profile_path)
                        report["profile"] = profile.to_json()
                    elif profile is None:
                        report.setdefault("warnings", []).append("No verified profile could be derived from this folder.")
                self._json(HTTPStatus.OK, report)
                return
            if parsed.path == "/api/placeholder/import":
                filename = str(payload.get("filename") or "uploaded.kmz")
                raw = base64.b64decode(str(payload.get("content_base64") or ""), validate=True)
                inspection = inspect_kmz_bytes(raw, filename)
                data = inspection.to_json()
                data["filename"] = filename
                self._json(HTTPStatus.OK, data)
                return
            if parsed.path == "/api/profile/verify":
                filename = str(payload.get("filename") or "uploaded.kmz")
                raw = base64.b64decode(str(payload.get("content_base64") or ""), validate=True)
                inspection = inspect_kmz_bytes(raw, filename)
                try:
                    base = load_profile(self.profile_path)
                except FileNotFoundError:
                    base = None
                except Exception:
                    base = None
                try:
                    profile, steps = derive_profile_from_bytes(raw, filename, base_profile=base)
                except ProfileVerificationError as exc:
                    self._json(HTTPStatus.UNPROCESSABLE_ENTITY, {
                        "error": str(exc),
                        "filename": filename,
                        "placeholder": {**inspection.to_json(), "filename": filename},
                    })
                    return
                save_profile(profile, self.profile_path)
                self._json(HTTPStatus.OK, {
                    "profile": profile.to_json(),
                    "steps": steps,
                    "placeholder": {**inspection.to_json(), "filename": filename},
                })
                return
            if parsed.path == "/api/install/scan":
                paths = []
                if payload.get("waypoint_root"):
                    paths.append(str(payload.get("waypoint_root")))
                paths.extend(str(item) for item in payload.get("extra_paths", []) if item)
                roots = detect_waypoint_roots(paths)
                self._json(HTTPStatus.OK, {
                    "roots": roots,
                    "states": {
                        "device_not_found": not roots,
                        "waypoint_folder_found": bool(roots),
                        "placeholder_selected": bool(roots and roots[0].get("selected_placeholder")),
                        "backup_created": False,
                        "mission_installed": False,
                        "verification_passed": False,
                        "manual_check_required": True,
                    },
                    "plain_language": (
                        [f"Found {len(roots)} waypoint folder candidate(s)."]
                        if roots else
                        ["No DJI Fly waypoint folder was detected automatically. Paste the Android/data/dji.go.v5/files/waypoint path or connect/copy the controller storage."]
                    ),
                })
                return
            if parsed.path in {"/api/install/dry-run", "/api/install/apply"}:
                waypoint_root = str(payload.get("waypoint_root") or "")
                if not waypoint_root:
                    self._json(HTTPStatus.OK, {
                        "ok": False,
                        "errors": ["Choose or paste the DJI Fly waypoint folder path before installing."],
                        "states": {
                            "device_not_found": True,
                            "waypoint_folder_found": False,
                            "placeholder_selected": False,
                            "backup_created": False,
                            "mission_installed": False,
                            "verification_passed": False,
                            "manual_check_required": True,
                        },
                    })
                    return
                selector = payload.get("placeholder_selector")
                if parsed.path == "/api/install/apply":
                    result = self.flight_service.apply_install_transaction(
                        waypoint_root,
                        payload,
                        selector=str(selector) if selector else None,
                        plan_id=str(payload.get("plan_id") or ""),
                    )
                else:
                    result = self.flight_service.plan_install_transaction(
                        waypoint_root,
                        payload,
                        selector=str(selector) if selector else None,
                    )
                self._json(HTTPStatus.OK, result)
                return
            profile = load_profile(self.profile_path)
            mission_payload = payload.get("mission", payload) if isinstance(payload, dict) else payload
            user_acknowledgements = dict(payload.get("user_acknowledgements", {})) if isinstance(payload, dict) else {}
            obstacle_avoidance = dict(payload.get("obstacle_avoidance", {})) if isinstance(payload, dict) else {}
            mission = mission_from_dict(mission_payload, self.profile_path)
            if parsed.path == "/api/validate":
                report = validate_mission(mission, profile, require_exportable_profile=False)
                self._json(HTTPStatus.OK, {"mission": mission.to_json(), "validation": report.to_json()})
                return
            if parsed.path == "/api/export":
                params = parse_qs(parsed.query)
                simulation = params.get("simulation", ["0"])[0] == "1"
                report = validate_mission(mission, profile, require_exportable_profile=not simulation)
                if simulation:
                    self._json(HTTPStatus.OK, {"mission": mission.to_json(), "profile": profile.to_json(), "validation": report.to_json()})
                    return
                if not report.ok:
                    self._json(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        {
                            "ok": False,
                            "error": "Mission export is blocked by validation.",
                            "validation": report.to_json(),
                        },
                    )
                    return
                data = build_kmz_bytes(mission, profile)
                digest = sha256_data(data)
                package = params.get("package", [""])[0]
                if params.get("bundle", ["0"])[0] == "1" or package in {"audit", "instructions"}:
                    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in mission.settings.name) or "mission"
                    manifest = build_export_manifest(
                        mission,
                        profile,
                        report,
                        kmz_sha256=digest,
                        user_acknowledgements=user_acknowledgements,
                        obstacle_avoidance=obstacle_avoidance,
                    )
                    assumptions = "\n".join(report.dangerous_assumptions) + "\n"
                    buffer = io.BytesIO()
                    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        zf.writestr(f"{name}.kmz", data)
                        zf.writestr(f"{name}.how_to_load_in_dji_fly.html", _instructions_html(name, digest, obstacle_avoidance, mission))
                        if package != "instructions":
                            zf.writestr(f"{name}.manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
                            zf.writestr(f"{name}.mission.json", json.dumps(mission.to_json(), indent=2, sort_keys=True))
                            zf.writestr(f"{name}.validation.json", json.dumps(report.to_json(), indent=2, sort_keys=True))
                            zf.writestr(f"{name}.user_acknowledgements.json", json.dumps(user_acknowledgements, indent=2, sort_keys=True))
                            zf.writestr(f"{name}.obstacle_avoidance_note.txt", _obstacle_note(obstacle_avoidance))
                            zf.writestr(f"{name}.camera_capture_note.txt", _camera_capture_note(mission, profile))
                            zf.writestr(f"{name}.dangerous_assumptions.txt", assumptions)
                            zf.writestr(f"{name}.checksum_manifest.json", json.dumps({"kmz_sha256": digest}, indent=2, sort_keys=True))
                        zf.writestr(
                            f"{name}.backup_instructions.txt",
                            "\n".join(manifest["backup_instructions"]) + "\n",
                        )
                    bundle = buffer.getvalue()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f'attachment; filename="{name}.export.zip"')
                    self.send_header("Content-Length", str(len(bundle)))
                    self.send_header("X-KMZ-SHA256", digest)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(bundle)
                    return
                name = "".join(c if c.isalnum() or c in "-_" else "_" for c in mission.settings.name) or "mission"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/vnd.google-earth.kmz")
                self.send_header("Content-Disposition", f'attachment; filename="{name}.kmz"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-KMZ-SHA256", digest)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def serve(profile_path: str, host: str = "127.0.0.1", port: int = 8765) -> None:
    del profile_path, host, port
    raise RuntimeError(
        "The standalone planner server was retired because it duplicated safety-critical export and install routes. "
        "Start the paired dronestrata UI with ./start.sh (source checkout) or the dronestrata command (installed package)."
    )
