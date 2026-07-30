# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from xml.etree import ElementTree as ET

from .analyzer import KML_NS, WPML_NAMESPACES, sha256_file
from .command_audit import audit_mission_commands
from .kmz import build_kmz_bytes, sha256_data, verify_kmz_structure
from .mission_set import validate_segmented_mission_set
from .models import CompatibilityProfile, MissionPlan
from .validation import validate_mission
from .wpml import photo_actions_enabled

DJI_WAYPOINT_RELATIVE = Path("Android/data/dji.go.v5/files/waypoint")
BACKUP_DIR_NAME = ".mission_planner_backups"
BACKUP_MANIFEST_NAME = "backup_manifest.json"
PREIMAGE_SCHEMA = "dronestrata.dji-preimage.v1"
BACKUP_SCHEMA = "dronestrata.dji-backup.v1"
ADDITION_PREIMAGE_SCHEMA = "dronestrata.dji-addition-preimage.v1"
ADDITION_BACKUP_SCHEMA = "dronestrata.dji-addition-receipt.v1"

_ROOT_LOCKS: dict[str, threading.RLock] = {}
_ROOT_LOCKS_GUARD = threading.Lock()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _is_linklike(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", None)
    return path.is_symlink() or bool(is_junction and is_junction())


def _assert_contained(root: Path, path: Path, *, label: str, must_exist: bool = True) -> Path:
    root_resolved = root.resolve(strict=True)
    if _is_linklike(root):
        raise ValueError("Waypoint root cannot be a symbolic link.")
    candidate = path
    if must_exist and not candidate.exists():
        raise ValueError(f"{label} does not exist: {candidate}")
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes the selected waypoint root.") from exc
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if _is_linklike(cursor):
            raise ValueError(f"{label} contains a symbolic link, which is not safe to modify: {cursor}")
    resolved = candidate.resolve(strict=must_exist)
    if not _is_relative_to(resolved, root_resolved):
        raise ValueError(f"{label} resolves outside the selected waypoint root.")
    return resolved


def _tree_snapshot(path: Path) -> dict[str, Any]:
    if not path.is_dir() or _is_linklike(path):
        raise ValueError(f"Expected a real directory, not a link: {path}")
    files: dict[str, dict[str, Any]] = {}
    directories: list[str] = []
    for item in sorted(path.rglob("*"), key=lambda value: value.as_posix()):
        relative = item.relative_to(path).as_posix()
        if _is_linklike(item):
            raise ValueError(f"Symbolic links are not supported inside DJI mission data: {item}")
        if item.is_dir():
            directories.append(relative)
        elif item.is_file():
            files[relative] = {
                "sha256": sha256_file(item),
                "size_bytes": item.stat().st_size,
            }
        else:
            raise ValueError(f"Unsupported filesystem entry inside DJI mission data: {item}")
    value = {"directories": directories, "files": files}
    return {**value, "tree_sha256": _sha256_bytes(_canonical_json(value))}


def _portable_preimage(preimage: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(preimage, allow_nan=False))
    value.pop("root", None)
    # The content hash includes the absolute staging root. It cannot be used
    # when comparing two independent MTP mirrors of the same phone content.
    value.pop("preimage_sha256", None)
    return value


def preimages_match(left: dict[str, Any], right: dict[str, Any], *, ignore_root: bool = False) -> bool:
    left_value = _portable_preimage(left) if ignore_root else left
    right_value = _portable_preimage(right) if ignore_root else right
    return _canonical_json(left_value) == _canonical_json(right_value)


def _lock_directory() -> Path:
    user_identity = str(os.getuid()) if hasattr(os, "getuid") else str(
        os.environ.get("USERNAME") or os.environ.get("USERPROFILE") or "default-user"
    )
    suffix = _sha256_bytes(user_identity.encode("utf-8"))[:16]
    directory = Path(tempfile.gettempdir()) / f"dronestrata-dji-fly-locks-{suffix}"
    if directory.exists() and _is_linklike(directory):
        raise ValueError("DJI transaction lock directory cannot be a symbolic link.")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        directory.chmod(0o700)
    except OSError:
        pass
    return directory


@contextmanager
def _root_transaction_lock(root: Path) -> Iterator[None]:
    canonical_root = os.path.normcase(str(root.resolve(strict=True)))
    root_key = _sha256_bytes(canonical_root.encode("utf-8"))
    with _ROOT_LOCKS_GUARD:
        thread_lock = _ROOT_LOCKS.setdefault(root_key, threading.RLock())
    with thread_lock:
        lock_path = _lock_directory() / f"{root_key}.lock"
        handle = lock_path.open("a+b")
        try:
            try:
                lock_path.chmod(0o600)
            except OSError:
                pass
            if os.name == "nt":  # pragma: no cover - Windows host only
                import msvcrt

                if lock_path.stat().st_size == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            try:
                if os.name == "nt":  # pragma: no cover - Windows host only
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()


def _normalize_operator_path(raw: str | Path) -> Path:
    text = str(raw).strip()
    if text.startswith("\\"):
        text = "/" + text.lstrip("\\")
    text = text.replace("\\", "/")
    return Path(text).expanduser()


def coerce_waypoint_root(path: str | Path) -> Path:
    base = _normalize_operator_path(path)
    candidates = [
        base,
        base / DJI_WAYPOINT_RELATIVE,
        base / "waypoint",
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir() and candidate.name == "waypoint":
            if _is_linklike(candidate):
                raise ValueError("Waypoint folder cannot be a symbolic link.")
            return candidate.resolve()
    if _is_linklike(base):
        raise ValueError("Waypoint folder cannot be a symbolic link.")
    return base.resolve()


def _candidate_bases() -> list[Path]:
    user = os.environ.get("USER") or ""
    bases = [
        Path(os.environ["DJI_WAYPOINT_ROOT"]) if os.environ.get("DJI_WAYPOINT_ROOT") else None,
        Path.cwd() / "waypoint",
        Path("/media") / user if user else None,
        Path("/run/media") / user if user else None,
        Path("/mnt"),
        Path("/Volumes"),
        Path(f"/run/user/{os.getuid()}/gvfs"),
    ]
    return [item for item in bases if item is not None and item.exists()]


def detect_waypoint_roots(extra_paths: list[str] | None = None) -> list[dict[str, Any]]:
    seen: set[Path] = set()
    roots: list[dict[str, Any]] = []
    for raw in extra_paths or []:
        root = coerce_waypoint_root(raw)
        if root.exists() and root.is_dir() and root not in seen:
            seen.add(root)
            roots.append(scan_waypoint_root(root))
    for base in _candidate_bases():
        possible = [coerce_waypoint_root(base)]
        if base.is_dir() and base.name != "waypoint":
            try:
                possible.extend(path for path in base.glob("*/Android/data/dji.go.v5/files/waypoint") if path.is_dir())
                possible.extend(path for path in base.glob("*/*/Android/data/dji.go.v5/files/waypoint") if path.is_dir())
            except OSError:
                continue
        for root in possible:
            if root.exists() and root.is_dir() and root.name == "waypoint" and root.resolve() not in seen:
                seen.add(root.resolve())
                roots.append(scan_waypoint_root(root))
    return sorted(roots, key=lambda item: (item.get("saved_mission_count", 0), item.get("latest_mtime", 0)), reverse=True)


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[1]
    return tag


def _namespace(tag: str) -> str | None:
    if tag.startswith("{"):
        return tag[1:].split("}", 1)[0]
    return None


def _is_wpml(tag: str) -> bool:
    return _namespace(tag) in WPML_NAMESPACES or "wpmz" in str(_namespace(tag))


def _kmz_stats(path_or_bytes: str | Path | bytes) -> dict[str, Any]:
    if isinstance(path_or_bytes, bytes):
        data = path_or_bytes
        label = "generated.kmz"
    else:
        path = Path(path_or_bytes)
        data = path.read_bytes()
        label = str(path)
    stats: dict[str, Any] = {
        "path": label,
        "sha256": sha256_data(data),
        "size_bytes": len(data),
        "valid": False,
        "entries": [],
        "waypoint_count": 0,
        "action_count": 0,
        "take_photo_count": 0,
        "gimbal_rotate_count": 0,
        "has_take_photo": False,
        "altitudes_m": [],
        "speeds_mps": [],
        "gimbal_pitch_deg": [],
        "gimbal_rotate_pitch_deg": [],
        "errors": [],
    }
    try:
        import io

        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            stats["entries"] = sorted(zf.namelist())
            if "wpmz/waylines.wpml" not in zf.namelist():
                stats["errors"].append("Missing wpmz/waylines.wpml")
                return stats
            root = ET.fromstring(zf.read("wpmz/waylines.wpml"))
            stats["waypoint_count"] = len(root.findall(f".//{{{KML_NS}}}Placemark"))
            altitudes: list[float] = []
            speeds: list[float] = []
            gimbal: list[float] = []
            gimbal_rotate: list[float] = []
            for element in root.iter():
                if not _is_wpml(element.tag):
                    continue
                name = _local_name(element.tag)
                text = (element.text or "").strip()
                if name == "action":
                    stats["action_count"] += 1
                elif name == "actionActuatorFunc" and text == "takePhoto":
                    stats["take_photo_count"] += 1
                elif name == "actionActuatorFunc" and text == "gimbalRotate":
                    stats["gimbal_rotate_count"] += 1
                elif name == "executeHeight" and text:
                    altitudes.append(float(text))
                elif name == "waypointSpeed" and text:
                    speeds.append(float(text))
                elif name in {"gimbalPitchAngle", "waypointGimbalPitchAngle"} and text:
                    gimbal.append(float(text))
                elif name == "gimbalPitchRotateAngle" and text:
                    gimbal_rotate.append(float(text))
                    gimbal.append(float(text))
            stats["has_take_photo"] = int(stats["take_photo_count"]) > 0
            stats["altitudes_m"] = sorted(set(round(value, 3) for value in altitudes))[:20]
            stats["speeds_mps"] = sorted(set(round(value, 3) for value in speeds))[:20]
            stats["gimbal_pitch_deg"] = sorted(set(round(value, 3) for value in gimbal))[:20]
            stats["gimbal_rotate_pitch_deg"] = sorted(set(round(value, 3) for value in gimbal_rotate))[:20]
            stats["valid"] = True
    except Exception as exc:
        stats["errors"].append(str(exc))
    return stats


def _folder_mtime(path: Path) -> float:
    latest = path.stat().st_mtime
    for item in path.rglob("*"):
        try:
            latest = max(latest, item.stat().st_mtime)
        except OSError:
            continue
    return latest


def _root_kmz_matches(root: Path, mission_id: str, kmz_name: str) -> list[Path]:
    matches: list[Path] = []
    kmz_stem = Path(kmz_name).stem
    for item in root.glob("*.kmz"):
        stem = item.stem
        # Root-level aliases must be exact. Prefix matching can overwrite a
        # different saved flight whose UUID/name merely shares a prefix.
        if not _is_linklike(item) and stem in {kmz_stem, mission_id}:
            matches.append(item)
    return sorted(matches)


def _mission_folder_report(root: Path, folder: Path) -> dict[str, Any] | None:
    if _is_linklike(folder):
        return None
    kmz_files = sorted(path for path in folder.glob("*.kmz") if path.is_file() and not _is_linklike(path))
    if not kmz_files:
        return None
    exact = [item for item in kmz_files if item.stem == folder.name or folder.name.startswith(f"{item.stem}___")]
    kmz = exact[0] if len(exact) == 1 else kmz_files[0]
    mission_id = folder.name.split("___", 1)[0]
    image_dir = folder / "image"
    shot_snap = image_dir / "ShotSnap.json"
    preview_dir = root / "map_preview" / mission_id
    root_kmzs = _root_kmz_matches(root, mission_id, kmz.name)
    stats = _kmz_stats(kmz)
    return {
        "folder_name": folder.name,
        "mission_id": mission_id,
        "folder_path": str(folder),
        "relative_folder": folder.name,
        "kmz_path": str(kmz),
        "kmz_name": kmz.name,
        "kmz_candidates": [item.name for item in kmz_files],
        "kmz_selection_ambiguous": len(kmz_files) > 1 and len(exact) != 1,
        "root_kmz_paths": [str(path) for path in root_kmzs],
        "has_image_folder": image_dir.exists(),
        "has_shot_snap": shot_snap.exists(),
        "shot_snap_path": str(shot_snap) if shot_snap.exists() else None,
        "preview_cache_path": str(preview_dir) if preview_dir.exists() else None,
        "file_count": sum(1 for item in folder.rglob("*") if item.is_file()),
        "latest_mtime": _folder_mtime(folder),
        "kmz": stats,
    }


def scan_waypoint_root(path: str | Path) -> dict[str, Any]:
    root = coerce_waypoint_root(path)
    errors: list[str] = []
    if not root.exists():
        return {"path": str(root), "found": False, "errors": ["Waypoint folder was not found."]}
    if not root.is_dir():
        return {"path": str(root), "found": False, "errors": ["Waypoint path is not a folder."]}
    if root.name != "waypoint":
        errors.append("Path is not named waypoint; choose Android/data/dji.go.v5/files/waypoint or its parent storage root.")
    missions = []
    if _is_linklike(root):
        return {"path": str(root), "found": False, "errors": ["Waypoint folder cannot be a symbolic link."]}
    for child in sorted(root.iterdir()):
        if (
            child.is_dir()
            and not _is_linklike(child)
            and not child.name.startswith(".")
            and child.name not in {"capability", "map_preview", BACKUP_DIR_NAME}
        ):
            report = _mission_folder_report(root, child)
            if report:
                missions.append(report)
    root_kmzs = [
        {
            "name": path.name,
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "latest_mtime": path.stat().st_mtime,
        }
        for path in sorted(root.glob("*.kmz"))
        if path.is_file() and not _is_linklike(path)
    ]
    capability_hashes = {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted((root / "capability").glob("*.json"))
        if path.is_file()
    } if (root / "capability").exists() else {}
    latest = max([float(item["latest_mtime"]) for item in missions] + [float(item["latest_mtime"]) for item in root_kmzs] + [0.0])
    selected = select_placeholder(missions)
    companion_template = select_companion_template(missions)
    return {
        "path": str(root),
        "found": True,
        "errors": errors,
        "saved_mission_count": len(missions),
        "root_kmz_count": len(root_kmzs),
        "capability_file_count": len(capability_hashes),
        "latest_mtime": latest,
        "missions": missions,
        "root_kmzs": root_kmzs,
        "capability_hashes": capability_hashes,
        "selected_placeholder": selected,
        "selected_companion_template": companion_template,
        "states": {
            "device_not_found": False,
            "waypoint_folder_found": True,
            "placeholder_selected": selected is not None,
            "backup_created": False,
            "mission_installed": False,
            "verification_passed": False,
            "manual_check_required": True,
        },
    }


def select_placeholder(missions: list[dict[str, Any]], selector: str | None = None) -> dict[str, Any] | None:
    if selector:
        for mission in missions:
            if selector in {mission["folder_name"], mission["mission_id"], mission["folder_path"], mission["kmz_name"]}:
                return mission
    if not missions:
        return None
    return sorted(missions, key=lambda item: float(item.get("latest_mtime", 0)), reverse=True)[0]


def select_companion_template(
    missions: list[dict[str, Any]],
    selector: str | None = None,
) -> dict[str, Any] | None:
    if selector:
        return select_placeholder(missions, selector)
    candidates = [mission for mission in missions if not mission.get("kmz_selection_ambiguous")]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda item: (
            0 if item.get("has_shot_snap") else 1,
            int(item.get("file_count") or 0),
            -float(item.get("latest_mtime") or 0),
        ),
    )


def _mission_photo_indices(mission: MissionPlan, profile: CompatibilityProfile) -> list[int]:
    if not photo_actions_enabled(mission.settings, profile):
        return []
    return [index for index, waypoint in enumerate(mission.waypoints) if waypoint.photo]


def _shot_snap_json(mission: MissionPlan, profile: CompatibilityProfile) -> dict[str, Any]:
    indices = _mission_photo_indices(mission, profile)
    return {
        "POI_POINT": {},
        "WAY_POINT": {
            f"WP_PLANNED_{index + 1:04d}.jpg": index
            for index in indices
        },
    }


def _install_actions(
    root: Path,
    placeholder: dict[str, Any],
    mission: MissionPlan,
    profile: CompatibilityProfile,
    generated_stats: dict[str, Any],
) -> list[dict[str, Any]]:
    folder = Path(str(placeholder["folder_path"]))
    kmz = Path(str(placeholder["kmz_path"]))
    root_kmzs = [Path(path) for path in placeholder.get("root_kmz_paths", [])]
    image_dir = folder / "image"
    shot_snap = image_dir / "ShotSnap.json"
    preview = root / "map_preview" / str(placeholder["mission_id"])
    actions: list[dict[str, Any]] = [
        {"op": "backup-folder", "source": str(folder), "target": f"{BACKUP_DIR_NAME}/<timestamp>/{folder.name}"},
        {
            "op": "replace-folder-kmz",
            "target": str(kmz),
            "sha256": generated_stats["sha256"],
            "waypoints": generated_stats["waypoint_count"],
            "take_photo_actions": generated_stats["take_photo_count"],
            "gimbal_rotate_actions": generated_stats["gimbal_rotate_count"],
        },
    ]
    for root_kmz in root_kmzs:
        actions.append({"op": "backup-root-kmz", "source": str(root_kmz), "target": f"{BACKUP_DIR_NAME}/<timestamp>/root_kmz/{root_kmz.name}"})
        actions.append({"op": "replace-root-kmz", "target": str(root_kmz), "sha256": generated_stats["sha256"]})
    if _mission_photo_indices(mission, profile):
        actions.append({
            "op": "write-shot-snap",
            "target": str(shot_snap),
            "created_if_missing": not shot_snap.exists(),
            "waypoint_photo_count": len(_mission_photo_indices(mission, profile)),
        })
    elif shot_snap.exists():
        actions.append({"op": "preserve-shot-snap", "target": str(shot_snap)})
    if preview.exists():
        actions.append({"op": "backup-preview-cache", "source": str(preview), "target": f"{BACKUP_DIR_NAME}/<timestamp>/map_preview/{preview.name}"})
        actions.append({"op": "remove-stale-preview-cache", "target": str(preview), "safe": True})
    for manifest in _known_manifest_paths(folder):
        actions.append({"op": "regenerate-known-checksum-manifest", "target": str(manifest)})
    actions.append({"op": "leave-capability-json-untouched", "target": str(root / "capability")})
    return actions


def _preimage_snapshot(root: Path, placeholder: dict[str, Any]) -> dict[str, Any]:
    root = root.resolve(strict=True)
    if root.name != "waypoint":
        raise ValueError("Install target must resolve to DJI Fly's folder named 'waypoint'.")
    folder = _assert_contained(root, Path(str(placeholder["folder_path"])), label="Placeholder mission folder")
    if not folder.is_dir():
        raise ValueError("Selected placeholder mission folder is not a directory.")
    folder_kmz = _assert_contained(root, Path(str(placeholder["kmz_path"])), label="Placeholder mission KMZ")
    if not folder_kmz.is_file():
        raise ValueError("Selected placeholder KMZ is not a regular file.")
    if not _is_relative_to(folder_kmz, folder):
        raise ValueError("Selected placeholder KMZ is outside its mission folder.")
    root_kmzs: dict[str, dict[str, Any]] = {}
    for raw in placeholder.get("root_kmz_paths", []):
        item = _assert_contained(root, Path(str(raw)), label="Root-level placeholder KMZ")
        if item.parent != root or not item.is_file():
            raise ValueError("Root-level placeholder KMZ must be a regular file directly below waypoint.")
        root_kmzs[item.name] = {"sha256": sha256_file(item), "size_bytes": item.stat().st_size}
    preview = root / "map_preview" / str(placeholder["mission_id"])
    preview_value: dict[str, Any]
    if preview.exists():
        _assert_contained(root, preview, label="Placeholder preview cache")
        preview_value = {"present": True, "tree": _tree_snapshot(preview)}
    else:
        preview_value = {"present": False, "tree": None}
    value = {
        "schema": PREIMAGE_SCHEMA,
        "root": str(root),
        "folder_name": folder.name,
        "mission_id": str(placeholder["mission_id"]),
        "kmz_name": folder_kmz.name,
        "folder": _tree_snapshot(folder),
        "root_kmzs": root_kmzs,
        "preview": preview_value,
    }
    value["preimage_sha256"] = _sha256_bytes(_canonical_json(value))
    return value


def plan_install(
    waypoint_root: str | Path,
    mission: MissionPlan,
    profile: CompatibilityProfile,
    *,
    placeholder_selector: str | None = None,
) -> dict[str, Any]:
    validation = validate_mission(mission, profile, require_exportable_profile=True)
    if not validation.ok:
        blocking = [
            issue.message
            for issue in validation.issues
            if (issue.category or ("blocking" if issue.severity == "error" else "pilot_review")) == "blocking"
        ]
        return {
            "ok": False,
            "mode": "dry-run",
            "errors": blocking or ["Mission validation failed."],
            "validation": validation.to_json(),
            "states": {
                "device_not_found": False,
                "waypoint_folder_found": False,
                "placeholder_selected": False,
                "backup_created": False,
                "mission_installed": False,
                "verification_passed": False,
                "manual_check_required": True,
            },
        }
    root = coerce_waypoint_root(waypoint_root)
    scan = scan_waypoint_root(root)
    if not scan.get("found"):
        return {
            "ok": False,
            "mode": "dry-run",
            "errors": scan.get("errors", ["Waypoint folder was not found."]),
            "states": {
                "device_not_found": True,
                "waypoint_folder_found": False,
                "placeholder_selected": False,
                "backup_created": False,
                "mission_installed": False,
                "verification_passed": False,
                "manual_check_required": True,
            },
        }
    placeholder = select_placeholder(scan["missions"], placeholder_selector)
    if not placeholder:
        return {
            "ok": False,
            "mode": "dry-run",
            "root": scan,
            "errors": ["No saved DJI Fly placeholder mission folder with a KMZ was found."],
            "solution": "Create a tiny waypoint mission in DJI Fly, save it, reconnect the controller/device, then scan this waypoint folder again.",
            "states": {
                **scan["states"],
                "placeholder_selected": False,
                "manual_check_required": True,
            },
        }
    if placeholder.get("kmz_selection_ambiguous"):
        return {
            "ok": False,
            "mode": "dry-run",
            "root": scan,
            "placeholder": placeholder,
            "errors": [
                "The selected placeholder contains multiple KMZ files and none matches its folder identity exactly. "
                "Remove the ambiguity in DJI Fly before installing."
            ],
            "states": {**scan["states"], "placeholder_selected": True, "manual_check_required": True},
        }
    generated = build_kmz_bytes(mission, profile)
    generated_stats = _kmz_stats(generated)
    try:
        preconditions = _preimage_snapshot(root, placeholder)
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "mode": "dry-run",
            "root": scan,
            "placeholder": placeholder,
            "errors": [str(exc)],
            "states": {**scan["states"], "placeholder_selected": True, "manual_check_required": True},
        }
    warnings: list[str] = []
    if generated_stats["take_photo_count"] and not placeholder["has_shot_snap"]:
        warnings.append("Automatic Take Photo actions are present; image/ShotSnap.json will be created because the placeholder folder does not have one.")
    if not placeholder.get("root_kmz_paths"):
        warnings.append("No matching root-level KMZ was found; only the selected saved mission folder KMZ will be replaced.")
    return {
        "ok": True,
        "mode": "dry-run",
        "root": scan,
        "placeholder": placeholder,
        "generated": generated_stats,
        "preconditions": preconditions,
        "actions": _install_actions(root, placeholder, mission, profile, generated_stats),
        "warnings": warnings,
        "states": {
            **scan["states"],
            "placeholder_selected": True,
            "manual_check_required": True,
        },
        "plain_language": [
            f"Waypoint folder found: {root}",
            f"Placeholder selected: {placeholder['folder_name']}",
            f"Generated mission has {generated_stats['waypoint_count']} waypoints, {generated_stats['take_photo_count']} Take Photo actions, and {generated_stats['gimbal_rotate_count']} gimbal pitch actions.",
            "Dry run only. Nothing has been modified.",
        ],
    }


def _validated_new_mission_ids(values: list[str] | None, count: int) -> list[str]:
    if values is None:
        return [str(uuid.uuid4()).upper() for _ in range(count)]
    if len(values) != count:
        raise ValueError("The preview plan does not contain one new DJI mission ID per segment.")
    normalized: list[str] = []
    for raw in values:
        try:
            mission_id = str(uuid.UUID(str(raw))).upper()
        except (ValueError, AttributeError) as exc:
            raise ValueError("A planned DJI mission ID is not a valid UUID.") from exc
        if str(raw).upper() != mission_id:
            raise ValueError("A planned DJI mission ID is not in canonical UUID form.")
        normalized.append(mission_id)
    if len(set(normalized)) != len(normalized):
        raise ValueError("Planned DJI mission IDs must be unique.")
    return normalized


def _addition_preimage(
    root: Path,
    template: dict[str, Any] | None,
    mission_ids: list[str],
    capability_hashes: dict[str, str],
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    template_preimage = (
        _portable_preimage(_preimage_snapshot(root, template))
        if template is not None
        else None
    )
    targets: list[dict[str, Any]] = []
    for mission_id in mission_ids:
        folder = root / mission_id
        root_kmz = root / f"{mission_id}.kmz"
        preview = root / "map_preview" / mission_id
        for path, label in (
            (folder, "New mission folder"),
            (root_kmz, "New root-level KMZ"),
            (preview, "New mission preview cache"),
        ):
            _assert_contained(root, path, label=label, must_exist=False)
            if path.exists():
                raise ValueError(f"Generated mission identity already exists in the waypoint folder: {path.name}")
        targets.append(
            {
                "mission_id": mission_id,
                "folder_name": mission_id,
                "kmz_name": f"{mission_id}.kmz",
                "folder_absent": True,
                "root_kmz_absent": True,
                "preview_absent": True,
            }
        )
    value = {
        "schema": ADDITION_PREIMAGE_SCHEMA,
        "root": str(root),
        "template": template_preimage,
        "capability_hashes": dict(capability_hashes),
        "targets": targets,
    }
    value["preimage_sha256"] = _sha256_bytes(_canonical_json(value))
    return value


def _addition_actions(
    root: Path,
    template: dict[str, Any] | None,
    missions: list[MissionPlan],
    profile: CompatibilityProfile,
    mission_ids: list[str],
    generated: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for index, (mission, mission_id, stats) in enumerate(
        zip(missions, mission_ids, generated),
        start=1,
    ):
        folder = root / mission_id
        kmz_name = f"{mission_id}.kmz"
        actions.extend(
            [
                {
                    "op": "clone-template-as-new-mission" if template is not None else "create-new-mission-folder",
                    "segment": index,
                    "source": str(template["folder_path"]) if template is not None else None,
                    "target": str(folder),
                    "original_untouched": template is not None,
                },
                {
                    "op": "write-new-folder-kmz",
                    "segment": index,
                    "target": str(folder / kmz_name),
                    "sha256": stats["sha256"],
                    "waypoints": stats["waypoint_count"],
                    "take_photo_actions": stats["take_photo_count"],
                },
                {
                    "op": "write-new-root-kmz",
                    "segment": index,
                    "target": str(root / kmz_name),
                    "sha256": stats["sha256"],
                },
                {
                    "op": "write-shot-snap",
                    "segment": index,
                    "target": str(folder / "image" / "ShotSnap.json"),
                    "waypoint_photo_count": len(_mission_photo_indices(mission, profile)),
                },
            ]
        )
    if template is not None:
        actions.append({"op": "leave-template-mission-untouched", "target": str(template["folder_path"])})
    actions.append({"op": "leave-capability-json-untouched", "target": str(root / "capability")})
    return actions


def plan_add_mission_set(
    waypoint_root: str | Path,
    missions: list[MissionPlan],
    profile: CompatibilityProfile,
    mission_set: dict[str, Any],
    *,
    template_selector: str | None = None,
    planned_mission_ids: list[str] | None = None,
) -> dict[str, Any]:
    validation = validate_segmented_mission_set(
        missions,
        mission_set,
        profile,
        require_exportable_profile=True,
    )
    if not validation["ok"]:
        return {
            "ok": False,
            "mode": "dry-run",
            "install_mode": "add_mission_set",
            "errors": [issue["message"] for issue in validation["categories"]["blocking_errors"][:8]],
            "validation": validation,
            "states": {
                "device_not_found": False,
                "waypoint_folder_found": False,
                "placeholder_selected": False,
                "backup_created": False,
                "mission_installed": False,
                "verification_passed": False,
                "manual_check_required": True,
            },
        }
    root = coerce_waypoint_root(waypoint_root)
    scan = scan_waypoint_root(root)
    if not scan.get("found"):
        return {
            "ok": False,
            "mode": "dry-run",
            "install_mode": "add_mission_set",
            "errors": scan.get("errors", ["Waypoint folder was not found."]),
            "validation": validation,
            "states": {
                "device_not_found": True,
                "waypoint_folder_found": False,
                "placeholder_selected": False,
                "backup_created": False,
                "mission_installed": False,
                "verification_passed": False,
                "manual_check_required": True,
            },
        }
    template = select_companion_template(scan["missions"], template_selector)
    if template_selector and not template:
        return {
            "ok": False,
            "mode": "dry-run",
            "install_mode": "add_mission_set",
            "root": scan,
            "errors": ["The selected DJI Fly companion-file template was not found."],
            "solution": "Scan the current Android waypoint folder again or clear the explicit template selection.",
            "states": {**scan["states"], "placeholder_selected": False, "manual_check_required": True},
        }
    if template is not None and template.get("kmz_selection_ambiguous"):
        return {
            "ok": False,
            "mode": "dry-run",
            "install_mode": "add_mission_set",
            "root": scan,
            "placeholder": template,
            "template": template,
            "errors": ["The selected template mission contains an ambiguous set of KMZ files."],
            "states": {**scan["states"], "placeholder_selected": True, "manual_check_required": True},
        }
    try:
        mission_ids = _validated_new_mission_ids(planned_mission_ids, len(missions))
        preconditions = _addition_preimage(
            root,
            template,
            mission_ids,
            dict(scan.get("capability_hashes") or {}),
        )
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "mode": "dry-run",
            "install_mode": "add_mission_set",
            "root": scan,
            "placeholder": template,
            "template": template,
            "errors": [str(exc)],
            "states": {**scan["states"], "placeholder_selected": True, "manual_check_required": True},
        }
    generated = [_kmz_stats(build_kmz_bytes(mission, profile)) for mission in missions]
    additions = [
        {
            "segment": index,
            "mission_id": mission_id,
            "folder_name": mission_id,
            "kmz_name": f"{mission_id}.kmz",
            "mission_name": mission.settings.name,
            "generated": stats,
        }
        for index, (mission_id, mission, stats) in enumerate(
            zip(mission_ids, missions, generated),
            start=1,
        )
    ]
    actions = _addition_actions(root, template, missions, profile, mission_ids, generated)
    return {
        "ok": True,
        "mode": "dry-run",
        "install_mode": "add_mission_set",
        "root": scan,
        "placeholder": template,
        "template": template,
        "mission_set": dict(mission_set),
        "mission_set_validation": validation,
        "planned_mission_ids": mission_ids,
        "planned_missions": additions,
        "preconditions": preconditions,
        "actions": actions,
        "warnings": [
            (
                "DroneStrata will add new UUID-named DJI missions and will not replace the selected template mission."
                if template is not None
                else "No saved mission template exists; DroneStrata will create the minimal observed DJI folder, root-KMZ, and ShotSnap structure."
            ),
            "Fly the numbered mission parts in order and retain the overlap photos for reconstruction.",
        ],
        "states": {
            **scan["states"],
            "placeholder_selected": True,
            "manual_check_required": True,
        },
        "plain_language": [
            f"Waypoint folder found: {root}",
            (
                f"Companion-file template selected without modifying it: {template['folder_name']}"
                if template is not None
                else "No prior saved mission is required; a fresh minimal DJI mission structure will be generated."
            ),
            f"Prepared {len(missions)} new DJI mission entries containing {validation['executed_photo_action_count']} photo actions ({validation['unique_photo_count']} unique capture locations).",
            "Dry run only. Nothing has been modified.",
        ],
    }


def _copytree_replace(src: Path, dst: Path) -> None:
    staging = dst.parent / f".{dst.name}.restore-{uuid.uuid4().hex}"
    displaced = dst.parent / f".{dst.name}.displaced-{uuid.uuid4().hex}"
    shutil.copytree(src, staging)
    moved = False
    try:
        if dst.exists():
            os.replace(dst, displaced)
            moved = True
        os.replace(staging, dst)
    except Exception:
        if moved and displaced.exists() and not dst.exists():
            os.replace(displaced, dst)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if displaced.exists():
        shutil.rmtree(displaced)


def _known_manifest_paths(folder: Path) -> list[Path]:
    candidates: list[Path] = []
    for pattern in ("*manifest*.json", "*checksum*.json", "*hash*.json"):
        candidates.extend(path for path in folder.glob(pattern) if path.is_file() and not _is_linklike(path))
    return sorted(set(candidates))


def _update_hash_field(data: Any, kmz_name: str, digest: str) -> bool:
    changed = False
    if isinstance(data, dict):
        # Generic `hash`/`sha256` fields may describe unrelated preview or
        # controller metadata. Only KMZ-specific fields and the exact file map
        # entry are safe to update automatically.
        for key in ("kmz_sha256", "kmzSha256", "kmz_hash", "kmzHash"):
            if key in data and isinstance(data[key], str):
                data[key] = digest
                changed = True
        files = data.get("files")
        if isinstance(files, dict):
            for key, value in list(files.items()):
                if str(key) == kmz_name and isinstance(value, str):
                    files[key] = digest
                    changed = True
                elif str(key) == kmz_name and isinstance(value, dict):
                    for hash_key in ("sha256", "hash"):
                        if hash_key in value:
                            value[hash_key] = digest
                            changed = True
        for value in data.values():
            changed = _update_hash_field(value, kmz_name, digest) or changed
    elif isinstance(data, list):
        for value in data:
            changed = _update_hash_field(value, kmz_name, digest) or changed
    return changed


def _retarget_kmz_manifest_entry(
    data: Any,
    previous_kmz_name: str,
    kmz_name: str,
    digest: str,
) -> bool:
    changed = False
    if isinstance(data, dict):
        files = data.get("files")
        if isinstance(files, dict) and previous_kmz_name in files and previous_kmz_name != kmz_name:
            previous = files.pop(previous_kmz_name)
            if isinstance(previous, dict):
                for hash_key in ("sha256", "hash"):
                    if hash_key in previous:
                        previous[hash_key] = digest
            elif isinstance(previous, str):
                previous = digest
            files[kmz_name] = previous
            changed = True
        for key, value in list(data.items()):
            if isinstance(value, str) and value == previous_kmz_name and key.lower() in {
                "file",
                "filename",
                "kmz",
                "kmz_name",
                "kmzname",
            }:
                data[key] = kmz_name
                changed = True
            else:
                changed = _retarget_kmz_manifest_entry(value, previous_kmz_name, kmz_name, digest) or changed
    elif isinstance(data, list):
        for value in data:
            changed = _retarget_kmz_manifest_entry(value, previous_kmz_name, kmz_name, digest) or changed
    return changed


def _regenerate_known_manifests(
    folder: Path,
    kmz_name: str,
    digest: str,
    *,
    previous_kmz_name: str | None = None,
) -> list[str]:
    updated: list[str] = []
    for path in _known_manifest_paths(folder):
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Known checksum manifest is unreadable and cannot be updated safely: {path.name}") from exc
        changed = False
        if previous_kmz_name:
            changed = _retarget_kmz_manifest_entry(parsed, previous_kmz_name, kmz_name, digest)
        changed = _update_hash_field(parsed, kmz_name, digest) or changed
        if changed:
            _write_json(path, parsed)
            updated.append(str(path))
    return updated


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with staging.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def _write_bytes(path: Path, data: bytes) -> None:
    staging = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with staging.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def _create_backup(root: Path, placeholder: dict[str, Any], preimage: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    backup_root = root / BACKUP_DIR_NAME
    if backup_root.exists() and (_is_linklike(backup_root) or not backup_root.is_dir()):
        raise ValueError("DJI backup location is not a safe directory.")
    backup_root.mkdir(parents=True, exist_ok=True)
    _assert_contained(root, backup_root, label="DJI backup directory")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    backup_dir = backup_root / f"{timestamp}-{uuid.uuid4().hex}"
    backup_dir.mkdir(mode=0o700)

    folder = _assert_contained(root, Path(str(placeholder["folder_path"])), label="Placeholder mission folder")
    backup_folder = backup_dir / "mission_folder" / folder.name
    backup_folder.parent.mkdir(parents=True)
    shutil.copytree(folder, backup_folder)
    for raw in placeholder.get("root_kmz_paths", []):
        source = _assert_contained(root, Path(str(raw)), label="Root-level placeholder KMZ")
        target = backup_dir / "root_kmz" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    preview = root / "map_preview" / str(placeholder["mission_id"])
    if preview.exists():
        _assert_contained(root, preview, label="Placeholder preview cache")
        target = backup_dir / "map_preview" / preview.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(preview, target)

    manifest = {
        "schema": BACKUP_SCHEMA,
        "created_at": _utc_now(),
        "root": str(root.resolve(strict=True)),
        "folder_name": folder.name,
        "mission_id": str(placeholder["mission_id"]),
        "preimage": preimage,
    }
    manifest["preimage_sha256"] = _sha256_bytes(_canonical_json(preimage))
    _write_json(backup_dir / BACKUP_MANIFEST_NAME, manifest)
    _validate_backup_manifest(root, backup_dir)
    return backup_dir, manifest


def _validate_backup_manifest(root: Path, backup_dir: Path) -> dict[str, Any]:
    root = root.resolve(strict=True)
    backup_dir = _assert_contained(root, backup_dir, label="DJI transaction backup")
    expected_parent = root / BACKUP_DIR_NAME
    if backup_dir.parent != expected_parent:
        raise ValueError("Backup is not a direct child of this waypoint root's managed backup directory.")
    manifest_path = _assert_contained(root, backup_dir / BACKUP_MANIFEST_NAME, label="Backup manifest")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Backup manifest is missing or unreadable.") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != BACKUP_SCHEMA:
        raise ValueError("Backup manifest schema is invalid.")
    if manifest.get("root") != str(root):
        raise ValueError("Backup was created for a different waypoint root.")
    preimage = manifest.get("preimage")
    if not isinstance(preimage, dict) or preimage.get("schema") != PREIMAGE_SCHEMA:
        raise ValueError("Backup preimage evidence is invalid.")
    recorded_preimage_hash = str(preimage.get("preimage_sha256") or "")
    unhashed_preimage = dict(preimage)
    unhashed_preimage.pop("preimage_sha256", None)
    if recorded_preimage_hash != _sha256_bytes(_canonical_json(unhashed_preimage)):
        raise ValueError("Backup preimage content hash is invalid.")
    if manifest.get("preimage_sha256") != _sha256_bytes(_canonical_json(preimage)):
        raise ValueError("Backup preimage evidence failed its integrity check.")
    folder_name = str(manifest.get("folder_name") or "")
    mission_id = str(manifest.get("mission_id") or "")
    if not folder_name or Path(folder_name).name != folder_name or not mission_id or Path(mission_id).name != mission_id:
        raise ValueError("Backup manifest contains an unsafe mission identity.")
    allowed_top_level = {BACKUP_MANIFEST_NAME, "mission_folder", "install_report.json"}
    if preimage.get("root_kmzs"):
        allowed_top_level.add("root_kmz")
    if bool((preimage.get("preview") or {}).get("present")):
        allowed_top_level.add("map_preview")
    unexpected_top_level = {item.name for item in backup_dir.iterdir()} - allowed_top_level
    if unexpected_top_level:
        raise ValueError("Backup contains unexpected entries: " + ", ".join(sorted(unexpected_top_level)))
    mission_backup_root = _assert_contained(root, backup_dir / "mission_folder", label="Backup mission-folder directory")
    if sorted(item.name for item in mission_backup_root.iterdir()) != [folder_name]:
        raise ValueError("Backup mission-folder set does not match the manifest.")
    backup_folder = _assert_contained(root, backup_dir / "mission_folder" / folder_name, label="Backed-up mission folder")
    if _tree_snapshot(backup_folder) != preimage.get("folder"):
        raise ValueError("Backed-up mission folder no longer matches its recorded hashes.")
    expected_root_kmzs = preimage.get("root_kmzs") or {}
    if not isinstance(expected_root_kmzs, dict):
        raise ValueError("Backup root-KMZ evidence is invalid.")
    actual_root_dir = backup_dir / "root_kmz"
    if actual_root_dir.exists():
        actual_root_dir = _assert_contained(root, actual_root_dir, label="Backup root-KMZ directory")
    actual_names = sorted(path.name for path in actual_root_dir.iterdir()) if actual_root_dir.exists() else []
    if actual_names != sorted(expected_root_kmzs):
        raise ValueError("Backed-up root KMZ set does not match the manifest.")
    for name, expected in expected_root_kmzs.items():
        if Path(name).name != name:
            raise ValueError("Backup manifest contains an unsafe root KMZ name.")
        item = _assert_contained(root, actual_root_dir / name, label="Backed-up root KMZ")
        if sha256_file(item) != expected.get("sha256") or item.stat().st_size != expected.get("size_bytes"):
            raise ValueError(f"Backed-up root KMZ failed validation: {name}")
    preview_expected = preimage.get("preview") or {}
    preview_backup = backup_dir / "map_preview" / mission_id
    if bool(preview_expected.get("present")):
        map_preview_root = _assert_contained(root, backup_dir / "map_preview", label="Backup preview-cache directory")
        if sorted(item.name for item in map_preview_root.iterdir()) != [mission_id]:
            raise ValueError("Backup preview-cache set does not match the manifest.")
        preview_backup = _assert_contained(root, preview_backup, label="Backed-up preview cache")
        if _tree_snapshot(preview_backup) != preview_expected.get("tree"):
            raise ValueError("Backed-up preview cache no longer matches its recorded hashes.")
    elif preview_backup.exists():
        raise ValueError("Backup contains an unexpected preview cache.")
    return manifest


def _restored_matches(root: Path, manifest: dict[str, Any]) -> bool:
    preimage = dict(manifest["preimage"])
    folder = root / str(manifest["folder_name"])
    if not folder.is_dir() or _is_linklike(folder) or _tree_snapshot(folder) != preimage.get("folder"):
        return False
    expected_root_kmzs = preimage.get("root_kmzs") or {}
    for name, expected in expected_root_kmzs.items():
        item = root / name
        if not item.is_file() or _is_linklike(item) or sha256_file(item) != expected.get("sha256"):
            return False
    preview_expected = preimage.get("preview") or {}
    preview = root / "map_preview" / str(manifest["mission_id"])
    if bool(preview_expected.get("present")):
        return preview.is_dir() and not _is_linklike(preview) and _tree_snapshot(preview) == preview_expected.get("tree")
    return not preview.exists()


def _create_addition_receipt(
    root: Path,
    template: dict[str, Any] | None,
    preimage: dict[str, Any],
    added_missions: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    backup_root = root / BACKUP_DIR_NAME
    if backup_root.exists() and (_is_linklike(backup_root) or not backup_root.is_dir()):
        raise ValueError("DJI rollback-receipt location is not a safe directory.")
    backup_root.mkdir(parents=True, exist_ok=True)
    _assert_contained(root, backup_root, label="DJI rollback-receipt directory")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    receipt_dir = backup_root / f"{timestamp}-addition-{uuid.uuid4().hex}"
    receipt_dir.mkdir(mode=0o700)
    try:
        entries: list[dict[str, Any]] = []
        for item in added_missions:
            mission_id = str(item["mission_id"])
            folder = _assert_contained(root, root / mission_id, label="Added mission folder")
            root_kmz = _assert_contained(root, root / f"{mission_id}.kmz", label="Added root-level KMZ")
            entries.append(
                {
                    "segment": int(item["segment"]),
                    "mission_id": mission_id,
                    "folder_name": mission_id,
                    "kmz_name": f"{mission_id}.kmz",
                    "generated_sha256": str(item["generated"]["sha256"]),
                    "folder": _tree_snapshot(folder),
                    "root_kmz": {
                        "sha256": sha256_file(root_kmz),
                        "size_bytes": root_kmz.stat().st_size,
                    },
                }
            )
        manifest = {
            "schema": ADDITION_BACKUP_SCHEMA,
            "created_at": _utc_now(),
            "root": str(root.resolve(strict=True)),
            "template_folder_name": str(template["folder_name"]) if template is not None else None,
            "preimage_sha256": str(preimage.get("preimage_sha256") or ""),
            "entries": entries,
        }
        manifest["record_sha256"] = _sha256_bytes(_canonical_json(manifest))
        _write_json(receipt_dir / BACKUP_MANIFEST_NAME, manifest)
        _validate_addition_receipt(root, receipt_dir)
        return receipt_dir, manifest
    except Exception:
        shutil.rmtree(receipt_dir, ignore_errors=True)
        raise


def _validate_addition_receipt(root: Path, receipt_dir: Path) -> dict[str, Any]:
    root = root.resolve(strict=True)
    receipt_dir = _assert_contained(root, receipt_dir, label="DJI addition rollback receipt")
    if receipt_dir.parent != root / BACKUP_DIR_NAME:
        raise ValueError("Addition receipt is not inside this waypoint root's managed rollback directory.")
    manifest_path = _assert_contained(root, receipt_dir / BACKUP_MANIFEST_NAME, label="Addition receipt manifest")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Addition rollback receipt is missing or unreadable.") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != ADDITION_BACKUP_SCHEMA:
        raise ValueError("Addition rollback receipt schema is invalid.")
    if manifest.get("root") != str(root):
        raise ValueError("Addition rollback receipt belongs to a different waypoint root.")
    recorded_hash = str(manifest.get("record_sha256") or "")
    unhashed = dict(manifest)
    unhashed.pop("record_sha256", None)
    if recorded_hash != _sha256_bytes(_canonical_json(unhashed)):
        raise ValueError("Addition rollback receipt failed its integrity check.")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Addition rollback receipt has no created missions.")
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Addition rollback receipt entry is invalid.")
        mission_id = str(entry.get("mission_id") or "")
        try:
            canonical = str(uuid.UUID(mission_id)).upper()
        except (ValueError, AttributeError) as exc:
            raise ValueError("Addition rollback receipt contains an unsafe mission ID.") from exc
        if (
            mission_id != canonical
            or entry.get("folder_name") != mission_id
            or entry.get("kmz_name") != f"{mission_id}.kmz"
            or mission_id in seen
        ):
            raise ValueError("Addition rollback receipt contains inconsistent mission identities.")
        seen.add(mission_id)
    allowed_top_level = {BACKUP_MANIFEST_NAME, "install_report.json", "removed"}
    unexpected = {item.name for item in receipt_dir.iterdir()} - allowed_top_level
    if unexpected:
        raise ValueError("Addition rollback receipt contains unexpected entries: " + ", ".join(sorted(unexpected)))
    return manifest


def _rollback_added_missions_locked(root: Path, receipt_dir: Path) -> dict[str, Any]:
    manifest = _validate_addition_receipt(root, receipt_dir)
    entries = list(manifest["entries"])
    for entry in entries:
        mission_id = str(entry["mission_id"])
        folder = _assert_contained(root, root / mission_id, label="Added mission folder")
        root_kmz = _assert_contained(root, root / str(entry["kmz_name"]), label="Added root-level KMZ")
        preview = root / "map_preview" / mission_id
        if preview.exists():
            raise ValueError(
                f"DJI Fly created or changed preview data for {mission_id}; automatic rollback was refused to avoid deleting post-install phone data."
            )
        if _tree_snapshot(folder) != entry.get("folder"):
            raise ValueError(f"Added mission {mission_id} changed after installation; automatic rollback was refused.")
        expected_root = entry.get("root_kmz") or {}
        if (
            sha256_file(root_kmz) != expected_root.get("sha256")
            or root_kmz.stat().st_size != expected_root.get("size_bytes")
        ):
            raise ValueError(f"Root-level KMZ for added mission {mission_id} changed after installation.")

    removed_root = receipt_dir / "removed"
    if removed_root.exists():
        raise ValueError("This addition receipt was already rolled back or contains an incomplete rollback.")
    (removed_root / "mission_folders").mkdir(parents=True)
    (removed_root / "root_kmz").mkdir()
    moved: list[tuple[Path, Path]] = []
    try:
        for entry in entries:
            mission_id = str(entry["mission_id"])
            for source, target in (
                (root / mission_id, removed_root / "mission_folders" / mission_id),
                (root / str(entry["kmz_name"]), removed_root / "root_kmz" / str(entry["kmz_name"])),
            ):
                os.replace(source, target)
                moved.append((source, target))
        if any((root / str(entry["mission_id"])).exists() for entry in entries) or any(
            (root / str(entry["kmz_name"])).exists() for entry in entries
        ):
            raise RuntimeError("Added mission rollback did not remove every published path.")
    except Exception:
        for source, target in reversed(moved):
            if target.exists() and not source.exists():
                os.replace(target, source)
        shutil.rmtree(removed_root, ignore_errors=True)
        raise
    return {
        "ok": True,
        "rollback_supported": True,
        "rollback_verified": True,
        "root": str(root),
        "backup_dir": str(receipt_dir),
        "removed": [
            str(root / str(entry["mission_id"]))
            for entry in entries
        ] + [
            str(root / str(entry["kmz_name"]))
            for entry in entries
        ],
        "recoverable_removed_copy": str(removed_root),
    }


def _restore_backup_locked(root: Path, backup: Path) -> dict[str, Any]:
    manifest = _validate_backup_manifest(root, backup)
    folder_name = str(manifest["folder_name"])
    mission_id = str(manifest["mission_id"])
    preview_expected = (manifest["preimage"].get("preview") or {}).get("present")
    preview_target = root / "map_preview" / mission_id
    if not preview_expected and preview_target.exists():
        raise ValueError("Current preview cache exists although the backup records none; refusing to delete unplanned data.")
    mission_target = root / folder_name
    if _is_linklike(mission_target):
        raise ValueError("Current mission folder is a symbolic link; rollback was refused.")
    for name in (manifest["preimage"].get("root_kmzs") or {}):
        if _is_linklike(root / name):
            raise ValueError("Current root KMZ is a symbolic link; rollback was refused.")
    if _is_linklike(preview_target):
        raise ValueError("Current preview cache is a symbolic link; rollback was refused.")
    _copytree_replace(backup / "mission_folder" / folder_name, mission_target)
    for name in (manifest["preimage"].get("root_kmzs") or {}):
        source = backup / "root_kmz" / name
        target = root / name
        staging = target.with_name(f".{target.name}.restore-{uuid.uuid4().hex}")
        try:
            shutil.copy2(source, staging)
            os.replace(staging, target)
        finally:
            staging.unlink(missing_ok=True)
    if preview_expected:
        preview_target.parent.mkdir(parents=True, exist_ok=True)
        _copytree_replace(backup / "map_preview" / mission_id, preview_target)
    verified = _restored_matches(root, manifest)
    if not verified:
        raise RuntimeError("Rollback completed writes but verification did not match the recorded preimage.")
    return {
        "ok": True,
        "rollback_supported": True,
        "rollback_verified": True,
        "root": str(root),
        "backup_dir": str(backup),
        "restored": [str(root / folder_name)]
        + [str(root / name) for name in (manifest["preimage"].get("root_kmzs") or {})]
        + ([str(preview_target)] if preview_expected else []),
    }


def rollback_install_backup(waypoint_root: str | Path, backup_dir: str | Path) -> dict[str, Any]:
    root = coerce_waypoint_root(waypoint_root)
    try:
        backup = Path(backup_dir).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        return {
            "ok": False,
            "rollback_supported": True,
            "rollback_verified": False,
            "root": str(root),
            "backup_dir": str(backup_dir),
            "error": f"Backup directory is unavailable: {exc}",
        }
    with _root_transaction_lock(root):
        try:
            manifest_path = _assert_contained(root, backup / BACKUP_MANIFEST_NAME, label="Backup manifest")
            manifest_header = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest_header, dict) and manifest_header.get("schema") == ADDITION_BACKUP_SCHEMA:
                return _rollback_added_missions_locked(root, backup)
            return _restore_backup_locked(root, backup)
        except Exception as exc:
            return {
                "ok": False,
                "rollback_supported": True,
                "rollback_verified": False,
                "root": str(root),
                "backup_dir": str(backup),
                "error": str(exc),
            }


def _verify_installed(
    root: Path,
    placeholder: dict[str, Any],
    generated_stats: dict[str, Any],
    mission: MissionPlan,
    profile: CompatibilityProfile,
    capability_hashes_before: dict[str, str],
) -> dict[str, Any]:
    folder_kmz = Path(str(placeholder["kmz_path"]))
    installed = _kmz_stats(folder_kmz)
    temp_errors: list[str] = []
    with tempfile.NamedTemporaryFile(suffix=".kmz") as tmp:
        tmp.write(folder_kmz.read_bytes())
        tmp.flush()
        temp_errors = verify_kmz_structure(tmp.name)
    command_audit = audit_mission_commands(folder_kmz.read_bytes(), mission)
    capability_hashes_after = {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted((root / "capability").glob("*.json"))
        if path.is_file()
    } if (root / "capability").exists() else {}
    photo_indices = _mission_photo_indices(mission, profile)
    shot_snap_path = Path(str(placeholder["folder_path"])) / "image" / "ShotSnap.json"
    shot_snap_ok = True
    if photo_indices:
        shot_snap_ok = shot_snap_path.exists()
        if shot_snap_ok:
            try:
                snap = json.loads(shot_snap_path.read_text(encoding="utf-8"))
                shot_snap_ok = isinstance(snap.get("WAY_POINT"), dict) and len(snap.get("WAY_POINT", {})) == len(photo_indices)
            except Exception:
                shot_snap_ok = False
    checks = {
        "folder_kmz_hash_match": installed["sha256"] == generated_stats["sha256"],
        "root_kmz_hashes_match": all(
            Path(str(path)).exists() and sha256_file(Path(str(path))) == generated_stats["sha256"]
            for path in placeholder.get("root_kmz_paths", [])
        ),
        "waypoint_count_match": installed["waypoint_count"] == generated_stats["waypoint_count"],
        "action_count_match": installed["action_count"] == generated_stats["action_count"],
        "take_photo_count_match": installed["take_photo_count"] == generated_stats["take_photo_count"],
        "gimbal_rotate_count_match": installed["gimbal_rotate_count"] == generated_stats["gimbal_rotate_count"],
        "take_photo_present": not photo_indices or bool(installed["has_take_photo"]),
        "gimbal_pitch_target_present": not photo_indices
        or not generated_stats.get("gimbal_pitch_deg")
        or all(value in installed.get("gimbal_pitch_deg", []) for value in generated_stats.get("gimbal_pitch_deg", [])),
        "command_audit_blocking_ok": bool(command_audit.get("blocking_ok")),
        "shot_snap_ready": shot_snap_ok,
        "capability_json_unchanged": capability_hashes_before == capability_hashes_after,
        "kmz_structure_valid": not temp_errors,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "kmz_structure_errors": temp_errors,
        "installed": installed,
        "expected": generated_stats,
        "command_audit": command_audit,
    }


def _replace_exact_json_identity(data: Any, replacements: dict[str, str]) -> tuple[Any, bool]:
    if isinstance(data, dict):
        changed = False
        updated: dict[Any, Any] = {}
        for key, value in data.items():
            new_key = replacements.get(key, key) if isinstance(key, str) else key
            new_value, value_changed = _replace_exact_json_identity(value, replacements)
            changed = changed or new_key != key or value_changed
            updated[new_key] = new_value
        return updated, changed
    if isinstance(data, list):
        changed = False
        updated_list = []
        for value in data:
            new_value, value_changed = _replace_exact_json_identity(value, replacements)
            changed = changed or value_changed
            updated_list.append(new_value)
        return updated_list, changed
    if isinstance(data, str):
        updated = data
        for previous, replacement in replacements.items():
            if previous:
                updated = updated.replace(previous, replacement)
        if updated != data:
            return updated, True
    return data, False


def _retarget_cloned_json_companions(
    folder: Path,
    *,
    previous_folder_name: str,
    previous_mission_id: str,
    previous_kmz_name: str,
    mission_id: str,
) -> list[str]:
    replacements = {
        previous_folder_name: mission_id,
        previous_mission_id: mission_id,
        previous_kmz_name: f"{mission_id}.kmz",
    }
    updated: list[str] = []
    shot_snap = folder / "image" / "ShotSnap.json"
    for path in sorted(folder.rglob("*.json")):
        if path == shot_snap or _is_linklike(path):
            continue
        try:
            parsed = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cloned DJI companion JSON is unreadable: {path.relative_to(folder)}") from exc
        retargeted, changed = _replace_exact_json_identity(parsed, replacements)
        if changed:
            _write_json(path, retargeted)
            updated.append(str(path))
    return updated


def apply_add_mission_set(
    waypoint_root: str | Path,
    missions: list[MissionPlan],
    profile: CompatibilityProfile,
    mission_set: dict[str, Any],
    *,
    template_selector: str | None = None,
    planned_mission_ids: list[str] | None = None,
    expected_preimage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(expected_preimage, dict) or expected_preimage.get("schema") != ADDITION_PREIMAGE_SCHEMA:
        return {
            "ok": False,
            "mode": "apply",
            "install_mode": "add_mission_set",
            "error": "A current mission-set import preview is required before DJI Fly files can be changed.",
            "errors": ["Preview the automatic import again, then apply that exact content-bound plan."],
            "states": {
                "device_not_found": False,
                "waypoint_folder_found": False,
                "placeholder_selected": False,
                "backup_created": False,
                "mission_installed": False,
                "verification_passed": False,
                "manual_check_required": True,
            },
        }
    try:
        mission_ids = _validated_new_mission_ids(planned_mission_ids, len(missions))
    except ValueError as exc:
        return {
            "ok": False,
            "mode": "apply",
            "install_mode": "add_mission_set",
            "error": str(exc),
            "states": {
                "device_not_found": False,
                "waypoint_folder_found": False,
                "placeholder_selected": False,
                "backup_created": False,
                "mission_installed": False,
                "verification_passed": False,
                "manual_check_required": True,
            },
        }
    root = coerce_waypoint_root(waypoint_root)
    with _root_transaction_lock(root):
        dry = plan_add_mission_set(
            waypoint_root,
            missions,
            profile,
            mission_set,
            template_selector=template_selector,
            planned_mission_ids=mission_ids,
        )
        if not dry.get("ok"):
            return dry
        current_preimage = dry.get("preconditions") or {}
        if not preimages_match(current_preimage, expected_preimage):
            return {
                "ok": False,
                "mode": "apply",
                "install_mode": "add_mission_set",
                "error": "DJI Fly mission data changed after preview; no files were modified.",
                "errors": ["Preview the automatic import again to bind the current template and target identities."],
                "precondition_failed": True,
                "expected_preimage_sha256": expected_preimage.get("preimage_sha256"),
                "actual_preimage_sha256": current_preimage.get("preimage_sha256"),
                "states": {
                    "device_not_found": False,
                    "waypoint_folder_found": True,
                    "placeholder_selected": True,
                    "backup_created": False,
                    "mission_installed": False,
                    "verification_passed": False,
                    "manual_check_required": True,
                },
            }

        template = dry.get("template")
        template_folder = (
            _assert_contained(
                root,
                Path(str(template["folder_path"])),
                label="DJI companion-file template folder",
            )
            if template is not None
            else None
        )
        generated_bytes = [build_kmz_bytes(mission, profile) for mission in missions]
        additions = list(dry["planned_missions"])
        capability_hashes_before = dict(dry["root"].get("capability_hashes", {}))
        staging_paths: list[Path] = []
        created_paths: list[Path] = []
        receipt_dir: Path | None = None
        verification_reports: list[dict[str, Any]] = []
        updated_companions: list[str] = []
        try:
            for mission, mission_id, kmz_bytes, addition in zip(
                missions,
                mission_ids,
                generated_bytes,
                additions,
            ):
                target_folder = root / mission_id
                target_root_kmz = root / f"{mission_id}.kmz"
                _assert_contained(root, target_folder, label="New mission folder", must_exist=False)
                _assert_contained(root, target_root_kmz, label="New root-level KMZ", must_exist=False)
                if target_folder.exists() or target_root_kmz.exists():
                    raise RuntimeError(f"New DJI mission identity appeared during apply: {mission_id}")

                staging = root / f".dronestrata-add-{mission_id}-{uuid.uuid4().hex}"
                _assert_contained(root, staging, label="Mission addition staging folder", must_exist=False)
                if template_folder is not None:
                    shutil.copytree(template_folder, staging)
                else:
                    (staging / "image").mkdir(parents=True)
                staging_paths.append(staging)
                for old_kmz in staging.glob("*.kmz"):
                    if _is_linklike(old_kmz):
                        raise ValueError("DJI template contains a linked KMZ and cannot be cloned safely.")
                    old_kmz.unlink()
                folder_kmz = staging / f"{mission_id}.kmz"
                _write_bytes(folder_kmz, kmz_bytes)

                staged_companions = (
                    _retarget_cloned_json_companions(
                        staging,
                        previous_folder_name=str(template["folder_name"]),
                        previous_mission_id=str(template["mission_id"]),
                        previous_kmz_name=str(template["kmz_name"]),
                        mission_id=mission_id,
                    )
                    if template is not None
                    else []
                )
                shot_snap = staging / "image" / "ShotSnap.json"
                if _mission_photo_indices(mission, profile):
                    _write_json(shot_snap, _shot_snap_json(mission, profile))
                else:
                    shot_snap.unlink(missing_ok=True)
                if template is not None:
                    staged_companions.extend(
                        _regenerate_known_manifests(
                            staging,
                            folder_kmz.name,
                            str(addition["generated"]["sha256"]),
                            previous_kmz_name=str(template["kmz_name"]),
                        )
                    )

                os.replace(staging, target_folder)
                staging_paths.remove(staging)
                created_paths.append(target_folder)
                updated_companions.extend(
                    str(target_folder / Path(path).relative_to(staging))
                    for path in staged_companions
                )
                _write_bytes(target_root_kmz, kmz_bytes)
                created_paths.append(target_root_kmz)

                installed_descriptor = {
                    "folder_path": str(target_folder),
                    "kmz_path": str(target_folder / f"{mission_id}.kmz"),
                    "root_kmz_paths": [str(target_root_kmz)],
                }
                verification = _verify_installed(
                    root,
                    installed_descriptor,
                    addition["generated"],
                    mission,
                    profile,
                    capability_hashes_before,
                )
                if not verification["ok"]:
                    raise RuntimeError(f"Post-install verification failed for mission segment {addition['segment']}.")
                verification_reports.append(verification)

            receipt_dir, _receipt = _create_addition_receipt(
                root,
                template,
                current_preimage,
                additions,
            )
            manifest_path = receipt_dir / BACKUP_MANIFEST_NAME
            aggregate_checks = {
                "mission_count_match": len(verification_reports) == len(missions),
                "every_segment_verified": all(report.get("ok") for report in verification_reports),
                "capability_json_unchanged": all(
                    (report.get("checks") or {}).get("capability_json_unchanged")
                    for report in verification_reports
                ),
                "template_unchanged": (
                    preimages_match(
                        _portable_preimage(_preimage_snapshot(root, template)),
                        (current_preimage.get("template") or {}),
                    )
                    if template is not None
                    else current_preimage.get("template") is None
                ),
            }
            verification = {
                "ok": all(aggregate_checks.values()),
                "checks": aggregate_checks,
                "segments": verification_reports,
            }
            if not verification["ok"]:
                raise RuntimeError("Aggregate mission-set verification failed.")
            report = {
                "ok": True,
                "mode": "apply",
                "install_mode": "add_mission_set",
                "backup_dir": str(receipt_dir),
                "backup_manifest": str(manifest_path),
                "backup_manifest_sha256": sha256_file(manifest_path),
                "rollback_supported": True,
                "root": str(root),
                "placeholder": template,
                "template": template,
                "mission_set": dict(mission_set),
                "mission_set_validation": dry["mission_set_validation"],
                "planned_mission_ids": mission_ids,
                "added_missions": additions,
                "actions": dry["actions"],
                "updated_companions": updated_companions,
                "verification": verification,
                "states": {
                    "device_not_found": False,
                    "waypoint_folder_found": True,
                    "placeholder_selected": True,
                    "backup_created": True,
                    "mission_installed": True,
                    "verification_passed": True,
                    "manual_check_required": True,
                },
                "plain_language": [
                    (
                        f"Added and reopened {len(additions)} numbered DJI mission entries without modifying template {template['folder_name']}."
                        if template is not None
                        else f"Created and reopened {len(additions)} numbered DJI mission entries from a fresh minimal folder structure."
                    ),
                    f"Verified {dry['mission_set_validation']['executed_photo_action_count']} Take Photo actions across the mission set.",
                    f"Created a content-bound rollback receipt: {receipt_dir}",
                    "Open DJI Fly, confirm every numbered mission is visible, and fly the parts in order.",
                ],
            }
            _write_json(receipt_dir / "install_report.json", report)
            return report
        except Exception as exc:
            for staging in staging_paths:
                shutil.rmtree(staging, ignore_errors=True)
            cleanup_errors: list[str] = []
            for path in reversed(created_paths):
                try:
                    if path.is_dir() and not _is_linklike(path):
                        shutil.rmtree(path)
                    elif path.exists() and not _is_linklike(path):
                        path.unlink()
                except Exception as cleanup_exc:
                    cleanup_errors.append(f"{path}: {cleanup_exc}")
            if receipt_dir is not None:
                shutil.rmtree(receipt_dir, ignore_errors=True)
            remaining = [str(path) for path in created_paths if path.exists()]
            return {
                "ok": False,
                "mode": "apply",
                "install_mode": "add_mission_set",
                "error": str(exc),
                "errors": cleanup_errors,
                "rolled_back": not remaining,
                "rollback": {
                    "ok": not remaining,
                    "rollback_supported": True,
                    "rollback_verified": not remaining,
                    "remaining_paths": remaining,
                    "errors": cleanup_errors,
                },
                "backup_dir": None,
                "states": {
                    "device_not_found": False,
                    "waypoint_folder_found": True,
                    "placeholder_selected": True,
                    "backup_created": False,
                    "mission_installed": False,
                    "verification_passed": False,
                    "manual_check_required": True,
                },
            }


def apply_install(
    waypoint_root: str | Path,
    mission: MissionPlan,
    profile: CompatibilityProfile,
    *,
    placeholder_selector: str | None = None,
    expected_preimage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(expected_preimage, dict) or expected_preimage.get("schema") != PREIMAGE_SCHEMA:
        return {
            "ok": False,
            "mode": "apply",
            "error": "A current preview plan is required before DJI Fly files can be changed.",
            "errors": ["Preview the install again, then apply that exact content-bound plan."],
            "states": {
                "device_not_found": False,
                "waypoint_folder_found": False,
                "placeholder_selected": False,
                "backup_created": False,
                "mission_installed": False,
                "verification_passed": False,
                "manual_check_required": True,
            },
        }
    root = coerce_waypoint_root(waypoint_root)
    with _root_transaction_lock(root):
        dry = plan_install(waypoint_root, mission, profile, placeholder_selector=placeholder_selector)
        if not dry.get("ok"):
            return dry
        current_preimage = dry.get("preconditions") or {}
        if not preimages_match(current_preimage, expected_preimage):
            return {
                "ok": False,
                "mode": "apply",
                "error": "DJI Fly placeholder data changed after preview; no files were modified.",
                "errors": ["Preview the install again to review the new placeholder and file hashes."],
                "precondition_failed": True,
                "expected_preimage_sha256": expected_preimage.get("preimage_sha256"),
                "actual_preimage_sha256": current_preimage.get("preimage_sha256"),
                "states": {
                    "device_not_found": False,
                    "waypoint_folder_found": True,
                    "placeholder_selected": True,
                    "backup_created": False,
                    "mission_installed": False,
                    "verification_passed": False,
                    "manual_check_required": True,
                },
            }
        placeholder = dry["placeholder"]
        folder = _assert_contained(root, Path(str(placeholder["folder_path"])), label="Placeholder mission folder")
        folder_kmz = _assert_contained(root, Path(str(placeholder["kmz_path"])), label="Placeholder mission KMZ")
        generated = build_kmz_bytes(mission, profile)
        generated_stats = dry["generated"]
        capability_hashes_before = dict(dry["root"].get("capability_hashes", {}))
        backup_dir: Path | None = None
        mutations_started = False
        try:
            backup_dir, _manifest = _create_backup(root, placeholder, current_preimage)
            mutations_started = True
            preview = root / "map_preview" / str(placeholder["mission_id"])
            if preview.exists():
                _assert_contained(root, preview, label="Placeholder preview cache")
                shutil.rmtree(preview)

            _write_bytes(folder_kmz, generated)
            for root_kmz_raw in placeholder.get("root_kmz_paths", []):
                root_kmz = _assert_contained(root, Path(str(root_kmz_raw)), label="Root-level placeholder KMZ")
                _write_bytes(root_kmz, generated)

            if _mission_photo_indices(mission, profile):
                shot_snap = folder / "image" / "ShotSnap.json"
                _assert_contained(root, shot_snap, label="ShotSnap metadata", must_exist=False)
                _write_json(shot_snap, _shot_snap_json(mission, profile))

            updated_manifests = _regenerate_known_manifests(folder, folder_kmz.name, str(generated_stats["sha256"]))
            verification = _verify_installed(root, placeholder, generated_stats, mission, profile, capability_hashes_before)
            if not verification["ok"]:
                raise RuntimeError("Post-install verification failed.")

            manifest_path = backup_dir / BACKUP_MANIFEST_NAME
            report = {
                "ok": True,
                "mode": "apply",
                "backup_dir": str(backup_dir),
                "backup_manifest": str(manifest_path),
                "backup_manifest_sha256": sha256_file(manifest_path),
                "rollback_supported": True,
                "root": str(root),
                "placeholder": placeholder,
                "generated": generated_stats,
                "actions": dry["actions"],
                "updated_manifests": updated_manifests,
                "verification": verification,
                "states": {
                    "device_not_found": False,
                    "waypoint_folder_found": True,
                    "placeholder_selected": True,
                    "backup_created": True,
                    "mission_installed": True,
                    "verification_passed": True,
                    "manual_check_required": True,
                },
                "plain_language": [
                    f"Backup created and hash-verified: {backup_dir}",
                    f"Installed generated mission into {folder.name}/{folder_kmz.name}.",
                    f"Verified {generated_stats['waypoint_count']} waypoints and {generated_stats['take_photo_count']} Take Photo actions after reopening the destination KMZ.",
                    "Manual check is still required in DJI Fly before flight.",
                ],
            }
            _write_json(backup_dir / "install_report.json", report)
            return report
        except Exception as exc:
            rollback: dict[str, Any] | None = None
            if mutations_started and backup_dir is not None:
                try:
                    rollback = _restore_backup_locked(root, backup_dir)
                except Exception as rollback_exc:
                    rollback = {
                        "ok": False,
                        "rollback_supported": True,
                        "rollback_verified": False,
                        "error": str(rollback_exc),
                    }
            return {
                "ok": False,
                "mode": "apply",
                "error": str(exc),
                "rolled_back": bool(rollback and rollback.get("rollback_verified")),
                "rollback": rollback,
                "backup_dir": str(backup_dir) if backup_dir else None,
                "states": {
                    "device_not_found": False,
                    "waypoint_folder_found": True,
                    "placeholder_selected": True,
                    "backup_created": bool(backup_dir and backup_dir.exists()),
                    "mission_installed": False,
                    "verification_passed": False,
                    "manual_check_required": True,
                },
            }
