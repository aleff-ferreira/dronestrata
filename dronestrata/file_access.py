# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from email.message import Message
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable

from .paths import OP_LOG_DIR, RUNTIME_ROOT, WORKSPACE_ROOT
from .safe_ops import OperationLog, utc_now


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".dng", ".tif", ".tiff", ".png"}
WAYPOINT_EXTENSIONS = {".kmz", ".wpml", ".json"}
OUTPUT_EXTENSIONS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".json", ".html", ".txt", ".log"}


@dataclass
class UploadItem:
    filename: str
    stream: BinaryIO | None = None
    temporary_path: Path | None = None


def _close_upload_item(item: UploadItem) -> None:
    if item.stream is not None:
        try:
            item.stream.close()
        except Exception:
            pass
    if item.temporary_path is not None:
        item.temporary_path.unlink(missing_ok=True)


def _kind_extensions(kind: str) -> set[str]:
    if kind == "photos":
        return IMAGE_EXTENSIONS
    if kind == "waypoints":
        return WAYPOINT_EXTENSIONS
    if kind == "outputs":
        return OUTPUT_EXTENSIONS
    return set()


def _resolve_path(value: str | os.PathLike[str] | None) -> Path:
    if not value:
        return WORKSPACE_ROOT
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = WORKSPACE_ROOT / path
    return path.resolve(strict=False)


def _safe_relative_path(filename: str) -> Path:
    raw = (filename or "uploaded").replace("\\", "/").strip()
    parsed = PurePosixPath(raw)
    parts = [part for part in parsed.parts if part not in {"", ".", "/"}]
    if not parts or any(part == ".." for part in parts) or parsed.is_absolute():
        parts = [Path(raw).name or "uploaded"]
    cleaned = [part.replace("\x00", "").strip() or "uploaded" for part in parts]
    return Path(*cleaned)


def _entry_kind(path: Path) -> str:
    lower_name = path.name.lower()
    suffix = path.suffix.lower()
    if path.is_dir():
        if lower_name == "dcim" or lower_name.startswith("dji_"):
            return "photos"
        if "waypoint" in lower_name or lower_name == "kmztemp":
            return "waypoints"
        if lower_name in {"runs", "exports", "output", "outputs"}:
            return "outputs"
        return "folder"
    if suffix in IMAGE_EXTENSIONS:
        return "photo"
    if suffix in WAYPOINT_EXTENSIONS:
        return "waypoint_file"
    if suffix in OUTPUT_EXTENSIONS:
        return "output_file"
    return "file"


def _matches_kind(path: Path, kind: str) -> bool:
    if kind in {"", "any"}:
        return True
    if path.is_dir():
        return True
    return path.suffix.lower() in _kind_extensions(kind)


def _image_directory_summary(root: Path) -> list[dict[str, Any]]:
    directories: dict[Path, int] = {}
    for item in root.rglob("*"):
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            directories[item.parent] = directories.get(item.parent, 0) + 1
    return [
        {"path": str(path), "image_count": count}
        for path, count in sorted(directories.items(), key=lambda pair: (-pair[1], -len(pair[0].parts), str(pair[0])))
    ]


class FileAccessService:
    """Read-only server-side browsing plus tracked browser uploads."""

    def __init__(self, upload_root: str | Path = OP_LOG_DIR / "uploads", log: OperationLog | None = None) -> None:
        self.upload_root = Path(upload_root)
        self.log = log or OperationLog()
        self.upload_root.mkdir(parents=True, exist_ok=True)
        self.upload_root.chmod(0o700)

    def locations(self) -> dict[str, Any]:
        candidates: list[tuple[str, Path, str, str]] = [
            ("Project workspace", WORKSPACE_ROOT, "Repository and generated dronestrata files on the server.", "any"),
            ("DroneStrata storage", RUNTIME_ROOT, "Managed projects, uploads, and map outputs.", "any"),
            ("Reference files", WORKSPACE_ROOT / "references", "Copied RC waypoint, DCIM, and MISC reference folders.", "any"),
            ("Reference photos", WORKSPACE_ROOT / "references" / "DCIM", "Photo folders copied from the drone.", "photos"),
            ("Reference waypoints", WORKSPACE_ROOT / "references" / "waypoint", "Waypoint folders copied from the RC.", "waypoints"),
            ("Browser uploads", self.upload_root, "Files uploaded through this UI for remote or WSL runs.", "any"),
            ("Home folder", Path.home(), "Files available to the dronestrata server user.", "any"),
            ("Linux media mounts", Path("/media"), "USB, Android, and SD-card mounts on many Linux systems.", "any"),
            ("Runtime media mounts", Path("/run/media"), "User media mounts on some Linux desktops.", "any"),
            ("WSL Windows drives", Path("/mnt"), "Windows drives exposed inside WSL, such as /mnt/c.", "any"),
        ]
        wsl_drives = sorted(Path("/mnt").glob("*"))[:8] if Path("/mnt").exists() else []
        for drive in wsl_drives:
            if drive.is_dir():
                candidates.append((f"WSL drive {drive.name.upper()}", drive, "Windows drive visible to WSL.", "any"))

        seen: set[Path] = set()
        roots: list[dict[str, Any]] = []
        for label, path, description, kind in candidates:
            resolved = path.resolve(strict=False)
            if resolved in seen or not resolved.exists() or not resolved.is_dir():
                continue
            seen.add(resolved)
            roots.append(
                {
                    "label": label,
                    "path": str(resolved),
                    "description": description,
                    "kind": kind,
                    "writable": os.access(resolved, os.W_OK),
                }
            )
        return {
            "roots": roots,
            "upload_root": str(self.upload_root.resolve(strict=False)),
            "help": "Browse server paths for mounted devices or shared folders. Upload from this browser when the files are only on the client machine.",
        }

    def list_directory(self, path: str | os.PathLike[str] | None, *, kind: str = "any", limit: int = 500) -> dict[str, Any]:
        target = _resolve_path(path)
        if not target.exists():
            return {
                "ok": False,
                "path": str(target),
                "kind": kind,
                "entries": [],
                "error": "Path does not exist on the dronestrata server.",
                "locations": self.locations()["roots"],
            }
        if target.is_file():
            target = target.parent
        if not target.is_dir():
            return {"ok": False, "path": str(target), "kind": kind, "entries": [], "error": "Path is not a directory."}

        entries: list[dict[str, Any]] = []
        errors: list[str] = []
        truncated = False
        try:
            children = sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        except OSError as exc:
            return {"ok": False, "path": str(target), "kind": kind, "entries": [], "error": str(exc), "locations": self.locations()["roots"]}

        for child in children:
            if len(entries) >= limit:
                truncated = True
                break
            try:
                if not _matches_kind(child, kind):
                    continue
                stat = child.stat()
                entries.append(
                    {
                        "name": child.name,
                        "path": str(child),
                        "is_dir": child.is_dir(),
                        "size_bytes": None if child.is_dir() else stat.st_size,
                        "modified": int(stat.st_mtime),
                        "kind": _entry_kind(child),
                        "selectable": child.is_dir() or kind in {"any", "outputs"} or _matches_kind(child, kind),
                        "writable": os.access(child, os.W_OK),
                    }
                )
            except OSError as exc:
                errors.append(f"{child.name}: {exc}")

        return {
            "ok": True,
            "path": str(target),
            "parent": str(target.parent) if target.parent != target else None,
            "kind": kind,
            "entries": entries,
            "locations": self.locations()["roots"],
            "can_select_current": True,
            "truncated": truncated,
            "errors": errors[:8],
        }

    def save_uploaded_files(self, role: str, items: Iterable[UploadItem]) -> dict[str, Any]:
        upload_items = list(items)
        safe_role = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (role or "files")) or "files"
        stamp = utc_now().replace(":", "").replace("-", "")
        parent = self.upload_root / safe_role
        parent.mkdir(parents=True, exist_ok=True)
        target = parent / f"{stamp}_{uuid.uuid4().hex[:10]}"
        staging = parent / f".{target.name}.partial"
        staging.mkdir(parents=True, exist_ok=False)

        saved: list[dict[str, Any]] = []
        total = 0
        seen: set[Path] = set()
        try:
            for item in upload_items:
                relative = _safe_relative_path(item.filename)
                if relative in seen:
                    raise ValueError(f"The upload contains the same relative path more than once: {relative}")
                seen.add(relative)
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = item.stream
                opened_source: BinaryIO | None = None
                if source is None and item.temporary_path is not None:
                    opened_source = item.temporary_path.open("rb")
                    source = opened_source
                if source is None:
                    raise ValueError(f"Uploaded file has no readable content: {item.filename}")
                try:
                    with destination.open("xb") as handle:
                        shutil.copyfileobj(source, handle, length=1024 * 1024)
                        handle.flush()
                        os.fsync(handle.fileno())
                finally:
                    if opened_source is not None:
                        opened_source.close()
                size = destination.stat().st_size
                total += size
                saved.append({"name": item.filename, "path": str(target / relative), "size_bytes": size})
                _close_upload_item(item)

            if not saved:
                raise ValueError("No uploaded files were received.")
            os.replace(staging, target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            for item in upload_items:
                _close_upload_item(item)
            raise

        self.log.external_write(
            target,
            "Browser upload saved into dronestrata managed storage.",
            rollback=f"Delete {target} to remove this upload set.",
        )
        result = {
            "ok": True,
            "role": safe_role,
            "path": str(target),
            "file_count": len(saved),
            "total_size_bytes": total,
            "files": saved[:100],
            "truncated_files": max(0, len(saved) - 100),
        }
        if safe_role == "photos":
            image_dirs = _image_directory_summary(target)
            if image_dirs:
                result["usable_path"] = image_dirs[0]["path"]
                result["usable_image_count"] = image_dirs[0]["image_count"]
                result["image_directories"] = image_dirs[:20]
                result["truncated_image_directories"] = max(0, len(image_dirs) - 20)
                if len(image_dirs) > 1:
                    result["warning"] = "Multiple image folders were uploaded. DroneStrata selected the folder with the most photos; choose another folder from Browser uploads if needed."
            else:
                result["usable_path"] = str(target)
                result["usable_image_count"] = 0
                result["warning"] = "The upload completed, but no supported image files were found."
        return result


def parse_multipart_upload(
    rfile: BinaryIO,
    content_type: str,
    content_length: int,
    *,
    spool_max_bytes: int = 32 * 1024 * 1024,
    spool_dir: str | Path | None = None,
    max_header_bytes: int = 64 * 1024,
    max_field_bytes: int = 64 * 1024,
    max_file_bytes: int = 4 * 1024**3,
    max_parts: int = 10_000,
    max_files: int = 10_000,
) -> tuple[dict[str, str], list[UploadItem]]:
    """Stream a multipart/form-data body into text fields and upload items.

    Replaces the ``cgi`` module (removed in Python 3.13). File parts spool to a
    temporary file above ``spool_max_bytes`` so large photo uploads do not sit
    fully in memory.
    """
    header = Message()
    header["Content-Type"] = content_type
    boundary = header.get_param("boundary")
    if not boundary:
        raise ValueError("Multipart upload is missing its boundary parameter.")
    if len(boundary) > 200 or any(ord(character) < 32 for character in boundary):
        raise ValueError("Multipart upload boundary is invalid or too long.")
    delimiter = b"--" + boundary.encode("utf-8")
    spool_root = Path(spool_dir) if spool_dir is not None else Path(tempfile.gettempdir())
    spool_root.mkdir(parents=True, exist_ok=True)

    fields: dict[str, str] = {}
    uploads: list[UploadItem] = []
    remaining = max(0, content_length)
    buffer = bytearray()

    def read_more() -> bool:
        nonlocal remaining
        if remaining <= 0:
            return False
        chunk = rfile.read(min(65536, remaining))
        if not chunk:
            remaining = 0
            return False
        remaining -= len(chunk)
        buffer.extend(chunk)
        return True

    try:
        # Skip a small preamble up to and including the first delimiter.
        while True:
            index = buffer.find(delimiter)
            if index != -1:
                del buffer[: index + len(delimiter)]
                break
            if len(buffer) > max_header_bytes:
                raise ValueError("Multipart preamble exceeds the 64 KiB limit.")
            if not read_more():
                raise ValueError("Multipart body ended before its first boundary.")

        part_count = 0
        while True:
            while len(buffer) < 2 and read_more():
                pass
            if buffer[:2] == b"--":
                break
            if not buffer and remaining <= 0:
                raise ValueError("Multipart body ended before its closing boundary.")
            if buffer[:2] == b"\r\n":
                del buffer[:2]

            part_count += 1
            if part_count > max_parts:
                raise ValueError(f"Multipart upload exceeds the {max_parts} part limit.")
            while True:
                head_end = buffer.find(b"\r\n\r\n")
                if head_end != -1:
                    break
                if len(buffer) > max_header_bytes:
                    raise ValueError("Multipart part headers exceed the 64 KiB limit.")
                if not read_more():
                    raise ValueError("Multipart body ended inside part headers.")
            if head_end > max_header_bytes:
                raise ValueError("Multipart part headers exceed the 64 KiB limit.")
            part_headers = BytesHeaderParser().parsebytes(bytes(buffer[:head_end]))
            del buffer[: head_end + 4]
            name = str(part_headers.get_param("name", header="content-disposition") or "")
            filename = part_headers.get_filename()
            if len(name) > 256 or (filename is not None and len(str(filename)) > 4096):
                raise ValueError("Multipart field name or filename is too long.")
            if filename and len(uploads) >= max_files:
                raise ValueError(f"Multipart upload exceeds the {max_files} file limit.")

            temporary_path: Path | None = None
            if filename:
                handle = tempfile.NamedTemporaryFile(prefix="upload-", suffix=".part", dir=spool_root, delete=False)
                temporary_path = Path(handle.name)
                limit = max_file_bytes
            else:
                handle = tempfile.SpooledTemporaryFile(max_size=min(spool_max_bytes, max_field_bytes))
                limit = max_field_bytes
            part_size = 0
            terminated = False
            try:
                terminator = b"\r\n" + delimiter

                def write_part(data: bytes | bytearray) -> None:
                    nonlocal part_size
                    part_size += len(data)
                    if part_size > limit:
                        label = "file" if filename else "field"
                        raise ValueError(f"Multipart {label} exceeds its {limit}-byte limit.")
                    handle.write(data)

                while True:
                    index = buffer.find(terminator)
                    if index != -1:
                        write_part(buffer[:index])
                        del buffer[: index + len(terminator)]
                        terminated = True
                        break
                    keep = len(terminator) - 1
                    if len(buffer) > keep:
                        write_part(buffer[:-keep])
                        del buffer[:-keep]
                    if not read_more():
                        break
                if not terminated:
                    raise ValueError("Multipart body ended inside a part.")
                handle.flush()
                handle.seek(0)
                if filename:
                    handle.close()
                    uploads.append(UploadItem(filename=str(filename), temporary_path=temporary_path))
                    temporary_path = None
                elif name:
                    if name in fields:
                        raise ValueError(f"Multipart field was provided more than once: {name}")
                    fields[name] = handle.read(max_field_bytes + 1).decode("utf-8", "replace")
                    handle.close()
                else:
                    handle.close()
            finally:
                if not handle.closed:
                    handle.close()
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
        return fields, uploads
    except Exception:
        for upload in uploads:
            _close_upload_item(upload)
        raise
