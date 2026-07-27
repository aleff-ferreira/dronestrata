# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import OP_LOG_DIR, RUNTIME_ROOT, WORKSPACE_ROOT


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class OperationEvent:
    timestamp: str
    event: str
    authority: str
    message: str
    details: dict[str, Any]


class OperationLog:
    """Append-only local log for external writes and rollback notes."""

    # One lock for all instances: several services share the same log file.
    _write_lock = threading.Lock()

    def __init__(self, log_dir: str | Path = OP_LOG_DIR) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.log_dir.chmod(0o700)
        except OSError:
            pass
        self.path = self.log_dir / "operation_log.jsonl"

    def record(self, event: str, message: str, **details: Any) -> OperationEvent:
        item = OperationEvent(
            timestamp=utc_now(),
            event=event,
            authority="local-operator-approved-action",
            message=message,
            details=details,
        )
        with self._write_lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(item), sort_keys=True, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        return item

    def package_install(self, package: str, command: list[str], result: str) -> None:
        self.record("package-install", f"Package installation recorded: {package}", command=command, result=result)

    def external_write(self, path: str | Path, reason: str, rollback: str) -> None:
        self.record("external-write", reason, path=str(path), rollback=rollback)

    def rollback_note(self, action: str, **details: Any) -> None:
        self.record("rollback-note", action, **details)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human_bytes(value: int | float) -> str:
    size = float(max(0, value))
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TiB"


def directory_size(path: str | Path) -> int:
    root = Path(path)
    if not root.exists():
        return 0
    if root.is_file():
        try:
            return root.stat().st_size
        except OSError:
            return 0
    total = 0
    for item in root.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def storage_preflight(path: str | Path, required_bytes: int, *, reserve_bytes: int = 512 * 1024**2) -> dict[str, Any]:
    """Report whether a managed install has enough local working space."""

    target = Path(path).expanduser()
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    needed = max(0, int(required_bytes))
    reserve = max(0, int(reserve_bytes))
    ok = usage.free >= needed + reserve
    return {
        "ok": ok,
        "target": str(target),
        "filesystem_probe": str(probe),
        "free_bytes": usage.free,
        "free": human_bytes(usage.free),
        "required_bytes": needed,
        "required": human_bytes(needed),
        "reserve_bytes": reserve,
        "reserve": human_bytes(reserve),
        "shortfall_bytes": max(0, needed + reserve - usage.free),
        "shortfall": human_bytes(max(0, needed + reserve - usage.free)),
    }


def atomic_write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.parent.chmod(0o700)
    except OSError:
        pass
    staging = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        with staging.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            staging.chmod(0o600)
        except OSError:
            pass
        os.replace(staging, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        staging.unlink(missing_ok=True)


class RuntimeInstanceLock:
    """Exclusive process lock for one mutable dronestrata runtime root."""

    def __init__(self, state_dir: str | Path = OP_LOG_DIR) -> None:
        self.state_dir = Path(state_dir)
        self.lock_path = self.state_dir / "server.lock"
        self.metadata_path = self.state_dir / "server_instance.json"
        self._handle: Any = None
        self.acquired = False

    def acquire(self) -> bool:
        if self.acquired:
            return True
        self.state_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.state_dir.chmod(0o700)
        except OSError:
            pass
        handle = self.lock_path.open("a+b")
        try:
            if os.name == "nt":  # pragma: no cover - exercised on Windows hosts
                import msvcrt

                if self.lock_path.stat().st_size == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError):
            handle.close()
            return False
        try:
            self.lock_path.chmod(0o600)
        except OSError:
            pass
        self._handle = handle
        self.acquired = True
        return True

    def publish(self, host: str, port: int) -> None:
        if not self.acquired:
            raise RuntimeError("Cannot publish a server instance without the runtime lock.")
        atomic_write_json(
            self.metadata_path,
            {
                "schema": "dronestrata.server-instance.v1",
                "pid": os.getpid(),
                "host": host,
                "port": int(port),
                "started_at": utc_now(),
                "runtime_root": str(RUNTIME_ROOT),
            },
        )

    def existing(self) -> dict[str, Any] | None:
        try:
            value = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(value, dict) or value.get("schema") != "dronestrata.server-instance.v1":
            return None
        return value

    def release(self) -> None:
        if not self.acquired or self._handle is None:
            return
        try:
            current = self.existing() or {}
            if current.get("pid") == os.getpid():
                self.metadata_path.unlink(missing_ok=True)
            if os.name == "nt":  # pragma: no cover - exercised on Windows hosts
                import msvcrt

                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None
            self.acquired = False


def copytree_replace(src: str | Path, dst: str | Path) -> None:
    """Replace ``dst`` with a copy of ``src`` without destroying ``dst`` first.

    The copy lands in a temporary sibling, so a failed copy (permissions, disk
    full) leaves the existing target untouched.
    """
    source = Path(src)
    target = Path(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.new-{uuid.uuid4().hex[:8]}"
    try:
        shutil.copytree(source, staging)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    displaced: Path | None = None
    try:
        if target.exists():
            displaced = target.parent / f".{target.name}.old-{uuid.uuid4().hex[:8]}"
            os.replace(target, displaced)
        os.replace(staging, target)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        if displaced is not None and displaced.exists() and not target.exists():
            os.replace(displaced, target)
        raise
    if displaced is not None:
        shutil.rmtree(displaced, ignore_errors=True)


def restore_backup_tree(backup_dir: str | Path, target_root: str | Path) -> list[str]:
    """Restore the backup layout created by mission_planner.dji_fly_install."""

    backup = Path(backup_dir)
    root = Path(target_root)
    restored: list[str] = []
    mission_folder = backup / "mission_folder"
    if mission_folder.exists():
        for folder in mission_folder.iterdir():
            if folder.is_dir():
                copytree_replace(folder, root / folder.name)
                restored.append(str(root / folder.name))
    root_kmz = backup / "root_kmz"
    if root_kmz.exists():
        for kmz in root_kmz.glob("*.kmz"):
            shutil.copy2(kmz, root / kmz.name)
            restored.append(str(root / kmz.name))
    preview = backup / "map_preview"
    if preview.exists():
        for item in preview.iterdir():
            if item.is_dir():
                copytree_replace(item, root / "map_preview" / item.name)
                restored.append(str(root / "map_preview" / item.name))
    return restored


def environment_summary() -> dict[str, Any]:
    summary: dict[str, Any] = {
        "cwd": os.getcwd(),
        "workspace_root": str(WORKSPACE_ROOT),
        "runtime_root": str(RUNTIME_ROOT),
        "operation_log": str(OP_LOG_DIR / "operation_log.jsonl"),
        "rollback_policy": "All DJI Fly apply operations use timestamped backups; rollback restores mission folder, root KMZ, and map preview cache.",
    }
    try:
        from .hardware import detect_hardware

        summary["hardware"] = detect_hardware()
    except Exception as exc:  # hardware probing must never break status
        summary["hardware"] = {"error": str(exc)}
    return summary


def ensure_runtime_layout() -> dict[str, Any]:
    """Create private mutable roots and report startup disk headroom."""

    for path in (RUNTIME_ROOT, OP_LOG_DIR):
        existed = path.exists()
        path.mkdir(parents=True, exist_ok=True)
        if not existed or path == OP_LOG_DIR:
            try:
                path.chmod(0o700)
            except OSError:
                pass
    if not WORKSPACE_ROOT.is_dir():
        raise ValueError(f"The operator workspace does not exist or is not a directory: {WORKSPACE_ROOT}")
    probe = storage_preflight(RUNTIME_ROOT, 0, reserve_bytes=2 * 1024**3)
    probe["low_space_warning"] = not probe["ok"]
    return probe


def select_server_port(
    host: str,
    preferred: int,
    *,
    strict: bool = False,
    attempts: int = 50,
) -> tuple[int, bool]:
    """Choose an IPv4 listen port without making a collision fatal by default."""

    if not 0 <= preferred <= 65535:
        raise ValueError("Port must be between 0 and 65535.")
    bind_host = host or "127.0.0.1"
    if ":" in bind_host:
        raise ValueError("This server currently accepts IPv4 hosts only; use 127.0.0.1 or 0.0.0.0.")
    candidates = [preferred] if strict or preferred == 0 else range(preferred, min(65536, preferred + attempts))
    last_error: OSError | None = None
    for candidate in candidates:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind((bind_host, candidate))
                selected = int(probe.getsockname()[1])
            return selected, preferred != 0 and selected != preferred
        except OSError as exc:
            last_error = exc
    detail = f": {last_error}" if last_error else ""
    raise OSError(f"No available port found at or after {preferred}{detail}")


def _browser_is_appropriate(host: str) -> bool:
    if os.environ.get("DRONESTRATA_NO_BROWSER", "").lower() in {"1", "true", "yes"}:
        return False
    if os.environ.get("CI") or os.environ.get("SSH_CONNECTION"):
        return False
    if host not in {"127.0.0.1", "localhost"}:
        return False
    graphical = bool(
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
        or os.environ.get("WSL_DISTRO_NAME")
        or os.environ.get("BROWSER")
        or sys.platform in {"darwin", "win32"}
    )
    return bool(sys.stdout.isatty() and graphical)


def _open_browser_when_ready(url: str, port: int) -> None:
    for _ in range(80):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                wslview = shutil.which("wslview")
                powershell = shutil.which("powershell.exe")
                if os.environ.get("WSL_DISTRO_NAME") and wslview:
                    subprocess.Popen([wslview, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                elif os.environ.get("WSL_DISTRO_NAME") and powershell:
                    subprocess.Popen(
                        [powershell, "-NoProfile", "-NonInteractive", "-Command", "Start-Process", url],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    webbrowser.open(url, new=2)
                return
        except OSError:
            time.sleep(0.25)


def build_launcher_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dronestrata",
        description="Native drone flight design and map building suite. Start the local operator interface.",
    )
    parser.add_argument("command", choices=["serve"], nargs="?", default="serve")
    parser.add_argument("--host", default=os.environ.get("DRONESTRATA_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.environ.get("DRONESTRATA_PORT", "8877"))
    parser.add_argument(
        "--strict-port",
        action="store_true",
        help="Fail instead of selecting the next available port when the requested port is occupied.",
    )
    parser.add_argument(
        "--allow-insecure-lan",
        action="store_true",
        default=os.environ.get("DRONESTRATA_ALLOW_INSECURE_LAN", "").lower() in {"1", "true", "yes"},
        help="Explicitly allow plaintext LAN control. Loopback is the secure default.",
    )
    browser = parser.add_mutually_exclusive_group()
    browser.add_argument("--open", dest="open_browser", action="store_true", help="Open the interface in a browser.")
    browser.add_argument("--no-open", dest="open_browser", action="store_false", help="Do not open a browser.")
    parser.set_defaults(open_browser=None)
    return parser


def launcher_main(argv: list[str] | None = None) -> int:
    """Console entry point shared by installed wheels and the source runner."""

    args = build_launcher_parser().parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"} and not args.allow_insecure_lan:
        print(
            "dronestrata refuses plaintext non-loopback control by default. Use --allow-insecure-lan only on a trusted network, or keep --host 127.0.0.1.",
            file=sys.stderr,
        )
        return 2
    instance = RuntimeInstanceLock()
    if not instance.acquire():
        existing = None
        for _ in range(20):
            existing = instance.existing()
            if existing and existing.get("port"):
                break
            time.sleep(0.1)
        if existing and existing.get("port"):
            host = str(existing.get("host") or "127.0.0.1")
            display_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
            url = f"http://{display_host}:{int(existing['port'])}/"
            print(f"dronestrata is already running for this data directory at {url}")
            should_open = _browser_is_appropriate(display_host) if args.open_browser is None else args.open_browser
            if should_open:
                threading.Thread(
                    target=_open_browser_when_ready,
                    args=(url, int(existing["port"])),
                    name="dronestrata-browser-existing",
                    daemon=True,
                ).start()
            return 0
        print(
            f"dronestrata is already starting or running for {RUNTIME_ROOT}; wait a moment and use the existing window.",
            file=sys.stderr,
        )
        return 3
    try:
        storage = ensure_runtime_layout()
        selected_port, moved = select_server_port(
            args.host,
            args.port,
            strict=args.strict_port,
        )
    except (OSError, ValueError) as exc:
        instance.release()
        print(f"dronestrata could not start: {exc}", file=sys.stderr)
        return 2

    if storage["low_space_warning"]:
        print(
            f"Warning: only {storage['free']} is free under {RUNTIME_ROOT}; map builds commonly need several GiB.",
            file=sys.stderr,
        )
    if moved:
        print(f"Port {args.port} is in use; using {selected_port} instead.")
    url_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{url_host}:{selected_port}/"
    should_open = _browser_is_appropriate(args.host) if args.open_browser is None else args.open_browser
    print(f"Opening dronestrata at {url}" if should_open else f"Open dronestrata at {url}")
    print("Press Ctrl+C to stop the local server.")
    if should_open:
        opener = threading.Thread(
            target=_open_browser_when_ready,
            args=(url, selected_port),
            name="dronestrata-browser",
            daemon=True,
        )
        opener.start()

    try:
        from .app_server import serve

        serve(
            args.host,
            selected_port,
            instance_lock=instance,
            allow_insecure_lan=args.allow_insecure_lan,
        )
    finally:
        instance.release()
    return 0
