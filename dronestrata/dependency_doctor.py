# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detect missing or broken dependencies and repair them upon operator approval.

The status check is cheap and side-effect free. Every remediation is a fixed,
allowlisted action tied to a dependency name — the API never executes
caller-supplied commands. Installs run only when the operator explicitly posts
to /api/dependencies/install, and every attempt is recorded in the operation
log.
"""

from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import platform
import signal
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from .paths import LEGACY_ORTHO_ROOT, MANAGED_MICMAC_ROOT, MANAGED_TOOLS_ROOT, WORKSPACE_ROOT
from .process_guard import guarded_popen, terminate_guarded_process
from .safe_ops import (
    OperationLog,
    atomic_write_json,
    directory_size,
    human_bytes,
    sha256_file,
    storage_preflight,
    utc_now,
)

MICMAC_ROOT = MANAGED_MICMAC_ROOT
BUNDLED_MM3D = MICMAC_ROOT / "bin" / "mm3d"
SOURCE_CHECKOUT_MICMAC_ROOT = LEGACY_ORTHO_ROOT / "micmac"
SOURCE_CHECKOUT_MM3D = SOURCE_CHECKOUT_MICMAC_ROOT / "bin" / "mm3d"
# mm3d shells out to auxiliary binaries (SIFT tie points, mesh tools), so a
# permission repair has to cover these directories too.
MICMAC_EXEC_DIRS = (
    MICMAC_ROOT / "bin",
    MICMAC_ROOT / "binaire-aux" / "linux",
    MICMAC_ROOT / "binaire-aux" / "SiftGpu",
)

PIP_INSTALL_TIMEOUT_S = 600
CONDA_INSTALL_TIMEOUT_S = 900
PILLOW_SPEC = "Pillow==12.3.0"
EXIFREAD_SPEC = "exifread==3.5.1"
NUMPY_SPEC = "numpy==2.5.1"

# Local conda-style environment for binary tools (exiftool, exiv2, ImageMagick)
# that MicMac shells out to. No apt / no root: everything lands inside the
# persistent user data root and is removed only by the managed uninstall action.
TOOLS_ROOT = MANAGED_TOOLS_ROOT
TOOLS_ENV = TOOLS_ROOT / "env"
TOOLS_ENV_BIN = TOOLS_ENV / "bin"
MICROMAMBA_LOCAL = TOOLS_ROOT / "micromamba"
TOOLS_CACHE = TOOLS_ROOT / "cache"
MICMAC_BUILD_ENV = TOOLS_ROOT / "env_micmac_build"

MICROMAMBA_VERSION = "2.3.0"
_MICROMAMBA_ARTIFACTS = {
    ("linux", "x86_64"): (
        f"https://micro.mamba.pm/api/micromamba/linux-64/{MICROMAMBA_VERSION}",
        "0669b73f6cb21548f76c4c2aa416b2e1ec397d3f987b73c558ebfc89dd5c9f8c",
    ),
    ("linux", "aarch64"): (
        f"https://micro.mamba.pm/api/micromamba/linux-aarch64/{MICROMAMBA_VERSION}",
        "9c7262a340c8aedaec668f0cd47e8bdd663087222fe4b39282bf3d52a52a39b8",
    ),
}

MICMAC_SOURCE_COMMIT = "ab7835d4d4b8b6db7edbfaae2c9f5a8e6fd3ecfe"
MICMAC_SOURCE_URL = f"https://codeload.github.com/micmacIGN/micmac/tar.gz/{MICMAC_SOURCE_COMMIT}"
MICMAC_SOURCE_SHA256 = "47f615ff12942963a0b9176592e4479fd112dcac524561668175c4248b98eac0"
MICMAC_SOURCE_DOWNLOAD_BYTES = 253 * 1024**2
MICMAC_INSTALL_ESTIMATE_BYTES = 3 * 1024**3
MICMAC_WORKING_SPACE_BYTES = 10 * 1024**3
MICMAC_BUILD_SPECS = [
    "cmake>=3.26,<4",
    "make=4.4.*",
    "cxx-compiler",
    "c-compiler",
    "exiftool",
    "exiv2",
    "imagemagick",
    "libjxl=0.11",
    "gdal=3.13.1",
    "numpy=2.5.1",
]
MICMAC_BUILD_TIMEOUT_S = 4 * 3600

_INSTALL_FOOTPRINTS = {
    "pillow": (40 * 1024**2, 200 * 1024**2, 100 * 1024**2),
    "exifread": (2 * 1024**2, 50 * 1024**2, 10 * 1024**2),
    "micromamba": (8 * 1024**2, 64 * 1024**2, 20 * 1024**2),
    "make": (30 * 1024**2, 512 * 1024**2, 100 * 1024**2),
    "exiftool": (50 * 1024**2, 768 * 1024**2, 250 * 1024**2),
    "exiv2": (100 * 1024**2, 1024 * 1024**2, 400 * 1024**2),
    "imagemagick": (300 * 1024**2, 2 * 1024**3, 1024 * 1024**2),
    "colmap": (2 * 1024**3, 6 * 1024**3, 4 * 1024**3),
    "gdal": (600 * 1024**2, 3 * 1024**3, 2 * 1024**3),
    "pdal": (400 * 1024**2, 2 * 1024**3, 1024 * 1024**2),
    "mm3d": (MICMAC_SOURCE_DOWNLOAD_BYTES + 600 * 1024**2, MICMAC_WORKING_SPACE_BYTES, MICMAC_INSTALL_ESTIMATE_BYTES),
}

_INSTALL_LOCK = threading.Lock()
_MANIFEST_LOCK = threading.Lock()
_INSTALL_STATUS_LOCK = threading.Lock()
_INSTALL_CONTEXT: dict[str, Any] | None = None
_INSTALL_CANCEL = threading.Event()
_ACTIVE_RESOURCE_LOCK = threading.RLock()
_ACTIVE_PROCESS: subprocess.Popen[Any] | None = None
_ACTIVE_DOWNLOAD: Any | None = None
_MM3D_PROBE_CACHE: dict[tuple[str, int, int], tuple[float, dict[str, Any]]] = {}
_MM3D_PROBE_TTL_S = 60.0


class DependencyInstallCancelled(RuntimeError):
    """Raised inside the install worker after an operator cancellation."""


def _raise_if_install_cancelled() -> None:
    if _INSTALL_CANCEL.is_set() and _INSTALL_CONTEXT is not None:
        raise DependencyInstallCancelled("Dependency install cancelled by operator.")


def _install_status_path() -> Path:
    return TOOLS_ROOT / "install_status.json"


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def dependency_install_status() -> dict[str, Any]:
    """Return the durable state of the current or most recent managed install."""

    path = _install_status_path()
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "schema": "dronestrata.dependency-install.v1",
            "state": "idle",
            "running": False,
            "retryable": False,
            "progress_pct": 0,
            "phase": "idle",
            "message": "No managed dependency install has run yet.",
        }
    owner_pid = status.get("pid")
    abandoned_in_this_process = owner_pid == os.getpid() and _INSTALL_CONTEXT is None
    if status.get("state") == "running" and (not _pid_alive(owner_pid) or abandoned_in_this_process):
        status.update(
            state="interrupted",
            running=False,
            retryable=True,
            phase="interrupted",
            message="The previous install process stopped. It is safe to retry; verified downloads are reused.",
            finished_at=utc_now(),
            updated_at=utc_now(),
        )
        with _INSTALL_STATUS_LOCK:
            atomic_write_json(path, status)
    status["running"] = status.get("state") == "running"
    return status


def _emit_install_progress(
    phase: str,
    progress_pct: int,
    message: str,
    *,
    state: str = "running",
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    global _INSTALL_CONTEXT
    context = _INSTALL_CONTEXT or {}
    now = utc_now()
    status = {
        "schema": "dronestrata.dependency-install.v1",
        "job_id": context.get("job_id"),
        "dependency": context.get("dependency"),
        "state": state,
        "running": state == "running",
        "retryable": state in {"failed", "blocked", "interrupted", "cancelled"},
        "phase": phase,
        "progress_pct": max(0, min(100, int(progress_pct))),
        "message": message,
        "pid": os.getpid(),
        "started_at": context.get("started_at") or now,
        "updated_at": now,
        "finished_at": now if state != "running" else None,
    }
    if context.get("active_child_pid"):
        status["active_child_pid"] = context["active_child_pid"]
        status["active_child_pgid"] = context.get("active_child_pgid")
        status["active_child_command"] = context.get("active_child_command")
    if result is not None:
        status["result"] = {
            key: result.get(key)
            for key in ("ok", "dependency", "error", "output")
            if result.get(key) is not None
        }
    with _INSTALL_STATUS_LOCK:
        atomic_write_json(_install_status_path(), status)
    callback = context.get("callback")
    if callable(callback):
        try:
            callback(dict(status))
        except Exception:
            pass
    return status


def _patch_active_child_status(
    *,
    active_child_pid: int | None,
    active_child_pgid: int | None = None,
    active_child_command: str | None = None,
) -> None:
    """Persist child ownership without changing the current progress phase."""

    context = _INSTALL_CONTEXT or {}
    job_id = context.get("job_id")
    if not job_id:
        return
    path = _install_status_path()
    with _INSTALL_STATUS_LOCK:
        try:
            status = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if status.get("job_id") != job_id or status.get("state") != "running":
            return
        status.update(
            active_child_pid=active_child_pid,
            active_child_pgid=active_child_pgid,
            active_child_command=active_child_command,
            updated_at=utc_now(),
        )
        atomic_write_json(path, status)


def _register_active_process(process: subprocess.Popen[Any], command: list[str]) -> None:
    global _ACTIVE_PROCESS
    if os.name == "posix":
        try:
            process_group = os.getpgid(process.pid)
        except OSError:
            process_group = process.pid
    else:
        process_group = process.pid
    command_text = " ".join(str(part) for part in command)
    with _ACTIVE_RESOURCE_LOCK:
        _ACTIVE_PROCESS = process
        context = _INSTALL_CONTEXT
        if context is not None:
            context["active_child_pid"] = process.pid
            context["active_child_pgid"] = process_group
            context["active_child_command"] = command_text
    _patch_active_child_status(
        active_child_pid=process.pid,
        active_child_pgid=process_group,
        active_child_command=command_text,
    )


def _clear_active_process(process: subprocess.Popen[Any]) -> None:
    global _ACTIVE_PROCESS
    should_patch = False
    with _ACTIVE_RESOURCE_LOCK:
        if _ACTIVE_PROCESS is process:
            _ACTIVE_PROCESS = None
            should_patch = True
        context = _INSTALL_CONTEXT
        if context is not None and context.get("active_child_pid") == process.pid:
            context.pop("active_child_pid", None)
            context.pop("active_child_pgid", None)
            context.pop("active_child_command", None)
            should_patch = True
    if should_patch:
        _patch_active_child_status(active_child_pid=None)


def _terminate_process_group(process: subprocess.Popen[Any], *, process_group: int | None = None) -> None:
    """Terminate the supervised command and descendants, then force cleanup."""

    if terminate_guarded_process(process, timeout=8):
        return
    if os.name == "posix":
        group = process_group
        if group is None:
            try:
                group = os.getpgid(process.pid)
            except OSError:
                group = process.pid
        # Every managed child starts a new session. Never signal our own group
        # if a platform or test double violates that contract.
        if group and group != os.getpgrp():
            try:
                os.killpg(group, signal.SIGTERM)
            except ProcessLookupError:
                return
            except PermissionError:
                try:
                    process.terminate()
                except OSError:
                    return
            time.sleep(0.15)
            try:
                os.killpg(group, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            return
    else:
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        except (AttributeError, OSError, ValueError):
            try:
                process.terminate()
            except OSError:
                return
        time.sleep(0.15)
        try:
            process.kill()
        except OSError:
            pass


def _cancel_active_resources() -> None:
    with _ACTIVE_RESOURCE_LOCK:
        process = _ACTIVE_PROCESS
        response = _ACTIVE_DOWNLOAD
        context = dict(_INSTALL_CONTEXT or {})
    if response is not None:
        try:
            response.close()
        except Exception:
            pass
    if process is not None:
        _terminate_process_group(process, process_group=context.get("active_child_pgid"))


def cancel_dependency_install() -> dict[str, Any]:
    """Request cancellation of the active approved install, if any.

    The worker owns the final durable transition to ``cancelled`` after its
    download or full subprocess group has stopped.
    """

    status = dependency_install_status()
    with _ACTIVE_RESOURCE_LOCK:
        active = _INSTALL_CONTEXT is not None
    if not active or status.get("state") != "running":
        return {
            "ok": False,
            "cancel_requested": False,
            "message": "No managed dependency install is running.",
            "install_status": status,
        }
    _INSTALL_CANCEL.set()
    _emit_install_progress(
        "cancelling",
        int(status.get("progress_pct") or 0),
        "Stopping the managed dependency install and its child processes.",
    )
    _cancel_active_resources()
    return {
        "ok": True,
        "cancel_requested": True,
        "job_id": status.get("job_id"),
        "message": "Cancellation requested. The install is stopping safely.",
        "install_status": dependency_install_status(),
    }


def _run_supervised(
    command: list[str],
    *,
    timeout: float,
    capture_output: bool = False,
    text: bool = False,
    check: bool = False,
    env: dict[str, str] | None = None,
    stdout: Any | None = None,
    stderr: Any | None = None,
) -> subprocess.CompletedProcess[Any]:
    """Run an allowlisted install command in a cancellable process group."""

    _raise_if_install_cancelled()
    if capture_output:
        if stdout is not None or stderr is not None:
            raise ValueError("stdout and stderr may not be used with capture_output")
        stdout = subprocess.PIPE
        stderr = subprocess.PIPE
    popen_options: dict[str, Any] = {
        "stdout": stdout,
        "stderr": stderr,
        "text": text,
        "env": env,
    }
    if os.name != "posix" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        popen_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    process = guarded_popen(command, **popen_options)
    _register_active_process(process, command)
    started = time.monotonic()
    output: Any = None
    errors: Any = None
    try:
        _raise_if_install_cancelled()
        while True:
            elapsed = time.monotonic() - started
            remaining = timeout - elapsed
            if remaining <= 0:
                _terminate_process_group(process)
                try:
                    output, errors = process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    output, errors = None, None
                raise subprocess.TimeoutExpired(command, timeout, output=output, stderr=errors)
            try:
                output, errors = process.communicate(timeout=min(0.2, remaining))
                break
            except subprocess.TimeoutExpired:
                _raise_if_install_cancelled()
        _raise_if_install_cancelled()
        completed = subprocess.CompletedProcess(command, process.returncode, output, errors)
        if check:
            completed.check_returncode()
        return completed
    except DependencyInstallCancelled:
        _terminate_process_group(process)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        _clear_active_process(process)


def _run_probe(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    """Make post-install probes cancellable without coupling normal checks."""

    if _INSTALL_CONTEXT is not None:
        return _run_supervised(command, **kwargs)
    return subprocess.run(command, **kwargs)


def _run_hardware_probe_supervised(action: str, argument: str | None = None) -> Any:
    """Run hardware probes in our process group so their children are cancellable."""

    if action not in {"detect_gpus", "probe_colmap_cuda"}:
        raise ValueError(f"Unsupported hardware probe: {action}")
    marker = "__DRONESTRATA_HARDWARE_JSON__"
    script = (
        "import json, sys\n"
        "from dronestrata.hardware import detect_gpus, probe_colmap_cuda\n"
        "action = sys.argv[1]\n"
        "if action == 'detect_gpus':\n"
        "    result = detect_gpus()\n"
        "elif action == 'probe_colmap_cuda':\n"
        "    result = probe_colmap_cuda(sys.argv[2])\n"
        "else:\n"
        "    raise RuntimeError('unsupported hardware probe')\n"
        f"print({marker!r} + json.dumps(result))\n"
    )
    command = [sys.executable, "-c", script, action]
    if argument is not None:
        command.append(argument)
    completed = _run_supervised(command, capture_output=True, text=True, timeout=180, check=False)
    if completed.returncode != 0:
        tail = "\n".join(((completed.stdout or "") + "\n" + (completed.stderr or "")).splitlines()[-8:])
        raise RuntimeError(f"Hardware capability probe failed: {tail}")
    payload = next((line[len(marker):] for line in (completed.stdout or "").splitlines() if line.startswith(marker)), None)
    if payload is None:
        raise RuntimeError("Hardware capability probe returned no structured result.")
    return json.loads(payload)


def _manifest_path() -> Path:
    return TOOLS_ROOT / "install_manifest.json"


def _load_install_manifest() -> dict[str, Any]:
    path = _manifest_path()
    if not path.exists():
        return {"schema": "dronestrata.managed-dependencies.v1", "installations": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema": "dronestrata.managed-dependencies.v1", "installations": {}}
    if value.get("schema") != "dronestrata.managed-dependencies.v1" or not isinstance(value.get("installations"), dict):
        return {"schema": "dronestrata.managed-dependencies.v1", "installations": {}}
    return value


def _record_installation(name: str, metadata: dict[str, Any]) -> dict[str, Any]:
    with _MANIFEST_LOCK:
        manifest = _load_install_manifest()
        paths = [str(Path(path)) for path in metadata.get("paths", [])]
        item = {
            **metadata,
            "name": name,
            "installed_at": utc_now(),
            "paths": paths,
            "installed_size_bytes": sum(directory_size(path) for path in paths),
            "uninstall": {
                "supported": True,
                "requires_approval": True,
                "removes": paths,
                "preserves": ["photo folders", "map outputs", "mission payloads", "quality baselines"],
            },
        }
        manifest["installations"][name] = item
        atomic_write_json(_manifest_path(), manifest)
    return item


def managed_dependency_metadata() -> dict[str, Any]:
    manifest = _load_install_manifest()
    installations = []
    for name, raw in sorted(manifest["installations"].items()):
        item = dict(raw)
        paths = item.get("paths", [])
        item["present"] = bool(paths) and all(Path(path).exists() for path in paths)
        item["installed_size_bytes"] = int(item.get("installed_size_bytes") or 0)
        item["installed_size"] = human_bytes(item["installed_size_bytes"])
        installations.append(item)
    cache_bytes = directory_size(TOOLS_CACHE)
    return {
        "schema": manifest["schema"],
        "installations": installations,
        "cache": {
            "path": str(TOOLS_CACHE),
            "size_bytes": cache_bytes,
            "size": human_bytes(cache_bytes),
            "cleanup_supported": True,
            "requires_approval": True,
        },
    }


def cleanup_dependency_cache(log: OperationLog | None = None) -> dict[str, Any]:
    log = log or OperationLog()
    if not _INSTALL_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "A dependency install is running; cache cleanup is unavailable until it finishes."}
    try:
        before = directory_size(TOOLS_CACHE)
        if TOOLS_CACHE.exists():
            for item in TOOLS_CACHE.iterdir():
                if item.is_dir() and not item.is_symlink():
                    shutil.rmtree(item)
                else:
                    item.unlink(missing_ok=True)
    finally:
        _INSTALL_LOCK.release()
    log.record(
        "dependency-cache-cleanup",
        "Removed downloaded archives and temporary dependency build files.",
        path=str(TOOLS_CACHE),
        freed_bytes=before,
    )
    return {"ok": True, "freed_bytes": before, "freed": human_bytes(before), "path": str(TOOLS_CACHE)}


def uninstall_dependency(name: str, log: OperationLog | None = None) -> dict[str, Any]:
    """Remove only paths recorded in the managed dependency manifest."""

    log = log or OperationLog()
    if not _INSTALL_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "A dependency install is running; uninstall is unavailable until it finishes."}
    try:
        return _uninstall_dependency_locked(name, log)
    finally:
        _INSTALL_LOCK.release()


def _uninstall_dependency_locked(name: str, log: OperationLog) -> dict[str, Any]:
    manifest = _load_install_manifest()
    item = manifest["installations"].get(name)
    if not isinstance(item, dict):
        return {"ok": False, "error": f"'{name}' is not recorded as a dronestrata-managed installation."}
    allowed_root = TOOLS_ROOT.resolve(strict=False)
    removed: list[str] = []
    freed = 0
    paths = [Path(raw).resolve(strict=False) for raw in item.get("paths", [])]
    for path in paths:
        if path == allowed_root:
            return {"ok": False, "error": f"Refusing to remove the managed tools root itself: {path}"}
        if path != MICMAC_ROOT.resolve(strict=False) and not path.is_relative_to(allowed_root):
            return {"ok": False, "error": f"Refusing to remove unmanaged path: {path}"}
        if path == WORKSPACE_ROOT.resolve(strict=False) or path == LEGACY_ORTHO_ROOT.resolve(strict=False):
            return {"ok": False, "error": f"Refusing to remove protected project path: {path}"}
    for path in paths:
        freed += directory_size(path)
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
        removed.append(str(path))
    del manifest["installations"][name]
    atomic_write_json(_manifest_path(), manifest)
    log.record(
        "dependency-uninstall",
        "Removed a dronestrata-managed dependency at the operator's request.",
        dependency=name,
        removed=removed,
        freed_bytes=freed,
    )
    try:
        from .hardware import reset_hardware_cache

        reset_hardware_cache()
    except Exception:
        pass
    return {"ok": True, "dependency": name, "removed": removed, "freed_bytes": freed, "freed": human_bytes(freed)}


def _install_storage(name: str) -> dict[str, Any] | None:
    footprint = _INSTALL_FOOTPRINTS.get(name)
    if footprint is None:
        return None
    download, working, installed = footprint
    preflight = storage_preflight(TOOLS_ROOT, working)
    return {
        **preflight,
        "download_bytes": download,
        "download": human_bytes(download),
        "working_space_bytes": working,
        "working_space": human_bytes(working),
        "installed_size_estimate_bytes": installed,
        "installed_size_estimate": human_bytes(installed),
    }


def _download_verified(url: str, destination: Path, expected_sha256: str, *, max_bytes: int) -> None:
    global _ACTIVE_DOWNLOAD
    _raise_if_install_cancelled()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex[:8]}")
    digest = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            with _ACTIVE_RESOURCE_LOCK:
                _ACTIVE_DOWNLOAD = response
            try:
                with staging.open("wb") as handle:
                    while True:
                        _raise_if_install_cancelled()
                        try:
                            chunk = response.read(1024 * 1024)
                        except Exception:
                            _raise_if_install_cancelled()
                            raise
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise RuntimeError(f"Download exceeded the {human_bytes(max_bytes)} safety limit.")
                        digest.update(chunk)
                        handle.write(chunk)
            finally:
                with _ACTIVE_RESOURCE_LOCK:
                    if _ACTIVE_DOWNLOAD is response:
                        _ACTIVE_DOWNLOAD = None
        _raise_if_install_cancelled()
        actual = digest.hexdigest()
        if actual != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}.")
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def _run_logged(
    command: list[str],
    log_path: Path,
    *,
    timeout: int,
    env: dict[str, str],
) -> tuple[subprocess.CompletedProcess[Any], str]:
    """Run a verbose build without retaining hours of compiler output in RAM."""

    with log_path.open("wb") as handle:
        completed = _run_supervised(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
            env=env,
        )
    with log_path.open("rb") as handle:
        size = handle.seek(0, os.SEEK_END)
        handle.seek(max(0, size - 64 * 1024))
        tail = handle.read().decode("utf-8", errors="replace")
    return completed, "\n".join(tail.splitlines()[-30:])


def _micromamba_download_url() -> str:
    return _micromamba_artifact()[0]


def _micromamba_artifact() -> tuple[str, str]:
    system = platform.system().lower()
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    artifact = _MICROMAMBA_ARTIFACTS.get((system, machine))
    if artifact is None:
        raise RuntimeError(
            f"Managed binary installs are unsupported on {platform.system()} {platform.machine()}; "
            "dronestrata will not guess a compatible artifact."
        )
    return artifact


def _micmac_platform_supported() -> bool:
    return platform.system().lower() == "linux" and platform.machine().lower() in {"x86_64", "amd64"}


def _find_conda_tool() -> tuple[str, str] | None:
    """Return (flavor, path) for the best available conda-compatible installer."""
    if MICROMAMBA_LOCAL.exists() and os.access(MICROMAMBA_LOCAL, os.X_OK):
        return ("micromamba", str(MICROMAMBA_LOCAL))
    for flavor in ("micromamba", "mamba", "conda"):
        found = shutil.which(flavor)
        if found:
            return (flavor, found)
    return None


def activate_tools_env() -> bool:
    """Prepend the managed tools env to PATH so mm3d subprocesses find its binaries."""
    candidates = [
        TOOLS_ENV_BIN,
        MICMAC_BUILD_ENV / "bin",
        TOOLS_ROOT / "env_colmap" / "bin",
        MICMAC_ROOT / "bin",
    ]
    available = [str(path) for path in candidates if path.is_dir()]
    if not available:
        return False
    current = os.environ.get("PATH", "")
    parts = current.split(os.pathsep)
    for bin_str in reversed(available):
        if bin_str not in parts:
            parts.insert(0, bin_str)
    os.environ["PATH"] = os.pathsep.join(parts)
    return True


def _which_tool(binary: str) -> str | None:
    found = shutil.which(binary)
    if found:
        return found
    for root in (TOOLS_ENV_BIN, MICMAC_BUILD_ENV / "bin", TOOLS_ROOT / "env_colmap" / "bin"):
        candidate = root / binary
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _python_package_check(module: str, pip_spec: str, label: str, purpose: str) -> dict[str, Any]:
    present = importlib.util.find_spec(module) is not None
    version = None
    if present:
        try:
            from importlib.metadata import version as pkg_version

            version = pkg_version(pip_spec.split(">=")[0].split("==")[0])
        except Exception:
            version = "unknown"
    return {
        "status": "ok" if present else "missing",
        "detail": f"Python package '{module}' is importable." if present else f"Python package '{module}' is not installed in the server environment.",
        "version": version,
        "purpose": purpose,
        "install": None
        if present
        else {
            "kind": "pip",
            "action": f"Install {label} into the dronestrata Python environment.",
            "command": f"{Path(sys.executable).name} -m pip install {pip_spec}",
            "requires_approval": True,
        },
    }


def _probe_mm3d(executable: str | Path) -> dict[str, Any]:
    path = str(executable)
    try:
        stat_result = Path(path).stat()
        cache_key = (str(Path(path).resolve()), stat_result.st_mtime_ns, stat_result.st_size)
    except OSError:
        cache_key = (path, 0, 0)
    now = time.monotonic()
    cached = _MM3D_PROBE_CACHE.get(cache_key)
    if cached and now - cached[0] < _MM3D_PROBE_TTL_S:
        return dict(cached[1])
    try:
        completed = _run_probe([path, "-help"], capture_output=True, text=True, timeout=30, check=False)
    except DependencyInstallCancelled:
        raise
    except Exception as exc:
        return {"ok": False, "version": None, "detail": f"mm3d could not start: {exc}"}
    output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
    capabilities = {name: name.lower() in output.lower() for name in ("Tapioca", "Tapas", "Malt")}
    ok = completed.returncode == 0 and "micmac" in output.lower() and all(capabilities.values())
    revision = next((line.strip() for line in output.splitlines() if "revision" in line.lower()), None)
    result = {
        "ok": ok,
        "version": revision,
        "capabilities": capabilities,
        "detail": "mm3d started and exposes Tapioca, Tapas, and Malt." if ok else "mm3d failed its executable/capability probe.",
    }
    _MM3D_PROBE_CACHE.clear()
    _MM3D_PROBE_CACHE[cache_key] = (now, result)
    return dict(result)


def _micmac_install_offer(
    *,
    repair_permissions: bool = False,
    permission_root: Path | None = None,
) -> dict[str, Any]:
    storage = _install_storage("mm3d")
    if repair_permissions:
        root = permission_root or MICMAC_ROOT
        return {
            "kind": "chmod",
            "action": "Restore executable permission on the bundled MicMac binaries (no download needed).",
            "command": f"chmod +x {root}/bin/* and auxiliary binaries",
            "requires_approval": True,
            "storage": storage,
        }
    if not _micmac_platform_supported():
        return {
            "kind": "unsupported",
            "action": f"No verified automatic MicMac build is available for {platform.system()} {platform.machine()}.",
            "command": None,
            "requires_approval": False,
            "storage": storage,
        }
    return {
        "kind": "source-build",
        "action": (
            f"Download checksum-verified MicMac source at {MICMAC_SOURCE_COMMIT[:12]}, build it locally, "
            f"and install it under {MICMAC_ROOT}. No root access is used."
        ),
        "command": f"verified source build {MICMAC_SOURCE_COMMIT}",
        "requires_approval": True,
        "source": {
            "url": MICMAC_SOURCE_URL,
            "commit": MICMAC_SOURCE_COMMIT,
            "sha256": MICMAC_SOURCE_SHA256,
        },
        "storage": storage,
    }


def _mm3d_check() -> dict[str, Any]:
    purpose = "MicMac photogrammetry engine that executes every map build."
    on_path = shutil.which("mm3d")
    candidate = (
        Path(on_path)
        if on_path
        else BUNDLED_MM3D
        if BUNDLED_MM3D.exists()
        else SOURCE_CHECKOUT_MM3D
        if SOURCE_CHECKOUT_MM3D.exists()
        else None
    )
    if candidate is not None:
        if os.access(candidate, os.X_OK):
            probe = _probe_mm3d(candidate)
            if probe["ok"]:
                return {
                    "status": "ok",
                    "detail": f"MicMac ready at {candidate}; {probe['detail']}",
                    "version": probe.get("version"),
                    "purpose": purpose,
                    "capability_probe": probe,
                    "install": None,
                }
            return {
                "status": "fixable",
                "detail": f"A MicMac binary exists at {candidate}, but it cannot execute the required mapping commands.",
                "version": probe.get("version"),
                "purpose": purpose,
                "capability_probe": probe,
                "install": _micmac_install_offer(),
            }
        return {
            "status": "fixable",
            "detail": (
                "A local MicMac binary exists but is not executable. Map builds will fail until a managed copy is repaired or installed."
            ),
            "version": None,
            "purpose": purpose,
            "install": (
                _micmac_install_offer(repair_permissions=True, permission_root=MICMAC_ROOT)
                if candidate.resolve(strict=False) == BUNDLED_MM3D.resolve(strict=False)
                else _micmac_install_offer()
            ),
        }
    supported = _micmac_platform_supported()
    return {
        "status": "missing" if supported else "unavailable",
        "detail": (
            "mm3d was not found. dronestrata can install a pinned, checksum-verified MicMac source build locally."
            if supported
            else f"mm3d was not found, and {platform.system()} {platform.machine()} has no verified managed MicMac build."
        ),
        "version": None,
        "purpose": purpose,
        "install": _micmac_install_offer(),
    }


def _powershell_check() -> dict[str, Any]:
    candidates = [
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
        shutil.which("powershell.exe"),
        shutil.which("pwsh.exe"),
    ]
    found = next((c for c in candidates if c and Path(c).exists()), None)
    return {
        "status": "ok" if found else "unavailable",
        "detail": f"Windows PowerShell reachable: {found}" if found else "Windows PowerShell is not reachable from this process.",
        "version": None,
        "purpose": "Only needed for the Android MTP phone bridge (staging DJI Fly folders from 'This PC\\Phone' paths). Everything else works without it.",
        "install": None
        if found
        else {
            "kind": "manual",
            "action": "Run dronestrata inside WSL on a Windows machine to enable the MTP bridge. No action needed if you copy waypoint folders manually.",
            "command": None,
            "requires_approval": False,
        },
    }


def detect_odm() -> dict[str, Any] | None:
    """Locate an available OpenDroneMap invocation, or None.

    Order of preference: a native ODM entrypoint on PATH, then a container
    runtime (docker/podman) that can run the opendronemap/odm image. ODM is the
    reliability fallback for the map-build engine when the bundled MicMac stack
    fails; it is never bundled (it needs a container runtime or a heavy native
    build), only detected and used if the operator already has it.
    """
    native = shutil.which("odm") or shutil.which("opendm")
    if native:
        return {"kind": "native", "runtime": native, "command": [native]}
    for runtime in ("docker", "podman"):
        found = shutil.which(runtime)
        if found:
            return {"kind": "container", "runtime": found, "image": "opendronemap/odm", "command": [found, "run", "--rm"]}
    return None


COLMAP_ENV = TOOLS_ROOT / "env_colmap"
COLMAP_VERSION = "4.1.0"
COLMAP_CUDA_VERSION = "12.9"
COLMAP_CUFFT_VERSION = "11.4.1.4"
COLMAP_CUDNN_VERSION = "9.10.2.21"
COLMAP_SPECS = [
    f"colmap={COLMAP_VERSION}=cuda*",
    f"cuda-version={COLMAP_CUDA_VERSION}",
    f"libcufft={COLMAP_CUFFT_VERSION}",
    f"cudnn={COLMAP_CUDNN_VERSION}",
    "libfaiss",
    "openimageio",
    "mkl",
    "gdal",
    "pdal",
]
COLMAP_INSTALL_TIMEOUT_S = 3600
COLMAP_MODEL_RELEASE = "3.13.0"
COLMAP_MODEL_ROOT = TOOLS_ROOT / "models" / f"colmap-{COLMAP_MODEL_RELEASE}"
COLMAP_LEARNED_MODELS: tuple[dict[str, Any], ...] = (
    {
        "name": "ALIKED N16ROT feature model",
        "filename": "aliked-n16rot.onnx",
        "url": f"https://github.com/colmap/colmap/releases/download/{COLMAP_MODEL_RELEASE}/aliked-n16rot.onnx",
        "sha256": "39c423d0a6f03d39ec89d3d1d61853765c2fb6a8b8381376c703e5758778a547",
        "max_bytes": 8 * 1024**2,
    },
    {
        "name": "ALIKED brute-force matcher model",
        "filename": "bruteforce-matcher.onnx",
        "url": f"https://github.com/colmap/colmap/releases/download/{COLMAP_MODEL_RELEASE}/bruteforce-matcher.onnx",
        "sha256": "3c1282f96d83f5ffc861a873298d08bbe5219f59af59223f5ceab5c41a182a47",
        "max_bytes": 1024**2,
    },
)
_COLMAP_LEARNED_RUNTIME_PACKAGES = {
    "cuda-version": COLMAP_CUDA_VERSION,
    "libcufft": COLMAP_CUFFT_VERSION,
    "cudnn": COLMAP_CUDNN_VERSION,
}
_COLMAP_LEARNED_RUNTIME_SONAMES = ("libcufft.so.11", "libcudnn.so.9")


def _gpu_present() -> bool:
    try:
        if _INSTALL_CONTEXT is not None:
            return bool(_run_hardware_probe_supervised("detect_gpus"))
        from .hardware import detect_gpus

        return bool(detect_gpus())
    except DependencyInstallCancelled:
        raise
    except Exception:
        return False


def _colmap_managed_platform_supported() -> bool:
    return platform.system().lower() == "linux" and platform.machine().lower() in {"x86_64", "amd64"}


def _colmap_install_offer(*, repair: bool) -> dict[str, Any]:
    verb = "Repair" if repair else "Install"
    subcommand = "install" if repair else "create"
    return {
        "kind": "conda",
        "action": (
            f"{verb} the pinned COLMAP {COLMAP_VERSION} CUDA {COLMAP_CUDA_VERSION} environment and its "
            f"checksum-verified ALIKED recovery models locally. No apt or root is used."
        ),
        "command": f"micromamba {subcommand} -y -p {COLMAP_ENV} -c conda-forge {' '.join(COLMAP_SPECS)}",
        "requires_approval": True,
        "models": [
            {
                "filename": str(item["filename"]),
                "url": str(item["url"]),
                "sha256": str(item["sha256"]),
            }
            for item in COLMAP_LEARNED_MODELS
        ],
        "storage": _install_storage("colmap"),
    }


def _colmap_conda_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    metadata_root = COLMAP_ENV / "conda-meta"
    if not metadata_root.is_dir():
        return versions
    for path in metadata_root.glob("*.json"):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        name = metadata.get("name")
        version = metadata.get("version")
        if isinstance(name, str) and isinstance(version, str):
            versions[name] = version
    return versions


def _colmap_learned_recovery_check() -> dict[str, Any]:
    """Check ALIKED recovery prerequisites without downloading or modifying files."""

    problems: list[str] = []
    model_results: list[dict[str, Any]] = []
    for artifact in COLMAP_LEARNED_MODELS:
        path = COLMAP_MODEL_ROOT / str(artifact["filename"])
        result: dict[str, Any] = {
            "name": artifact["name"],
            "path": str(path),
            "expected_sha256": artifact["sha256"],
        }
        if not path.is_file():
            result["status"] = "missing"
            problems.append(f"{artifact['filename']} is missing")
        else:
            try:
                actual = sha256_file(path)
            except OSError as exc:
                result.update(status="unreadable", error=str(exc))
                problems.append(f"{artifact['filename']} cannot be read")
            else:
                result["actual_sha256"] = actual
                if actual != artifact["sha256"]:
                    result["status"] = "checksum_mismatch"
                    problems.append(f"{artifact['filename']} failed SHA-256 verification")
                else:
                    result["status"] = "ok"
        model_results.append(result)

    package_versions = _colmap_conda_package_versions()
    package_results: dict[str, dict[str, Any]] = {}
    for name, expected in _COLMAP_LEARNED_RUNTIME_PACKAGES.items():
        actual = package_versions.get(name)
        ok = actual == expected
        package_results[name] = {"expected": expected, "actual": actual, "ok": ok}
        if not ok:
            problems.append(f"{name} must be {expected} (found {actual or 'missing'})")

    provider = COLMAP_ENV / "lib" / "libonnxruntime_providers_cuda.so"
    runtime: dict[str, Any] = {
        "provider": str(provider),
        "required_sonames": list(_COLMAP_LEARNED_RUNTIME_SONAMES),
        "packages": package_results,
    }
    if not provider.is_file():
        runtime["status"] = "missing"
        problems.append("the ONNX Runtime CUDA provider is missing")
    else:
        try:
            completed = _run_probe(
                ["ldd", str(provider)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
                env={**os.environ, "LD_LIBRARY_PATH": str(COLMAP_ENV / "lib")},
            )
        except DependencyInstallCancelled:
            raise
        except Exception as exc:
            runtime.update(status="probe_failed", error=str(exc))
            problems.append(f"the ONNX Runtime CUDA provider could not be checked: {exc}")
        else:
            output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
            unresolved = [line.strip() for line in output.splitlines() if "not found" in line]
            missing_sonames = [name for name in _COLMAP_LEARNED_RUNTIME_SONAMES if name not in output]
            runtime.update(
                status="ok" if completed.returncode == 0 and not unresolved and not missing_sonames else "broken",
                unresolved=unresolved,
                missing_sonames=missing_sonames,
            )
            if completed.returncode != 0:
                problems.append(f"the ONNX Runtime CUDA provider dependency probe exited {completed.returncode}")
            if unresolved:
                problems.append("the ONNX Runtime CUDA provider has unresolved libraries: " + ", ".join(unresolved))
            if missing_sonames:
                problems.append("the ONNX Runtime CUDA provider is not linked to: " + ", ".join(missing_sonames))

    ok = not problems
    return {
        "ok": ok,
        "detail": (
            "Pinned ALIKED feature and brute-force matcher models passed SHA-256 verification; CUDA provider linkage is complete."
            if ok
            else "ALIKED recovery is not ready: " + "; ".join(problems) + "."
        ),
        "model_root": str(COLMAP_MODEL_ROOT),
        "models": model_results,
        "runtime": runtime,
    }


def colmap_learned_recovery_readiness() -> dict[str, Any]:
    """Return build-safe recovery readiness plus the approved repair offer."""

    result = _colmap_learned_recovery_check()
    if result.get("ok"):
        return {**result, "install": None}
    return {**result, "install": _colmap_install_offer(repair=True)}


def _colmap_check() -> dict[str, Any]:
    purpose = (
        "GPU-accelerated map-build engine. Uses CUDA (feature extraction, matching, dense stereo) to reconstruct "
        "surveys the bundled MicMac cannot, far faster and more accurately on weak vegetation."
    )
    colmap_bin = COLMAP_ENV / "bin" / "colmap"
    if not _gpu_present():
        return {
            "status": "unavailable",
            "detail": "No NVIDIA GPU detected, so the GPU engine is not offered. Map builds use the bundled MicMac (CPU) engine.",
            "version": None, "purpose": purpose,
            "install": {"kind": "manual", "action": "Add an NVIDIA GPU (with driver) to enable the COLMAP GPU engine.", "command": None, "requires_approval": False},
        }
    candidate = colmap_bin if colmap_bin.exists() else None
    if candidate is not None and candidate.exists():
        if _INSTALL_CONTEXT is not None:
            probe = _run_hardware_probe_supervised("probe_colmap_cuda", str(candidate))
        else:
            from .hardware import probe_colmap_cuda

            probe = probe_colmap_cuda(str(candidate))
        learned_probe = _colmap_learned_recovery_check() if probe.get("usable") else None
        if probe.get("usable") and learned_probe and learned_probe.get("ok"):
            return {
                "status": "ok",
                "detail": (
                    f"COLMAP CUDA engine verified at {candidate}; a live GPU SIFT probe completed and the "
                    "ALIKED models and CUDA provider linkage passed their offline readiness checks."
                ),
                "version": probe.get("version"),
                "purpose": purpose,
                "capability_probe": probe,
                "learned_recovery_probe": learned_probe,
                "install": None,
            }
        if probe.get("usable"):
            return {
                "status": "fixable",
                "detail": (
                    f"COLMAP's live CUDA SIFT probe passed at {candidate}, but safe forest recovery is unavailable. "
                    f"{learned_probe.get('detail') if learned_probe else 'The ALIKED readiness probe did not run.'}"
                ),
                "version": probe.get("version"),
                "purpose": purpose,
                "capability_probe": probe,
                "learned_recovery_probe": learned_probe,
                "install": _colmap_install_offer(repair=True),
            }
        return {
            "status": "fixable",
            "detail": f"COLMAP exists at {candidate}, but its live CUDA capability probe failed: {probe.get('detail')}",
            "version": probe.get("version"),
            "purpose": purpose,
            "capability_probe": probe,
            "install": _colmap_install_offer(repair=True),
        }
    if not _colmap_managed_platform_supported():
        return {
            "status": "unavailable",
            "detail": f"No verified managed CUDA COLMAP artifact is available for {platform.system()} {platform.machine()}.",
            "version": None,
            "purpose": purpose,
            "install": None,
        }
    return {
        "status": "missing",
        "detail": "NVIDIA GPU detected but the COLMAP GPU engine is not installed; map builds fall back to MicMac (CPU).",
        "version": None,
        "purpose": purpose,
        "install": _colmap_install_offer(repair=False),
    }


def _install_colmap_learned_models(log: OperationLog) -> list[dict[str, Any]]:
    if _INSTALL_CONTEXT is None:
        raise RuntimeError("COLMAP recovery models may only be downloaded by an approved managed dependency install.")
    COLMAP_MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    installed: list[dict[str, Any]] = []
    for index, artifact in enumerate(COLMAP_LEARNED_MODELS):
        _raise_if_install_cancelled()
        destination = COLMAP_MODEL_ROOT / str(artifact["filename"])
        if destination.is_file() and sha256_file(destination) == artifact["sha256"]:
            reused = True
        else:
            reused = False
            progress = 66 + round(8 * index / max(1, len(COLMAP_LEARNED_MODELS)))
            _emit_install_progress(
                "downloading-models",
                progress,
                f"Downloading and verifying {artifact['name']} from the pinned COLMAP release.",
            )
            _download_verified(
                str(artifact["url"]),
                destination,
                str(artifact["sha256"]),
                max_bytes=int(artifact["max_bytes"]),
            )
        installed.append(
            {
                "name": artifact["name"],
                "path": str(destination),
                "sha256": artifact["sha256"],
                "reused": reused,
            }
        )
        log.external_write(
            destination,
            f"Stored checksum-verified {artifact['name']} for offline COLMAP recovery builds.",
            f"Delete {destination} to remove this model.",
        )
    return installed


def _install_colmap_engine(log: OperationLog) -> dict[str, Any]:
    """Create the CUDA COLMAP env (plus the deps its conda package under-declares:
    libfaiss/openimageio/mkl) and bridge faiss's MKL .so.2 sonames, then verify
    the binary actually starts."""
    if not _colmap_managed_platform_supported():
        return {"ok": False, "error": f"Managed CUDA COLMAP installation is unsupported on {platform.system()} {platform.machine()}."}
    _emit_install_progress("preflight", 10, "Checking the platform and managed CUDA environment.")
    tool = _find_conda_tool()
    if tool is None:
        bootstrap = _bootstrap_micromamba(log)
        if not bootstrap.get("ok"):
            return bootstrap
        tool = _find_conda_tool()
    if tool is None:
        return {"ok": False, "error": "No conda-compatible installer is available."}
    flavor, executable = tool
    TOOLS_ROOT.mkdir(parents=True, exist_ok=True)
    subcommand = "install" if COLMAP_ENV.exists() else "create"
    command = [executable, subcommand, "-y", "-p", str(COLMAP_ENV), "-c", "conda-forge", *COLMAP_SPECS]
    _emit_install_progress("solving", 28, "Resolving the pinned COLMAP, GDAL, and PDAL environment from conda-forge.")
    env = dict(os.environ)
    env.setdefault("MAMBA_ROOT_PREFIX", str(TOOLS_ROOT / "mamba_root"))
    completed = _run_supervised(command, capture_output=True, text=True, timeout=COLMAP_INSTALL_TIMEOUT_S, check=False, env=env)
    output_tail = "\n".join(((completed.stdout or "") + "\n" + (completed.stderr or "")).strip().splitlines()[-10:])
    log.package_install("conda-forge::" + " ".join(COLMAP_SPECS), command, "succeeded" if completed.returncode == 0 else f"failed with exit {completed.returncode}")
    if completed.returncode != 0:
        return {"ok": False, "command": " ".join(command), "output": output_tail}
    # faiss's MKL build wants the .so.2 sonames; the env ships .so/.so.3.
    lib = COLMAP_ENV / "lib"
    for name in ("libmkl_intel_lp64", "libmkl_sequential", "libmkl_core"):
        _raise_if_install_cancelled()
        want = lib / f"{name}.so.2"
        if not want.exists():
            src = next(iter(sorted(lib.glob(f"{name}.so*"))), None)
            if src is not None:
                try:
                    want.symlink_to(src.name)
                except OSError:
                    pass
    models = _install_colmap_learned_models(log)
    try:
        from .hardware import reset_hardware_cache

        _raise_if_install_cancelled()
        _emit_install_progress("verifying", 82, "Running a live COLMAP CUDA SIFT capability probe.")
        reset_hardware_cache()
        probe = _run_hardware_probe_supervised("probe_colmap_cuda", str(COLMAP_ENV / "bin" / "colmap"))
        _raise_if_install_cancelled()
        learned_probe = _colmap_learned_recovery_check() if probe.get("usable") else None
        probe["learned_recovery"] = learned_probe
        ok = bool(probe.get("usable") and learned_probe and learned_probe.get("ok"))
    except DependencyInstallCancelled:
        raise
    except Exception as exc:
        probe = {"usable": False, "detail": str(exc)}
        ok = False
    if not ok:
        output_tail += "\nPost-install CUDA verification failed: " + str(
            (probe.get("learned_recovery") or {}).get("detail") or probe.get("detail")
        )
    if ok:
        _record_installation(
            "colmap",
            {
                "version": COLMAP_VERSION,
                "source": "conda-forge",
                "specs": COLMAP_SPECS,
                "paths": [str(COLMAP_ENV), str(COLMAP_MODEL_ROOT)],
                "capability_probe": probe,
                "models": models,
            },
        )
    log.record("dependency-install", "COLMAP GPU engine install " + ("verified" if ok else "failed verification"),
               env=str(COLMAP_ENV), rollback=f"Delete {COLMAP_ENV} to remove the GPU engine.")
    return {
        "ok": ok,
        "command": " ".join(command),
        "output": output_tail,
        "capability_probe": probe,
        "models": models,
    }


def _odm_check() -> dict[str, Any]:
    purpose = (
        "Optional fallback map-build engine. When the bundled MicMac stack cannot reconstruct a survey "
        "(e.g. weak vegetation networks), OpenDroneMap can produce the georeferenced orthomosaic instead."
    )
    found = detect_odm()
    if found:
        where = found["runtime"] if found["kind"] == "native" else f"{found['runtime']} ({found['image']})"
        probe_command = (
            [str(found["runtime"]), "--help"]
            if found["kind"] == "native"
            else [str(found["runtime"]), "image", "inspect", str(found["image"])]
        )
        try:
            probe = _run_probe(probe_command, capture_output=True, text=True, timeout=30, check=False)
            probe_ok = probe.returncode == 0
        except DependencyInstallCancelled:
            raise
        except Exception:
            probe_ok = False
        if probe_ok:
            return {
                "status": "ok",
                "detail": f"OpenDroneMap capability probe passed via {found['kind']}: {where}",
                "version": None,
                "purpose": purpose,
                "capability_probe": {"ok": True, "command": probe_command},
                "install": None,
            }
        return {
            "status": "unavailable",
            "detail": f"An ODM {found['kind']} runtime was found at {where}, but its executable/image capability probe failed.",
            "version": None,
            "purpose": purpose,
            "capability_probe": {"ok": False, "command": probe_command},
            "install": {
                "kind": "manual",
                "action": "Repair the native ODM command or pull the opendronemap/odm image, then retry the system check.",
                "command": "docker pull opendronemap/odm" if found["kind"] == "container" else None,
                "requires_approval": False,
            },
        }
    return {
        "status": "unavailable",
        "detail": "No OpenDroneMap found. dronestrata builds maps with the bundled MicMac engine; ODM is an optional fallback.",
        "version": None,
        "purpose": purpose,
        "install": {
            "kind": "manual",
            "action": (
                "Install a container runtime (Docker or Podman) and pull the ODM image "
                "('docker pull opendronemap/odm'), or run WebODM. dronestrata will auto-detect and offer it as a "
                "fallback engine. Not installable from here without a container runtime/root."
            ),
            "command": "docker pull opendronemap/odm",
            "requires_approval": False,
        },
    }


def _conda_runtime_check() -> dict[str, Any]:
    found = _find_conda_tool()
    if found:
        return {
            "status": "ok",
            "detail": f"Conda-compatible installer available: {found[0]} at {found[1]}",
            "version": None,
            "purpose": "Creates the local .dronestrata_tools env used to install binary tools without apt or root.",
            "install": None,
        }
    try:
        url, checksum = _micromamba_artifact()
    except RuntimeError as exc:
        return {
            "status": "unavailable",
            "detail": str(exc),
            "version": None,
            "purpose": "Creates local no-root environments for binary tools.",
            "install": None,
        }
    return {
        "status": "fixable",
        "detail": f"No conda/mamba/micromamba found. dronestrata can install checksum-verified micromamba {MICROMAMBA_VERSION} inside its persistent local data root.",
        "version": None,
        "purpose": "Creates the local .dronestrata_tools env used to install binary tools without apt or root.",
        "install": {
            "kind": "bootstrap",
            "action": f"Download official micromamba {MICROMAMBA_VERSION}, verify SHA-256, and install it into {TOOLS_ROOT}. Package files and system directories are untouched.",
            "command": f"download {url} -> {MICROMAMBA_LOCAL}",
            "requires_approval": True,
            "sha256": checksum,
            "storage": _install_storage("micromamba"),
        },
    }


# dependency name -> (binary, version probe args, conda-forge specs)
# libjxl is pinned for imagemagick: the current conda-forge imagemagick build
# links libjxl.so.0.11 but resolves libjxl 0.12 when unpinned, leaving
# `convert` unable to start. Drop the pin once upstream repairs the build.
_CONDA_TOOLS: dict[str, tuple[str, list[str], list[str]]] = {
    "make": ("make", ["--version"], ["make=4.4.*"]),
    "exiftool": ("exiftool", ["-ver"], ["exiftool"]),
    "exiv2": ("exiv2", ["--version"], ["exiv2"]),
    "imagemagick": ("convert", ["--version"], ["imagemagick", "libjxl=0.11"]),
    "gdal": ("gdal_translate", ["--version"], ["gdal=3.13.1", "numpy=2.5.1"]),
    "pdal": ("pdal", ["--version"], ["pdal"]),
}


def _tool_runs(executable: str, version_args: list[str]) -> bool:
    """True when the binary actually executes (broken conda solves and missing
    shared libraries make binaries that exist but cannot start)."""
    env = dict(os.environ)
    for root in (TOOLS_ENV_BIN, MICMAC_BUILD_ENV / "bin", TOOLS_ROOT / "env_colmap" / "bin"):
        bin_str = str(root)
        if root.is_dir() and bin_str not in env.get("PATH", "").split(os.pathsep):
            env["PATH"] = bin_str + os.pathsep + env.get("PATH", "")
    try:
        return _run_probe([executable, *version_args], capture_output=True, timeout=30, check=False, env=env).returncode == 0
    except DependencyInstallCancelled:
        raise
    except Exception:
        return False


def _conda_tool_check(name: str, purpose: str) -> dict[str, Any]:
    binary, version_args, specs = _CONDA_TOOLS[name]
    package_display = " ".join(specs)
    bootstrap_note = "" if _find_conda_tool() else " micromamba will be bootstrapped first (~5 MB download)."
    install = {
        "kind": "conda",
        "action": f"Install {package_display} from conda-forge into the persistent local env ({TOOLS_ENV}). No apt, no root.{bootstrap_note}",
        "command": f"micromamba install -y -p {TOOLS_ENV} -c conda-forge {package_display}",
        "requires_approval": True,
        "storage": _install_storage(name),
    }
    found = _which_tool(binary)
    if found and _tool_runs(found, version_args):
        return {"status": "ok", "detail": f"'{binary}' available: {found}", "version": None, "purpose": purpose, "install": None}
    if found:
        return {
            "status": "fixable",
            "detail": f"'{binary}' exists at {found} but fails to run (likely a broken tools-env solve). Reinstalling repairs the env.",
            "version": None,
            "purpose": purpose,
            "install": {**install, "action": "Reinstall " + install["action"][len("Install "):]},
        }
    return {
        "status": "missing",
        "detail": f"'{binary}' was not found on PATH or in the dronestrata tools env.",
        "version": None,
        "purpose": purpose,
        "install": install,
    }


def _gdal_check() -> dict[str, Any]:
    purpose = "Produces RGBA/nodata GeoTIFFs, assigns UTM georeferencing, and validates the CPU-engine product contract."
    result = _conda_tool_check("gdal", purpose)
    if result["status"] != "ok":
        return result
    capabilities: dict[str, str] = {}
    for binary in ("gdal_translate", "gdalwarp"):
        found = _which_tool(binary)
        if not found or not _tool_runs(found, ["--version"]):
            specs = " ".join(_CONDA_TOOLS["gdal"][2])
            return {
                "status": "fixable",
                "detail": f"GDAL is incomplete: '{binary}' could not execute. Reinstalling the pinned environment repairs both raster tools.",
                "version": None,
                "purpose": purpose,
                "capability_probe": {"ok": False, "missing_or_broken": binary},
                "install": {
                    "kind": "conda",
                    "action": f"Install {specs} from conda-forge into the local no-root tools environment.",
                    "command": f"micromamba install -y -p {TOOLS_ENV} -c conda-forge {specs}",
                    "requires_approval": True,
                    "storage": _install_storage("gdal"),
                },
            }
        capabilities[binary] = found
    result["detail"] = "GDAL raster product tools are executable: gdal_translate and gdalwarp."
    result["capability_probe"] = {"ok": True, "executables": capabilities}
    return result


def _python_version_check() -> dict[str, Any]:
    ok = sys.version_info >= (3, 11)
    return {
        "status": "ok" if ok else "missing",
        "detail": f"Python {sys.version.split()[0]} ({sys.executable})",
        "version": sys.version.split()[0],
        "purpose": "dronestrata requires Python 3.11 or newer.",
        "install": None
        if ok
        else {
            "kind": "manual",
            "action": "Install Python 3.11+ and recreate the virtual environment.",
            "command": None,
            "requires_approval": False,
        },
    }


# name -> (label, base-required, check callable)
_REGISTRY: dict[str, tuple[str, bool, Any]] = {
    "python": ("Python 3.11+", True, _python_version_check),
    "pillow": ("Pillow (image analysis)", True, lambda: _python_package_check("PIL", PILLOW_SPEC, "Pillow", "Reads photo pixels for texture/brightness checks and EXIF for capture QA.")),
    "exifread": ("exifread (EXIF metadata)", True, lambda: _python_package_check("exifread", EXIFREAD_SPEC, "exifread", "Fallback EXIF reader for GPS and capture-time metadata.")),
    "numpy": ("NumPy (QA and orthorectification)", True, lambda: _python_package_check("numpy", NUMPY_SPEC, "NumPy", "Array runtime used by orthorectification and shared quality analysis.")),
    "mm3d": ("MicMac (mm3d)", False, _mm3d_check),
    "make": ("GNU Make", False, lambda: _conda_tool_check("make", "MicMac's Tapioca/Tapas/Malt generate a Makefile and run 'make -j' to parallelize; without it every map build fails at the first matching step.")),
    "micromamba": ("Conda runtime (micromamba)", False, _conda_runtime_check),
    "exiftool": ("ExifTool", False, lambda: _conda_tool_check("exiftool", "MicMac uses ExifTool to read camera metadata for some orientation commands.")),
    "exiv2": ("Exiv2", False, lambda: _conda_tool_check("exiv2", "EXIF utility used by several MicMac processing steps.")),
    "imagemagick": ("ImageMagick (convert)", False, lambda: _conda_tool_check("imagemagick", "MicMac uses ImageMagick's convert for raster format conversion in some pipelines.")),
    "gdal": ("GDAL raster tools", False, _gdal_check),
    "pdal": ("PDAL point-cloud tools", False, lambda: _conda_tool_check("pdal", "Cleans and rasterizes the dense point cloud before orthorectification.")),
    "powershell": ("Windows PowerShell (MTP bridge)", False, _powershell_check),
    "colmap": ("COLMAP (GPU engine)", False, _colmap_check),
    "odm": ("OpenDroneMap (fallback engine)", False, _odm_check),
}

_REQUIRED_FOR: dict[str, list[str]] = {
    "python": ["base"],
    "pillow": ["base"],
    "exifread": ["base"],
    "numpy": ["base"],
    "mm3d": ["micmac"],
    "make": ["micmac"],
    "gdal": ["micmac"],
    "pdal": ["colmap"],
    "exiftool": ["micmac:metadata"],
    "exiv2": ["micmac:metadata"],
    "imagemagick": ["micmac:raster-conversion"],
    "colmap": ["colmap"],
    "odm": ["odm"],
    "micromamba": ["managed-installs"],
    "powershell": ["dji-fly-mtp"],
}

# Extra engines contributed by dronestrata.plugins, mapped to the dependency
# checks that gate them. Empty in a plain installation.
_PLUGIN_ENGINE_DEPENDENCIES: dict[str, list[str]] = {}


def register_plugin_dependency(
    name: str,
    label: str,
    check: Any,
    *,
    required: bool = False,
    required_for: list[str] | None = None,
) -> None:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Dependency name must not be empty.")
    if key in _REGISTRY:
        raise ValueError(f"Dependency name {key!r} is already registered.")
    if not callable(check):
        raise ValueError(f"Dependency {key!r} must provide a callable check.")
    _REGISTRY[key] = (str(label), bool(required), check)
    if required_for:
        _REQUIRED_FOR[key] = [str(item) for item in required_for]


def register_plugin_engine_dependencies(engine: str, dependencies: list[str]) -> None:
    key = str(engine).strip().lower()
    if not key:
        raise ValueError("Engine name must not be empty.")
    if key in {"micmac", "colmap", "odm"}:
        raise ValueError(f"Engine name {key!r} is reserved for a built-in engine.")
    _PLUGIN_ENGINE_DEPENDENCIES[key] = [str(item).strip().lower() for item in dependencies]


def _engine_readiness(checks: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {item["name"]: item for item in checks}

    def engine(name: str, dependencies: list[str]) -> dict[str, Any]:
        blockers = []
        for dependency in dependencies:
            check = by_name.get(dependency)
            if check is None:
                blockers.append(
                    {
                        "name": dependency,
                        "label": dependency,
                        "status": "unknown",
                        "detail": "This engine dependency was not included in the system check.",
                    }
                )
            elif check["status"] != "ok":
                blockers.append(
                    {
                        "name": dependency,
                        "label": check["label"],
                        "status": check["status"],
                        "detail": check["detail"],
                    }
                )
        usable = not blockers
        unavailable = bool(blockers) and all(item["status"] == "unavailable" for item in blockers)
        return {
            "engine": name,
            "usable": usable,
            "status": "ready" if usable else "unavailable" if unavailable else "blocked",
            "required_dependencies": dependencies,
            "blockers": blockers,
        }

    engines = {
        "micmac": engine("micmac", ["mm3d", "make", "gdal", "exiftool", "exiv2", "imagemagick"]),
        "colmap": engine("colmap", ["colmap", "gdal", "pdal"]),
        "odm": engine("odm", ["odm"]),
    }
    for plugin_name, plugin_dependencies in _PLUGIN_ENGINE_DEPENDENCIES.items():
        if plugin_name not in engines:
            engines[plugin_name] = engine(plugin_name, list(plugin_dependencies))
    if _INSTALL_CONTEXT is not None:
        hardware_recommended = "colmap" if engines["colmap"]["usable"] else "micmac"
    else:
        try:
            from .hardware import detect_hardware

            hardware_recommended = str(detect_hardware().get("recommended", {}).get("engine") or "micmac")
        except Exception:
            hardware_recommended = "micmac"
    preference = [hardware_recommended, "colmap", "micmac", "odm"]
    recommended = next((name for name in dict.fromkeys(preference) if engines.get(name, {}).get("usable")), None)
    base_blockers = [
        {
            "name": item["name"],
            "label": item["label"],
            "status": item["status"],
            "detail": item["detail"],
        }
        for item in checks
        if "base" in item.get("required_for", []) and item["status"] != "ok"
    ]
    return {
        "base_ready": not base_blockers,
        "base_blockers": base_blockers,
        "any_usable": any(item["usable"] for item in engines.values()),
        "hardware_recommended_engine": hardware_recommended,
        "recommended_engine": recommended,
        "engines": engines,
    }


def dependency_status() -> dict[str, Any]:
    checks = []
    for name, (label, required, check) in _REGISTRY.items():
        _raise_if_install_cancelled()
        result = {
            "name": name,
            "label": label,
            "required": required,
            "required_for": list(_REQUIRED_FOR.get(name, [])),
        }
        try:
            result.update(check())
        except DependencyInstallCancelled:
            raise
        except Exception as exc:
            result.update({"status": "unknown", "detail": f"Check failed: {exc}", "version": None, "install": None})
        checks.append(result)
    _raise_if_install_cancelled()
    readiness = _engine_readiness(checks)
    _raise_if_install_cancelled()
    ok = bool(readiness["base_ready"] and readiness["any_usable"])
    if not readiness["base_ready"]:
        labels = ", ".join(item["label"] for item in readiness["base_blockers"])
        summary = f"Base dependencies are missing or broken: {labels}."
    elif not readiness["any_usable"]:
        summary = "Base dependencies are ready, but no verified map engine is usable. Install or repair MicMac, CUDA COLMAP, or ODM."
    else:
        summary = f"Ready to build with {str(readiness['recommended_engine']).upper()}."
    return {
        "ok": ok,
        "checks": checks,
        "engine_readiness": readiness,
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "managed_binary_installs_supported": (platform.system().lower(), {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())) in _MICROMAMBA_ARTIFACTS,
            "managed_micmac_build_supported": _micmac_platform_supported(),
        },
        "managed": managed_dependency_metadata(),
        "summary": summary,
    }


def _pip_install(pip_spec: str, log: OperationLog) -> dict[str, Any]:
    _emit_install_progress("installing", 30, f"Installing {pip_spec} into the dronestrata Python environment.")
    command = [sys.executable, "-m", "pip", "install", pip_spec]
    completed = _run_supervised(command, capture_output=True, text=True, timeout=PIP_INSTALL_TIMEOUT_S, check=False)
    output_tail = "\n".join(((completed.stdout or "") + "\n" + (completed.stderr or "")).strip().splitlines()[-12:])
    ok = completed.returncode == 0
    _emit_install_progress("verifying", 82, f"Verifying {pip_spec}.")
    log.package_install(pip_spec, command, "succeeded" if ok else f"failed with exit {completed.returncode}")
    return {"ok": ok, "command": " ".join(command), "output": output_tail}


def _bootstrap_micromamba(log: OperationLog) -> dict[str, Any]:
    if MICROMAMBA_LOCAL.exists() and os.access(MICROMAMBA_LOCAL, os.X_OK):
        return {"ok": True, "command": None, "output": f"micromamba already present at {MICROMAMBA_LOCAL}."}
    url, expected_sha256 = _micromamba_artifact()
    _emit_install_progress("downloading", 25, f"Downloading checksum-pinned micromamba {MICROMAMBA_VERSION}.")
    TOOLS_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TOOLS_ROOT) as tmp:
        archive = Path(tmp) / "micromamba.tar.bz2"
        _download_verified(url, archive, expected_sha256, max_bytes=32 * 1024**2)
        _emit_install_progress("extracting", 60, "Checksum verified; extracting the managed installer.")
        _raise_if_install_cancelled()
        with tarfile.open(archive, "r:bz2") as tar:
            member = tar.getmember("bin/micromamba")
            member.name = "micromamba"
            try:
                tar.extract(member, path=tmp, filter="data")
            except TypeError:  # Python 3.11 before the tarfile filter backport
                tar.extract(member, path=tmp)
        _raise_if_install_cancelled()
        staged = Path(tmp) / "micromamba"
        staged.chmod(0o755)
        os.replace(staged, MICROMAMBA_LOCAL)
    probe = _run_supervised([str(MICROMAMBA_LOCAL), "--version"], capture_output=True, text=True, timeout=30, check=False)
    _emit_install_progress("verifying", 82, "Running the managed micromamba capability probe.")
    if probe.returncode != 0:
        MICROMAMBA_LOCAL.unlink(missing_ok=True)
        return {"ok": False, "error": "The verified micromamba artifact could not execute on this host."}
    _record_installation(
        "micromamba",
        {
            "version": MICROMAMBA_VERSION,
            "source": url,
            "sha256": expected_sha256,
            "paths": [str(MICROMAMBA_LOCAL)],
        },
    )
    log.record(
        "dependency-bootstrap",
        "Downloaded standalone micromamba into the persistent managed tools directory.",
        url=url,
        sha256=expected_sha256,
        path=str(MICROMAMBA_LOCAL),
        rollback=f"Delete {TOOLS_ROOT} to remove micromamba and every tool it installed.",
    )
    return {
        "ok": True,
        "command": f"download {url}",
        "output": f"micromamba {MICROMAMBA_VERSION} installed and checksum verified at {MICROMAMBA_LOCAL}.",
        "sha256": expected_sha256,
    }


def _desired_conda_specs(dependency: str) -> list[str]:
    """Specs for the requested tool plus every tool already present in the env.

    Solving them together in one transaction keeps the env consistent —
    incremental single-package installs can silently break earlier tools.
    """
    specs = list(_CONDA_TOOLS[dependency][2])
    for other, (binary, _args, other_specs) in _CONDA_TOOLS.items():
        if other != dependency and (TOOLS_ENV_BIN / binary).exists():
            for spec in other_specs:
                if spec not in specs:
                    specs.append(spec)
    return specs


def _verify_conda_tool(dependency: str) -> str | None:
    """Return an error message when the tool cannot actually execute."""
    binary, version_args, _specs = _CONDA_TOOLS[dependency]
    found = _which_tool(binary)
    if not found:
        return f"'{binary}' is still not present after the install."
    if not _tool_runs(found, version_args):
        return f"'{binary}' was installed but fails to run — the tools env may need to be rebuilt (delete {TOOLS_ENV} and reinstall)."
    if dependency == "gdal":
        warp = _which_tool("gdalwarp")
        if not warp or not _tool_runs(warp, ["--version"]):
            return "'gdalwarp' is missing or cannot run after the GDAL install."
    return None


def _conda_install(dependency: str, log: OperationLog) -> dict[str, Any]:
    tool = _find_conda_tool()
    bootstrap_output = ""
    if tool is None:
        bootstrap = _bootstrap_micromamba(log)
        if not bootstrap.get("ok"):
            return bootstrap
        bootstrap_output = str(bootstrap.get("output") or "") + "\n"
        tool = _find_conda_tool()
    if tool is None:
        return {"ok": False, "error": "No conda-compatible installer is available and micromamba could not be bootstrapped."}
    flavor, executable = tool
    TOOLS_ROOT.mkdir(parents=True, exist_ok=True)
    specs = _desired_conda_specs(dependency)
    _emit_install_progress("solving", 28, f"Resolving a compatible conda-forge environment for {dependency}.")
    subcommand = "install" if TOOLS_ENV.exists() else "create"
    command = [executable, subcommand, "-y", "-p", str(TOOLS_ENV), "-c", "conda-forge", *specs]
    env = dict(os.environ)
    env.setdefault("MAMBA_ROOT_PREFIX", str(TOOLS_ROOT / "mamba_root"))
    completed = _run_supervised(command, capture_output=True, text=True, timeout=CONDA_INSTALL_TIMEOUT_S, check=False, env=env)
    ok = completed.returncode == 0
    output_tail = "\n".join(((completed.stdout or "") + "\n" + (completed.stderr or "")).strip().splitlines()[-12:])
    log.package_install(f"conda-forge::{' '.join(specs)}", command, "succeeded" if ok else f"failed with exit {completed.returncode}")
    if ok:
        _emit_install_progress("verifying", 84, f"Verifying the installed {dependency} executable.")
        activate_tools_env()
        verify_error = _verify_conda_tool(dependency)
        if verify_error:
            ok = False
            output_tail += f"\nPost-install verification failed: {verify_error}"
        else:
            _record_installation(
                "micmac-tools",
                {
                    "version": "conda-forge resolved environment",
                    "source": "conda-forge",
                    "specs": specs,
                    "requested_dependency": dependency,
                    "paths": [str(TOOLS_ENV)],
                },
            )
    return {"ok": ok, "command": " ".join(command), "output": (bootstrap_output + output_tail).strip()}


def _safe_extract_micmac_source(archive: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            _raise_if_install_cancelled()
            target = (destination / member.name).resolve(strict=False)
            if not target.is_relative_to(root):
                raise RuntimeError(f"MicMac source archive contains an unsafe path: {member.name}")
            if member.issym() or member.islnk():
                link_target = (target.parent / member.linkname).resolve(strict=False)
                if not link_target.is_relative_to(root):
                    raise RuntimeError(f"MicMac source archive contains an unsafe link: {member.name}")
            elif not (member.isfile() or member.isdir()):
                raise RuntimeError(f"MicMac source archive contains an unsupported special file: {member.name}")
        for member in members:
            _raise_if_install_cancelled()
            try:
                bundle.extract(member, destination, filter="data")
            except TypeError:  # Python 3.11 before the tarfile filter backport
                bundle.extract(member, destination)
    roots = [item for item in destination.iterdir() if item.is_dir()]
    if len(roots) != 1 or not (roots[0] / "CMakeLists.txt").is_file():
        raise RuntimeError("MicMac source archive has an unexpected layout.")
    return roots[0]


def _managed_micmac_target() -> bool:
    target = MICMAC_ROOT.resolve(strict=False)
    return target == MANAGED_MICMAC_ROOT.resolve(strict=False) and target.parent == TOOLS_ROOT.resolve(strict=False)


def _install_micmac_source(log: OperationLog) -> dict[str, Any]:
    _emit_install_progress("preflight", 10, "Checking platform and disk space for the MicMac CPU engine.")
    if not _micmac_platform_supported():
        return {"ok": False, "error": f"No verified managed MicMac build supports {platform.system()} {platform.machine()}."}
    if not _managed_micmac_target():
        return {"ok": False, "error": f"Refusing to install MicMac outside the persistent managed tools root: {MICMAC_ROOT}"}
    preflight = storage_preflight(TOOLS_ROOT, MICMAC_WORKING_SPACE_BYTES)
    if not preflight["ok"]:
        return {
            "ok": False,
            "error": f"MicMac needs {preflight['required']} working space plus {preflight['reserve']} reserve; free {preflight['free']}.",
            "storage": preflight,
        }

    tool = _find_conda_tool()
    if tool is None:
        bootstrap = _bootstrap_micromamba(log)
        if not bootstrap.get("ok"):
            return bootstrap
        tool = _find_conda_tool()
    if tool is None:
        return {"ok": False, "error": "No conda-compatible installer is available for the local MicMac build toolchain."}
    _flavor, executable = tool
    TOOLS_ROOT.mkdir(parents=True, exist_ok=True)
    TOOLS_CACHE.mkdir(parents=True, exist_ok=True)
    for stale in TOOLS_CACHE.glob("micmac-build-*"):
        if stale.is_dir() and not stale.is_symlink():
            shutil.rmtree(stale, ignore_errors=True)
    source_archive = TOOLS_CACHE / f"micmac-{MICMAC_SOURCE_COMMIT}.tar.gz"
    if source_archive.exists() and sha256_file(source_archive) != MICMAC_SOURCE_SHA256:
        source_archive.unlink()
    _raise_if_install_cancelled()
    if not source_archive.exists():
        _emit_install_progress("downloading", 22, "Downloading the checksum-pinned MicMac source archive.")
        _download_verified(
            MICMAC_SOURCE_URL,
            source_archive,
            MICMAC_SOURCE_SHA256,
            max_bytes=384 * 1024**2,
        )

    env = dict(os.environ)
    env.setdefault("MAMBA_ROOT_PREFIX", str(TOOLS_ROOT / "mamba_root"))
    env["PATH"] = str(TOOLS_ENV_BIN) + os.pathsep + env.get("PATH", "")
    env_command = [
        executable,
        "install" if MICMAC_BUILD_ENV.exists() else "create",
        "-y",
        "-p",
        str(MICMAC_BUILD_ENV),
        "-c",
        "conda-forge",
        *MICMAC_BUILD_SPECS,
    ]
    _emit_install_progress("toolchain", 38, "Preparing the private C/C++ build toolchain.")
    solved = _run_supervised(
        env_command,
        capture_output=True,
        text=True,
        timeout=CONDA_INSTALL_TIMEOUT_S,
        check=False,
        env=env,
    )
    if solved.returncode != 0:
        tail = "\n".join(((solved.stdout or "") + "\n" + (solved.stderr or "")).splitlines()[-15:])
        return {"ok": False, "command": " ".join(env_command), "output": tail, "storage": preflight}
    _raise_if_install_cancelled()

    build_env = dict(env)
    build_env["PATH"] = str(MICMAC_BUILD_ENV / "bin") + os.pathsep + build_env["PATH"]
    build_root = TOOLS_CACHE / f"micmac-build-{uuid.uuid4().hex[:8]}"
    build_root.mkdir(parents=True)
    command_text: list[str] = [" ".join(env_command)]
    output_tail = ""
    try:
        _emit_install_progress("extracting", 52, "Extracting the verified MicMac source archive.")
        source = _safe_extract_micmac_source(source_archive, build_root / "source")
        build = source / "build"
        configure = [
            executable,
            "run",
            "-p",
            str(MICMAC_BUILD_ENV),
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            "-DWITH_QT5=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        configured = _run_supervised(
            configure,
            capture_output=True,
            text=True,
            timeout=CONDA_INSTALL_TIMEOUT_S,
            check=False,
            env=build_env,
        )
        command_text.append(" ".join(configure))
        output_tail = "\n".join(((configured.stdout or "") + "\n" + (configured.stderr or "")).splitlines()[-15:])
        if configured.returncode != 0:
            return {"ok": False, "command": " && ".join(command_text), "output": output_tail, "storage": preflight}
        _emit_install_progress("building", 62, "Building MicMac locally. This is the longest step and can take several hours.")
        build_command = [
            executable,
            "run",
            "-p",
            str(MICMAC_BUILD_ENV),
            "cmake",
            "--build",
            str(build),
            "--target",
            "install",
            "--parallel",
            str(max(1, min(8, os.cpu_count() or 1))),
        ]
        built, output_tail = _run_logged(
            build_command,
            build_root / "micmac-build.log",
            timeout=MICMAC_BUILD_TIMEOUT_S,
            env=build_env,
        )
        command_text.append(" ".join(build_command))
        if built.returncode != 0:
            return {"ok": False, "command": " && ".join(command_text), "output": output_tail, "storage": preflight}
        _emit_install_progress("verifying", 88, "Running the MicMac command and capability probes.")
        for directory in (source / "bin", source / "binaire-aux" / "linux", source / "binaire-aux" / "SiftGpu"):
            if directory.is_dir():
                for item in directory.rglob("*"):
                    _raise_if_install_cancelled()
                    if item.is_file():
                        item.chmod(item.stat().st_mode | 0o111)
        probe = _probe_mm3d(source / "bin" / "mm3d")
        if not probe["ok"]:
            return {
                "ok": False,
                "command": " && ".join(command_text),
                "output": output_tail + "\nPost-build probe failed: " + probe["detail"],
                "capability_probe": probe,
                "storage": preflight,
            }
        shutil.rmtree(build, ignore_errors=True)
        MICMAC_ROOT.parent.mkdir(parents=True, exist_ok=True)
        displaced = MICMAC_ROOT.parent / f".micmac-old-{uuid.uuid4().hex[:8]}"
        had_previous = MICMAC_ROOT.exists()
        if had_previous:
            os.replace(MICMAC_ROOT, displaced)
        try:
            _raise_if_install_cancelled()
            os.replace(source, MICMAC_ROOT)
            installed_probe = _probe_mm3d(BUNDLED_MM3D)
            if not installed_probe["ok"]:
                raise RuntimeError(installed_probe["detail"])
        except Exception:
            if MICMAC_ROOT.exists():
                shutil.rmtree(MICMAC_ROOT, ignore_errors=True)
            if had_previous and displaced.exists():
                os.replace(displaced, MICMAC_ROOT)
            raise
        shutil.rmtree(displaced, ignore_errors=True)
        activate_tools_env()
        metadata = _record_installation(
            "mm3d",
            {
                "version": MICMAC_SOURCE_COMMIT,
                "source": MICMAC_SOURCE_URL,
                "sha256": MICMAC_SOURCE_SHA256,
                "paths": [str(MICMAC_ROOT), str(MICMAC_BUILD_ENV)],
                "build_environment": str(MICMAC_BUILD_ENV),
                "capability_probe": installed_probe,
            },
        )
        log.record(
            "dependency-install",
            "Installed and capability-verified MicMac from pinned source without root access.",
            commit=MICMAC_SOURCE_COMMIT,
            sha256=MICMAC_SOURCE_SHA256,
            path=str(MICMAC_ROOT),
            rollback=f"Use the managed dependency uninstall action to remove {MICMAC_ROOT}.",
        )
        return {
            "ok": True,
            "command": " && ".join(command_text),
            "output": output_tail,
            "capability_probe": installed_probe,
            "installation": metadata,
            "storage": preflight,
        }
    finally:
        shutil.rmtree(build_root, ignore_errors=True)


def _repair_micmac_permissions(log: OperationLog) -> dict[str, Any]:
    _emit_install_progress("repairing", 45, "Restoring executable permissions on the managed MicMac binaries.")
    repaired = 0
    for directory in MICMAC_EXEC_DIRS:
        if not directory.is_dir():
            continue
        for item in directory.rglob("*"):
            _raise_if_install_cancelled()
            if item.is_file() and not os.access(item, os.X_OK):
                item.chmod(item.stat().st_mode | 0o755)
                repaired += 1
    ready_candidates = [path for path in (BUNDLED_MM3D,) if path.exists()]
    ok = any(os.access(path, os.X_OK) for path in ready_candidates)
    log.record(
        "dependency-repair",
        "Restored executable permission on managed MicMac binaries.",
        repaired_files=repaired,
        mm3d=str(BUNDLED_MM3D),
        rollback="chmod -x the files under orthoGEN/micmac/bin if the permission change must be reverted.",
    )
    return {"ok": ok, "command": f"chmod +x on {repaired} managed MicMac files", "output": f"Repaired {repaired} file permission(s); mm3d executable: {ok}"}


def install_dependency(
    name: str,
    log: OperationLog | None = None,
    *,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the fixed remediation for a known dependency. Called only from the
    explicit user-approval endpoint.

    Progress is persisted even when no callback is supplied.  Callers may run
    this function in a background worker and poll :func:`dependency_install_status`.
    """
    global _INSTALL_CONTEXT
    log = log or OperationLog()
    if name not in _REGISTRY:
        return {"ok": False, "error": f"Unknown dependency '{name}'. Valid names: {', '.join(sorted(_REGISTRY))}."}
    if not _INSTALL_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "error": "Another dependency install is already running. Wait for it to finish.",
            "install_status": dependency_install_status(),
        }
    _INSTALL_CANCEL.clear()
    started_at = utc_now()
    _INSTALL_CONTEXT = {
        "job_id": f"dependency-{uuid.uuid4().hex}",
        "dependency": name,
        "started_at": started_at,
        "callback": progress,
    }
    try:
        _raise_if_install_cancelled()
        _emit_install_progress("preflight", 3, f"Checking the {name} install plan and available disk space.")
        storage = _install_storage(name)
        if storage is not None and not storage["ok"]:
            result = {
                "ok": False,
                "dependency": name,
                "error": (
                    f"Not enough disk space for {name}: needs {storage['working_space']} working space plus "
                    f"{storage['reserve']} reserve; {storage['free']} is free."
                ),
                "storage": storage,
            }
            _emit_install_progress("blocked", 3, result["error"], state="blocked", result=result)
            return result
        _emit_install_progress("preparing", 8, f"Preparing the approved {name} remediation.")
        result = _run_remediation(name, log)
        _raise_if_install_cancelled()
        result["dependency"] = name
        if storage is not None:
            result.setdefault("storage", storage)
        _emit_install_progress("system-check", 94, "Refreshing engine readiness after the install attempt.")
        _raise_if_install_cancelled()
        result["status_after"] = dependency_status()
        _raise_if_install_cancelled()
        if result.get("ok"):
            _emit_install_progress("complete", 100, f"{name} is installed and verified.", state="completed", result=result)
        else:
            message = str(result.get("error") or f"{name} did not pass post-install verification.")
            _emit_install_progress("failed", 100, message, state="failed", result=result)
        return result
    except DependencyInstallCancelled:
        log.record(
            "dependency-install-cancelled",
            f"Dependency install for '{name}' was cancelled by the operator.",
        )
        result = {
            "ok": False,
            "cancelled": True,
            "retryable": True,
            "dependency": name,
            "error": "Install cancelled by operator. It is safe to retry; verified downloads are reused.",
        }
        current = dependency_install_status()
        _emit_install_progress(
            "cancelled",
            int(current.get("progress_pct") or 0),
            result["error"],
            state="cancelled",
            result=result,
        )
        return result
    except Exception as exc:
        log.record("dependency-install-failed", f"Dependency install for '{name}' raised an error.", error=str(exc))
        result = {"ok": False, "dependency": name, "error": f"Install failed: {exc}. Check network access and retry."}
        _emit_install_progress("failed", 100, result["error"], state="failed", result=result)
        return result
    finally:
        _INSTALL_CONTEXT = None
        _INSTALL_LOCK.release()


def _run_remediation(name: str, log: OperationLog) -> dict[str, Any]:
    _emit_install_progress("installing", 15, f"Running the allowlisted remediation for {name}.")
    if name == "pillow":
        return _pip_install(PILLOW_SPEC, log)
    if name == "exifread":
        return _pip_install(EXIFREAD_SPEC, log)
    if name == "numpy":
        return _pip_install(NUMPY_SPEC, log)
    if name == "micromamba":
        return _bootstrap_micromamba(log)
    if name == "colmap":
        return _install_colmap_engine(log)
    if name in _CONDA_TOOLS:
        return _conda_install(name, log)
    if name == "mm3d":
        status = _mm3d_check()
        install = status.get("install") or {}
        if install.get("kind") == "chmod":
            return _repair_micmac_permissions(log)
        if status["status"] == "ok":
            return {"ok": True, "command": None, "output": "mm3d is already available; nothing to do."}
        if install.get("kind") == "source-build":
            return _install_micmac_source(log)
        return {"ok": False, "error": str(install.get("action") or "No verified automatic MicMac install is available on this host.")}
    return {"ok": False, "error": f"'{name}' has no automatic install action."}
