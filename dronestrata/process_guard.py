# SPDX-License-Identifier: AGPL-3.0-or-later
"""Crash-safe supervision for long-running external tools.

The UI server must be able to die without leaving a photogrammetry engine or
package installer consuming the machine indefinitely.  On POSIX,
``guarded_popen`` starts a tiny intermediate process.  That guard owns the real
command's process group and tears it down when its parent disappears or when
the guard is signalled.  Windows keeps the existing ``Popen`` behaviour and
uses the callers' normal process-group cancellation path.

This is intentionally an internal primitive: callers still construct fixed,
allowlisted argv arrays and no shell is involved.
"""

from __future__ import annotations

import json
import os
import re
import select
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_DEFAULT_GRACE_SECONDS = 3.0
_MEMORY_STOP_GRACE_SECONDS = 0.5
_POLL_SECONDS = 0.1
_MIB = 1024**2
_GIB = 1024**3
MEMORY_GUARD_EXIT_CODE = 75
MEMORY_GUARD_DIAGNOSTIC_PREFIX = "dronestrata process guard: memory safety stop:"
CONTAINER_MANAGED_LABEL = "io.dronestrata.managed"
CONTAINER_RUN_LABEL = "io.dronestrata.run-id"
_CONTAINER_ID = re.compile(r"^[0-9a-fA-F]{12,64}$")
_CONTAINER_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


@dataclass(frozen=True)
class ManagedContainerCleanup:
    """Identity required before a guard may stop an ODM container."""

    runtime: str
    cidfile: str | Path
    run_id: str


class ProcessMemorySafetyStop(RuntimeError):
    """Typed owner-side representation of a process-guard memory stop."""

    def __init__(self, stage: str, diagnostic: str = "", output_tail: Sequence[str] = ()) -> None:
        self.stage = str(stage or "External map process")
        self.diagnostic = str(diagnostic or "").strip()
        self.output_tail = tuple(str(line) for line in output_tail if str(line).strip())[-30:]
        match = re.search(r"\[([a-z0-9_]+)\]", self.diagnostic.lower())
        self.reason_code = match.group(1) if match else "memory_guard_stop"
        super().__init__(
            f"{self.stage} stopped safely before the computer ran out of memory. "
            "No product was published from the incomplete stage. Free memory or choose different "
            "Expert controls, then retry."
        )

    @classmethod
    def from_output(cls, stage: str, output: Sequence[str]) -> "ProcessMemorySafetyStop":
        tail = tuple(str(line).strip() for line in output if str(line).strip())[-30:]
        diagnostic = next(
            (line for line in reversed(tail) if MEMORY_GUARD_DIAGNOSTIC_PREFIX in line),
            "",
        )
        return cls(stage, diagnostic=diagnostic, output_tail=tail)

    def failure_payload(self, *, engine: str) -> dict[str, Any]:
        evidence: dict[str, Any] = {
            "reason_code": self.reason_code,
            "process_exit_code": MEMORY_GUARD_EXIT_CODE,
            "stage_label": self.stage,
        }
        if self.diagnostic:
            evidence["diagnostic"] = self.diagnostic
        if self.output_tail:
            evidence["output_tail"] = list(self.output_tail)
        return {
            "schema": "dronestrata.pipeline-failure/v1",
            "status": "action_required",
            "category": "resource",
            "code": f"{str(engine).strip().lower() or 'engine'}.memory_safety_stop",
            "stage": self.stage,
            "summary": "Build stopped safely before memory exhaustion",
            "message": str(self),
            "exit_code": MEMORY_GUARD_EXIT_CODE,
            "retryable": True,
            "overrideable": False,
            "evidence": evidence,
            "actions": [
                {"code": "free_memory", "label": "Free memory and retry"},
                {"code": "expert", "label": "Review Expert controls"},
            ],
        }


def _effective_memory_total_bytes(
    *,
    meminfo: Path = Path("/proc/meminfo"),
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Return the smaller of Linux/WSL physical and cgroup memory limits."""

    physical_total: int | None = None
    try:
        for line in meminfo.read_text(encoding="ascii").splitlines():
            if not line.startswith("MemTotal:"):
                continue
            fields = line.split()
            if len(fields) == 3 and fields[2] == "kB":
                value = int(fields[1]) * 1024
                physical_total = value if value > 0 else None
            break
    except (OSError, UnicodeError, ValueError):
        physical_total = None

    candidates = [
        cgroup_root / "memory.max",
        cgroup_root / "memory" / "memory.limit_in_bytes",
    ]
    try:
        for line in proc_cgroup.read_text(encoding="ascii").splitlines():
            hierarchy, controllers, raw_path = line.split(":", 2)
            relative = Path(raw_path.lstrip("/"))
            if ".." in relative.parts:
                continue
            if hierarchy == "0" and not controllers:
                candidates.append(cgroup_root / relative / "memory.max")
            elif "memory" in controllers.split(","):
                candidates.extend((
                    cgroup_root / "memory" / relative / "memory.limit_in_bytes",
                    cgroup_root / relative / "memory.limit_in_bytes",
                ))
    except (OSError, UnicodeError, ValueError):
        pass

    finite_limits: list[int] = []
    for path in candidates:
        try:
            raw = path.read_text(encoding="ascii").strip()
            if raw == "max":
                continue
            value = int(raw)
        except (OSError, UnicodeError, ValueError):
            continue
        # cgroup v1 represents unlimited memory with a very large sentinel.
        if 0 < value < (1 << 60):
            finite_limits.append(value)
    totals = [value for value in (physical_total, *finite_limits) if value is not None]
    return min(totals) if totals else None


def external_process_memory_guard_kwargs(*, total_memory_bytes: int | None = None) -> dict[str, int]:
    """Return conservative limits for heavyweight local map-engine processes."""

    if os.name != "posix" or not sys.platform.startswith("linux"):
        return {}
    total = total_memory_bytes if total_memory_bytes is not None else _effective_memory_total_bytes()
    if total is None or total <= 0:
        # The lower-level guard validates procfs before launching the workload.
        return {"guard_min_system_available_bytes": 512 * _MIB}
    return {
        "guard_max_group_rss_bytes": max(1, int(total * 0.72)),
        "guard_min_system_available_bytes": min(2 * _GIB, max(512 * _MIB, total // 8)),
    }


@dataclass(frozen=True)
class _MemoryGuardLimits:
    max_group_rss_bytes: int | None = None
    min_system_available_bytes: int | None = None

    @property
    def enabled(self) -> bool:
        return self.max_group_rss_bytes is not None or self.min_system_available_bytes is not None


def _normalise_positive_bytes(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer number of bytes")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer number of bytes")
    return value


def _normalise_command(command: Sequence[str | bytes | os.PathLike[str] | os.PathLike[bytes]]) -> list[str]:
    if isinstance(command, (str, bytes, os.PathLike)):
        raise TypeError("guarded commands must be argv sequences, not shell strings")
    argv = [os.fsdecode(part) for part in command]
    if not argv or not argv[0]:
        raise ValueError("guarded command argv must include an executable")
    if any("\0" in part for part in argv):
        raise ValueError("guarded command argv cannot contain NUL bytes")
    return argv


def _resolved_executable(value: str) -> Path:
    import shutil

    found = shutil.which(value)
    return Path(found or value).expanduser().resolve(strict=False)


def _normalise_container_cleanup(
    cleanup: ManagedContainerCleanup,
    command: Sequence[str] | None = None,
) -> ManagedContainerCleanup:
    runtime = _resolved_executable(os.fsdecode(cleanup.runtime))
    runtime_name = runtime.name.lower().removesuffix(".exe")
    if runtime_name not in {"docker", "podman"}:
        raise ValueError("managed container cleanup only supports Docker or Podman")
    run_id = str(cleanup.run_id)
    if not _CONTAINER_RUN_ID.fullmatch(run_id):
        raise ValueError("managed container cleanup requires a safe run id")
    cidfile = Path(cleanup.cidfile).expanduser().resolve(strict=False)
    if cidfile.name != ".odm-container.cid" or cidfile.parent.name != run_id:
        raise ValueError("managed container cleanup requires the run-scoped ODM cidfile")
    if not cidfile.parent.is_dir() or cidfile.is_symlink():
        raise ValueError("managed container cleanup requires a real run directory")
    if command is not None:
        if _resolved_executable(command[0]) != runtime or "run" not in command[1:4]:
            raise ValueError("container cleanup runtime does not match the guarded command")
        required = {
            f"{CONTAINER_MANAGED_LABEL}=true",
            f"{CONTAINER_RUN_LABEL}={run_id}",
        }
        labels = {command[index + 1] for index, value in enumerate(command[:-1]) if value == "--label"}
        if not required.issubset(labels):
            raise ValueError("guarded containers require dronestrata ownership labels")
        cidfiles = {command[index + 1] for index, value in enumerate(command[:-1]) if value == "--cidfile"}
        if str(cidfile) not in {str(Path(value).expanduser().resolve(strict=False)) for value in cidfiles}:
            raise ValueError("guarded container command does not use the cleanup cidfile")
    return ManagedContainerCleanup(str(runtime), str(cidfile), run_id)


def guarded_popen(
    command: Sequence[str | bytes | os.PathLike[str] | os.PathLike[bytes]],
    *,
    guard_grace_seconds: float = _DEFAULT_GRACE_SECONDS,
    guard_max_group_rss_bytes: int | None = None,
    guard_min_system_available_bytes: int | None = None,
    container_cleanup: ManagedContainerCleanup | None = None,
    **kwargs: Any,
) -> subprocess.Popen[Any]:
    """Start an argv-only command with parent-death cleanup on POSIX.

    The returned object represents the guard, which mirrors the command's
    stdout, stderr, stdin, and exit status.  Existing cancellation code can
    signal it as it would any other ``Popen`` instance.  On Linux, callers may
    opt into a process-group RSS ceiling and/or a minimum host-memory reserve.
    The reserve is measured as ``MemAvailable + SwapFree``.
    """

    argv = _normalise_command(command)
    if kwargs.get("shell"):
        raise ValueError("process guarding does not permit shell=True")
    if kwargs.get("executable") is not None:
        raise ValueError("process guarding does not permit an executable override")
    if guard_grace_seconds < 0 or guard_grace_seconds > 60:
        raise ValueError("guard_grace_seconds must be between 0 and 60")
    memory_limits = _MemoryGuardLimits(
        max_group_rss_bytes=_normalise_positive_bytes(
            guard_max_group_rss_bytes,
            "guard_max_group_rss_bytes",
        ),
        min_system_available_bytes=_normalise_positive_bytes(
            guard_min_system_available_bytes,
            "guard_min_system_available_bytes",
        ),
    )
    cleanup = _normalise_container_cleanup(container_cleanup, argv) if container_cleanup is not None else None

    if os.name != "posix":
        if memory_limits.enabled:
            raise ValueError("process memory guarding is only supported on POSIX systems with procfs")
        return subprocess.Popen(argv, **kwargs)

    # The guard owns session creation.  os.setsid was the legacy equivalent at
    # these call sites; any other pre-exec hook would be unsafe to silently move.
    start_new_session = bool(kwargs.pop("start_new_session", False))
    preexec_fn = kwargs.pop("preexec_fn", None)
    if preexec_fn not in (None, os.setsid):
        raise ValueError("guarded_popen cannot preserve a custom preexec_fn")
    if kwargs.pop("close_fds", True) is False:
        raise ValueError("guarded_popen requires close_fds=True")
    if kwargs.get("creationflags", 0):
        raise ValueError("POSIX guarded processes do not accept creationflags")
    kwargs.pop("creationflags", None)

    forward_fds = tuple(int(fd) for fd in kwargs.pop("pass_fds", ()))
    read_fd, write_fd = os.pipe()
    os.set_inheritable(read_fd, False)
    os.set_inheritable(write_fd, False)
    guard_argv = [
        sys.executable,
        os.path.abspath(__file__),
        "--parent-pid",
        str(os.getpid()),
        "--sentinel-fd",
        str(read_fd),
        "--grace-seconds",
        str(float(guard_grace_seconds)),
    ]
    if memory_limits.max_group_rss_bytes is not None:
        guard_argv.extend(("--max-group-rss-bytes", str(memory_limits.max_group_rss_bytes)))
    if memory_limits.min_system_available_bytes is not None:
        guard_argv.extend(("--min-system-available-bytes", str(memory_limits.min_system_available_bytes)))
    for fd in forward_fds:
        guard_argv.extend(("--forward-fd", str(fd)))
    if cleanup is not None:
        guard_argv.extend(
            (
                "--container-runtime",
                cleanup.runtime,
                "--container-cidfile",
                str(cleanup.cidfile),
                "--container-run-id",
                cleanup.run_id,
            )
        )
    guard_argv.extend(("--", *argv))

    try:
        process = subprocess.Popen(
            guard_argv,
            start_new_session=True,
            close_fds=True,
            pass_fds=(*forward_fds, read_fd),
            **kwargs,
        )
    except BaseException:
        os.close(read_fd)
        os.close(write_fd)
        raise
    os.close(read_fd)

    # Keeping this file object on Popen ties the liveness pipe to the logical
    # owner.  A SIGKILL closes it in the kernel; normal object cleanup closes it
    # without requiring a background watcher thread per command.
    setattr(process, "_dronestrata_parent_sentinel", os.fdopen(write_fd, "wb", buffering=0))
    setattr(process, "_dronestrata_guarded", True)
    setattr(process, "_dronestrata_guard_grace", float(guard_grace_seconds))
    setattr(process, "_dronestrata_original_args", argv)
    # Kept only to document that callers may continue passing the old setting;
    # the guard always creates a session regardless.
    setattr(process, "_dronestrata_requested_new_session", start_new_session or preexec_fn is os.setsid)
    return process


def guarded_run(
    command: Sequence[str | bytes | os.PathLike[str] | os.PathLike[bytes]],
    *,
    input: Any = None,
    capture_output: bool = False,
    timeout: float | None = None,
    check: bool = False,
    **kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """``subprocess.run`` semantics with crash-safe process-tree cleanup."""

    if input is not None:
        if kwargs.get("stdin") is not None:
            raise ValueError("stdin and input arguments may not both be used")
        kwargs["stdin"] = subprocess.PIPE
    if capture_output:
        if kwargs.get("stdout") is not None or kwargs.get("stderr") is not None:
            raise ValueError("stdout and stderr arguments may not be used with capture_output")
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE

    process = guarded_popen(command, **kwargs)
    try:
        stdout, stderr = process.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired:
        if not terminate_guarded_process(process, timeout=8):
            process.kill()
            process.wait()
        stdout, stderr = process.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from None
    except BaseException:
        if process.poll() is None:
            if not terminate_guarded_process(process, timeout=8):
                process.kill()
                process.wait()
        raise

    returncode = int(process.poll() or 0)
    if check and returncode:
        raise subprocess.CalledProcessError(returncode, command, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(command, returncode, stdout, stderr)


def is_guarded_process(process: subprocess.Popen[Any]) -> bool:
    return os.name == "posix" and bool(getattr(process, "_dronestrata_guarded", False))


def terminate_guarded_process(process: subprocess.Popen[Any], *, timeout: float = 8.0) -> bool:
    """Ask a guard to clean its child group and wait for that cleanup.

    Returns ``False`` for an ordinary ``Popen`` so callers can retain their
    platform-specific fallback logic.
    """

    if not is_guarded_process(process):
        return False
    if process.poll() is not None:
        return True
    try:
        process.terminate()
    except ProcessLookupError:
        return True
    try:
        process.wait(timeout=max(timeout, float(getattr(process, "_dronestrata_guard_grace", 0.0)) + 1.0))
    except subprocess.TimeoutExpired:
        # This only kills the guard session.  Under normal operation the guard
        # has already sent SIGKILL to its separately-owned child group.
        try:
            process.kill()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
    return True


def _proc_process_group(stat_text: str) -> int | None:
    # The command name is parenthesized and may itself contain spaces or ')'.
    closing_paren = stat_text.rfind(")")
    if closing_paren < 0:
        return None
    fields = stat_text[closing_paren + 1 :].split()
    if len(fields) < 3:
        return None
    try:
        return int(fields[2])
    except ValueError:
        return None


def _process_group_rss_bytes(group: int, *, proc_root: Path = Path("/proc")) -> int | None:
    """Return summed resident bytes for members of one Linux process group."""

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        entries = tuple(proc_root.iterdir())
    except (OSError, ValueError):
        return None

    total = 0
    measured_members = 0
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        try:
            stat_text = (entry / "stat").read_text(encoding="ascii")
        except (OSError, UnicodeError):
            continue
        if _proc_process_group(stat_text) != group:
            continue
        try:
            statm_fields = (entry / "statm").read_text(encoding="ascii").split()
            resident_pages = int(statm_fields[1])
        except (IndexError, OSError, UnicodeError, ValueError):
            continue
        if resident_pages < 0:
            continue
        measured_members += 1
        total += resident_pages * page_size
    return total if measured_members else None


def _system_memory_headroom_bytes(*, proc_root: Path = Path("/proc")) -> int | None:
    """Return Linux MemAvailable plus SwapFree in bytes."""

    try:
        lines = (proc_root / "meminfo").read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError):
        return None
    values: dict[str, int] = {}
    for line in lines:
        key, separator, raw_value = line.partition(":")
        if not separator or key not in {"MemAvailable", "SwapFree"}:
            continue
        fields = raw_value.split()
        if len(fields) != 2 or fields[1] != "kB":
            return None
        try:
            values[key] = int(fields[0]) * 1024
        except ValueError:
            return None
    if values.keys() < {"MemAvailable", "SwapFree"}:
        return None
    return values["MemAvailable"] + values["SwapFree"]


def _memory_monitor_support_error(limits: _MemoryGuardLimits) -> str | None:
    if limits.max_group_rss_bytes is not None and _process_group_rss_bytes(os.getpgrp()) is None:
        return "[monitor_unavailable] Linux procfs process RSS accounting is unavailable"
    if limits.min_system_available_bytes is not None and _system_memory_headroom_bytes() is None:
        return "[monitor_unavailable] Linux procfs system memory accounting is unavailable"
    return None


def _memory_limit_violation(limits: _MemoryGuardLimits, group: int) -> str | None:
    if limits.max_group_rss_bytes is not None:
        group_rss = _process_group_rss_bytes(group)
        if group_rss is None:
            if _group_exists(group):
                return "[monitor_unavailable] process-group RSS accounting became unavailable"
        elif group_rss > limits.max_group_rss_bytes:
            return (
                f"[group_rss_limit] process-group RSS {group_rss} bytes exceeded the configured "
                f"limit {limits.max_group_rss_bytes} bytes"
            )
    if limits.min_system_available_bytes is not None:
        headroom = _system_memory_headroom_bytes()
        if headroom is None:
            return "[monitor_unavailable] system memory accounting became unavailable"
        if headroom < limits.min_system_available_bytes:
            return (
                f"[system_memory_reserve] system memory headroom {headroom} bytes "
                f"(MemAvailable + SwapFree) fell below "
                f"the configured reserve {limits.min_system_available_bytes} bytes"
            )
    return None


def _group_exists(group: int) -> bool:
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_child_group(child: subprocess.Popen[Any], grace_seconds: float) -> None:
    group = child.pid
    try:
        os.killpg(group, signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return

    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        child.poll()
        if not _group_exists(group):
            break
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    if _group_exists(group):
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        child.wait(timeout=1)
    except subprocess.TimeoutExpired:
        try:
            child.kill()
        except ProcessLookupError:
            pass
        child.wait()


def _bounded_command(command: list[str], *, timeout: float) -> subprocess.CompletedProcess[str] | None:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_child_group(process, 0.25)
        return None
    return subprocess.CompletedProcess(command, int(process.returncode or 0), stdout, stderr)


def _read_container_id(cidfile: Path) -> str | None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(cidfile, flags)
    except OSError:
        return None
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
            return None
        raw = os.read(descriptor, 129)
    finally:
        os.close(descriptor)
    if len(raw) > 128:
        return None
    try:
        value = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        return None
    return value if _CONTAINER_ID.fullmatch(value) else None


def _container_has_identity(runtime: str, container_id: str, run_id: str) -> bool:
    inspected = _bounded_command([runtime, "inspect", container_id], timeout=10)
    if inspected is None or inspected.returncode:
        return False
    try:
        documents = json.loads(inspected.stdout)
        record = documents[0]
        config = record.get("Config") if isinstance(record, dict) else None
        labels = config.get("Labels") if isinstance(config, dict) else None
        if not isinstance(labels, dict) and isinstance(record, dict):
            labels = record.get("Labels")
    except (IndexError, TypeError, json.JSONDecodeError):
        return False
    return isinstance(labels, dict) and labels.get(CONTAINER_MANAGED_LABEL) == "true" and labels.get(CONTAINER_RUN_LABEL) == run_id


def cleanup_managed_container(cleanup: ManagedContainerCleanup) -> bool:
    """Stop only containers bearing the exact dronestrata run identity."""

    cleanup = _normalise_container_cleanup(cleanup)
    runtime = cleanup.runtime
    cidfile = Path(cleanup.cidfile)
    candidates: set[str] = set()
    cid = _read_container_id(cidfile)
    if cid is not None:
        candidates.add(cid)
    listed = _bounded_command(
        [
            runtime,
            "ps",
            "-aq",
            "--filter",
            f"label={CONTAINER_MANAGED_LABEL}=true",
            "--filter",
            f"label={CONTAINER_RUN_LABEL}={cleanup.run_id}",
        ],
        timeout=10,
    )
    if listed is not None and listed.returncode == 0:
        candidates.update(value for value in listed.stdout.split() if _CONTAINER_ID.fullmatch(value))

    cleaned = False
    for container_id in candidates:
        if not _container_has_identity(runtime, container_id, cleanup.run_id):
            continue
        stopped = _bounded_command([runtime, "stop", "--time", "8", container_id], timeout=15)
        if stopped is None or stopped.returncode:
            stopped = _bounded_command([runtime, "kill", container_id], timeout=10)
        cleaned = cleaned or (stopped is not None and stopped.returncode == 0)
    if cleaned or (listed is not None and listed.returncode == 0 and not candidates):
        cidfile.unlink(missing_ok=True)
    return cleaned


def _parse_guard_args(
    argv: list[str],
) -> tuple[
    int,
    int,
    float,
    tuple[int, ...],
    ManagedContainerCleanup | None,
    _MemoryGuardLimits,
    list[str],
]:
    try:
        separator = argv.index("--")
    except ValueError as exc:
        raise ValueError("missing command separator") from exc
    options = argv[:separator]
    command = argv[separator + 1 :]
    parent_pid: int | None = None
    sentinel_fd: int | None = None
    grace = _DEFAULT_GRACE_SECONDS
    forward_fds: list[int] = []
    cleanup_values: dict[str, str] = {}
    memory_values: dict[str, int] = {}
    index = 0
    while index < len(options):
        option = options[index]
        if index + 1 >= len(options):
            raise ValueError(f"missing value for {option}")
        value = options[index + 1]
        if option == "--parent-pid":
            parent_pid = int(value)
        elif option == "--sentinel-fd":
            sentinel_fd = int(value)
        elif option == "--grace-seconds":
            grace = float(value)
        elif option == "--forward-fd":
            forward_fds.append(int(value))
        elif option in {"--max-group-rss-bytes", "--min-system-available-bytes"}:
            memory_values[option] = int(value)
        elif option in {"--container-runtime", "--container-cidfile", "--container-run-id"}:
            cleanup_values[option] = value
        else:
            raise ValueError(f"unknown option: {option}")
        index += 2
    if parent_pid is None or parent_pid <= 1:
        raise ValueError("invalid parent pid")
    if sentinel_fd is None or sentinel_fd < 0:
        raise ValueError("invalid sentinel fd")
    if grace < 0 or grace > 60:
        raise ValueError("invalid grace period")
    memory_limits = _MemoryGuardLimits(
        max_group_rss_bytes=_normalise_positive_bytes(
            memory_values.get("--max-group-rss-bytes"),
            "max group RSS",
        ),
        min_system_available_bytes=_normalise_positive_bytes(
            memory_values.get("--min-system-available-bytes"),
            "minimum system available memory",
        ),
    )
    normalised_command = _normalise_command(command)
    cleanup: ManagedContainerCleanup | None = None
    if cleanup_values:
        required = {"--container-runtime", "--container-cidfile", "--container-run-id"}
        if cleanup_values.keys() != required:
            raise ValueError("incomplete managed container cleanup identity")
        cleanup = _normalise_container_cleanup(
            ManagedContainerCleanup(
                cleanup_values["--container-runtime"],
                cleanup_values["--container-cidfile"],
                cleanup_values["--container-run-id"],
            ),
            normalised_command,
        )
    return parent_pid, sentinel_fd, grace, tuple(forward_fds), cleanup, memory_limits, normalised_command


def _mirror_exit_status(returncode: int) -> int:
    if returncode >= 0:
        return returncode
    child_signal = -returncode
    try:
        signal.signal(child_signal, signal.SIG_DFL)
    except (OSError, RuntimeError):
        # SIGKILL and SIGSTOP cannot have a handler changed.  Sending SIGKILL
        # below still gives the owner the real child status.
        pass
    os.kill(os.getpid(), child_signal)
    return 128 + child_signal


def _guard_main(argv: list[str]) -> int:
    try:
        (
            parent_pid,
            sentinel_fd,
            grace,
            forward_fds,
            container_cleanup,
            memory_limits,
            command,
        ) = _parse_guard_args(argv)
    except (TypeError, ValueError) as exc:
        print(f"dronestrata process guard: {exc}", file=sys.stderr)
        return 64

    monitor_error = _memory_monitor_support_error(memory_limits)
    if monitor_error is not None:
        print(f"{MEMORY_GUARD_DIAGNOSTIC_PREFIX} {monitor_error}", file=sys.stderr, flush=True)
        os.close(sentinel_fd)
        return MEMORY_GUARD_EXIT_CODE

    shutdown_signal = 0

    def request_shutdown(signum: int, _frame: Any) -> None:
        nonlocal shutdown_signal
        if not shutdown_signal:
            shutdown_signal = signum

    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        signum = getattr(signal, name, None)
        if signum is not None:
            signal.signal(signum, request_shutdown)

    try:
        child = subprocess.Popen(
            command,
            start_new_session=True,
            close_fds=True,
            pass_fds=forward_fds,
        )
    except OSError as exc:
        print(f"dronestrata process guard: could not launch {command[0]!r}: {exc}", file=sys.stderr)
        os.close(sentinel_fd)
        return 127

    parent_missing = os.getppid() != parent_pid
    memory_violation: str | None = None
    try:
        while child.poll() is None and not shutdown_signal and not parent_missing:
            if memory_limits.enabled:
                memory_violation = _memory_limit_violation(memory_limits, child.pid)
                if memory_violation is not None:
                    break
            readable, _, _ = select.select((sentinel_fd,), (), (), _POLL_SECONDS)
            if readable:
                try:
                    parent_missing = os.read(sentinel_fd, 1) == b""
                except OSError:
                    parent_missing = True
            if os.getppid() != parent_pid:
                parent_missing = True
        if memory_violation is not None:
            print(
                f"{MEMORY_GUARD_DIAGNOSTIC_PREFIX} {memory_violation}",
                file=sys.stderr,
                flush=True,
            )
            _terminate_child_group(child, min(grace, _MEMORY_STOP_GRACE_SECONDS))
            if container_cleanup is not None:
                try:
                    cleanup_managed_container(container_cleanup)
                except (OSError, ValueError):
                    pass
            return MEMORY_GUARD_EXIT_CODE
        if shutdown_signal or parent_missing:
            _terminate_child_group(child, grace)
            if container_cleanup is not None:
                try:
                    cleanup_managed_container(container_cleanup)
                except (OSError, ValueError):
                    pass
            return 128 + (shutdown_signal or signal.SIGTERM)
        returncode = int(child.wait())
        # A managed command is not allowed to smuggle background work past its
        # own exit.  Preserve its status, but retire any descendants that are
        # still members of the command's process group.
        if _group_exists(child.pid):
            _terminate_child_group(child, grace)
        return _mirror_exit_status(returncode)
    finally:
        os.close(sentinel_fd)


if __name__ == "__main__":
    raise SystemExit(_guard_main(sys.argv[1:]))
