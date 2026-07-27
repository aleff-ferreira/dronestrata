# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dronestrata import process_guard
from dronestrata.process_guard import ManagedContainerCleanup, guarded_popen, guarded_run


def _wait_for(path: Path, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {path}")


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_guard_forwards_stdio_and_exit_status() -> None:
    process = guarded_popen(
        [
            sys.executable,
            "-c",
            "import sys; print('guard-out'); print('guard-err', file=sys.stderr); raise SystemExit(23)",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    stdout, stderr = process.communicate(timeout=5)

    assert process.returncode == 23
    assert stdout == "guard-out\n"
    assert stderr == "guard-err\n"


@pytest.mark.skipif(os.name != "posix", reason="signal status forwarding is POSIX-specific")
def test_guard_forwards_signal_status() -> None:
    process = guarded_popen(
        [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
    )

    process.wait(timeout=5)

    assert process.returncode == -signal.SIGKILL


@pytest.mark.skipif(os.name != "posix", reason="parent-death process supervision is POSIX-specific")
def test_guard_kills_child_group_when_owner_is_sigkilled(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "child.pid"
    survived_path = tmp_path / "child-survived"
    child_code = (
        "import os, signal, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"Path({str(child_pid_path)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(1.0)\n"
        f"Path({str(survived_path)!r}).write_text('survived')\n"
    )
    owner_code = (
        "import sys, time\n"
        "from dronestrata.process_guard import guarded_popen\n"
        f"guarded_popen([sys.executable, '-c', {child_code!r}], guard_grace_seconds=0.2)\n"
        "time.sleep(30)\n"
    )
    owner = subprocess.Popen([sys.executable, "-c", owner_code])
    child_pid: int | None = None
    try:
        _wait_for(child_pid_path)
        child_pid = int(child_pid_path.read_text(encoding="ascii"))

        os.kill(owner.pid, signal.SIGKILL)
        owner.wait(timeout=5)

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _pid_exists(child_pid):
            time.sleep(0.02)
        assert not _pid_exists(child_pid), "the guard must reap a child that ignores SIGTERM"
        time.sleep(1.05)
        assert not survived_path.exists(), "the guarded workload continued after its owner died"
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=5)
        if child_pid is not None and _pid_exists(child_pid):
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_guard_rejects_shell_commands() -> None:
    with pytest.raises((TypeError, ValueError)):
        guarded_popen("echo unsafe", shell=True)  # type: ignore[arg-type]


def test_guarded_run_preserves_input_capture_and_check() -> None:
    completed = guarded_run(
        [sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"],
        input="survey",
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    assert completed.stdout == "SURVEY\n"

    with pytest.raises(subprocess.CalledProcessError) as raised:
        guarded_run([sys.executable, "-c", "raise SystemExit(19)"], check=True, timeout=5)
    assert raised.value.returncode == 19


def test_guarded_run_timeout_cleans_workload(tmp_path: Path) -> None:
    survived = tmp_path / "timed-out-workload"
    code = (
        "import signal, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "time.sleep(0.4)\n"
        f"Path({str(survived)!r}).write_text('survived')\n"
    )

    with pytest.raises(subprocess.TimeoutExpired):
        guarded_run(
            [sys.executable, "-c", code],
            timeout=0.05,
            guard_grace_seconds=0.05,
        )
    time.sleep(0.45)
    assert not survived.exists()


@pytest.mark.skipif(os.name != "posix", reason="process memory guarding is POSIX-specific")
def test_memory_guard_stops_group_at_rss_limit_with_diagnostic() -> None:
    process = guarded_popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        guard_max_group_rss_bytes=1,
        guard_grace_seconds=0.05,
        stderr=subprocess.PIPE,
        text=True,
    )

    _, stderr = process.communicate(timeout=5)

    assert process.returncode == process_guard.MEMORY_GUARD_EXIT_CODE
    assert stderr.startswith(process_guard.MEMORY_GUARD_DIAGNOSTIC_PREFIX)
    assert "[group_rss_limit]" in stderr
    assert "process-group RSS" in stderr
    assert "configured limit 1 bytes" in stderr


@pytest.mark.skipif(os.name != "posix", reason="process memory guarding is POSIX-specific")
def test_memory_guard_stops_at_system_headroom_reserve_without_allocating() -> None:
    if process_guard._system_memory_headroom_bytes() is None:
        pytest.skip("Linux procfs memory accounting is unavailable")
    process = guarded_popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        guard_min_system_available_bytes=(1 << 63) - 1,
        guard_grace_seconds=0.05,
        stderr=subprocess.PIPE,
        text=True,
    )

    _, stderr = process.communicate(timeout=5)

    assert process.returncode == process_guard.MEMORY_GUARD_EXIT_CODE
    assert stderr.startswith(process_guard.MEMORY_GUARD_DIAGNOSTIC_PREFIX)
    assert "[system_memory_reserve]" in stderr
    assert "MemAvailable + SwapFree" in stderr
    assert "configured reserve" in stderr


@pytest.mark.skipif(os.name != "posix", reason="procfs group accounting is POSIX-specific")
def test_process_group_rss_sums_only_matching_members(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    for pid, name, group, resident_pages in (
        (101, "worker one", 777, 3),
        (102, "worker) two", 777, 5),
        (103, "foreign", 999, 1000),
    ):
        entry = proc_root / str(pid)
        entry.mkdir()
        (entry / "stat").write_text(
            f"{pid} ({name}) S 1 {group} {group} 0 0 0\n",
            encoding="ascii",
        )
        (entry / "statm").write_text(f"100 {resident_pages} 0 0 0 0 0\n", encoding="ascii")

    assert process_guard._process_group_rss_bytes(777, proc_root=proc_root) == 8 * os.sysconf("SC_PAGE_SIZE")


@pytest.mark.skipif(os.name != "posix", reason="process memory guarding is POSIX-specific")
def test_memory_guard_preserves_normal_child_exit_status_below_limit() -> None:
    process = guarded_popen(
        [sys.executable, "-c", "raise SystemExit(23)"],
        guard_max_group_rss_bytes=1 << 40,
        stderr=subprocess.PIPE,
        text=True,
    )

    _, stderr = process.communicate(timeout=5)

    assert process.returncode == 23
    assert stderr == ""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs-specific")
def test_memory_guard_refuses_to_launch_when_monitor_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    read_fd, write_fd = os.pipe()
    monkeypatch.setattr(process_guard, "_process_group_rss_bytes", lambda _group: None)

    def reject_child_launch(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("guard must validate memory monitoring before launching the child")

    monkeypatch.setattr(process_guard.subprocess, "Popen", reject_child_launch)
    try:
        returncode = process_guard._guard_main(
            [
                "--parent-pid",
                str(os.getpid()),
                "--sentinel-fd",
                str(read_fd),
                "--max-group-rss-bytes",
                str(1024**2),
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
    finally:
        for fd in (read_fd, write_fd):
            try:
                os.close(fd)
            except OSError:
                pass

    assert returncode == process_guard.MEMORY_GUARD_EXIT_CODE
    stderr = capsys.readouterr().err
    assert stderr.startswith(process_guard.MEMORY_GUARD_DIAGNOSTIC_PREFIX)
    assert "[monitor_unavailable]" in stderr


@pytest.mark.parametrize(
    ("option", "value", "error"),
    [
        ("guard_max_group_rss_bytes", 0, ValueError),
        ("guard_max_group_rss_bytes", True, TypeError),
        ("guard_min_system_available_bytes", -1, ValueError),
        ("guard_min_system_available_bytes", 1.5, TypeError),
    ],
)
def test_memory_guard_rejects_invalid_byte_limits(option: str, value: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        guarded_popen([sys.executable, "-c", "pass"], **{option: value})


def test_container_cleanup_requires_exact_run_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "odm_run_42"
    project.mkdir()
    cidfile = project / ".odm-container.cid"
    container_id = "a" * 64
    cidfile.write_text(container_id, encoding="ascii")
    cleanup = ManagedContainerCleanup(str(tmp_path / "docker"), cidfile, project.name)
    commands: list[list[str]] = []

    def fake_command(command: list[str], *, timeout: float):
        commands.append(command)
        if command[1] == "ps":
            return subprocess.CompletedProcess(command, 0, container_id + "\n", "")
        if command[1] == "inspect":
            labels = {
                process_guard.CONTAINER_MANAGED_LABEL: "true",
                process_guard.CONTAINER_RUN_LABEL: project.name,
            }
            return subprocess.CompletedProcess(command, 0, json.dumps([{"Config": {"Labels": labels}}]), "")
        return subprocess.CompletedProcess(command, 0, container_id + "\n", "")

    monkeypatch.setattr(process_guard, "_bounded_command", fake_command)

    assert process_guard.cleanup_managed_container(cleanup) is True
    assert any(command[1] == "stop" for command in commands)
    assert not cidfile.exists()


def test_container_cleanup_refuses_foreign_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "odm_run_43"
    project.mkdir()
    cidfile = project / ".odm-container.cid"
    container_id = "b" * 64
    cidfile.write_text(container_id, encoding="ascii")
    cleanup = ManagedContainerCleanup(str(tmp_path / "podman"), cidfile, project.name)
    commands: list[list[str]] = []

    def fake_command(command: list[str], *, timeout: float):
        commands.append(command)
        if command[1] == "ps":
            return subprocess.CompletedProcess(command, 0, container_id + "\n", "")
        labels = {
            process_guard.CONTAINER_MANAGED_LABEL: "true",
            process_guard.CONTAINER_RUN_LABEL: "another_run",
        }
        return subprocess.CompletedProcess(command, 0, json.dumps([{"Config": {"Labels": labels}}]), "")

    monkeypatch.setattr(process_guard, "_bounded_command", fake_command)

    assert process_guard.cleanup_managed_container(cleanup) is False
    assert not any(command[1] in {"stop", "kill"} for command in commands)
    assert cidfile.exists()
