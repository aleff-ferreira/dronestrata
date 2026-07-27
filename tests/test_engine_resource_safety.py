# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import threading
from pathlib import Path

import pytest

from dronestrata import odm_engine, process_guard
from orthoGEN import georef as micmac_georef
from orthoGEN import pipeline as micmac_pipeline
from orthoGEN import utils as micmac_utils


DIAGNOSTIC = (
    "dronestrata process guard: memory safety stop: [system_memory_reserve] "
    "system memory headroom fell below the configured reserve"
)


class _FinishedProcess:
    def __init__(self, returncode: int = 0, output: str = "") -> None:
        self.returncode = returncode
        self.stdout = io.StringIO(output)

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


def test_default_external_process_limits_leave_wsl_headroom() -> None:
    gib = 1024**3

    limits = process_guard.external_process_memory_guard_kwargs(total_memory_bytes=16 * gib)

    assert limits == {
        "guard_max_group_rss_bytes": int(16 * gib * 0.72),
        "guard_min_system_available_bytes": 2 * gib,
    }


def test_micmac_command_uses_memory_guard_and_emits_typed_resource_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def fake_popen(_cmd, **kwargs):
        captured.update(kwargs)
        return _FinishedProcess(process_guard.MEMORY_GUARD_EXIT_CODE, DIAGNOSTIC + "\n")

    monkeypatch.setattr(micmac_pipeline, "resolve_mm3d_path", lambda: None)
    monkeypatch.setattr(micmac_pipeline, "guarded_popen", fake_popen)
    monkeypatch.setattr(
        micmac_pipeline,
        "external_process_memory_guard_kwargs",
        lambda: {
            "guard_max_group_rss_bytes": 6_000_000_000,
            "guard_min_system_available_bytes": 1_000_000_000,
        },
    )
    pipeline = micmac_pipeline.MicMacPipeline()
    pipeline.current_status = "Malt Ortho (dense)"

    updates: list[dict] = []
    with pytest.raises(process_guard.ProcessMemorySafetyStop):
        for update in pipeline._run_cmd(["mm3d", "Malt"], str(tmp_path)):
            updates.append(update)

    assert captured["guard_max_group_rss_bytes"] == 6_000_000_000
    assert captured["guard_min_system_available_bytes"] == 1_000_000_000
    failure = updates[-1]["failure"]
    assert failure["status"] == "action_required"
    assert failure["category"] == "resource"
    assert failure["code"] == "micmac.memory_safety_stop"
    assert failure["evidence"]["reason_code"] == "system_memory_reserve"
    assert updates[-1]["running"] is False


@pytest.mark.parametrize("module", [micmac_georef, micmac_utils])
def test_secondary_micmac_process_paths_use_system_memory_reserve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module,
) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        module,
        "external_process_memory_guard_kwargs",
        lambda: {"guard_min_system_available_bytes": 700_000_000},
    )

    def fake_popen(_cmd, **kwargs):
        captured.update(kwargs)
        return _FinishedProcess()

    monkeypatch.setattr(module, "guarded_popen", fake_popen)
    if module is micmac_georef:
        list(module._run_cmd(["mm3d", "CenterBascule"], str(tmp_path), lambda _line: None, threading.Event()))
    else:
        assert module.stream_process(["mm3d", "TestLib"], str(tmp_path), lambda _line: None) == 0

    assert captured["guard_min_system_available_bytes"] == 700_000_000


def test_odm_container_has_daemon_side_memory_ceiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "run"
    project.mkdir()
    monkeypatch.setattr(
        odm_engine,
        "detect_odm",
        lambda: {
            "kind": "container",
            "runtime": "/usr/bin/docker",
            "image": "opendronemap/odm",
            "command": ["/usr/bin/docker", "run", "--rm"],
        },
    )

    command = odm_engine.build_odm_command(
        tmp_path,
        project,
        container_memory_limit_bytes=8_000_000_000,
    )

    assert command[command.index("--memory") + 1] == "8000000000"
    assert command[command.index("--memory-swap") + 1] == "8000000000"
    assert command.index("--memory") < command.index("opendronemap/odm")


def test_odm_memory_guard_stop_is_actionable_and_does_not_enter_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for name in ("A.JPG", "B.JPG", "C.JPG"):
        (photos / name).write_bytes(name.encode("ascii"))
    output = tmp_path / "output"
    captured: dict = {}
    monkeypatch.setattr(
        odm_engine,
        "detect_odm",
        lambda: {"kind": "native", "command": ["odm"]},
    )
    monkeypatch.setattr(
        odm_engine,
        "external_process_memory_guard_kwargs",
        lambda: {
            "guard_max_group_rss_bytes": 4_000_000_000,
            "guard_min_system_available_bytes": 800_000_000,
        },
    )

    def fake_popen(_cmd, **kwargs):
        captured.update(kwargs)
        return _FinishedProcess(process_guard.MEMORY_GUARD_EXIT_CODE, DIAGNOSTIC + "\n")

    monkeypatch.setattr(odm_engine, "guarded_popen", fake_popen)

    updates = list(odm_engine.run_odm(photos, output, run_id="resource-stop"))

    assert captured["guard_max_group_rss_bytes"] == 4_000_000_000
    assert captured["guard_min_system_available_bytes"] == 800_000_000
    terminal = updates[-1]
    assert terminal["status"] == "action_required"
    assert terminal["failure"]["category"] == "resource"
    assert terminal["failure"]["code"] == "odm.memory_safety_stop"
    assert terminal["failure"]["evidence"]["reason_code"] == "system_memory_reserve"
    assert not (Path(terminal["run_dir"]) / ".staging").exists()


def test_odm_postprocessing_uses_the_same_memory_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        odm_engine,
        "external_process_memory_guard_kwargs",
        lambda: {"guard_min_system_available_bytes": 900_000_000},
    )

    def fake_popen(_cmd, **kwargs):
        captured.update(kwargs)
        return _FinishedProcess()

    monkeypatch.setattr(odm_engine, "guarded_popen", fake_popen)

    odm_engine._run_quiet_checked(["gdalwarp", "input", "output"], threading.Event())

    assert captured["guard_min_system_available_bytes"] == 900_000_000
