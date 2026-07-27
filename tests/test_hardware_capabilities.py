# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import dronestrata.hardware as hardware


def test_colmap_readiness_requires_a_live_cuda_feature_probe(tmp_path: Path, monkeypatch) -> None:
    executable = tmp_path / "colmap"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    calls: list[list[str]] = []

    def fake_run(command, **_kwargs):
        calls.append(command)

        class Result:
            returncode = 0
            stdout = (
                "COLMAP 4.1.0 (with CUDA)\n"
                if command[1] == "help"
                else "Creating SIFT GPU feature extractor\nProcessed file [1/1]\n"
            )
            stderr = ""

        return Result()

    hardware._COLMAP_PROBE_CACHE.clear()
    monkeypatch.setattr(hardware.subprocess, "run", fake_run)

    result = hardware.probe_colmap_cuda(str(executable), gpu_index=2)

    assert result["available"] is True
    assert result["compiled_with_cuda"] is True
    assert result["cuda_runtime_ok"] is True
    assert result["usable"] is True
    assert any("--FeatureExtraction.use_gpu" in call for call in calls)
    assert any(call[call.index("--FeatureExtraction.gpu_index") + 1] == "2" for call in calls if "--FeatureExtraction.gpu_index" in call)


def test_colmap_cpu_build_is_not_reported_as_gpu_ready(tmp_path: Path, monkeypatch) -> None:
    executable = tmp_path / "colmap"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    class Result:
        returncode = 0
        stdout = "COLMAP 4.1.0 (without CUDA)"
        stderr = ""

    hardware._COLMAP_PROBE_CACHE.clear()
    monkeypatch.setattr(hardware.subprocess, "run", lambda *_args, **_kwargs: Result())

    result = hardware.probe_colmap_cuda(str(executable))

    assert result["available"] is True
    assert result["compiled_with_cuda"] is False
    assert result["usable"] is False


def test_cpu_worker_budget_leaves_core_and_memory_headroom() -> None:
    budget = hardware._recommended_cpu_threads(
        24,
        total_memory_gb=16.0,
        available_memory_gb=12.0,
    )

    assert budget["threads"] == 6
    assert budget["threads"] < 24
    assert budget["reserved_memory_gb"] == 2.4
    assert budget["override_max_threads"] == 24


def test_managed_colmap_probe_falls_back_to_micromamba_runner(tmp_path: Path, monkeypatch) -> None:
    prefix = tmp_path / "env_colmap"
    executable = prefix / "bin" / "colmap"
    executable.parent.mkdir(parents=True)
    (prefix / "lib").mkdir()
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    micromamba = tmp_path / "micromamba"
    micromamba.write_text("#!/bin/sh\n", encoding="utf-8")
    micromamba.chmod(0o755)

    def fake_run(command, **_kwargs):
        class Result:
            returncode = 127 if command[0] == str(executable) else 0
            stdout = (
                ""
                if returncode == 127
                else "COLMAP 4.1.0 (with CUDA)\n"
                if command[-1] == "help"
                else "Creating SIFT GPU feature extractor\n"
            )
            stderr = "missing library" if returncode else ""

        return Result()

    hardware._COLMAP_PROBE_CACHE.clear()
    monkeypatch.setattr(hardware.subprocess, "run", fake_run)

    result = hardware.probe_colmap_cuda(str(executable))

    assert result["usable"] is True
    assert result["launch_mode"] == "micromamba-run"
    assert result["environment_prefix"] == str(prefix)


def test_gpu_selection_prefers_available_vram() -> None:
    selected = hardware._select_gpu(
        [
            {"index": "0", "memory_total_mb": 24_000, "memory_used_mb": 23_000, "utilization_pct": 99},
            {"index": "1", "memory_total_mb": 12_000, "memory_used_mb": 1_000, "utilization_pct": 5},
        ]
    )
    assert selected is not None
    assert selected["index"] == "1"


def test_low_vram_colmap_remains_operator_override_not_default(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_logical_cpu_count", lambda: 16)
    monkeypatch.setattr(hardware, "_total_memory_gb", lambda: 16.0)
    monkeypatch.setattr(hardware, "_available_memory_gb", lambda: 12.0)
    monkeypatch.setattr(
        hardware,
        "detect_gpus",
        lambda: [{"index": "0", "name": "Small GPU", "memory_total_mb": 3072.0, "memory_used_mb": 0.0}],
    )
    monkeypatch.setattr(hardware, "_cuda_runtime_present", lambda: True)
    monkeypatch.setattr(hardware, "_mm3d_cuda_linked", lambda _path: False)
    monkeypatch.setattr(
        hardware,
        "probe_colmap_cuda",
        lambda **_kwargs: {"available": True, "usable": True, "compiled_with_cuda": True},
    )

    profile = hardware._detect_hardware_uncached("/missing/mm3d")

    assert profile["engine_gpu"]["colmap_available"] is True
    assert profile["engine_gpu"]["vram_suitable"] is False
    assert profile["recommended"]["engine"] == "micmac"
    assert profile["recommended"]["use_gpu"] is False
    assert "operator can still choose COLMAP" in profile["engine_gpu"]["reason"]


def test_unknown_memory_caps_automatic_workers_but_preserves_override() -> None:
    budget = hardware._recommended_cpu_threads(
        64,
        total_memory_gb=None,
        available_memory_gb=None,
    )
    assert budget["threads"] == 8
    assert budget["override_max_threads"] == 64
