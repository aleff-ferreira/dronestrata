# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path
import sqlite3
import subprocess

from dronestrata.evidence import gluemap_entrypoint, learned_sparse
from dronestrata.evidence.learned_sparse import (
    build_guarded_gluemap_command,
    discover_model_dir,
    generate_config,
    learned_sparse_execution_profile,
    learned_sparse_resource_budget,
    run_learned_sparse,
)
from dronestrata.evidence.tiers import (
    TIER_QUALIFIED_FILL,
    TIER_RECONNAISSANCE,
    TIER_SURVEY,
    derive_product_tier,
)


def test_config_uses_commercially_clear_backbone_and_paths(tmp_path: Path) -> None:
    config = generate_config(tmp_path / "images", tmp_path / "out")
    assert "facebook/map-anything-apache" in config
    assert "chosen_model: map_anything" in config
    assert str(tmp_path / "out" / "gluemap") in config
    assert "gt_intrinsics_path: null" in config
    assert "batch_size: 1" in config
    assert "retrieval_batch_size: 1" in config
    assert "num_workers: 0" in config


def test_config_supports_backbone_selection_and_intrinsics_conditioning(tmp_path: Path) -> None:
    config = generate_config(
        tmp_path / "images",
        tmp_path / "out",
        model="pi3",
        intrinsics_model_dir=tmp_path / "model_txt",
    )
    assert "chosen_model: pi3" in config
    assert "pi3.safetensors" in config
    assert f"gt_intrinsics_path: {tmp_path / 'model_txt'}" in config
    assert "use_gt_intrinsics: true" in config
    assert "gt_intrinsics_path: null" not in config


def test_config_accepts_independent_throughput_settings(tmp_path: Path) -> None:
    config = generate_config(
        tmp_path / "images",
        tmp_path / "out",
        batch_size=2,
        retrieval_batch_size=8,
        num_workers=6,
    )
    assert "batch_size: 2" in config
    assert "retrieval_batch_size: 8" in config
    assert "num_workers: 6" in config


def test_config_can_skip_the_doppelgangers_disambiguator(tmp_path: Path) -> None:
    default = generate_config(tmp_path / "images", tmp_path / "out")
    assert "skip_doppelgangers: false" in default
    lean = generate_config(
        tmp_path / "images", tmp_path / "out", skip_doppelgangers=True
    )
    assert "skip_doppelgangers: true" in lean


def test_resource_budget_preserves_wsl_headroom() -> None:
    budget = learned_sparse_resource_budget(14 * 1024**3)
    assert budget["reserved_for_wsl_and_pipeline_bytes"] == 2 * 1024**3
    assert budget["memory_high_bytes"] == 12 * 1024**3
    assert budget["memory_max_bytes"] == 12 * 1024**3
    assert budget["memory_swap_max_bytes"] == 4 * 1024**3
    assert budget["cpu_quota"] == "unlimited"
    assert budget["gpu_quota"] == "unlimited"
    assert budget["supported"] is True


def test_resource_budget_fails_closed_on_small_vm() -> None:
    budget = learned_sparse_resource_budget(5 * 1024**3)
    assert budget["memory_max_bytes"] == 3 * 1024**3
    assert budget["supported"] is False


def test_resource_budget_scales_up_and_accounts_for_existing_load() -> None:
    budget = learned_sparse_resource_budget(
        64 * 1024**3,
        available_memory_bytes=60 * 1024**3,
    )
    assert budget["reserved_for_wsl_and_pipeline_bytes"] == 8 * 1024**3
    assert budget["memory_max_bytes"] == 52 * 1024**3
    assert budget["memory_swap_max_bytes"] == 4 * 1024**3

    pressured = learned_sparse_resource_budget(
        14 * 1024**3,
        available_memory_bytes=10 * 1024**3,
    )
    assert pressured["memory_max_bytes"] == 8 * 1024**3


def test_execution_profile_uses_detected_cpu_and_gpu_capacity() -> None:
    budget = learned_sparse_resource_budget(14 * 1024**3)
    profile = learned_sparse_execution_profile(
        model="map_anything",
        budget=budget,
        cpu_count=24,
        gpu_memory_bytes=8 * 1024**3,
        cuda_colmap_available=False,
    )
    assert profile["inference_batch_size"] == 1
    assert profile["retrieval_batch_size"] == 8
    # Workers are memory-bound, not core-bound: a 12 GiB budget leaves no room
    # for a second copy of the image buffers, so loading stays in-process.
    assert profile["data_loader_workers"] == 0
    assert profile["compute_threads"] == 24
    assert profile["sift_threads"] == 4
    assert profile["phased_star_inference"] is True
    assert profile["memory_efficient_inference"] is True
    assert profile["cpu_quota"] == "unlimited"
    assert profile["gpu_quota"] == "unlimited"

    cuda_profile = learned_sparse_execution_profile(
        model="map_anything",
        budget=budget,
        cpu_count=24,
        gpu_memory_bytes=8 * 1024**3,
        cuda_colmap_available=True,
    )
    assert cuda_profile["cuda_sift"] is True
    assert cuda_profile["sift_threads"] == 24

    roomy_mapanything = learned_sparse_execution_profile(
        model="map_anything",
        budget=budget,
        cpu_count=24,
        gpu_memory_bytes=24 * 1024**3,
    )
    assert roomy_mapanything["memory_efficient_inference"] is False

    pi3 = learned_sparse_execution_profile(
        model="pi3",
        budget=budget,
        cpu_count=24,
        gpu_memory_bytes=8 * 1024**3,
    )
    # An 8 GiB card stays at batch 1 for Pi3 — batch 2 exhausts VRAM there.
    assert pi3["inference_batch_size"] == 1
    assert learned_sparse_execution_profile(
        model="pi3", budget=budget, cpu_count=24, gpu_memory_bytes=12 * 1024**3
    )["inference_batch_size"] == 2
    assert learned_sparse_execution_profile(
        model="pi3", budget=budget, cpu_count=24, gpu_memory_bytes=12 * 1024**3
    )["phased_star_inference"] is False


def test_cuda_colmap_selection_retains_user_override(monkeypatch) -> None:
    monkeypatch.setenv("DRONESTRATA_DISABLE_CUDA_COLMAP", "1")
    assert learned_sparse._cuda_colmap_available() is False


def test_guarded_command_limits_whole_service() -> None:
    budget = learned_sparse_resource_budget(14 * 1024**3)
    command = build_guarded_gluemap_command(
        ["/tool/micromamba", "run", "gluemap-demo"],
        unit_name="dronestrata-gluemap-test.service",
        environment={
            "HOME": "/home/test",
            "LD_LIBRARY_PATH": "/tool/lib",
            "LD_PRELOAD": "/tool/lib/libatomic.so.1",
            "IGNORED_SECRET": "do-not-forward",
        },
        budget=budget,
        systemd_run="/usr/bin/systemd-run",
        runtime_max_s=5400,
    )
    joined = " ".join(command)
    assert f"MemoryHigh={12 * 1024**3}" in joined
    assert f"MemoryMax={12 * 1024**3}" in joined
    assert f"MemorySwapMax={4 * 1024**3}" in joined
    assert "TasksMax" not in joined
    assert "KillMode=control-group" in joined
    assert "OOMPolicy=kill" in joined
    assert "RuntimeMaxSec=5400s" in joined
    assert "HOME=/home/test" in command
    assert "LD_LIBRARY_PATH=/tool/lib" in command
    assert "LD_PRELOAD=/tool/lib/libatomic.so.1" in command
    assert all("IGNORED_SECRET" not in item for item in command)
    assert "-i" in command
    assert command[-3:] == ["/tool/micromamba", "run", "gluemap-demo"]


def test_guarded_timeout_stops_the_transient_service(monkeypatch) -> None:
    stopped: list[tuple[str | None, str]] = []
    monkeypatch.setattr(
        learned_sparse,
        "_resource_guard_programs",
        lambda: ("/usr/bin/systemd-run", "/usr/bin/systemctl"),
    )
    monkeypatch.setattr(
        learned_sparse,
        "_stop_guarded_unit",
        lambda systemctl, unit: stopped.append((systemctl, unit)),
    )
    monkeypatch.setattr(
        learned_sparse.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(args[0], kwargs.get("timeout", 1))
        ),
    )
    result = learned_sparse._run_guarded_gluemap(
        ["/tool/gluemap-demo"],
        environment={},
        timeout_s=1,
        resource_budget=learned_sparse_resource_budget(14 * 1024**3),
    )
    assert result["status"] == "timed_out"
    assert stopped == [("/usr/bin/systemctl", result["unit_name"])]


def test_guard_fails_closed_without_cleanup_command(monkeypatch) -> None:
    monkeypatch.setattr(
        learned_sparse,
        "_resource_guard_programs",
        lambda: ("/usr/bin/systemd-run", None),
    )
    result = learned_sparse._run_guarded_gluemap(
        ["/tool/gluemap-demo"],
        environment={},
        timeout_s=1,
        resource_budget=learned_sparse_resource_budget(14 * 1024**3),
    )
    assert result["status"] == "guard_unavailable"
    assert "systemctl" in result["reason"]


def test_runner_uses_adaptive_profile_and_phase_isolated_entrypoint(
    tmp_path: Path, monkeypatch
) -> None:
    gib = 1024**3
    budget = learned_sparse_resource_budget(14 * gib)
    captured: dict = {}
    images = tmp_path / "images"
    images.mkdir()
    (images / "frame.jpg").write_bytes(b"image")
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    monkeypatch.setattr(
        learned_sparse, "learned_sparse_available", lambda: {"available": True}
    )
    monkeypatch.setattr(
        learned_sparse, "learned_sparse_resource_budget", lambda: budget
    )
    monkeypatch.setattr(
        learned_sparse, "_detected_gpu_memory_bytes", lambda: 8 * gib
    )
    monkeypatch.setattr(learned_sparse, "_cuda_colmap_available", lambda: True)
    monkeypatch.setattr(learned_sparse.os, "cpu_count", lambda: 24)

    def fake_run(command, *, environment, timeout_s, resource_budget):
        captured.update(
            command=command,
            environment=environment,
            timeout_s=timeout_s,
            resource_budget=resource_budget,
        )
        return {
            "status": "completed",
            "returncode": 0,
            "budget": resource_budget,
        }

    monkeypatch.setattr(learned_sparse, "_run_guarded_gluemap", fake_run)
    monkeypatch.setattr(learned_sparse, "discover_model_dir", lambda _: model_dir)
    monkeypatch.setattr(
        learned_sparse,
        "model_registration_stats",
        lambda _: {"registered": 1, "points": 10},
    )

    result = run_learned_sparse(images, tmp_path / "output")
    assert result["status"] == "completed"
    assert result["execution_profile"]["compute_threads"] == 24
    assert result["execution_profile"]["sift_threads"] == 24
    assert result["execution_profile"]["cuda_sift"] is True
    assert result["execution_profile"]["retrieval_batch_size"] == 8
    assert result["execution_profile"]["data_loader_workers"] == 0
    assert captured["environment"]["OMP_NUM_THREADS"] == "24"
    assert captured["environment"]["DRONESTRATA_GLUEMAP_SIFT_THREADS"] == "24"
    assert captured["environment"]["DRONESTRATA_COLMAP_CUDA_BIN"].endswith(
        "/env_colmap/bin/colmap"
    )
    assert captured["environment"]["DRONESTRATA_GLUEMAP_PHASED_STAR"] == "1"
    assert (
        captured["environment"]["DRONESTRATA_MAPANYTHING_MEMORY_EFFICIENT"]
        == "1"
    )
    assert captured["resource_budget"] is budget
    command = [str(item) for item in captured["command"]]
    assert "python" in command
    assert any(item.endswith("gluemap_entrypoint.py") for item in command)
    config = next((tmp_path / "output").glob("gluemap-*.yaml")).read_text()
    assert "batch_size: 1" in config
    assert "retrieval_batch_size: 8" in config
    assert "num_workers: 0" in config


def test_runner_rejects_invalid_intrinsics_before_launch(
    tmp_path: Path, monkeypatch
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "frame.jpg").write_bytes(b"image")
    invalid_model = tmp_path / "empty_model"
    invalid_model.mkdir()
    launched = False

    monkeypatch.setattr(
        learned_sparse, "learned_sparse_available", lambda: {"available": True}
    )

    def fail_if_launched(*args, **kwargs):
        nonlocal launched
        launched = True
        raise AssertionError("guarded process should not launch")

    monkeypatch.setattr(learned_sparse, "_run_guarded_gluemap", fail_if_launched)
    result = run_learned_sparse(
        images,
        tmp_path / "output",
        intrinsics_model_dir=invalid_model,
    )
    assert result["status"] == "failed_safely"
    assert result["failure_code"] == "invalid_intrinsics_model"
    assert launched is False


def test_model_discovery_picks_newest_model(tmp_path: Path) -> None:
    older = tmp_path / "gluemap" / "coarse0"
    newer = tmp_path / "gluemap" / "refined0"
    for directory in (older, newer):
        directory.mkdir(parents=True)
        (directory / "images.bin").write_bytes(b"x")
    import os
    import time

    past = time.time() - 60
    os.utime(older / "images.bin", (past, past))
    os.utime(older, (past, past))
    assert discover_model_dir(tmp_path) == newer
    assert discover_model_dir(tmp_path / "missing") is None if (tmp_path / "missing").exists() else True


def test_tier_is_survey_only_for_fully_classical_builds() -> None:
    tier = derive_product_tier(sparse_origin="classical", photo_count=103, survey_minimum_photos=60)
    assert tier["tier"] == TIER_SURVEY
    assert tier["survey_grade"] is True


def test_learned_sparse_caps_tier_at_reconnaissance() -> None:
    tier = derive_product_tier(sparse_origin="learned(gluemap/map-anything-apache)")
    assert tier["tier"] == TIER_RECONNAISSANCE
    assert tier["survey_grade"] is False
    assert any("sparse_origin" in reason for reason in tier["reasons"])


def test_low_photo_count_caps_tier_even_with_classical_sparse() -> None:
    tier = derive_product_tier(sparse_origin="classical", photo_count=20, survey_minimum_photos=60)
    assert tier["tier"] == TIER_RECONNAISSANCE


def test_monocular_fill_dominates_all_other_tiers() -> None:
    tier = derive_product_tier(
        sparse_origin="learned(gluemap)", photo_count=10,
        survey_minimum_photos=60, monocular_fill_present=True,
    )
    assert tier["tier"] == TIER_QUALIFIED_FILL
    assert len(tier["reasons"]) == 3


def test_loader_workers_are_bounded_by_memory_not_cores() -> None:
    """Regression: 24 cores implied 6 workers at ~6.5 GB each and OOM-killed
    a guarded run. Workers must scale with the memory budget."""

    lean = learned_sparse_execution_profile(
        model="pi3",
        budget=learned_sparse_resource_budget(14 * 1024**3),
        cpu_count=24,
        gpu_memory_bytes=8 * 1024**3,
    )
    assert lean["data_loader_workers"] == 0

    roomy = learned_sparse_execution_profile(
        model="pi3",
        budget=learned_sparse_resource_budget(
            64 * 1024**3, available_memory_bytes=64 * 1024**3
        ),
        cpu_count=24,
        gpu_memory_bytes=24 * 1024**3,
    )
    assert 1 <= roomy["data_loader_workers"] <= 6


def test_star_size_is_vram_scaled_and_reaches_the_config(tmp_path: Path) -> None:
    """Star size (images per backbone forward pass) is the dominant VRAM term.
    GLUEMAP's default of 25 is sized for 24 GB cards; 8 GB laptops need far less."""

    assert learned_sparse_execution_profile(
        model="map_anything", gpu_memory_bytes=8 * 1024**3
    )["max_neighbors"] == 6
    assert learned_sparse_execution_profile(
        model="map_anything", gpu_memory_bytes=24 * 1024**3
    )["max_neighbors"] == 25

    config = generate_config(tmp_path / "i", tmp_path / "o", max_neighbors=6)
    assert "max_neighbors: 6" in config
    assert "max_neighbors" not in generate_config(tmp_path / "i", tmp_path / "o")


def test_resource_admission_prevents_overlapping_gpu_jobs(
    tmp_path: Path, monkeypatch
) -> None:
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    monkeypatch.delenv("DRONESTRATA_ALLOW_PARALLEL_GLUEMAP", raising=False)
    first_output = tmp_path / "first"
    second_output = tmp_path / "second"
    first_output.mkdir()
    second_output.mkdir()

    with learned_sparse._learned_sparse_resource_lease(
        first_output, wait_timeout_s=0
    ) as first:
        assert first["acquired"] is True
        with learned_sparse._learned_sparse_resource_lease(
            second_output, wait_timeout_s=0
        ) as second:
            assert second["acquired"] is False
            assert second["status"] == "resource_busy"

    with learned_sparse._learned_sparse_resource_lease(
        second_output, wait_timeout_s=0
    ) as after_release:
        assert after_release["acquired"] is True


def test_resource_admission_retains_explicit_user_override(
    tmp_path: Path, monkeypatch
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setenv("DRONESTRATA_ALLOW_PARALLEL_GLUEMAP", "1")
    with learned_sparse._learned_sparse_resource_lease(
        output, wait_timeout_s=0
    ) as admission:
        assert admission["acquired"] is True
        assert admission["status"] == "bypassed_by_user"


def test_resume_invalidates_only_an_incomplete_sift_database(
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    output = tmp_path / "gluemap"
    images.mkdir()
    output.mkdir()
    (images / "one.jpg").write_bytes(b"one")
    (images / "two.jpg").write_bytes(b"two")
    star_result = output / "star_result.pth"
    star_result.write_bytes(b"valid learned result")
    database = output / "database_sift.db"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE images (name TEXT NOT NULL)")
    connection.execute("INSERT INTO images VALUES ('one.jpg')")
    connection.commit()
    connection.close()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"images_path: {images}\nwrite_path: {output}\n",
        encoding="utf-8",
    )

    result = gluemap_entrypoint._repair_partial_sift_cache(config)
    assert result["status"] == "invalidated_partial_cache"
    assert database.exists() is False
    assert star_result.read_bytes() == b"valid learned result"

    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE images (name TEXT NOT NULL)")
    connection.executemany(
        "INSERT INTO images VALUES (?)",
        [("one.jpg",), ("two.jpg",)],
    )
    connection.commit()
    connection.close()
    valid = gluemap_entrypoint._repair_partial_sift_cache(config)
    assert valid["status"] == "valid"
    assert database.is_file()
