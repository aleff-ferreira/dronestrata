# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from dronestrata import photo_map_engine as pme
from dronestrata.photo_map_engine import (
    MapBuildConfig,
    ArtifactRegistry,
    MapBuildManager,
    build_georef_commands,
    build_map_command_plan,
    config_from_payload,
    create_photo_subset,
    inspect_photo_set,
    suggest_map_build,
)


def test_dataset_suggestion_switches_to_chunked_for_large_sets(tmp_path: Path) -> None:
    for idx in range(3):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")
    inspection = inspect_photo_set(tmp_path)
    inspection.image_count = 900
    inspection.gps_count = 700

    config = suggest_map_build(inspection)

    assert config.build_mode == "large_dataset"
    assert config.neighbor_strategy == "gps"
    assert config.georef_mode == "exif"
    assert config.chunk_size == 400
    assert config.overlap_k == 30


def test_hardware_detection_reports_cpu_and_gpu_usability() -> None:
    from dronestrata.hardware import detect_hardware

    hw = detect_hardware()
    assert hw["cpu"]["logical_cores"] >= 1
    assert 1 <= hw["cpu"]["recommended_threads"] <= hw["cpu"]["logical_cores"]
    if hw["recommended"]["engine"] == "colmap":
        assert hw["recommended"]["max_threads"] == hw["cpu"]["recommended_threads"]
        assert hw["recommended"]["gpu_cpu_threads_capped"] is True
    else:
        assert hw["recommended"]["max_threads"] == hw["cpu"]["recommended_threads"]
    # GPU usability must be grounded in reality: it is True only if a genuinely
    # GPU-capable engine exists — a CUDA-linked mm3d OR an installed CUDA COLMAP —
    # not merely because mm3d's UseGpu flag appears in help. The reason string is
    # always populated, and the recommended engine follows: COLMAP when the GPU is
    # usable, else micmac.
    assert isinstance(hw["engine_gpu"]["usable"], bool)
    assert hw["engine_gpu"]["reason"]
    micmac_cuda = hw["engine_gpu"]["micmac_cuda_linked"]
    colmap = hw["engine_gpu"]["colmap_available"]
    if hw["gpus"] and not micmac_cuda and not colmap:
        # GPU present but no GPU-capable engine -> must be flagged unused, not claimed.
        assert hw["engine_gpu"]["usable"] is False
        assert hw["recommended"]["gpu_present_unused"] is True
    if hw["gpus"] and colmap:
        assert hw["engine_gpu"]["usable"] is True
        assert hw["recommended"]["engine"] == "colmap"


def test_suggestion_adopts_ram_safe_cpu_worker_budget(monkeypatch) -> None:
    import dronestrata.hardware as hardware
    from dronestrata.photo_map_engine import PhotoSetInspection

    monkeypatch.setattr(
        hardware,
        "detect_hardware",
        lambda: {
            "recommended": {
                "engine": "micmac",
                "use_gpu": False,
                "max_threads": 5,
            }
        },
    )

    ins = PhotoSetInspection(
        path="x", image_count=120, total_size_bytes=0, extensions={}, sample_images=[],
        gps_count=120, datetime_count=120, mean_megapixels=12.0,
        texture_assessment={"status": "normal_texture"},
    )
    config = suggest_map_build(ins)
    assert config.max_threads == 5


def test_dataset_suggestion_uses_low_texture_profile_for_gps_vegetation_survey(tmp_path: Path) -> None:
    inspection = inspect_photo_set(tmp_path)
    inspection.image_count = 198
    inspection.gps_count = 198
    inspection.datetime_count = 198
    inspection.texture_assessment = {"status": "vegetation_dominant"}

    config = suggest_map_build(inspection)

    assert config.build_mode == "standard"
    assert config.neighbor_strategy == "gps"
    assert config.tiepoint_profile == "forest_low_texture"
    assert config.recovery_matching == "flightline_multiscale"
    assert config.tapioca_ratio == 0.72
    assert config.gps_radius_m == 220.0
    assert config.gps_max_degree == 36
    assert config.gps_sigma == 3.0
    # RadialBasic (5 params) is numerically stable on weak vegetation networks;
    # Fraser (12 params) diverges / hits singular normal matrices there.
    assert config.tapas_model == "RadialBasic"
    assert config.tawny_preset == "seamless"
    assert config.malt_sz_window == 2


def test_inspection_warns_on_multiple_capture_groups(tmp_path: Path) -> None:
    for name in [
        "DJI_20300101092911_0001_D.JPG",
        "DJI_20300101092918_0002_D.JPG",
        "DJI_20300101111807_0003_D.JPG",
    ]:
        Image.new("RGB", (20, 10), (1, 1, 1)).save(tmp_path / name)

    inspection = inspect_photo_set(tmp_path)

    assert len(inspection.capture_groups) == 2
    assert inspection.segment_assessment["recommendation"] == "split_or_review"
    assert inspection.segment_assessment["decision_required"] is True
    assert len(inspection.segment_assessment["signature"]) == 64
    assert any("Separated flight segments" in warning for warning in inspection.warnings)


def test_inspection_recognizes_battery_swap_continuation(tmp_path: Path, monkeypatch) -> None:
    names = [
        "DJI_20300101100000_0001_D.JPG",
        "DJI_20300101100100_0002_D.JPG",
        "DJI_20300101101000_0003_D.JPG",
        "DJI_20300101101100_0004_D.JPG",
    ]
    for name in names:
        Image.new("RGB", (20, 10), (1, 1, 1)).save(tmp_path / name)

    coords = {
        "DJI_20300101100100_0002_D.JPG": (40.00018, -105.00035),
        "DJI_20300101101000_0003_D.JPG": (40.00006, -105.00062),
    }
    monkeypatch.setattr(pme, "_read_exif_gps", lambda path: coords.get(Path(path).name))

    inspection = inspect_photo_set(tmp_path)

    assert len(inspection.capture_groups) == 2
    assert inspection.segment_assessment["status"] == "continuous_mapping_set"
    assert inspection.segment_assessment["recommendation"] == "build_together"
    assert not any("Separated flight segments" in warning for warning in inspection.warnings)
    assert inspection.survey_candidates[0]["image_count"] == 4
    assert inspection.survey_candidates[0]["status"] == "paused_mapping_set"


def test_inspection_groups_battery_swap_after_separate_flight(tmp_path: Path, monkeypatch) -> None:
    names = [
        "DJI_20300101092900_0001_D.JPG",
        "DJI_20300101092910_0002_D.JPG",
        "DJI_20300101111800_0003_D.JPG",
        "DJI_20300101111900_0004_D.JPG",
        "DJI_20300101113000_0005_D.JPG",
        "DJI_20300101113100_0006_D.JPG",
    ]
    for name in names:
        Image.new("RGB", (20, 10), (1, 1, 1)).save(tmp_path / name)

    coords = {
        "DJI_20300101092910_0002_D.JPG": (40.0, -105.0),
        "DJI_20300101111800_0003_D.JPG": (40.02, -105.01),
        "DJI_20300101111900_0004_D.JPG": (40.04018, -105.51435),
        "DJI_20300101113000_0005_D.JPG": (40.04006, -105.51462),
    }
    monkeypatch.setattr(pme, "_read_exif_gps", lambda path: coords.get(Path(path).name))

    inspection = inspect_photo_set(tmp_path)

    assert len(inspection.capture_groups) == 3
    assert inspection.segment_assessment["recommendation"] == "split_or_review"
    assert [candidate["image_count"] for candidate in inspection.survey_candidates] == [2, 4]
    assert inspection.survey_candidates[0]["buildable"] is False
    assert inspection.survey_candidates[1]["buildable"] is True
    assert inspection.survey_candidates[1]["first_group"] == 2
    assert inspection.survey_candidates[1]["last_group"] == 3
    assert inspection.survey_candidates[1]["status"] == "paused_mapping_set"


def test_create_photo_subset_for_capture_group(tmp_path: Path) -> None:
    for name in [
        "DJI_20300101092911_0001_D.JPG",
        "DJI_20300101092918_0002_D.JPG",
        "DJI_20300101111807_0003_D.JPG",
    ]:
        Image.new("RGB", (20, 10), (1, 1, 1)).save(tmp_path / name)

    result = create_photo_subset(
        tmp_path,
        "DJI_20300101092911_0001_D.JPG",
        "DJI_20300101111807_0003_D.JPG",
        output_root=tmp_path / "subsets",
    )

    subset = Path(result["path"])
    assert result["image_count"] == 3
    assert len(list(subset.iterdir())) == 3
    assert inspect_photo_set(subset).image_count == 3


def test_georef_command_construction_for_gcp_and_exif() -> None:
    gcp = build_georef_commands(".*JPG", "OriRel", MapBuildConfig(georef_mode="gcp", gcp_def="gcp.xml", gcp_meas="meas.xml"))
    exif = build_georef_commands(".*JPG", "OriRel", MapBuildConfig(georef_mode="exif", gps_sigma=2.5))

    assert gcp[0]["cmd"][:2] == ["mm3d", "GCPBascule"]
    assert "GCP=[gcp.xml,0.01,meas.xml,0.5]" in gcp[1]["cmd"]
    assert exif[0]["cmd"][:2] == ["mm3d", "XifGps2Txt"]
    assert exif[1]["cmd"][:2] == ["mm3d", "XifGps2Xml"]
    assert "RAWGNSS_N" in exif[2]["cmd"]
    assert "EmGPS=[RAWGNSS_N,2.5]" in exif[-2]["cmd"]
    assert exif[-1]["cmd"][:2] == ["dronestrata", "fit-utm-controls"]


def test_gps_georef_alias_normalizes_to_exif(tmp_path: Path) -> None:
    for idx in range(2):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")
    inspection = inspect_photo_set(tmp_path)

    config = config_from_payload({"georef_mode": "gps"}, inspection)
    commands = build_georef_commands(".*JPG", "OriRel", config)

    assert config.georef_mode == "exif"
    assert commands[1]["cmd"][:2] == ["mm3d", "XifGps2Xml"]


def test_colmap_orthomosaic_resolution_override_is_validated() -> None:
    assert config_from_payload({"ortho_resolution_m": "0.12"}).ortho_resolution_m == pytest.approx(0.12)

    with pytest.raises(ValueError, match="between 0.01 and 5"):
        config_from_payload({"ortho_resolution_m": 0.005})
    with pytest.raises(ValueError, match="between 0.01 and 5"):
        config_from_payload({"ortho_resolution_m": 5.1})


def test_command_plan_exposes_dense_quality_tradeoff() -> None:
    images = [f"IMG_{idx:03d}.JPG" for idx in range(20)]

    plan = build_map_command_plan(images, MapBuildConfig(build_mode="standard", dense_quality="high", georef_mode="none"))

    assert plan["build_mode"] == "standard"
    assert plan["recovery_matching"] == "boosted"
    assert plan["dense"]["zoomF"] == 2
    assert plan["estimated_seconds"] > 0
    assert any(item["stage"] == "build_surface" for item in plan["commands"])
    assert any(item["stage"] == "build_orthomosaic" for item in plan["commands"])


def test_command_plan_exposes_professional_low_texture_matching_profile() -> None:
    images = [f"IMG_{idx:03d}.JPG" for idx in range(20)]
    config = MapBuildConfig(
        build_mode="standard",
        georef_mode="exif",
        tiepoint_profile="forest_low_texture",
        recovery_matching="flightline_multiscale",
        tapioca_scale=1600,
        tapioca_ratio=0.72,
        tapioca_lowres=700,
        tapioca_highres=2000,
        line_neighbors=14,
        tapas_model="Fraser",
        radiom_egal=True,
        malt_sz_window=2,
        malt_zpas=0.35,
        tawny_preset="seamless",
    )

    plan = build_map_command_plan(images, config)
    command_text = [" ".join(item["cmd"]) for item in plan["commands"]]

    assert plan["tiepoint_profile"] == "forest_low_texture"
    assert plan["tapioca_ratio"] == 0.72
    assert any("Tapioca File FileImagesNeighbour_GLOBAL.xml 1600 Ratio=0.72" in text for text in command_text)
    assert any("Tapioca Line" in text and "Jump=[1,2,4,8]" in text for text in command_text)
    assert any("Tapioca MulScale" in text and "700 2000" in text for text in command_text)
    assert any("Tapas Fraser" in text for text in command_text)
    assert any("Malt Ortho" in text and "SzW=2" in text for text in command_text)
    assert any("Tawny" in text and "RadiomEgal=1" in text and "DEq=2" in text for text in command_text)


def test_artifact_registry_discovers_outputs(tmp_path: Path) -> None:
    Image.new("RGB", (8, 8), (10, 20, 30)).save(tmp_path / "Orthomosaic.tif")
    (tmp_path / "dsm_preview.png").write_bytes(b"fake")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")

    registry = ArtifactRegistry.discover(tmp_path)

    assert registry.orthomosaic and registry.orthomosaic.endswith("Orthomosaic.tif")
    assert registry.preview and registry.preview.endswith("dsm_preview.png")
    assert len(registry.reports) == 1


def test_map_build_start_returns_status_without_lock_deadlock(tmp_path: Path, monkeypatch) -> None:
    for idx in range(3):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    fake_pipeline = types.ModuleType("pipeline")

    class FakeMicMacPipeline:
        def stop(self) -> None:
            return None

        def run_chunked(self, **_kwargs):
            run_dir = tmp_path / "runs" / "run_fake"
            products = run_dir / "products"
            products.mkdir(parents=True)
            Image.new("RGBA", (8, 8), (1, 2, 3, 255)).save(products / "Orthomosaic.tif")
            Image.new("F", (8, 8), 4.0).save(products / "DSM.tif")
            yield {
                "status": "complete",
                "product_status": "accepted",
                "product": {"state": "accepted", "qa": {"failures": []}},
                "running": False,
                "log": "fake complete",
                "run_dir": run_dir.as_posix(),
                "ortho_path": (products / "Orthomosaic.tif").as_posix(),
                "dsm_path": (products / "DSM.tif").as_posix(),
            }

    fake_pipeline.MicMacPipeline = FakeMicMacPipeline
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)

    manager = MapBuildManager()
    result = manager.start(tmp_path.as_posix(), MapBuildConfig(output_root=(tmp_path / "runs").as_posix()))

    assert result["ok"] is True
    assert result["status"]["running"] is True
    assert manager.thread is not None
    manager.thread.join(timeout=2)
    snapshot = manager.snapshot()
    assert snapshot["status"] in {"complete", "Complete"}
    assert snapshot["run_dir"].endswith("run_fake")
    assert snapshot["progress"]["percent"] == 100.0
    assert snapshot["progress"]["remaining_seconds"] == 0


def test_map_build_manager_can_reserve_job_before_worker_launch(tmp_path: Path, monkeypatch) -> None:
    for idx in range(3):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    fake_pipeline = types.ModuleType("pipeline")
    executed: list[bool] = []

    class FakeMicMacPipeline:
        def stop(self) -> None:
            return None

        def run_chunked(self, **_kwargs):
            executed.append(True)
            run_dir = tmp_path / "runs" / "run_reserved"
            run_dir.mkdir(parents=True)
            yield {"status": "failed", "running": False, "run_dir": run_dir.as_posix()}

    fake_pipeline.MicMacPipeline = FakeMicMacPipeline
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)

    manager = MapBuildManager()
    prepared = manager.start(
        tmp_path.as_posix(),
        MapBuildConfig(output_root=(tmp_path / "runs").as_posix()),
        defer_start=True,
    )

    assert prepared["ok"] is True
    assert prepared["status"]["job_id"]
    assert manager.thread is not None
    assert manager.thread.ident is None
    assert executed == []

    launched = manager.launch()
    assert launched["ok"] is True
    assert manager.wait(timeout=2) is True
    assert executed == [True]


def test_map_build_progress_reports_stage_and_eta(tmp_path: Path, monkeypatch) -> None:
    for idx in range(4):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    fake_pipeline = types.ModuleType("pipeline")

    class FakeMicMacPipeline:
        def stop(self) -> None:
            return None

        def run_chunked(self, **_kwargs):
            run_dir = tmp_path / "runs" / "run_progress"
            run_dir.mkdir(parents=True)
            (run_dir / "FileImagesNeighbour_GLOBAL.xml").write_text("<Cple>A B</Cple><Cple>B C</Cple>", encoding="utf-8")
            homol = run_dir / "Homol" / "PastisA"
            homol.mkdir(parents=True)
            (homol / "B.dat").write_bytes(b"fake")
            yield {"status": "Tapioca chunk 1/1", "running": True, "log": "matching", "run_dir": run_dir.as_posix()}
            products = run_dir / "products"
            products.mkdir()
            Image.new("RGBA", (8, 8), (1, 2, 3, 255)).save(products / "Orthomosaic.tif")
            Image.new("F", (8, 8), 4.0).save(products / "DSM.tif")
            yield {
                "status": "complete",
                "product_status": "accepted",
                "product": {"state": "accepted", "qa": {"failures": []}},
                "running": False,
                "log": "done",
                "run_dir": run_dir.as_posix(),
                "ortho_path": (products / "Orthomosaic.tif").as_posix(),
                "dsm_path": (products / "DSM.tif").as_posix(),
            }

    fake_pipeline.MicMacPipeline = FakeMicMacPipeline
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)

    manager = MapBuildManager()
    result = manager.start(tmp_path.as_posix(), MapBuildConfig(output_root=(tmp_path / "runs").as_posix()))

    assert result["ok"] is True
    manager.thread.join(timeout=2)
    snapshot = manager.snapshot()
    assert snapshot["progress"]["current_stage"] in {"match_photos", "inspect_outputs"}
    assert snapshot["progress"]["estimated_total_seconds"] is not None
    assert "matched_pairs" in snapshot["progress"]["counters"]


def test_map_build_manager_passes_professional_matching_options(tmp_path: Path, monkeypatch) -> None:
    for idx in range(3):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    fake_pipeline = types.ModuleType("pipeline")
    captured: dict[str, object] = {}

    class FakeMicMacPipeline:
        def stop(self) -> None:
            return None

        def run_chunked(self, **kwargs):
            captured.update(kwargs)
            yield {
                "status": "Complete",
                "running": False,
                "log": "fake complete",
                "run_dir": (tmp_path / "runs" / "run_fake").as_posix(),
            }

    fake_pipeline.MicMacPipeline = FakeMicMacPipeline
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)

    config = MapBuildConfig(
        output_root=(tmp_path / "runs").as_posix(),
        tiepoint_profile="forest_low_texture",
        recovery_matching="flightline_multiscale",
        tapioca_ratio=0.72,
        line_neighbors=14,
        tapas_model="Fraser",
        radiom_egal=True,
        run_schnaps=True,
        gps_sigma=3.0,
        malt_sz_window=2,
        malt_zpas=0.35,
        tawny_preset="seamless",
        max_threads=3,
    )
    manager = MapBuildManager()
    result = manager.start(tmp_path.as_posix(), config)

    assert result["ok"] is True
    manager.thread.join(timeout=2)
    assert captured["tiepoint_profile"] == "forest_low_texture"
    assert captured["recovery_matching"] == "flightline_multiscale"
    assert captured["tapioca_ratio"] == 0.72
    assert captured["line_neighbors"] == 14
    assert captured["tapas_model"] == "Fraser"
    assert captured["radiom_egal"] is True
    assert captured["run_schnaps"] is True
    assert captured["gps_sigma"] == 3.0
    assert captured["malt_sz_window"] == 2
    assert captured["malt_zpas"] == 0.35
    assert captured["tawny_preset"] == "seamless"
    assert captured["max_threads"] == 3


def test_map_build_manager_preserves_engine_failure_status(tmp_path: Path, monkeypatch) -> None:
    for idx in range(3):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    fake_pipeline = types.ModuleType("pipeline")

    class FakeMicMacPipeline:
        def stop(self) -> None:
            return None

        def run_chunked(self, **_kwargs):
            run_dir = tmp_path / "runs" / "run_failed"
            run_dir.mkdir(parents=True)
            yield {
                "status": "Failed",
                "running": False,
                "log": "Command returned non-zero exit code: -6\nPipeline failed: Command failed with exit -6",
                "run_dir": run_dir.as_posix(),
            }

    fake_pipeline.MicMacPipeline = FakeMicMacPipeline
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)

    manager = MapBuildManager()
    result = manager.start(tmp_path.as_posix(), MapBuildConfig(output_root=(tmp_path / "runs").as_posix()))

    assert result["ok"] is True
    assert manager.thread is not None
    manager.thread.join(timeout=2)
    snapshot = manager.snapshot()
    assert snapshot["status"] == "failed"
    assert snapshot["stage"] == "prepare_dataset"
    assert snapshot["failure"]["code"] == "micmac_pipeline_failed"
    assert "Pipeline failed" in snapshot["message"]
    assert snapshot["progress"]["current_stage"] == "prepare_dataset"


def test_map_build_manager_preserves_typed_resource_failure_and_stage() -> None:
    manager = MapBuildManager()
    manager.state.engine = "colmap"
    manager.state.running = True
    manager.state.stage = "build_orthomosaic"
    manager.state.status = "Orthorectifying (seamline mosaic)"

    manager._apply_update(
        {
            "running": False,
            "status": "Orthorectifying (seamline mosaic) failed",
            "failure": {
                "category": "resource_preflight",
                "code": "memory_preflight",
                "stage": "orthorectify",
                "summary": "The requested canvas exceeds the safe memory budget.",
                "message": "Use a resource-safe output plan or retry after freeing memory.",
                "exit_code": 3,
                "retryable": True,
                "overrideable": True,
                "evidence": {"estimated_bytes": 13_700_422_752, "budget_bytes": 9_905_129_062},
                "actions": [{"id": "expert", "label": "Adjust settings"}],
            },
        }
    )

    snapshot = manager.snapshot()
    assert snapshot["status"] == "action_required"
    assert snapshot["stage"] == "build_orthomosaic"
    assert snapshot["running"] is False
    assert snapshot["finished_at"]
    assert snapshot["failure"] == {
        "schema": "dronestrata.pipeline-failure/v1",
        "category": "resource_preflight",
        "code": "memory_preflight",
        "stage": "build_orthomosaic",
        "summary": "The requested canvas exceeds the safe memory budget.",
        "message": "Use a resource-safe output plan or retry after freeing memory.",
        "exit_code": 3,
        "retryable": True,
        "overrideable": True,
        "evidence": {"estimated_bytes": 13_700_422_752, "budget_bytes": 9_905_129_062},
        "actions": [{"id": "expert", "label": "Adjust settings"}],
    }


def test_elapsed_seconds_accepts_fractional_iso_utc_timestamps() -> None:
    assert pme._elapsed_seconds("2026-07-14T02:55:02.423Z", "2026-07-14T04:22:14.067Z") == 5231


def test_map_build_reports_failed_when_engine_bails_without_outputs(tmp_path: Path, monkeypatch) -> None:
    for idx in range(3):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    fake_pipeline = types.ModuleType("pipeline")

    class FakeMicMacPipeline:
        def stop(self) -> None:
            return None

        def run_chunked(self, **_kwargs):
            # Engine bails during setup (e.g. mm3d not ready): it logs and returns
            # cleanly, never signaling completion nor producing a run directory.
            yield {"status": "mm3d not ready.", "running": True, "log": "mm3d not ready."}

    fake_pipeline.MicMacPipeline = FakeMicMacPipeline
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)

    manager = MapBuildManager()
    result = manager.start(tmp_path.as_posix(), MapBuildConfig(output_root=(tmp_path / "runs").as_posix()))
    assert result["ok"] is True
    manager.thread.join(timeout=2)
    snapshot = manager.snapshot()
    assert snapshot["status"] == "failed"
    assert snapshot["stage"] == "prepare_dataset"
    assert snapshot["failure"]["code"] == "micmac_product_missing"
    assert "without a validated orthomosaic and DSM contract" in snapshot["message"]


def test_map_build_does_not_surface_prior_run_artifacts(tmp_path: Path, monkeypatch) -> None:
    for idx in range(3):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")
    runs_root = tmp_path / "runs"
    prior = runs_root / "run_prior"
    prior.mkdir(parents=True)
    (prior / "Orthomosaic.tif").write_bytes(b"old ortho from a previous build")

    fake_pipeline = types.ModuleType("pipeline")

    class FakeMicMacPipeline:
        def stop(self) -> None:
            return None

        def run_chunked(self, **_kwargs):
            yield {"status": "mm3d not ready.", "running": True, "log": "mm3d not ready."}

    fake_pipeline.MicMacPipeline = FakeMicMacPipeline
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)

    manager = MapBuildManager()
    manager.start(tmp_path.as_posix(), MapBuildConfig(output_root=runs_root.as_posix()))
    manager.thread.join(timeout=2)
    snapshot = manager.snapshot()
    # A build that produced nothing must not claim the sibling run's orthomosaic
    # from the shared runs-root.
    assert (snapshot.get("artifacts") or {}).get("orthomosaic") is None
    assert snapshot["status"] == "failed"


def test_orthorectify_math_self_check() -> None:
    """Projection/parsing math of the true-orthorectification stage.

    orthorectify.py runs under the COLMAP conda env (numpy+GDAL live there, not
    in this venv), so the check shells out to that env's python. Skipped when the
    GPU engine env is not installed.
    """
    import subprocess

    root = Path(__file__).resolve().parent.parent
    env = root / ".dronestrata_tools" / "env_colmap"
    mamba = root / ".dronestrata_tools" / "micromamba"
    if not (env / "bin" / "python").exists() or not mamba.exists():
        import pytest

        pytest.skip("COLMAP env not installed")
    code = (
        "import importlib.util, numpy as np\n"
        f"spec = importlib.util.spec_from_file_location('orth', r'{root / 'dronestrata' / 'orthorectify.py'}')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "assert np.allclose(m.qvec2rotmat(1,0,0,0), np.eye(3))\n"
        "R = m.qvec2rotmat(np.cos(np.pi/4),0,0,np.sin(np.pi/4))\n"
        "assert np.allclose(R @ np.array([1,0,0]), [0,1,0], atol=1e-9)\n"
        "img = {'R': np.eye(3), 't': np.array([0.,0.,100.]), 'center': np.array([0.,0.,-100.])*-1, 'name':'x', 'camera_id':1}\n"
        "img['center'] = -np.eye(3).T @ np.array([0.,0.,100.])\n"
        "cam = {'w':1600,'h':1200,'fx':1000.0,'fy':1000.0,'cx':800.0,'cy':600.0}\n"
        "q = m.footprint_on_plane(img, cam, z_plane=0.0)\n"
        "assert q is not None and abs(q[:,0].max() - 80.0) < 1e-6\n"
        "print('ok')\n"
    )
    import os

    run_env = dict(os.environ, MAMBA_ROOT_PREFIX=str(root / ".dronestrata_tools" / "mamba_root"), QT_QPA_PLATFORM="offscreen")
    proc = subprocess.run([str(mamba), "run", "-p", str(env), "python", "-c", code],
                          capture_output=True, text=True, timeout=120, env=run_env, cwd=str(root))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ok" in proc.stdout


def test_ortho_regression_gate() -> None:
    from dronestrata.ortho_regression import compare

    baseline = {
        "coverage_within_footprint_union": 0.999, "coverage_of_canvas": 0.965,
        "largest_fragment_fraction": 1.0, "images_contributing": 102,
        "sharpness_laplacian_var": 25000.0, "seam_visibility_ratio": 1.43,
        "local_displacement_p90_m": 1.9, "overlap_color_diff_mean": 54.0,
        "color_mean_rgb": [80, 100, 60], "color_std_rgb": [40, 42, 38],
    }
    # identical candidate passes
    assert compare(baseline, dict(baseline)) == []
    # blurrier candidate (sharpness -20%) must fail
    worse = dict(baseline, sharpness_laplacian_var=20000.0)
    assert any("sharpness" in f for f in compare(baseline, worse))
    # new holes (coverage drop) must fail
    holes = dict(baseline, coverage_within_footprint_union=0.90)
    assert any("coverage_within_footprint_union" in f for f in compare(baseline, holes))
    # radiometric drift must fail
    tint = dict(baseline, color_mean_rgb=[95, 100, 60])
    assert any("color_mean band0" in f for f in compare(baseline, tint))
    # small improvements pass
    better = dict(baseline, sharpness_laplacian_var=26000.0, seam_visibility_ratio=1.30, local_displacement_p90_m=1.5)
    assert compare(baseline, better) == []


def test_colmap_engine_routing_reports_cleanly_when_unavailable(tmp_path: Path, monkeypatch) -> None:
    for idx in range(3):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")
    from dronestrata import colmap_engine

    # Force the "not installed" path regardless of the host, and verify the manager
    # routes engine=colmap there and returns a clean, actionable error (never a crash).
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: False)
    manager = MapBuildManager()
    result = manager.start(tmp_path.as_posix(), MapBuildConfig(engine="colmap", output_root=(tmp_path / "out").as_posix()))
    assert result["ok"] is False
    assert "COLMAP" in result["error"]


def test_standard_micmac_engine_uses_global_flow_without_chunk_calibration(tmp_path: Path, monkeypatch) -> None:
    for idx in range(5):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    ortho_root = Path(__file__).resolve().parents[1] / "orthoGEN"
    monkeypatch.syspath_prepend(str(ortho_root))
    pipeline = importlib.import_module("pipeline")
    monkeypatch.setattr(pipeline, "mm3d_ready", lambda _log: True)
    monkeypatch.setattr(pipeline, "detect_mm3d_version", lambda _log: "fake-mm3d")
    monkeypatch.setattr(pipeline, "detect_use_gpu_support", lambda: (False, "gpu disabled in test"))

    class RecordingPipeline(pipeline.MicMacPipeline):
        def __init__(self) -> None:
            super().__init__()
            self.commands: list[list[str]] = []

        def _run_cmd(self, cmd, workdir, env=None, allow_gpu_fallback=False):
            self.commands.append(list(cmd))
            root = Path(workdir)
            images = pipeline.list_images(workdir)
            if len(cmd) > 1 and cmd[1] == "Tapioca":
                for left, right in zip(images, images[1:]):
                    folder = root / "Homol" / f"Pastis{left}"
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / f"{right}.dat").write_bytes(b"tiepoints")
            if len(cmd) > 1 and cmd[1] == "Tapas":
                out = next((part.split("=", 1)[1] for part in cmd if str(part).startswith("Out=")), "OriRel")
                ori_dir = root / f"Ori-{out}"
                ori_dir.mkdir(parents=True, exist_ok=True)
                for image in images:
                    (ori_dir / f"Orientation-{image}.xml").write_text("<orientation />", encoding="utf-8")
            if len(cmd) > 1 and cmd[1] == "Campari":
                out = cmd[4]
                ori_dir = root / f"Ori-{out}"
                ori_dir.mkdir(parents=True, exist_ok=True)
                for image in images:
                    (ori_dir / f"Orientation-{image}.xml").write_text("<orientation />", encoding="utf-8")
            yield self._state()

    runner = RecordingPipeline()
    list(
        runner.run_chunked(
            images_dir=tmp_path.as_posix(),
            output_root=(tmp_path / "runs").as_posix(),
            chunk_size=1_000_000,
            overlap_k=0,
            tapioca_scale=1200,
            neighbor_strategy="sequential",
            neighbor_params={"m": 8, "radius": 150, "max_degree": 20, "fallback_m": 8},
            cleanup=False,
            pilot_count=None,
            make_sparse_cloud=False,
            georef_mode="none",
            gcp_def=None,
            gcp_meas=None,
            zoomF=4,
            nbvi=3,
            generate_3d_surface=False,
        )
    )

    command_text = [" ".join(cmd) for cmd in runner.commands]
    assert runner.manifest["mode"] == "standard"
    assert any("Tapioca File FileImagesNeighbour_GLOBAL.xml" in text for text in command_text)
    assert any("Tapas RadialBasic" in text and "Out=OriRel" in text for text in command_text)
    assert any("Campari" in text and "OriRel OriRefined" in text for text in command_text)
    assert not any("CalibInit" in text or "chunk 1/1" in text for text in command_text + runner.logs)


def test_standard_engine_blocks_weak_matches_without_exhaustive_recovery(tmp_path: Path, monkeypatch) -> None:
    for idx in range(6):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    ortho_root = Path(__file__).resolve().parents[1] / "orthoGEN"
    monkeypatch.syspath_prepend(str(ortho_root))
    pipeline = importlib.import_module("pipeline")
    monkeypatch.setattr(pipeline, "mm3d_ready", lambda _log: True)
    monkeypatch.setattr(pipeline, "detect_mm3d_version", lambda _log: "fake-mm3d")
    monkeypatch.setattr(pipeline, "detect_use_gpu_support", lambda: (False, "gpu disabled in test"))

    class WeakMatchPipeline(pipeline.MicMacPipeline):
        def __init__(self) -> None:
            super().__init__()
            self.commands: list[list[str]] = []

        def _run_cmd(self, cmd, workdir, env=None, allow_gpu_fallback=False):
            self.commands.append(list(cmd))
            if len(cmd) > 1 and cmd[1] == "Tapioca":
                root = Path(workdir)
                images = pipeline.list_images(workdir)
                folder = root / "Homol" / f"Pastis{images[0]}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{images[1]}.dat").write_bytes(b"tiepoints")
            yield self._state()

    runner = WeakMatchPipeline()
    updates = list(
        runner.run_chunked(
            images_dir=tmp_path.as_posix(),
            output_root=(tmp_path / "runs").as_posix(),
            chunk_size=1_000_000,
            overlap_k=0,
            tapioca_scale=1200,
            neighbor_strategy="sequential",
            neighbor_params={"m": 8, "radius": 150, "max_degree": 20, "fallback_m": 8},
            cleanup=False,
            pilot_count=None,
            make_sparse_cloud=False,
            georef_mode="none",
            gcp_def=None,
            gcp_meas=None,
            zoomF=4,
            nbvi=3,
            generate_3d_surface=False,
            recovery_matching="boosted",
        )
    )

    command_text = [" ".join(cmd) for cmd in runner.commands]
    assert str(updates[-1]["status"]).endswith("Failed")
    assert any("A reliable orthomosaic is blocked" in line for line in runner.logs)
    assert not any("Tapioca All" in text for text in command_text)


def test_standard_engine_runs_bounded_low_texture_recovery_without_all_pairs(tmp_path: Path, monkeypatch) -> None:
    for idx in range(6):
        Image.new("RGB", (20, 10), (idx, idx, idx)).save(tmp_path / f"IMG_{idx:04d}.JPG")

    ortho_root = Path(__file__).resolve().parents[1] / "orthoGEN"
    monkeypatch.syspath_prepend(str(ortho_root))
    pipeline = importlib.import_module("pipeline")
    monkeypatch.setattr(pipeline, "mm3d_ready", lambda _log: True)
    monkeypatch.setattr(pipeline, "detect_mm3d_version", lambda _log: "fake-mm3d")
    monkeypatch.setattr(pipeline, "detect_use_gpu_support", lambda: (False, "gpu disabled in test"))

    class WeakForestPipeline(pipeline.MicMacPipeline):
        def __init__(self) -> None:
            super().__init__()
            self.commands: list[list[str]] = []

        def _run_cmd(self, cmd, workdir, env=None, allow_gpu_fallback=False):
            self.commands.append(list(cmd))
            if len(cmd) > 1 and cmd[1] == "Tapioca":
                root = Path(workdir)
                images = pipeline.list_images(workdir)
                folder = root / "Homol" / f"Pastis{images[0]}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{images[1]}.dat").write_bytes(b"tiepoints")
            yield self._state()

    runner = WeakForestPipeline()
    updates = list(
        runner.run_chunked(
            images_dir=tmp_path.as_posix(),
            output_root=(tmp_path / "runs").as_posix(),
            chunk_size=1_000_000,
            overlap_k=0,
            tapioca_scale=1600,
            neighbor_strategy="sequential",
            neighbor_params={"m": 8, "radius": 150, "max_degree": 20, "fallback_m": 8},
            cleanup=False,
            pilot_count=None,
            make_sparse_cloud=False,
            georef_mode="none",
            gcp_def=None,
            gcp_meas=None,
            zoomF=4,
            nbvi=3,
            generate_3d_surface=False,
            tiepoint_profile="forest_low_texture",
            recovery_matching="flightline_multiscale",
            tapioca_ratio=0.72,
            line_neighbors=14,
        )
    )

    command_text = [" ".join(cmd) for cmd in runner.commands]
    assert str(updates[-1]["status"]).endswith("Failed")
    assert any("Tapioca File" in text and "Ratio=0.72" in text for text in command_text)
    assert any("Tapioca Line" in text and "Jump=[1,2,4,8]" in text for text in command_text)
    assert any("Tapioca MulScale" in text and "Ratio=0.72" in text for text in command_text)
    assert not any("Tapioca All" in text for text in command_text)
    assert runner.manifest["parameters"]["tiepoint_profile"] == "forest_low_texture"


def test_map_build_start_rejects_folder_without_direct_images(tmp_path: Path) -> None:
    nested = tmp_path / "DCIM" / "DJI_001"
    nested.mkdir(parents=True)
    Image.new("RGB", (20, 10), (1, 1, 1)).save(nested / "IMG_0001.JPG")

    manager = MapBuildManager()
    result = manager.start(tmp_path.as_posix(), MapBuildConfig(output_root=(tmp_path / "runs").as_posix()))

    assert result["ok"] is False
    assert "directly contains" in result["error"]
