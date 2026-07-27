# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import hashlib
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, TiffImagePlugin

from dronestrata import colmap_engine, odm_engine, product_contract
from dronestrata.product_contract import build_product_contract, fingerprint_dataset
from orthoGEN import neighbors
from orthoGEN.outputs import discover_outputs
from orthoGEN.pipeline import restart_support as micmac_restart_support


def _geotiff(path: Path, *, rgba: bool) -> None:
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (1.0, 1.0, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, 500000.0, 9000000.0, 0.0)
    tags[34735] = (1, 1, 0, 1, 3072, 0, 1, 32720)
    if not rgba:
        tags[42113] = "-9999"
    image = Image.new("RGBA", (12, 8), (20, 40, 60, 255)) if rgba else Image.new("F", (12, 8), 4.5)
    image.save(path, tiffinfo=tags)


def _qa_metrics() -> dict:
    return {
        "coverage_within_footprint_union": 0.999,
        "coverage_of_canvas": 0.98,
        "largest_fragment_fraction": 1.0,
        "images_contributing": 20,
        "sharpness_laplacian_var": 500.0,
        "seam_visibility_ratio": 1.1,
        "local_displacement_p90_m": 0.2,
        "overlap_color_diff_mean": 12.0,
        "color_mean_rgb": [80.0, 90.0, 70.0],
        "color_std_rgb": [30.0, 31.0, 29.0],
        "crop_checks": [],
    }


def _write_colmap_model(path: Path, names: list[str]) -> None:
    path.mkdir(parents=True)
    with (path / "images.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", len(names)))
        for image_id, name in enumerate(names, 1):
            stream.write(struct.pack("<I4d3dI", image_id, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
            stream.write(name.encode() + b"\0")
            stream.write(struct.pack("<Q", 0))


def test_output_discovery_rejects_corrupt_and_selects_terminal_dsm(tmp_path: Path) -> None:
    output = tmp_path / "Ortho-MEC-Malt"
    output.mkdir()
    Image.new("RGBA", (4, 4), (1, 2, 3, 255)).save(output / "Orthomosaic.tif")
    Image.new("F", (4, 4), 1).save(output / "Z_Num1_DeZoom64.tif")
    Image.new("F", (8, 8), 2).save(output / "Z_Num7_DeZoom8.tif")
    (output / "Z_Num9_DeZoom2.tif").write_bytes(b"truncated")

    ortho, dsm = discover_outputs(str(tmp_path))

    assert ortho and ortho.endswith("Orthomosaic.tif")
    assert dsm and dsm.endswith("Z_Num7_DeZoom8.tif")


def test_exif_time_neighbors_keep_undated_photos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    names = ["A.JPG", "B.JPG", "C.JPG", "D.JPG"]
    for name in names:
        (tmp_path / name).write_bytes(b"photo")
    timestamps = {"A.JPG": 100.0, "C.JPG": 300.0, "D.JPG": 400.0}
    monkeypatch.setattr(neighbors, "read_exif_time", lambda path: timestamps.get(Path(path).name))

    ordered, graph = neighbors.build_neighbor_graph(str(tmp_path), "exif_time", {"m": 1}, 10, 1)

    assert ordered == names
    assert set(graph) == set(names)
    assert "B.JPG" in graph["A.JPG"]


def test_colmap_selects_model_by_registered_image_count(tmp_path: Path) -> None:
    sparse = tmp_path / "sparse"
    _write_colmap_model(sparse / "small", ["A.JPG"])
    # Inflate the smaller model: file size must not decide component selection.
    with (sparse / "small" / "images.bin").open("ab") as stream:
        stream.write(b"padding" * 100)
    _write_colmap_model(sparse / "large", ["A.JPG", "B.JPG", "C.JPG"])

    selected = colmap_engine._largest_model(sparse)

    assert selected == sparse / "large"
    assert colmap_engine._model_image_names(selected) == ["A.JPG", "B.JPG", "C.JPG"]


def test_colmap_silent_subprocess_is_cancellable(tmp_path: Path) -> None:
    event = threading.Event()
    event.set()
    started = time.monotonic()

    with pytest.raises(colmap_engine.EngineCancelled):
        list(colmap_engine._stream(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            "silent stage",
            tmp_path,
            progress_stage="build_surface",
            stop_event=event,
        ))

    assert time.monotonic() - started < 5


def test_colmap_stream_exposes_a_typed_memory_safety_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostic = (
        "dronestrata process guard: memory safety stop: [system_memory_reserve] "
        "system memory headroom fell below the configured reserve"
    )

    class GuardStoppedProcess:
        stdout = io.StringIO(diagnostic + "\n")
        returncode = colmap_engine.MEMORY_GUARD_EXIT_CODE

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

    monkeypatch.setattr(colmap_engine, "guarded_popen", lambda *_args, **_kwargs: GuardStoppedProcess())
    updates: list[dict] = []

    with pytest.raises(colmap_engine.MemorySafetyStop) as caught:
        for update in colmap_engine._stream(
            ["colmap", "feature_extractor"],
            "COLMAP feature extraction",
            tmp_path,
            progress_stage="match_photos",
        ):
            updates.append(update)

    assert caught.value.reason_code == "system_memory_reserve"
    assert caught.value.stage == "COLMAP feature extraction"
    assert caught.value.diagnostic == diagnostic
    assert "before the computer ran out of memory" in str(caught.value)
    assert updates[-1]["log"] == diagnostic


def test_colmap_stream_retains_bounded_diagnostics_for_external_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailedProcess:
        stdout = io.StringIO("measured preflight detail\nrender stopped\n")
        returncode = 3

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

    monkeypatch.setattr(colmap_engine, "guarded_popen", lambda *_args, **_kwargs: FailedProcess())

    with pytest.raises(colmap_engine.ExternalProcessFailure) as caught:
        list(colmap_engine._stream(
            ["python", "orthorectify.py"],
            "Orthorectifying",
            tmp_path,
            progress_stage="build_orthomosaic",
        ))

    assert caught.value.exit_code == 3
    assert caught.value.stage == "Orthorectifying"
    assert caught.value.command == ("python", "orthorectify.py")
    assert caught.value.output_tail == ("measured preflight detail", "render stopped")
    assert caught.value.process_log is not None
    assert caught.value.process_log.is_file()
    process_log = caught.value.process_log.read_text(encoding="utf-8")
    assert "$ python orthorectify.py" in process_log
    assert "measured preflight detail" in process_log
    assert "[exit_code=3]" in process_log


def test_orthorectifier_sidecar_becomes_actionable_typed_failure(tmp_path: Path) -> None:
    sidecar = tmp_path / "stage_result.json"
    sidecar.write_text(json.dumps({
        "schema": "dronestrata.stage-result/v1",
        "component": "orthorectify",
        "stage": "build_orthomosaic",
        "status": "action_required",
        "code": "ortho.disk_budget",
        "category": "resource_preflight",
        "summary": "Rendering needs 6 GiB of temporary space",
        "exit_code": 3,
        "retryable": True,
        "overrideable": False,
        "evidence": {"required_bytes": 6 * 1024**3},
        "actions": [{"code": "free_disk", "label": "Free storage and retry"}],
    }))
    process_log = tmp_path / "orthorectify.log"
    process_failure = colmap_engine.ExternalProcessFailure(
        "Orthorectifying",
        3,
        ["python", "orthorectify.py"],
        ["preflight stopped"],
        progress_stage="build_orthomosaic",
        process_log=process_log,
    )

    failure = colmap_engine._orthorectify_failure_from_sidecar(sidecar, process_failure)

    assert failure is not None
    assert failure["status"] == "action_required"
    assert failure["stage"] == "build_orthomosaic"
    assert failure["code"] == "ortho.disk_budget"
    assert failure["evidence"]["output_tail"] == ["preflight stopped"]
    assert failure["evidence"]["process_exit_code"] == 3
    assert failure["evidence"]["process_log_path"] == str(process_log)


def test_surface_failure_explains_weak_geometry_and_distinguishes_recovery_modes(
    tmp_path: Path,
) -> None:
    qa = tmp_path / "QA"
    qa.mkdir()
    (qa / "dense_mvs_preflight.json").write_text(json.dumps({
        "schema": "dronestrata.dense-mvs-preflight/v1",
        "sparse_quality": {
            "geometry_contract": {
                "status": "weak",
                "mean_track_length": 2.00849,
                "observations_per_image": 249.77665,
            },
        },
    }))
    (qa / "dense_fusion.json").write_text(json.dumps({
        "schema": "dronestrata.dense-fusion/v1",
        "selected_strategy": "canopy_tolerant_photometric",
        "selected_point_count": 3_590_970,
    }))
    failure = {
        "code": "ortho.dsm_support",
        "summary": "Bounded DSM support has a 4,773 m2 internal hole",
        "message": "Bounded DSM support has a 4,773 m2 internal hole",
        "evidence": {"bounded_support_fraction": 0.95485},
        "actions": [{"code": "review_dense_surface", "label": "Review surface"}],
    }

    enriched = colmap_engine._enrich_surface_support_failure(tmp_path, failure)

    assert "mean track 2.01 views" in enriched["message"]
    assert "250 observations/photo" in enriched["message"]
    assert enriched["evidence"]["upstream_reconstruction"]["dense_fusion"][
        "selected_point_count"
    ] == 3_590_970
    actions = {item["code"]: item for item in enriched["actions"]}
    assert actions["rebuild_learned_geometry"]["mode"] == "rebuild_from_photos"
    assert actions["rebuild_learned_geometry"]["retains"] == [
        "source photos",
        "failed surface evidence",
        "prior run",
    ]
    assert actions["recapture_cross_grid"]["capture"] == {
        "forward_overlap_percent": 85,
        "side_overlap_percent": 80,
        "camera_orientation": "nadir",
        "altitude": "hold the original flight altitude consistently",
        "exposure": "lock exposure after metering representative canopy",
    }


def test_surface_failure_uses_legacy_checkpoint_sparse_geometry(
    tmp_path: Path,
) -> None:
    qa = tmp_path / "QA"
    qa.mkdir()
    (qa / "dense_mvs_preflight.json").write_text(json.dumps({
        "schema": "dronestrata.dense-mvs-preflight/v1",
        "sparse_quality": {
            "weak_covisibility": True,
            "mean_track_length": 2.00849,
            "observations_per_image": 249.77665,
        },
    }))

    enriched = colmap_engine._enrich_surface_support_failure(tmp_path, {
        "code": "ortho.dsm_support",
        "message": "Surface continuity failed.",
        "actions": [],
    })

    assert "mean track 2.01 views" in enriched["message"]
    assert enriched["actions"][0]["code"] == "rebuild_learned_geometry"


def test_external_process_failure_becomes_a_durable_terminal_payload(tmp_path: Path) -> None:
    process_log = tmp_path / "QA" / "process_logs" / "fusion.log"
    error = colmap_engine.ExternalProcessFailure(
        "COLMAP stereo fusion",
        9,
        ["colmap", "stereo_fusion", "--input_type", "geometric"],
        ["last measured diagnostic"],
        progress_stage="build_surface",
        process_log=process_log,
    )

    failure = colmap_engine._unexpected_pipeline_failure(error)

    assert failure["schema"] == "dronestrata.pipeline-failure/v1"
    assert failure["stage"] == "build_surface"
    assert failure["evidence"]["process_stage_label"] == "COLMAP stereo fusion"
    assert failure["code"] == "colmap.external_process_failed"
    assert failure["evidence"]["process_exit_code"] == 9
    assert failure["evidence"]["output_tail"] == ["last measured diagnostic"]
    assert failure["evidence"]["process_log_path"] == str(process_log)


def test_colmap_run_propagates_memory_safety_stop_to_the_manager_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for name in ("A.JPG", "B.JPG"):
        (photos / name).write_bytes(b"photo")
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)

    def stopped_stream(*_args, **_kwargs):
        if False:
            yield {}
        raise colmap_engine.MemorySafetyStop(
            "COLMAP feature extraction (GPU)",
            reason_code="group_rss_limit",
        )

    monkeypatch.setattr(colmap_engine, "_stream", stopped_stream)

    with pytest.raises(colmap_engine.MemorySafetyStop):
        list(colmap_engine.run_colmap(
            photos,
            tmp_path / "run",
            require_utm=False,
            recovery_matching="off",
        ))


def test_colmap_publication_refuses_rasters_without_the_delivery_bundle(tmp_path: Path) -> None:
    staging = tmp_path / ".staging"
    debug = tmp_path / "ortho_debug"
    photos = tmp_path / "photos"
    staging.mkdir()
    debug.mkdir()
    photos.mkdir()
    (photos / "A.JPG").write_bytes(b"source photo")
    ortho, dsm = staging / "Orthomosaic.tif", staging / "dsm.tif"
    _geotiff(ortho, rgba=True)
    _geotiff(dsm, rgba=False)
    (debug / "stats.json").write_text(json.dumps(_qa_metrics()))

    with pytest.raises(ValueError, match="content-bound confidence, report, and preview bundle"):
        colmap_engine._validate_and_publish(
            ortho,
            dsm,
            tmp_path,
            engine="colmap",
            dataset=fingerprint_dataset(photos),
            require_utm=True,
            qa_overrides={},
            qa={"registration": {}},
        )

    assert not (tmp_path / "products").exists()
    assert not (tmp_path / "QA" / "product_contract.json").exists()
    quarantined = list((tmp_path / "quarantine").glob(".products-*-*"))
    assert len(quarantined) == 1
    assert (quarantined[0] / "Orthomosaic.tif").is_file()
    assert (quarantined[0] / "DSM.tif").is_file()


def test_colmap_publication_commits_one_content_bound_delivery_bundle(tmp_path: Path) -> None:
    staging = tmp_path / ".staging"
    debug = tmp_path / "ortho_debug"
    photos = tmp_path / "photos"
    staging.mkdir()
    debug.mkdir()
    photos.mkdir()
    (photos / "A.JPG").write_bytes(b"source photo")
    ortho, dsm = staging / "Orthomosaic.tif", staging / "dsm.tif"
    _geotiff(ortho, rgba=True)
    _geotiff(dsm, rgba=False)
    metrics = {**_qa_metrics(), "metric_definition_version": "test-definition-v1"}
    preview_image = Image.new("RGBA", (7, 5), (12, 34, 56, 255))
    preview_pixels = preview_image.tobytes()
    metrics["preview"] = {
        "schema": "dronestrata.raster-preview/v1",
        "source": "final_orthomosaic_rgb_and_alpha",
        "sampling": "nearest_pixel_at_fixed_stride",
        "downsample_factor": 2,
        "dimensions_px": [7, 5],
        "alpha": "straight_unpremultiplied_0_or_255",
        "pixel_encoding": "row-major-rgba8",
        "rgba_pixel_sha256": hashlib.sha256(preview_pixels).hexdigest(),
    }
    (debug / "stats.json").write_text(json.dumps(metrics), encoding="utf-8")
    (debug / "confidence.tif").write_bytes(b"confidence evidence")
    preview_image.save(debug / "ortho_preview.png")
    extras: dict[str, Path] = {}
    colmap_engine._stage_publication_debug_artifacts(tmp_path, staging, extras)

    contract, published_ortho, _published_dsm = colmap_engine._validate_and_publish(
        ortho,
        dsm,
        tmp_path,
        engine="colmap",
        dataset=fingerprint_dataset(photos),
        require_utm=True,
        qa_overrides={},
        qa={"registration": {}},
        extra_artifacts=extras,
    )

    assert published_ortho is not None
    assert contract["bundle"]["run_id"] == tmp_path.name
    assert contract["bundle"]["source_orthomosaic_sha256"] == contract["artifacts"]["ortho"]["content_sha256"]
    assert contract["bundle"]["metric_definition_version"] == "test-definition-v1"
    assert set(contract["bundle"]["artifacts"]) >= {"confidence", "preview", "quality_report"}
    assert contract["bundle"]["preview_render_contract"]["rgba_pixel_sha256"] == hashlib.sha256(preview_pixels).hexdigest()
    assert product_contract.verify_product_artifacts(contract) == []

    Path(contract["bundle"]["artifacts"]["preview"]["path"]).write_bytes(b"stale preview")
    assert any(
        item["code"] == "contract.bundle.identity"
        for item in product_contract.verify_product_artifacts(contract)
    )


def test_colmap_utm_affine_includes_grid_rotation_and_scale(tmp_path: Path) -> None:
    if not (colmap_engine.COLMAP_ENV / "bin" / "gdaltransform").is_file():
        pytest.skip("COLMAP GDAL environment is not installed")
    raster = tmp_path / "local.tif"
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (1.0, 1.0, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, -10.0, 20.0, 0.0)
    Image.new("RGBA", (12, 8), (1, 2, 3, 255)).save(raster, tiffinfo=tags)
    env = colmap_engine._base_env()
    env["LD_LIBRARY_PATH"] = str(colmap_engine.COLMAP_ENV / "lib")

    assert colmap_engine._assign_exact_utm_crs(
        raster,
        37.7694,
        -122.4862,
        gdal_bin=str(colmap_engine.COLMAP_ENV / "bin"),
        env=env,
    )
    from dronestrata.product_contract import validate_raster

    report = validate_raster(raster, kind="ortho")
    assert report["crs"]["epsg"] == 32610
    transform = report["geo_transform"]
    assert abs(transform[2]) > 1e-6 and abs(transform[4]) > 1e-6


def test_locked_product_baseline_rejects_regression_before_publish(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "A.JPG").write_bytes(b"source photo")
    dataset = fingerprint_dataset(photos)
    baseline_ortho, baseline_dsm = tmp_path / "baseline_ortho.tif", tmp_path / "baseline_dsm.tif"
    _geotiff(baseline_ortho, rgba=True)
    _geotiff(baseline_dsm, rgba=False)
    baseline_metrics = _qa_metrics()
    baseline_metrics["sharpness_laplacian_var"] = 1000.0
    baseline = build_product_contract(
        engine="colmap",
        dataset=dataset,
        ortho=baseline_ortho,
        dsm=baseline_dsm,
        qa_metrics=baseline_metrics,
        run_id="baseline",
        require_dsm_nodata=True,
    )
    assert baseline["state"] == "accepted"
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline))

    run = tmp_path / "candidate"
    staging, debug = run / ".staging", run / "ortho_debug"
    staging.mkdir(parents=True)
    debug.mkdir()
    ortho, dsm = staging / "Orthomosaic.tif", staging / "dsm.tif"
    _geotiff(ortho, rgba=True)
    _geotiff(dsm, rgba=False)
    candidate_metrics = _qa_metrics()
    candidate_metrics["sharpness_laplacian_var"] = 500.0
    (debug / "stats.json").write_text(json.dumps(candidate_metrics))

    contract, published_ortho, published_dsm = colmap_engine._validate_and_publish(
        ortho,
        dsm,
        run,
        engine="colmap",
        dataset=dataset,
        require_utm=True,
        qa_overrides={},
        qa={"registration": {}},
        baseline=baseline_path,
    )

    assert contract["state"] == "rejected"
    assert published_ortho is None and published_dsm is None
    assert any(item["code"] == "baseline_regression" for item in contract["qa"]["failures"])
    assert not (run / "products").exists()
    assert next((run / "quarantine").iterdir()).is_dir()


def test_resume_requires_a_future_verified_colmap_checkpoint(tmp_path: Path) -> None:
    colmap_update = list(colmap_engine.run_colmap(tmp_path, tmp_path / "out", resume_run_dir=tmp_path / "old"))[-1]
    odm_update = list(odm_engine.run_odm(tmp_path, tmp_path / "out", resume_run_dir=tmp_path / "old"))[-1]

    assert colmap_update["status"] == "action_required"
    assert colmap_update["failure"]["code"] == "checkpoint_missing"
    assert colmap_update["restart_support"]["supported"] is False
    assert colmap_update["restart_support"]["mode"] == "retry_new_run"
    assert odm_update["status"] == "failed"
    assert odm_update["restart_support"]["supported"] is False
    assert odm_update["restart_support"]["mode"] == "retry_new_run"
    assert micmac_restart_support()["mode"] == "retry_new_run"


def test_odm_run_ids_are_unique_and_safe() -> None:
    first, second = odm_engine._safe_run_id(None), odm_engine._safe_run_id(None)
    assert first != second
    assert odm_engine._safe_run_id("../unsafe project") == "unsafe-project"
