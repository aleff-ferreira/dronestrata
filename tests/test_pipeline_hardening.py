from __future__ import annotations

import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, TiffImagePlugin

from dronesuit import colmap_engine, odm_engine
from dronesuit.product_contract import build_product_contract, fingerprint_dataset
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
            stop_event=event,
        ))

    assert time.monotonic() - started < 5


def test_common_colmap_publication_schema_and_atomic_paths(tmp_path: Path) -> None:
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

    contract, published_ortho, published_dsm = colmap_engine._validate_and_publish(
        ortho,
        dsm,
        tmp_path,
        engine="colmap",
        dataset=fingerprint_dataset(photos),
        require_utm=True,
        qa_overrides={},
        qa={"registration": {}},
    )

    assert contract["state"] == "accepted"
    assert published_ortho == tmp_path / "products" / "Orthomosaic.tif"
    assert published_dsm == tmp_path / "products" / "DSM.tif"
    assert published_ortho.is_file() and published_dsm.is_file()
    assert json.loads((tmp_path / "QA" / "product_contract.json").read_text())["publishable"] is True
    assert not staging.exists()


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
    from dronesuit.product_contract import validate_raster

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


def test_resume_is_explicit_retry_for_every_engine(tmp_path: Path) -> None:
    colmap_update = list(colmap_engine.run_colmap(tmp_path, tmp_path / "out", resume_run_dir=tmp_path / "old"))[-1]
    odm_update = list(odm_engine.run_odm(tmp_path, tmp_path / "out", resume_run_dir=tmp_path / "old"))[-1]

    for update in (colmap_update, odm_update):
        assert update["status"] == "failed"
        assert update["restart_support"]["supported"] is False
        assert update["restart_support"]["mode"] == "retry_new_run"
    assert micmac_restart_support()["mode"] == "retry_new_run"


def test_odm_run_ids_are_unique_and_safe() -> None:
    first, second = odm_engine._safe_run_id(None), odm_engine._safe_run_id(None)
    assert first != second
    assert odm_engine._safe_run_id("../unsafe project") == "unsafe-project"
