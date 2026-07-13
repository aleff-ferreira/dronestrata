from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, TiffImagePlugin

from dronesuit import product_contract
from dronesuit.product_contract import (
    QA_REQUIRED_METRICS,
    build_product_contract,
    create_staging_area,
    fingerprint_dataset,
    override_qa_failures,
    quarantine_artifacts,
    stage_artifacts,
    validate_product_contract,
    validate_raster,
)


def _geotiff(path: Path, *, rgba: bool, epsg: int = 32720) -> None:
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (1.0, 1.0, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, 500000.0, 9000000.0, 0.0)
    tags[34735] = (1, 1, 0, 1, 3072, 0, 1, epsg)
    image = Image.new("RGBA", (12, 8), (20, 40, 60, 255)) if rgba else Image.new("F", (12, 8), 4.5)
    image.save(path, tiffinfo=tags)


def _metrics() -> dict:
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
    }


def test_dataset_fingerprint_is_content_bound_not_folder_bound(tmp_path: Path) -> None:
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    for root in (left, right):
        (root / "A.JPG").write_bytes(b"first photo")
        (root / "B.JPG").write_bytes(b"second photo")

    first = fingerprint_dataset(left)
    second = fingerprint_dataset(right)
    assert first["digest"] == second["digest"]
    assert first["file_count"] == 2
    (right / "B.JPG").write_bytes(b"changed photo")
    assert fingerprint_dataset(right)["digest"] != first["digest"]


def test_raster_validation_distinguishes_integrity_and_georeference(tmp_path: Path) -> None:
    missing = validate_raster(tmp_path / "missing.tif", kind="ortho")
    assert missing["status"] == "missing" and missing["valid"] is False

    corrupt_path = tmp_path / "corrupt.tif"
    corrupt_path.write_bytes(b"not a tiff")
    corrupt = validate_raster(corrupt_path, kind="ortho", backend="pillow")
    assert corrupt["status"] == "corrupt" and corrupt["valid"] is False

    plain_path = tmp_path / "plain.tif"
    Image.new("RGBA", (5, 4), (1, 2, 3, 255)).save(plain_path)
    plain = validate_raster(plain_path, kind="ortho", backend="pillow")
    assert plain["valid"] is True
    assert plain["georeference_status"] == "unreferenced"
    assert plain["meets_product_contract"] is False

    referenced_path = tmp_path / "referenced.tif"
    _geotiff(referenced_path, rgba=True)
    referenced = validate_raster(referenced_path, kind="ortho", backend="pillow")
    assert referenced["status"] == "valid"
    assert referenced["georeference_status"] == "utm"
    assert referenced["crs"]["epsg"] == 32720
    assert referenced["extent"] == [500000.0, 8999992.0, 500012.0, 9000000.0]


def test_contract_qa_override_never_overrides_corrupt_artifact(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "capture.jpg").write_bytes(b"photo")
    ortho, dsm = tmp_path / "ortho.tif", tmp_path / "dsm.tif"
    _geotiff(ortho, rgba=True)
    _geotiff(dsm, rgba=False)

    contract = build_product_contract(
        engine="colmap",
        dataset=photos,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=_metrics(),
        qa_hotspots=[],
        qa_failures=[{"code": "qa.blur", "message": "Map is blurry", "overrideable": True}],
        raster_backend="pillow",
    )
    assert contract["state"] == "rejected"
    accepted = override_qa_failures(contract, "qa.blur", reason="Operator accepts this survey")
    assert accepted["state"] == "accepted"
    assert accepted["qa"]["status"] == "overridden"
    assert validate_product_contract(accepted) == []

    ortho.write_bytes(b"corrupt")
    invalid = build_product_contract(
        engine="colmap",
        dataset=photos,
        ortho=ortho,
        dsm=dsm,
        qa_metrics={key: _metrics()[key] for key in QA_REQUIRED_METRICS},
        qa_failures=[{"code": "qa.blur", "message": "Map is blurry", "overrideable": True}],
        raster_backend="pillow",
    )
    overridden = override_qa_failures(invalid, "*", reason="Use anyway")
    assert overridden["state"] == "invalid"
    assert overridden["publishable"] is False


def test_rejected_staging_area_moves_to_quarantine(tmp_path: Path) -> None:
    source = tmp_path / "raw.tif"
    source.write_bytes(b"artifact")
    stage = create_staging_area(tmp_path, "run-1")
    staged = stage_artifacts({"ortho": source}, stage)
    assert Path(staged["ortho"]).read_bytes() == b"artifact"
    quarantined = quarantine_artifacts(stage, tmp_path / "quarantine", reason="QA rejected")
    assert not stage.exists()
    record = json.loads((quarantined / "quarantine.json").read_text())
    assert record["reason"] == "QA rejected"


def test_product_inspector_capture_is_guarded_and_cancellable(monkeypatch: pytest.MonkeyPatch) -> None:
    launched: list[object] = []
    real_guarded_popen = product_contract.guarded_popen

    def record_guard(*args, **kwargs):
        process = real_guarded_popen(*args, **kwargs)
        launched.append(process)
        return process

    monkeypatch.setattr(product_contract, "guarded_popen", record_guard)
    stop = threading.Event()
    timer = threading.Timer(0.1, stop.set)
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(product_contract.ProductValidationCancelled):
            product_contract._capture_cancellable(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                env=None,
                timeout=60,
                stop_event=stop,
            )
    finally:
        timer.cancel()
        timer.join()

    assert launched and getattr(launched[0], "_dronesuit_guarded", False) is (sys.platform != "win32")
    assert time.monotonic() - started < 5
