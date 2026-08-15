# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import hashlib
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, TiffImagePlugin

from dronestrata import product_contract
from dronestrata.incident_audit import AUDIT_SCHEMA, supersede_fragmented_contract
from dronestrata.product_contract import (
    QA_REQUIRED_METRICS,
    build_product_contract,
    commit_product_directory,
    create_staging_area,
    fingerprint_dataset,
    override_qa_failures,
    quarantine_artifacts,
    stage_artifacts,
    validate_product_contract,
    validate_raster,
    verify_product_artifacts,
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


def _attach_companion_bundle(contract: dict, root: Path, *, metric_version: str) -> None:
    preview_path = root / "Preview.png"
    preview_image = Image.new("RGBA", (7, 5), (20, 40, 60, 255))
    preview_image.save(preview_path)
    payloads = {
        "confidence": ("Confidence.tif", b"confidence"),
        "quality_report": ("QualityReport.json", b"{}\n"),
    }
    companions = {}
    for role, (name, payload) in payloads.items():
        path = root / name
        path.write_bytes(payload)
        companions[role] = {
            "path": str(path),
            "relative_path": name,
            "content_sha256": hashlib.sha256(payload).hexdigest(),
            "byte_size": len(payload),
            "source_orthomosaic_sha256": contract["artifacts"]["ortho"]["content_sha256"],
        }
    preview_payload = preview_path.read_bytes()
    companions["preview"] = {
        "path": str(preview_path),
        "relative_path": preview_path.name,
        "content_sha256": hashlib.sha256(preview_payload).hexdigest(),
        "byte_size": len(preview_payload),
        "source_orthomosaic_sha256": contract["artifacts"]["ortho"]["content_sha256"],
    }
    contract["bundle"] = {
        "schema": "dronestrata.product-bundle/v1",
        "run_id": contract["run_id"],
        "source_orthomosaic_sha256": contract["artifacts"]["ortho"]["content_sha256"],
        "metric_definition_version": metric_version,
        "preview_render_contract": {
            "schema": "dronestrata.preview-render-contract/v1",
            "source_orthomosaic_sha256": contract["artifacts"]["ortho"]["content_sha256"],
            "preview_content_sha256": companions["preview"]["content_sha256"],
            "dimensions_px": [preview_image.width, preview_image.height],
            "mode": "RGBA",
            "alpha": "straight_unpremultiplied_0_or_255",
            "pixel_encoding": "row-major-rgba8",
            "rgba_pixel_sha256": hashlib.sha256(preview_image.tobytes()).hexdigest(),
            "sampling": "nearest_pixel_at_fixed_stride",
            "downsample_factor": 1,
        },
        "artifacts": companions,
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


def test_product_contract_carries_strict_optional_acquisition_evidence(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "capture.jpg").write_bytes(b"photo")
    ortho, dsm = tmp_path / "ortho.tif", tmp_path / "dsm.tif"
    _geotiff(ortho, rgba=True)
    _geotiff(dsm, rgba=False)
    evidence = {
        "schema": "dronestrata.product-acquisition-evidence/v1",
        "manifest_sha256": "a" * 64,
        "binding_sha256": "b" * 64,
        "geometry_source": "accepted_measured_camera_rays",
        "texture_source": "winner_measured_image_through_accepted_geometry",
        "synthetic_observations_count_as_independent": False,
        "multiscale_raster_sha256": "c" * 64,
        "fine_measured_geometry_fraction": 0.95,
        "coarse_fallback_geometry_fraction": 0.05,
        "unresolved_geometry_fraction": 0.0,
    }

    contract = build_product_contract(
        engine="colmap",
        dataset=photos,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=_metrics(),
        acquisition_evidence=evidence,
        raster_backend="pillow",
    )

    assert contract["acquisition_evidence"] == evidence
    assert validate_product_contract(contract) == []
    contract["acquisition_evidence"]["synthetic_observations_count_as_independent"] = True
    issues = validate_product_contract(contract)
    assert any(issue["code"] == "contract.acquisition.synthetic" for issue in issues)

    contract["acquisition_evidence"]["synthetic_observations_count_as_independent"] = False
    contract["acquisition_evidence"]["coarse_fallback_geometry_fraction"] = 1.2
    issues = validate_product_contract(contract)
    assert any(
        issue["code"] == "contract.acquisition.coarse_fallback_geometry_fraction"
        for issue in issues
    )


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

    assert launched and getattr(launched[0], "_dronestrata_guarded", False) is (sys.platform != "win32")
    assert time.monotonic() - started < 5


def test_companion_bundle_is_bound_to_run_and_orthomosaic_bytes(tmp_path: Path) -> None:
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
        raster_backend="pillow",
        run_id="run-content-bound",
    )
    _attach_companion_bundle(contract, tmp_path, metric_version="test-v1")

    assert validate_product_contract(contract) == []
    assert verify_product_artifacts(contract) == []

    render_record = contract["bundle"].pop("preview_render_contract")
    assert any(item["code"] == "contract.bundle.preview_render" for item in validate_product_contract(contract))
    contract["bundle"]["preview_render_contract"] = render_record

    (tmp_path / "Preview.png").write_bytes(b"stale preview")
    issues = verify_product_artifacts(contract)
    assert any(item["code"] == "contract.bundle.identity" for item in issues)

    contract["bundle"]["run_id"] = "other-run"
    assert any(item["code"] == "contract.bundle.run" for item in validate_product_contract(contract))


def test_colmap_publication_cannot_commit_without_complete_companion_bundle(tmp_path: Path) -> None:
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
        raster_backend="pillow",
        run_id="run-missing-companions",
    )
    assert contract["state"] == "accepted"
    prepared = tmp_path / "prepared"
    prepared.mkdir()

    with pytest.raises(ValueError, match="content-bound confidence, report, and preview bundle"):
        commit_product_directory(prepared, tmp_path / "products", contract, tmp_path / "QA" / "product.json")

    assert prepared.is_dir()
    assert not (tmp_path / "products").exists()


def test_fragmentation_audit_atomically_supersedes_false_acceptance(tmp_path: Path) -> None:
    run = tmp_path / "run-accepted"
    products = run / "products"
    qa = run / "QA"
    products.mkdir(parents=True)
    qa.mkdir()
    ortho, dsm = products / "Orthomosaic.tif", products / "DSM.tif"
    _geotiff(ortho, rgba=True)
    _geotiff(dsm, rgba=False)
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "capture.jpg").write_bytes(b"photo")
    contract = build_product_contract(
        engine="colmap",
        dataset=photos,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=_metrics(),
        qa_hotspots=[],
        raster_backend="pillow",
        run_id=run.name,
    )
    assert contract["state"] == "accepted"
    _attach_companion_bundle(contract, products, metric_version="test-v2")
    assert validate_product_contract(contract) == []
    (qa / "product_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    audit = {
        "schema": AUDIT_SCHEMA,
        "metric_definition_version": "test-v2",
        "raster_integrity": {
            "status": "fragmented",
            "internal_nodata_fraction": 0.09,
            "low_density_fraction": 0.11,
            "largest_internal_hole_area_m2": 7800.0,
            "largest_internal_hole_fraction": 0.013,
        },
        "artifacts": {
            "products/Orthomosaic.tif": {
                "sha256": contract["artifacts"]["ortho"]["content_sha256"],
            },
        },
    }
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    archive = tmp_path / "original-contract.json"

    supersede_fragmented_contract(run, audit_path, archive)

    replaced = json.loads((qa / "product_contract.json").read_text(encoding="utf-8"))
    assert replaced["state"] == "rejected"
    assert replaced["publishable"] is False
    assert replaced["qa"]["status"] == "failed"
    assert replaced["qa"]["failures"][-1]["code"] == "fragmented_product"
    assert replaced["qa"]["failures"][-1]["overrideable"] is True
    assert not products.exists()
    assert Path(replaced["artifacts"]["ortho"]["path"]).is_file()
    assert Path(replaced["artifacts"]["dsm"]["path"]).is_file()
    assert all(Path(item["path"]).is_file() for item in replaced["bundle"]["artifacts"].values())
    assert verify_product_artifacts(replaced) == []
    assert archive.stat().st_mode & 0o222 == 0
