# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from PIL import Image, TiffImagePlugin

from dronestrata import colmap_engine, odm_engine, product_contract
from dronestrata.photo_map_engine import MapBuildConfig, build_map_command_plan
from dronestrata.product_contract import build_product_contract, fingerprint_dataset
from orthoGEN.pipeline import MicMacPipeline


def _geotiff(path: Path, *, rgba: bool) -> None:
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (1.0, 1.0, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, 500000.0, 9000000.0, 0.0)
    tags[34735] = (1, 1, 0, 1, 3072, 0, 1, 32720)
    if not rgba:
        tags[42113] = "-9999"
    image = Image.new("RGBA", (12, 8), (20, 40, 60, 255)) if rgba else Image.new("F", (12, 8), 4.5)
    image.save(path, tiffinfo=tags)


def _core_metrics() -> dict:
    return {
        "coverage_within_footprint_union": 0.99,
        "coverage_of_canvas": 0.95,
        "largest_fragment_fraction": 1.0,
        "images_contributing": 18,
        "sharpness_laplacian_var": 300.0,
        "color_mean_rgb": [80.0, 90.0, 70.0],
        "color_std_rgb": [20.0, 22.0, 19.0],
    }


def _all_metrics() -> dict:
    return {
        **_core_metrics(),
        "seam_visibility_ratio": 1.1,
        "local_displacement_p90_m": 0.2,
        "overlap_color_diff_mean": 8.0,
    }


def _product_inputs(tmp_path: Path) -> tuple[dict, Path, Path]:
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "A.JPG").write_bytes(b"photo-a")
    ortho, dsm = tmp_path / "ortho.tif", tmp_path / "dsm.tif"
    _geotiff(ortho, rgba=True)
    _geotiff(dsm, rgba=False)
    return fingerprint_dataset(photos), ortho, dsm


def test_explicitly_unobservable_overlap_metrics_do_not_reject_fallback(tmp_path: Path) -> None:
    dataset, ortho, dsm = _product_inputs(tmp_path)
    evidence = {
        name: {
            "status": "not_observable",
            "method": "independently warped source views",
            "reason": "engine did not retain individual orthoviews",
        }
        for name in product_contract.QA_OVERLAP_METRICS
    }
    contract = build_product_contract(
        engine="odm",
        dataset=dataset,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=_core_metrics(),
        qa_evidence=evidence,
        raster_backend="pillow",
    )

    assert contract["state"] == "accepted"
    assert not contract["qa"]["failures"]
    assert {item["code"] for item in contract["qa"]["warnings"]} == {
        f"qa.metric_limited.{name}" for name in product_contract.QA_OVERLAP_METRICS
    }
    assert len(contract["artifacts"]["ortho"]["content_sha256"]) == 64


def test_silent_overlap_metric_omission_still_fails_closed(tmp_path: Path) -> None:
    dataset, ortho, dsm = _product_inputs(tmp_path)
    contract = build_product_contract(
        engine="odm",
        dataset=dataset,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=_core_metrics(),
        raster_backend="pillow",
    )

    assert contract["state"] == "rejected"
    assert any(item["code"].startswith("qa.metric_missing.") for item in contract["qa"]["failures"])


def test_product_commit_failure_quarantines_visible_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = tmp_path / ".products-ready"
    prepared.mkdir()
    (prepared / "Orthomosaic.tif").write_bytes(b"ortho")
    products = tmp_path / "products"

    def fail_write(*_args, **_kwargs):
        raise OSError("simulated contract fsync failure")

    monkeypatch.setattr(product_contract, "verify_product_artifacts", lambda _contract, **_kwargs: [])
    monkeypatch.setattr(product_contract, "write_product_contract", fail_write)
    with pytest.raises(OSError, match="fsync"):
        product_contract.commit_product_directory(prepared, products, {}, tmp_path / "QA" / "product.json")

    assert not products.exists()
    quarantined = list((tmp_path / "quarantine").iterdir())
    assert len(quarantined) == 1
    assert (quarantined[0] / "Orthomosaic.tif").is_file()


def test_artifact_verification_detects_post_validation_tamper(tmp_path: Path) -> None:
    dataset, ortho, dsm = _product_inputs(tmp_path)
    contract = build_product_contract(
        engine="colmap",
        dataset=dataset,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=_all_metrics(),
        raster_backend="pillow",
    )
    assert product_contract.verify_product_artifacts(contract) == []

    with ortho.open("ab") as handle:
        handle.write(b"tampered-after-validation")

    issues = product_contract.verify_product_artifacts(contract)
    assert any(item["code"] == "contract.artifact.ortho.identity" for item in issues)


def test_raster_hash_validation_honors_cancellation(tmp_path: Path) -> None:
    _dataset, ortho, _dsm = _product_inputs(tmp_path)
    event = threading.Event()
    event.set()

    with pytest.raises(product_contract.ProductValidationCancelled):
        product_contract.validate_raster(
            ortho,
            kind="ortho",
            backend="pillow",
            stop_event=event,
        )


def test_odm_registration_count_uses_reconstruction_shots(tmp_path: Path) -> None:
    opensfm = tmp_path / "opensfm"
    opensfm.mkdir()
    (opensfm / "reconstruction.json").write_text(json.dumps([
        {"shots": {"A.JPG": {}, "B.JPG": {}}},
        {"shots": {"C.JPG": {}}},
    ]))

    count, method, observed = odm_engine._odm_registration_evidence(tmp_path, 99)

    assert count == 3
    assert method == "opensfm/reconstruction.json"
    assert observed is True


def test_odm_container_command_carries_run_scoped_cleanup_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "odm_run_identity"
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

    command = odm_engine.build_odm_command(tmp_path, project)

    labels = [command[index + 1] for index, value in enumerate(command[:-1]) if value == "--label"]
    assert "io.dronestrata.managed=true" in labels
    assert f"io.dronestrata.run-id={project.name}" in labels
    cid_index = command.index("--cidfile")
    assert command[cid_index + 1] == str(project / ".odm-container.cid")


def test_similarity_fit_recovers_rotation_scale_and_translation() -> None:
    a, b, tx, ty = 0.98, 0.12, 500000.0, 9000000.0
    controls = []
    for x, y in ((0.0, 0.0), (100.0, 0.0), (0.0, 120.0), (80.0, 90.0)):
        controls.append((x, y, a * x - b * y + tx, b * x + a * y + ty))

    fitted, residuals = colmap_engine._fit_similarity(controls)

    assert fitted == pytest.approx((a, b, tx, ty), abs=1e-7)
    assert max(residuals) < 1e-6


def test_command_plan_matches_selected_reconstruction_engine() -> None:
    images = [f"IMG_{index:04d}.JPG" for index in range(304)]
    colmap = build_map_command_plan(
        images,
        MapBuildConfig(engine="colmap", dense_quality="balanced", colmap_matching_strategy="auto"),
    )
    odm = build_map_command_plan(images, MapBuildConfig(engine="odm", dense_quality="balanced"))
    micmac = build_map_command_plan(images, MapBuildConfig(engine="micmac", dense_quality="balanced"))

    assert colmap["engine"] == "colmap" and colmap["engine_mode"] == "cuda"
    assert odm["engine"] == "odm" and odm["engine_mode"] == "native_or_container"
    assert micmac["engine"] == "mm3d"
    assert any(item["cmd"][:2] == ["colmap", "feature_extractor"] for item in colmap["commands"])
    assert any(item["cmd"][0] == "odm" for item in odm["commands"])
    assert not any(item["cmd"][0] == "mm3d" for item in colmap["commands"] + odm["commands"])
    assert colmap["estimated_seconds"] != micmac["estimated_seconds"]


def test_tawny_overflow_tiles_assemble_into_bigtiff(tmp_path: Path) -> None:
    source = tmp_path / "Ortho-MEC-Malt"
    source.mkdir()
    (source / "Orthomosaic.tif").write_bytes(b"truncated-classic-tiff")
    (source / "Orthomosaic.tfw").write_text("0.2\n0\n0\n-0.2\n500000.1\n9000000.1\n")
    sizes = {(0, 0): (4, 3), (1, 0): (3, 3), (0, 1): (4, 2), (1, 1): (3, 2)}
    for (column, row), size in sizes.items():
        Image.new("RGB", size, (20 + column * 40, 30 + row * 50, 60)).save(
            source / f"Orthomosaic_Tile_{column}_{row}.tif"
        )

    pipeline = MicMacPipeline()
    list(pipeline._assemble_tawny_tiles(tmp_path, "Ortho-MEC-Malt", "Orthomosaic.tif"))

    with Image.open(source / "Orthomosaic.tif") as assembled:
        assert assembled.size == (7, 5)
        assert assembled.mode == "RGB"
    assert json.loads((tmp_path / "QA" / "tawny_tiles.json").read_text())["tile_count"] == 4


def test_micmac_terrain_mask_becomes_real_alpha(tmp_path: Path) -> None:
    source, mec = tmp_path / "Ortho-MEC-Malt", tmp_path / "MEC-Malt"
    source.mkdir()
    mec.mkdir()
    ortho = source / "Orthomosaic.tif"
    Image.new("RGB", (8, 6), (0, 0, 0)).save(ortho)
    (source / "Orthomosaic.tfw").write_text("0.2\n0\n0\n-0.2\n500000.1\n9000000.1\n")
    mask = Image.new("L", (2, 2))
    mask.putdata([1, 0, 1, 1])
    mask.save(mec / "AutoMask.tif")
    (mec / "mask.xml").write_text(
        "<FileOriMnt><NombrePixels>2 2</NombrePixels>"
        "<OriginePlani>500000.4 8999999.85</OriginePlani>"
        "<ResolutionPlani>0.8 -0.6</ResolutionPlani></FileOriMnt>"
    )
    (source / "MTDMaskOrtho.xml").write_text(
        "<MasqMesures><NameFile>../MEC-Malt/AutoMask.tif</NameFile>"
        "<NameMTD>../MEC-Malt/mask.xml</NameMTD></MasqMesures>"
    )
    pipeline = MicMacPipeline()
    generator = pipeline._normalise_tawny_rgba(tmp_path, "Ortho-MEC-Malt", ortho)
    while True:
        try:
            next(generator)
        except StopIteration as finished:
            evidence = finished.value
            break

    assert evidence["status"] == "measured"
    with Image.open(ortho) as normalized:
        assert normalized.mode == "RGBA"
        assert normalized.getchannel("A").getextrema() == (0, 255)
