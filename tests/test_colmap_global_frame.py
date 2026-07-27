# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import inspect
import json
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dronestrata import colmap_engine
from dronestrata import georeference


PDAL = colmap_engine.COLMAP_ENV / "bin" / "pdal"


def _fix(index: int, *, longitude: float = -63.5) -> georeference.GeoFix:
    return georeference.GeoFix(
        name=f"IMG_{index:04d}.JPG",
        latitude=-8.0,
        longitude=longitude,
        altitude_m=170.0 + index,
    )


def test_global_georeference_preflight_records_complete_3d_fixes_and_crs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = [tmp_path / f"IMG_{index:04d}.JPG" for index in range(1, 7)]
    fixes = [_fix(index) for index in range(1, 7)]
    monkeypatch.setattr(georeference, "extract_geofixes", lambda paths: (fixes, []))
    evidence = tmp_path / "QA" / "georeference_preflight.json"

    observed, crs, issues = colmap_engine._global_georeference_preflight(images, evidence)

    document = json.loads(evidence.read_text(encoding="utf-8"))
    assert observed == fixes
    assert issues == []
    assert crs.epsg == 32720
    assert document["status"] == "passed"
    assert document["complete_3d_fix_count"] == 6
    assert document["candidate_crs"]["epsg"] == 32720


def test_global_georeference_preflight_fails_with_too_few_3d_fixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = [tmp_path / f"IMG_{index:04d}.JPG" for index in range(1, 8)]
    fixes = [_fix(index) for index in range(1, 6)]
    issue = {"image": "IMG_0006.JPG", "code": "absolute_altitude_missing"}
    monkeypatch.setattr(georeference, "extract_geofixes", lambda paths: (fixes, [issue]))
    evidence = tmp_path / "preflight.json"

    with pytest.raises(georeference.GeoreferenceError, match="absolute altitude") as caught:
        colmap_engine._global_georeference_preflight(images, evidence)

    document = json.loads(evidence.read_text(encoding="utf-8"))
    assert caught.value.code == "insufficient_3d_gps_controls"
    assert document["status"] == "failed"
    assert document["failure"]["code"] == "insufficient_3d_gps_controls"
    assert document["extraction_issues"] == [issue]


def test_global_georeference_preflight_rejects_mixed_utm_zones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = [tmp_path / f"IMG_{index:04d}.JPG" for index in range(1, 7)]
    fixes = [_fix(index, longitude=-63.5 if index < 6 else -57.5) for index in range(1, 7)]
    monkeypatch.setattr(georeference, "extract_geofixes", lambda paths: (fixes, []))
    evidence = tmp_path / "preflight.json"

    with pytest.raises(georeference.GeoreferenceError) as caught:
        colmap_engine._global_georeference_preflight(images, evidence)

    assert caught.value.code == "gps_crs_inconsistent"
    assert '"gps_crs_inconsistent"' in evidence.read_text(encoding="utf-8")


def test_global_dense_pipeline_adds_anchor_and_embeds_projected_crs(tmp_path: Path) -> None:
    fused = tmp_path / "fused.ply"
    destination = tmp_path / "DenseCloud.laz"
    wkt = 'PROJCRS["WGS 84 / UTM zone 20S",ID["EPSG",32720]]'

    pipeline = colmap_engine._global_dense_pipeline(
        fused,
        destination,
        anchor_utm_m=(442_065.5, 9_111_167.0, 171.823),
        srs=wkt,
    )

    stages = pipeline["pipeline"]
    assert stages[0] == {"type": "readers.ply", "filename": str(fused)}
    assert stages[1]["type"] == "filters.transformation"
    values = [float(value) for value in stages[1]["matrix"].split()]
    assert values == pytest.approx([
        1, 0, 0, 442_065.5,
        0, 1, 0, 9_111_167.0,
        0, 0, 1, 171.823,
        0, 0, 0, 1,
    ])
    writer = stages[2]
    assert writer["filename"] == str(destination)
    assert writer["a_srs"] == wkt
    assert writer["compression"] == "laszip"
    assert (writer["scale_x"], writer["scale_y"], writer["scale_z"]) == (0.001, 0.001, 0.001)
    assert (writer["offset_x"], writer["offset_y"], writer["offset_z"]) == ("auto", "auto", "auto")


def test_global_dense_pipeline_applies_the_validated_surface_crop_before_translation(tmp_path: Path) -> None:
    pipeline = colmap_engine._global_dense_pipeline(
        tmp_path / "fused.ply",
        tmp_path / "DenseCloud.laz",
        anchor_utm_m=(442_000.0, 9_111_000.0, 172.0),
        srs="EPSG:32720",
        crop_bounds="([-20,20],[-30,30],[-40,10])",
    )

    stages = pipeline["pipeline"]
    assert [stage["type"] for stage in stages] == [
        "readers.ply",
        "filters.crop",
        "filters.outlier",
        "filters.range",
        "filters.transformation",
        "writers.las",
    ]
    assert stages[1]["bounds"] == "([-20,20],[-30,30],[-40,10])"


def _dense_summary(*, epsg: int = 32720, local: bool = False) -> dict:
    bounds = (
        {"minx": -10.0, "miny": -10.0, "maxx": 10.0, "maxy": 10.0, "minz": -2.0, "maxz": 2.0}
        if local
        else {
            "minx": 441_990.0,
            "miny": 9_110_990.0,
            "maxx": 442_010.0,
            "maxy": 9_111_010.0,
            "minz": 70.0,
            "maxz": 90.0,
        }
    )
    return {
        "summary": {
            "bounds": bounds,
            "metadata": {
                "count": 4,
                "comp_spatialreference": f'PROJCS["WGS 84 / UTM",AUTHORITY["EPSG","{epsg}"]]',
                "scale_x": 0.001,
                "scale_y": 0.001,
                "scale_z": 0.001,
                "compressed": True,
            },
        }
    }


def test_dense_cloud_header_must_have_global_bounds_matching_gps_and_crs() -> None:
    gps_footprint = [441_995.0, 9_110_995.0, 442_005.0, 9_111_005.0]
    evidence = colmap_engine._validate_dense_cloud_summary(
        _dense_summary(),
        epsg=32720,
        gps_footprint=gps_footprint,
        expected_accuracy_m=5.0,
    )
    assert evidence["status"] == "passed"
    assert evidence["point_count"] == 4

    with pytest.raises(georeference.GeoreferenceError) as local:
        colmap_engine._validate_dense_cloud_summary(
            _dense_summary(local=True),
            epsg=32720,
            gps_footprint=gps_footprint,
            expected_accuracy_m=5.0,
        )
    assert local.value.code == "dense_cloud_footprint_mismatch"

    with pytest.raises(georeference.GeoreferenceError) as wrong_crs:
        colmap_engine._validate_dense_cloud_summary(
            _dense_summary(epsg=32721),
            epsg=32720,
            gps_footprint=gps_footprint,
            expected_accuracy_m=5.0,
        )
    assert wrong_crs.value.code == "dense_cloud_crs_mismatch"


def test_dense_cloud_extent_cannot_hide_far_field_outliers_behind_a_small_overlap() -> None:
    document = _dense_summary()
    document["summary"]["bounds"].update({
        "minx": 439_000.0,
        "miny": 9_108_000.0,
        "maxx": 445_000.0,
        "maxy": 9_114_000.0,
    })

    with pytest.raises(georeference.GeoreferenceError) as caught:
        colmap_engine._validate_dense_cloud_summary(
            document,
            epsg=32720,
            gps_footprint=[441_995.0, 9_110_995.0, 442_005.0, 9_111_005.0],
            expected_accuracy_m=5.0,
        )

    assert caught.value.code == "dense_cloud_extent_excessive"


def test_dense_cloud_uses_validated_scene_extent_without_weakening_gps_overlap() -> None:
    document = _dense_summary()
    document["summary"]["bounds"].update({
        "minx": 441_900.0,
        "miny": 9_110_900.0,
        "maxx": 442_100.0,
        "maxy": 9_111_100.0,
    })
    gps_footprint = [441_995.0, 9_110_995.0, 442_005.0, 9_111_005.0]
    allowed_scene_extent = [441_890.0, 9_110_890.0, 442_110.0, 9_111_110.0]

    evidence = colmap_engine._validate_dense_cloud_summary(
        document,
        epsg=32720,
        gps_footprint=gps_footprint,
        expected_accuracy_m=5.0,
        allowed_scene_extent=allowed_scene_extent,
    )

    assert evidence["gps_footprint_overlap"]["status"] == "passed"
    assert evidence["extent_containment"]["allowed_extent"] == allowed_scene_extent

    document["summary"]["bounds"]["maxx"] = 442_200.0
    with pytest.raises(georeference.GeoreferenceError) as caught:
        colmap_engine._validate_dense_cloud_summary(
            document,
            epsg=32720,
            gps_footprint=gps_footprint,
            expected_accuracy_m=5.0,
            allowed_scene_extent=allowed_scene_extent,
        )

    assert caught.value.code == "dense_cloud_extent_excessive"


@pytest.mark.skipif(not PDAL.is_file(), reason="managed PDAL is unavailable")
def test_dense_laz_transform_and_crs_survive_pdal_readback(tmp_path: Path) -> None:
    source = tmp_path / "working.ply"
    source.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        "-10 -10 -2 1 2 3\n10 -10 -1 4 5 6\n10 10 1 7 8 9\n-10 10 2 10 11 12\n"
    )
    destination = tmp_path / "DenseCloud.laz"
    pipeline = tmp_path / "pipeline.json"
    pipeline.write_text(json.dumps(colmap_engine._global_dense_pipeline(
        source,
        destination,
        anchor_utm_m=(442_000.0, 9_111_000.0, 172.0),
        srs="EPSG:32720",
    )))
    subprocess.run(
        colmap_engine._env_run(str(PDAL), "pipeline", str(pipeline)),
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "MAMBA_ROOT_PREFIX": str(colmap_engine.TOOLS_ROOT / "mamba_root")},
    )

    evidence = colmap_engine._validate_global_dense(
        str(PDAL),
        destination,
        epsg=32720,
        gps_footprint=[441_995.0, 9_110_995.0, 442_005.0, 9_111_005.0],
        expected_accuracy_m=5.0,
    )

    assert evidence["bounds"]["extent"] == pytest.approx(
        [441_990.0, 9_110_990.0, 442_010.0, 9_111_010.0]
    )
    assert evidence["bounds"]["z_range"] == pytest.approx([170.0, 174.0])
    assert evidence["scale_xyz_m"] == [0.001, 0.001, 0.001]


@pytest.mark.parametrize(
    ("anchor", "srs"),
    [((float("nan"), 1.0, 2.0), "EPSG:32720"), ((1.0, 2.0, 3.0), "")],
)
def test_global_dense_pipeline_rejects_unpublishable_reference(
    tmp_path: Path,
    anchor: tuple[float, float, float],
    srs: str,
) -> None:
    with pytest.raises(ValueError):
        colmap_engine._global_dense_pipeline(
            tmp_path / "fused.ply",
            tmp_path / "cloud.laz",
            anchor_utm_m=anchor,
            srs=srs,
        )


def test_surface_recovery_validates_new_global_cloud_before_atomic_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    staging = run_dir / ".staging"
    qa = run_dir / "QA"
    staging.mkdir(parents=True)
    qa.mkdir()
    old_cloud = staging / "DenseCloud.laz"
    old_cloud.write_bytes(b"geometric-cloud")
    fused = run_dir / "dense" / "fused.ply"
    fused.parent.mkdir()
    fused.write_bytes(b"recovered-surface")
    georef_manifest = qa / "georeference.json"
    georef_manifest.write_text(json.dumps({
        "ok": True,
        "accepted": True,
        "epsg": 32720,
        "anchor": {"x": 442_000.0, "y": 9_111_000.0, "z": 170.0},
        "projected_gps_footprint": [441_990.0, 9_110_990.0, 442_010.0, 9_111_010.0],
        "expected_horizontal_accuracy_m": 5.0,
        "validation": {},
    }), encoding="utf-8")
    observed_validation_path: list[Path] = []

    def fake_export(_pdal, _fused, destination, *_args, **_kwargs):
        assert destination != old_cloud
        destination.write_bytes(b"recovered-global-cloud")
        yield {"status": "exported", "running": True}

    def fake_validate(_pdal, destination, **_kwargs):
        observed_validation_path.append(destination)
        assert destination.read_bytes() == b"recovered-global-cloud"
        return {"status": "passed", "point_count": 1_000_000}

    monkeypatch.setattr(colmap_engine, "_export_global_dense", fake_export)
    monkeypatch.setattr(colmap_engine, "_validate_global_dense", fake_validate)
    debug = run_dir / "ortho_debug"
    debug.mkdir()
    (debug / "georeference_publication.json").write_text(json.dumps({
        "validation": {"dense_cloud": {"point_count": 10}},
    }), encoding="utf-8")
    (debug / "stats.json").write_text(json.dumps({
        "georeference": {"validation": {"dense_cloud": {"point_count": 10}}},
    }), encoding="utf-8")

    updates = list(colmap_engine._refresh_global_surface_after_recovery(
        fused,
        run_dir=run_dir,
        georef_manifest=georef_manifest,
        source_manifest=None,
        crop_contract={
            "bounds_local": {
                "x": [-10.0, 10.0],
                "y": [-10.0, 10.0],
                "z": [-100.0, 100.0],
            },
            "pdal_bounds": "([-10,10],[-10,10],[-100,100])",
        },
        registered_images=103,
        stop_event=None,
    ))

    assert updates
    assert observed_validation_path[0].name.startswith(".DenseCloud.surface-recovery-")
    assert old_cloud.read_bytes() == b"recovered-global-cloud"
    superseded = qa / "dense_surface_attempts" / "01-geometric-spatially-incomplete" / "DenseCloud.laz"
    assert superseded.read_bytes() == b"geometric-cloud"
    recovery = json.loads((qa / "dense_surface_recovery.json").read_text(encoding="utf-8"))
    assert recovery["global_surface_binding"]["superseded_dense_cloud"] == str(superseded)
    published_georef = json.loads((debug / "georeference_publication.json").read_text(encoding="utf-8"))
    published_stats = json.loads((debug / "stats.json").read_text(encoding="utf-8"))
    assert published_georef["validation"]["dense_cloud"]["point_count"] == 1_000_000
    assert published_stats["georeference"]["validation"]["dense_cloud"]["point_count"] == 1_000_000


def test_surface_recovery_does_not_call_a_qa_candidate_passed(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "QA").mkdir(parents=True)
    (run_dir / "ortho_debug").mkdir()
    (run_dir / "QA" / "dense_surface_recovery.json").write_text(
        json.dumps({"status": "candidate_selected"}), encoding="utf-8"
    )
    (run_dir / "QA" / "dense_fusion.json").write_text(
        json.dumps({"spatial_recovery": {"status": "provisional"}}), encoding="utf-8"
    )
    (run_dir / "ortho_debug" / "stage_result.json").write_text(json.dumps({
        "status": "candidate",
        "evidence": {
            "failures": [{
                "code": "local_misregistration",
                "message": "fixed-domain displacement is above tolerance",
                "overrideable": True,
                "overridden": False,
            }],
        },
    }), encoding="utf-8")

    result = colmap_engine._record_surface_recovery_product_qa(run_dir)

    assert result["status"] == "candidate"
    recovery = json.loads((run_dir / "QA" / "dense_surface_recovery.json").read_text(encoding="utf-8"))
    assert recovery["status"] == "surface_recovered_product_candidate"
    assert recovery["product_qa"]["active_failures"][0]["code"] == "local_misregistration"
    fusion = json.loads((run_dir / "QA" / "dense_fusion.json").read_text(encoding="utf-8"))
    assert fusion["spatial_recovery"]["status"] == "passed_spatial_support_product_qa_candidate"


def test_sparse_transform_uses_colmap_model_transformer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    transform = tmp_path / "transform.txt"
    transform.write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n", encoding="utf-8")
    destination = tmp_path / "global"
    captured: list[list[str]] = []

    def fake_stream(command, stage, run_dir, *, progress_stage, stop_event=None):
        captured.append(command)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            (destination / name).write_bytes(b"model")
        yield {"status": stage, "running": True}

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)

    updates = list(colmap_engine._transform_sparse_model(
        "colmap",
        source,
        destination,
        transform,
        tmp_path,
        stop_event=None,
        progress_stage="georeference",
        stage="Global sparse",
    ))

    command = captured[0]
    assert updates and "model_transformer" in command
    assert command[command.index("--input_path") + 1] == str(source)
    assert command[command.index("--output_path") + 1] == str(destination)
    assert command[command.index("--transform_path") + 1] == str(transform)


def test_sparse_model_camera_centres_are_verified_after_both_transforms(tmp_path: Path) -> None:
    source_points = np.asarray([
        (0.0, 0.0, 0.0),
        (50.0, 0.0, 1.0),
        (0.0, 60.0, 2.0),
        (50.0, 60.0, 0.5),
        (15.0, 20.0, 8.0),
        (42.0, 13.0, 5.0),
    ])
    angle = math.radians(12.0)
    rotation = (
        (math.cos(angle), -math.sin(angle), 0.0),
        (math.sin(angle), math.cos(angle), 0.0),
        (0.0, 0.0, 1.0),
    )
    global_transform = georeference.Similarity3D(2.0, rotation, (442_000.0, 9_111_000.0, 170.0))
    anchor = np.asarray((442_040.0, 9_111_060.0, 174.0))
    working_transform = georeference.Similarity3D(
        global_transform.scale,
        global_transform.rotation,
        tuple(np.asarray(global_transform.translation) - anchor),
    )
    solution = SimpleNamespace(
        crs=georeference.ProjectedCRS(32720, 20, "south", "UTM"),
        global_transform=global_transform,
        working_transform=working_transform,
    )

    def write_centres(folder: Path, points: np.ndarray) -> None:
        folder.mkdir()
        records = []
        for index, (x, y, z) in enumerate(points, 1):
            records.extend([f"{index} 1 0 0 0 {-x:.17g} {-y:.17g} {-z:.17g} 1 IMG_{index:04d}.JPG", ""])
        (folder / "images.txt").write_text("\n".join(records))

    source = tmp_path / "source"
    working = tmp_path / "working"
    global_model = tmp_path / "global"
    write_centres(source, source_points)
    write_centres(working, working_transform.apply(source_points))
    write_centres(global_model, global_transform.apply(source_points))

    evidence = colmap_engine._validate_sparse_frames(source, working, global_model, solution)

    assert evidence["status"] == "passed"
    assert evidence["camera_count"] == 6
    assert evidence["global_max_transform_error_m"] < 1e-8
    assert evidence["utm_plausibility"]["plausible"] is True


def test_global_frame_adapter_fits_registered_camera_centres(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model"
    images = tmp_path / "images"
    model.mkdir()
    images.mkdir()
    source_points = [
        (0.0, 0.0, 0.0),
        (50.0, 0.0, 1.0),
        (0.0, 60.0, 2.0),
        (50.0, 60.0, 0.5),
        (15.0, 20.0, 8.0),
        (42.0, 13.0, 5.0),
        (8.0, 48.0, 6.0),
        (37.0, 44.0, 3.0),
    ]
    records: list[str] = []
    names: set[str] = set()
    for image_id, (x, y, z) in enumerate(source_points, 1):
        name = f"IMG_{image_id:04d}.JPG"
        names.add(name)
        (images / name).write_bytes(b"photo")
        records.extend([f"{image_id} 1 0 0 0 {-x} {-y} {-z} 1 {name}", ""])
    (model / "images.txt").write_text("\n".join(records), encoding="utf-8")

    angle = math.radians(12.0)
    rotation = (
        (math.cos(angle), -math.sin(angle), 0.0),
        (math.sin(angle), math.cos(angle), 0.0),
        (0.0, 0.0, 1.0),
    )
    expected = georeference.Similarity3D(2.0, rotation, (442_000.0, 9_111_000.0, 170.0))
    targets = expected.apply(source_points)
    crs = georeference.ProjectedCRS(
        32720,
        20,
        "south",
        'PROJCRS["WGS 84 / UTM zone 20S",ID["EPSG",32720]]',
    )
    projected = [
        georeference.ProjectedGeoFix(
            name=f"IMG_{index:04d}.JPG",
            latitude=-8.0,
            longitude=-63.5,
            east_m=float(target[0]),
            north_m=float(target[1]),
            altitude_m=float(target[2]),
            horizontal_accuracy_m=2.0,
            vertical_accuracy_m=4.0,
            altitude_source="test",
            vertical_reference="test",
            crs=crs,
        )
        for index, target in enumerate(targets, 1)
    ]
    monkeypatch.setattr(georeference, "extract_geofixes", lambda paths: (list(paths), []))
    monkeypatch.setattr(
        georeference,
        "project_fixes_to_utm",
        lambda fixes, *, gdal_bin, env: (crs, projected),
    )

    centered, observed, issues = colmap_engine._solve_global_frame(
        model,
        images,
        names,
        gdal_bin="/managed/bin",
        env={},
    )

    fitted = centered.global_transform.apply(source_points)
    assert fitted == pytest.approx(targets, abs=1e-5)
    assert observed == projected
    assert issues == []
    assert centered.crs.epsg == 32720
    assert max(abs(value) for value in centered.working_transform.apply(source_points).ravel()) < 100.0


def test_rasterizer_forwards_the_accepted_georeference_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense = tmp_path / "dense"
    dense.mkdir()
    fused = dense / "fused.ply"
    fused.write_bytes(b"ply")
    manifest = tmp_path / "QA" / "georeference.json"
    manifest.parent.mkdir()
    manifest.write_text('{"schema":"dronestrata.georeference/v1","ok":true}', encoding="utf-8")
    commands: list[list[str]] = []

    def fake_stream(command, stage, run_dir, *, progress_stage, stop_event=None):
        commands.append(command)
        if "model_converter" in command:
            destination = Path(command[command.index("--output_path") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "images.txt").write_text("# synthetic\n")
        yield {"status": stage, "running": True}

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_dense_crop_contract", lambda *_args: {
        "schema": "dronestrata.dense-crop/v1",
        "pdal_bounds": "([-10,10],[-10,10],[-20,0])",
    })

    list(colmap_engine._rasterize(
        fused,
        tmp_path / "stage" / "Orthomosaic.tif",
        tmp_path,
        0.1,
        georef_manifest=manifest,
        dsm_out=tmp_path / "stage" / "DSM.tif",
    ))

    orthorectify = next(command for command in commands if "orthorectify.py" in " ".join(command))
    index = orthorectify.index("--georef-manifest")
    assert orthorectify[index + 1] == str(manifest)


def test_run_colmap_establishes_global_frame_before_dense_and_never_late_stamps() -> None:
    source = inspect.getsource(colmap_engine.run_colmap)

    assert source.index("_global_georeference_preflight(") < source.index("_feature_extractor_command(")
    assert source.index("_validate_global_frame_candidates(") < source.index("yield from _dense(")
    assert "_solve_global_frame(" in inspect.getsource(
        colmap_engine._validate_global_frame_candidates
    )
    assert source.index("_transform_sparse_model(") < source.index("yield from _dense(")
    assert source.index("_validate_global_raster_footprint(") < source.index("_validate_and_publish(")
    assert "assign_utm_from_controls(" not in source
    assert "georef_manifest=georef_manifest" in source
    assert "extra_artifacts=extra_artifacts" in source


def test_failed_georeference_manifest_cannot_claim_a_crs(tmp_path: Path) -> None:
    output = tmp_path / "georeference.json"

    colmap_engine._write_failed_georeference(
        output,
        RuntimeError("GPS altitude is missing"),
        [{"code": "missing_altitude", "image": "A.JPG"}],
    )

    document = output.read_text(encoding="utf-8")
    assert '"ok": false' in document
    assert '"accepted": false' in document
    assert '"status": "failed"' in document
    assert "EPSG" not in document
