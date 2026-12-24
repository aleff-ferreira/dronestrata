# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise both component decisions, the publisher, and exact delivery identities."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, TiffImagePlugin
import pytest

from dronestrata import colmap_engine, delivery_accuracy as da, photo_map_engine, survey_points
from dronestrata.compliance_report import generate_compliance_report
from dronestrata.product_contract import fingerprint_dataset

ROOT = Path(__file__).resolve().parents[1]
E, N = 442000, 9112000


def geotiff(path, array, *, nodata=None):
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (0.5, 0.5, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, float(E), float(N + 30), 0.0)
    tags[34735] = (1, 1, 0, 1, 3072, 0, 1, 32720)
    if nodata is not None:
        tags[42113] = str(nodata)
    Image.fromarray(array).save(path, tiffinfo=tags)


def fixture(
    base,
    *,
    dx=0,
    dz=0,
    empty_datum=False,
    hole=False,
    cropped=False,
    clustered=False,
    polygon=False,
    strata=None,
    map_epoch="2026.0",
    mixed_support=False,
):
    run = base / "run"
    photos, debug = base / "photos", run / "ortho_debug"
    for p in (photos, debug, run / "QA", run / "model_txt", run / "staging"):
        p.mkdir(parents=True)
    centers = [(-2.0, -2.0), (32.0, -2.0), (-2.0, 32.0), (32.0, 32.0)]
    poses = []
    names = []
    for i, (x, y) in enumerate(centers, 1):
        name = f"camera {i}.jpg"
        names.append(name)
        Image.new("RGB", (800, 800), (40, 80, 60)).save(photos / name)
        poses.append(f"{i} 0 1 0 0 {-x} {y} 50 1 {name}\n\n")
    (run / "model_txt/images.txt").write_text("".join(poses))
    (run / "model_txt/cameras.txt").write_text("1 PINHOLE 800 800 420 420 400 400\n")
    geo = {
        "schema": "dronestrata.georeference/v1",
        "ok": True,
        "accepted": True,
        "epsg": 32720,
        "anchor": dict(x=E, y=N, z=125.0),
        "vertical_reference": {
            "frame": "camera_reported_unverified" if empty_datum else "wgs84_ellipsoidal_verified_rtk"
        },
    }
    (run / "QA/georeference.json").write_text(json.dumps(geo))
    rows, marks = [], []
    for i in range(25):
        x, y = 1 + (i % 5) * 7, 1 + (i // 5) * 7
        if clustered:
            x, y = 1 + 27 * (i % 2) + 0.1 * (i // 4), 1 + 27 * ((i // 2) % 2)
        name = f"K{i:02}"
        rows.append(
            dict(
                id=name,
                kind="target",
                role="check",
                easting=E + x,
                northing=N + y,
                height=125.0,
                accuracy=dict(horizontal_rmse_m=0.02, vertical_rmse_m=0.03, basis="fixture"),
                observations=[
                    dict(image=n, x=400 + 420 * (x - cx) / 50, y=400 - 420 * (y - cy) / 50, sigma_px=0.5)
                    for n, (cx, cy) in zip(names, centers)
                ],
            )
        )
        marks.append(dict(id=name, column=2 * (x + dx), row=2 * (30 - y)))
    doc = dict(
        schema=survey_points.SCHEMA,
        coordinate_system=dict(
            epsg=32720, units="metre", vertical=dict(kind="ellipsoidal", datum="WGS 84"), epoch="2026.0"
        ),
        survey=dict(method="generated fixture", surveyed_on="2026-01-01"),
        pixel_origin="corner",
        points=rows,
    )
    plan = dict(
        evidence_kind="fixture",
        aoi_bounds=[E, N, E + 30, N + 30],
        surface_check_ids=[r["id"] for r in rows],
        repeat_ids=["K00", "K12"],
        seam_ids=["edge"],
        seam_windows={"edge": [E + 5, N + 23, E + 8, N + 26]},
        epoch_basis="same generated frame",
        map_coordinate_epoch=map_epoch,
        independence_basis="held out of fit",
    )
    if polygon:
        plan["aoi_polygon"] = {
            "type": "Polygon",
            "coordinates": [
                [[E, N], [E + 30, N], [E + 30, N + 30], [E, N + 30], [E, N]],
                [[E + 9, N + 16], [E + 14, N + 16], [E + 14, N + 21], [E + 9, N + 21], [E + 9, N + 16]],
            ],
        }
    if strata:
        plan["strata"] = strata
    admission = da.admit(da.encoded(doc), plan)
    assert (
        photo_map_engine.config_from_payload(
            {"engine": "colmap", "accuracy_plan_id": admission["plan_id"]}
        ).accuracy_plan_id
        == admission["plan_id"]
    )
    da.prepare_run(run, admission["plan_id"], photos, "colmap", "exif")
    width = 48 if cropped else 60
    grid = np.ones((60, width), np.uint8)
    rgba = np.tile(np.array([20, 40, 60, 255], np.uint8), (60, width, 1))
    if hole:
        rgba[20:26, 20:26, 3] = 0
    ortho, dsm = run / "staging/o.tif", run / "staging/d.tif"
    geotiff(ortho, rgba)
    geotiff(dsm, np.full((60, width), 125.0 + dz, np.float32), nodata=-9999)
    origins = grid.copy()
    winners = grid.astype(np.int16)
    if mixed_support:
        origins[:6, :6] = 3
        winners[-6:, -6:] = 2
    geotiff(debug / "dsm_support_origin.tif", origins)
    geotiff(debug / "overlap_count.tif", grid * 2)
    geotiff(debug / "winner_id.tif", winners, nodata=-1)
    # Two UInt16 bands, preserving valid source coordinate zero and NoData 65535.
    import subprocess

    recipe = """from osgeo import gdal
import sys
src=gdal.Open(sys.argv[1])
ds=gdal.GetDriverByName('GTiff').Create(sys.argv[2],src.RasterXSize,src.RasterYSize,2,gdal.GDT_UInt16)
ds.SetGeoTransform(src.GetGeoTransform())
ds.SetProjection(src.GetProjection())
for i in (1,2):
 b=ds.GetRasterBand(i);b.Fill(10);b.SetNoDataValue(65535)
ds.Close()
"""
    subprocess.run(
        [
            str(ROOT / ".dronestrata_tools/env_colmap/bin/python"),
            "-c",
            recipe,
            str(dsm),
            str(debug / "winner_source_pixel.tif"),
        ],
        check=True,
    )
    (debug / "stats.json").write_text(
        json.dumps(
            dict(
                coverage_within_footprint_union=0.99,
                coverage_of_canvas=0.95,
                largest_fragment_fraction=1.0,
                images_contributing=4,
                sharpness_laplacian_var=500.0,
                color_mean_rgb=[80.0, 90.0, 70.0],
                color_std_rgb=[25.0, 27.0, 23.0],
                seam_visibility_ratio=1.0,
                local_displacement_p90_m=0.2,
                overlap_color_diff_mean=8.0,
                winner_observation_provenance={
                    "winner_id_mapping": [{"winner_id": 1, "name": names[0]}],
                    "published_source_observation_agreement": {
                        "status": "passed",
                        "per_image": [
                            {
                                "winner_id": 1,
                                "name": names[0],
                                "sampled_pixel_count": 4,
                                "pixel_mismatch_count_above_one_level": 0,
                            }
                        ],
                    },
                },
            )
        )
    )
    Image.fromarray(rgba).save(debug / "ortho_preview.png")
    stat = json.loads((debug / "stats.json").read_bytes())
    stat["preview"] = dict(
        schema="dronestrata.raster-preview/v1",
        pixel_encoding="row-major-rgba8",
        downsample_factor=1,
        dimensions_px=[width, 60],
        rgba_pixel_sha256=hashlib.sha256(rgba.tobytes()).hexdigest(),
    )
    stat["metric_definition_version"] = "fixture/v1"
    (debug / "stats.json").write_text(json.dumps(stat))
    geotiff(debug / "confidence.tif", grid)
    companions = {}
    colmap_engine._stage_publication_debug_artifacts(run, run / "staging", companions)
    dataset = fingerprint_dataset(list(photos.glob("*.jpg")), root=photos)
    contract, _, _ = colmap_engine._validate_and_publish(
        ortho,
        dsm,
        run,
        engine="colmap",
        dataset=dataset,
        require_utm=True,
        qa_overrides=None,
        qa={},
        extra_artifacts=companions,
    )
    bound = dict(
        schema="dronestrata.ortho-pixel-marks/v1",
        pixel_origin="gdal-corner",
        raster_sha256=contract["artifacts"]["ortho"]["content_sha256"],
        survey_sha256=admission["survey_sha256"],
        blind_to_survey=True,
        observer="fixture A",
        repeat_blind=True,
        repeat_observer="fixture B",
        marks=marks,
        repeat_marks=[marks[0], marks[12]],
        seams=[dict(id="edge", left=dict(column=12.0, row=10.0), right=dict(column=13.0, row=10.0))],
    )
    return run, contract, bound


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch):
    managed = ROOT / ".dronestrata_tools/env_colmap"
    if not (managed / "bin/python").is_file():
        pytest.skip("Requires managed GDAL")
    monkeypatch.setattr(da, "OP_LOG_DIR", tmp_path / "private")
    monkeypatch.setenv("PATH", str(managed / "bin") + os.pathsep + os.environ["PATH"])
    for var, loc in (("GDAL_DATA", "gdal"), ("PROJ_DATA", "proj")):
        monkeypatch.setenv(var, str(managed / "share" / loc))


def test_publication_review_resume_and_tamper(tmp_path):
    run, contract, marks = fixture(tmp_path)
    initial = da.read_current(run, contract)
    assert initial["state"] == "insufficient_evidence"
    assert initial["camera"]["state"] == "validated"
    assert initial["coverage"]["state"] == "measured_pass"
    assert initial["dsm"]["eligible"]["count"] == 25
    assert initial["ortho"]["all_measured"] == {"count": 0}
    scored = da.review(run, contract, da.encoded(marks))
    assert scored["state"] == "measured_pass"
    assert scored["ortho"]["eligible"]["rmse_m"] == 0
    assert scored["previous_report_sha256"] == da.digest(da.encoded(initial))
    assert "Delivered-map accuracy" in generate_compliance_report(run).read_text()
    assert scored == da.review(run, contract, da.encoded(marks))
    reordered = dict(marks, marks=list(reversed(marks["marks"])))
    assert scored == da.review(run, contract, json.dumps(reordered, indent=4).encode())
    with pytest.raises(ValueError, match="cannot be edited"):
        da.review(run, contract, da.encoded(dict(marks, marks=marks["marks"][:-1])))
    resumed = tmp_path / "resume"
    da.prepare_run(resumed, None, tmp_path / "photos", "colmap", "exif", parent=run)
    assert (resumed / ".accuracy/survey.json").read_bytes() == (run / ".accuracy/survey.json").read_bytes()
    with pytest.raises(ValueError, match="different frozen"):
        da.prepare_run(tmp_path / "other", "0" * 64, tmp_path / "photos", "colmap", "exif", parent=run)
    with Path(contract["artifacts"]["ortho"]["path"]).open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="bytes changed"):
        da.review(run, contract, da.encoded(marks))


@pytest.mark.parametrize(
    ("kwargs", "component", "state"),
    [
        ({"dx": 0.5}, "ortho", "failed"),
        ({"dz": 0.4}, "dsm", "failed"),
        ({"empty_datum": True}, "dsm", "insufficient_evidence"),
        ({"map_epoch": "2010.0"}, "ortho", "insufficient_evidence"),
        ({"clustered": True}, "ortho", "insufficient_evidence"),
        ({"cropped": True}, "coverage", "failed"),
        ({"hole": True}, "coverage", "failed"),
    ],
)
def test_delivered_failure_modes(tmp_path, kwargs, component, state):
    run, contract, marks = fixture(tmp_path, **kwargs)
    report = da.review(run, contract, da.encoded(marks))
    assert report[component]["state"] == state
    if "dx" in kwargs:
        assert report["ortho"]["all_measured"]["mean_easting_m"] == 0.5
    if "dz" in kwargs:
        assert report["dsm"]["all_measured"]["mean_m"] == pytest.approx(0.4, abs=0.00001)
    if "empty_datum" in kwargs:
        assert report["dsm"]["all_measured"]["count"] == 0
    if "map_epoch" in kwargs:
        assert report["ortho"]["all_measured"]["count"] == 0
        assert "epoch_mismatch" in {r["code"] for r in report["ortho"]["reasons"]}
    if "clustered" in kwargs:
        assert report["ortho"]["occupied_ninths"] == 4
    if "cropped" in kwargs:
        assert report["coverage"]["alpha_fraction"] == 0.8
    if "hole" in kwargs:
        assert report["coverage"]["largest_internal_unsupported_m2"] == 9


def test_requested_polygon_excludes_hole_in_the_parcel(tmp_path):
    run, contract, _ = fixture(tmp_path, hole=True, polygon=True)
    result = da.read_current(run, contract)["coverage"]
    assert result["requested_cells"] == 3500
    assert result["direct_fraction"] == 1
    assert result["largest_internal_unsupported_m2"] == 0
    assert result["state"] == "measured_pass"


def test_admission_rejects_crossed_polygon(tmp_path):
    run, contract, _ = fixture(tmp_path)
    coords = [[E, N], [E + 30, N + 30], [E + 30, N], [E, N + 30], [E, N]]
    with pytest.raises(ValueError, match="invalid polygon topology"):
        da.admit(
            (run / ".accuracy/survey.json").read_bytes(),
            {"aoi_polygon": {"type": "Polygon", "coordinates": [coords]}},
        )


def test_late_blind_marks_cannot_promote_a_scored_subset(tmp_path):
    run, contract, marks = fixture(tmp_path)
    incomplete = dict(marks, marks=marks["marks"][:-1])
    assert da.review(run, contract, da.encoded(incomplete))["state"] == "insufficient_evidence"
    supplemented = da.review(run, contract, da.encoded(marks))
    assert supplemented["supplemental_after_scoring"] and supplemented["state"] == "insufficient_evidence"
    with pytest.raises(ValueError, match="observer"):
        da.review(run, contract, da.encoded(dict(marks, observer="changed")))


def test_blind_repeat_and_locked_seam_window(tmp_path):
    run, contract, marks = fixture(tmp_path)
    initial = da.read_current(run, contract)
    receipt = da.receipt(run, contract, initial)
    assert set(receipt["seam_windows"]) == {"edge"}
    with pytest.raises(ValueError, match="observer"):
        da.review(run, contract, da.encoded(dict(marks, observer=["Alice"])))
    marks["repeat_observer"] = " FIXTURE a "
    marks["seams"][0].update(left={"column": 36, "row": 30}, right={"column": 37, "row": 30})
    scored = da.review(run, contract, da.encoded(marks))
    assert scored["state"] == scored["seams"]["state"] == "insufficient_evidence"
    assert scored["seams"]["observations"][0]["reason"] == "outside frozen seam window"
    assert scored["ortho"]["repeatability"]["independent_repeat"] is False


def test_coverage_counts_on_each_frozen_stratum(tmp_path):
    run, contract, _ = fixture(
        tmp_path, cropped=True, strata={"west": [E, N, E + 15, N + 30], "east": [E + 15, N, E + 30, N + 30]}
    )
    coverage = da.read_current(run, contract)["coverage"]
    assert coverage["strata"]["west"]["state"] == "measured_pass"
    assert coverage["strata"]["east"]["state"] == "failed"
    assert coverage["strata"]["east"]["direct_fraction"] == 0.6


def test_opaque_fill_and_unverified_sources_are_accounted_separately(tmp_path):
    run, contract, _ = fixture(tmp_path, mixed_support=True)
    coverage = da.read_current(run, contract)["coverage"]
    assert coverage["alpha_fraction"] == 1
    assert coverage["direct_fraction"] == 0.98
    assert coverage["identified_fill_fraction"] == 0.01
    assert coverage["unknown_opaque_fraction"] == 0.01
