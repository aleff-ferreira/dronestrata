# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import inspect
import os
import subprocess
from pathlib import Path

import pytest
import numpy as np
from PIL import Image, TiffImagePlugin

from dronestrata import orthorectify
from dronestrata.product_contract import build_product_contract, validate_raster


GDAL_PYTHON = Path(".dronestrata_tools/env_colmap/bin/python").resolve()
GDALINFO = Path(".dronestrata_tools/env_colmap/bin/gdalinfo").resolve()


def _managed_gdal_env() -> dict[str, str]:
    managed_root = GDAL_PYTHON.parent.parent
    command_env = dict(os.environ)
    command_env["PROJ_DATA"] = str(managed_root / "share" / "proj")
    command_env["PROJ_LIB"] = str(managed_root / "share" / "proj")
    command_env["GDAL_DATA"] = str(managed_root / "share" / "gdal")
    return command_env


def _manifest(path: Path, *, status: str = "accepted", ok: bool = True) -> Path:
    path.write_text(json.dumps({
        "schema": "dronestrata.georeference/v1",
        "status": status,
        "ok": ok,
        "epsg": 32720,
        "wkt": 'PROJCRS["WGS 84 / UTM zone 20S"]',
        "anchor": {"x": 500_000.0, "y": 9_000_000.0, "z": 123.5},
        "projected_gps_footprint": [499_998.0, 8_999_998.0, 500_002.0, 9_000_002.0],
        "expected_horizontal_accuracy_m": 5.0,
    }))
    return path


def _pillow_geotiff(
    path: Path,
    *,
    rgba: bool,
    origin: tuple[float, float] = (500_000.0, 9_000_000.0),
    nodata: str | None = None,
) -> None:
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (1.0, 1.0, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, origin[0], origin[1], 0.0)
    tags[34735] = (1, 1, 0, 1, 3072, 0, 1, 32720)
    if nodata is not None:
        tags[42113] = nodata
    if rgba:
        image = Image.new("RGBA", (12, 8), (20, 40, 60, 255))
        image.putpixel((0, 0), (0, 0, 0, 255))
        image.putpixel((11, 7), (0, 0, 0, 0))
    else:
        image = Image.new("F", (12, 8), 125.0)
    image.save(path, tiffinfo=tags)


def _qa_metrics() -> dict[str, object]:
    return {
        "coverage_within_footprint_union": 0.99,
        "coverage_of_canvas": 0.95,
        "largest_fragment_fraction": 1.0,
        "images_contributing": 12,
        "sharpness_laplacian_var": 500.0,
        "color_mean_rgb": [80.0, 90.0, 70.0],
        "color_std_rgb": [25.0, 27.0, 23.0],
        "seam_visibility_ratio": 1.1,
        "local_displacement_p90_m": 0.2,
        "overlap_color_diff_mean": 8.0,
    }


def test_atomic_json_normalizes_numpy_scalars(tmp_path: Path) -> None:
    report = tmp_path / "report.json"

    orthorectify._write_json_atomic(
        report,
        {"severe": np.bool_(True), "count": np.int64(7), "score": np.float32(1.25)},
    )

    assert json.loads(report.read_text(encoding="utf-8")) == {
        "severe": True,
        "count": 7,
        "score": 1.25,
    }


def test_two_view_displacement_stats_serialize_numpy_boolean(tmp_path: Path) -> None:
    """Regression: FFT peak comparisons yield nested ``numpy.bool_`` values."""
    rng = np.random.default_rng(17)
    winner = rng.normal(size=(64, 64)).astype(np.float32)
    runner_up = np.roll(winner, shift=27, axis=1)

    fa = np.fft.fft2(winner - winner.mean())
    fb = np.fft.fft2(runner_up - runner_up.mean())
    correlation = np.abs(np.fft.ifft2(fa * np.conj(fb)))
    peak_y, peak_x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    dy = peak_y if peak_y <= 32 else peak_y - 64
    dx = peak_x if peak_x <= 32 else peak_x - 64
    severe = abs(dy) > 24 or abs(dx) > 24
    assert isinstance(severe, np.bool_)

    stats = {
        "overlap_color_diff_mean": np.float32(18.5),
        "local_displacement_severe_samples": np.int64(1),
        "displacement_vectors": [{
            "x_px": np.int64(48),
            "y_px": np.int64(32),
            "dx_px": dx,
            "dy_px": dy,
            "mag_m": np.float64(np.hypot(dx, dy) * 0.08),
            "winner": np.int32(2),
            "confidence": np.float32(12.0),
            "severe": severe,
        }],
    }
    report = tmp_path / "two-view-stats.json"

    orthorectify._write_json_atomic(report, stats)

    decoded = json.loads(report.read_text(encoding="utf-8"))
    assert decoded["local_displacement_severe_samples"] == 1
    assert decoded["displacement_vectors"][0]["severe"] is True
    assert decoded["displacement_vectors"][0]["dx_px"] == -27


def test_automatic_dsm_fill_is_bounded_to_4m_even_when_support_stays_low() -> None:
    surface = np.full((21, 21), np.nan, dtype=np.float32)
    surface[10, 10] = 42.0
    missing = ~np.isfinite(surface)

    filled, selected_m = orthorectify.adaptive_fill_holes(
        surface,
        missing,
        cell_size_m=1.0,
        requested_distance_m=0.0,
    )

    assert selected_m == 4.0
    assert np.isfinite(filled).mean() < 0.40
    assert not np.isfinite(filled[0, 0])


def test_explicit_dsm_fill_distance_disables_automatic_expansion() -> None:
    surface = np.full((21, 21), np.nan, dtype=np.float32)
    surface[10, 10] = 42.0

    filled, selected_m = orthorectify.adaptive_fill_holes(
        surface,
        ~np.isfinite(surface),
        cell_size_m=1.0,
        requested_distance_m=2.0,
    )

    assert selected_m == 2.0
    assert np.isfinite(filled).sum() == 13


def test_registered_camera_footprints_are_rasterized_at_dsm_resolution() -> None:
    camera = {
        "w": 100,
        "h": 100,
        "fx": 100.0,
        "fy": 100.0,
        "cx": 50.0,
        "cy": 50.0,
        "k1": 0.0,
        "k2": 0.0,
    }
    image = {
        "camera_id": 1,
        "R": np.diag([1.0, -1.0, -1.0]),
        "center": np.array([5.0, 5.0, 10.0]),
    }

    mask, usable = orthorectify._registered_camera_footprint_union_mask(
        [image],
        {1: camera},
        z_plane=0.0,
        geotransform=(0.0, 1.0, 0.0, 10.0, 0.0, -1.0),
        shape=(10, 10),
    )

    assert usable == 1
    assert mask.shape == (10, 10)
    assert mask.all()


def test_offset_clipped_camera_union_uses_dsm_cell_centers() -> None:
    camera = {
        "w": 2,
        "h": 2,
        "fx": 1.0,
        "fy": 1.0,
        "cx": 1.0,
        "cy": 1.0,
        "k1": 0.0,
        "k2": 0.0,
    }
    rotation = np.diag([1.0, -1.0, -1.0])
    images = [
        {"name": "left.jpg", "camera_id": 1, "R": rotation, "center": np.array([101.0, 202.0, 0.75])},
        {"name": "middle.jpg", "camera_id": 1, "R": rotation, "center": np.array([102.0, 202.0, 0.75])},
        {"name": "right.jpg", "camera_id": 1, "R": rotation, "center": np.array([104.75, 201.0, 0.75])},
    ]
    diagnostics: dict[str, object] = {}

    mask, usable = orthorectify._registered_camera_footprint_union_mask(
        images,
        {1: camera},
        z_plane=0.0,
        geotransform=(100.0, 1.0, 0.0, 204.0, 0.0, -1.0),
        shape=(4, 5),
        diagnostics=diagnostics,
    )

    expected = np.zeros((4, 5), dtype=bool)
    expected[1:3, 0:3] = True
    expected[2:4, 4] = True
    assert usable == 3
    assert np.array_equal(mask, expected)
    assert diagnostics["all_registered_camera_footprints_usable"] is True
    assert diagnostics["clipped_camera_footprint_count"] == 2

    domain_cells = np.argwhere(mask)
    raw = np.zeros(mask.shape, dtype=bool)
    bounded = np.zeros(mask.shape, dtype=bool)
    raw[tuple(domain_cells[:5].T)] = True
    bounded[tuple(domain_cells[:7].T)] = True
    raw[0, 3] = True
    bounded[0, 3:5] = True
    metrics = orthorectify._dsm_support_metrics(
        raw,
        bounded,
        mask,
        geotransform=(100.0, 1.0, 0.0, 204.0, 0.0, -1.0),
    )
    assert metrics["raw_support_fraction"] == pytest.approx(5 / 8)
    assert metrics["bounded_support_fraction"] == pytest.approx(7 / 8)
    assert metrics["raw_support_fraction_full_extent"] == pytest.approx(6 / 20)
    assert metrics["bounded_support_fraction_full_extent"] == pytest.approx(9 / 20)


def test_support_diagnostics_localize_the_largest_unsupported_area() -> None:
    domain = np.ones((6, 8), dtype=bool)
    bounded = domain.copy()
    bounded[2:4, 3:6] = False

    metrics = orthorectify._dsm_support_metrics(
        domain,
        bounded,
        domain,
        geotransform=(100.0, 1.0, 0.0, 210.0, 0.0, -1.0),
    )

    assert metrics["unsupported_within_footprint_cell_count"] == 6
    assert metrics["unsupported_within_footprint_fraction"] == pytest.approx(6 / 48)
    assert metrics["unsupported_bbox_pixel"] == [3, 2, 6, 4]
    assert metrics["unsupported_bbox_local_map_xy"] == [103.0, 206.0, 106.0, 208.0]
    assert metrics["largest_unsupported_component_fraction_of_unsupported_cells_downsampled"] == 1.0
    assert metrics["unsupported_component_downsample_factor"] == 1


def test_incomplete_registered_camera_footprints_are_identified_for_strict_rejection() -> None:
    camera = {
        "w": 2, "h": 2, "fx": 1.0, "fy": 1.0, "cx": 1.0, "cy": 1.0, "k1": 0.0, "k2": 0.0,
    }
    images = [
        {
            "name": "valid.jpg",
            "camera_id": 1,
            "R": np.diag([1.0, -1.0, -1.0]),
            "center": np.array([102.0, 202.0, 1.0]),
        },
        {
            "name": "bad.jpg",
            "camera_id": 1,
            "R": np.eye(3),
            "center": np.array([102.0, 202.0, 1.0]),
        },
    ]
    diagnostics: dict[str, object] = {}

    _, usable = orthorectify._registered_camera_footprint_union_mask(
        images,
        {1: camera},
        z_plane=0.0,
        geotransform=(100.0, 1.0, 0.0, 204.0, 0.0, -1.0),
        shape=(4, 5),
        diagnostics=diagnostics,
    )

    assert usable == 1
    assert diagnostics["all_registered_camera_footprints_usable"] is False
    assert diagnostics["unusable_camera_footprints"] == [
        {"name": "bad.jpg", "reason": "degenerate_or_behind_surface_plane"},
    ]
    assert "usable_support_footprints != len(images)" in inspect.getsource(orthorectify._main)


def test_raw_dsm_support_combines_mask_only_and_scalar_nodata() -> None:
    values = np.array([[10.0, 20.0, 30.0], [40.0, -9999.0, 60.0]], dtype=np.float32)
    validity = np.array([[255, 0, 255], [0, 255, 255]], dtype=np.uint8)

    mask_only = orthorectify._raw_dsm_nodata_mask(
        values,
        nodata_value=None,
        validity_mask=validity,
    )
    combined = orthorectify._raw_dsm_nodata_mask(
        values,
        nodata_value=-9999.0,
        validity_mask=validity,
    )

    assert np.array_equal(~mask_only, np.array([[True, False, True], [False, True, True]]))
    assert np.array_equal(~combined, np.array([[True, False, True], [False, False, True]]))


def test_gdal_mask_only_nodata_round_trips_into_raw_support(tmp_path: Path) -> None:
    raster = tmp_path / "mask-only.tif"
    script = r'''
from osgeo import gdal
import json
import numpy as np
import sys
from dronestrata import orthorectify

path = sys.argv[1]
dataset = gdal.GetDriverByName("GTiff").Create(path, 3, 2, 1, gdal.GDT_Float32)
band = dataset.GetRasterBand(1)
band.WriteArray(np.array([[10, 20, 30], [40, 50, 60]], dtype=np.float32))
band.CreateMaskBand(gdal.GMF_PER_DATASET)
band.GetMaskBand().WriteArray(np.array([[255, 0, 255], [0, 255, 255]], dtype=np.uint8))
dataset.FlushCache()
dataset = None

dataset = gdal.Open(path)
band = dataset.GetRasterBand(1)
values = band.ReadAsArray()
flags = int(band.GetMaskFlags())
validity = band.GetMaskBand().ReadAsArray()
missing = orthorectify._raw_dsm_nodata_mask(
    values,
    nodata_value=band.GetNoDataValue(),
    validity_mask=validity,
)
print(json.dumps({"flags": flags, "nodata": band.GetNoDataValue(), "support_count": int((~missing).sum())}))
'''

    completed = subprocess.run(
        [str(GDAL_PYTHON), "-c", script, str(raster)],
        check=True,
        capture_output=True,
        text=True,
        env=_managed_gdal_env(),
    )
    result = json.loads(completed.stdout)
    assert result["nodata"] is None
    assert result["flags"] & 2  # GDAL GMF_PER_DATASET
    assert result["support_count"] == 4


def test_automatic_coverage_preflight_offers_bounded_6m_without_selecting_it() -> None:
    surface = np.full((31, 31), np.nan, dtype=np.float32)
    surface[8:22, 8:22] = 42.0
    missing = ~np.isfinite(surface)
    current, current_distance = orthorectify.adaptive_fill_holes(
        surface,
        missing,
        cell_size_m=0.5,
        requested_distance_m=0.0,
    )

    selected, selected_distance, evidence = orthorectify._evaluate_bounded_fill_for_coverage(
        surface,
        missing,
        current,
        np.ones(surface.shape, dtype=bool),
        cell_size_m=0.5,
        initial_fill_distance_m=current_distance,
        automatic_fill=True,
        required_coverage_fraction=0.85,
    )

    assert evidence["initial_max_achievable_coverage_fraction"] < 0.85
    assert evidence["recovery_max_achievable_coverage_fraction"] > 0.85
    assert evidence["recovery_technically_eligible"] is True
    assert evidence["decision"] == "automatic_6m_eligible_explicit_confirmation_required"
    assert evidence["recommended_explicit_fill_distance_m"] == 6.0
    assert evidence["render_warranted"] is False
    assert selected_distance == 4.0
    assert np.array_equal(np.isfinite(selected), np.isfinite(current))

    explicit, explicit_distance, explicit_evidence = orthorectify._evaluate_bounded_fill_for_coverage(
        surface,
        missing,
        current,
        np.ones(surface.shape, dtype=bool),
        cell_size_m=0.5,
        initial_fill_distance_m=4.0,
        automatic_fill=False,
        required_coverage_fraction=0.85,
    )
    assert explicit_distance == 4.0
    assert np.array_equal(np.isfinite(explicit), np.isfinite(current))
    assert explicit_evidence["decision"] == "explicit_value_preserved_6m_eligible"
    assert explicit_evidence["recommended_explicit_fill_distance_m"] == 6.0
    assert explicit_evidence["render_warranted"] is False


def test_coverage_preflight_preserves_explicit_fill_and_caps_automatic_recovery_at_6m() -> None:
    surface = np.full((61, 61), np.nan, dtype=np.float32)
    surface[29:32, 29:32] = 7.0
    missing = ~np.isfinite(surface)
    explicit, _ = orthorectify.adaptive_fill_holes(
        surface,
        missing,
        cell_size_m=0.5,
        requested_distance_m=7.0,
    )
    selected, selected_distance, explicit_evidence = orthorectify._evaluate_bounded_fill_for_coverage(
        surface,
        missing,
        explicit,
        np.ones(surface.shape, dtype=bool),
        cell_size_m=0.5,
        initial_fill_distance_m=7.0,
        automatic_fill=False,
        required_coverage_fraction=0.85,
    )
    assert selected_distance == 7.0
    assert np.array_equal(np.isfinite(selected), np.isfinite(explicit))
    assert explicit_evidence["decision"] == "explicit_value_preserved_below_requirement"
    assert explicit_evidence["recovery_fill_distance_m"] is None

    coverage_surface = np.full((51, 51), np.nan, dtype=np.float32)
    coverage_surface[13:38, 13:38] = 7.0
    coverage_missing = ~np.isfinite(coverage_surface)
    automatic, automatic_distance = orthorectify.adaptive_fill_holes(
        coverage_surface,
        coverage_missing,
        cell_size_m=0.5,
        requested_distance_m=0.0,
    )
    _, _, automatic_evidence = orthorectify._evaluate_bounded_fill_for_coverage(
        coverage_surface,
        coverage_missing,
        automatic,
        np.ones(coverage_surface.shape, dtype=bool),
        cell_size_m=0.5,
        initial_fill_distance_m=automatic_distance,
        automatic_fill=True,
        required_coverage_fraction=0.85,
    )
    assert automatic_evidence["decision"] == "automatic_6m_recovery_insufficient"
    assert automatic_evidence["recovery_fill_distance_m"] == 6.0
    assert automatic_evidence["maximum_automatic_fill_distance_m"] == 6.0
    assert automatic_evidence["initial_max_achievable_coverage_fraction"] > 0.60
    assert automatic_evidence["recovery_max_achievable_coverage_fraction"] < 0.85
    assert automatic_evidence["render_warranted"] is False


@pytest.mark.parametrize("explicit_fill", [None, 4.0])
def test_coverage_preflight_stops_before_render_with_explicit_6m_action(
    tmp_path: Path,
    explicit_fill: float | None,
) -> None:
    model = tmp_path / "model"
    images = tmp_path / "images"
    debug = tmp_path / "debug"
    model.mkdir()
    images.mkdir()
    (model / "cameras.txt").write_text("1 PINHOLE 100 100 50 50 50 50\n")
    (model / "images.txt").write_text(
        "1 0 1 0 0 -7.75 7.75 49.75 1 A.png\n\n"
    )
    raw_dsm = tmp_path / "raw-dsm.tif"
    create_dsm = r'''
from osgeo import gdal
import numpy as np
import sys

dataset = gdal.GetDriverByName("GTiff").Create(sys.argv[1], 31, 31, 1, gdal.GDT_Float32)
dataset.SetGeoTransform((0.0, 0.5, 0.0, 15.5, 0.0, -0.5))
values = np.full((31, 31), -9999.0, dtype=np.float32)
values[8:22, 8:22] = 42.0
band = dataset.GetRasterBand(1)
band.WriteArray(values)
band.SetNoDataValue(-9999.0)
dataset.FlushCache()
'''
    subprocess.run(
        [str(GDAL_PYTHON), "-c", create_dsm, str(raw_dsm)],
        check=True,
        env=_managed_gdal_env(),
    )
    ortho = tmp_path / "Orthomosaic.tif"
    dsm = tmp_path / "DSM.tif"

    command = [
        str(GDAL_PYTHON),
        str(Path(orthorectify.__file__).resolve()),
        "--model-dir", str(model),
        "--images-dir", str(images),
        "--dsm", str(raw_dsm),
        "--out-ortho", str(ortho),
        "--out-dsm", str(dsm),
        "--resolution", "0.5",
        "--debug-dir", str(debug),
        "--dsm-smooth-level", "0",
    ]
    if explicit_fill is not None:
        command.extend(["--dsm-fill-distance-m", f"{explicit_fill:g}"])
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=_managed_gdal_env(),
        timeout=60,
    )

    assert completed.returncode == 3, completed.stdout + completed.stderr
    assert not ortho.exists()
    assert not dsm.exists()
    stage = json.loads((debug / "stage_result.json").read_text())
    stats = json.loads((debug / "stats.json").read_text())
    assert stage["status"] == "action_required"
    assert stage["code"] == "ortho.coverage_recovery_available"
    action = next(item for item in stage["actions"] if item["code"] == "retry_with_dsm_fill_distance")
    assert action["dsm_fill_distance_m"] == 6.0
    assert action["resume_mode"] == "resume_post_dense"
    preflight = stats["dsm_coverage_preflight"]
    assert preflight["initial_max_achievable_coverage_fraction"] < 0.85
    assert preflight["recovery_max_achievable_coverage_fraction"] > 0.85
    assert preflight["recommended_explicit_fill_distance_m"] == 6.0
    assert stats["dsm_fill_distance_m"] == 4.0
    assert stats["dsm_fill_distance_mode"] == ("explicit" if explicit_fill is not None else "automatic")
    for diagnostic in (
        "dsm_expected_footprint.tif",
        "dsm_raw_support.tif",
        "dsm_bounded_support.tif",
        "dsm_support_origin.tif",
    ):
        assert (debug / diagnostic).is_file()
    assert (debug / "dsm_bounded_support_automatic_max.tif").is_file() is (
        explicit_fill is None
    )
    assert preflight["decision"] == (
        "explicit_value_preserved_6m_eligible"
        if explicit_fill is not None else "automatic_6m_eligible_explicit_confirmation_required"
    )


def test_198_photo_case_accepts_support_over_camera_footprint_domain() -> None:
    """Regression fixture from the 198-photo forest run (197 registered)."""
    shape = (1821, 1827)
    full_extent_cells = shape[0] * shape[1]
    footprint_cells = 2_382_926
    raw_inside = 615_475
    raw_outside = 8_931
    bounded_inside = 1_931_570
    bounded_outside = 93_066

    footprint = np.zeros(full_extent_cells, dtype=bool)
    footprint[:footprint_cells] = True
    raw = np.zeros(full_extent_cells, dtype=bool)
    raw[:raw_inside] = True
    raw[footprint_cells:footprint_cells + raw_outside] = True
    bounded = np.zeros(full_extent_cells, dtype=bool)
    bounded[:bounded_inside] = True
    bounded[footprint_cells:footprint_cells + bounded_outside] = True

    metrics = orthorectify._dsm_support_metrics(
        raw.reshape(shape),
        bounded.reshape(shape),
        footprint.reshape(shape),
    )

    assert metrics["support_denominator"] == "registered_camera_footprint_union_cells"
    assert metrics["support_mask"] == "registered_camera_footprint_union_at_dsm_resolution"
    assert metrics["full_extent_cell_count"] == 3_326_967
    assert metrics["footprint_union_cell_count"] == footprint_cells
    assert metrics["raw_supported_cell_count_full_extent"] == 624_406
    assert metrics["raw_supported_cell_count_within_footprint_union"] == raw_inside
    assert metrics["raw_support_fraction_full_extent"] == pytest.approx(0.1876802505)
    assert metrics["raw_support_fraction"] == pytest.approx(0.2582854021)
    assert metrics["raw_support_fraction_full_extent"] < 0.20
    assert metrics["raw_support_fraction"] > 0.20
    assert metrics["bounded_support_fraction"] > 0.60


def test_recommended_tiled_resolution_is_verified_against_the_estimator() -> None:
    budget = 900 * 1024**2
    resolution = orthorectify.recommend_tiled_resolution_m(
        0.04,
        40_000,
        30_000,
        2_000_000,
        12_000_000,
        64,
        budget,
    )

    assert resolution is not None and resolution > 0.04
    width = int(np.ceil(40_000 * 0.04 / resolution))
    height = int(np.ceil(30_000 * 0.04 / resolution))
    estimate = orthorectify.estimate_tiled_working_set_bytes(
        width,
        height,
        2_000_000,
        max_source_pixels=12_000_000,
        tile_rows=64,
    )
    assert estimate <= budget * 0.92


def test_canopy_appearance_disagreement_is_not_a_standalone_rejection_gate() -> None:
    source = inspect.getsource(orthorectify._main)

    assert 'fail("overlap_radiometry"' not in source
    assert "Seam visibility and phase-correlation displacement" in source


def test_georef_manifest_offsets_only_publication_coordinates(tmp_path: Path) -> None:
    manifest = orthorectify._load_georef_manifest(_manifest(tmp_path / "georef.json"))

    assert manifest is not None
    assert orthorectify._global_geotransform((10.0, 0.2, 0.0, 30.0, 0.0, -0.2), manifest) == (
        500_010.0,
        0.2,
        0.0,
        9_000_030.0,
        0.0,
        -0.2,
    )
    assert orthorectify._global_footprint_quad([[1.0, 2.0], [3.0, 4.0]], manifest) == [
        [500_001.0, 9_000_002.0],
        [500_003.0, 9_000_004.0],
    ]
    # The helper has no image-array argument: publication cannot alter RGB samples.
    assert manifest["anchor"]["z"] == 123.5


def test_unaccepted_or_incomplete_georef_manifest_fails_closed(tmp_path: Path) -> None:
    rejected = _manifest(tmp_path / "rejected.json", status="rejected", ok=False)
    with pytest.raises(ValueError, match="has not passed"):
        orthorectify._load_georef_manifest(rejected)

    missing_anchor = tmp_path / "missing-anchor.json"
    missing_anchor.write_text(json.dumps({
        "schema": "dronestrata.georeference/v1",
        "status": "accepted",
        "ok": True,
        "epsg": 32720,
        "wkt": "valid placeholder",
    }))
    with pytest.raises(ValueError, match="anchor"):
        orthorectify._load_georef_manifest(missing_anchor)


def test_published_extent_must_overlap_expected_gps_footprint(tmp_path: Path) -> None:
    manifest = orthorectify._load_georef_manifest(_manifest(tmp_path / "georef.json"))

    assert orthorectify._validate_published_footprint(
        [499_990.0, 8_999_990.0, 500_010.0, 9_000_010.0], manifest,
    )["status"] == "passed"
    failed = orthorectify._validate_published_footprint(
        [600_000.0, 9_100_000.0, 600_010.0, 9_100_010.0], manifest,
    )
    assert failed["status"] == "failed"
    assert failed["overlaps_expected_gps_footprint"] is False


def test_disk_backed_renderer_is_bounded_without_changing_resolution(tmp_path: Path) -> None:
    width, height = 7_182, 9_350
    monolithic = orthorectify.estimate_working_set_bytes(
        width, height, 1_500_000, "wta-consensus", max_source_pixels=20_000_000,
    )
    tiled = orthorectify.estimate_tiled_working_set_bytes(
        width, height, 1_500_000, max_source_pixels=20_000_000, tile_rows=256,
    )

    assert monolithic > 12 * 1024**3
    assert tiled < 2 * 1024**3
    assert orthorectify.estimate_tiled_scratch_bytes(width, height, "wta-consensus") > 4 * 1024**3

    store = orthorectify._ArrayStore(tmp_path / "scratch", disk_backed=True)
    array = store.allocate("pixels", (4, 5), np.float32, 7.0)
    array[2, 3] = 11.0
    store.flush(release=True)
    assert float(array[2, 3]) == 11.0
    store.close()
    assert not (tmp_path / "scratch").exists()


def test_tiled_full_resolution_metrics_match_monolithic_math() -> None:
    rng = np.random.default_rng(19)
    rgb = rng.integers(0, 256, size=(29, 37, 3), dtype=np.uint8)
    valid = rng.random((29, 37)) > 0.18
    union = rng.random((29, 37)) > 0.08
    overlap = rng.integers(0, 7, size=(29, 37), dtype=np.uint8)
    tiled = orthorectify.tiled_image_metrics(rgb, valid, overlap, union, tile_rows=7)
    gray = rgb.astype(np.float32).mean(axis=2)

    assert tiled["coverage_within_footprint_union"] == pytest.approx(
        (valid & union).sum() / union.sum()
    )
    assert tiled["coverage_of_canvas"] == pytest.approx(valid.mean())
    assert tiled["mean_overlap_where_valid"] == pytest.approx(overlap[valid].mean())
    assert tiled["sharpness_laplacian_var"] == pytest.approx(
        orthorectify.laplacian_variance(gray, valid), rel=1e-6
    )
    assert tiled["color_mean_rgb"] == pytest.approx(rgb[valid].mean(axis=0))
    assert tiled["color_std_rgb"] == pytest.approx(rgb[valid].std(axis=0))


def test_raster_pair_publication_rolls_back_on_second_rename_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate_ortho = tmp_path / "candidate-ortho.tif"
    candidate_dsm = tmp_path / "candidate-dsm.tif"
    requested_ortho = tmp_path / "ortho.tif"
    requested_dsm = tmp_path / "dsm.tif"
    candidate_ortho.write_bytes(b"ortho")
    candidate_dsm.write_bytes(b"dsm")
    real_replace = os.replace

    def fail_dsm(source: str | Path, destination: str | Path) -> None:
        if Path(source) == candidate_dsm:
            raise OSError("simulated DSM publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(orthorectify.os, "replace", fail_dsm)
    with pytest.raises(OSError, match="DSM publication failure"):
        orthorectify._publish_raster_pair(
            candidate_ortho,
            candidate_dsm,
            requested_ortho,
            requested_dsm,
        )

    assert candidate_ortho.read_bytes() == b"ortho"
    assert candidate_dsm.read_bytes() == b"dsm"
    assert not requested_ortho.exists()
    assert not requested_dsm.exists()


def test_epsg_stamp_cannot_make_local_coordinates_publishable(tmp_path: Path) -> None:
    raster = tmp_path / "local-with-utm-tag.tif"
    _pillow_geotiff(raster, rgba=True, origin=(0.0, 100.0))

    report = validate_raster(raster, kind="ortho", backend="pillow")

    assert report["valid"] is False
    assert report["georeference_status"] == "invalid"
    assert report["meets_product_contract"] is False
    assert any(issue["code"] == "raster.utm_coordinates_implausible" for issue in report["issues"])


def test_rgba_alpha_keeps_black_pixels_valid_without_rgb_nodata(tmp_path: Path) -> None:
    raster = tmp_path / "rgba.tif"
    _pillow_geotiff(raster, rgba=True)

    report = validate_raster(raster, kind="ortho", backend="pillow")

    assert report["meets_product_contract"] is True
    assert report["has_alpha"] is True
    assert report["has_nodata"] is False
    assert not any(issue["code"] == "raster.rgb_nodata_conflicts_alpha" for issue in report["issues"])

    undeclared = validate_raster(raster, kind="ortho", require_nodata=True, backend="pillow")
    assert undeclared["valid"] is False
    assert undeclared["alpha_backed_nodata"] is False
    assert any(issue["code"] == "raster.nodata_missing" for issue in undeclared["issues"])

    invalid = tmp_path / "rgba-rgb-nodata.tif"
    _pillow_geotiff(invalid, rgba=True, nodata="0")
    invalid_report = validate_raster(invalid, kind="ortho", backend="pillow")
    assert invalid_report["valid"] is False
    assert any(issue["code"] == "raster.rgb_nodata_conflicts_alpha" for issue in invalid_report["issues"])


def test_dsm_requires_explicit_minus_9999_nodata(tmp_path: Path) -> None:
    wrong = tmp_path / "wrong-nodata.tif"
    _pillow_geotiff(wrong, rgba=False, nodata="-32768")

    report = validate_raster(wrong, kind="dsm", require_nodata=True, backend="pillow")

    assert report["valid"] is False
    assert any(issue["code"] == "raster.dsm_nodata_invalid" for issue in report["issues"])


def test_product_contract_rejects_misaligned_ortho_dsm_origins(tmp_path: Path) -> None:
    ortho = tmp_path / "ortho.tif"
    dsm = tmp_path / "dsm.tif"
    _pillow_geotiff(ortho, rgba=True)
    _pillow_geotiff(dsm, rgba=False, origin=(499_999.75, 9_000_000.0), nodata="-9999")

    contract = build_product_contract(
        engine="colmap",
        dataset={"schema": "test", "digest": "fixture"},
        ortho=ortho,
        dsm=dsm,
        qa_metrics=_qa_metrics(),
        require_dsm_nodata=True,
        raster_backend="pillow",
    )

    assert contract["state"] == "invalid"
    assert any(issue["code"] == "product.grid_origin_mismatch" for issue in contract["contract_issues"])


@pytest.mark.skipif(not (GDAL_PYTHON.is_file() and GDALINFO.is_file()), reason="managed GDAL is unavailable")
def test_gdal_reads_complete_global_geotiff_metadata(tmp_path: Path) -> None:
    ortho = tmp_path / "ortho.tif"
    dsm = tmp_path / "dsm.tif"
    script = r'''
from osgeo import gdal, osr
import sys

ortho_path, dsm_path = sys.argv[1:]
srs = osr.SpatialReference()
srs.ImportFromEPSG(32720)
wkt = srs.ExportToWkt()
gt = (500000.0, 0.2, 0.0, 9000000.0, 0.0, -0.2)
driver = gdal.GetDriverByName("GTiff")
ortho = driver.Create(ortho_path, 12, 8, 4, gdal.GDT_Byte, options=["TILED=YES", "PHOTOMETRIC=RGB", "ALPHA=YES"])
ortho.SetGeoTransform(gt)
ortho.SetProjection(wkt)
ortho.SetMetadataItem("AREA_OR_POINT", "Area")
ortho.SetMetadataItem("DRONESTRATA_NODATA_MODE", "ALPHA")
ortho.SetMetadataItem("DRONESTRATA_ALPHA_NODATA_VALUE", "0")
for index, interpretation in enumerate((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand), 1):
    band = ortho.GetRasterBand(index)
    band.Fill(index * 30)
    band.SetColorInterpretation(interpretation)
alpha = ortho.GetRasterBand(4)
alpha.Fill(255)
alpha.SetColorInterpretation(gdal.GCI_AlphaBand)
ortho.FlushCache()
ortho = None
dsm = driver.Create(dsm_path, 12, 8, 1, gdal.GDT_Float32, options=["TILED=YES"])
dsm.SetGeoTransform(gt)
dsm.SetProjection(wkt)
dsm.SetMetadataItem("AREA_OR_POINT", "Area")
dsm_band = dsm.GetRasterBand(1)
dsm_band.Fill(125.0)
dsm_band.SetNoDataValue(-9999.0)
dsm_band.SetUnitType("m")
dsm.FlushCache()
dsm = None
'''
    subprocess.run(
        [str(GDAL_PYTHON), "-c", script, str(ortho), str(dsm)],
        check=True,
        env=_managed_gdal_env(),
    )

    ortho_report = validate_raster(
        ortho,
        kind="ortho",
        require_nodata=True,
        backend="gdal",
        gdalinfo_path=GDALINFO,
    )
    dsm_report = validate_raster(
        dsm,
        kind="dsm",
        require_nodata=True,
        backend="gdal",
        gdalinfo_path=GDALINFO,
    )

    assert ortho_report["meets_product_contract"] is True
    assert ortho_report["crs"]["epsg"] == 32720
    assert ortho_report["crs"]["wkt"]
    assert ortho_report["area_or_point"] == "Area"
    assert ortho_report["color_interpretations"] == ["Red", "Green", "Blue", "Alpha"]
    assert ortho_report["nodata_mode"] == "ALPHA"
    assert ortho_report["alpha_backed_nodata"] is True
    assert dsm_report["meets_product_contract"] is True
    assert dsm_report["nodata_values"] == [-9999.0]


@pytest.mark.skipif(not (GDAL_PYTHON.is_file() and GDALINFO.is_file()), reason="managed GDAL is unavailable")
def test_orthorectify_publishes_anchor_without_resampling_rgb(tmp_path: Path) -> None:
    model = tmp_path / "model"
    images = tmp_path / "images"
    debug = tmp_path / "debug"
    model.mkdir()
    images.mkdir()
    (model / "cameras.txt").write_text("1 PINHOLE 100 100 50 50 50 50\n")
    (model / "images.txt").write_text(
        "1 0 1 0 0 1 0 10 1 A.png\n\n"
        "2 0 1 0 0 -1 0 10 1 B.png\n\n"
    )
    Image.new("RGB", (100, 100), (30, 80, 120)).save(images / "A.png")
    Image.new("RGB", (100, 100), (30, 80, 120)).save(images / "B.png")
    source_manifest = tmp_path / "source.json"
    source_manifest.write_text(json.dumps({
        "dataset_fingerprint": "synthetic",
        "images": [{"name": "A.png"}, {"name": "B.png"}],
    }))
    raw_dsm = tmp_path / "raw-dsm.tif"
    create_dsm = r'''
from osgeo import gdal, osr
import json
import sys

path, wkt_path = sys.argv[1:]
driver = gdal.GetDriverByName("GTiff")
dataset = driver.Create(path, 10, 10, 1, gdal.GDT_Float32)
dataset.SetGeoTransform((-5.0, 1.0, 0.0, 5.0, 0.0, -1.0))
band = dataset.GetRasterBand(1)
band.Fill(0.0)
band.SetNoDataValue(-9999.0)
dataset.FlushCache()
dataset = None
srs = osr.SpatialReference()
srs.ImportFromEPSG(32720)
open(wkt_path, "w", encoding="utf-8").write(srs.ExportToWkt())
'''
    wkt_path = tmp_path / "utm.wkt"
    subprocess.run(
        [str(GDAL_PYTHON), "-c", create_dsm, str(raw_dsm), str(wkt_path)],
        check=True,
        env=_managed_gdal_env(),
    )
    georef = tmp_path / "georef.json"
    georef.write_text(json.dumps({
        "schema": "dronestrata.georeference/v1",
        "status": "accepted",
        "ok": True,
        "epsg": 32720,
        "wkt": wkt_path.read_text(),
        "anchor": {"x": 500_000.0, "y": 9_000_000.0, "z": 123.5},
        "projected_gps_footprint": [499_998.0, 8_999_998.0, 500_002.0, 9_000_002.0],
        "expected_horizontal_accuracy_m": 5.0,
        "validation": {"status": "passed"},
        "basemap_verification": {"status": "not_independently_verified"},
    }))
    ortho = tmp_path / "Orthomosaic.tif"
    dsm = tmp_path / "DSM.tif"

    completed = subprocess.run(
        [
            str(GDAL_PYTHON),
            str(Path(orthorectify.__file__).resolve()),
            "--model-dir", str(model),
            "--images-dir", str(images),
            "--dsm", str(raw_dsm),
            "--out-ortho", str(ortho),
            "--out-dsm", str(dsm),
            "--resolution", "1",
            "--debug-dir", str(debug),
            "--source-manifest", str(source_manifest),
            "--georef-manifest", str(georef),
            "--blend", "wta-consensus",
            "--min-coverage", "0.5",
            "--min-fragment", "0.5",
            "--min-registration", "0.5",
            "--min-dsm-support", "0.5",
            "--dsm-smooth-level", "0",
        ],
        capture_output=True,
        text=True,
        env=_managed_gdal_env(),
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    inspect = r'''
from osgeo import gdal
import json
import sys

ortho = gdal.Open(sys.argv[1])
dsm = gdal.Open(sys.argv[2])
print(json.dumps({
    "ortho_gt": list(ortho.GetGeoTransform()),
    "dsm_gt": list(dsm.GetGeoTransform()),
    "rgb": [ortho.GetRasterBand(index).ReadAsArray(5, 5, 1, 1)[0, 0].item() for index in (1, 2, 3)],
    "z": dsm.GetRasterBand(1).ReadAsArray(5, 5, 1, 1)[0, 0].item(),
    "alpha_nodata": ortho.GetRasterBand(4).GetNoDataValue(),
    "dsm_nodata": dsm.GetRasterBand(1).GetNoDataValue(),
}))
'''
    metadata = json.loads(subprocess.run(
        [str(GDAL_PYTHON), "-c", inspect, str(ortho), str(dsm)],
        check=True,
        capture_output=True,
        text=True,
        env=_managed_gdal_env(),
    ).stdout)

    assert metadata["ortho_gt"] == [499_995.0, 1.0, 0.0, 9_000_005.0, 0.0, -1.0]
    assert metadata["dsm_gt"] == [499_995.0, 1.0, 0.0, 9_000_005.0, 0.0, -1.0]
    assert metadata["rgb"] == [30, 80, 120]
    assert metadata["z"] == pytest.approx(123.5)
    assert metadata["alpha_nodata"] is None
    assert metadata["dsm_nodata"] == -9999.0
    stats = json.loads((debug / "stats.json").read_text())
    assert stats["coordinate_frame"] == "global_utm"
    assert stats["extent"] == [499_995.0, 8_999_995.0, 500_005.0, 9_000_005.0]
    assert stats["crs"]["epsg"] == 32720
    assert stats["georeference"]["validation"]["gps_footprint_overlap"]["status"] == "passed"
