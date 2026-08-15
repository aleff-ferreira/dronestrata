# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from dronestrata.evidence.geometry import (
    ground_footprint,
    load_text_model,
    quaternion_rotation,
    rasterize_convex_polygon,
)
from dronestrata.evidence.reasons import classify_reasons, steep_neighbor_mask
from dronestrata.evidence.schema import (
    REASON_DEPTH_CONFLICT,
    REASON_INSUFFICIENT_GEOMETRY,
    REASON_NEVER_OBSERVED,
    REASON_NONE,
    REASON_NO_MOSAIC_SOURCE,
    REASON_OUTSIDE_FOOTPRINT,
    REASON_SUSPECTED_MOTION_OR_REPETITIVE,
    RECOVERY_NEEDS_NEW_PHOTOS,
    RECOVERY_SOFTWARE_PATH,
    SUPPORT_BOUNDED_FILL,
    SUPPORT_DIRECT,
)
from dronestrata.evidence.vis import read_fused_visibility
from dronestrata.evidence import store as evidence_store


class _FakeBand:
    def __init__(self) -> None:
        self.values = None
        self.description = ""
        self.nodata = None

    def WriteArray(self, values) -> None:  # noqa: N802
        self.values = np.asarray(values).copy()

    def SetDescription(self, value: str) -> None:  # noqa: N802
        self.description = value

    def SetNoDataValue(self, value: float) -> None:  # noqa: N802
        self.nodata = value


class _FakeDataset:
    def __init__(self, path: Path, band_count: int) -> None:
        self.path = path
        self.bands = [_FakeBand() for _ in range(band_count)]

    def SetGeoTransform(self, _transform) -> None:  # noqa: N802
        pass

    def SetProjection(self, _projection) -> None:  # noqa: N802
        pass

    def SetMetadataItem(self, _key, _value) -> None:  # noqa: N802
        pass

    def GetRasterBand(self, index: int):  # noqa: N802
        return self.bands[index - 1]

    def FlushCache(self) -> None:  # noqa: N802
        self.path.write_bytes(b"fake-geotiff")


class _FakeDriver:
    def __init__(self) -> None:
        self.dataset = None

    def Create(self, path, _width, _height, band_count, _data_type, options=None):  # noqa: N802
        self.dataset = _FakeDataset(Path(path), int(band_count))
        return self.dataset


class _FakeGdal:
    GDT_Float32 = 6

    def __init__(self) -> None:
        self.driver = _FakeDriver()

    def GetDriverByName(self, _name: str):  # noqa: N802
        return self.driver


def test_vis_parser_round_trips_variable_length_records(tmp_path: Path) -> None:
    payload = struct.pack("<Q", 3)
    payload += struct.pack("<3I", 2, 7, 9)
    payload += struct.pack("<I", 0)
    payload += struct.pack("<2I", 1, 4)
    path = tmp_path / "fused.ply.vis"
    path.write_bytes(payload)
    parsed = read_fused_visibility(path, expected_points=3)
    assert parsed["counts"].tolist() == [2, 0, 1]
    assert parsed["point_index"].tolist() == [0, 0, 2]
    assert parsed["image_index"].tolist() == [7, 9, 4]


def test_vis_parser_rejects_truncation_and_count_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "fused.ply.vis"
    path.write_bytes(struct.pack("<Q", 2) + struct.pack("<I", 3) + struct.pack("<I", 1))
    with pytest.raises(ValueError, match="Truncated"):
        read_fused_visibility(path)
    path.write_bytes(struct.pack("<Q", 1) + struct.pack("<I", 0))
    with pytest.raises(ValueError, match="does not match"):
        read_fused_visibility(path, expected_points=2)


def test_fused_visibility_order_is_bound_to_fusion_config(tmp_path: Path) -> None:
    config = tmp_path / "dense" / "stereo" / "fusion.cfg"
    config.parent.mkdir(parents=True)
    config.write_text("coarse.jpg\nfine.jpg\n", encoding="utf-8")

    bound = evidence_store._validate_fused_visibility_image_order(
        tmp_path, ["coarse.jpg", "fine.jpg"]
    )

    assert bound == config


def test_fused_visibility_order_mismatch_fails_closed(tmp_path: Path) -> None:
    config = tmp_path / "dense" / "stereo" / "fusion.cfg"
    config.parent.mkdir(parents=True)
    config.write_text("fine.jpg\ncoarse.jpg\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot bind fused visibility indices"):
        evidence_store._validate_fused_visibility_image_order(
            tmp_path, ["coarse.jpg", "fine.jpg"]
        )


def _grids():
    expected = np.zeros((8, 8), dtype=bool)
    expected[1:8, 1:8] = True
    raw = np.zeros_like(expected)
    raw[1:4, 1:8] = True
    bounded = raw.copy()
    bounded[4:5, 1:8] = True
    views = np.full(expected.shape, 5, dtype=np.uint8)
    fused = np.zeros(expected.shape, dtype=np.int64)
    return expected, raw, bounded, views, fused


def test_reason_precedence_and_confidence_tiers() -> None:
    expected, raw, bounded, views, fused = _grids()
    views[5, :] = 0
    views[6, :] = 2
    fused[7, 2] = 4
    out = classify_reasons(
        expected=expected, raw_support=raw, bounded_support=bounded,
        view_count=views, fused_count=fused, geometric_spatial_risk=True,
    )
    reason, conf = out["reason"], out["confidence"]
    assert reason[0, 0] == REASON_OUTSIDE_FOOTPRINT and conf[0, 0] == 100
    assert reason[5, 3] == REASON_NEVER_OBSERVED and conf[5, 3] == 95
    assert reason[6, 3] == REASON_INSUFFICIENT_GEOMETRY
    assert reason[7, 2] == REASON_DEPTH_CONFLICT
    assert reason[7, 3] == REASON_SUSPECTED_MOTION_OR_REPETITIVE and conf[7, 3] == 70
    assert reason[2, 2] == REASON_NONE
    assert out["support_class"][2, 2] == SUPPORT_DIRECT
    assert out["support_class"][4, 2] == SUPPORT_BOUNDED_FILL


def test_supported_cell_without_mosaic_source_is_flagged() -> None:
    expected, raw, bounded, views, fused = _grids()
    rgb = expected.copy()
    rgb[2, 2] = False
    out = classify_reasons(
        expected=expected, raw_support=raw, bounded_support=bounded,
        view_count=views, fused_count=fused, rgb_valid=rgb,
    )
    assert out["reason"][2, 2] == REASON_NO_MOSAIC_SOURCE


def test_recoverability_split_follows_views_and_bounded_fill() -> None:
    expected, raw, bounded, views, fused = _grids()
    views[7, :] = 1
    out = classify_reasons(
        expected=expected, raw_support=raw, bounded_support=bounded,
        view_count=views, fused_count=fused,
    )
    assert out["recoverability"][5, 3] == RECOVERY_SOFTWARE_PATH
    assert out["recoverability"][7, 3] == RECOVERY_NEEDS_NEW_PHOTOS


def test_steep_neighbor_mask_grows_one_cell() -> None:
    dsm = np.zeros((6, 6))
    dsm[:, 3:] = 10.0
    steep = steep_neighbor_mask(dsm, cell_size_m=1.0)
    assert steep[2, 3] and steep[2, 2]
    assert not steep[2, 0]


def test_nadir_camera_footprint_is_centred_and_rasterizes(tmp_path: Path) -> None:
    (tmp_path / "cameras.txt").write_text(
        "# comment\n1 PINHOLE 100 80 100 100 50 40\n", encoding="utf-8"
    )
    (tmp_path / "images.txt").write_text(
        "# header\n1 1 0 0 0 0 0 30 1 nadir.jpg\npoints\n", encoding="utf-8"
    )
    model = load_text_model(tmp_path)
    image = model["images"][0]
    assert np.allclose(image["center"], [0, 0, -30])
    polygon = ground_footprint(image, model["cameras"][1], ground_z=0.0)
    assert polygon is not None
    assert np.allclose(np.abs(polygon[:, 0]).max(), 15.0)
    assert np.allclose(np.abs(polygon[:, 1]).max(), 12.0)
    xs = np.linspace(-20, 20, 41)
    ys = np.linspace(-20, 20, 41)
    inside = rasterize_convex_polygon(polygon, xs, ys)
    assert inside[20, 20]
    assert not inside[0, 0]
    assert 0 < inside.sum() < inside.size


def test_quaternion_identity() -> None:
    assert np.allclose(quaternion_rotation(1, 0, 0, 0), np.eye(3))


def test_grid_compatibility_tolerates_ceil_sized_ortho_canvas_and_refuses_real_drift() -> None:
    import math

    origin_x, origin_y = 500000.0, 9000000.0
    # orthorectify sizes the ortho canvas ceil(dsm_extent / res) over the DSM
    # bounds; the winner-id raster may therefore overshoot the evidence grid
    # by up to one ortho pixel. Sweep the exact cases the old 1e-6 relative
    # tolerance rejected (0.2 m DSM cells, 0.05 m ortho, 900-1300 columns).
    for dsm_cell, res in ((0.2, 0.05), (0.2, 0.03), (0.5, 0.15)):
        for cols in range(900, 1300):
            rows = cols // 2 + 1
            width_m = cols * dsm_cell
            height_m = rows * dsm_cell
            ortho_cols = int(math.ceil(width_m / res))
            ortho_rows = int(math.ceil(height_m / res))
            evidence_store._assert_grid_compatible(
                name="winner",
                source_shape=(ortho_rows, ortho_cols),
                source_transform=(origin_x, res, 0.0, origin_y, 0.0, -res),
                target_shape=(rows, cols),
                target_transform=(origin_x, dsm_cell, 0.0, origin_y, 0.0, -dsm_cell),
            )

    # Identity and integer-ratio grids are trivially compatible.
    evidence_store._assert_grid_compatible(
        name="winner",
        source_shape=(400, 800),
        source_transform=(origin_x, 0.05, 0.0, origin_y, 0.0, -0.05),
        target_shape=(100, 200),
        target_transform=(origin_x, 0.2, 0.0, origin_y, 0.0, -0.2),
    )

    # More than one coarser-grid pixel of extent drift is a different rectangle.
    with pytest.raises(ValueError, match="extent"):
        evidence_store._assert_grid_compatible(
            name="winner",
            source_shape=(400, 800 + 5),
            source_transform=(origin_x, 0.05, 0.0, origin_y, 0.0, -0.05),
            target_shape=(100, 200),
            target_transform=(origin_x, 0.2, 0.0, origin_y, 0.0, -0.2),
        )
    with pytest.raises(ValueError, match="extent"):
        evidence_store._assert_grid_compatible(
            name="winner",
            source_shape=(400 - 8, 800),
            source_transform=(origin_x, 0.05, 0.0, origin_y, 0.0, -0.05),
            target_shape=(100, 200),
            target_transform=(origin_x, 0.2, 0.0, origin_y, 0.0, -0.2),
        )
    # Origin shifts, rotation, and flipped axes stay refused.
    with pytest.raises(ValueError, match="origin"):
        evidence_store._assert_grid_compatible(
            name="winner",
            source_shape=(400, 800),
            source_transform=(origin_x + 0.5, 0.05, 0.0, origin_y, 0.0, -0.05),
            target_shape=(100, 200),
            target_transform=(origin_x, 0.2, 0.0, origin_y, 0.0, -0.2),
        )
    with pytest.raises(ValueError, match="axis-aligned"):
        evidence_store._assert_grid_compatible(
            name="winner",
            source_shape=(400, 800),
            source_transform=(origin_x, 0.05, 0.001, origin_y, 0.0, -0.05),
            target_shape=(100, 200),
            target_transform=(origin_x, 0.2, 0.0, origin_y, 0.0, -0.2),
        )
    with pytest.raises(ValueError, match="oriented against"):
        evidence_store._assert_grid_compatible(
            name="winner",
            source_shape=(400, 800),
            source_transform=(origin_x, 0.05, 0.0, origin_y, 0.0, 0.05),
            target_shape=(100, 200),
            target_transform=(origin_x, 0.2, 0.0, origin_y, 0.0, -0.2),
        )


def test_multiscale_raster_uses_actual_measured_visibility_by_level(tmp_path: Path) -> None:
    run = tmp_path / "run"
    qa = run / "QA"
    output = run / "evidence"
    qa.mkdir(parents=True)
    output.mkdir()
    manifest = {
        "request": {"target_gsd_cm_px": 2.5},
        "criteria": {
            "geometry_gsd_factor": 1.6,
            "minimum_triangulation_angle_deg": 3.0,
        },
        "levels": [
            {"level_id": "L00", "level_index": 0},
            {"level_id": "L01", "level_index": 1},
        ]
    }
    binding = {
        "manifest_sha256": "a" * 64,
        "integrity": {"sha256": "b" * 64},
    }
    levels = {
        "images": [
            {"filename": "coarse.jpg", "level_index": 0, "geometry_source": "measured", "counts_as_independent_observation": True, "effective_gsd_cm_px": 4.0},
            {"filename": "fine-1.jpg", "level_index": 1, "geometry_source": "measured", "counts_as_independent_observation": True, "effective_gsd_cm_px": 2.0},
            {"filename": "fine-2.jpg", "level_index": 1, "geometry_source": "measured", "counts_as_independent_observation": True, "effective_gsd_cm_px": 2.2},
        ]
    }
    (qa / "acquisition_manifest.json").write_text(json.dumps(manifest))
    (qa / "acquisition_binding.json").write_text(json.dumps(binding))
    (qa / "acquisition_levels.json").write_text(json.dumps(levels))
    fake_gdal = _FakeGdal()

    summary = evidence_store._build_multiscale_evidence(
        gdal=fake_gdal,
        run_dir=run,
        output_root=output,
        shape=(2, 2),
        transform=(500000, 1, 0, 9000000, 0, -1),
        projection="EPSG:32720",
        expected=np.ones((2, 2), dtype=bool),
        image_names=["coarse.jpg", "fine-1.jpg", "fine-2.jpg"],
        unique_cell_image_pairs=np.asarray([
            [0, 0], [0, 1],
            [1, 1], [1, 2],
            [2, 0],
            [3, 0], [3, 2],
        ]),
        tri_cells=np.asarray([[12, 12], [12, 2]], dtype=np.uint8),
    )

    assert summary is not None
    assert summary["fine_measured_geometry_fraction"] == pytest.approx(0.5)
    assert summary["coarse_fallback_geometry_fraction"] == pytest.approx(0.25)
    assert summary["unresolved_geometry_fraction"] == pytest.approx(0.25)
    dataset = fake_gdal.driver.dataset
    assert dataset is not None
    geometry_source = dataset.bands[2].values
    assert geometry_source.tolist() == [[1.0, 1.0], [0.0, 2.0]]
    coarse_views = dataset.bands[8].values
    fine_views = dataset.bands[9].values
    assert coarse_views.tolist() == [[1.0, 0.0], [1.0, 1.0]]
    assert fine_views.tolist() == [[1.0, 2.0], [0.0, 1.0]]
    assert summary["synthetic_observations_count_as_independent"] is False
