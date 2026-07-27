# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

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
