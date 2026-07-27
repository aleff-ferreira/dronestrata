# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from dronestrata.evidence.vis import read_fused_points, read_fused_visibility
from dronestrata.fusion_policy import (
    METHOD_FEATHER,
    METHOD_GEOMETRIC,
    METHOD_NONE,
    METHOD_PHOTOMETRIC,
    METHOD_UNSUPPORTED,
    composite_fused_clouds,
    evaluate_fusion_policy,
)


def test_policy_routes_photometric_only_into_geometric_holes() -> None:
    expected = np.ones((12, 12), dtype=bool)
    expected[0, :] = False
    geometric = expected.copy()
    geometric[6:9, 6:9] = False
    photometric = expected.copy()
    policy = evaluate_fusion_policy(
        expected=expected,
        geometric_support=geometric,
        photometric_support=photometric,
        feather_cells=1,
    )
    method = policy["method_mask"]
    assert method[0, 0] == METHOD_NONE
    assert method[2, 2] == METHOD_GEOMETRIC
    assert method[7, 7] == METHOD_PHOTOMETRIC
    assert method[5, 7] == METHOD_FEATHER
    summary = policy["summary"]
    assert summary["photometric_cell_count"] == 9
    assert summary["feather_cell_count"] > 0
    assert policy["policy_version"] == "2026-07-20.1"


def test_policy_without_photometric_evidence_changes_nothing() -> None:
    expected = np.ones((6, 6), dtype=bool)
    geometric = expected.copy()
    geometric[2, 2] = False
    photometric = np.zeros_like(expected)
    method = evaluate_fusion_policy(
        expected=expected,
        geometric_support=geometric,
        photometric_support=photometric,
    )["method_mask"]
    assert (method == METHOD_PHOTOMETRIC).sum() == 0
    assert method[2, 2] == METHOD_UNSUPPORTED


def _write_ply(path: Path, points: list[tuple[float, float, float]]) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    records = np.zeros(len(points), dtype=dtype)
    for index, (x, y, z) in enumerate(points):
        records[index] = (x, y, z, 10, 20, 30)
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        records.tofile(handle)


def _write_vis(path: Path, per_point_ids: list[list[int]]) -> None:
    payload = struct.pack("<Q", len(per_point_ids))
    for ids in per_point_ids:
        payload += struct.pack("<I", len(ids))
        payload += struct.pack(f"<{len(ids)}I", *ids) if ids else b""
    path.write_bytes(payload)


def test_composite_selects_points_by_cell_and_merges_vis(tmp_path: Path) -> None:
    # 2x2 grid of 1 m cells starting at (0, 2): rows go north-down.
    geotransform = (0.0, 1.0, 0.0, 2.0, 0.0, -1.0)
    method = np.array([
        [METHOD_GEOMETRIC, METHOD_PHOTOMETRIC],
        [METHOD_FEATHER, METHOD_NONE],
    ], dtype=np.uint8)
    geo_ply = tmp_path / "geo.ply"
    photo_ply = tmp_path / "photo.ply"
    out_ply = tmp_path / "merged.ply"
    # geometric points: one per cell (centres) + one outside the grid.
    _write_ply(geo_ply, [(0.5, 1.5, 1.0), (1.5, 1.5, 2.0), (0.5, 0.5, 3.0), (1.5, 0.5, 4.0), (9.0, 9.0, 5.0)])
    _write_vis(Path(f"{geo_ply}.vis"), [[1, 2], [3], [4], [5], []])
    # photometric points mirror the same cells.
    _write_ply(photo_ply, [(0.5, 1.5, 10.0), (1.5, 1.5, 20.0), (0.5, 0.5, 30.0), (1.5, 0.5, 40.0)])
    _write_vis(Path(f"{photo_ply}.vis"), [[7], [8], [9], [10]])

    result = composite_fused_clouds(
        geometric_ply=geo_ply,
        photometric_ply=photo_ply,
        method_mask=method,
        geotransform=geotransform,
        anchor_xy=(0.0, 0.0),
        output_ply=out_ply,
    )
    # Geometric survives everywhere except the photometric cell (1.5, 1.5);
    # the outside point is never discarded. Photometric admitted in the
    # photometric cell and the feather cell only.
    assert result["geometric_points_dropped"] == 1
    assert result["photometric_points_admitted"] == 2
    assert result["merged_point_count"] == 6
    merged = read_fused_points(out_ply)["xyz"]
    assert sorted(merged[:, 2].tolist()) == [1.0, 3.0, 4.0, 5.0, 20.0, 30.0]
    visibility = read_fused_visibility(Path(f"{out_ply}.vis"), expected_points=6)
    assert visibility["image_index"].tolist() == [1, 2, 4, 5, 8, 9]
