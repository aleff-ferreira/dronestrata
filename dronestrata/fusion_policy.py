# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pre-registered region routing between dense fusion profiles.

The policy is versioned and declared before any candidate is judged: changing
a threshold means a new policy version recorded in the run evidence, never a
post-hoc search until a gate passes.  Version 2026-07-20.1 admits photometric
fusion points ONLY in expected cells where the strict geometric surface has no
support and the photometric surface does, plus a feather band so regime
borders blend instead of stepping.  Everywhere else the strict geometric
points are authoritative. Unsupported expected cells remain explicitly marked
as unsupported. The composite is therefore a monotone recovery: it can only
add evidence where geometry proved nothing, and the per-cell method mask is
persisted so no downstream consumer can mistake recovered or missing cells for
strictly-geometric ones.
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np


FUSION_POLICY_SCHEMA = "dronestrata.fusion-policy/v1"
FUSION_POLICY_VERSION = "2026-07-20.1"
METHOD_RASTER_NAME = "fusion_method.tif"

METHOD_NONE = 0
METHOD_GEOMETRIC = 1
METHOD_PHOTOMETRIC = 2
METHOD_FEATHER = 3
# Predicted, not measured: single-view depth calibrated against this run's
# own trusted geometry. Always caps the product at the qualified tier.
METHOD_MONOCULAR = 4
METHOD_UNSUPPORTED = 5

METHOD_LEGEND = {
    METHOD_NONE: "outside expected footprint",
    METHOD_GEOMETRIC: "strict geometric fusion",
    METHOD_PHOTOMETRIC: "conservative photometric fusion (geometric had no support)",
    METHOD_FEATHER: "feather band: both sources retained",
    METHOD_MONOCULAR: "monocular predicted fill (no stereo ray reached this cell)",
    METHOD_UNSUPPORTED: "inside expected footprint with no accepted dense-surface support",
}


def _dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    grown = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(cells))):
        padded = np.zeros_like(grown)
        padded |= grown
        padded[1:, :] |= grown[:-1, :]
        padded[:-1, :] |= grown[1:, :]
        padded[:, 1:] |= grown[:, :-1]
        padded[:, :-1] |= grown[:, 1:]
        grown = padded
    return grown


def evaluate_fusion_policy(
    *,
    expected: np.ndarray,
    geometric_support: np.ndarray,
    photometric_support: np.ndarray,
    feather_cells: int = 4,
) -> dict[str, Any]:
    """Apply the current versioned policy and return the per-cell method mask."""

    domain = np.asarray(expected, dtype=bool)
    geometric = np.asarray(geometric_support, dtype=bool)
    photometric = np.asarray(photometric_support, dtype=bool)
    if geometric.shape != domain.shape or photometric.shape != domain.shape:
        raise ValueError("Policy masks must share one grid")

    recovery = domain & ~geometric & photometric
    feather = _dilate(recovery, feather_cells) & domain & geometric

    method = np.zeros(domain.shape, dtype=np.uint8)
    method[domain] = METHOD_UNSUPPORTED
    method[domain & geometric] = METHOD_GEOMETRIC
    method[recovery] = METHOD_PHOTOMETRIC
    method[feather] = METHOD_FEATHER

    expected_count = int(domain.sum())
    return {
        "schema": FUSION_POLICY_SCHEMA,
        "policy_version": FUSION_POLICY_VERSION,
        "feather_cells": int(feather_cells),
        "method_mask": method,
        "summary": {
            "expected_cell_count": expected_count,
            "geometric_cell_count": int((method == METHOD_GEOMETRIC).sum()),
            "photometric_cell_count": int((method == METHOD_PHOTOMETRIC).sum()),
            "feather_cell_count": int((method == METHOD_FEATHER).sum()),
            "unsupported_cell_count": int((method == METHOD_UNSUPPORTED).sum()),
            "photometric_fraction_of_expected": (
                float((method == METHOD_PHOTOMETRIC).sum() / expected_count) if expected_count else 0.0
            ),
        },
    }


# ── Fused-cloud compositing ─────────────────────────────────────────────────

def _read_ply_records(ply_path: Path) -> tuple[list[str], np.ndarray, int]:
    """Read a binary little-endian PLY as raw structured records."""

    with ply_path.open("rb") as handle:
        header: list[str] = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("Unterminated PLY header")
            text = line.decode("ascii", errors="replace").strip()
            header.append(text)
            if text == "end_header":
                break
        offset = handle.tell()
    vertex_count = 0
    fields: list[tuple[str, str]] = []
    in_vertex = False
    kinds = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1"}
    for text in header:
        parts = text.split()
        if parts[:2] == ["element", "vertex"]:
            vertex_count = int(parts[2])
            in_vertex = True
        elif parts[0] == "element":
            in_vertex = False
        elif in_vertex and parts[0] == "property":
            fields.append((parts[2], kinds[parts[1]]))
    dtype = np.dtype(fields)
    records = np.fromfile(ply_path, dtype=dtype, count=vertex_count, offset=offset)
    return header, records, vertex_count


def _read_vis_spans(vis_path: Path, point_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return per-point (count, value-offset) spans over the raw uint32 array."""

    raw = np.fromfile(vis_path, dtype=np.uint8)
    values = raw[8:].view("<u4")
    counts = np.empty(point_count, dtype=np.int64)
    offsets = np.empty(point_count, dtype=np.int64)
    cursor = 0
    for index in range(point_count):
        counts[index] = int(values[cursor])
        offsets[index] = cursor + 1
        cursor += 1 + counts[index]
    if cursor != values.size:
        raise ValueError("Malformed .vis payload")
    return counts, offsets


def _cell_indices(
    records: np.ndarray,
    *,
    geotransform: tuple[float, ...],
    shape: tuple[int, int],
    anchor_xy: tuple[float, float],
) -> np.ndarray:
    cols = np.floor((records["x"] + anchor_xy[0] - geotransform[0]) / geotransform[1]).astype(np.int64)
    rows = np.floor((records["y"] + anchor_xy[1] - geotransform[3]) / geotransform[5]).astype(np.int64)
    inside = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    flat = np.where(inside, rows * shape[1] + cols, -1)
    return flat


def composite_fused_clouds(
    *,
    geometric_ply: Path,
    photometric_ply: Path,
    method_mask: np.ndarray,
    geotransform: tuple[float, ...],
    anchor_xy: tuple[float, float],
    output_ply: Path,
) -> dict[str, Any]:
    """Merge two fused clouds per the method mask, including .vis records.

    Geometric points survive in geometric and feather cells (and outside the
    grid — never discard evidence at the boundary); photometric points are
    admitted only in photometric and feather cells.
    """

    shape = method_mask.shape
    header, geo_records, geo_count = _read_ply_records(geometric_ply)
    _, photo_records, photo_count = _read_ply_records(photometric_ply)
    if geo_records.dtype != photo_records.dtype:
        raise ValueError("Fused clouds have mismatched PLY layouts")

    flat_geo = _cell_indices(geo_records, geotransform=geotransform, shape=shape, anchor_xy=anchor_xy)
    flat_photo = _cell_indices(photo_records, geotransform=geotransform, shape=shape, anchor_xy=anchor_xy)
    method_flat = method_mask.reshape(-1)

    geo_keep = np.ones(geo_count, dtype=bool)
    inside_geo = flat_geo >= 0
    geo_keep[inside_geo] = np.isin(
        method_flat[flat_geo[inside_geo]],
        (METHOD_NONE, METHOD_GEOMETRIC, METHOD_FEATHER),
    )
    photo_keep = np.zeros(photo_count, dtype=bool)
    inside_photo = flat_photo >= 0
    photo_keep[inside_photo] = np.isin(
        method_flat[flat_photo[inside_photo]], (METHOD_PHOTOMETRIC, METHOD_FEATHER)
    )

    merged = np.concatenate([geo_records[geo_keep], photo_records[photo_keep]])
    staging = output_ply.with_name(f".{output_ply.name}.{uuid.uuid4().hex}.tmp")
    try:
        with staging.open("wb") as handle:
            for line in header:
                if line.startswith("element vertex"):
                    handle.write(f"element vertex {len(merged)}\n".encode("ascii"))
                else:
                    handle.write((line + "\n").encode("ascii"))
            merged.tofile(handle)
        os.replace(staging, output_ply)
    finally:
        staging.unlink(missing_ok=True)

    geo_vis = Path(f"{geometric_ply}.vis")
    photo_vis = Path(f"{photometric_ply}.vis")
    output_vis = Path(f"{output_ply}.vis")
    if geo_vis.is_file() and photo_vis.is_file():
        import struct

        geo_counts, geo_offsets = _read_vis_spans(geo_vis, geo_count)
        photo_counts, photo_offsets = _read_vis_spans(photo_vis, photo_count)
        geo_values = np.fromfile(geo_vis, dtype=np.uint8)[8:].view("<u4")
        photo_values = np.fromfile(photo_vis, dtype=np.uint8)[8:].view("<u4")
        chunks: list[np.ndarray] = []
        total = 0
        for keep, counts, offsets, values in (
            (geo_keep, geo_counts, geo_offsets, geo_values),
            (photo_keep, photo_counts, photo_offsets, photo_values),
        ):
            for index in np.flatnonzero(keep):
                span = values[offsets[index] - 1 : offsets[index] + counts[index]]
                chunks.append(span)
                total += 1
        staging_vis = output_vis.with_name(f".{output_vis.name}.{uuid.uuid4().hex}.tmp")
        try:
            with staging_vis.open("wb") as handle:
                handle.write(struct.pack("<Q", total))
                np.concatenate(chunks).astype("<u4").tofile(handle)
            os.replace(staging_vis, output_vis)
        finally:
            staging_vis.unlink(missing_ok=True)

    return {
        "geometric_points_kept": int(geo_keep.sum()),
        "geometric_points_dropped": int(geo_count - geo_keep.sum()),
        "photometric_points_admitted": int(photo_keep.sum()),
        "merged_point_count": int(len(merged)),
    }


# ── CLI: runs inside the COLMAP env (GDAL for the mask rasters) ────────────

def run_policy_composite(
    *,
    debug_dir: Path,
    geometric_ply: Path,
    photometric_ply: Path,
    anchor_x: float,
    anchor_y: float,
    output_ply: Path,
    feather_cells: int = 4,
) -> dict[str, Any]:
    from osgeo import gdal

    gdal.UseExceptions()

    def read(path: Path) -> tuple[np.ndarray, tuple[float, ...], str]:
        dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
        values = dataset.GetRasterBand(1).ReadAsArray()
        transform = tuple(float(v) for v in dataset.GetGeoTransform())
        projection = dataset.GetProjection()
        return np.asarray(values) > 0, transform, projection

    expected, transform, projection = read(debug_dir / "dsm_expected_footprint.tif")
    geometric_support, _, _ = read(debug_dir / "dsm_raw_support.tif")

    _, photo_records, photo_count = _read_ply_records(photometric_ply)
    flat = _cell_indices(
        photo_records,
        geotransform=transform,
        shape=expected.shape,
        anchor_xy=(anchor_x, anchor_y),
    )
    photometric_support = np.zeros(expected.shape[0] * expected.shape[1], dtype=bool)
    photometric_support[flat[flat >= 0]] = True
    photometric_support = photometric_support.reshape(expected.shape)

    policy = evaluate_fusion_policy(
        expected=expected,
        geometric_support=geometric_support,
        photometric_support=photometric_support,
        feather_cells=feather_cells,
    )
    method = policy["method_mask"]
    composite = composite_fused_clouds(
        geometric_ply=geometric_ply,
        photometric_ply=photometric_ply,
        method_mask=method,
        geotransform=transform,
        anchor_xy=(anchor_x, anchor_y),
        output_ply=output_ply,
    )

    method_path = debug_dir / METHOD_RASTER_NAME
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(method_path), method.shape[1], method.shape[0], 1, gdal.GDT_Byte,
        options=["COMPRESS=DEFLATE"],
    )
    dataset.SetGeoTransform(transform)
    dataset.SetProjection(projection)
    band = dataset.GetRasterBand(1)
    band.WriteArray(method)
    band.SetDescription("fusion method per cell (policy %s)" % FUSION_POLICY_VERSION)
    dataset.FlushCache()
    dataset = None

    document = {
        "schema": FUSION_POLICY_SCHEMA,
        "policy_version": FUSION_POLICY_VERSION,
        "feather_cells": policy["feather_cells"],
        "method_raster": str(method_path),
        "method_legend": {str(k): v for k, v in METHOD_LEGEND.items()},
        "summary": policy["summary"],
        "composite": composite,
        "output_ply": str(output_ply),
    }
    report_path = debug_dir / "fusion_policy.json"
    staging = report_path.with_name(f".{report_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, report_path)
    finally:
        staging.unlink(missing_ok=True)
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug-dir", required=True, type=Path)
    parser.add_argument("--geometric-ply", required=True, type=Path)
    parser.add_argument("--photometric-ply", required=True, type=Path)
    parser.add_argument("--anchor-x", required=True, type=float)
    parser.add_argument("--anchor-y", required=True, type=float)
    parser.add_argument("--output-ply", required=True, type=Path)
    parser.add_argument("--feather-cells", type=int, default=4)
    args = parser.parse_args(argv)
    document = run_policy_composite(
        debug_dir=args.debug_dir,
        geometric_ply=args.geometric_ply,
        photometric_ply=args.photometric_ply,
        anchor_x=args.anchor_x,
        anchor_y=args.anchor_y,
        output_ply=args.output_ply,
        feather_cells=args.feather_cells,
    )
    print(json.dumps({"summary": document["summary"], "composite": document["composite"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
