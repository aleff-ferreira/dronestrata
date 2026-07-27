# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build and serve the per-cell observation evidence store for a run.

The store is a 12-band uint8 GeoTIFF on the DSM support grid plus a sidecar
document binding it to the exact source dataset and post-dense checkpoint.
A store whose bindings no longer match the run refuses to load — stale
evidence must never explain a newer product.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import count_views_on_grid, load_text_model
from .reasons import classify_reasons, steep_neighbor_mask
from .schema import (
    EVIDENCE_BANDS,
    EVIDENCE_STORE_RASTER,
    EVIDENCE_STORE_SCHEMA,
    EVIDENCE_STORE_SIDECAR,
    NO_SOURCE,
    REASON_LEGEND,
)
from .vis import read_fused_points, read_fused_visibility


BUILDER_VERSION = "2026-07-18.1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_mask(gdal: Any, path: Path) -> tuple[np.ndarray, tuple[float, ...], str]:
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise FileNotFoundError(path)
    values = dataset.GetRasterBand(1).ReadAsArray()
    transform = tuple(float(value) for value in dataset.GetGeoTransform())
    projection = dataset.GetProjection()
    dataset = None
    return np.asarray(values), transform, projection


def build_observation_evidence(run_dir: str | Path, *, output_dir: str | Path | None = None) -> dict[str, Any]:
    from osgeo import gdal

    gdal.UseExceptions()
    run_dir = Path(run_dir).expanduser().resolve(strict=True)
    debug_dir = run_dir / "ortho_debug"
    output_root = Path(output_dir) if output_dir is not None else run_dir / "evidence"
    output_root.mkdir(parents=True, exist_ok=True)

    expected, transform, projection = _read_mask(gdal, debug_dir / "dsm_expected_footprint.tif")
    expected = expected > 0
    raw_support = _read_mask(gdal, debug_dir / "dsm_raw_support.tif")[0] > 0
    bounded_support = _read_mask(gdal, debug_dir / "dsm_bounded_support.tif")[0] > 0
    shape = expected.shape
    cell_m = abs(transform[1])

    rgb_valid = None
    rgb_path = debug_dir / "rgb_validity.tif"
    if rgb_path.is_file():
        from ..evidence_map import nearest_resample_bool

        rgb_valid = nearest_resample_bool(_read_mask(gdal, rgb_path)[0] > 0, shape)

    georef = json.loads((run_dir / "QA" / "georeference.json").read_text(encoding="utf-8"))
    anchor = georef["anchor"]
    source_manifest = json.loads((run_dir / "source_manifest.json").read_text(encoding="utf-8"))
    checkpoint_path = run_dir / "checkpoints" / "post_dense" / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    model = load_text_model(run_dir / "model_txt")
    image_names = [image["name"] for image in model["images"]]
    centers = np.stack([image["center"] for image in model["images"]])

    fused = read_fused_points(run_dir / "dense" / "fused.ply")
    xyz = fused["xyz"]
    visibility = read_fused_visibility(
        run_dir / "dense" / "fused.ply.vis", expected_points=len(xyz)
    )
    if visibility["image_index"].size and int(visibility["image_index"].max()) >= len(image_names):
        raise ValueError("Fused visibility references image indices outside the model")

    # Fused local coordinates → UTM → grid indices.
    utm_x = xyz[:, 0] + float(anchor["x"])
    utm_y = xyz[:, 1] + float(anchor["y"])
    cols = np.floor((utm_x - transform[0]) / transform[1]).astype(np.int64)
    rows = np.floor((utm_y - transform[3]) / transform[5]).astype(np.int64)
    in_bounds = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    flat = rows * shape[1] + cols
    flat_in = flat[in_bounds]

    fused_count = np.zeros(shape[0] * shape[1], dtype=np.int64)
    np.add.at(fused_count, flat_in, 1)
    fused_count = fused_count.reshape(shape)

    # Per-cell distinct source ids (first four by image index order).
    point_cells = np.where(in_bounds, flat, -1)
    pair_cells = point_cells[visibility["point_index"]]
    pair_valid = pair_cells >= 0
    pairs = np.unique(
        np.stack([pair_cells[pair_valid], visibility["image_index"][pair_valid]], axis=1),
        axis=0,
    )
    source_bands = np.full((4, shape[0] * shape[1]), NO_SOURCE, dtype=np.uint8)
    if pairs.size:
        cell_change = np.concatenate([[True], np.diff(pairs[:, 0]) != 0])
        segment_start = np.cumsum(cell_change) - 1
        starts = np.flatnonzero(cell_change)
        rank = np.arange(len(pairs)) - starts[segment_start]
        for slot in range(4):
            slot_rows = pairs[rank == slot]
            source_bands[slot, slot_rows[:, 0]] = np.minimum(slot_rows[:, 1], NO_SOURCE - 1).astype(np.uint8)
    source_bands = source_bands.reshape(4, *shape)

    # Triangulation angle (max over first four views) and best incidence.
    counts = visibility["counts"]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    first_ids = np.full((len(xyz), 4), -1, dtype=np.int64)
    for slot in range(4):
        has = counts > slot
        first_ids[has, slot] = visibility["image_index"][offsets[:-1][has] + slot]
    tri_angle = np.zeros(len(xyz), dtype=np.float64)
    directions = {}
    for slot in range(4):
        valid = first_ids[:, slot] >= 0
        vectors = np.zeros((len(xyz), 3))
        vectors[valid] = centers[first_ids[valid, slot]] - xyz[valid]
        norms = np.linalg.norm(vectors, axis=1)
        vectors[norms > 0] /= norms[norms > 0][:, None]
        directions[slot] = (vectors, valid & (norms > 0))
    for a in range(4):
        for b in range(a + 1, 4):
            va, ma = directions[a]
            vb, mb = directions[b]
            both = ma & mb
            dots = np.clip(np.einsum("ij,ij->i", va[both], vb[both]), -1.0, 1.0)
            angles = np.degrees(np.arccos(dots))
            tri_angle[both] = np.maximum(tri_angle[both], angles)
    incidence = np.full(len(xyz), 255.0)
    if "normals" in fused:
        v0, m0 = directions[0]
        normals = fused["normals"]
        norm_len = np.linalg.norm(normals, axis=1)
        ok = m0 & (norm_len > 0)
        cosine = np.abs(np.einsum("ij,ij->i", v0[ok], normals[ok] / norm_len[ok][:, None]))
        incidence[ok] = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    tri_cells = np.zeros(shape[0] * shape[1], dtype=np.float64)
    np.maximum.at(tri_cells, flat_in, tri_angle[in_bounds])
    incidence_cells = np.full(shape[0] * shape[1], 255.0)
    np.minimum.at(incidence_cells, flat_in, incidence[in_bounds])
    tri_cells = np.clip(tri_cells.reshape(shape), 0, 254).astype(np.uint8)
    incidence_cells = np.clip(incidence_cells.reshape(shape), 0, 255).astype(np.uint8)

    # Per-cell expected view coverage: rendered overlap raster when the run
    # reached rendering, projected camera footprints otherwise.
    overlap_path = debug_dir / "source_footprint_overlap.tif"
    if overlap_path.is_file():
        overlap_values, overlap_transform, _ = _read_mask(gdal, overlap_path)
        if overlap_values.shape != shape:
            rows_idx = np.clip(
                ((np.arange(shape[0]) + 0.5) * overlap_values.shape[0] / shape[0]), 0, overlap_values.shape[0] - 1
            ).astype(np.intp)
            cols_idx = np.clip(
                ((np.arange(shape[1]) + 0.5) * overlap_values.shape[1] / shape[1]), 0, overlap_values.shape[1] - 1
            ).astype(np.intp)
            overlap_values = overlap_values[np.ix_(rows_idx, cols_idx)]
        view_count = np.clip(overlap_values, 0, 255).astype(np.uint8)
        view_count_source = "rendered_source_footprint_overlap"
    else:
        ground_z = float(np.median(xyz[:, 2]))
        view_count = count_views_on_grid(
            model,
            geotransform=transform,
            shape=shape,
            ground_z=ground_z,
            offset_xy=(float(anchor["x"]), float(anchor["y"])),
        )
        view_count_source = "projected_camera_footprints_at_median_fused_z"

    steep = None
    dsm_path = run_dir / "dsm_raw.tif"
    if dsm_path.is_file():
        dsm_values, dsm_transform, _ = _read_mask(gdal, dsm_path)
        if dsm_values.shape == shape:
            dsm = np.asarray(dsm_values, dtype=np.float64)
            dsm[dsm <= -9998] = np.nan
            steep = steep_neighbor_mask(dsm, cell_size_m=cell_m)

    depth_audit_path = run_dir / "QA" / "depth_product_integrity.json"
    geometric_risk = False
    if depth_audit_path.is_file():
        try:
            audit = json.loads(depth_audit_path.read_text(encoding="utf-8"))
            geometric_risk = bool(audit.get("geometric_consistency_spatial_risk"))
        except (OSError, json.JSONDecodeError):
            geometric_risk = False
    else:
        from ..dense_support import audit_depth_products

        audit = audit_depth_products(
            run_dir / "dense" / "stereo" / "depth_maps",
            registered_images=len(image_names),
        )
        geometric_risk = bool(audit.get("geometric_consistency_spatial_risk"))

    classes = classify_reasons(
        expected=expected,
        raw_support=raw_support,
        bounded_support=bounded_support,
        view_count=view_count,
        fused_count=fused_count,
        rgb_valid=rgb_valid,
        steep_neighbor=steep,
        geometric_spatial_risk=geometric_risk,
    )

    bands = np.stack([
        classes["reason"],
        classes["confidence"],
        np.clip(fused_count, 0, 255).astype(np.uint8),
        view_count,
        tri_cells,
        incidence_cells,
        classes["support_class"],
        classes["recoverability"],
        source_bands[0], source_bands[1], source_bands[2], source_bands[3],
    ])

    raster_path = output_root / EVIDENCE_STORE_RASTER
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(raster_path), shape[1], shape[0], len(bands), gdal.GDT_Byte,
        options=["COMPRESS=DEFLATE", "PREDICTOR=2"],
    )
    dataset.SetGeoTransform(transform)
    dataset.SetProjection(projection)
    for index, definition in enumerate(EVIDENCE_BANDS):
        band = dataset.GetRasterBand(index + 1)
        band.WriteArray(bands[index])
        band.SetDescription(definition["name"])
    dataset.FlushCache()
    dataset = None

    deficit = expected & ~raw_support
    reason_histogram = {
        REASON_LEGEND[code]["name"]: int((classes["reason"] == code).sum())
        for code in sorted(REASON_LEGEND)
    }
    sidecar = {
        "schema": EVIDENCE_STORE_SCHEMA,
        "builder_version": BUILDER_VERSION,
        "run_dir": str(run_dir),
        "bindings": {
            "dataset_fingerprint": source_manifest["dataset_fingerprint"],
            "checkpoint_id": checkpoint["checkpoint_id"],
            "checkpoint_manifest_sha256": _sha256(checkpoint_path),
            "fused_ply_sha256": _sha256(run_dir / "dense" / "fused.ply"),
            "fused_vis_sha256": _sha256(run_dir / "dense" / "fused.ply.vis"),
        },
        "grid": {
            "shape": [int(shape[0]), int(shape[1])],
            "geotransform": list(transform),
            "cell_size_m": cell_m,
        },
        "bands": [definition["name"] for definition in EVIDENCE_BANDS],
        "image_index_order": image_names,
        "view_count_source": view_count_source,
        "assumptions": [
            "fused .vis image indices follow image_id-sorted model order",
            "triangulation/incidence use the first four listed views per point",
        ],
        "geometric_spatial_risk": geometric_risk,
        "summary": {
            "expected_cell_count": int(expected.sum()),
            "deficit_cell_count": int(deficit.sum()),
            "deficit_with_reason_count": int((deficit & (classes["reason"] > 0)).sum()),
            "reason_histogram": reason_histogram,
            "raster_bytes": raster_path.stat().st_size,
        },
    }
    sidecar_path = output_root / EVIDENCE_STORE_SIDECAR
    staging = sidecar_path.with_name(f".{sidecar_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, sidecar_path)
    finally:
        staging.unlink(missing_ok=True)
    return sidecar


def load_observation_evidence(run_dir: str | Path) -> dict[str, Any]:
    """Validate bindings and return the sidecar; stale evidence refuses to load."""

    run_dir = Path(run_dir).expanduser().resolve(strict=True)
    sidecar = json.loads((run_dir / "evidence" / EVIDENCE_STORE_SIDECAR).read_text(encoding="utf-8"))
    if sidecar.get("schema") != EVIDENCE_STORE_SCHEMA:
        raise ValueError("Unrecognized evidence store schema")
    bindings = sidecar["bindings"]
    source_manifest = json.loads((run_dir / "source_manifest.json").read_text(encoding="utf-8"))
    if source_manifest["dataset_fingerprint"] != bindings["dataset_fingerprint"]:
        raise ValueError("Evidence store is stale: dataset fingerprint changed")
    checkpoint_path = run_dir / "checkpoints" / "post_dense" / "checkpoint.json"
    if _sha256(checkpoint_path) != bindings["checkpoint_manifest_sha256"]:
        raise ValueError("Evidence store is stale: checkpoint changed")
    for artifact, key in (("dense/fused.ply", "fused_ply_sha256"), ("dense/fused.ply.vis", "fused_vis_sha256")):
        if _sha256(run_dir / artifact) != bindings[key]:
            raise ValueError(f"Evidence store is stale: {artifact} changed")
    return sidecar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--run-dir", required=True, type=Path)
    build.add_argument("--output-dir", type=Path)
    validate = commands.add_parser("validate")
    validate.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "build":
        sidecar = build_observation_evidence(args.run_dir, output_dir=args.output_dir)
        print(json.dumps(sidecar["summary"], indent=2, sort_keys=True))
        return 0
    sidecar = load_observation_evidence(args.run_dir)
    print(json.dumps({"status": "valid", **sidecar["summary"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
