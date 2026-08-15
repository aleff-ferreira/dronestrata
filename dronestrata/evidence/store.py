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
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import count_views_on_grid, load_text_model
from .reasons import classify_reasons, steep_neighbor_mask
from .schema import (
    EVIDENCE_BANDS,
    EVIDENCE_CONTRACT_REVISION,
    EVIDENCE_STORE_RASTER,
    EVIDENCE_STORE_SCHEMA,
    EVIDENCE_STORE_SIDECAR,
    NO_SOURCE,
    MULTISCALE_EVIDENCE_RASTER,
    MULTISCALE_EVIDENCE_SCHEMA,
    MULTISCALE_EVIDENCE_SIDECAR,
    REASON_LEGEND,
)
from .vis import read_fused_points, read_fused_visibility


BUILDER_VERSION = "2026-08-14.1"


def _nearest_resample(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if values.shape == shape:
        return values
    rows = np.clip(
        ((np.arange(shape[0]) + 0.5) * values.shape[0] / shape[0]).astype(np.intp),
        0,
        values.shape[0] - 1,
    )
    cols = np.clip(
        ((np.arange(shape[1]) + 0.5) * values.shape[1] / shape[1]).astype(np.intp),
        0,
        values.shape[1] - 1,
    )
    return values[np.ix_(rows, cols)]


def _assert_grid_compatible(
    *,
    name: str,
    source_shape: tuple[int, int],
    source_transform: tuple[float, ...],
    target_shape: tuple[int, int],
    target_transform: tuple[float, ...],
) -> None:
    """Refuse a raster that ``_nearest_resample`` cannot legally resample.

    ``_nearest_resample`` maps cell centres by pure shape ratio, which is a
    correct resampling only when both grids are axis-aligned and describe the
    same ground rectangle.  Co-registration is otherwise an assumption, and a
    silently mis-registered winner raster would attribute one cell's texture
    provenance to another cell's geometry.

    "Same rectangle" is judged to one pixel of the coarser grid: the ortho
    canvas is sized ``ceil(dsm_extent / res)`` over the DSM bounds, so a
    winner-id raster legitimately overshoots the DSM extent by up to one ortho
    pixel whenever ``dsm_cell / res`` is not an exact integer in floating
    point.  Ratio-mapped centres then drift by less than one source pixel
    across the whole grid, which nearest-neighbour cannot distinguish anyway.
    """

    cell_x = abs(float(target_transform[1]))
    cell_y = abs(float(target_transform[5]))
    source_cell_x = abs(float(source_transform[1]))
    source_cell_y = abs(float(source_transform[5]))
    if not (cell_x > 0.0 and cell_y > 0.0):
        raise ValueError("Evidence grid has a degenerate pixel size")
    if not (source_cell_x > 0.0 and source_cell_y > 0.0):
        raise ValueError(f"{name} raster has a degenerate pixel size")
    if any(abs(float(value)) > 1e-9 for value in (source_transform[2], source_transform[4], target_transform[2], target_transform[4])):
        raise ValueError(f"{name} co-registration requires axis-aligned grids (rotated geotransform)")
    if abs(float(source_transform[0]) - float(target_transform[0])) > 1e-6 * cell_x or abs(
        float(source_transform[3]) - float(target_transform[3])
    ) > 1e-6 * cell_y:
        raise ValueError(f"{name} raster origin does not match the evidence grid origin")
    source_width = source_cell_x * source_shape[1]
    source_height = source_cell_y * source_shape[0]
    target_width = cell_x * target_shape[1]
    target_height = cell_y * target_shape[0]
    width_tolerance = max(source_cell_x, cell_x) + 1e-6 * target_width
    height_tolerance = max(source_cell_y, cell_y) + 1e-6 * target_height
    if abs(source_width - target_width) > width_tolerance or abs(source_height - target_height) > height_tolerance:
        raise ValueError(f"{name} raster extent does not match the evidence grid extent")
    if float(source_transform[1]) * float(target_transform[1]) <= 0 or float(source_transform[5]) * float(target_transform[5]) <= 0:
        raise ValueError(f"{name} raster axes are oriented against the evidence grid")


def _finite_summary(values: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    selected = np.asarray(values, dtype=np.float64)[valid & np.isfinite(values)]
    if selected.size == 0:
        return {"status": "not_observed", "cell_count": 0}
    return {
        "status": "calibrated_plan_gsd_conditioned_on_measured_visibility",
        "cell_count": int(selected.size),
        "minimum": float(selected.min()),
        "median": float(np.median(selected)),
        "p90": float(np.percentile(selected, 90)),
        "maximum": float(selected.max()),
    }


def _build_multiscale_evidence(
    *,
    gdal: Any,
    run_dir: Path,
    output_root: Path,
    shape: tuple[int, int],
    transform: tuple[float, ...],
    projection: str,
    expected: np.ndarray,
    image_names: list[str],
    unique_cell_image_pairs: np.ndarray,
    tri_cells: np.ndarray,
) -> dict[str, Any] | None:
    """Write actual per-cell level/GSD/view provenance for hierarchical runs.

    Registration dropout is disclosed, not fatal.  Evidence building is
    mandatory for hierarchical runs and runs *before* the overridable
    partial-registration QA gate, so refusing here on a single bound capture
    that failed to register would kill the run and starve the adaptive add-back
    loop of the exact deficit evidence it needs to plan the fix.  Bound images
    missing from the registered model are therefore tolerated: evidence is
    built over the registered subset and the shortfall is recorded verbatim.
    The opposite direction stays fatal — a model image absent from the capture
    binding is unbound imagery, i.e. tamper, not dropout.

    The sidecar block written for that disclosure is exactly::

        "registration_dropout": {
            "present": bool,             # dropped_image_count > 0
            "bound_image_count": int,    # images in the capture binding
            "registered_image_count": int,  # images in the exported model
            "dropped_image_count": int,  # bound but not registered
            "dropped_fraction": float,   # dropped/bound, 0.0 when bound == 0
            "dropped_filenames": [str],  # complete, sorted; len == dropped_image_count
            "evidence_scope": "registered_subset_of_bound_capture",
        }

    ``present`` is the fact the tier derivation consumes as
    ``capture_registration_dropout`` (caps the claim at ``qualified_fallback``;
    it narrows the claim and never alters acceptance).
    """

    binding_path = run_dir / "QA" / "acquisition_binding.json"
    levels_path = run_dir / "QA" / "acquisition_levels.json"
    manifest_path = run_dir / "QA" / "acquisition_manifest.json"
    if not any(path.is_file() for path in (binding_path, levels_path, manifest_path)):
        return None
    if not all(path.is_file() for path in (binding_path, levels_path, manifest_path)):
        raise ValueError("Multiscale evidence inputs are incomplete")
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    level_binding = json.loads(levels_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {
        str(item["filename"]): item
        for item in level_binding.get("images") or []
        if isinstance(item, dict) and item.get("filename")
    }
    unbound = sorted(set(image_names).difference(records))
    if unbound:
        raise ValueError(
            "Registered model contains images absent from the acquisition binding "
            f"(unbound={unbound[:5]}, unbound_count={len(unbound)})"
        )
    dropped_filenames = sorted(set(records).difference(image_names))
    bound_image_count = len(records)
    registration_dropout: dict[str, Any] = {
        "present": bool(dropped_filenames),
        "bound_image_count": bound_image_count,
        "registered_image_count": len(image_names),
        "dropped_image_count": len(dropped_filenames),
        "dropped_fraction": (
            float(len(dropped_filenames)) / float(bound_image_count) if bound_image_count else 0.0
        ),
        "dropped_filenames": dropped_filenames,
        "evidence_scope": "registered_subset_of_bound_capture",
    }
    levels = sorted(
        (dict(level) for level in manifest.get("levels") or []),
        key=lambda level: int(level["level_index"]),
    )
    if not levels:
        raise ValueError("Multiscale evidence has no acquisition levels")
    level_ids = [str(level["level_id"]) for level in levels]
    image_level = np.asarray([int(records[name]["level_index"]) for name in image_names], dtype=np.int16)
    image_gsd = np.asarray([float(records[name]["effective_gsd_cm_px"]) for name in image_names], dtype=np.float64)
    image_independent = np.asarray([
        bool(records[name].get("counts_as_independent_observation"))
        and str(records[name].get("geometry_source")) == "measured"
        for name in image_names
    ])
    if not image_independent.all():
        # Non-measured records remain in the model only as pair proposals. They
        # are explicitly removed from every support/GSD aggregation below.
        pass

    flat_size = shape[0] * shape[1]
    level_views = np.zeros((len(levels), flat_size), dtype=np.uint16)
    pairs = np.asarray(unique_cell_image_pairs, dtype=np.int64)
    if pairs.size:
        valid = (
            (pairs[:, 0] >= 0)
            & (pairs[:, 0] < flat_size)
            & (pairs[:, 1] >= 0)
            & (pairs[:, 1] < len(image_names))
        )
        pairs = pairs[valid]
        pairs = pairs[image_independent[pairs[:, 1]]]
        pairs = np.unique(pairs, axis=0)
    for level_index in range(len(levels)):
        selected = pairs[image_level[pairs[:, 1]] == level_index] if pairs.size else np.empty((0, 2), dtype=np.int64)
        if selected.size:
            np.add.at(level_views[level_index], selected[:, 0], 1)

    geometry_level = np.full(flat_size, -1.0, dtype=np.float32)
    geometry_gsd = np.full(flat_size, np.nan, dtype=np.float32)
    if pairs.size:
        # Second-finest measured ray per cell, ordered by GSD then image index.
        # Vectorized because the pair count scales with fused points times views:
        # a Python sort over tuples costs seconds and gigabytes at tens of
        # millions of pairs.  Same first/second-occurrence pattern as the
        # source-id segment ranking in build_observation_evidence.
        cell_index = pairs[:, 0]
        image_of_pair = pairs[:, 1]
        order = np.lexsort((image_of_pair, image_gsd[image_of_pair], cell_index))
        ordered_cells = cell_index[order]
        ordered_images = image_of_pair[order]
        first_in_cell = np.empty(ordered_cells.shape, dtype=bool)
        first_in_cell[0] = True
        np.not_equal(ordered_cells[1:], ordered_cells[:-1], out=first_in_cell[1:])
        second_in_cell = np.zeros(ordered_cells.shape, dtype=bool)
        second_in_cell[1:] = first_in_cell[:-1] & ~first_in_cell[1:]
        second_cells = ordered_cells[second_in_cell]
        second_images = ordered_images[second_in_cell]
        geometry_gsd[second_cells] = image_gsd[second_images].astype(np.float32)
        geometry_level[second_cells] = image_level[second_images].astype(np.float32)

    fine_level_index = len(levels) - 1
    has_fine = level_views[fine_level_index] > 0
    has_geometry = np.isfinite(geometry_gsd)
    try:
        target_gsd = float(manifest["request"]["target_gsd_cm_px"])
        geometry_gsd_factor = float(manifest["criteria"]["geometry_gsd_factor"])
        minimum_angle = float(manifest["criteria"]["minimum_triangulation_angle_deg"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Multiscale manifest has no valid requested-tier geometry criteria") from exc
    if not all(math.isfinite(value) for value in (target_gsd, geometry_gsd_factor, minimum_angle)):
        raise ValueError("Multiscale requested-tier geometry criteria are non-finite")
    angle = np.asarray(tri_cells, dtype=np.float64).reshape(-1)
    fine_authoritative = (
        has_geometry
        & has_fine
        & (geometry_gsd <= geometry_gsd_factor * target_gsd + 1e-9)
        & (angle + 1e-9 >= minimum_angle)
    )
    geometry_source = np.zeros(flat_size, dtype=np.float32)
    geometry_source[fine_authoritative] = 1.0
    geometry_source[has_geometry & ~fine_authoritative] = 2.0
    cross_scale = np.count_nonzero(level_views > 0, axis=0).astype(np.float32)

    texture_level = np.full(flat_size, -1.0, dtype=np.float32)
    texture_source = np.zeros(flat_size, dtype=np.float32)
    texture_gsd = np.full(flat_size, np.nan, dtype=np.float32)
    winner_path = run_dir / "ortho_debug" / "winner_id.tif"
    winner_mapping_path = run_dir / "ortho_debug" / "winner_id_mapping.json"
    if winner_path.is_file() and winner_mapping_path.is_file():
        winner_values, winner_transform, _winner_projection = _read_mask(gdal, winner_path)
        _assert_grid_compatible(
            name="Orthomosaic winner-id",
            source_shape=(int(np.asarray(winner_values).shape[0]), int(np.asarray(winner_values).shape[1])),
            source_transform=winner_transform,
            target_shape=shape,
            target_transform=transform,
        )
        winner = _nearest_resample(np.asarray(winner_values), shape)
        mapping_doc = json.loads(winner_mapping_path.read_text(encoding="utf-8"))
        winner_to_name = {
            int(item["winner_id"]): str(item["name"])
            for item in mapping_doc.get("images") or []
            if isinstance(item, dict) and item.get("winner_id") is not None and item.get("name")
        }
        for winner_id, name in winner_to_name.items():
            record = records.get(name)
            if record is None or not (
                record.get("counts_as_independent_observation") is True
                and str(record.get("geometry_source")) == "measured"
            ):
                continue
            selected = (winner.reshape(-1) == winner_id) & has_geometry
            level_index = int(record["level_index"])
            texture_level[selected] = float(level_index)
            texture_gsd[selected] = float(record["effective_gsd_cm_px"])
            texture_source[selected] = 1.0 if level_index == fine_level_index else 2.0

    uncertainty = np.full(flat_size, np.nan, dtype=np.float32)
    valid_uncertainty = has_geometry & (angle > 0)
    uncertainty[valid_uncertainty] = (
        geometry_gsd[valid_uncertainty]
        / np.maximum(0.05, np.sin(np.radians(angle[valid_uncertainty])))
    ).astype(np.float32)

    band_arrays: list[np.ndarray] = [
        texture_level,
        geometry_level,
        geometry_source,
        texture_source,
        texture_gsd,
        geometry_gsd,
        uncertainty,
        cross_scale,
    ]
    band_definitions: list[dict[str, str]] = [
        {"name": "texture_acquisition_level", "unit": "level_index; -1=none"},
        {"name": "geometry_limiting_level", "unit": "level_index; -1=none"},
        {"name": "geometry_source", "unit": "0=none,1=fine_measured,2=coarse_measured_fallback"},
        {"name": "texture_source", "unit": "0=none,1=detail_measured,2=overview_measured"},
        {"name": "effective_texture_gsd_cm_px", "unit": "centimetre/pixel"},
        {"name": "effective_geometry_gsd_cm_px", "unit": "centimetre/pixel; second-finest measured ray"},
        {"name": "surface_uncertainty_proxy_cm", "unit": "effective_geometry_gsd/sin(max_ray_angle)"},
        {"name": "cross_scale_level_count", "unit": "count"},
    ]
    for level_index, level_id in enumerate(level_ids):
        band_arrays.append(level_views[level_index].astype(np.float32))
        band_definitions.append({"name": f"view_count_{level_id}", "unit": "independent measured view count"})
    bands = np.stack([array.reshape(shape).astype(np.float32) for array in band_arrays])
    nodata = -9999.0
    bands[4][~np.isfinite(bands[4])] = nodata
    bands[5][~np.isfinite(bands[5])] = nodata
    bands[6][~np.isfinite(bands[6])] = nodata

    raster_path = output_root / MULTISCALE_EVIDENCE_RASTER
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(raster_path),
        shape[1],
        shape[0],
        len(bands),
        gdal.GDT_Float32,
        options=["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES"],
    )
    if dataset is None:
        raise RuntimeError("GDAL could not create multiscale evidence raster")
    dataset.SetGeoTransform(transform)
    dataset.SetProjection(projection)
    dataset.SetMetadataItem("DRONESTRATA_SCHEMA", MULTISCALE_EVIDENCE_SCHEMA)
    dataset.SetMetadataItem("DRONESTRATA_MANIFEST_SHA256", str(binding["manifest_sha256"]))
    for index, definition in enumerate(band_definitions, 1):
        band = dataset.GetRasterBand(index)
        band.WriteArray(bands[index - 1])
        band.SetDescription(definition["name"])
        band.SetNoDataValue(nodata)
    dataset.FlushCache()
    dataset = None

    expected_flat = expected.reshape(-1)
    geometry_valid = expected_flat & has_geometry
    texture_valid = expected_flat & np.isfinite(texture_gsd)
    # Measured texture inversion: cells the orthomosaic textured from an
    # overview/bridge winner even though a detail-level image actually saw them.
    # The plan's ortho source-priority rule was deliberately replaced by
    # disclosure, so the disclosure has to be measurable rather than rhetorical.
    textured = expected_flat & (texture_source > 0)
    inverted = textured & (texture_source == 2) & has_fine
    textured_cell_count = int(textured.sum())
    inverted_cell_count = int(inverted.sum())
    texture_inversion_fraction = (
        float(inverted_cell_count) / float(textured_cell_count) if textured_cell_count else 0.0
    )
    summary: dict[str, Any] = {
        "schema": MULTISCALE_EVIDENCE_SCHEMA,
        "builder_version": BUILDER_VERSION,
        "contract_revision": EVIDENCE_CONTRACT_REVISION,
        "registration_dropout": registration_dropout,
        "manifest_sha256": binding["manifest_sha256"],
        "binding_sha256": binding["integrity"]["sha256"],
        "raster": str(raster_path),
        "raster_sha256": _sha256(raster_path),
        "bands": band_definitions,
        "level_ids": level_ids,
        "geometry_source_legend": {
            "0": "none",
            "1": "fine-supported measured rays meeting requested-tier GSD and angle criteria",
            "2": "measured geometry outside fine requested-tier support (explicitly qualified fallback)",
        },
        "requested_tier_geometry_criteria": {
            "target_gsd_cm_px": target_gsd,
            "geometry_gsd_factor": geometry_gsd_factor,
            "minimum_triangulation_angle_deg": minimum_angle,
        },
        "gsd_basis": (
            "camera calibration and bound planned altitude, selected by actual fused visibility and actual "
            "orthomosaic winner; it is an effective-resolution estimate, not checkpoint ground truth"
        ),
        "texture_source_legend": {
            "0": "none",
            "1": "detail-level measured winner",
            "2": "overview/bridge measured winner through accepted geometry",
        },
        "measured_texture_inversion_fraction": texture_inversion_fraction,
        "texture_inversion": {
            "definition": (
                "expected cells whose texture winner is an overview/bridge measured image while at "
                "least one detail-level image had fused visibility in the same cell"
            ),
            "cell_count": inverted_cell_count,
            "textured_cell_count": textured_cell_count,
            "fraction_of_textured_cells": texture_inversion_fraction,
        },
        "effective_texture_gsd": _finite_summary(texture_gsd, texture_valid),
        "effective_geometry_gsd": _finite_summary(geometry_gsd, geometry_valid),
        "surface_uncertainty": {
            **_finite_summary(uncertainty, expected_flat & np.isfinite(uncertainty)),
            "semantics": "geometry-resolution/ray-angle proxy; not checkpoint error",
        },
        "view_count_by_level": {
            level_id: {
                "mean": float(level_views[index][expected_flat].mean()) if expected_flat.any() else 0.0,
                "maximum": int(level_views[index][expected_flat].max()) if expected_flat.any() else 0,
                "supported_fraction": float((level_views[index][expected_flat] > 0).mean()) if expected_flat.any() else 0.0,
            }
            for index, level_id in enumerate(level_ids)
        },
        "fine_measured_geometry_fraction": float((geometry_source[expected_flat] == 1).mean()) if expected_flat.any() else 0.0,
        "coarse_fallback_geometry_fraction": float((geometry_source[expected_flat] == 2).mean()) if expected_flat.any() else 0.0,
        "unresolved_geometry_fraction": float((geometry_source[expected_flat] == 0).mean()) if expected_flat.any() else 0.0,
        "synthetic_observations_count_as_independent": False,
    }
    sidecar_path = output_root / MULTISCALE_EVIDENCE_SIDECAR
    staging = sidecar_path.with_name(f".{sidecar_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, sidecar_path)
    finally:
        staging.unlink(missing_ok=True)
    # Product construction reads the run-level summary before publication.
    qa_summary = run_dir / "QA" / MULTISCALE_EVIDENCE_SIDECAR
    qa_staging = qa_summary.with_name(f".{qa_summary.name}.{uuid.uuid4().hex}.tmp")
    try:
        qa_staging.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(qa_staging, qa_summary)
    finally:
        qa_staging.unlink(missing_ok=True)
    return summary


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


def _validate_fused_visibility_image_order(run_dir: Path, image_names: list[str]) -> Path:
    """Bind COLMAP ``fused.ply.vis`` indices to exact image names.

    COLMAP's MVS contract defines each visibility value as a zero-based
    position in the MVS model, rather than a reconstruction image ID.  Every
    Dronestrata dense run writes ``fusion.cfg`` from that same model.  Requiring
    its complete, ordered image list to match the exported model converts that
    external convention into an explicit, hashable run invariant.
    """

    config_path = run_dir / "dense" / "stereo" / "fusion.cfg"
    if not config_path.is_file():
        raise ValueError("Fused visibility has no fusion.cfg image-order binding")
    config_names = [
        line.strip()
        for line in config_path.read_text(encoding="utf-8", errors="strict").splitlines()
        if line.strip()
    ]
    if len(config_names) != len(set(config_names)):
        raise ValueError("fusion.cfg contains duplicate image names")
    if config_names != image_names:
        first_mismatch = next(
            (
                index
                for index, (configured, exported) in enumerate(
                    zip(config_names, image_names, strict=False)
                )
                if configured != exported
            ),
            min(len(config_names), len(image_names)),
        )
        raise ValueError(
            "Cannot bind fused visibility indices to the exported model: "
            f"fusion.cfg/model order differs at index {first_mismatch} "
            f"(configured={len(config_names)}, exported={len(image_names)})"
        )
    return config_path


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
    fusion_config_path = _validate_fused_visibility_image_order(run_dir, image_names)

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
        normals = fused["normals"]
        norm_len = np.linalg.norm(normals, axis=1)
        for slot in range(4):
            vectors, visible = directions[slot]
            ok = visible & (norm_len > 0)
            cosine = np.abs(
                np.einsum("ij,ij->i", vectors[ok], normals[ok] / norm_len[ok][:, None])
            )
            angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
            incidence[ok] = np.minimum(incidence[ok], angles)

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

    multiscale = _build_multiscale_evidence(
        gdal=gdal,
        run_dir=run_dir,
        output_root=output_root,
        shape=shape,
        transform=transform,
        projection=projection,
        expected=expected,
        image_names=image_names,
        unique_cell_image_pairs=pairs,
        tri_cells=tri_cells,
    )

    deficit = expected & ~raw_support
    reason_histogram = {
        REASON_LEGEND[code]["name"]: int((classes["reason"] == code).sum())
        for code in sorted(REASON_LEGEND)
    }
    sidecar = {
        "schema": EVIDENCE_STORE_SCHEMA,
        "builder_version": BUILDER_VERSION,
        "contract_revision": EVIDENCE_CONTRACT_REVISION,
        "run_dir": str(run_dir),
        "bindings": {
            "dataset_fingerprint": source_manifest["dataset_fingerprint"],
            "checkpoint_id": checkpoint["checkpoint_id"],
            "checkpoint_manifest_sha256": _sha256(checkpoint_path),
            "fused_ply_sha256": _sha256(run_dir / "dense" / "fused.ply"),
            "fused_vis_sha256": _sha256(run_dir / "dense" / "fused.ply.vis"),
            "fusion_config_sha256": _sha256(fusion_config_path),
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
            "triangulation/incidence use the first four listed views per point",
        ],
        "visibility_index_binding": {
            "contract": "COLMAP MVS model position",
            "source": "dense/stereo/fusion.cfg exact ordered match to exported model",
            "status": "verified",
        },
        "geometric_spatial_risk": geometric_risk,
        "summary": {
            "expected_cell_count": int(expected.sum()),
            "deficit_cell_count": int(deficit.sum()),
            "deficit_with_reason_count": int((deficit & (classes["reason"] > 0)).sum()),
            "reason_histogram": reason_histogram,
            "raster_bytes": raster_path.stat().st_size,
        },
        "multiscale": multiscale,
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
    for artifact, key in (
        ("dense/fused.ply", "fused_ply_sha256"),
        ("dense/fused.ply.vis", "fused_vis_sha256"),
        ("dense/stereo/fusion.cfg", "fusion_config_sha256"),
    ):
        expected_digest = bindings.get(key)
        if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
            raise ValueError(
                "Evidence store predates the fused-visibility image-order binding; "
                "rebuild it before use"
            )
        if _sha256(run_dir / artifact) != expected_digest:
            raise ValueError(f"Evidence store is stale: {artifact} changed")
    # In-memory only: the stored document keeps the revision it was built with,
    # while the caller also learns which builder/contract revision validated it.
    sidecar["validated_with_contract_revision"] = EVIDENCE_CONTRACT_REVISION
    sidecar.setdefault("contract_revision", "pre-revision")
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
