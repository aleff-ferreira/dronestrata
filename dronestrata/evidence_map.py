# SPDX-License-Identifier: AGPL-3.0-or-later
"""Four-class survey evidence map composed from existing QA masks (v0).

The map is a per-cell join of artifacts the pipeline already produces — the
registered-camera footprint, direct and bounded DSM support, orthomosaic RGB
validity, and the targeted-infill plan.  It introduces no new reconstruction
evidence: every class is derivable from the recorded masks, and the deficit
split is exactly the planner's own decision (cells inside a material infill
component need new photos; other deficits follow the software/qualified path).
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np


EVIDENCE_MAP_SCHEMA = "dronestrata.evidence-map/v0"
CLASS_NONE = 0
CLASS_SUPPORTED = 1
CLASS_QUALIFIED = 2
CLASS_SOFTWARE_PATH = 3
CLASS_NEEDS_NEW_PHOTOS = 4

EVIDENCE_CLASS_LEGEND: dict[str, dict[str, Any]] = {
    "supported": {
        "value": CLASS_SUPPORTED,
        "color_rgba": [46, 160, 67, 170],
        "meaning": "Direct dense-reconstruction support with rendered source imagery",
    },
    "qualified": {
        "value": CLASS_QUALIFIED,
        "color_rgba": [212, 153, 34, 170],
        "meaning": "Bounded distance-labelled fill only; usable but qualified",
    },
    "software_path": {
        "value": CLASS_SOFTWARE_PATH,
        "color_rgba": [58, 124, 220, 170],
        "meaning": "Missing evidence not targeted by the field plan; software recovery or qualification applies",
    },
    "needs_new_photos": {
        "value": CLASS_NEEDS_NEW_PHOTOS,
        "color_rgba": [203, 60, 51, 170],
        "meaning": "Missing evidence inside a material targeted-infill component; field acquisition planned",
    },
}


def nearest_resample_bool(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour index resample of a boolean mask onto a target grid."""

    source = np.asarray(mask, dtype=bool)
    if source.shape == tuple(shape):
        return source
    rows = np.clip(
        (np.arange(shape[0], dtype=np.float64) + 0.5) * source.shape[0] / shape[0],
        0,
        source.shape[0] - 1,
    ).astype(np.intp)
    cols = np.clip(
        (np.arange(shape[1], dtype=np.float64) + 0.5) * source.shape[1] / shape[1],
        0,
        source.shape[1] - 1,
    ).astype(np.intp)
    return source[np.ix_(rows, cols)]


def compose_evidence_classes(
    expected: np.ndarray,
    raw_support: np.ndarray,
    bounded_support: np.ndarray,
    rgb_valid: np.ndarray,
    *,
    infill_component_pixel_bounds: Sequence[Sequence[int]] = (),
) -> np.ndarray:
    """Classify every expected cell by the strongest evidence it carries."""

    domain = np.asarray(expected, dtype=bool)
    if domain.ndim != 2 or domain.size == 0:
        raise ValueError("The expected-footprint mask must be a non-empty 2D grid")
    raw = nearest_resample_bool(raw_support, domain.shape)
    bounded = nearest_resample_bool(bounded_support, domain.shape)
    rgb = nearest_resample_bool(rgb_valid, domain.shape)

    classes = np.zeros(domain.shape, dtype=np.uint8)
    supported = domain & raw & rgb
    qualified = domain & bounded & rgb & ~supported
    deficit = domain & ~supported & ~qualified
    classes[supported] = CLASS_SUPPORTED
    classes[qualified] = CLASS_QUALIFIED
    classes[deficit] = CLASS_SOFTWARE_PATH
    for bounds in infill_component_pixel_bounds:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            continue
        col_min, row_min, col_max, row_max = (int(value) for value in bounds)
        row_lo = max(0, min(row_min, domain.shape[0]))
        row_hi = max(0, min(row_max, domain.shape[0]))
        col_lo = max(0, min(col_min, domain.shape[1]))
        col_hi = max(0, min(col_max, domain.shape[1]))
        window = classes[row_lo:row_hi, col_lo:col_hi]
        window[window == CLASS_SOFTWARE_PATH] = CLASS_NEEDS_NEW_PHOTOS
    return classes


def summarize_evidence_classes(classes: np.ndarray) -> dict[str, Any]:
    grid = np.asarray(classes, dtype=np.uint8)
    expected_count = int((grid != CLASS_NONE).sum())
    counts = {
        name: int((grid == spec["value"]).sum())
        for name, spec in EVIDENCE_CLASS_LEGEND.items()
    }
    fractions = {
        name: (count / expected_count if expected_count else 0.0)
        for name, count in counts.items()
    }
    return {
        "schema": EVIDENCE_MAP_SCHEMA,
        "expected_cell_count": expected_count,
        "class_cell_counts": counts,
        "class_fractions_of_expected": fractions,
        "legend": EVIDENCE_CLASS_LEGEND,
    }


def render_evidence_rgba(classes: np.ndarray) -> np.ndarray:
    grid = np.asarray(classes, dtype=np.uint8)
    rgba = np.zeros((*grid.shape, 4), dtype=np.uint8)
    for spec in EVIDENCE_CLASS_LEGEND.values():
        rgba[grid == spec["value"]] = np.asarray(spec["color_rgba"], dtype=np.uint8)
    return rgba


def _read_bool_mask(gdal: Any, path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        return None
    values = dataset.GetRasterBand(1).ReadAsArray()
    dataset = None
    return np.asarray(values) > 0


def write_evidence_map(debug_dir: str | Path, *, max_dimension_px: int = 1600) -> dict[str, Any]:
    """Compose and persist the v0 evidence map from a run's debug artifacts.

    Returns the summary document (also written to ``evidence_map_v0.json``).
    Missing inputs produce a skipped summary rather than an exception: the map
    is a derived visualization and must never fail a build on its own.
    """

    from osgeo import gdal

    gdal.UseExceptions()
    debug_dir = Path(debug_dir)
    sources = {
        "expected": "dsm_expected_footprint.tif",
        "raw_support": "dsm_raw_support.tif",
        "bounded_support": "dsm_bounded_support.tif",
        "rgb_valid": "rgb_validity.tif",
    }
    masks: dict[str, np.ndarray] = {}
    for key, name in sources.items():
        mask = _read_bool_mask(gdal, debug_dir / name)
        if mask is None:
            return {
                "schema": EVIDENCE_MAP_SCHEMA,
                "status": "skipped",
                "reason": f"missing_input:{name}",
            }
        masks[key] = mask

    component_bounds: list[list[int]] = []
    plan_path = debug_dir / "targeted_infill_plan.json"
    if plan_path.is_file():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            component_bounds = [
                component["pixel_bounds"]
                for component in plan.get("components") or []
                if isinstance(component, dict) and component.get("pixel_bounds")
            ]
        except (OSError, json.JSONDecodeError, KeyError):
            component_bounds = []

    classes = compose_evidence_classes(
        masks["expected"],
        masks["raw_support"],
        masks["bounded_support"],
        masks["rgb_valid"],
        infill_component_pixel_bounds=component_bounds,
    )
    summary = summarize_evidence_classes(classes)
    stride = max(1, int(np.ceil(max(classes.shape) / max_dimension_px)))
    rgba = render_evidence_rgba(classes[::stride, ::stride])

    png_path = debug_dir / "evidence_map_v0.png"
    memory = gdal.GetDriverByName("MEM").Create("", rgba.shape[1], rgba.shape[0], 4, gdal.GDT_Byte)
    for channel, interpretation in enumerate(
        (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand, gdal.GCI_AlphaBand)
    ):
        band = memory.GetRasterBand(channel + 1)
        band.WriteArray(rgba[:, :, channel])
        band.SetColorInterpretation(interpretation)
    gdal.GetDriverByName("PNG").CreateCopy(str(png_path), memory)
    memory = None

    summary.update({
        "status": "rendered",
        "png_name": png_path.name,
        "downsample_factor": stride,
        "dimensions_px": [int(rgba.shape[1]), int(rgba.shape[0])],
        "infill_component_count": len(component_bounds),
        "sources": sources,
    })
    json_path = debug_dir / "evidence_map_v0.json"
    staging = json_path.with_name(f".{json_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, json_path)
    finally:
        staging.unlink(missing_ok=True)
    return summary
