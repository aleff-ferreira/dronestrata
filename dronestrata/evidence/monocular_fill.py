# SPDX-License-Identifier: AGPL-3.0-or-later
"""Monocular metric-depth fill for cells no stereo ray ever reached.

This is the last-resort evidence class. A single-view depth model cannot
measure a surface — it *predicts* one — so every cell it contributes is
marked as such, capped at the qualified tier, and can never displace direct
or bounded support.

The metric scale is self-calibrating and fail-closed: a relative-depth map is
only usable once it has been fitted (scale and shift) against the run's own
trusted DSM support inside the same photo's footprint. A photo that overlaps
no supported cell has nothing to calibrate against, so it contributes
nothing — no external DEM, no assumed flying height, no invented scale. In
practice that confines fill to the neighbourhood of measured geometry, which
is the only place a monocular prediction is defensible at all.

Licensing: the reference model is Depth Anything V2 **Small** (Apache-2.0);
the Base/Large/Giant variants are CC-BY-NC and must not ship.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..paths import MANAGED_TOOLS_ROOT


MONOCULAR_FILL_SCHEMA = "dronestrata.monocular-fill/v1"
MONOCULAR_METHOD_VERSION = "2026-07-19.1"

# Minimum trusted cells a photo must overlap before its relative depth may be
# converted to metres. Below this the fit is noise.
MINIMUM_ANCHOR_CELLS = 200
# A fit whose residual exceeds this fraction of the scene's depth range is not
# describing the same surface; reject rather than fill with a bad scale.
MAXIMUM_RELATIVE_RESIDUAL = 0.15
# Explained variance is the criterion that cannot be gamed. Residual-over-range
# passed a NO-SKILL fit on real canopy (R^2 = 0.004): depth range is dominated
# by the perspective ramp, so a model predicting a constant still looked
# "close". A fill must explain at least half the measured depth variance or it
# is noise wearing the costume of evidence.
MINIMUM_EXPLAINED_VARIANCE = 0.5


def fit_metric_scale(
    relative_depth: np.ndarray,
    anchor_metric_depth: np.ndarray,
    anchor_mask: np.ndarray,
    *,
    minimum_anchor_cells: int = MINIMUM_ANCHOR_CELLS,
    maximum_relative_residual: float = MAXIMUM_RELATIVE_RESIDUAL,
    minimum_explained_variance: float = MINIMUM_EXPLAINED_VARIANCE,
) -> dict[str, Any]:
    """Fit ``metric ≈ scale * relative + shift`` against trusted geometry.

    Returns a record whose ``usable`` flag is the gate: it is False whenever
    there is too little anchor evidence, the fit is degenerate, or the
    residual shows the prediction does not describe the measured surface.
    """

    relative = np.asarray(relative_depth, dtype=np.float64)
    anchor = np.asarray(anchor_metric_depth, dtype=np.float64)
    mask = np.asarray(anchor_mask, dtype=bool)
    if relative.shape != anchor.shape or relative.shape != mask.shape:
        raise ValueError("Relative depth, anchor depth and anchor mask must share one grid")

    valid = mask & np.isfinite(relative) & np.isfinite(anchor)
    count = int(valid.sum())
    record: dict[str, Any] = {
        "schema": MONOCULAR_FILL_SCHEMA,
        "method_version": MONOCULAR_METHOD_VERSION,
        "anchor_cell_count": count,
        "minimum_anchor_cells": int(minimum_anchor_cells),
        "usable": False,
    }
    if count < int(minimum_anchor_cells):
        record["reason"] = "insufficient_anchor_overlap"
        return record

    x = relative[valid]
    y = anchor[valid]
    if float(np.ptp(x)) <= 1e-9:
        record["reason"] = "degenerate_relative_depth"
        return record

    scale, shift = np.polyfit(x, y, 1)
    residual = y - (scale * x + shift)
    depth_range = float(np.ptp(y))
    rms = float(np.sqrt(np.mean(residual**2)))
    relative_residual = rms / depth_range if depth_range > 1e-9 else float("inf")
    variance = float(np.var(y))
    explained = 1.0 - float(np.var(residual)) / variance if variance > 1e-12 else 0.0
    record.update({
        "scale": float(scale),
        "shift": float(shift),
        "residual_rms_m": rms,
        "anchor_depth_range_m": depth_range,
        "anchor_depth_std_m": float(np.std(y)),
        "relative_residual": relative_residual,
        "maximum_relative_residual": float(maximum_relative_residual),
        "explained_variance": explained,
        "minimum_explained_variance": float(minimum_explained_variance),
    })
    if not np.isfinite(scale) or not np.isfinite(shift) or scale <= 0:
        record["reason"] = "degenerate_fit"
        return record
    if explained < float(minimum_explained_variance):
        record["reason"] = "prediction_explains_no_measured_relief"
        return record
    if relative_residual > float(maximum_relative_residual):
        record["reason"] = "fit_does_not_describe_measured_surface"
        return record
    record["usable"] = True
    return record


def apply_metric_scale(relative_depth: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    """Convert a relative-depth map to metres using an accepted fit."""

    if not fit.get("usable"):
        raise ValueError("Refusing to scale depth with a rejected fit")
    return float(fit["scale"]) * np.asarray(relative_depth, dtype=np.float64) + float(fit["shift"])


def compose_monocular_fill(
    *,
    expected: np.ndarray,
    direct_support: np.ndarray,
    bounded_support: np.ndarray,
    candidate_depth: np.ndarray,
    candidate_valid: np.ndarray,
) -> dict[str, Any]:
    """Admit monocular depth only where no measured evidence exists.

    Direct and bounded support are untouchable: the fill mask is the strict
    complement of every measured class inside the expected footprint.
    """

    domain = np.asarray(expected, dtype=bool)
    direct = np.asarray(direct_support, dtype=bool)
    bounded = np.asarray(bounded_support, dtype=bool)
    valid = np.asarray(candidate_valid, dtype=bool)
    depth = np.asarray(candidate_depth, dtype=np.float64)
    for name, grid in (
        ("direct_support", direct), ("bounded_support", bounded),
        ("candidate_valid", valid), ("candidate_depth", depth),
    ):
        if grid.shape != domain.shape:
            raise ValueError(f"{name} does not match the expected-footprint grid")

    measured = direct | bounded
    fill = domain & ~measured & valid & np.isfinite(depth)
    surface = np.where(fill, depth, np.nan)
    expected_count = int(domain.sum())
    return {
        "schema": MONOCULAR_FILL_SCHEMA,
        "method_version": MONOCULAR_METHOD_VERSION,
        "fill_mask": fill,
        "fill_surface_m": surface,
        "summary": {
            "expected_cell_count": expected_count,
            "measured_cell_count": int((domain & measured).sum()),
            "filled_cell_count": int(fill.sum()),
            "filled_fraction_of_expected": (
                float(fill.sum() / expected_count) if expected_count else 0.0
            ),
            "still_unresolved_cell_count": int((domain & ~measured & ~fill).sum()),
        },
        "guarantees": [
            "Monocular cells never overwrite direct or bounded support.",
            "Every filled cell is predicted, not measured, and caps the product at the qualified tier.",
            "Photos without trusted anchor overlap contribute nothing (no assumed scale).",
        ],
    }


# ── Model layer ─────────────────────────────────────────────────────────────

DEPTH_ENV = MANAGED_TOOLS_ROOT / "env_depth"
# Apache-2.0. The Base/Large/Giant Depth Anything V2 weights are CC-BY-NC and
# must never be shipped in a commercial configuration.
DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def depth_model_available() -> dict[str, Any]:
    """Whether the managed depth environment is installed and usable."""

    reasons = []
    if not (DEPTH_ENV / "bin" / "python").exists():
        reasons.append("env_depth missing")
    return {"available": not reasons, "reasons": reasons, "model": DEFAULT_DEPTH_MODEL}


_RELATIVE_DEPTH_SCRIPT = """
import json, sys
import numpy as np
from PIL import Image
import torch
from transformers import pipeline

image_path, output_path, model_id = sys.argv[1], sys.argv[2], sys.argv[3]
estimator = pipeline("depth-estimation", model=model_id, device=-1)
image = Image.open(image_path).convert("RGB")
result = estimator(image)
# This transformers release returns a depth-like map (large = far), verified
# against measured geometry: inverting it here produced a negative fit scale,
# which the fail-closed check rejected. Emit the model output unchanged and
# let the affine fit against trusted points carry the units.
raw = np.asarray(result["predicted_depth"], dtype=np.float32)
if raw.ndim == 3:
    raw = raw[0]
np.save(output_path, raw)
print(json.dumps({"height": int(raw.shape[0]), "width": int(raw.shape[1])}))
"""


def estimate_relative_depth(
    image_path: str | Path,
    output_npy: str | Path,
    *,
    model_id: str = DEFAULT_DEPTH_MODEL,
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Run the managed depth model on one photo, returning relative depth.

    The result is *relative* by construction; it is unusable until
    :func:`fit_metric_scale` anchors it to measured geometry.
    """

    availability = depth_model_available()
    if not availability["available"]:
        return {"status": "unavailable", "reasons": availability["reasons"]}
    completed = subprocess.run(
        [
            str(DEPTH_ENV / "bin" / "python"), "-c", _RELATIVE_DEPTH_SCRIPT,
            str(image_path), str(output_npy), model_id,
        ],
        capture_output=True, text=True, timeout=timeout_s, check=False,
    )
    if completed.returncode != 0:
        return {
            "status": "failed",
            "error": (completed.stderr or "").strip()[-400:],
        }
    return {
        "status": "completed",
        "model": model_id,
        "relative_depth_path": str(output_npy),
        "scale_state": "relative_only_requires_metric_anchor",
    }


def sample_anchor_pairs(
    points_xyz: np.ndarray,
    *,
    rotation: np.ndarray,
    center: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    relative_depth: np.ndarray,
    image_width: int,
    image_height: int,
) -> dict[str, np.ndarray]:
    """Pair trusted 3D points with the photo's relative depth at their pixels.

    Points are projected with the run's own accepted camera solution, so the
    metric side of the pair is measured geometry, never an assumption. Only
    points in front of the camera and inside the frame are returned.
    """

    points = np.asarray(points_xyz, dtype=np.float64)
    relative = np.asarray(relative_depth, dtype=np.float64)
    camera_points = (np.asarray(rotation, dtype=np.float64) @ (points - np.asarray(center)).T).T
    z = camera_points[:, 2]
    in_front = z > 1e-6
    u = np.full(len(points), -1.0)
    v = np.full(len(points), -1.0)
    u[in_front] = fx * camera_points[in_front, 0] / z[in_front] + cx
    v[in_front] = fy * camera_points[in_front, 1] / z[in_front] + cy
    inside = in_front & (u >= 0) & (v >= 0) & (u < image_width) & (v < image_height)

    # Relative depth is predicted at the model's own resolution; index it in
    # normalized coordinates so any inference size pairs with the full frame.
    rows = np.clip(
        (v[inside] / image_height * relative.shape[0]).astype(np.intp), 0, relative.shape[0] - 1
    )
    cols = np.clip(
        (u[inside] / image_width * relative.shape[1]).astype(np.intp), 0, relative.shape[1] - 1
    )
    return {
        "relative": relative[rows, cols],
        "metric": z[inside],
        "pixel_row": rows,
        "pixel_col": cols,
        "projected_point_count": int(inside.sum()),
    }


def fit_metric_scale_from_pairs(
    pairs: dict[str, np.ndarray],
    *,
    minimum_anchor_cells: int = MINIMUM_ANCHOR_CELLS,
    maximum_relative_residual: float = MAXIMUM_RELATIVE_RESIDUAL,
    minimum_explained_variance: float = MINIMUM_EXPLAINED_VARIANCE,
) -> dict[str, Any]:
    """Fit relative→metric depth from projected anchor pairs (fail-closed)."""

    relative = np.asarray(pairs["relative"], dtype=np.float64)
    metric = np.asarray(pairs["metric"], dtype=np.float64)
    mask = np.isfinite(relative) & np.isfinite(metric)
    return fit_metric_scale(
        relative[mask][None, :],
        metric[mask][None, :],
        np.ones((1, int(mask.sum())), dtype=bool),
        minimum_anchor_cells=minimum_anchor_cells,
        maximum_relative_residual=maximum_relative_residual,
        minimum_explained_variance=minimum_explained_variance,
    )
