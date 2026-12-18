# SPDX-License-Identifier: AGPL-3.0-or-later
"""True orthorectification: project source images onto a DSM and blend a mosaic.

This replaces the old point-splatting product stage (which rasterized the dense
POINT CLOUD, colouring only cells that happened to contain 3D points — yielding a
sparse "patch cloud" with white nodata holes, square window artifacts, and no
ground/roads/water). A real orthophoto is made the other way around: for every
output ground cell, sample Z from a CONTINUOUS surface, project that 3D point
into each camera that sees it, and take the image colour — so every valid source
pixel contributes and the mosaic is continuous wherever any image has coverage.

Pipeline (runs under the COLMAP conda env's python: numpy + GDAL):
  1. Load the raw DSM raster (from the cleaned dense cloud) and fill only small,
     bounded holes inside registered-camera support. Unsupported regions remain
     NoData and are never extrapolated into terrain.
  2. Parse the geo-aligned UNDISTORTED COLMAP model (PINHOLE, TXT export).
  3. Output canvas = DSM extent at the requested resolution (the DSM is built
     from all images' points, i.e. the union of warped image bounds).
  4. Per image: intersect its ground footprint with the canvas, project the
     cells' (X, Y, Z_dsm) into the camera, and bilinear-sample RGB. Winner-take-
     all keeps one sharp source per pixel; multiview consensus moves seamlines
     away from disagreement without averaging parallax into the product.
  5. Export RGBA GeoTIFF: alpha=255 ONLY where at least one image truly covers
     the cell; nothing valid is masked away and white is never used as fill.
  6. Emit debug artifacts (footprints, overlap count, relative confidence,
     coverage preview, and per-image stats) and enforce validation gates. The
     run fails closed on a patchy or implausible product instead of shipping it.

Usage (invoked by colmap_engine via `micromamba run -p env_colmap python ...`):
  python orthorectify.py --model-dir dense/sparse_txt --images-dir dense/images \
      --dsm dsm_raw.tif --out-ortho Orthomosaic.tif --out-dsm dsm.tif \
      --resolution 0.19 --georef-manifest QA/georeference.json \
      --debug-dir ortho_debug
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import shutil
import sys
import traceback
import uuid
import warnings
from pathlib import Path

import numpy as np

# COLMAP invokes this file directly inside its managed environment. Preserve
# package imports without depending on the caller's current working directory.
if __package__ in {None, ""}:
    repository_root = str(Path(__file__).resolve().parent.parent)
    if repository_root not in sys.path:
        sys.path.insert(0, repository_root)

from dronestrata.displacement_integrity import fixed_domain_displacement_metrics
from dronestrata.infill_planning import (
    AcquisitionEvidence,
    dominant_undirected_heading,
    plan_targeted_alignment_infill,
    plan_targeted_infill,
)
from dronestrata.raster_integrity import (
    METRIC_DEFINITION_VERSION,
    fragmentation_analysis_masks,
    fragmentation_metrics,
)


_ACTIVE_CANDIDATE_DIR: Path | None = None
_ACTIVE_OUTPUT_PARENT: Path | None = None
_ACTIVE_ARRAY_STORE: "_ArrayStore | None" = None

# ---------------------------------------------------------------------------
# Pure-math helpers (importable without GDAL, unit-testable anywhere)
# ---------------------------------------------------------------------------


def qvec2rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) -> 3x3 rotation matrix (world -> camera)."""
    return np.array([
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
        [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
        [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
    ], dtype=np.float64)


def _plane_homography(quad_world: np.ndarray, width: int, height: int) -> np.ndarray | None:
    """DLT homography mapping image pixel coords to world XY via the footprint quad."""

    src = np.asarray([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]])
    dst = np.asarray(quad_world, dtype=np.float64)[:, :2]
    rows = []
    for (u, v), (x, y) in zip(src, dst):
        rows.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        rows.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    matrix = np.asarray(rows, dtype=np.float64)
    try:
        _, _, vt = np.linalg.svd(matrix)
    except np.linalg.LinAlgError:
        return None
    h = vt[-1].reshape(3, 3)
    return h if abs(h[2, 2]) > 1e-12 else None


def solve_radiometric_block_adjustment(
    cell_samples: "dict[tuple[int, int], list[tuple[int, np.ndarray]]]",
    image_count: int,
    *,
    gain_bounds: tuple[float, float] = (0.7, 1.4),
    offset_bound: float = 25.0,
    ridge: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-image, per-band gain+offset least squares against per-cell references.

    Every coarse cell observed by two or more images contributes equations
    ``g_i * m_icb + o_ib = median_b(cell)``. A ridge term anchors gains near
    one and offsets near zero so weakly-connected images degrade to the
    identity correction instead of running away; hard bounds keep the
    correction honest (radiometric harmonization must never invent content).
    Returns (gains[N,3], offsets[N,3], evidence).
    """

    gains = np.ones((image_count, 3), dtype=np.float64)
    offsets = np.zeros((image_count, 3), dtype=np.float64)
    multi = {cell: obs for cell, obs in cell_samples.items() if len({i for i, _ in obs}) >= 2}
    if image_count < 2 or len(multi) < 8:
        return gains, offsets, {"status": "insufficient_overlap", "cells_used": len(multi)}
    for band in range(3):
        normal = np.zeros((2 * image_count, 2 * image_count))
        rhs = np.zeros(2 * image_count)
        equations = 0
        for observations in multi.values():
            values = {index: float(sample[band]) for index, sample in observations}
            reference = float(np.median(list(values.values())))
            for index, value in values.items():
                gi, oi = index, image_count + index
                normal[gi, gi] += value * value
                normal[gi, oi] += value
                normal[oi, gi] += value
                normal[oi, oi] += 1.0
                rhs[gi] += value * reference
                rhs[oi] += reference
                equations += 1
        scale = max(1.0, equations / image_count)
        normal[np.arange(image_count), np.arange(image_count)] += ridge * scale
        rhs[:image_count] += ridge * scale  # pull gains toward 1
        normal[np.arange(image_count, 2 * image_count), np.arange(image_count, 2 * image_count)] += ridge * scale
        try:
            solution = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            return (np.ones((image_count, 3)), np.zeros((image_count, 3)),
                    {"status": "singular_system", "cells_used": len(multi)})
        gains[:, band] = np.clip(solution[:image_count], gain_bounds[0], gain_bounds[1])
        offsets[:, band] = np.clip(solution[image_count:], -offset_bound, offset_bound)
    return gains, offsets, {
        "status": "solved",
        "cells_used": len(multi),
        "gain_range": [float(gains.min()), float(gains.max())],
        "offset_range": [float(offsets.min()), float(offsets.max())],
    }



# Camera models this product stage can sample texture through.  The
# reconstruction engine must not emit models outside this set; the contract is
# locked by tests/test_camera_model_contract.py.
# Source-view mosaic-coherence gates, calibrated on the Fazenda Boa Fe
# benchmark: healthy builds measure 1.3-1.8 winner-boundary crossings per
# metre while the visually broken native build measured 3.05; fold-over above
# the floor duplicates real content and is never acceptable at scale. The
# fold bound is a first calibration: healthy 6.6 cm canopy measures 1.9%.
MAX_WINNER_BOUNDARY_CROSSINGS_PER_M = 2.5
MAX_WARP_FOLD_FRACTION = 0.05

SUPPORTED_CAMERA_MODELS = ("PINHOLE", "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL")


def parse_cameras_txt(path: Path) -> dict[int, dict]:
    """Supports PINHOLE/SIMPLE_PINHOLE and the distorted SIMPLE_RADIAL/RADIAL.

    Distorted models let us sample texture from the ORIGINAL full-resolution
    photos (world->pixel projection applies distortion forward, no inversion
    needed) instead of the downscaled undistorted copies made for dense stereo —
    a 3-4x texture-resolution win for the mosaic.
    """
    cams: dict[int, dict] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id, model, w, h = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        params = [float(p) for p in parts[4:]]
        k1 = k2 = 0.0
        if model == "PINHOLE":
            fx, fy, cx, cy = params
        elif model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        elif model == "SIMPLE_RADIAL":
            fx = fy = params[0]
            cx, cy, k1 = params[1], params[2], params[3]
        elif model == "RADIAL":
            fx = fy = params[0]
            cx, cy, k1, k2 = params[1], params[2], params[3], params[4]
        else:
            raise ValueError(
                f"Unsupported camera model '{model}'. Supported: "
                + ", ".join(SUPPORTED_CAMERA_MODELS)
            )
        cams[cam_id] = {"w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "k1": k1, "k2": k2}
    return cams


def parse_images_txt(path: Path) -> list[dict]:
    """Pose lines of images.txt: IMAGE_ID qw qx qy qz tx ty tz CAMERA_ID NAME."""
    images: list[dict] = []
    expecting_pose = True
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if not expecting_pose:
            # The POINTS2D record may legitimately be an empty line. It still
            # consumes the second line of this image record.
            expecting_pose = True
            continue
        if not stripped:
            continue
        p = stripped.split(maxsplit=9)
        qw, qx, qy, qz = (float(v) for v in p[1:5])
        t = np.array([float(v) for v in p[5:8]], dtype=np.float64)
        R = qvec2rotmat(qw, qx, qy, qz)
        images.append({
            "image_id": int(p[0]),
            "name": p[9] if len(p) > 9 else p[-1],
            "camera_id": int(p[8]),
            "R": R,
            "t": t,
            "center": -R.T @ t,  # camera centre in world coords
        })
        expecting_pose = False
    return images


def footprint_on_plane(img: dict, cam: dict, z_plane: float, max_reach_m: float = 600.0) -> np.ndarray | None:
    """Ground quad (4x2 world XY) of the image corners intersected with Z=z_plane."""
    R, C = img["R"], img["center"]
    corners_px = [(0, 0), (cam["w"], 0), (cam["w"], cam["h"]), (0, cam["h"])]
    quad = []
    for u, v in corners_px:
        d_cam = np.array([(u - cam["cx"]) / cam["fx"], (v - cam["cy"]) / cam["fy"], 1.0])
        d_world = R.T @ d_cam
        if abs(d_world[2]) < 1e-9:
            return None
        s = (z_plane - C[2]) / d_world[2]
        if s <= 0:  # plane behind the camera -> unusable corner
            return None
        p = C + s * d_world
        if math.hypot(p[0] - C[0], p[1] - C[1]) > max_reach_m:
            # Extremely oblique ray: clamp reach so one tilted frame cannot
            # inflate the canvas / its own warp bbox absurdly.
            scale = max_reach_m / math.hypot(p[0] - C[0], p[1] - C[1])
            p = C + s * scale * d_world
        quad.append([p[0], p[1]])
    return np.array(quad, dtype=np.float64)


def _distorted_pixels_on_plane(
    img: dict,
    cam: dict,
    pixels: tuple[tuple[float, float], ...],
    z_plane: float,
    *,
    max_reach_m: float,
) -> np.ndarray | None:
    """Inverse-project distorted source pixels onto one horizontal plane."""
    rotation = np.asarray(img["R"], dtype=np.float64)
    center = np.asarray(img["center"], dtype=np.float64)
    footprint: list[list[float]] = []
    for source_u, source_v in pixels:
        distorted_x = (source_u - float(cam["cx"])) / float(cam["fx"])
        distorted_y = (source_v - float(cam["cy"])) / float(cam["fy"])
        distorted_radius = math.hypot(distorted_x, distorted_y)
        undistorted_radius = distorted_radius
        if distorted_radius > 1e-12:
            k1 = float(cam["k1"])
            k2 = float(cam["k2"])
            for _ in range(12):
                radius2 = undistorted_radius * undistorted_radius
                polynomial = 1.0 + k1 * radius2 + k2 * radius2 * radius2
                residual = undistorted_radius * polynomial - distorted_radius
                derivative = 1.0 + 3.0 * k1 * radius2 + 5.0 * k2 * radius2 * radius2
                if not math.isfinite(derivative) or abs(derivative) < 1e-9:
                    return None
                update = residual / derivative
                undistorted_radius = max(0.0, undistorted_radius - update)
                if abs(update) < 1e-12:
                    break
            scale = undistorted_radius / distorted_radius
            normalized_x = distorted_x * scale
            normalized_y = distorted_y * scale
        else:
            normalized_x = distorted_x
            normalized_y = distorted_y
        direction_world = rotation.T @ np.asarray(
            [normalized_x, normalized_y, 1.0],
            dtype=np.float64,
        )
        if abs(float(direction_world[2])) < 1e-9:
            return None
        distance = (float(z_plane) - float(center[2])) / float(direction_world[2])
        if distance <= 0.0:
            return None
        point = center + distance * direction_world
        horizontal_reach = math.hypot(
            float(point[0] - center[0]),
            float(point[1] - center[1]),
        )
        if horizontal_reach > max_reach_m:
            point = center + (
                max_reach_m / horizontal_reach
            ) * distance * direction_world
        footprint.append([float(point[0]), float(point[1])])
    return np.asarray(footprint, dtype=np.float64)


def distorted_footprint_on_plane(
    img: dict,
    cam: dict,
    z_plane: float,
    max_reach_m: float = 600.0,
) -> np.ndarray | None:
    """Intersect the four inverse-RADIAL source-domain corners with a plane.

    COLMAP's continuous image domain spans ``[0, width] x [0, height]``.
    Retaining those bounds also makes the zero-distortion result exactly
    equivalent to :func:`footprint_on_plane`; using ``width - 1`` here
    silently contracts the registered-camera support domain by one sample.
    """

    corners_px = (
        (0.0, 0.0),
        (float(cam["w"]), 0.0),
        (float(cam["w"]), float(cam["h"])),
        (0.0, float(cam["h"])),
    )
    return _distorted_pixels_on_plane(
        img,
        cam,
        corners_px,
        z_plane,
        max_reach_m=max_reach_m,
    )


def distorted_image_boundary_on_plane(
    img: dict,
    cam: dict,
    z_plane: float,
    *,
    samples_per_edge: int = 33,
    max_reach_m: float = 600.0,
) -> np.ndarray | None:
    """Sample the curved inverse-RADIAL source boundary on a plane.

    Four corners are enough for a pinhole camera, but radial undistortion
    curves each image edge.  Bounds derived from corners alone can miss an
    edge extremum and recreate a smaller axis-aligned processing clip.  The
    caller pads the sampled bounds by at least one DSM cell.
    """

    if samples_per_edge < 2:
        raise ValueError("A distorted boundary needs at least two samples per edge")
    width = float(cam["w"])
    height = float(cam["h"])
    unit = np.linspace(0.0, 1.0, samples_per_edge, endpoint=False)
    pixels = tuple(
        [(float(value * width), 0.0) for value in unit]
        + [(width, float(value * height)) for value in unit]
        + [(float((1.0 - value) * width), height) for value in unit]
        + [(0.0, float((1.0 - value) * height)) for value in unit]
    )
    return _distorted_pixels_on_plane(
        img,
        cam,
        pixels,
        z_plane,
        max_reach_m=max_reach_m,
    )


def fill_holes(z: np.ndarray, nodata_mask: np.ndarray, max_iter: int = 8) -> np.ndarray:
    """Interpolate only within an Euclidean ``max_iter``-cell support radius.

    Remaining cells stay NaN and become declared DSM nodata.  Filling every hole
    with a global median made unsupported terrain look measured and allowed weak
    dense reconstructions to pass orthomosaic coverage gates.
    """
    z = z.astype(np.float32).copy()
    valid = ~nodata_mask
    z[~valid] = np.nan
    distance = np.where(valid, 0.0, np.inf).astype(np.float32)
    neighbor_offsets = (
        (-1, -1, math.sqrt(2.0)), (-1, 0, 1.0), (-1, 1, math.sqrt(2.0)),
        (0, -1, 1.0), (0, 1, 1.0),
        (1, -1, math.sqrt(2.0)), (1, 0, 1.0), (1, 1, math.sqrt(2.0)),
    )
    for _ in range(max(0, int(math.ceil(max_iter)))):
        nan_mask = np.isnan(z)
        if not nan_mask.any():
            break
        zp = np.pad(z, 1, mode="edge")
        dp = np.pad(distance, 1, mode="constant", constant_values=np.inf)
        counts = np.zeros(z.shape, dtype=np.uint8)
        sums = np.zeros(z.shape, dtype=np.float32)
        nearest_distance = np.full(z.shape, np.inf, dtype=np.float32)
        for dy, dx, step_distance in neighbor_offsets:
            z_neighbor = zp[1 + dy:1 + dy + z.shape[0], 1 + dx:1 + dx + z.shape[1]]
            finite = np.isfinite(z_neighbor)
            counts += finite
            sums += np.where(finite, z_neighbor, 0.0)
            d_neighbor = dp[1 + dy:1 + dy + z.shape[0], 1 + dx:1 + dx + z.shape[1]]
            nearest_distance = np.minimum(nearest_distance, d_neighbor + step_distance)
        neigh = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        newly = nan_mask & np.isfinite(neigh) & (nearest_distance <= float(max_iter) + 1e-6)
        z[newly] = neigh[newly]
        distance[newly] = nearest_distance[newly]
        if not newly.any():
            break
    return z


def adaptive_fill_holes(
    z: np.ndarray,
    nodata_mask: np.ndarray,
    *,
    cell_size_m: float,
    requested_distance_m: float,
) -> tuple[np.ndarray, float]:
    """Keep automatic fill at 4 m; wider radii require an explicit decision."""
    cell_size_m = max(float(cell_size_m), 1e-6)
    if requested_distance_m > 0:
        distance = float(requested_distance_m)
        return fill_holes(z, nodata_mask, max_iter=int(math.ceil(distance / cell_size_m))), distance

    distance = 4.0
    return (
        fill_holes(z, nodata_mask, max_iter=int(math.ceil(distance / cell_size_m))),
        distance,
    )


def _raw_dsm_nodata_mask(
    values: np.ndarray,
    *,
    nodata_value: float | None,
    validity_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Combine non-finite, scalar NoData, and GDAL validity-mask semantics."""
    nodata_mask = ~np.isfinite(values)
    if nodata_value is not None:
        nodata_mask |= values == np.asarray(nodata_value, dtype=values.dtype)
    if validity_mask is not None:
        if validity_mask.shape != values.shape:
            raise ValueError("DSM validity mask dimensions do not match the raster band")
        nodata_mask |= np.asarray(validity_mask) == 0
    return nodata_mask


def _evaluate_bounded_fill_for_coverage(
    z_raw: np.ndarray,
    nodata_mask: np.ndarray,
    initial_z_dsm: np.ndarray,
    footprint_union_mask: np.ndarray,
    *,
    cell_size_m: float,
    initial_fill_distance_m: float,
    automatic_fill: bool,
    required_coverage_fraction: float,
) -> tuple[np.ndarray, float, dict[str, object]]:
    """Evaluate a bounded 6 m recovery without overriding the selected fill."""
    if z_raw.shape != initial_z_dsm.shape or z_raw.shape != footprint_union_mask.shape:
        raise ValueError("DSM and footprint masks must have identical shapes")
    domain = np.asarray(footprint_union_mask, dtype=bool)
    domain_count = int(np.count_nonzero(domain))
    if domain_count <= 0:
        raise ValueError("Coverage preflight requires a non-empty camera-footprint domain")

    def support_count_and_fraction(surface: np.ndarray) -> tuple[int, float]:
        count = int(np.count_nonzero(np.isfinite(surface) & domain))
        return count, count / domain_count

    current_count, current_fraction = support_count_and_fraction(initial_z_dsm)
    selected_surface = initial_z_dsm
    selected_distance_m = float(initial_fill_distance_m)
    recovery_count: int | None = None
    recovery_fraction: float | None = None
    recovery_distance_m: float | None = None

    if current_fraction >= required_coverage_fraction:
        decision = "automatic_4m_sufficient" if automatic_fill else "explicit_value_sufficient"
        reason = (
            f"{selected_distance_m:g} m bounded DSM support can cover at most {current_fraction:.1%}, "
            f"meeting the {required_coverage_fraction:.0%} pre-render requirement"
        )
    elif not automatic_fill and selected_distance_m >= 6.0:
        decision = "explicit_value_preserved_below_requirement"
        reason = (
            f"the explicit {selected_distance_m:g} m fill was preserved; its bounded DSM support can cover "
            f"at most {current_fraction:.1%}, below the {required_coverage_fraction:.0%} requirement"
        )
    else:
        recovery_distance_m = 6.0
        recovered_surface, _ = adaptive_fill_holes(
            z_raw,
            nodata_mask,
            cell_size_m=cell_size_m,
            requested_distance_m=recovery_distance_m,
        )
        recovery_count, recovery_fraction = support_count_and_fraction(recovered_surface)
        if recovery_fraction >= required_coverage_fraction:
            if automatic_fill:
                decision = "automatic_6m_eligible_explicit_confirmation_required"
                reason = (
                    f"4 m bounded DSM support can cover at most {current_fraction:.1%}; "
                    f"a bounded 6 m retry can reach {recovery_fraction:.1%} and clear the "
                    f"{required_coverage_fraction:.0%} pre-render requirement, but requires explicit selection "
                    "so full QA can guard against a quality regression"
                )
            else:
                decision = "explicit_value_preserved_6m_eligible"
                reason = (
                    f"the explicit {selected_distance_m:g} m fill was preserved at a {current_fraction:.1%} "
                    f"coverage ceiling; a bounded explicit 6 m retry can reach {recovery_fraction:.1%} and "
                    f"clear the {required_coverage_fraction:.0%} pre-render requirement"
                )
        else:
            if automatic_fill:
                decision = "automatic_6m_recovery_insufficient"
                reason = (
                    f"4 m bounded DSM support can cover at most {current_fraction:.1%}; "
                    f"the maximum automatic 6 m recovery reaches only {recovery_fraction:.1%}, below the "
                    f"{required_coverage_fraction:.0%} pre-render requirement"
                )
            else:
                decision = "explicit_value_preserved_6m_insufficient"
                reason = (
                    f"the explicit {selected_distance_m:g} m fill was preserved at a {current_fraction:.1%} "
                    f"coverage ceiling; a diagnostic 6 m fill reaches only {recovery_fraction:.1%}, below "
                    f"the {required_coverage_fraction:.0%} pre-render requirement"
                )

    selected_count, selected_fraction = support_count_and_fraction(selected_surface)
    return selected_surface, selected_distance_m, {
        "method": "bounded_dsm_support_within_registered_camera_footprint_union",
        "interpretation": "upper_bound_before_camera_projection_and_visibility_checks",
        "footprint_union_cell_count": domain_count,
        "required_coverage_fraction": float(required_coverage_fraction),
        "initial_fill_distance_m": float(initial_fill_distance_m),
        "initial_supported_cell_count": current_count,
        "initial_max_achievable_coverage_fraction": current_fraction,
        "recovery_fill_distance_m": recovery_distance_m,
        "recovery_supported_cell_count": recovery_count,
        "recovery_max_achievable_coverage_fraction": recovery_fraction,
        "recovery_technically_eligible": bool(
            recovery_fraction is not None and recovery_fraction >= required_coverage_fraction
        ),
        "recommended_explicit_fill_distance_m": (
            recovery_distance_m
            if recovery_fraction is not None and recovery_fraction >= required_coverage_fraction else None
        ),
        "maximum_automatic_fill_distance_m": 6.0,
        "automatic_fill": bool(automatic_fill),
        "decision": decision,
        "reason": reason,
        "selected_fill_distance_m": selected_distance_m,
        "selected_supported_cell_count": selected_count,
        "selected_max_achievable_coverage_fraction": selected_fraction,
        "render_warranted": selected_fraction >= required_coverage_fraction,
    }


def _nan_median_filter(z: np.ndarray, half: int, *, chunk_rows: int = 512) -> np.ndarray:
    """Nan-aware square median filter, row-chunked to bound the layer stack."""

    window = 2 * half + 1
    out = np.empty_like(z, dtype=np.float32)
    padded = np.pad(z, half, mode="edge")
    for row0 in range(0, z.shape[0], chunk_rows):
        row1 = min(z.shape[0], row0 + chunk_rows)
        block = padded[row0:row1 + 2 * half]
        stack = np.stack([
            block[dy:dy + (row1 - row0), dx:dx + z.shape[1]]
            for dy in range(window) for dx in range(window)
        ])
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", category=RuntimeWarning)
            out[row0:row1] = np.nanmedian(stack, axis=0).astype(np.float32)
    return out


def _nan_box_mean(z: np.ndarray, half: int) -> np.ndarray:
    """Nan-aware square box mean via integral images (O(1) memory in kernel)."""

    finite = np.isfinite(z)
    values = np.where(finite, z, 0.0).astype(np.float64)
    sums = np.pad(values.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    counts = np.pad(finite.astype(np.float64).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    height, width = z.shape
    y0 = np.clip(np.arange(height) - half, 0, height)
    y1 = np.clip(np.arange(height) + half + 1, 0, height)
    x0 = np.clip(np.arange(width) - half, 0, width)
    x1 = np.clip(np.arange(width) + half + 1, 0, width)
    total = sums[y1][:, x1] - sums[y0][:, x1] - sums[y1][:, x0] + sums[y0][:, x0]
    number = counts[y1][:, x1] - counts[y0][:, x1] - counts[y1][:, x0] + counts[y0][:, x0]
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(number > 0, total / np.maximum(number, 1), np.nan)
    return result.astype(np.float32)


def projection_surface_kernels(dsm_cell_m: float) -> tuple[int, int]:
    """Metric kernel half-widths for the projection-surface regularization.

    Cell-based kernels silently lose physical reach on finer DSM grids; the
    residual sub-metre surface wobble is multiplied by view geometry into
    visible warp at native GSD (melted texture, fold-over duplication, torn
    winner regions). Radii are fixed in METRES — 0.5 m median, 1.0 m mean —
    so every output resolution projects through an equally regular surface.
    At the validated 0.5 m grid this reproduces the historical 3x3 median
    and 5x5 mean exactly. Projection surface only; texture is untouched.
    """

    if not math.isfinite(dsm_cell_m) or dsm_cell_m <= 0:
        return 1, 2
    return (
        max(1, int(round(0.5 / dsm_cell_m))),
        max(2, int(round(1.0 / dsm_cell_m))),
    )



def smooth_dsm(z: np.ndarray) -> np.ndarray:
    """3x3 median + 5x5 mean: kills high-frequency Z noise that makes the warp
    locally wavy, while keeping crown-scale relief. Texture is NOT smoothed —
    only the projection surface."""
    zp = np.pad(z, 1, mode="edge")
    stack = np.stack([zp[dy:dy + z.shape[0], dx:dx + z.shape[1]] for dy in range(3) for dx in range(3)])
    with np.errstate(all="ignore"):
        z_med = np.nanmedian(stack, axis=0).astype(np.float32)
    zp2 = np.pad(z_med, 2, mode="edge")
    acc = np.zeros_like(z_med, dtype=np.float32)
    for dy in range(5):
        for dx in range(5):
            sample = zp2[dy:dy + z.shape[0], dx:dx + z.shape[1]]
            acc += np.nan_to_num(sample, nan=0.0)
    counts = np.zeros_like(z_med, dtype=np.float32)
    for dy in range(5):
        for dx in range(5):
            counts += np.isfinite(zp2[dy:dy + z.shape[0], dx:dx + z.shape[1]])
    return np.where(counts > 0, acc / np.maximum(counts, 1), np.nan)


def estimate_working_set_bytes(
    width: int,
    height: int,
    dsm_pixels: int,
    blend: str,
    *,
    max_source_pixels: int = 0,
) -> int:
    """Conservative peak-RAM estimate before full-canvas arrays are allocated."""
    if width <= 0 or height <= 0 or dsm_pixels < 0:
        raise ValueError("Raster dimensions must be positive")
    # Includes persistent mosaic arrays and a worst-case full-canvas projection /
    # consensus window.  The earlier 96 B/px estimate counted only persistent
    # buffers and could pass a job that then needed ~2x the advertised RAM.
    bytes_per_pixel = 200 if blend in ("wta-consensus", "seam-opt") else 164 if blend == "wta" else 128
    return (
        int(width) * int(height) * bytes_per_pixel
        + int(dsm_pixels) * 40
        + max(0, int(max_source_pixels)) * 16
    )


def estimate_tiled_working_set_bytes(
    width: int,
    height: int,
    dsm_pixels: int,
    *,
    max_source_pixels: int = 0,
    tile_rows: int = 256,
) -> int:
    """Peak resident-memory estimate for the disk-backed tiled renderer."""
    if width <= 0 or height <= 0 or dsm_pixels < 0 or tile_rows <= 0:
        raise ValueError("Raster dimensions and tile size must be positive")
    rows = min(int(height), int(tile_rows) + 18)
    # Projection, z-buffering and consensus use bounded row windows. Source RGB
    # is held as float32 while it is sampled; persistent mosaic arrays live in
    # disk-backed memmaps and are not counted as resident working storage.
    return (
        int(width) * rows * 112
        + int(dsm_pixels) * 40
        + max(0, int(max_source_pixels)) * 16
        + 384 * 1024 * 1024
    )


def estimate_tiled_scratch_bytes(width: int, height: int, blend: str) -> int:
    """Worst-case uncompressed scratch storage used by tiled accumulation."""
    if width <= 0 or height <= 0:
        raise ValueError("Raster dimensions must be positive")
    # Includes strict/projected counts, occlusion candidates, publication and
    # invalidation provenance, confidence, and peak seam-decision scratch.
    # Compression is deliberately not credited.
    bytes_per_pixel = 90 if blend in ("wta-consensus", "seam-opt") else 56 if blend == "wta" else 30
    return int(width) * int(height) * bytes_per_pixel


def audit_occlusion_candidates(
    valid,
    occ_w,
    expected,
    *,
    height: int,
    width: int,
    tile_rows: int = 256,
) -> dict:
    """Count hidden-ray candidates without publishing their source pixels.

    A source-image sample is not evidence for an output cell when that view's
    z-buffer assigns the ray to a nearer surface.  The RGB is a real
    photograph value, but it depicts the foreground owner of the ray rather
    than the hidden target cell; copying it can duplicate crowns and facade
    texture.  Keep the best candidate ID and weight as invalidation evidence,
    but leave the output NoData unless a strictly visible observation exists.
    """

    candidate_px = 0
    expected_px = 0
    for row0 in range(0, height, tile_rows):
        row1 = min(height, row0 + tile_rows)
        expected_tile = np.asarray(expected[row0:row1], dtype=bool)
        fillable = (
            ~np.asarray(valid[row0:row1], dtype=bool)
            & expected_tile
            & (np.asarray(occ_w[row0:row1]) > 0)
        )
        candidate_px += int(fillable.sum())
        expected_px += int(expected_tile.sum())
    return {
        "status": "withheld_hidden_rays" if candidate_px else "no_candidates",
        "candidate_px": candidate_px,
        "candidate_fraction_of_expected": (
            candidate_px / expected_px if expected_px else 0.0
        ),
        "filled_px": 0,
        "semantics": (
            "best in-frustum source whose ray failed the strict z-buffer; "
            "retained as invalidation evidence and never published as the "
            "hidden output cell"
        ),
    }
def close_isolated_pinholes(
    rgb,
    ids,
    weights,
    valid,
    *,
    height: int,
    width: int,
    tile_rows: int = 256,
    maximum_fill_fraction: float = 0.02,
    passes: int = 2,
) -> dict:
    """Close isolated no-data pinholes from adjacent measured cells.

    Rendering finer than the source ground sampling leaves single-cell
    speckle where the strict visibility test rejects one slanted sample while
    every neighbour measured. A cell is closed only when at least six of its
    eight neighbours hold measured colour; the fill is the neighbour median
    (existing samples only — nothing is synthesised) and provenance takes the
    strongest neighbour's source id. The pass runs AFTER the displacement
    instrument has measured and snapshotted the raw views, and it declines
    entirely when candidate speckle exceeds the fraction bound: holes at that
    scale are fragmentation for the audit to judge, not sampling noise.
    """

    total = height * width
    filled_total = 0
    for sweep in range(max(1, int(passes))):
        candidates = 0
        rows_plan = []
        for row0 in range(0, height, tile_rows):
            row1 = min(height, row0 + tile_rows)
            halo0, halo1 = max(0, row0 - 1), min(height, row1 + 1)
            block = np.asarray(valid[halo0:halo1], dtype=bool)
            neighbour_count = np.zeros(block.shape, dtype=np.int16)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    shifted = np.zeros_like(block)
                    ys = slice(max(0, dy), block.shape[0] + min(0, dy))
                    yd = slice(max(0, -dy), block.shape[0] + min(0, -dy))
                    xs = slice(max(0, dx), width + min(0, dx))
                    xd = slice(max(0, -dx), width + min(0, -dx))
                    shifted[yd, xd] = block[ys, xs]
                    neighbour_count += shifted
            core = slice(row0 - halo0, row0 - halo0 + (row1 - row0))
            fillable = (~block[core]) & (neighbour_count[core] >= 6)
            count = int(fillable.sum())
            candidates += count
            if count:
                rows_plan.append((row0, row1, halo0, fillable))
        if sweep == 0 and candidates / max(1, total) > maximum_fill_fraction:
            return {
                "status": "declined_fraction_bound",
                "candidate_px": candidates,
                "candidate_fraction": candidates / max(1, total),
                "maximum_fill_fraction": maximum_fill_fraction,
                "filled_px": 0,
            }
        if not candidates:
            break
        for row0, row1, halo0, fillable in rows_plan:
            halo1 = min(height, row1 + 1)
            block_valid = np.asarray(valid[halo0:halo1], dtype=bool)
            block_rgb = np.asarray(rgb[halo0:halo1], dtype=np.float32)
            block_ids = np.asarray(ids[halo0:halo1])
            block_w = np.asarray(weights[halo0:halo1], dtype=np.float32)
            core0 = row0 - halo0
            target_rows, target_cols = np.nonzero(fillable)
            for local_row, col in zip(target_rows + core0, target_cols):
                y0, y1 = max(0, local_row - 1), min(block_valid.shape[0], local_row + 2)
                x0, x1 = max(0, col - 1), min(width, col + 2)
                mask = block_valid[y0:y1, x0:x1]
                colours = block_rgb[y0:y1, x0:x1][mask]
                weights_n = block_w[y0:y1, x0:x1][mask]
                ids_n = block_ids[y0:y1, x0:x1][mask]
                strongest = int(np.argmax(weights_n))
                rgb[halo0 + local_row, col] = np.median(colours, axis=0)
                ids[halo0 + local_row, col] = ids_n[strongest]
                weights[halo0 + local_row, col] = weights_n[strongest]
                valid[halo0 + local_row, col] = True
            filled_total += len(target_cols)
    return {
        "status": "filled" if filled_total else "no_candidates",
        "filled_px": filled_total,
        "filled_fraction": filled_total / max(1, total),
        "maximum_fill_fraction": maximum_fill_fraction,
        "neighbour_rule": "at_least_6_of_8_measured",
    }



def _memory_trace_probe(trace: list, label: str) -> None:
    """Record peak and current RSS at a pipeline phase boundary.

    Canvas-scale memory regressions are invisible until a large site trips
    the external guard; this trace makes every phase's footprint part of the
    run evidence so the responsible phase is named, not guessed.
    """

    try:
        import resource

        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        current_mib = 0
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    current_mib = int(line.split()[1]) // 1024
                    break
        trace.append({"phase": label, "peak_rss_mib": int(peak_mib), "rss_mib": int(current_mib)})
    except Exception:
        pass



def recommend_tiled_resolution_m(
    resolution_m: float,
    width: int,
    height: int,
    dsm_pixels: int,
    max_source_pixels: int,
    tile_rows: int,
    memory_budget_bytes: int,
) -> float | None:
    """Find a coarser resolution whose tiled estimate has explicit headroom."""
    if resolution_m <= 0 or width <= 0 or height <= 0 or memory_budget_bytes <= 0:
        return None
    target = int(memory_budget_bytes * 0.92)
    extent_width_m = float(width) * float(resolution_m)
    extent_height_m = float(height) * float(resolution_m)

    def estimate(candidate_m: float) -> int:
        candidate_width = max(1, int(math.ceil(extent_width_m / candidate_m)))
        candidate_height = max(1, int(math.ceil(extent_height_m / candidate_m)))
        return estimate_tiled_working_set_bytes(
            candidate_width,
            candidate_height,
            dsm_pixels,
            max_source_pixels=max_source_pixels,
            tile_rows=tile_rows,
        )

    low = float(resolution_m)
    high = low
    for _ in range(32):
        if estimate(high) <= target:
            break
        high *= 1.5
    else:
        return None
    if high == low:
        return math.ceil(high * 10_000.0) / 10_000.0
    for _ in range(40):
        middle = (low + high) / 2.0
        if estimate(middle) <= target:
            high = middle
        else:
            low = middle
    return math.ceil(high * 10_000.0) / 10_000.0


def _cgroup_memory_headroom_bytes() -> int | None:
    """Return remaining cgroup memory, if this process has a finite limit."""
    candidates = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    )
    for limit_path, current_path in candidates:
        try:
            raw_limit = limit_path.read_text(encoding="ascii").strip()
            if not raw_limit or raw_limit == "max":
                continue
            limit = int(raw_limit)
            current = int(current_path.read_text(encoding="ascii").strip())
            if limit <= 0 or limit >= (1 << 60):
                continue
            return max(0, limit - max(0, current))
        except (OSError, UnicodeError, ValueError):
            continue
    return None


def available_memory_bytes() -> int | None:
    host_available: int | None = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                host_available = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    if host_available is None:
        try:
            host_available = int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            host_available = None
    cgroup_available = _cgroup_memory_headroom_bytes()
    finite = [value for value in (host_available, cgroup_available) if value is not None]
    return min(finite) if finite else None


def _row_windows(height: int, rows: int, *, halo: int = 0):
    """Yield core and halo row slices for bounded full-width operations."""
    for start in range(0, height, rows):
        stop = min(height, start + rows)
        outer_start = max(0, start - halo)
        outer_stop = min(height, stop + halo)
        yield start, stop, outer_start, outer_stop


def _box_mean_2d(values: np.ndarray, radius: int) -> np.ndarray:
    """Constant-padded square mean with the same shape as ``values``."""
    if radius <= 0:
        return values.astype(np.float32, copy=True)
    size = radius * 2 + 1
    padded = np.pad(values, ((radius + 1, radius), (radius + 1, radius)))
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    return (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    ) / float(size * size)


class _ArrayStore:
    """Allocate full-canvas state in RAM or run-scoped disk-backed arrays."""

    def __init__(self, root: Path, *, disk_backed: bool):
        self.root = root
        self.disk_backed = disk_backed
        self.arrays: list[np.ndarray] = []
        if disk_backed:
            root.mkdir(parents=True, exist_ok=False)

    def allocate(self, name: str, shape: tuple[int, ...], dtype, fill=0):
        if self.disk_backed:
            array = np.memmap(self.root / f"{name}.dat", mode="w+", shape=shape, dtype=dtype)
        else:
            array = np.empty(shape, dtype=dtype)
        array[...] = fill
        self.arrays.append(array)
        if isinstance(array, np.memmap):
            array.flush()
            mapped = getattr(array, "_mmap", None)
            advice = getattr(mmap, "MADV_DONTNEED", None)
            if mapped is not None and hasattr(mapped, "madvise") and advice is not None:
                mapped.madvise(advice)
        return array

    def flush(self, *, release: bool = False) -> None:
        for array in self.arrays:
            if not isinstance(array, np.memmap):
                continue
            array.flush()
            mapped = getattr(array, "_mmap", None)
            advice = getattr(mmap, "MADV_DONTNEED", None)
            if release and mapped is not None and hasattr(mapped, "madvise") and advice is not None:
                mapped.madvise(advice)

    def close(self) -> None:
        for array in self.arrays:
            if isinstance(array, np.memmap):
                array.flush()
                mapped = getattr(array, "_mmap", None)
                if mapped is not None:
                    try:
                        mapped.close()
                    except (BufferError, OSError):
                        pass
        self.arrays.clear()
        if self.disk_backed:
            shutil.rmtree(self.root, ignore_errors=True)


def camera_visibility_mask(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    inside: np.ndarray,
    image_width: int,
    image_height: int,
    *,
    bin_size: int = 2,
    tolerance_m: float = 1.0,
) -> np.ndarray:
    """DSM z-buffer visibility test in a compact source-image grid.

    Cells hidden behind a nearer canopy/terrain sample in the same projected
    source-image bin cannot sample that foreground texture into the orthomosaic.
    """
    visible = np.zeros_like(inside, dtype=bool)
    finite = inside & np.isfinite(depth) & (depth > 0)
    if not finite.any():
        return visible
    grid_w = max(1, int(math.ceil(image_width / max(1, bin_size))))
    grid_h = max(1, int(math.ceil(image_height / max(1, bin_size))))
    ix = np.clip((u[finite] / bin_size).astype(np.int64), 0, grid_w - 1)
    iy = np.clip((v[finite] / bin_size).astype(np.int64), 0, grid_h - 1)
    flat_index = iy * grid_w + ix
    z_buffer = np.full(grid_w * grid_h, np.inf, dtype=np.float32)
    values = depth[finite].astype(np.float32)
    np.minimum.at(z_buffer, flat_index, values)
    accepted = values <= z_buffer[flat_index] + max(0.0, float(tolerance_m))
    indices = np.flatnonzero(finite)
    visible.flat[indices[accepted]] = True
    return visible


def _parse_overrides(raw: str) -> dict[str, object]:
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("--qa-overrides must be a JSON object")
    return value


def _override_enabled(overrides: dict[str, object], code: str) -> bool:
    value = overrides.get(code) or overrides.get("*")
    return value is True or (isinstance(value, str) and value.lower() in {"1", "true", "yes"})


def _quarantine_candidate_dir(candidate_dir: Path, output_parent: Path, reason: str) -> Path:
    root = output_parent / "quarantine"
    root.mkdir(parents=True, exist_ok=True)
    safe_reason = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in reason)[:60]
    destination = root / f"orthorectify-{safe_reason}-{uuid.uuid4().hex[:8]}"
    shutil.move(str(candidate_dir), str(destination))
    return destination


def _load_georef_manifest(path: str | Path | None) -> dict | None:
    """Load the accepted global-frame contract used only at publication time."""

    if path is None:
        return None
    manifest_path = Path(path).expanduser().resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read georeference manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Georeference manifest must be a JSON object")
    if manifest.get("schema") != "dronestrata.georeference/v1":
        raise ValueError("Unsupported georeference manifest schema")
    if manifest.get("status") != "accepted" or manifest.get("ok") is not True:
        raise ValueError("Georeference manifest has not passed its control-fit validation")
    try:
        epsg = int(manifest["epsg"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Georeference manifest has no valid EPSG code") from exc
    if not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        raise ValueError(f"Georeference manifest EPSG:{epsg} is not WGS84 UTM")
    wkt = manifest.get("wkt")
    if not isinstance(wkt, str) or not wkt.strip():
        raise ValueError("Georeference manifest has no authoritative CRS WKT")
    anchor = manifest.get("anchor")
    if not isinstance(anchor, dict):
        raise ValueError("Georeference manifest has no working-frame anchor")
    try:
        anchor_xyz = tuple(float(anchor[key]) for key in ("x", "y", "z"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Georeference anchor must contain numeric x, y, and z") from exc
    if not all(math.isfinite(value) for value in anchor_xyz):
        raise ValueError("Georeference anchor contains a non-finite coordinate")
    footprint = manifest.get("projected_gps_footprint")
    if not isinstance(footprint, list) or len(footprint) != 4:
        raise ValueError("Georeference manifest has no projected GPS footprint extent")
    try:
        footprint_extent = [float(value) for value in footprint]
    except (TypeError, ValueError) as exc:
        raise ValueError("Projected GPS footprint must contain four numeric coordinates") from exc
    if (
        not all(math.isfinite(value) for value in footprint_extent)
        or footprint_extent[2] <= footprint_extent[0]
        or footprint_extent[3] <= footprint_extent[1]
    ):
        raise ValueError("Projected GPS footprint extent is non-finite or degenerate")
    try:
        expected_accuracy = float(manifest["expected_horizontal_accuracy_m"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Georeference manifest has no expected horizontal accuracy") from exc
    if not math.isfinite(expected_accuracy) or expected_accuracy <= 0:
        raise ValueError("Expected horizontal accuracy must be a positive finite number")
    result = dict(manifest)
    result["epsg"] = epsg
    result["wkt"] = wkt.strip()
    result["anchor"] = {key: value for key, value in zip(("x", "y", "z"), anchor_xyz)}
    result["projected_gps_footprint"] = footprint_extent
    result["expected_horizontal_accuracy_m"] = expected_accuracy
    result["manifest_path"] = str(manifest_path)
    return result


def _global_geotransform(
    transform: tuple[float, ...] | list[float],
    georef_manifest: dict | None,
) -> tuple[float, float, float, float, float, float]:
    values = tuple(float(value) for value in transform)
    if len(values) != 6:
        raise ValueError("GDAL geotransform must contain six values")
    if georef_manifest is None:
        return values
    anchor = georef_manifest["anchor"]
    return (
        values[0] + float(anchor["x"]),
        values[1],
        values[2],
        values[3] + float(anchor["y"]),
        values[4],
        values[5],
    )


def _global_footprint_quad(quad: list[list[float]], georef_manifest: dict | None) -> list[list[float]]:
    if georef_manifest is None:
        return [[float(x), float(y)] for x, y in quad]
    anchor = georef_manifest["anchor"]
    return [
        [float(x) + float(anchor["x"]), float(y) + float(anchor["y"])]
        for x, y in quad
    ]


def _validate_published_footprint(extent: list[float], georef_manifest: dict | None) -> dict:
    if georef_manifest is None:
        return {"status": "not_applicable", "reason": "No accepted global georeference manifest"}
    xmin, ymin, xmax, ymax = (float(value) for value in extent)
    gx0, gy0, gx1, gy1 = georef_manifest["projected_gps_footprint"]
    buffer_m = max(1.0, float(georef_manifest["expected_horizontal_accuracy_m"]) * 3.0)
    buffered = [gx0 - buffer_m, gy0 - buffer_m, gx1 + buffer_m, gy1 + buffer_m]
    overlap_x = max(0.0, min(xmax, buffered[2]) - max(xmin, buffered[0]))
    overlap_y = max(0.0, min(ymax, buffered[3]) - max(ymin, buffered[1]))
    overlaps = overlap_x > 0.0 and overlap_y > 0.0
    return {
        "status": "passed" if overlaps else "failed",
        "output_extent": [xmin, ymin, xmax, ymax],
        "gps_footprint": [gx0, gy0, gx1, gy1],
        "gps_buffer_m": buffer_m,
        "buffered_gps_footprint": buffered,
        "overlaps_expected_gps_footprint": overlaps,
        "intersection_area_m2": overlap_x * overlap_y,
    }


def _publish_raster_pair(
    candidate_ortho: Path,
    candidate_dsm: Path,
    requested_ortho: Path,
    requested_dsm: Path,
) -> None:
    """Publish both candidates or roll the first rename back if the second fails."""

    if requested_ortho == requested_dsm:
        raise ValueError("Orthomosaic and DSM outputs must use different paths")
    requested_ortho.parent.mkdir(parents=True, exist_ok=True)
    requested_dsm.parent.mkdir(parents=True, exist_ok=True)
    first_moved = False
    try:
        os.replace(candidate_ortho, requested_ortho)
        first_moved = True
        os.replace(candidate_dsm, requested_dsm)
    except Exception:
        if first_moved and requested_ortho.exists() and not candidate_ortho.exists():
            try:
                os.replace(requested_ortho, candidate_ortho)
            except OSError as rollback_error:
                raise RuntimeError(
                    "DSM publication failed and orthomosaic publication could not be rolled back"
                ) from rollback_error
        raise


def _json_scalar(value: object) -> object:
    """Normalize numeric-library scalars without hiding unsupported structures."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False, default=_json_scalar)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_stage_result(
    debug_dir: Path | None,
    *,
    status: str,
    code: str,
    summary: str,
    category: str,
    exit_code: int,
    evidence: dict | None = None,
    retryable: bool = False,
    overrideable: bool = False,
    actions: list[dict] | None = None,
) -> dict:
    result = {
        "schema": "dronestrata.stage-result/v1",
        "component": "orthorectify",
        "stage": "build_orthomosaic",
        "status": status,
        "code": code,
        "category": category,
        "summary": summary,
        "exit_code": int(exit_code),
        "retryable": bool(retryable),
        "overrideable": bool(overrideable),
        "evidence": dict(evidence or {}),
        "actions": list(actions or []),
    }
    if debug_dir is not None:
        _write_json_atomic(debug_dir / "stage_result.json", result)
    return result


def _write_debug_raster_atomic(
    driver,
    path: Path,
    array: np.ndarray,
    data_type: int,
    transform: tuple[float, ...],
    projection: str,
    *,
    nodata: float | None = None,
    description: str = "",
    metadata: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.tif")
    dataset = None
    try:
        dataset = driver.Create(
            str(temporary),
            int(array.shape[1]),
            int(array.shape[0]),
            1,
            data_type,
            options=["COMPRESS=LZW", "TILED=YES"],
        )
        if dataset is None:
            raise RuntimeError(f"GDAL could not create debug raster: {path}")
        dataset.SetGeoTransform(transform)
        if projection:
            dataset.SetProjection(projection)
        dataset.SetMetadataItem("AREA_OR_POINT", "Area")
        for key, value in (metadata or {}).items():
            dataset.SetMetadataItem(str(key), str(value))
        band = dataset.GetRasterBand(1)
        band.WriteArray(array)
        if nodata is not None:
            band.SetNoDataValue(float(nodata))
        if description:
            band.SetDescription(description)
        dataset.FlushCache()
        dataset = None
        os.replace(temporary, path)
    finally:
        dataset = None
        temporary.unlink(missing_ok=True)


def _per_image_sparse_track_error(model_dir: Path) -> dict[int, float]:
    """Return mean sparse-point reprojection error for each COLMAP image id."""

    path = Path(model_dir) / "points3D.txt"
    if not path.is_file():
        return {}
    totals: dict[int, float] = {}
    counts: dict[int, int] = {}
    for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 10:
            continue
        try:
            error = float(fields[7])
        except ValueError:
            continue
        for offset in range(8, len(fields) - 1, 2):
            try:
                image_id = int(fields[offset])
            except ValueError:
                continue
            totals[image_id] = totals.get(image_id, 0.0) + error
            counts[image_id] = counts.get(image_id, 0) + 1
    return {
        image_id: totals[image_id] / counts[image_id]
        for image_id in totals
        if counts.get(image_id, 0) > 0
    }


def _projection_surface_normals(
    surface: np.ndarray,
    cell_size_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return upward unit normals without bridging unsupported cells."""

    values = np.asarray(surface, dtype=np.float32)
    finite = np.isfinite(values)
    left = np.roll(values, 1, axis=1)
    right = np.roll(values, -1, axis=1)
    up = np.roll(values, 1, axis=0)
    down = np.roll(values, -1, axis=0)
    left[:, 0] = values[:, 0]
    right[:, -1] = values[:, -1]
    up[0, :] = values[0, :]
    down[-1, :] = values[-1, :]
    left = np.where(np.isfinite(left), left, values)
    right = np.where(np.isfinite(right), right, values)
    up = np.where(np.isfinite(up), up, values)
    down = np.where(np.isfinite(down), down, values)
    step = max(float(cell_size_m), 1e-6) * 2.0
    dz_dx = (right - left) / step
    # Raster rows increase southward while world Y increases northward.
    dz_dy = (up - down) / step
    normal_x = -dz_dx
    normal_y = -dz_dy
    normal_z = np.ones(values.shape, dtype=np.float32)
    magnitude = np.sqrt(normal_x * normal_x + normal_y * normal_y + normal_z * normal_z)
    normal_x = np.where(finite, normal_x / magnitude, np.nan).astype(np.float32)
    normal_y = np.where(finite, normal_y / magnitude, np.nan).astype(np.float32)
    normal_z = np.where(finite, normal_z / magnitude, np.nan).astype(np.float32)
    return normal_x, normal_y, normal_z


def _projection_surface_curvature(
    surface: np.ndarray,
    cell_size_m: float,
) -> np.ndarray:
    """Return a signed five-point surface Laplacian without bridging NoData."""

    values = np.asarray(surface, dtype=np.float32)
    curvature = np.full(values.shape, np.nan, dtype=np.float32)
    if values.shape[0] < 3 or values.shape[1] < 3:
        return curvature
    center = values[1:-1, 1:-1]
    north = values[:-2, 1:-1]
    south = values[2:, 1:-1]
    west = values[1:-1, :-2]
    east = values[1:-1, 2:]
    supported = (
        np.isfinite(center)
        & np.isfinite(north)
        & np.isfinite(south)
        & np.isfinite(west)
        & np.isfinite(east)
    )
    cell_area = max(float(cell_size_m) ** 2, 1e-12)
    interior = curvature[1:-1, 1:-1]
    interior[supported] = (
        north[supported]
        + south[supported]
        + west[supported]
        + east[supported]
        - 4.0 * center[supported]
    ) / cell_area
    return curvature


def _winner_projection_axes(
    *,
    width: int,
    row0: int,
    row1: int,
    working_ortho_geotransform: tuple[float, ...],
    surface_geotransform: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return local world and surface-pixel axes for a provenance window."""

    working_x = working_ortho_geotransform[0] + (
        np.arange(width, dtype=np.float64) + 0.5
    ) * working_ortho_geotransform[1]
    working_y = working_ortho_geotransform[3] + (
        np.arange(row0, row1, dtype=np.float64) + 0.5
    ) * working_ortho_geotransform[5]
    # GDAL geotransforms locate pixel *edges*, while array index zero is the
    # first pixel centre.  Bilinear array coordinates therefore need -0.5.
    # Omitting it shifts the projection surface half a DSM cell east/south.
    surface_x = (
        (working_x - surface_geotransform[0]) / surface_geotransform[1]
        - 0.5
    )
    surface_y = (
        (working_y - surface_geotransform[3]) / surface_geotransform[5]
        - 0.5
    )
    return working_x, working_y, surface_x, surface_y


def _sparse_error_millipixels(value: float | None) -> int | None:
    """Encode an optional sparse reprojection error without treating NaN as data."""

    if value is None or not math.isfinite(float(value)):
        return None
    return int(np.clip(round(float(value) * 1000.0), 0, 65534))


def _winner_warp_jacobian(
    encoded_u: np.ndarray,
    encoded_v: np.ndarray,
    winner_id: np.ndarray,
    valid: np.ndarray,
    *,
    write_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure the cited winner's local warp, excluding seams and NoData."""

    arrays = (encoded_u, encoded_v, winner_id, valid)
    if any(array.shape != encoded_u.shape for array in arrays):
        raise ValueError("Winner-warp inputs must have matching shapes")
    output_rows = min(max(0, int(write_rows)), encoded_u.shape[0])
    width = encoded_u.shape[1]
    jacobian = np.full((output_rows, width), -9999.0, dtype=np.float32)
    maximum_stretch = np.full((output_rows, width), -9999.0, dtype=np.float32)
    measurable_output = np.zeros((output_rows, width), dtype=bool)
    computable_rows = min(output_rows, max(0, encoded_u.shape[0] - 1))
    if computable_rows <= 0 or width <= 1:
        return jacobian, maximum_stretch, measurable_output

    source_u = np.where(encoded_u == 65535, np.nan, encoded_u / 8.0)
    source_v = np.where(encoded_v == 65535, np.nan, encoded_v / 8.0)
    base_ids = winner_id[:computable_rows, :-1]
    same_winner = (
        valid[:computable_rows, :-1]
        & valid[:computable_rows, 1:]
        & valid[1:computable_rows + 1, :-1]
        & (base_ids == winner_id[:computable_rows, 1:])
        & (base_ids == winner_id[1:computable_rows + 1, :-1])
        & (base_ids > 0)
    )
    du_dx = source_u[:computable_rows, 1:] - source_u[:computable_rows, :-1]
    dv_dx = source_v[:computable_rows, 1:] - source_v[:computable_rows, :-1]
    du_dy = source_u[1:computable_rows + 1, :-1] - source_u[:computable_rows, :-1]
    dv_dy = source_v[1:computable_rows + 1, :-1] - source_v[:computable_rows, :-1]
    determinant = du_dx * dv_dy - du_dy * dv_dx
    squared_trace = du_dx * du_dx + du_dy * du_dy + dv_dx * dv_dx + dv_dy * dv_dy
    discriminant = np.maximum(
        squared_trace * squared_trace - 4.0 * determinant * determinant,
        0.0,
    )
    singular_maximum = np.sqrt(
        np.maximum(0.5 * (squared_trace + np.sqrt(discriminant)), 0.0)
    )
    measurable = (
        same_winner
        & np.isfinite(determinant)
        & np.isfinite(singular_maximum)
    )
    jacobian_view = jacobian[:computable_rows, :-1]
    stretch_view = maximum_stretch[:computable_rows, :-1]
    measurable_view = measurable_output[:computable_rows, :-1]
    jacobian_view[measurable] = determinant[measurable].astype(np.float32)
    stretch_view[measurable] = singular_maximum[measurable].astype(np.float32)
    measurable_view[measurable] = True
    return jacobian, maximum_stretch, measurable_output


def _published_observation_difference(
    published_rgb: np.ndarray,
    sampled_source_rgb: np.ndarray,
    *,
    gain: float | np.ndarray = 1.0,
    offset: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return channel errors after reproducing publication radiometry."""

    published = np.asarray(published_rgb, dtype=np.uint8)
    sampled = np.asarray(sampled_source_rgb, dtype=np.float32)
    if published.shape != sampled.shape or published.ndim != 2 or published.shape[1] != 3:
        raise ValueError("Published and sampled RGB observations must be Nx3")
    expected = np.clip(
        sampled * np.asarray(gain, dtype=np.float32)
        + np.asarray(offset, dtype=np.float32),
        0,
        255,
    ).astype(np.uint8)
    return np.abs(
        published.astype(np.int16) - expected.astype(np.int16)
    ).astype(np.uint8)


def _audit_published_source_observations(
    *,
    gdal,
    observations: dict[int, list[dict[str, np.ndarray]]],
    image_by_winner: dict[int, dict],
    images_dir: Path,
    radiometric: dict[str, tuple[np.ndarray, np.ndarray]],
    scalar_means: dict[str, float],
    global_median: float,
) -> dict[str, object]:
    """Re-sample a deterministic lattice and verify each winner citation."""

    absolute_errors: list[np.ndarray] = []
    per_image: list[dict[str, object]] = []
    unreadable_images: list[str] = []
    mismatch_pixel_count = 0
    sampled_pixel_count = 0
    for winner, chunks in sorted(observations.items()):
        image = image_by_winner.get(int(winner))
        if image is None or not chunks:
            continue
        name = str(image["name"])
        dataset = gdal.Open(str(Path(images_dir) / name))
        if dataset is None:
            unreadable_images.append(name)
            continue
        source = dataset.ReadAsArray()
        dataset = None
        if source is None or source.ndim != 3 or source.shape[0] < 3:
            unreadable_images.append(name)
            continue
        source_rgb = np.transpose(source[:3], (1, 2, 0)).astype(np.float32)
        del source
        source_u = np.concatenate([chunk["u"] for chunk in chunks])
        source_v = np.concatenate([chunk["v"] for chunk in chunks])
        published = np.concatenate([chunk["published_rgb"] for chunk in chunks])
        sampled = bilinear(source_rgb, source_u, source_v)
        del source_rgb
        if name in radiometric:
            gain, offset = radiometric[name]
        else:
            mean = float(scalar_means.get(name, 0.0))
            gain = float(np.clip(global_median / mean, 0.8, 1.25)) if mean > 1.0 else 1.0
            offset = 0.0
        difference = _published_observation_difference(
            published,
            sampled,
            gain=gain,
            offset=offset,
        )
        pixel_mismatch = np.any(difference > 1, axis=1)
        mismatch_count = int(pixel_mismatch.sum())
        mismatch_pixel_count += mismatch_count
        sampled_pixel_count += int(difference.shape[0])
        absolute_errors.append(difference.reshape(-1))
        per_image.append({
            "winner_id": int(winner),
            "colmap_image_id": int(image["image_id"]),
            "name": name,
            "sampled_pixel_count": int(difference.shape[0]),
            "mean_absolute_channel_error": float(difference.mean()),
            "maximum_absolute_channel_error": int(difference.max(initial=0)),
            "pixel_mismatch_count_above_one_level": mismatch_count,
        })
    if sampled_pixel_count == 0:
        return {
            "status": "not_observable",
            "reason": (
                "No cited source observations could be sampled"
                if not unreadable_images
                else "Cited source images could not be read"
            ),
            "unreadable_images": unreadable_images,
            "sampled_pixel_count": 0,
        }
    errors = np.concatenate(absolute_errors)
    mismatch_fraction = mismatch_pixel_count / sampled_pixel_count
    return {
        "status": "passed" if mismatch_pixel_count == 0 else "failed",
        "method": (
            "deterministic output lattice; recompute winner projection, bilinear "
            "source sampling, and recorded radiometric transform"
        ),
        "sampled_pixel_count": sampled_pixel_count,
        "sampled_channel_count": int(errors.size),
        "mean_absolute_channel_error": float(errors.mean()),
        "p99_absolute_channel_error": float(np.quantile(errors, 0.99)),
        "maximum_absolute_channel_error": int(errors.max(initial=0)),
        "pixel_mismatch_count_above_one_level": mismatch_pixel_count,
        "pixel_mismatch_fraction_above_one_level": mismatch_fraction,
        "tolerance_rgb_levels": 1,
        "unreadable_images": unreadable_images,
        "per_image": per_image,
    }


def write_winner_observation_provenance(
    debug_dir: Path,
    *,
    gdal,
    images: list[dict],
    cameras: dict[int, dict],
    winner_id,
    winner_weight,
    valid,
    surface: np.ndarray,
    surface_geotransform: tuple[float, ...],
    working_ortho_geotransform: tuple[float, ...],
    output_geotransform: tuple[float, ...],
    projection: str,
    width: int,
    height: int,
    model_dir: Path,
    published_rgb=None,
    images_dir: Path | None = None,
    radiometric: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    scalar_means: dict[str, float] | None = None,
    global_median: float = 128.0,
    observation_audit_stride: int = 127,
    tile_rows: int = 256,
) -> dict[str, object]:
    """Write source coordinates and geometry for every published winner."""

    debug_dir = Path(debug_dir)
    coordinate_path = debug_dir / "winner_source_pixel.tif"
    geometry_path = debug_dir / "winner_observation_geometry.tif"
    warp_path = debug_dir / "winner_warp_jacobian.tif"
    coordinate_tmp = coordinate_path.with_name(
        f".{coordinate_path.name}.{uuid.uuid4().hex}.tmp.tif"
    )
    geometry_tmp = geometry_path.with_name(
        f".{geometry_path.name}.{uuid.uuid4().hex}.tmp.tif"
    )
    warp_tmp = warp_path.with_name(
        f".{warp_path.name}.{uuid.uuid4().hex}.tmp.tif"
    )
    options = ["TILED=YES", "COMPRESS=LZW", "BIGTIFF=IF_SAFER"]
    coordinate_ds = gdal.GetDriverByName("GTiff").Create(
        str(coordinate_tmp), width, height, 2, gdal.GDT_UInt16, options=options
    )
    geometry_ds = gdal.GetDriverByName("GTiff").Create(
        str(geometry_tmp), width, height, 5, gdal.GDT_UInt16, options=options
    )
    warp_ds = gdal.GetDriverByName("GTiff").Create(
        str(warp_tmp), width, height, 2, gdal.GDT_Float32, options=options
    )
    if coordinate_ds is None or geometry_ds is None or warp_ds is None:
        raise RuntimeError("GDAL could not create winner-observation provenance rasters")
    for dataset in (coordinate_ds, geometry_ds, warp_ds):
        dataset.SetGeoTransform(output_geotransform)
        if projection:
            dataset.SetProjection(projection)
        dataset.SetMetadataItem("AREA_OR_POINT", "Area")
    coordinate_ds.SetMetadataItem("DRONESTRATA_COORDINATE_SCALE", "1/8 source pixel")
    coordinate_ds.SetMetadataItem("DRONESTRATA_NODATA_VALUE", "65535")
    geometry_ds.SetMetadataItem(
        "DRONESTRATA_BAND_SEMANTICS",
        "INCIDENCE_CENTIDEGREES,VIEW_DISTANCE_CENTIMETRES,"
        "SOURCE_BOUNDARY_DISTANCE_PIXELS,WINNER_WEIGHT_X10000,"
        "SOURCE_SPARSE_REPROJECTION_ERROR_MILLIPIXELS",
    )
    warp_ds.SetMetadataItem(
        "DRONESTRATA_BAND_SEMANTICS",
        "WINNER_SOURCE_WARP_JACOBIAN_DETERMINANT,"
        "WINNER_SOURCE_WARP_MAXIMUM_SINGULAR_VALUE",
    )
    warp_ds.SetMetadataItem(
        "DRONESTRATA_DIFFERENCE_OPERATOR",
        "FORWARD_DIFFERENCE_WITHIN_SAME_WINNER_SOURCE_ONLY",
    )
    coordinate_descriptions = (
        "Winning source X coordinate, units 1/8 source pixel",
        "Winning source Y coordinate, units 1/8 source pixel",
    )
    geometry_descriptions = (
        "Surface-normal incidence angle, centidegrees",
        "Camera-to-surface distance, centimetres",
        "Distance to nearest source-image boundary, pixels",
        "Winner ranking weight times 10000",
        "Mean sparse-track reprojection error for source image, millipixels",
    )
    warp_descriptions = (
        "Signed source-warp Jacobian determinant, source pixel squared per output pixel squared",
        "Largest source-warp singular value, source pixels per output pixel",
    )
    for index, description in enumerate(coordinate_descriptions, 1):
        band = coordinate_ds.GetRasterBand(index)
        band.SetNoDataValue(65535)
        band.SetDescription(description)
    for index, description in enumerate(geometry_descriptions, 1):
        band = geometry_ds.GetRasterBand(index)
        band.SetNoDataValue(65535)
        band.SetDescription(description)
    for index, description in enumerate(warp_descriptions, 1):
        band = warp_ds.GetRasterBand(index)
        band.SetNoDataValue(-9999.0)
        band.SetDescription(description)

    normal_x, normal_y, normal_z = _projection_surface_normals(
        surface,
        max(abs(float(surface_geotransform[1])), abs(float(surface_geotransform[5]))),
    )
    sparse_error = _per_image_sparse_track_error(model_dir)
    # Camera poses and the projection surface use COLMAP's local working
    # frame. Only the artifact geotransform is shifted into the published CRS.
    # Mixing the published coordinates into the pose equations can silently
    # produce entirely invalid source-pixel provenance on georeferenced runs.
    working_x, _, surface_x, _ = _winner_projection_axes(
        width=width,
        row0=0,
        row1=0,
        working_ortho_geotransform=working_ortho_geotransform,
        surface_geotransform=surface_geotransform,
    )
    image_by_winner = {
        index: image for index, image in enumerate(images, 1)
    }
    encoded_count = 0
    invalid_projection_count = 0
    jacobian_count = 0
    nonpositive_jacobian_count = 0
    extreme_stretch_count = 0
    observation_samples: dict[int, list[dict[str, np.ndarray]]] = {}
    for row0 in range(0, height, tile_rows):
        row1 = min(height, row0 + tile_rows)
        projection_row1 = min(height, row1 + 1)
        write_rows = row1 - row0
        _, working_y, _, surface_y = _winner_projection_axes(
            width=width,
            row0=row0,
            row1=projection_row1,
            working_ortho_geotransform=working_ortho_geotransform,
            surface_geotransform=surface_geotransform,
        )
        surface_px, surface_py = np.meshgrid(surface_x, surface_y)
        world_x, world_y = np.meshgrid(working_x, working_y)
        world_z = bilinear(surface, surface_px, surface_py)
        nx = bilinear(normal_x, surface_px, surface_py)
        ny = bilinear(normal_y, surface_px, surface_py)
        nz = bilinear(normal_z, surface_px, surface_py)
        ids = np.asarray(winner_id[row0:projection_row1])
        valid_tile = np.asarray(valid[row0:projection_row1], dtype=bool)
        encoded_u = np.full(ids.shape, 65535, dtype=np.uint16)
        encoded_v = np.full(ids.shape, 65535, dtype=np.uint16)
        geometry = np.full((*ids.shape, 5), 65535, dtype=np.uint16)
        for winner in np.unique(ids[valid_tile]):
            winner_value = int(winner)
            image = image_by_winner.get(winner_value)
            if image is None:
                invalid_projection_count += int(
                    (valid_tile[:write_rows] & (ids[:write_rows] == winner_value)).sum()
                )
                continue
            mask = valid_tile & (ids == winner_value) & np.isfinite(world_z)
            if not mask.any():
                continue
            camera = cameras[int(image["camera_id"])]
            rotation = np.asarray(image["R"], dtype=np.float64)
            translation = np.asarray(image["t"], dtype=np.float64)
            x = world_x[mask]
            y = world_y[mask]
            z = world_z[mask].astype(np.float64)
            camera_x = rotation[0, 0] * x + rotation[0, 1] * y + rotation[0, 2] * z + translation[0]
            camera_y = rotation[1, 0] * x + rotation[1, 1] * y + rotation[1, 2] * z + translation[1]
            camera_z = rotation[2, 0] * x + rotation[2, 1] * y + rotation[2, 2] * z + translation[2]
            with np.errstate(divide="ignore", invalid="ignore"):
                normalized_x = camera_x / camera_z
                normalized_y = camera_y / camera_z
                radial2 = normalized_x * normalized_x + normalized_y * normalized_y
                distortion = (
                    1.0
                    + float(camera["k1"]) * radial2
                    + float(camera["k2"]) * radial2 * radial2
                )
                source_u = float(camera["fx"]) * normalized_x * distortion + float(camera["cx"])
                source_v = float(camera["fy"]) * normalized_y * distortion + float(camera["cy"])
            in_frame = (
                np.isfinite(source_u)
                & np.isfinite(source_v)
                & (camera_z > 0.1)
                & (source_u >= 0)
                & (source_u <= float(camera["w"]) - 1)
                & (source_v >= 0)
                & (source_v <= float(camera["h"]) - 1)
            )
            projected_rows, projected_cols = np.nonzero(mask)
            invalid_projection_count += int(
                ((~in_frame) & (projected_rows < write_rows)).sum()
            )
            selected_rows = projected_rows[in_frame]
            selected_cols = projected_cols[in_frame]
            source_u = source_u[in_frame]
            source_v = source_v[in_frame]
            encoded_u[selected_rows, selected_cols] = np.clip(
                np.rint(source_u * 8.0), 0, 65534
            ).astype(np.uint16)
            encoded_v[selected_rows, selected_cols] = np.clip(
                np.rint(source_v * 8.0), 0, 65534
            ).astype(np.uint16)
            if published_rgb is not None and images_dir is not None:
                global_rows = row0 + selected_rows
                audit_sample = (
                    (selected_rows < write_rows)
                    & (global_rows % max(1, int(observation_audit_stride)) == 0)
                    & (selected_cols % max(1, int(observation_audit_stride)) == 0)
                )
                if (
                    not audit_sample.any()
                    and winner_value not in observation_samples
                    and np.any(selected_rows < write_rows)
                ):
                    first_output = int(np.flatnonzero(selected_rows < write_rows)[0])
                    audit_sample[first_output] = True
                if audit_sample.any():
                    observation_samples.setdefault(winner_value, []).append({
                        "u": source_u[audit_sample].astype(np.float32),
                        "v": source_v[audit_sample].astype(np.float32),
                        "published_rgb": np.asarray(
                            published_rgb[
                                global_rows[audit_sample],
                                selected_cols[audit_sample],
                            ],
                            dtype=np.uint8,
                        ).copy(),
                    })

            center = np.asarray(image["center"], dtype=np.float64)
            to_camera_x = center[0] - x[in_frame]
            to_camera_y = center[1] - y[in_frame]
            to_camera_z = center[2] - z[in_frame]
            distance = np.sqrt(
                to_camera_x * to_camera_x
                + to_camera_y * to_camera_y
                + to_camera_z * to_camera_z
            )
            surface_dot = (
                nx[mask][in_frame] * to_camera_x
                + ny[mask][in_frame] * to_camera_y
                + nz[mask][in_frame] * to_camera_z
            )
            cosine = np.clip(surface_dot / np.maximum(distance, 1e-6), 0.0, 1.0)
            incidence = np.degrees(np.arccos(cosine))
            boundary_distance = np.minimum.reduce(
                (
                    source_u,
                    source_v,
                    float(camera["w"]) - 1.0 - source_u,
                    float(camera["h"]) - 1.0 - source_v,
                )
            )
            weight = np.asarray(winner_weight[row0:projection_row1])[mask][in_frame]
            error_millipixels = _sparse_error_millipixels(
                sparse_error.get(int(image["image_id"]))
            )
            geometry[selected_rows, selected_cols, 0] = np.clip(
                np.rint(incidence * 100.0), 0, 65534
            ).astype(np.uint16)
            geometry[selected_rows, selected_cols, 1] = np.clip(
                np.rint(distance * 100.0), 0, 65534
            ).astype(np.uint16)
            geometry[selected_rows, selected_cols, 2] = np.clip(
                np.rint(boundary_distance), 0, 65534
            ).astype(np.uint16)
            geometry[selected_rows, selected_cols, 3] = np.clip(
                np.rint(weight * 10000.0), 0, 65534
            ).astype(np.uint16)
            if error_millipixels is not None:
                geometry[selected_rows, selected_cols, 4] = np.uint16(
                    error_millipixels
                )
            encoded_count += int((selected_rows < write_rows).sum())

        jacobian, maximum_stretch, measurable_jacobian = _winner_warp_jacobian(
            encoded_u,
            encoded_v,
            ids,
            valid_tile,
            write_rows=write_rows,
        )
        jacobian_count += int(measurable_jacobian.sum())
        nonpositive_jacobian_count += int(
            (measurable_jacobian & (jacobian <= 0.0)).sum()
        )
        extreme_stretch_count += int(
            (measurable_jacobian & (maximum_stretch > 6.0)).sum()
        )

        coordinate_ds.GetRasterBand(1).WriteArray(encoded_u[:write_rows], 0, row0)
        coordinate_ds.GetRasterBand(2).WriteArray(encoded_v[:write_rows], 0, row0)
        for band_index in range(5):
            geometry_ds.GetRasterBand(band_index + 1).WriteArray(
                geometry[:write_rows, :, band_index], 0, row0
            )
        warp_ds.GetRasterBand(1).WriteArray(jacobian, 0, row0)
        warp_ds.GetRasterBand(2).WriteArray(maximum_stretch, 0, row0)
        print(
            f"[ortho] winner provenance {row0 // tile_rows + 1}/"
            f"{math.ceil(height / tile_rows)} windows; rows={row0 + 1}-{row1}"
        )
    coordinate_ds.FlushCache()
    geometry_ds.FlushCache()
    warp_ds.FlushCache()
    coordinate_ds = None
    geometry_ds = None
    warp_ds = None
    os.replace(coordinate_tmp, coordinate_path)
    os.replace(geometry_tmp, geometry_path)
    os.replace(warp_tmp, warp_path)
    observation_agreement = (
        _audit_published_source_observations(
            gdal=gdal,
            observations=observation_samples,
            image_by_winner=image_by_winner,
            images_dir=Path(images_dir),
            radiometric=dict(radiometric or {}),
            scalar_means=dict(scalar_means or {}),
            global_median=float(global_median),
        )
        if published_rgb is not None and images_dir is not None
        else {
            "status": "not_observable",
            "reason": "Published RGB or source-image directory was not supplied",
            "sampled_pixel_count": 0,
        }
    )
    return {
        "schema": "dronestrata.winner-observation-provenance/v1",
        "source_pixel_artifact": coordinate_path.name,
        "observation_geometry_artifact": geometry_path.name,
        "warp_jacobian_artifact": warp_path.name,
        "encoded_pixel_count": encoded_count,
        "invalid_projection_count": invalid_projection_count,
        "source_pixel_scale": "1/8 pixel",
        "geometry_bands": list(geometry_descriptions),
        "warp_jacobian": {
            "measurable_pixel_count": jacobian_count,
            "nonpositive_pixel_count": nonpositive_jacobian_count,
            "nonpositive_fraction": (
                nonpositive_jacobian_count / jacobian_count
                if jacobian_count else None
            ),
            "extreme_stretch_pixel_count": extreme_stretch_count,
            "extreme_stretch_fraction": (
                extreme_stretch_count / jacobian_count
                if jacobian_count else None
            ),
            "extreme_stretch_threshold_source_pixels_per_output_pixel": 6.0,
            "coordinate_quantization_source_pixels": 0.125,
            "bands": list(warp_descriptions),
        },
        "published_source_observation_agreement": observation_agreement,
        "winner_id_mapping": [
            {
                "winner_id": index,
                "colmap_image_id": int(image["image_id"]),
                "camera_id": int(image["camera_id"]),
                "name": str(image["name"]),
                "mean_sparse_track_reprojection_error_px": sparse_error.get(
                    int(image["image_id"])
                ),
            }
            for index, image in image_by_winner.items()
        ],
    }


def relative_evidence_confidence(
    valid: np.ndarray,
    overlap: np.ndarray,
    raw_surface_support: np.ndarray,
    bounded_surface_support: np.ndarray,
    *,
    best_view_weight: np.ndarray | None = None,
    multiview_difference: np.ndarray | None = None,
) -> np.ndarray:
    """Return a 0..100 evidence score, not a positional-accuracy claim.

    Zero is NoData. A single source view and bounded DSM fill remain visibly
    lower-confidence even when they are valid enough to publish. Independent
    overlap raises confidence; measured disagreement lowers it.
    """

    arrays = (valid, overlap, raw_surface_support, bounded_surface_support)
    if any(array.shape != valid.shape for array in arrays):
        raise ValueError("Confidence inputs must share one raster shape.")
    count = np.asarray(overlap, dtype=np.uint16)
    score = np.where(
        count >= 5,
        90.0,
        np.where(count >= 3, 84.0, np.where(count == 2, 70.0, np.where(count == 1, 48.0, 0.0))),
    ).astype(np.float32)
    if best_view_weight is not None:
        if best_view_weight.shape != valid.shape:
            raise ValueError("Best-view confidence input must match the validity raster.")
        score += np.clip(np.asarray(best_view_weight, dtype=np.float32), 0.0, 1.0) * 8.0
    if multiview_difference is not None:
        if multiview_difference.shape != valid.shape:
            raise ValueError("Multiview difference input must match the validity raster.")
        disagreement_penalty = np.clip(np.asarray(multiview_difference, dtype=np.float32) / 80.0, 0.0, 1.0) * 30.0
        score -= np.where(count >= 2, disagreement_penalty, 0.0)
    # A bounded interpolation can support orthorectification across a small
    # validated gap, but it must never look as certain as measured DSM support.
    score = np.where(raw_surface_support, score, np.minimum(score, 55.0))
    usable = np.asarray(valid, dtype=bool) & np.asarray(bounded_surface_support, dtype=bool) & (count > 0)
    return np.where(usable, np.clip(np.rint(score), 1, 100), 0).astype(np.uint8)


def encode_rgba_output_tile(
    rgb: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode straight alpha without conflating valid black RGB with NoData."""

    values = np.asarray(rgb)
    mask = np.asarray(valid, dtype=bool)
    if values.ndim != 3 or values.shape[:2] != mask.shape or values.shape[2] != 3:
        raise ValueError("Output RGB must be HxWx3 and match the validity mask")
    encoded_rgb = np.clip(values, 0, 255).astype(np.uint8)
    encoded_rgb[~mask] = 0
    alpha = np.where(mask, 255, 0).astype(np.uint8)
    return encoded_rgb, alpha


def summarize_confidence_histogram(
    histogram: np.ndarray,
    *,
    value_sum: int,
    value_count: int,
    low_confidence_count: int,
    measured_surface_count: int,
    bounded_fill_count: int,
    pdal_neighborhood_count: int = 0,
) -> dict[str, int | float | None]:
    """Summarize one complete confidence histogram with consistency checks."""

    counts = np.asarray(histogram, dtype=np.int64)
    if counts.shape != (101,) or np.any(counts < 0):
        raise ValueError("Confidence histogram must contain 101 non-negative bins")
    histogram_count = int(counts[1:].sum(dtype=np.int64))
    if int(counts[0]) != 0 or histogram_count != int(value_count):
        raise ValueError("Confidence histogram and valid-pixel count disagree")
    if not 0 <= int(low_confidence_count) <= int(value_count):
        raise ValueError("Low-confidence count is outside the valid-pixel domain")
    if not 0 <= int(measured_surface_count) <= int(value_count):
        raise ValueError("Measured-surface count is outside the valid-pixel domain")
    if not 0 <= int(pdal_neighborhood_count) <= int(value_count):
        raise ValueError("PDAL-neighborhood count is outside the valid-pixel domain")
    if not 0 <= int(bounded_fill_count) <= int(value_count):
        raise ValueError("Bounded-fill count is outside the valid-pixel domain")
    if (
        int(measured_surface_count)
        + int(pdal_neighborhood_count)
        + int(bounded_fill_count)
        > int(value_count)
    ):
        raise ValueError("DSM support-origin counts overlap or exceed the valid-pixel domain")
    weighted_sum = int(np.dot(np.arange(101, dtype=np.int64), counts))
    if weighted_sum != int(value_sum):
        raise ValueError("Confidence histogram and value sum disagree")

    cumulative = np.cumsum(counts)

    def quantile(fraction: float) -> int | None:
        if value_count <= 0:
            return None
        return int(np.searchsorted(cumulative, math.ceil(value_count * fraction)))

    return {
        "valid_pixel_count": int(value_count),
        "mean": round(value_sum / value_count, 2) if value_count else None,
        "p10": quantile(0.10),
        "median": quantile(0.50),
        "low_confidence_fraction": (
            round(low_confidence_count / value_count, 4) if value_count else None
        ),
        "measured_dsm_fraction": (
            round(measured_surface_count / value_count, 4) if value_count else None
        ),
        "pdal_neighborhood_fallback_fraction": (
            round(pdal_neighborhood_count / value_count, 4) if value_count else None
        ),
        "bounded_fill_fraction": (
            round(bounded_fill_count / value_count, 4) if value_count else None
        ),
    }


def laplacian_variance(gray: np.ndarray, valid: np.ndarray) -> float:
    """Sharpness metric: variance of the Laplacian over valid pixels."""
    lap = (-4.0 * gray
           + np.roll(gray, 1, 0) + np.roll(gray, -1, 0)
           + np.roll(gray, 1, 1) + np.roll(gray, -1, 1))
    core = valid & np.roll(valid, 1, 0) & np.roll(valid, -1, 0) & np.roll(valid, 1, 1) & np.roll(valid, -1, 1)
    return float(lap[core].var()) if core.any() else 0.0


def seam_contrast_metrics(
    rgb: np.ndarray,
    winner_id: np.ndarray,
    valid: np.ndarray,
    *,
    tile_rows: int = 256,
) -> dict[str, int | float | None]:
    """Measure source-boundary contrast in both axes without losing tile edges."""

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Seam RGB must be an HxWx3 array")
    if winner_id.shape != rgb.shape[:2] or valid.shape != rgb.shape[:2]:
        raise ValueError("Seam RGB, winner IDs, and validity must share one grid")
    if tile_rows <= 0:
        raise ValueError("Seam tile height must be positive")

    interior_sum = boundary_sum = 0.0
    interior_count = boundary_count = 0
    previous_gray = previous_ids = previous_valid = None

    def accumulate(
        left_gray: np.ndarray,
        right_gray: np.ndarray,
        left_ids: np.ndarray,
        right_ids: np.ndarray,
        left_valid: np.ndarray,
        right_valid: np.ndarray,
    ) -> None:
        nonlocal interior_sum, boundary_sum, interior_count, boundary_count
        comparable = left_valid & right_valid & (left_ids > 0) & (right_ids > 0)
        same = comparable & (left_ids == right_ids)
        seam = comparable & (left_ids != right_ids)
        gradient = np.abs(left_gray - right_gray)
        interior_sum += float(gradient[same].sum(dtype=np.float64))
        boundary_sum += float(gradient[seam].sum(dtype=np.float64))
        interior_count += int(same.sum())
        boundary_count += int(seam.sum())

    for row0, row1, _, _ in _row_windows(valid.shape[0], tile_rows):
        gray = np.asarray(rgb[row0:row1], dtype=np.float32).mean(axis=2)
        ids = np.asarray(winner_id[row0:row1])
        valid_tile = np.asarray(valid[row0:row1], dtype=bool)
        if gray.shape[1] > 1:
            accumulate(
                gray[:, :-1],
                gray[:, 1:],
                ids[:, :-1],
                ids[:, 1:],
                valid_tile[:, :-1],
                valid_tile[:, 1:],
            )
        if gray.shape[0] > 1:
            accumulate(
                gray[:-1],
                gray[1:],
                ids[:-1],
                ids[1:],
                valid_tile[:-1],
                valid_tile[1:],
            )
        if previous_gray is not None and gray.shape[0]:
            accumulate(
                previous_gray,
                gray[0],
                previous_ids,
                ids[0],
                previous_valid,
                valid_tile[0],
            )
        if gray.shape[0]:
            previous_gray = gray[-1].copy()
            previous_ids = ids[-1].copy()
            previous_valid = valid_tile[-1].copy()

    interior_gradient = interior_sum / interior_count if interior_count else 0.0
    boundary_gradient = boundary_sum / boundary_count if boundary_count else 0.0
    return {
        "seam_boundary_gradient": round(boundary_gradient, 2),
        "interior_gradient": round(interior_gradient, 2),
        "seam_visibility_ratio": (
            round(boundary_gradient / interior_gradient, 3)
            if interior_gradient > 0.0 and boundary_count
            else None
        ),
        "seam_boundary_comparison_count": boundary_count,
        "interior_comparison_count": interior_count,
    }


def tiled_image_metrics(
    rgb: np.ndarray,
    valid: np.ndarray,
    overlap: np.ndarray,
    footprint_union: np.ndarray,
    *,
    tile_rows: int = 256,
) -> dict:
    """Compute full-resolution product metrics without full-canvas temporaries."""
    height, width = valid.shape
    valid_count = union_count = covered_union_count = 0
    overlap_sum = 0.0
    color_sum = np.zeros(3, dtype=np.float64)
    color_sq_sum = np.zeros(3, dtype=np.float64)
    lap_sum = lap_sq_sum = 0.0
    lap_count = 0
    for row0, row1, _, _ in _row_windows(height, tile_rows):
        valid_tile = np.asarray(valid[row0:row1], dtype=bool)
        union_tile = np.asarray(footprint_union[row0:row1], dtype=bool)
        count = int(valid_tile.sum())
        valid_count += count
        union_count += int(union_tile.sum())
        covered_union_count += int((valid_tile & union_tile).sum())
        if count:
            overlap_sum += float(np.asarray(overlap[row0:row1])[valid_tile].sum(dtype=np.float64))
            rgb_tile = np.asarray(rgb[row0:row1], dtype=np.float64)
            values = rgb_tile[valid_tile]
            color_sum += values.sum(axis=0, dtype=np.float64)
            color_sq_sum += np.square(values).sum(axis=0, dtype=np.float64)

        row_indices = np.mod(np.arange(row0 - 1, row1 + 1), height)
        gray_ext = np.asarray(rgb[row_indices], dtype=np.float32).mean(axis=2)
        valid_ext = np.asarray(valid[row_indices], dtype=bool)
        gray_center = gray_ext[1:-1]
        valid_center = valid_ext[1:-1]
        lap = (
            -4.0 * gray_center + gray_ext[:-2] + gray_ext[2:]
            + np.roll(gray_center, 1, axis=1) + np.roll(gray_center, -1, axis=1)
        )
        core = (
            valid_center & valid_ext[:-2] & valid_ext[2:]
            & np.roll(valid_center, 1, axis=1) & np.roll(valid_center, -1, axis=1)
        )
        if core.any():
            lap_values = lap[core].astype(np.float64)
            lap_sum += float(lap_values.sum(dtype=np.float64))
            lap_sq_sum += float(np.square(lap_values).sum(dtype=np.float64))
            lap_count += int(lap_values.size)
    color_mean = color_sum / valid_count if valid_count else None
    color_variance = np.maximum(color_sq_sum / valid_count - np.square(color_mean), 0.0) if valid_count else None
    lap_variance = max(0.0, lap_sq_sum / lap_count - (lap_sum / lap_count) ** 2) if lap_count else 0.0
    return {
        "valid_count": valid_count,
        "coverage_within_footprint_union": covered_union_count / max(1, union_count),
        "coverage_of_canvas": valid_count / max(1, width * height),
        "mean_overlap_where_valid": overlap_sum / valid_count if valid_count else 0.0,
        "sharpness_laplacian_var": lap_variance,
        "color_mean_rgb": color_mean.tolist() if color_mean is not None else None,
        "color_std_rgb": np.sqrt(color_variance).tolist() if color_variance is not None else None,
    }


def bilinear(arr: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear sample of a 2D array at float pixel coords (out-of-range clamped)."""
    h, w = arr.shape[:2]
    px = np.clip(px, 0, w - 1.001)
    py = np.clip(py, 0, h - 1.001)
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = (px - x0).astype(np.float32)
    fy = (py - y0).astype(np.float32)
    if arr.ndim == 2:
        a = arr[y0, x0]; b = arr[y0, x0 + 1]; c = arr[y0 + 1, x0]; d = arr[y0 + 1, x0 + 1]
        return (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy)
    out = np.empty(px.shape + (arr.shape[2],), dtype=np.float32)
    for ch in range(arr.shape[2]):
        band = arr[:, :, ch]
        a = band[y0, x0]; b = band[y0, x0 + 1]; c = band[y0 + 1, x0]; d = band[y0 + 1, x0 + 1]
        out[..., ch] = (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy)
    return out


def classify_projected_visibility(
    projected: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    camera_depth: np.ndarray,
    z_buffer: np.ndarray,
    *,
    visibility_bin: int,
    grid_width: int,
    grid_height: int,
    tolerance_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return strict-visible and projected-but-occluded masks.

    The occluded mask remains populated when a complete processing window has
    no strict-visible cell, preventing chunk-boundary-dependent provenance.
    """

    projected_mask = np.asarray(projected, dtype=bool)
    if (
        u.shape != projected_mask.shape
        or v.shape != projected_mask.shape
        or camera_depth.shape != projected_mask.shape
    ):
        raise ValueError("Visibility arrays must share one shape")
    if int(grid_width) <= 0 or int(grid_height) <= 0:
        raise ValueError("Visibility grid dimensions must be positive")
    strict = np.zeros_like(projected_mask)
    if projected_mask.any():
        source_x = np.clip(
            (u[projected_mask] / max(1, int(visibility_bin))).astype(np.int64),
            0,
            int(grid_width) - 1,
        )
        source_y = np.clip(
            (v[projected_mask] / max(1, int(visibility_bin))).astype(np.int64),
            0,
            int(grid_height) - 1,
        )
        accepted = (
            camera_depth[projected_mask]
            <= z_buffer[source_y * int(grid_width) + source_x]
            + max(0.0, float(tolerance_m))
        )
        indices = np.flatnonzero(projected_mask)
        strict.flat[indices[accepted]] = True
    return strict, projected_mask & ~strict


def observed_qa_expected_domain(
    projected_count: np.ndarray,
    flat_footprint_count: np.ndarray,
) -> np.ndarray:
    """Keep missing projection surfaces inside an independent QA denominator."""

    projected = np.asarray(projected_count)
    flat = np.asarray(flat_footprint_count)
    if projected.shape != flat.shape:
        raise ValueError("Projected and flat-footprint counts must share one grid")
    return (projected > 0) | (flat >= 2)


def rasterize_quad(
    mask: np.ndarray,
    quad_px: np.ndarray,
    *,
    row_chunk: int = 512,
    count_mask: np.ndarray | None = None,
) -> None:
    """Rasterize a convex quad into its union and optional overlap count."""
    h, w = mask.shape
    if count_mask is not None and count_mask.shape != mask.shape:
        raise ValueError("Footprint union and count rasters must share one grid")
    xmin = max(0, int(np.floor(quad_px[:, 0].min())))
    xmax = min(w - 1, int(np.ceil(quad_px[:, 0].max())))
    ymin = max(0, int(np.floor(quad_px[:, 1].min())))
    ymax = min(h - 1, int(np.ceil(quad_px[:, 1].max())))
    if xmin > xmax or ymin > ymax:
        return
    clockwise = _quad_is_cw(quad_px)
    xs = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :]
    for row0 in range(ymin, ymax + 1, max(1, row_chunk)):
        row1 = min(ymax + 1, row0 + max(1, row_chunk))
        ys = np.arange(row0, row1, dtype=np.float32)[:, None]
        inside = np.ones((row1 - row0, xmax - xmin + 1), dtype=bool)
        for i in range(4):
            x1, y1 = quad_px[i]
            x2, y2 = quad_px[(i + 1) % 4]
            cross = (x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1)
            inside &= (cross <= 0) if clockwise else (cross >= 0)
        mask[row0:row1, xmin:xmax + 1] |= inside
        if count_mask is not None:
            window = count_mask[row0:row1, xmin:xmax + 1]
            count_mask[row0:row1, xmin:xmax + 1] = np.minimum(
                window.astype(np.uint16) + inside.astype(np.uint16),
                255,
            ).astype(np.uint8)


def _quad_is_cw(quad: np.ndarray) -> bool:
    s = 0.0
    for i in range(4):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % 4]
        s += (x2 - x1) * (y2 + y1)
    return s > 0


def _registered_camera_footprint_union_mask(
    images: list[dict],
    cameras: dict[int, dict],
    *,
    z_plane: float,
    geotransform: tuple[float, ...],
    shape: tuple[int, int],
    diagnostics: dict[str, object] | None = None,
) -> tuple[np.ndarray, int]:
    """Rasterize registered camera footprints on the DSM grid."""
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("DSM support-mask shape must be two positive dimensions")
    if len(geotransform) != 6:
        raise ValueError("DSM support-mask geotransform must contain six values")
    if abs(float(geotransform[2])) > 1e-9 or abs(float(geotransform[4])) > 1e-9:
        raise ValueError("DSM support-mask geotransform must be north-up")
    pixel_width = float(geotransform[1])
    pixel_height = float(geotransform[5])
    if pixel_width <= 0 or pixel_height >= 0:
        raise ValueError("DSM support-mask pixel sizes must be positive X and negative Y")

    mask = np.zeros(shape, dtype=bool)
    usable_footprints = 0
    clipped_names: list[str] = []
    unusable: list[dict[str, str]] = []
    for image in images:
        image_name = str(image.get("name") or f"image-{image.get('camera_id', 'unknown')}")
        camera = cameras.get(int(image["camera_id"]))
        if camera is None:
            unusable.append({"name": image_name, "reason": "missing_camera_model"})
            continue
        quad = distorted_footprint_on_plane(image, camera, float(z_plane))
        if quad is None or not np.isfinite(quad).all():
            unusable.append({"name": image_name, "reason": "degenerate_or_behind_surface_plane"})
            continue
        quad_px = np.stack([
            (quad[:, 0] - float(geotransform[0])) / pixel_width - 0.5,
            (quad[:, 1] - float(geotransform[3])) / pixel_height - 0.5,
        ], axis=1)
        area_px = 0.5 * abs(
            float(np.dot(quad_px[:, 0], np.roll(quad_px[:, 1], -1)))
            - float(np.dot(quad_px[:, 1], np.roll(quad_px[:, 0], -1)))
        )
        if area_px <= 1e-6:
            unusable.append({"name": image_name, "reason": "degenerate_pixel_footprint"})
            continue
        if (
            float(quad_px[:, 0].max()) < 0.0
            or float(quad_px[:, 0].min()) > shape[1] - 1
            or float(quad_px[:, 1].max()) < 0.0
            or float(quad_px[:, 1].min()) > shape[0] - 1
        ):
            unusable.append({"name": image_name, "reason": "outside_dsm_grid"})
            continue
        if (
            float(quad_px[:, 0].min()) < 0.0
            or float(quad_px[:, 0].max()) > shape[1] - 1
            or float(quad_px[:, 1].min()) < 0.0
            or float(quad_px[:, 1].max()) > shape[0] - 1
        ):
            clipped_names.append(image_name)
        rasterize_quad(mask, quad_px)
        usable_footprints += 1
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update({
            "registered_camera_count": len(images),
            "usable_camera_footprint_count": usable_footprints,
            "unusable_camera_footprint_count": len(unusable),
            "unusable_camera_footprints": unusable,
            "clipped_camera_footprint_count": len(clipped_names),
            "clipped_camera_footprint_names": clipped_names,
            "all_registered_camera_footprints_usable": usable_footprints == len(images),
        })
    return mask, usable_footprints


def _dsm_support_metrics(
    raw_support: np.ndarray,
    bounded_support: np.ndarray,
    footprint_union_mask: np.ndarray,
    *,
    geotransform: tuple[float, ...] | None = None,
) -> dict[str, object]:
    """Measure DSM support in the camera domain and retain canvas diagnostics."""
    if raw_support.shape != bounded_support.shape or raw_support.shape != footprint_union_mask.shape:
        raise ValueError("DSM support and footprint-union masks must have identical shapes")
    if raw_support.ndim != 2 or raw_support.size == 0:
        raise ValueError("DSM support masks must be non-empty two-dimensional arrays")

    raw = np.asarray(raw_support, dtype=bool)
    bounded = np.asarray(bounded_support, dtype=bool)
    domain = np.asarray(footprint_union_mask, dtype=bool)
    full_extent_cell_count = int(raw.size)
    footprint_union_cell_count = int(np.count_nonzero(domain))
    raw_full_count = int(np.count_nonzero(raw))
    bounded_full_count = int(np.count_nonzero(bounded))
    raw_domain_count = int(np.count_nonzero(raw & domain))
    bounded_domain_count = int(np.count_nonzero(bounded & domain))
    unsupported = domain & ~bounded
    unsupported_count = footprint_union_cell_count - bounded_domain_count
    unsupported_bbox_pixel: list[int] | None = None
    unsupported_bbox_local_map: list[float] | None = None
    row_has_unsupported = np.any(unsupported, axis=1)
    col_has_unsupported = np.any(unsupported, axis=0)
    if row_has_unsupported.any() and col_has_unsupported.any():
        rows = np.flatnonzero(row_has_unsupported)
        cols = np.flatnonzero(col_has_unsupported)
        col0, col1 = int(cols[0]), int(cols[-1]) + 1
        row0, row1 = int(rows[0]), int(rows[-1]) + 1
        unsupported_bbox_pixel = [col0, row0, col1, row1]
        if geotransform is not None:
            if len(geotransform) != 6:
                raise ValueError("DSM support geotransform must contain six values")
            gt = tuple(float(value) for value in geotransform)
            if abs(gt[2]) > 1e-9 or abs(gt[4]) > 1e-9 or gt[1] <= 0 or gt[5] >= 0:
                raise ValueError("DSM support geotransform must be north-up")
            unsupported_bbox_local_map = [
                gt[0] + col0 * gt[1],
                gt[3] + row1 * gt[5],
                gt[0] + col1 * gt[1],
                gt[3] + row0 * gt[5],
            ]
    component_target_max = 256
    component_downsample_factor = max(1, int(np.ceil(max(raw.shape) / component_target_max)))

    return {
        "support_denominator": "registered_camera_footprint_union_cells",
        "support_mask": "registered_camera_footprint_union_at_dsm_resolution",
        "footprint_union_cell_count": footprint_union_cell_count,
        "full_extent_cell_count": full_extent_cell_count,
        "raw_supported_cell_count_within_footprint_union": raw_domain_count,
        "bounded_supported_cell_count_within_footprint_union": bounded_domain_count,
        "raw_supported_cell_count_full_extent": raw_full_count,
        "bounded_supported_cell_count_full_extent": bounded_full_count,
        "unsupported_within_footprint_cell_count": unsupported_count,
        "unsupported_within_footprint_fraction": (
            unsupported_count / footprint_union_cell_count if footprint_union_cell_count else 0.0
        ),
        "unsupported_bbox_pixel": unsupported_bbox_pixel,
        "unsupported_bbox_pixel_convention": "[column_min,row_min,column_max_exclusive,row_max_exclusive]",
        "unsupported_bbox_local_map_xy": unsupported_bbox_local_map,
        "unsupported_bbox_local_map_convention": "[x_min,y_min,x_max,y_max] at DSM cell edges",
        "largest_unsupported_component_fraction_of_unsupported_cells_downsampled": (
            largest_fragment_fraction(unsupported, target_max=component_target_max) if unsupported_count else 0.0
        ),
        "unsupported_component_downsample_factor": component_downsample_factor,
        "unsupported_component_connectivity": 4,
        "raw_support_fraction": raw_domain_count / footprint_union_cell_count if footprint_union_cell_count else 0.0,
        "bounded_support_fraction": (
            bounded_domain_count / footprint_union_cell_count if footprint_union_cell_count else 0.0
        ),
        "raw_support_fraction_full_extent": raw_full_count / full_extent_cell_count,
        "bounded_support_fraction_full_extent": bounded_full_count / full_extent_cell_count,
    }


def _targeted_acquisition_evidence(
    images: list[dict],
    cameras: dict[int, dict],
    support_plane_z: float,
) -> tuple[AcquisitionEvidence | None, float | None]:
    """Derive capture geometry and strip heading from the registered dataset."""
    widths: list[float] = []
    heights: list[float] = []
    for image in images:
        camera = cameras.get(int(image["camera_id"]))
        if camera is None:
            continue
        quad = distorted_footprint_on_plane(image, camera, support_plane_z)
        if quad is None or not np.isfinite(quad).all():
            continue
        widths.extend([
            float(np.linalg.norm(quad[1] - quad[0])),
            float(np.linalg.norm(quad[2] - quad[3])),
        ])
        heights.extend([
            float(np.linalg.norm(quad[2] - quad[1])),
            float(np.linalg.norm(quad[3] - quad[0])),
        ])
    if not widths or not heights:
        return None, None
    footprint_width_m = float(np.median(np.asarray(widths, dtype=np.float64)))
    footprint_height_m = float(np.median(np.asarray(heights, dtype=np.float64)))
    source_width = max((int(camera.get("w") or 0) for camera in cameras.values()), default=0)
    source_height = max((int(camera.get("h") or 0) for camera in cameras.values()), default=0)
    standard_timed_mode = source_width * source_height <= 20_000_000
    acquisition = AcquisitionEvidence(
        footprint_width_m=footprint_width_m,
        footprint_height_m=footprint_height_m,
        forward_overlap=0.85,
        side_overlap=0.80,
        requested_speed_mps=4.0,
        minimum_capture_interval_s=2.0 if standard_timed_mode else 5.0,
        nominal_flight_time_min=21.0,
        battery_reserve_fraction=0.25,
        minimum_consensus_views=3,
        camera_name="DJI FC9313 / Mini 5 Pro dataset-observed camera",
        camera_mode=(
            f"{source_width}x{source_height} timed photo"
            if source_width and source_height else "dataset-observed timed photo"
        ),
        provenance=(
            "Footprint dimensions are medians of the registered camera projections at the measured support plane. "
            "Capture interval and standard-battery duration use the DJI Mini 5 Pro manufacturer specification; "
            "overlap is a conservative recovery constraint for this failed forest reconstruction, not a universal preset."
        ),
    )
    heading = dominant_undirected_heading([
        (float(image["center"][0]), float(image["center"][1]))
        for image in images
        if np.asarray(image.get("center")).shape == (3,)
    ])
    return acquisition, heading


def _targeted_infill_evidence(
    bounded_support: np.ndarray,
    support_domain: np.ndarray,
    *,
    images: list[dict],
    cameras: dict[int, dict],
    support_plane_z: float,
    geotransform: tuple[float, ...],
    epsg: int,
) -> dict[str, object]:
    """Turn remaining surface gaps into a small, evidence-tied field plan."""

    acquisition, _ = _targeted_acquisition_evidence(images, cameras, support_plane_z)
    if acquisition is None:
        return {
            "schema": "dronestrata.targeted-infill-plan/v1",
            "status": "unavailable",
            "reason": "Registered camera footprints could not provide a defensible capture-geometry estimate.",
        }
    plan = plan_targeted_infill(
        bounded_support,
        support_domain,
        geotransform=geotransform,
        epsg=epsg,
        acquisition=acquisition,
        minimum_component_area_m2=25.0,
    )
    plan["software_recovery_precondition"] = {
        "required": True,
        "message": (
            "Do not fly this plan until saved depth maps and conservative fusion have been verified and exhausted; "
            "software-side recovery is less costly than reacquisition."
        ),
    }
    return plan


def _targeted_alignment_infill_evidence(
    displacement: dict[str, object] | None,
    *,
    images: list[dict],
    cameras: dict[int, dict],
    support_plane_z: float,
    geotransform: tuple[float, ...],
    epsg: int,
) -> dict[str, object] | None:
    """Map unresolved fixed-domain QA windows to perpendicular tie strips."""

    if not isinstance(displacement, dict):
        return None
    acquisition, heading = _targeted_acquisition_evidence(images, cameras, support_plane_z)
    if acquisition is None or heading is None:
        return None
    risk_reasons = {
        "ambiguous_repeated_texture",
        "low_texture",
        "missing_rgb",
        "missing_runner_up",
        "weak_correlation",
    }
    risk_points: list[dict[str, object]] = []
    for window in displacement.get("windows") or []:
        if not isinstance(window, dict):
            continue
        reason = str(window.get("reason") or "")
        severe_measured = (
            window.get("status") == "measured"
            and isinstance(window.get("magnitude_px"), (int, float))
            and float(window["magnitude_px"]) > 24.0
        )
        if reason not in risk_reasons and not severe_measured:
            continue
        col = window.get("x_px")
        row = window.get("y_px")
        if not isinstance(col, (int, float)) or not isinstance(row, (int, float)):
            continue
        risk_points.append({
            "window_index": window.get("index"),
            "reason": "measured_large_displacement" if severe_measured else reason,
            "projected_x": float(geotransform[0]) + (float(col) + 0.5) * float(geotransform[1]),
            "projected_y": float(geotransform[3]) + (float(row) + 0.5) * float(geotransform[5]),
            "measured_displacement_m": window.get("magnitude_m"),
        })
    plan = plan_targeted_alignment_infill(
        risk_points,
        epsg=epsg,
        acquisition=acquisition,
        existing_flight_heading_deg=heading,
    )
    plan["source_metric"] = {
        "schema": displacement.get("schema"),
        "method_version": displacement.get("method_version"),
        "planned_window_count": displacement.get("planned_window_count"),
        "measured_window_count": displacement.get("measured_window_count"),
        "rejection_counts": displacement.get("rejection_counts"),
    }
    return plan


def _write_targeted_infill_artifacts(
    debug_dir: Path,
    plan: dict[str, object],
    *,
    output_projection: str,
    osr,
) -> None:
    """Persist the numerical plan and a WGS84 map overlay atomically."""

    _write_json_atomic(debug_dir / "targeted_infill_plan.json", plan)
    features: list[dict[str, object]] = []
    transform = None
    if output_projection:
        source = osr.SpatialReference()
        source.ImportFromWkt(output_projection)
        target = osr.SpatialReference()
        target.ImportFromEPSG(4326)
        if hasattr(source, "SetAxisMappingStrategy"):
            source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        transform = osr.CoordinateTransformation(source, target)

    def wgs84(point: list[float]) -> list[float]:
        if transform is None:
            return [float(point[0]), float(point[1])]
        lon, lat, *_ = transform.TransformPoint(float(point[0]), float(point[1]))
        return [float(lon), float(lat)]

    for component in plan.get("components") or []:
        if not isinstance(component, dict):
            continue
        bounds = component.get("projected_bounds")
        if isinstance(bounds, list) and len(bounds) == 4:
            xmin, ymin, xmax, ymax = (float(value) for value in bounds)
            ring = [
                wgs84([xmin, ymin]), wgs84([xmax, ymin]), wgs84([xmax, ymax]),
                wgs84([xmin, ymax]), wgs84([xmin, ymin]),
            ]
            features.append({
                "type": "Feature",
                "properties": {
                    "id": component.get("id"),
                    "kind": "unresolved_support_gap",
                    "classification": component.get("classification"),
                    "area_m2": component.get("area_m2"),
                },
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            })
        for index, line in enumerate(component.get("flight_lines_projected") or [], start=1):
            if not isinstance(line, list) or len(line) < 2:
                continue
            features.append({
                "type": "Feature",
                "properties": {
                    "id": component.get("id"),
                    "kind": "suggested_infill_line",
                    "line_index": index,
                    "automatic_aircraft_control": False,
                },
                "geometry": {"type": "LineString", "coordinates": [wgs84(point) for point in line]},
            })
    _write_json_atomic(debug_dir / "targeted_infill.geojson", {
        "type": "FeatureCollection",
        "schema": "dronestrata.targeted-infill-geojson/v1",
        "coordinate_reference": "WGS84 longitude/latitude" if transform is not None else "projected coordinates",
        "features": features,
    })


def _targeted_infill_summary(plan: dict[str, object] | None) -> dict[str, object] | None:
    """Keep actionable acquisition evidence small enough for product contracts."""

    if not isinstance(plan, dict) or plan.get("status") != "plan_required":
        return None
    estimate = plan.get("estimate")
    source_masks = plan.get("source_masks")
    precondition = plan.get("software_recovery_precondition")
    return {
        "schema": plan.get("schema"),
        "method_version": plan.get("method_version"),
        "status": "plan_required",
        "plan_type": plan.get("plan_type", "surface_support_gaps"),
        "estimate": dict(estimate) if isinstance(estimate, dict) else {},
        "source_masks": dict(source_masks) if isinstance(source_masks, dict) else {},
        "software_recovery_precondition": (
            dict(precondition) if isinstance(precondition, dict) else {}
        ),
        "plan_artifact": "QA/TargetedInfillPlan.json",
        "map_artifact": "QA/TargetedInfill.geojson",
        "automatic_aircraft_control": False,
    }


def largest_fragment_fraction(valid: np.ndarray, target_max: int = 512) -> float:
    """Largest 4-connected component / total valid, on a downsampled mask."""
    ds = max(1, int(np.ceil(max(valid.shape) / target_max)))
    m = valid[::ds, ::ds]
    total = int(m.sum())
    if total == 0:
        return 0.0
    h, w = m.shape
    seen = np.zeros_like(m, dtype=bool)
    best = 0
    for sy in range(h):
        row = m[sy] & ~seen[sy]
        if not row.any():
            continue
        for sx in np.nonzero(row)[0]:
            if seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            size = 0
            while stack:
                y, x = stack.pop()
                size += 1
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            best = max(best, size)
    return best / total


# ---------------------------------------------------------------------------
# Main pipeline (needs GDAL)
# ---------------------------------------------------------------------------


def _main() -> int:
    global _ACTIVE_ARRAY_STORE, _ACTIVE_CANDIDATE_DIR, _ACTIVE_OUTPUT_PARENT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="COLMAP TXT model dir (undistorted, geo-aligned)")
    ap.add_argument(
        "--publish-footprint",
        choices=("observed", "overlap2", "union"),
        default="observed",
        help=(
            "Publication footprint policy: 'observed' (default) publishes every pixel "
            "backed by a cited source observation and evaluates continuity on the actual "
            "per-pixel projection domain; 'overlap2' retains the legacy two-flat-footprint "
            "margin trim without coarse block suppression; 'union' retains the historical "
            "untrimmed camera-footprint behavior."
        ),
    )
    ap.add_argument("--radiometry", choices=("band", "block", "scalar"), default="band",
                    help="Exposure harmonization: per-band median gains (default), the "
                         "experimental overlap-graph gain+offset block adjustment, or the "
                         "legacy per-image scalar gain. The block solver measured as "
                         "degenerate over high-relief canopy (errors-in-variables slope "
                         "collapse) and auto-falls back to per-band gains when its "
                         "solution saturates the honesty bounds.")
    ap.add_argument("--images-dir", required=True, help="Undistorted images dir")
    ap.add_argument("--dsm", required=True, help="Raw DSM GeoTIFF from the dense cloud (may contain nodata)")
    ap.add_argument("--out-ortho", required=True)
    ap.add_argument("--out-dsm", required=True, help="Filled continuous DSM output")
    ap.add_argument("--resolution", type=float, default=0.15, help="Ortho ground resolution (m/px)")
    ap.add_argument("--debug-dir", default=None)
    ap.add_argument("--min-coverage", type=float, default=0.85, help="Fail if valid coverage within the footprint union is below this")
    ap.add_argument("--min-fragment", type=float, default=0.90, help="Fail if the largest connected valid fragment is below this fraction")
    ap.add_argument("--blend", choices=["wta", "wta-consensus", "seam-opt", "feather"], default="wta",
                    help="wta = winner-take-all seamline mosaic (each cell from the single most-nadir image; "
                         "sharp, no ghosting — residual parallax over tall canopy makes multi-image averaging smear). "
                         "feather = weighted average of all views (smoother radiometry, softer texture).")
    ap.add_argument("--no-dsm-smooth", action="store_true", help="Disable the projection-surface smoothing (median3+mean5)")
    ap.add_argument("--consensus-risk-adapt", action="store_true",
                    help="In high-parallax-risk cells (tall relief above smoothed terrain, or high measured "
                         "misregistration) lower the consensus swap threshold/eligibility so seams move off "
                         "palms and canopy cliffs; safe cells keep baseline behaviour (Zhang 2018 / Yin 2022).")
    ap.add_argument("--check-crops", default="",
                    help="Semicolon list of nx,ny normalized canvas coords; local seam-diff and sharpness are "
                         "recorded per crop in stats for do-no-harm regression gating of known hotspots.")
    ap.add_argument("--dsm-smooth-level", type=int, default=2, choices=[0, 1, 2, 3],
                    help="Projection-surface smoothing: 0=none, 1=median3, 2=median3+mean5 (baseline), "
                         "3=median3+mean5x3 (~1.5m sigma; flattens cliffs that cause local texture stretch)")
    ap.add_argument("--source-manifest", default=None,
                    help="JSON manifest of every source photo; registration/coverage gates use this denominator")
    ap.add_argument("--georef-manifest", default=None,
                    help="Accepted dronestrata.georeference/v1 manifest for global UTM publication")
    ap.add_argument("--min-registration", type=float, default=0.8,
                    help="Minimum fraction of source-manifest photos present in the selected COLMAP model")
    ap.add_argument("--min-dsm-raw-support", type=float, default=0.2,
                    help="Minimum fraction of source DSM cells supported before DroneStrata's bounded fill")
    ap.add_argument("--min-dsm-support", type=float, default=0.6,
                    help="Minimum fraction of DSM cells supported after distance-bounded interpolation")
    ap.add_argument("--dsm-fill-distance-m", type=float, default=0.0,
                    help="Maximum distance from measured DSM support; omitted uses a conservative 4 metre "
                         "radius, while any wider radius must be explicitly selected")
    ap.add_argument("--max-memory-gb", type=float, default=0.0,
                    help="Hard working-set limit; 0 uses 65%% of currently available RAM")
    ap.add_argument("--qa-overrides", default="",
                    help="Explicit JSON object of operator-approved QA override codes")
    ap.add_argument("--visibility-bin", type=int, default=2,
                    help="Source-image z-buffer bin size in pixels")
    ap.add_argument("--visibility-tolerance-m", type=float, default=1.0,
                    help="Depth tolerance for DSM visibility filtering")
    args = ap.parse_args()
    fill_option_was_supplied = any(
        token == "--dsm-fill-distance-m" or token.startswith("--dsm-fill-distance-m=")
        for token in sys.argv[1:]
    )
    if (
        not math.isfinite(args.dsm_fill_distance_m)
        or args.dsm_fill_distance_m > 50.0
        or (fill_option_was_supplied and args.dsm_fill_distance_m < 0.1)
    ):
        ap.error("--dsm-fill-distance-m must be automatic (omitted) or between 0.1 and 50 metres")
    overrides = _parse_overrides(args.qa_overrides)
    georef_manifest = _load_georef_manifest(args.georef_manifest)

    requested_ortho = Path(args.out_ortho).expanduser().resolve()
    requested_dsm = Path(args.out_dsm).expanduser().resolve()
    if requested_ortho.exists() or requested_dsm.exists():
        raise FileExistsError("Orthorectification output already exists; use a unique run/staging path")
    candidate_dir = requested_ortho.parent / f".orthorectify-stage-{uuid.uuid4().hex}"
    candidate_dir.mkdir(parents=True, exist_ok=False)
    _ACTIVE_CANDIDATE_DIR = candidate_dir
    _ACTIVE_OUTPUT_PARENT = requested_ortho.parent
    candidate_ortho = candidate_dir / "Orthomosaic.tif"
    candidate_dsm = candidate_dir / "DSM.tif"

    environment_root = Path(sys.executable).resolve().parent.parent
    proj_data = environment_root / "share" / "proj"
    gdal_data = environment_root / "share" / "gdal"
    if (proj_data / "proj.db").is_file():
        os.environ.setdefault("PROJ_DATA", str(proj_data))
        os.environ.setdefault("PROJ_LIB", str(proj_data))
    if gdal_data.is_dir():
        os.environ.setdefault("GDAL_DATA", str(gdal_data))

    from osgeo import gdal, osr

    gdal.UseExceptions()

    output_projection = ""
    if georef_manifest is not None:
        spatial_ref = osr.SpatialReference()
        if spatial_ref.ImportFromWkt(georef_manifest["wkt"]) != 0:
            raise ValueError("Georeference manifest CRS WKT cannot be parsed by GDAL")
        spatial_ref.AutoIdentifyEPSG()
        authority = spatial_ref.GetAuthorityCode("PROJCS") or spatial_ref.GetAuthorityCode(None)
        if authority is not None and int(authority) != georef_manifest["epsg"]:
            raise ValueError(
                f"Georeference WKT identifies EPSG:{authority}, expected EPSG:{georef_manifest['epsg']}"
            )
        expected_ref = osr.SpatialReference()
        if expected_ref.ImportFromEPSG(georef_manifest["epsg"]) != 0 or not spatial_ref.IsSame(expected_ref):
            raise ValueError(f"Georeference WKT is not equivalent to EPSG:{georef_manifest['epsg']}")
        if not spatial_ref.IsProjected() or not math.isclose(spatial_ref.GetLinearUnits(), 1.0, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Georeference CRS must be a projected metre-based coordinate system")
        output_projection = spatial_ref.ExportToWkt()

    model_dir = Path(args.model_dir)
    images_dir = Path(args.images_dir)
    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)

    # -- 1. Cheap structural and resource preflight ---------------------------
    ds = gdal.Open(args.dsm)
    if ds is None:
        raise RuntimeError(f"Cannot open raw DSM: {args.dsm}")
    gt = ds.GetGeoTransform()
    projection = ds.GetProjection()
    if ds.RasterCount < 1 or ds.RasterXSize <= 0 or ds.RasterYSize <= 0:
        raise ValueError("Raw DSM has no usable raster band")
    if not all(math.isfinite(float(value)) for value in gt):
        raise ValueError("Raw DSM transform contains a non-finite value")
    if abs(float(gt[2])) > 1e-9 or abs(float(gt[4])) > 1e-9 or gt[1] <= 0 or gt[5] >= 0:
        raise ValueError("Raw DSM must be a north-up metric raster with positive X and negative Y pixel size")
    dsm_output_gt = _global_geotransform(gt, georef_manifest)
    if georef_manifest is None:
        output_projection = projection
    band = ds.GetRasterBand(1)
    cams = parse_cameras_txt(model_dir / "cameras.txt")
    images = parse_images_txt(model_dir / "images.txt")
    if not cams or not images:
        raise ValueError("COLMAP model has no registered cameras or images")
    missing_camera_ids = sorted({int(image["camera_id"]) for image in images} - set(cams))
    if missing_camera_ids:
        raise ValueError(f"COLMAP images reference missing camera ids: {missing_camera_ids}")
    registered_names = {image["name"] for image in images}
    source_names = sorted(registered_names)
    dataset_fingerprint = None
    if args.source_manifest:
        manifest = json.loads(Path(args.source_manifest).read_text(encoding="utf-8"))
        manifest_images = manifest.get("images") or []
        source_names = [str(item.get("name") if isinstance(item, dict) else item) for item in manifest_images]
        source_names = [name for name in source_names if name]
        dataset_fingerprint = manifest.get("dataset_fingerprint") or (manifest.get("dataset") or {}).get("digest")
    expected_count = len(source_names)
    registered_from_source = len(registered_names.intersection(source_names)) if source_names else len(images)
    registration_ratio = registered_from_source / expected_count if expected_count else 0.0
    print(
        f"[ortho] model: {len(images)} registered images, {registered_from_source}/{expected_count} from source manifest, "
        f"{len(cams)} camera(s)"
    )

    res = float(args.resolution)
    if not math.isfinite(res) or res <= 0:
        raise ValueError("Orthomosaic resolution must be a positive finite number")
    xmin = float(gt[0])
    ymax = float(gt[3])
    xmax = xmin + float(gt[1]) * ds.RasterXSize
    ymin = ymax + float(gt[5]) * ds.RasterYSize
    W = int(math.ceil((xmax - xmin) / res))
    H = int(math.ceil((ymax - ymin) / res))
    if W <= 0 or H <= 0:
        raise ValueError("Orthomosaic canvas has invalid dimensions")
    ortho_gt = (xmin, res, 0.0, ymax, 0.0, -res)
    ortho_output_gt = _global_geotransform(ortho_gt, georef_manifest)
    print(f"[ortho] canvas {W}x{H} px @ {res:g} m ({xmax - xmin:.0f}x{ymax - ymin:.0f} m)")

    max_source_pixels = max((int(cam["w"]) * int(cam["h"]) for cam in cams.values()), default=0)
    dsm_pixels = int(ds.RasterXSize) * int(ds.RasterYSize)
    monolithic_estimate = estimate_working_set_bytes(
        W,
        H,
        dsm_pixels,
        args.blend,
        max_source_pixels=max_source_pixels,
    )
    available = available_memory_bytes()
    memory_budget = int(args.max_memory_gb * (1024 ** 3)) if args.max_memory_gb > 0 else (
        int(available * 0.65) if available else 8 * 1024 ** 3
    )
    tile_rows = 256
    tiled_estimate = estimate_tiled_working_set_bytes(
        W, H, dsm_pixels, max_source_pixels=max_source_pixels, tile_rows=tile_rows,
    )
    while tiled_estimate > memory_budget and tile_rows > 32:
        tile_rows //= 2
        tiled_estimate = estimate_tiled_working_set_bytes(
            W, H, dsm_pixels, max_source_pixels=max_source_pixels, tile_rows=tile_rows,
        )
    disk_backed = monolithic_estimate > memory_budget
    memory_estimate = tiled_estimate if disk_backed else monolithic_estimate
    memory_preflight = {
        "estimated_bytes": memory_estimate,
        "monolithic_estimated_bytes": monolithic_estimate,
        "tiled_estimated_bytes": tiled_estimate,
        "budget_bytes": memory_budget,
        "available_bytes": available,
        "renderer": "disk_backed_tiled" if disk_backed else "in_memory",
        "tile_rows": tile_rows,
        "quality_preserving": True,
        "overridden": False,
    }
    if memory_estimate > memory_budget:
        recommended = recommend_tiled_resolution_m(
            res,
            W,
            H,
            dsm_pixels,
            max_source_pixels,
            tile_rows,
            memory_budget,
        )
        if recommended is not None:
            memory_preflight["recommended_resolution_m"] = recommended
        summary = (
            f"Rendering at {res:g} m/px needs about {memory_estimate / 1024**3:.1f} GiB even with bounded tiles; "
            f"the safe budget is {memory_budget / 1024**3:.1f} GiB"
        )
        failure = {
            "code": "ortho.memory_budget",
            "message": summary,
            "overrideable": False,
            "category": "resource_preflight",
            "evidence": memory_preflight,
        }
        if debug_dir:
            _write_json_atomic(debug_dir / "stats.json", {
                "schema": "dronestrata.ortho-stats/v2",
                "dataset_fingerprint": dataset_fingerprint,
                "canvas_px": [W, H],
                "memory_preflight": memory_preflight,
                "validation_failures": [failure],
            })
        _write_stage_result(
            debug_dir, status="action_required", code="ortho.memory_budget", summary=summary,
            category="resource_preflight", exit_code=3, evidence=memory_preflight, retryable=True,
            actions=[
                {"code": "free_memory", "label": "Free memory and retry"},
                *(
                    [{"code": "change_resolution", "label": f"Use {recommended:g} m/px", "resolution_m": recommended}]
                    if recommended is not None else []
                ),
            ],
        )
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "memory_preflight")
        alternative = f"; safe alternative {recommended:g} m/px" if recommended is not None else ""
        print(f"[ortho] MEMORY PREFLIGHT: {summary}{alternative}")
        return 3

    scratch_required = estimate_tiled_scratch_bytes(W, H, args.blend) if disk_backed else 0
    # Compression is not credited because noisy canopy imagery can be close to
    # incompressible. Disk-backed state is temporary and removed before publish.
    disk_required = int(W) * int(H) * 6 + dsm_pixels * 8 + scratch_required + 256 * 1024 * 1024
    disk_free = shutil.disk_usage(candidate_dir).free
    disk_preflight = {
        "required_bytes": disk_required,
        "scratch_bytes": scratch_required,
        "free_bytes": disk_free,
        "overridden": False,
    }
    memory_preflight["disk"] = disk_preflight
    if disk_free < disk_required:
        summary = (
            f"Rendering needs about {disk_required / 1024**3:.1f} GiB of temporary space; "
            f"{disk_free / 1024**3:.1f} GiB is available"
        )
        failure = {
            "code": "ortho.disk_budget", "message": summary, "overrideable": False,
            "category": "resource_preflight", "evidence": disk_preflight,
        }
        if debug_dir:
            _write_json_atomic(debug_dir / "stats.json", {
                "schema": "dronestrata.ortho-stats/v2",
                "dataset_fingerprint": dataset_fingerprint,
                "canvas_px": [W, H],
                "memory_preflight": memory_preflight,
                "validation_failures": [failure],
            })
        _write_stage_result(
            debug_dir, status="action_required", code="ortho.disk_budget", summary=summary,
            category="resource_preflight", exit_code=3, evidence=disk_preflight, retryable=True,
            actions=[{"code": "free_disk", "label": "Free storage and retry"}],
        )
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "disk_preflight")
        print(f"[ortho] DISK PREFLIGHT: {summary}")
        return 3
    print(
        f"[ortho] renderer {memory_preflight['renderer']} with {tile_rows}-row windows; "
        f"estimated RAM {memory_estimate / 1024**3:.1f} GiB / {memory_budget / 1024**3:.1f} GiB budget, "
        f"temporary disk {disk_required / 1024**3:.1f} GiB"
    )

    memory_trace: list = []
    _memory_trace_probe(memory_trace, "preflight_done")
    # -- 2. DSM: bounded interpolation, preserving unsupported cells as nodata --
    z_raw_value = band.ReadAsArray()
    if z_raw_value is None:
        raise RuntimeError("GDAL could not read the raw DSM band")
    z_raw = z_raw_value.astype(np.float32)
    nodata = band.GetNoDataValue()
    mask_flags = int(band.GetMaskFlags())
    validity_mask_value = None
    if not (mask_flags & int(gdal.GMF_ALL_VALID)):
        validity_mask_value = band.GetMaskBand().ReadAsArray()
        if validity_mask_value is None:
            raise RuntimeError("GDAL could not read the raw DSM validity mask")
    nodata_mask = _raw_dsm_nodata_mask(
        z_raw,
        nodata_value=nodata,
        validity_mask=validity_mask_value,
    )
    rasterized_surface_support = ~nodata_mask
    count_path = Path(args.dsm).with_name("dsm_raw_count.tif")
    count_support_evidence: dict[str, object]
    if count_path.is_file():
        count_ds = gdal.Open(str(count_path), gdal.GA_ReadOnly)
        if count_ds is None:
            raise RuntimeError(f"GDAL could not open DSM point-count evidence: {count_path}")
        if (
            count_ds.RasterXSize != ds.RasterXSize
            or count_ds.RasterYSize != ds.RasterYSize
            or not np.allclose(count_ds.GetGeoTransform(), gt, atol=1e-9, rtol=0.0)
        ):
            raise ValueError("DSM point-count evidence does not match the raw DSM grid")
        count_values = count_ds.GetRasterBand(1).ReadAsArray()
        if count_values is None:
            raise RuntimeError("GDAL could not read DSM point-count evidence")
        direct_support = (
            np.isfinite(count_values)
            & (np.asarray(count_values) > 0)
            & rasterized_surface_support
        )
        count_support_evidence = {
            "status": "measured",
            "artifact": str(count_path),
            "method": "co-registered PDAL point-count raster with window_size=0",
            "direct_supported_cell_count_full_extent": int(direct_support.sum()),
        }
        count_ds = None
        del count_values
    else:
        # A legacy max-Z raster made with a neighborhood window cannot prove
        # which cells contain an actual fused point.  Preserve the legacy
        # workflow, but label the evidence as unseparated rather than direct.
        direct_support = rasterized_surface_support.copy()
        count_support_evidence = {
            "status": "not_observable",
            "artifact": str(count_path),
            "reason": "co-registered zero-window point-count raster is absent",
        }
    pdal_neighborhood_support = rasterized_surface_support & ~direct_support
    raw_support = direct_support
    invalid_by_gdal_mask_count = (
        int(np.count_nonzero(np.asarray(validity_mask_value) == 0))
        if validity_mask_value is not None else 0
    )
    dsm_cell_m = max(abs(float(gt[1])), abs(float(gt[5])), 1e-6)
    z_dsm, selected_fill_distance_m = adaptive_fill_holes(
        z_raw,
        nodata_mask,
        cell_size_m=dsm_cell_m,
        requested_distance_m=args.dsm_fill_distance_m,
    )
    finite_raw_elevations = z_raw[rasterized_surface_support]
    if finite_raw_elevations.size:
        support_plane_z = float(np.median(finite_raw_elevations))
    else:
        camera_elevations = [float(image["center"][2]) for image in images if np.isfinite(image["center"][2])]
        support_plane_z = float(np.median(camera_elevations)) - 1.0 if camera_elevations else 0.0
    footprint_diagnostics: dict[str, object] = {}
    support_domain, usable_support_footprints = _registered_camera_footprint_union_mask(
        images,
        cams,
        z_plane=support_plane_z,
        geotransform=tuple(float(value) for value in gt),
        shape=z_raw.shape,
        diagnostics=footprint_diagnostics,
    )
    support_domain_cell_count = int(np.count_nonzero(support_domain))
    footprint_evidence = {
        "support_denominator": "registered_camera_footprint_union_cells",
        "support_mask": "registered_camera_footprint_union_at_dsm_resolution",
        "footprint_union_cell_count": support_domain_cell_count,
        "full_extent_cell_count": int(z_raw.size),
        "raw_supported_cell_count_full_extent": int(np.count_nonzero(raw_support)),
        "rasterized_surface_seed_cell_count_full_extent": int(
            np.count_nonzero(rasterized_surface_support)
        ),
        "pdal_neighborhood_fallback_cell_count_full_extent": int(
            np.count_nonzero(pdal_neighborhood_support)
        ),
        "direct_support_evidence": count_support_evidence,
        "support_plane_z_m": support_plane_z,
        "gdal_mask_flags": mask_flags,
        "gdal_validity_mask_applied": validity_mask_value is not None,
        "gdal_mask_invalid_cell_count": invalid_by_gdal_mask_count,
        **footprint_diagnostics,
    }
    if usable_support_footprints != len(images):
        summary = (
            f"Only {usable_support_footprints}/{len(images)} registered camera footprints are usable; "
            "support coverage would otherwise use an incomplete denominator"
        )
        failure = {
            "code": "camera_footprint_incomplete",
            "message": summary,
            "overrideable": False,
        }
        if debug_dir:
            _write_json_atomic(debug_dir / "stats.json", {
                "schema": "dronestrata.ortho-stats/v2", "dataset_fingerprint": dataset_fingerprint,
                "canvas_px": [W, H], "memory_preflight": memory_preflight,
                "dsm_support_measurement": footprint_evidence,
                "validation_failures": [failure],
            })
        _write_stage_result(
            debug_dir, status="rejected", code="ortho.camera_footprint_incomplete", summary=summary,
            category="structural_validation", exit_code=2, evidence=footprint_evidence,
            retryable=True, overrideable=False,
            actions=[{"code": "fresh_rebuild", "label": "Rebuild camera geometry from photos"}],
        )
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "camera_footprint_incomplete")
        print(f"[ortho] VALIDATION FAILED: {summary}")
        return 2
    if support_domain_cell_count == 0:
        summary = "DSM support cannot be validated because registered camera footprints do not overlap its grid"
        failure = {
            "code": "dsm_support_domain",
            "message": summary,
            "overrideable": False,
        }
        if debug_dir:
            _write_json_atomic(debug_dir / "stats.json", {
                "schema": "dronestrata.ortho-stats/v2", "dataset_fingerprint": dataset_fingerprint,
                "canvas_px": [W, H], "memory_preflight": memory_preflight,
                "dsm_support_measurement": footprint_evidence,
                "validation_failures": [failure],
            })
        _write_stage_result(
            debug_dir, status="rejected", code="ortho.dsm_support_domain", summary=summary,
            category="structural_validation", exit_code=2, evidence=footprint_evidence,
            retryable=True, overrideable=False,
            actions=[{"code": "fresh_rebuild", "label": "Rebuild camera geometry from photos"}],
        )
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "dsm_support_domain")
        print(f"[ortho] VALIDATION FAILED: {summary}")
        return 2
    z_dsm, selected_fill_distance_m, coverage_preflight = _evaluate_bounded_fill_for_coverage(
        z_raw,
        nodata_mask,
        z_dsm,
        support_domain,
        cell_size_m=dsm_cell_m,
        initial_fill_distance_m=selected_fill_distance_m,
        automatic_fill=not fill_option_was_supplied,
        required_coverage_fraction=float(args.min_coverage),
    )
    bounded_support = np.isfinite(z_dsm)
    support_measurement = _dsm_support_metrics(
        raw_support,
        bounded_support,
        support_domain,
        geotransform=tuple(float(value) for value in gt),
    )
    support_measurement.update({
        **footprint_evidence,
        "coverage_preflight": coverage_preflight,
    })
    dsm_fill_frac = float(support_measurement["raw_support_fraction"])
    bounded_support_frac = float(support_measurement["bounded_support_fraction"])
    raw_support_full_extent_frac = float(support_measurement["raw_support_fraction_full_extent"])
    bounded_support_full_extent_frac = float(support_measurement["bounded_support_fraction_full_extent"])
    surface_integrity = fragmentation_metrics(
        bounded_support,
        support_domain,
        pixel_size_m=dsm_cell_m,
    )
    support_measurement["bounded_surface_integrity"] = surface_integrity
    support_measurement["metric_definition_version"] = METRIC_DEFINITION_VERSION
    infill_plan: dict[str, object] | None = None
    if debug_dir and georef_manifest is not None:
        surface_plan_required = bool(
            dsm_fill_frac < args.min_dsm_raw_support
            or bounded_support_frac < args.min_dsm_support
            or surface_integrity["status"] == "fragmented"
            or not coverage_preflight["render_warranted"]
        )
        if surface_plan_required:
            try:
                infill_plan = _targeted_infill_evidence(
                    bounded_support,
                    support_domain,
                    images=images,
                    cameras=cams,
                    support_plane_z=support_plane_z,
                    geotransform=tuple(float(value) for value in dsm_output_gt),
                    epsg=int(georef_manifest["epsg"]),
                )
                _write_targeted_infill_artifacts(
                    debug_dir,
                    infill_plan,
                    output_projection=output_projection,
                    osr=osr,
                )
            except Exception as exc:  # planning evidence must never corrupt map QA
                infill_plan = {
                    "schema": "dronestrata.targeted-infill-plan/v1",
                    "status": "unavailable",
                    "reason": str(exc),
                }
                _write_json_atomic(debug_dir / "targeted_infill_plan.json", infill_plan)
        else:
            infill_plan = {
                "schema": "dronestrata.targeted-infill-plan/v1",
                "status": "not_required",
                "reason": "The reconstructed surface satisfies the configured support and continuity contract.",
            }
            _write_json_atomic(debug_dir / "targeted_infill_plan.json", infill_plan)
        infill_summary = _targeted_infill_summary(infill_plan)
        support_measurement["targeted_infill_plan"] = infill_summary or {
            "status": infill_plan.get("status"),
            "reason": infill_plan.get("reason"),
        }
    recovery_surface_integrity: dict[str, object] | None = None
    recovery_fill_distance_m: float | None = None
    recovery_bounded_support: np.ndarray | None = None
    if (
        not fill_option_was_supplied
        and selected_fill_distance_m < 6.0
        and (
            surface_integrity["status"] == "fragmented"
            or coverage_preflight.get("recovery_fill_distance_m") is not None
        )
    ):
        recovery_surface, recovery_fill_distance_m = adaptive_fill_holes(
            z_raw,
            nodata_mask,
            cell_size_m=dsm_cell_m,
            requested_distance_m=6.0,
        )
        recovery_bounded_support = np.isfinite(recovery_surface)
        recovery_surface_integrity = fragmentation_metrics(
            recovery_bounded_support,
            support_domain,
            pixel_size_m=dsm_cell_m,
        )
        support_measurement["maximum_automatic_fill_surface_integrity"] = recovery_surface_integrity
        del recovery_surface
    if debug_dir:
        support_driver = gdal.GetDriverByName("GTiff")
        if support_driver is None:
            raise RuntimeError("GDAL GTiff driver is unavailable for support diagnostics")
        raw_support_semantics = (
            "DIRECT_DENSE_RECONSTRUCTION_SUPPORT"
            if count_support_evidence.get("status") == "measured"
            else "LEGACY_UNSEPARATED_RASTER_SUPPORT"
        )
        support_metadata = {
            "DRONESTRATA_MASK_SEMANTICS": raw_support_semantics,
            "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
            "DRONESTRATA_SUPPORT_EVIDENCE": str(count_support_evidence.get("status")),
        }
        _write_debug_raster_atomic(
            support_driver,
            debug_dir / "dsm_expected_footprint.tif",
            np.where(support_domain, 1, 0).astype(np.uint8),
            gdal.GDT_Byte,
            dsm_output_gt,
            output_projection,
            nodata=0,
            description="Registered-camera projected footprint used as the DSM support denominator",
            metadata={
                "DRONESTRATA_MASK_SEMANTICS": "REGISTERED_CAMERA_FOOTPRINT_UNION",
                "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
            },
        )
        _write_debug_raster_atomic(
            support_driver,
            debug_dir / "dsm_raw_support.tif",
            np.where(raw_support, 1, 0).astype(np.uint8),
            gdal.GDT_Byte,
            dsm_output_gt,
            output_projection,
            nodata=0,
            description=(
                "Direct dense-reconstruction DSM support: 1=supported, 0=unsupported"
                if count_support_evidence.get("status") == "measured"
                else "Legacy unseparated raw-raster support; direct point support is not observable"
            ),
            metadata=support_metadata,
        )
        _write_debug_raster_atomic(
            support_driver,
            debug_dir / "dsm_pdal_neighborhood_support.tif",
            np.where(pdal_neighborhood_support, 1, 0).astype(np.uint8),
            gdal.GDT_Byte,
            dsm_output_gt,
            output_projection,
            nodata=0,
            description="PDAL neighborhood fallback in raw max-Z raster: 1=no point in this cell, value copied from nearby measured points",
            metadata={
                "DRONESTRATA_MASK_SEMANTICS": "PDAL_NEIGHBORHOOD_FALLBACK_SUPPORT",
                "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
            },
        )
        _write_debug_raster_atomic(
            support_driver,
            debug_dir / "dsm_bounded_support.tif",
            np.where(bounded_support, 1, 0).astype(np.uint8),
            gdal.GDT_Byte,
            dsm_output_gt,
            output_projection,
            nodata=0,
            description="Bounded DSM support: 1=direct or distance-bounded interpolation, 0=unsupported",
            metadata={
                "DRONESTRATA_MASK_SEMANTICS": "BOUNDED_DSM_SUPPORT",
                "DRONESTRATA_FILL_DISTANCE_M": f"{selected_fill_distance_m:g}",
                "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
            },
        )
        if recovery_bounded_support is not None and recovery_fill_distance_m is not None:
            _write_debug_raster_atomic(
                support_driver,
                debug_dir / "dsm_bounded_support_automatic_max.tif",
                np.where(recovery_bounded_support, 1, 0).astype(np.uint8),
                gdal.GDT_Byte,
                dsm_output_gt,
                output_projection,
                nodata=0,
                description="Maximum automatic bounded DSM support diagnostic",
                metadata={
                    "DRONESTRATA_MASK_SEMANTICS": "BOUNDED_DSM_SUPPORT_DIAGNOSTIC",
                    "DRONESTRATA_FILL_DISTANCE_M": f"{recovery_fill_distance_m:g}",
                    "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
                },
            )
        _write_debug_raster_atomic(
            support_driver,
            debug_dir / "dsm_support_origin.tif",
            np.where(
                raw_support,
                1,
                np.where(
                    pdal_neighborhood_support,
                    2,
                    np.where(bounded_support, 3, 0),
                ),
            ).astype(np.uint8),
            gdal.GDT_Byte,
            dsm_output_gt,
            output_projection,
            nodata=0,
            description="DSM support origin: 1=direct reconstruction, 2=PDAL neighborhood fallback, 3=bounded interpolation, 0=unsupported",
            metadata={
                "DRONESTRATA_MASK_SEMANTICS": "DSM_SUPPORT_ORIGIN",
                "DRONESTRATA_CLASS_1": (
                    "DIRECT_RECONSTRUCTION"
                    if count_support_evidence.get("status") == "measured"
                    else "LEGACY_UNSEPARATED_RASTER_SUPPORT"
                ),
                "DRONESTRATA_CLASS_2": "PDAL_NEIGHBORHOOD_FALLBACK",
                "DRONESTRATA_CLASS_3": "BOUNDED_INTERPOLATION",
                "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
            },
        )
    if coverage_preflight["decision"] == "automatic_6m_eligible_explicit_confirmation_required":
        print(f"[ortho] COVERAGE RECOVERY AVAILABLE: {coverage_preflight['reason']}")
    support_failures: list[dict] = []
    if dsm_fill_frac < args.min_dsm_raw_support and not _override_enabled(overrides, "dsm_raw_support"):
        support_failures.append({
            "code": "dsm_raw_support",
            "message": (
                "source DSM support within the registered-camera footprint union "
                f"{dsm_fill_frac:.1%} < required {args.min_dsm_raw_support:.0%}"
            ),
            "overrideable": True,
        })
    if bounded_support_frac < args.min_dsm_support and not _override_enabled(overrides, "dsm_support"):
        support_failures.append({
            "code": "dsm_support",
            "message": (
                "bounded DSM support within the registered-camera footprint union "
                f"{bounded_support_frac:.1%} < required {args.min_dsm_support:.0%}"
            ),
            "overrideable": True,
        })
    surface_fragmentation_overridden = _override_enabled(overrides, "dsm_support_fragmentation")
    if surface_integrity["status"] == "fragmented" and not surface_fragmentation_overridden:
        support_failures.append({
            "code": "dsm_support_fragmentation",
            "message": (
                "bounded DSM support remains spatially fragmented: "
                f"{float(surface_integrity['internal_nodata_fraction']):.1%} internal NoData, "
                f"largest internal unsupported area "
                f"{float(surface_integrity['largest_internal_hole_area_m2']):,.1f} m2"
            ),
            "overrideable": True,
            "evidence": surface_integrity,
        })
    if support_failures:
        continuity_recovery_available = bool(
            len(support_failures) == 1
            and support_failures[0].get("code") == "dsm_support_fragmentation"
            and recovery_surface_integrity is not None
            and recovery_surface_integrity.get("status") == "passed"
            and recovery_fill_distance_m is not None
        )
        summary = "Dense surface support is insufficient: " + "; ".join(
            failure["message"] for failure in support_failures
        )
        evidence = {
            "raw_support_fraction": dsm_fill_frac,
            "required_raw_support_fraction": args.min_dsm_raw_support,
            "bounded_support_fraction": bounded_support_frac,
            "required_bounded_support_fraction": args.min_dsm_support,
            "fill_distance_m": selected_fill_distance_m,
            "fill_distance_mode": "explicit" if args.dsm_fill_distance_m > 0 else "automatic",
            "dsm_px": [ds.RasterXSize, ds.RasterYSize],
            "failures": support_failures,
            "surface_integrity": surface_integrity,
            "maximum_automatic_fill_surface_integrity": recovery_surface_integrity,
            **support_measurement,
        }
        if debug_dir:
            _write_json_atomic(debug_dir / "stats.json", {
                "schema": "dronestrata.ortho-stats/v2", "dataset_fingerprint": dataset_fingerprint,
                "canvas_px": [W, H], "memory_preflight": memory_preflight,
                "dsm_raw_fill_fraction": round(dsm_fill_frac, 4),
                "dsm_bounded_support_fraction": round(bounded_support_frac, 4),
                "dsm_raw_fill_fraction_full_extent": round(raw_support_full_extent_frac, 4),
                "dsm_bounded_support_fraction_full_extent": round(bounded_support_full_extent_frac, 4),
                "dsm_fill_distance_m": selected_fill_distance_m,
                "dsm_fill_distance_mode": "explicit" if fill_option_was_supplied else "automatic",
                "dsm_support_measurement": support_measurement,
                "dsm_coverage_preflight": coverage_preflight,
                "validation_failures": support_failures,
            })
        _write_stage_result(
            debug_dir,
            status="action_required" if continuity_recovery_available else "rejected",
            code=(
                "ortho.surface_continuity_recovery_available"
                if continuity_recovery_available else "ortho.dsm_support"
            ),
            summary=summary,
            category="operator_action" if continuity_recovery_available else "quality_preflight",
            exit_code=3 if continuity_recovery_available else 2,
            evidence=evidence,
            retryable=True,
            overrideable=True,
            actions=[
                {"code": "review_dense_surface", "label": "Review dense surface evidence"},
                *(
                    [{
                        "code": "retry_with_dsm_fill_distance",
                        "label": f"Resume raster stages with {recovery_fill_distance_m:g} m DSM fill",
                        "dsm_fill_distance_m": recovery_fill_distance_m,
                        "resume_mode": "resume_post_dense",
                    }]
                    if continuity_recovery_available else []
                ),
                {"code": "fresh_rebuild", "label": "Rebuild dense surface from photos"},
                *(
                    [{
                        "code": "review_targeted_infill",
                        "label": "Review targeted infill if software recovery fails",
                        "requires_software_recovery_exhausted": True,
                        "plan_artifact": "QA/TargetedInfillPlan.json",
                        "map_artifact": "QA/TargetedInfill.geojson",
                    }]
                    if _targeted_infill_summary(infill_plan) is not None else []
                ),
            ],
        )
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "dsm_support")
        print(f"[ortho] QUALITY PREFLIGHT: {summary}")
        return 3 if continuity_recovery_available else 2
    if not bool(coverage_preflight["render_warranted"]):
        coverage_preflight["overridden"] = _override_enabled(overrides, "coverage")
        if not coverage_preflight["overridden"]:
            summary = "Rendering skipped because DSM support cannot meet the coverage gate: " + str(
                coverage_preflight["reason"]
            )
            failure = {
                "code": "coverage",
                "message": summary,
                "overrideable": True,
                "overridden": False,
            }
            evidence = {
                **support_measurement,
                "required_coverage_fraction": float(args.min_coverage),
                "fill_distance_m": selected_fill_distance_m,
                "fill_distance_mode": "explicit" if fill_option_was_supplied else "automatic",
                "failures": [failure],
            }
            if debug_dir:
                _write_json_atomic(debug_dir / "stats.json", {
                    "schema": "dronestrata.ortho-stats/v2",
                    "dataset_fingerprint": dataset_fingerprint,
                    "canvas_px": [W, H],
                    "memory_preflight": memory_preflight,
                    "required_coverage_fraction": round(float(args.min_coverage), 4),
                    "dsm_raw_fill_fraction": round(dsm_fill_frac, 4),
                    "dsm_bounded_support_fraction": round(bounded_support_frac, 4),
                    "dsm_raw_fill_fraction_full_extent": round(raw_support_full_extent_frac, 4),
                    "dsm_bounded_support_fraction_full_extent": round(bounded_support_full_extent_frac, 4),
                    "dsm_fill_distance_m": selected_fill_distance_m,
                    "dsm_fill_distance_mode": "explicit" if fill_option_was_supplied else "automatic",
                    "dsm_support_measurement": support_measurement,
                    "dsm_coverage_preflight": coverage_preflight,
                    "validation_failures": [failure],
                })
            recovery_available = bool(coverage_preflight.get("recovery_technically_eligible"))
            actions = [{"code": "review_dense_surface", "label": "Review unsupported surface area"}]
            if recovery_available:
                actions.append({
                    "code": "retry_with_dsm_fill_distance",
                    "label": "Resume raster stages with 6 m DSM fill",
                    "dsm_fill_distance_m": 6.0,
                    "resume_mode": "resume_post_dense",
                })
            elif fill_option_was_supplied:
                actions.insert(1, {
                    "code": "adjust_dsm_fill_distance",
                    "label": "Choose another DSM fill distance and retry",
                })
            actions.append({"code": "fresh_rebuild", "label": "Rebuild dense surface from photos"})
            if _targeted_infill_summary(infill_plan) is not None:
                actions.append({
                    "code": "review_targeted_infill",
                    "label": "Review targeted infill if software recovery fails",
                    "requires_software_recovery_exhausted": True,
                    "plan_artifact": "QA/TargetedInfillPlan.json",
                    "map_artifact": "QA/TargetedInfill.geojson",
                })
            coverage_exit_code = 3 if recovery_available else 2
            _write_stage_result(
                debug_dir,
                status="action_required" if recovery_available else "rejected",
                code="ortho.coverage_recovery_available" if recovery_available else "ortho.coverage_unachievable",
                summary=summary,
                category="operator_action" if recovery_available else "quality_preflight",
                exit_code=coverage_exit_code,
                evidence=evidence,
                retryable=True,
                overrideable=True, actions=actions,
            )
            _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "coverage_unachievable")
            print(f"[ortho] COVERAGE PREFLIGHT: {summary}")
            return coverage_exit_code
        print(
            "[ortho] COVERAGE PREFLIGHT OVERRIDE: proceeding despite upper bound "
            f"{float(coverage_preflight['selected_max_achievable_coverage_fraction']):.1%} below "
            f"{float(args.min_coverage):.0%}"
        )
    level = 0 if args.no_dsm_smooth else args.dsm_smooth_level
    median_half, mean_half = projection_surface_kernels(float(abs(gt[1])))
    if level >= 1:
        z_dsm = _nan_median_filter(z_dsm, median_half)
        z_dsm[~bounded_support] = np.nan
    for _ in range(0 if level < 2 else (1 if level == 2 else 3)):
        z_dsm = _nan_box_mean(z_dsm, mean_half)
        z_dsm[~bounded_support] = np.nan
    print(
        f"[ortho] DSM {z_dsm.shape[1]}x{z_dsm.shape[0]} @ {gt[1]:g}m, "
        f"footprint-domain raw support {dsm_fill_frac:.1%}, bounded support {bounded_support_frac:.1%}; "
        f"full-extent raw support {raw_support_full_extent_frac:.1%}, "
        f"bounded support {bounded_support_full_extent_frac:.1%} "
        f"({selected_fill_distance_m:g}m interpolation, "
        f"{'explicit' if args.dsm_fill_distance_m > 0 else 'automatic'}, smooth level {level})"
    )
    if not np.isfinite(z_dsm).any():
        _write_stage_result(
            debug_dir, status="rejected", code="ortho.dsm_no_support",
            summary="DSM contains no measured or bounded-interpolation support",
            category="structural_validation", exit_code=2,
        )
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "dsm_no_support")
        print("[ortho] VALIDATION FAILED: DSM contains no measured or bounded-interpolation support")
        return 2

    drv = gdal.GetDriverByName("GTiff")
    if drv is None:
        raise RuntimeError("GDAL GTiff driver is unavailable")
    if debug_dir:
        projection_surface_curvature = _projection_surface_curvature(
            z_dsm, max(abs(float(gt[1])), abs(float(gt[5])))
        )
        _write_debug_raster_atomic(
            drv,
            debug_dir / "dsm_projection_surface.tif",
            np.where(np.isfinite(z_dsm), z_dsm, -9999.0).astype(np.float32),
            gdal.GDT_Float32,
            dsm_output_gt,
            output_projection,
            nodata=-9999.0,
            description=(
                "Local-frame DSM surface used for source-image projection after "
                f"regularization level {level}"
            ),
            metadata={
                "DRONESTRATA_SURFACE_ROLE": "IMAGE_PROJECTION_SURFACE",
                "DRONESTRATA_SMOOTH_LEVEL": str(level),
                "DRONESTRATA_VERTICAL_FRAME": "LOCAL_CENTERED_RECONSTRUCTION",
                "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
            },
        )
        _write_debug_raster_atomic(
            drv,
            debug_dir / "dsm_projection_curvature.tif",
            np.where(
                np.isfinite(projection_surface_curvature),
                projection_surface_curvature,
                -9999.0,
            ).astype(np.float32),
            gdal.GDT_Float32,
            dsm_output_gt,
            output_projection,
            nodata=-9999.0,
            description="Signed five-point Laplacian of the image-projection DSM (metres per square metre)",
            metadata={
                "DRONESTRATA_SURFACE_ROLE": "PROJECTION_SURFACE_CURVATURE_DIAGNOSTIC",
                "DRONESTRATA_CURVATURE_OPERATOR": "FIVE_POINT_LAPLACIAN",
                "DRONESTRATA_UNITS": "1/METRE",
                "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
            },
        )
        del projection_surface_curvature
    out_dsm = drv.Create(str(candidate_dsm), z_dsm.shape[1], z_dsm.shape[0], 1, gdal.GDT_Float32,
                         options=["COMPRESS=LZW", "TILED=YES"])
    if out_dsm is None:
        raise RuntimeError("GDAL could not create the candidate DSM")
    out_dsm.SetGeoTransform(dsm_output_gt)
    if output_projection:
        out_dsm.SetProjection(output_projection)
    out_dsm.SetMetadataItem("AREA_OR_POINT", "Area")
    if georef_manifest is not None:
        out_dsm.SetMetadataItem("DRONESTRATA_GEOREFERENCE_SCHEMA", georef_manifest["schema"])
        out_dsm.SetMetadataItem("DRONESTRATA_EPSG", str(georef_manifest["epsg"]))
        out_dsm.SetMetadataItem("DRONESTRATA_VERTICAL_OFFSET_M", f"{georef_manifest['anchor']['z']:.12g}")
    dsm_band = out_dsm.GetRasterBand(1)
    dsm_band.SetNoDataValue(-9999.0)
    dsm_band.SetUnitType("m")
    dsm_band.SetDescription("DSM elevation")
    vertical_offset = float(georef_manifest["anchor"]["z"]) if georef_manifest is not None else 0.0
    finite_dsm = np.isfinite(z_dsm)
    published_dsm = np.full(z_dsm.shape, -9999.0, dtype=np.float32)
    published_dsm[finite_dsm] = z_dsm[finite_dsm] + vertical_offset
    dsm_band.WriteArray(published_dsm)
    out_dsm.FlushCache()
    out_dsm = None
    del published_dsm, finite_dsm, z_raw_value, z_raw

    wta = args.blend in ("wta", "wta-consensus", "seam-opt")
    consensus = args.blend in ("wta-consensus", "seam-opt")
    store = _ArrayStore(candidate_dir / "render-scratch", disk_backed=disk_backed)
    _ACTIVE_ARRAY_STORE = store
    if wta:
        # Winner-take-all: track the best (most-nadir) view's colour per cell and
        # the runner-up for seam/misregistration diagnostics — never average views.
        best_rgb = store.allocate("best_rgb", (H, W, 3), np.float32)
        best_w = store.allocate("best_w", (H, W), np.float32)
        best_id = store.allocate("best_id", (H, W), np.int16, -1)
        second_rgb = store.allocate("second_rgb", (H, W, 3), np.float32)
        second_w = store.allocate("second_w", (H, W), np.float32)
        second_id = store.allocate("second_id", (H, W), np.int16, -1)
        # Best source that projects inside a photo but fails the strict
        # visibility certificate.  Its ID and weight remain invalidation
        # evidence, but its RGB cannot represent the hidden surface: that
        # source ray belongs to a nearer z-buffer owner.
        occ_w = store.allocate("occ_w", (H, W), np.float32)
        occ_id = store.allocate("occ_id", (H, W), np.int16, -1)
        if consensus:
            # Feathered multi-view mean, used ONLY as a consensus reference for
            # seam placement — never as output colour (that would smear).
            cons_rgb = store.allocate("cons_rgb", (H, W, 3), np.float32)
            cons_w = store.allocate("cons_w", (H, W), np.float32)
    else:
        occ_w = None
        occ_id = None
        sum_rgb = store.allocate("sum_rgb", (H, W, 3), np.float32)
        sum_w = store.allocate("sum_w", (H, W), np.float32)
    overlap = store.allocate("overlap", (H, W), np.uint8)
    # Per-pixel in-frustum projection count before visibility filtering.  This
    # is the honest renderer denominator: unlike a median-height footprint
    # polygon it follows the actual DSM projection over tall relief.
    projected_count = store.allocate("projected_count", (H, W), np.uint8)
    union_mask = store.allocate("union_mask", (H, W), np.bool_)
    footprint_overlap = store.allocate("footprint_overlap", (H, W), np.uint8)
    z_med = float(np.nanmedian(z_dsm))

    _memory_trace_probe(memory_trace, "dsm_prepared")
    # -- 4a. Exposure pre-pass: per-image gain vs global median ---------------
    means: dict[str, float] = {}
    for img in images:
        p = images_dir / img["name"]
        if not p.exists():
            continue
        try:
            d = gdal.Open(str(p))
            arr = d.ReadAsArray(0, 0, d.RasterXSize, d.RasterYSize, buf_xsize=d.RasterXSize // 4 or 1, buf_ysize=d.RasterYSize // 4 or 1)
            means[img["name"]] = float(np.mean(arr))
        except Exception:
            continue
    global_med = float(np.median(list(means.values()))) if means else 128.0

    # -- 4a'. Radiometric block adjustment over plane-projected overlap cells.
    # Low-frequency exposure and white-balance drift between photos lands on
    # every WTA seam. A flat-plane homography is registration enough for
    # radiometry (metre-scale error against >=8 m cells); per-band gain+offset
    # are solved globally and bounded, and the legacy scalar path remains as
    # the fallback and as --radiometry scalar.
    radiometric: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    radiometric_evidence: dict = {"status": "disabled"}
    sharpness_by_name: dict[str, float] = {}
    band_means: dict[str, np.ndarray] = {}
    radiometry_mode = getattr(args, "radiometry", "band")
    block_mode = radiometry_mode == "block"
    if True:
        cell_m = max(8.0, 64.0 * res)
        cell_samples: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = {}
        sampled_names: list[str] = []
        for img in images:
            path = images_dir / img["name"]
            cam = cams.get(img["camera_id"])
            if cam is None or not path.exists():
                continue
            quad = footprint_on_plane(img, cam, z_med)
            if quad is None or not np.isfinite(quad).all():
                continue
            homography = _plane_homography(quad, cam["w"], cam["h"])
            if homography is None:
                continue
            try:
                dataset = gdal.Open(str(path))
                small = dataset.ReadAsArray(
                    0, 0, dataset.RasterXSize, dataset.RasterYSize,
                    buf_xsize=max(1, dataset.RasterXSize // 16),
                    buf_ysize=max(1, dataset.RasterYSize // 16),
                )
            except Exception:
                continue
            if small is None or small.ndim != 3:
                continue
            small = np.transpose(small[:3], (1, 2, 0)).astype(np.float64)
            band_means[img["name"]] = small.reshape(-1, 3).mean(axis=0)
            gray = small.mean(axis=2)
            if gray.shape[0] > 4 and gray.shape[1] > 4:
                interior = gray[1:-1, 1:-1]
                laplacian = (
                    4.0 * interior
                    - gray[:-2, 1:-1] - gray[2:, 1:-1]
                    - gray[1:-1, :-2] - gray[1:-1, 2:]
                )
                sharpness_by_name[img["name"]] = float(laplacian.var())
            if not block_mode:
                continue
            index = len(sampled_names)
            sampled_names.append(img["name"])
            sy, sx = small.shape[0], small.shape[1]
            for gy in range(3, 20):
                for gx in range(3, 20):
                    pu = (gx + 0.5) / 23.0 * cam["w"]
                    pv = (gy + 0.5) / 23.0 * cam["h"]
                    world = homography @ np.asarray([pu, pv, 1.0])
                    if abs(world[2]) < 1e-9:
                        continue
                    wx, wy = world[0] / world[2], world[1] / world[2]
                    sample = small[
                        min(sy - 1, int(pv / cam["h"] * sy)),
                        min(sx - 1, int(pu / cam["w"] * sx)),
                    ]
                    cell = (int(wx // cell_m), int(wy // cell_m))
                    cell_samples.setdefault(cell, []).append((index, sample))
        if block_mode and sampled_names:
            gains, offsets, radiometric_evidence = solve_radiometric_block_adjustment(
                cell_samples, len(sampled_names)
            )
            saturated = float(np.mean(
                (np.abs(gains - 0.7) < 1e-6) | (np.abs(gains - 1.4) < 1e-6)
                | (np.abs(np.abs(offsets) - 25.0) < 1e-6)
            )) if radiometric_evidence.get("status") == "solved" else 0.0
            if radiometric_evidence.get("status") == "solved" and saturated > 0.5:
                # Errors-in-variables slope collapse: on high-relief scenes the
                # plane registration is too coarse and the solver approximates
                # a global tone rescale at the bounds. Fall back honestly.
                radiometric_evidence = {
                    **radiometric_evidence,
                    "status": "degenerate_fallback_to_band",
                    "bound_saturation_fraction": saturated,
                }
            elif radiometric_evidence.get("status") == "solved":
                radiometric = {
                    name: (gains[i], offsets[i]) for i, name in enumerate(sampled_names)
                }
        if not radiometric and radiometry_mode in ("band", "block") and len(band_means) >= 3:
            stacked = np.stack(list(band_means.values()))
            global_band_median = np.median(stacked, axis=0)
            for name, mean_bands in band_means.items():
                safe = np.maximum(mean_bands, 1.0)
                gain_bands = np.clip(global_band_median / safe, 0.8, 1.25)
                radiometric[name] = (gain_bands, np.zeros(3))
            if radiometric_evidence.get("status") in ("disabled", "insufficient_overlap"):
                radiometric_evidence = {"status": "per_band_median_gains"}
            else:
                radiometric_evidence = {**radiometric_evidence, "applied": "per_band_median_gains"}

    sharpness_weights: dict[str, float] = {}
    if len(sharpness_by_name) >= 3:
        ordered = sorted(sharpness_by_name.values())
        median_sharpness = ordered[len(ordered) // 2]
        if median_sharpness > 1e-9:
            for name, value in sharpness_by_name.items():
                sharpness_weights[name] = float(
                    np.clip(math.sqrt(value / median_sharpness), 0.6, 1.0)
                )

    _memory_trace_probe(memory_trace, "radiometry_solved")
    # -- 4b. Warp + blend every image ------------------------------------------
    stats_images = []
    stats_radiometry = dict(radiometric_evidence)
    warp_fold_px = 0
    warp_tear_px = 0
    warp_step_px = 0
    footprints = []
    finite_projection_surface = z_dsm[np.isfinite(z_dsm)]
    projection_surface_z_min = float(finite_projection_surface.min())
    projection_surface_z_max = float(finite_projection_surface.max())
    del finite_projection_surface
    for idx, img in enumerate(images, 1):
        cam = cams[img["camera_id"]]
        path = images_dir / img["name"]
        if not path.exists():
            stats_images.append({"name": img["name"], "sampled_px": 0, "note": "image file missing"})
            continue
        quad = footprint_on_plane(img, cam, z_med)
        if quad is None:
            stats_images.append({"name": img["name"], "sampled_px": 0, "note": "degenerate footprint"})
            continue
        relief_footprints = [
            distorted_footprint_on_plane(img, cam, plane_z)
            for plane_z in (
                projection_surface_z_min,
                z_med,
                projection_surface_z_max,
            )
        ]
        relief_boundaries = [
            distorted_image_boundary_on_plane(img, cam, plane_z)
            for plane_z in (
                projection_surface_z_min,
                z_med,
                projection_surface_z_max,
            )
        ]
        usable_relief_boundaries = [
            boundary for boundary in relief_boundaries if boundary is not None
        ]
        publication_quad = (
            relief_footprints[1]
            if relief_footprints[1] is not None
            else quad
        )
        publication_boundary = (
            relief_boundaries[1]
            if relief_boundaries[1] is not None
            else publication_quad
        )
        warp_bounds_points = (
            np.vstack(usable_relief_boundaries)
            if usable_relief_boundaries
            else quad
        )
        flat_bounds = np.asarray(
            [
                quad[:, 0].min(),
                quad[:, 1].min(),
                quad[:, 0].max(),
                quad[:, 1].max(),
            ],
            dtype=np.float64,
        )
        relief_bounds = np.asarray(
            [
                warp_bounds_points[:, 0].min(),
                warp_bounds_points[:, 1].min(),
                warp_bounds_points[:, 0].max(),
                warp_bounds_points[:, 1].max(),
            ],
            dtype=np.float64,
        )
        warp_bbox_expansion_m = float(
            np.max(
                np.asarray(
                    [
                        flat_bounds[0] - relief_bounds[0],
                        flat_bounds[1] - relief_bounds[1],
                        relief_bounds[2] - flat_bounds[2],
                        relief_bounds[3] - flat_bounds[3],
                    ]
                )
            )
        )
        footprints.append({
            "name": img["name"],
            "quad": publication_boundary.tolist(),
            "legacy_pinhole_median_quad": quad.tolist(),
            "relief_aware_warp_bounds": relief_bounds.tolist(),
            "relief_surface_z_range_m": [
                projection_surface_z_min,
                projection_surface_z_max,
            ],
            "distorted_boundary_samples_per_edge": 33,
            "warp_bbox_expansion_beyond_flat_plane_m": warp_bbox_expansion_m,
        })
        quad_px = np.stack([
            (publication_quad[:, 0] - xmin) / res - 0.5,
            (ymax - publication_quad[:, 1]) / res - 0.5,
        ], axis=1)
        rasterize_quad(union_mask, quad_px, count_mask=footprint_overlap)

        # Bound the warp from the actual surface-height range and the inverse
        # source-camera distortion. On the audited forest block every camera
        # needed more than the former fixed 10 m pad (42.4 m median shortfall),
        # so that legacy bound truncated legitimate projections along
        # axis-aligned processing rectangles.
        pad = max(res, max(abs(float(gt[1])), abs(float(gt[5]))))
        c0 = max(0, int((relief_bounds[0] - pad - xmin) / res))
        c1 = min(W, int(math.ceil((relief_bounds[2] + pad - xmin) / res)))
        r0 = max(0, int((ymax - (relief_bounds[3] + pad)) / res))
        r1 = min(H, int(math.ceil((ymax - (relief_bounds[1] - pad)) / res)))
        if c0 >= c1 or r0 >= r1:
            stats_images.append({"name": img["name"], "sampled_px": 0, "note": "footprint outside canvas"})
            continue

        R, t = img["R"], img["t"]
        cols = np.arange(c0, c1, dtype=np.float32)
        Xg = xmin + (cols + 0.5) * res

        def project_rows(row_start: int, row_stop: int):
            rows = np.arange(row_start, row_stop, dtype=np.float32)
            Yg = ymax - (rows + 0.5) * res
            XX, YY = np.meshgrid(Xg, Yg)
            # GDAL transforms describe pixel edges; array indices describe
            # sample centres.  The former implementation omitted -0.5 and
            # sampled the surface half a DSM cell away from every output ray.
            dsm_px = (XX - gt[0]) / gt[1] - 0.5
            dsm_py = (YY - gt[3]) / gt[5] - 0.5
            ZZ = bilinear(z_dsm, dsm_px, dsm_py)
            Pc_x = R[0, 0] * XX + R[0, 1] * YY + R[0, 2] * ZZ + t[0]
            Pc_y = R[1, 0] * XX + R[1, 1] * YY + R[1, 2] * ZZ + t[1]
            Pc_z = R[2, 0] * XX + R[2, 1] * YY + R[2, 2] * ZZ + t[2]
            in_front = np.isfinite(ZZ) & np.isfinite(Pc_z) & (Pc_z > 0.1)
            with np.errstate(divide="ignore", invalid="ignore"):
                xn = Pc_x / Pc_z
                yn = Pc_y / Pc_z
                if cam["k1"] != 0.0 or cam["k2"] != 0.0:
                    radial2 = xn * xn + yn * yn
                    factor = 1.0 + cam["k1"] * radial2 + cam["k2"] * radial2 * radial2
                    xn = xn * factor
                    yn = yn * factor
                u = cam["fx"] * xn + cam["cx"]
                v = cam["fy"] * yn + cam["cy"]
            projected = in_front & (u >= 0) & (u <= cam["w"] - 1) & (v >= 0) & (v <= cam["h"] - 1)
            return XX, YY, ZZ, u, v, Pc_z, projected

        # First pass builds one source-image z-buffer across every output tile.
        # This keeps the original visibility semantics while bounding RAM.
        visibility_bin = max(1, args.visibility_bin)
        grid_w = max(1, int(math.ceil(cam["w"] / visibility_bin)))
        grid_h = max(1, int(math.ceil(cam["h"] / visibility_bin)))
        z_buffer = np.full(grid_w * grid_h, np.inf, dtype=np.float32)
        projected_total = 0
        for rr0 in range(r0, r1, tile_rows):
            rr1 = min(r1, rr0 + tile_rows)
            _, _, _, u, v, Pc_z, projected = project_rows(rr0, rr1)
            projected_total += int(projected.sum())
            if projected.any():
                ix = np.clip((u[projected] / visibility_bin).astype(np.int64), 0, grid_w - 1)
                iy = np.clip((v[projected] / visibility_bin).astype(np.int64), 0, grid_h - 1)
                np.minimum.at(z_buffer, iy * grid_w + ix, Pc_z[projected].astype(np.float32))
        if projected_total == 0:
            stats_images.append({"name": img["name"], "sampled_px": 0, "note": "no cells project inside frame"})
            continue

        d = gdal.Open(str(path))
        if d is None:
            stats_images.append({"name": img["name"], "sampled_px": 0, "note": "image unreadable by GDAL"})
            continue
        source = d.ReadAsArray()
        if source is None or source.ndim != 3 or source.shape[0] < 3:
            stats_images.append({"name": img["name"], "sampled_px": 0, "note": "image has fewer than three readable bands"})
            continue
        rgb = np.transpose(source[:3], (1, 2, 0)).astype(np.float32)
        del source
        gain = 1.0
        band_gain = None
        band_offset = None
        if img["name"] in radiometric:
            band_gain, band_offset = radiometric[img["name"]]
        elif img["name"] in means and means[img["name"]] > 1:
            gain = float(np.clip(global_med / means[img["name"]], 0.8, 1.25))
        C = img["center"]
        sampled_total = 0
        occluded_total = 0
        tolerance = max(0.0, args.visibility_tolerance_m)
        for rr0 in range(r0, r1, tile_rows):
            rr1 = min(r1, rr0 + tile_rows)
            XX, YY, ZZ, u, v, Pc_z, projected = project_rows(rr0, rr1)
            sl = (slice(rr0, rr1), slice(c0, c1))
            projected_count[sl] = np.minimum(
                projected_count[sl].astype(np.uint16) + projected.astype(np.uint16),
                255,
            ).astype(np.uint8)
            # Source-view warp-field coherence: adjacent output cells must map
            # to smoothly advancing source coordinates. A sign reversal is a
            # fold-over (the same source content sampled twice = duplicated
            # texture); a step far above the local median is a tear.
            adjacent = projected[:, 1:] & projected[:, :-1]
            if adjacent.any():
                steps = np.diff(u, axis=1)[adjacent]
                median_step = float(np.median(steps))
                direction = 1.0 if median_step >= 0 else -1.0
                magnitude = max(1e-6, abs(median_step))
                warp_step_px += int(steps.size)
                # Absolute source-pixel floors: legitimate crown-scale relief
                # produces small reversals against the tile median; only a
                # multi-pixel backward jump duplicates content, and only a
                # multi-pixel spike tears it.
                warp_fold_px += int((steps * direction < -max(1.5, 0.5 * magnitude)).sum())
                warp_tear_px += int((np.abs(steps) > max(6.0, 8.0 * magnitude)).sum())
            inside, occluded = classify_projected_visibility(
                projected,
                u,
                v,
                Pc_z,
                z_buffer,
                visibility_bin=visibility_bin,
                grid_width=grid_w,
                grid_height=grid_h,
                tolerance_m=tolerance,
            )
            sampled_total += int(inside.sum())
            occluded_total += int(occluded.sum())
            # Occlusion evidence must still be recorded when an entire
            # processing window has no strictly visible cells.  The former
            # early return made recovery depend on 256-row chunk boundaries.
            if not projected.any():
                continue
            uu = np.where(projected, u, 0).astype(np.float32)
            vv = np.where(projected, v, 0).astype(np.float32)
            colors = bilinear(rgb, uu, vv)
            if band_gain is not None:
                colors = np.clip(colors * band_gain + band_offset, 0.0, 255.0)
            else:
                colors = colors * gain
            view_distance = np.sqrt((XX - C[0]) ** 2 + (YY - C[1]) ** 2 + (ZZ - C[2]) ** 2)
            cos_incidence = np.clip(np.abs(C[2] - ZZ) / np.maximum(view_distance, 1e-3), 0.0, 1.0)
            edge_x = 1.0 - np.abs((u - cam["cx"]) / max(cam["w"] * 0.5, 1.0))
            edge_y = 1.0 - np.abs((v - cam["cy"]) / max(cam["h"] * 0.5, 1.0))
            edge_quality = np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0)
            quality = cos_incidence ** 4 * (0.15 + 0.85 * edge_quality ** 2)
            quality = quality * sharpness_weights.get(img["name"], 1.0)
            wgt = np.where(inside, quality, 0.0).astype(np.float32)
            if wta:
                b_w = best_w[sl]
                b_rgb = best_rgb[sl]
                s_w = second_w[sl]
                s_rgb = second_rgb[sl]
                bid = best_id[sl]
                sid = second_id[sl]
                better = wgt > b_w
                demoted = better & (b_w > 0)
                s_rgb[demoted] = b_rgb[demoted]
                s_w[demoted] = b_w[demoted]
                sid[demoted] = bid[demoted]
                sec_better = ~better & (wgt > s_w) & (wgt > 0)
                s_rgb[sec_better] = colors[sec_better]
                s_w[sec_better] = wgt[sec_better]
                sid[sec_better] = idx
                b_rgb[better] = colors[better]
                b_w[better] = wgt[better]
                bid[better] = idx
                best_id[sl] = bid
                second_id[sl] = sid
                best_rgb[sl] = b_rgb
                best_w[sl] = b_w
                second_rgb[sl] = s_rgb
                second_w[sl] = s_w
                if consensus:
                    cons_rgb[sl] += colors * wgt[..., None]
                    cons_w[sl] += wgt
                if occluded.any():
                    occ_quality = np.where(occluded, quality, 0.0).astype(np.float32)
                    o_w = occ_w[sl]
                    o_better = occ_quality > o_w
                    if o_better.any():
                        o_id = occ_id[sl]
                        o_w[o_better] = occ_quality[o_better]
                        o_id[o_better] = idx
                        occ_w[sl] = o_w
                        occ_id[sl] = o_id
            else:
                sum_rgb[sl] += colors * wgt[..., None]
                sum_w[sl] += wgt
            overlap[sl] = np.minimum(
                overlap[sl].astype(np.uint16) + inside.astype(np.uint16), 255,
            ).astype(np.uint8)
        del rgb, z_buffer
        if disk_backed and idx % 10 == 0:
            store.flush(release=True)
        stats_images.append({
            "name": img["name"],
            "projected_px": projected_total,
            "sampled_px": sampled_total,
            "occluded_px": occluded_total,
            "gain": round(gain, 3),
            "sharpness_weight": round(sharpness_weights.get(img["name"], 1.0), 3),
            "warp_bbox_expansion_beyond_flat_plane_m": round(
                warp_bbox_expansion_m,
                3,
            ),
            "band_gain": [round(float(v), 4) for v in band_gain] if band_gain is not None else None,
            "band_offset": [round(float(v), 2) for v in band_offset] if band_offset is not None else None,
        })
        if disk_backed and (idx % 5 == 0 or idx == len(images)):
            store.flush(release=True)
        print(f"[ortho] warped {idx}/{len(images)} images; current={img['name']}")

    _memory_trace_probe(memory_trace, "warp_blend_done")
    # -- 5. Compose + export ------------------------------------------------------
    seam_stats: dict = {}
    valid = store.allocate("valid", (H, W), np.bool_)
    rgb8 = store.allocate("rgb8", (H, W, 3), np.uint8)
    if wta:
        for row0, row1, _, _ in _row_windows(H, tile_rows):
            valid[row0:row1] = best_w[row0:row1] > 0
        both_count = sum(
            int((valid[row0:row1] & (second_w[row0:row1] > 0)).sum())
            for row0, row1, _, _ in _row_windows(H, tile_rows)
        )
        if consensus and both_count:
            # Parallax risk (Zhang 2018): relief above the broadly-smoothed surface
            # predicts relief displacement; combined below with the measured
            # misregistration to gate WHERE reselection is allowed to act harder.
            relief_dsm = None
            if args.consensus_risk_adapt:
                zb = z_dsm.copy()
                for _ in range(6):  # ~ heavy box smooth of the 0.5 m DSM
                    zp3 = np.pad(zb, 2, mode="edge")
                    acc3 = np.zeros_like(zb)
                    for dy in range(5):
                        for dx in range(5):
                            acc3 += zp3[dy:dy + zb.shape[0], dx:dx + zb.shape[1]]
                    zb = acc3 / 25.0
                relief_dsm = z_dsm - zb
            # Consensus reselection: where the nadir-winner's content disagrees
            # with the multi-view mean but the runner-up agrees, EXCHANGE them —
            # in spatially coherent regions only (box-blurred decision field, no
            # per-pixel speckle). Seams migrate into well-aligned content; output
            # colour still comes from a single view, so sharpness is untouched.
            # Metric coherence radius (~0.5 m): a cell-count radius shatters
            # winner regions at fine output grids (measured 3.05 vs 1.75
            # boundary crossings per metre at 3.3 vs 6.6 cm).
            k = max(4, int(round(0.5 / res)))
            score = store.allocate("consensus_score", (H, W), np.float32)
            eligible_map = store.allocate("consensus_eligible", (H, W), np.bool_)
            threshold_map = store.allocate("consensus_threshold", (H, W), np.float32, 6.0)
            full_cols = np.arange(W, dtype=np.float32)
            relief_px = (
                (xmin + (full_cols + 0.5) * res - gt[0]) / gt[1]
                - 0.5
            )
            score_windows = list(_row_windows(H, tile_rows))
            print(f"[ortho] optimizing seam consensus in {len(score_windows)} bounded windows")
            for window_index, (row0, row1, _, _) in enumerate(score_windows, 1):
                sl = slice(row0, row1)
                both_tile = valid[sl] & (second_w[sl] > 0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mean_ref = cons_rgb[sl] / np.maximum(cons_w[sl], 1e-6)[..., None]
                d_best = np.abs(best_rgb[sl] - mean_ref).mean(axis=2)
                d_sec = np.abs(second_rgb[sl] - mean_ref).mean(axis=2)
                if relief_dsm is not None:
                    rows = np.arange(row0, row1, dtype=np.float32)
                    relief_py = (
                        (ymax - (rows + 0.5) * res - gt[3]) / gt[5]
                        - 0.5
                    )
                    px_grid, py_grid = np.meshgrid(relief_px, relief_py)
                    relief = bilinear(relief_dsm, px_grid, py_grid)
                    risk = (relief > 2.0) | (np.abs(best_rgb[sl] - second_rgb[sl]).mean(axis=2) > 30.0)
                    elig_ratio = np.where(risk, 0.20, 0.35).astype(np.float32)
                    threshold_map[sl] = np.where(risk, 3.0, 6.0).astype(np.float32)
                else:
                    elig_ratio = 0.35
                eligible_tile = both_tile & (second_w[sl] > elig_ratio * best_w[sl])
                eligible_map[sl] = eligible_tile
                score[sl] = np.where(eligible_tile, d_best - d_sec, 0.0).astype(np.float32)
                print(
                    f"[ortho] seam evidence {window_index}/{len(score_windows)} windows; "
                    f"rows={row0 + 1}-{row1}"
                )
                if disk_backed and window_index % 3 == 0:
                    # Bounded page-cache footprint: without periodic release a
                    # full-canvas sweep keeps every touched memmap page
                    # resident and the external memory guard (which can only
                    # see RSS) stops large renders that are actually healthy.
                    store.flush(release=True)
            if disk_backed:
                store.flush(release=True)
            swap_count = 0
            swap_windows = list(_row_windows(H, tile_rows, halo=k))
            for window_index, (row0, row1, outer0, outer1) in enumerate(swap_windows, 1):
                blurred = _box_mean_2d(np.asarray(score[outer0:outer1]), k)
                local0, local1 = row0 - outer0, row1 - outer0
                swap = eligible_map[row0:row1] & (blurred[local0:local1] > threshold_map[row0:row1])
                count = int(swap.sum())
                if count:
                    for arr_a, arr_b in ((best_rgb, second_rgb),):
                        a = arr_a[row0:row1]
                        b = arr_b[row0:row1]
                        tmp = a[swap].copy()
                        a[swap] = b[swap]
                        b[swap] = tmp
                    bw = best_w[row0:row1]
                    sw = second_w[row0:row1]
                    tmp_w = bw[swap].copy(); bw[swap] = sw[swap]; sw[swap] = tmp_w
                    bid = best_id[row0:row1]
                    sid = second_id[row0:row1]
                    tmp_id = bid[swap].copy(); bid[swap] = sid[swap]; sid[swap] = tmp_id
                swap_count += count
                print(
                    f"[ortho] seam selection {window_index}/{len(swap_windows)} windows; "
                    f"rows={row0 + 1}-{row1}"
                )
                if disk_backed and window_index % 3 == 0:
                    store.flush(release=True)
            seam_stats["consensus_swapped_fraction"] = round(swap_count / max(1, W * H), 4)
            if disk_backed:
                store.flush(release=True)
            del score, eligible_map, threshold_map
        if args.blend == "seam-opt" and both_count:
            # Corridor MRF refinement on top of the consensus selection:
            # candidate-internal signals only (view weights and colours).
            from dronestrata.seam_opt import SEAM_OPT_VERSION, corridor_refine_swaps

            refine_halo = 8
            refine_count = 0
            refine_windows = list(_row_windows(H, tile_rows, halo=refine_halo))
            print(f"[ortho] seam-opt corridor refinement in {len(refine_windows)} bounded windows")
            for window_index, (row0, row1, outer0, outer1) in enumerate(refine_windows, 1):
                swap_full = corridor_refine_swaps(
                    np.asarray(best_rgb[outer0:outer1]),
                    np.asarray(second_rgb[outer0:outer1]),
                    np.asarray(best_w[outer0:outer1]),
                    np.asarray(second_w[outer0:outer1]),
                    np.asarray(best_id[outer0:outer1]),
                    np.asarray(valid[outer0:outer1]),
                )
                swap = swap_full[row0 - outer0 : row1 - outer0]
                count = int(swap.sum())
                if count:
                    a = best_rgb[row0:row1]; b = second_rgb[row0:row1]
                    tmp = a[swap].copy(); a[swap] = b[swap]; b[swap] = tmp
                    bw = best_w[row0:row1]; sw = second_w[row0:row1]
                    tmp_w = bw[swap].copy(); bw[swap] = sw[swap]; sw[swap] = tmp_w
                    bid = best_id[row0:row1]; sid = second_id[row0:row1]
                    tmp_id = bid[swap].copy(); bid[swap] = sid[swap]; sid[swap] = tmp_id
                refine_count += count
                print(
                    f"[ortho] seam-opt {window_index}/{len(refine_windows)} windows; "
                    f"rows={row0 + 1}-{row1}"
                )
                if disk_backed and window_index % 3 == 0:
                    store.flush(release=True)
            seam_stats["seam_opt_version"] = SEAM_OPT_VERSION
            seam_stats["seam_opt_swapped_fraction"] = round(refine_count / max(1, W * H), 5)
            if disk_backed:
                store.flush(release=True)
        for row0, row1, _, _ in _row_windows(H, tile_rows):
            tile_valid = valid[row0:row1]
            tile_rgb = np.clip(best_rgb[row0:row1], 0, 255).astype(np.uint8)
            tile_rgb[~tile_valid] = 0
            rgb8[row0:row1] = tile_rgb
        # Misregistration diagnostic: where a runner-up view exists, the colour
        # difference best-vs-second measures the ghosting that AVERAGING would
        # have produced (a proxy for local parallax displacement).
        diff_hist = np.zeros(2551, dtype=np.int64)
        diff_sum = 0.0
        diff_count = 0
        for row0, row1, _, _ in _row_windows(H, tile_rows):
            both_tile = valid[row0:row1] & (second_w[row0:row1] > 0)
            diff_tile = np.abs(best_rgb[row0:row1] - second_rgb[row0:row1]).mean(axis=2)
            values = diff_tile[both_tile]
            if values.size:
                diff_hist += np.histogram(values, bins=2551, range=(0.0, 255.1))[0]
                diff_sum += float(values.sum(dtype=np.float64))
                diff_count += int(values.size)

        def diff_quantile(fraction: float) -> float:
            if diff_count <= 0:
                return 0.0
            index = int(np.searchsorted(np.cumsum(diff_hist), math.ceil(diff_count * fraction)))
            return min(255.0, index * 255.1 / 2551)

        if diff_count:
            seam_stats.update({
                "overlap_color_diff_mean": round(diff_sum / diff_count, 2),
                "overlap_color_diff_median": round(diff_quantile(0.5), 2),
                "overlap_color_diff_p90": round(diff_quantile(0.9), 2),
            })
        # Seam visibility: colour step across winner boundaries vs the interior
        # texture gradient. ~1.0 = seams as invisible as normal texture. Both
        # axes and the exact processing-window boundaries are included.
        seam_stats.update(
            seam_contrast_metrics(
                rgb8,
                best_id,
                valid,
                tile_rows=tile_rows,
            )
        )
        # Fixed source-footprint-overlap grid. Measurement locations do not
        # disappear when a candidate drops difficult RGB or runner-up pixels.
        _memory_trace_probe(memory_trace, "seam_consensus_done")
        displacement = fixed_domain_displacement_metrics(
            best_rgb,
            second_rgb,
            valid,
            second_w > 0,
            footprint_overlap >= 2,
            pixel_size_m=res,
        )
        if debug_dir:
            from dronestrata.displacement_integrity import write_displacement_window_evidence

            displacement["evidence_bundle"] = write_displacement_window_evidence(
                debug_dir / "displacement_windows.npz",
                displacement,
                best_rgb,
                second_rgb,
                valid,
                second_w > 0,
                footprint_overlap >= 2,
                context_size_px=192,
            )
        # Neighbor-median RGB is inpainting even when the neighborhood is
        # small.  It cannot truthfully cite one source observation, so the
        # publication renderer leaves those cells NoData.
        if disk_backed:
            store.flush(release=True)
        _memory_trace_probe(memory_trace, "displacement_measured")
        seam_stats["pinhole_closure"] = {
            "status": "disabled",
            "reason": "publication pixels must map to an actual source observation",
            "filled_px": 0,
        }
        seam_stats["occlusion_candidates"] = audit_occlusion_candidates(
            valid,
            occ_w,
            projected_count,
            height=H, width=W, tile_rows=tile_rows,
        )
        seam_stats["occlusion_relaxed_fill"] = {
            "status": "disabled",
            "filled_px": 0,
            "reason": (
                "a ray rejected by the per-view z-buffer depicts its nearer "
                "foreground owner, not the hidden output surface"
            ),
        }
        publication_policy = getattr(args, "publish_footprint", "observed")
        trimmed_px = 0
        if publication_policy == "overlap2":
            # Compatibility-only margin trim.  This flat-plane approximation
            # is never the default over tall canopy and never drops whole
            # processing blocks.
            for trim_row0 in range(0, H, tile_rows):
                trim_row1 = min(H, trim_row0 + tile_rows)
                reliable = np.asarray(footprint_overlap[trim_row0:trim_row1]) >= 2
                tile_valid = np.asarray(valid[trim_row0:trim_row1], dtype=bool)
                drop = tile_valid & ~reliable
                if drop.any():
                    tile_valid[drop] = False
                    valid[trim_row0:trim_row1] = tile_valid
                    trimmed_px += int(drop.sum())
        if publication_policy == "union":
            publication_mask = union_mask
            publication_domain_name = "flat_plane_registered_source_footprint_union"
        else:
            publication_mask = store.allocate("publication_mask", (H, W), np.bool_)
            for trim_row0 in range(0, H, tile_rows):
                trim_row1 = min(H, trim_row0 + tile_rows)
                publication_mask[trim_row0:trim_row1] = (
                    np.asarray(footprint_overlap[trim_row0:trim_row1]) >= 2
                    if publication_policy == "overlap2"
                    else np.asarray(projected_count[trim_row0:trim_row1]) > 0
                )
            publication_domain_name = (
                "legacy_flat_plane_source_footprint_overlap_at_least_two"
                if publication_policy == "overlap2"
                else "actual_dsm_projected_source_observation_domain"
            )
        qa_expected_domain = publication_mask
        qa_domain_name = publication_domain_name
        if publication_policy == "observed":
            # Actual projections alone are a circular QA denominator: a
            # missing DSM cell produces no projection and could therefore
            # erase itself from the hole metric. Keep the relief-aware domain
            # while adding the independent >=2-camera flat-footprint domain.
            qa_expected_domain = store.allocate(
                "qa_expected_domain",
                (H, W),
                np.bool_,
            )
            for trim_row0 in range(0, H, tile_rows):
                trim_row1 = min(H, trim_row0 + tile_rows)
                qa_expected_domain[trim_row0:trim_row1] = (
                    observed_qa_expected_domain(
                        projected_count[trim_row0:trim_row1],
                        footprint_overlap[trim_row0:trim_row1],
                    )
                )
            qa_domain_name = (
                "actual_dsm_projected_domain_union_independent_flat_plane_"
                "source_overlap_at_least_two"
            )
        seam_stats["publication_footprint"] = {
            "policy": publication_policy,
            "trimmed_px": trimmed_px,
            "trimmed_area_m2": trimmed_px * res * res,
            "coarse_block_suppression": "disabled",
            "domain": publication_domain_name,
            "qa_expected_domain": qa_domain_name,
        }
        winner_boundary_px = 0
        winner_valid_px = 0
        previous_edge = None
        for row0 in range(0, H, tile_rows):
            row1 = min(H, row0 + tile_rows)
            ids_tile = np.asarray(best_id[row0:row1])
            valid_tile = np.asarray(valid[row0:row1], dtype=bool)
            winner_valid_px += int(valid_tile.sum())
            horizontal = (ids_tile[:, 1:] != ids_tile[:, :-1]) & valid_tile[:, 1:] & valid_tile[:, :-1]
            vertical = (ids_tile[1:, :] != ids_tile[:-1, :]) & valid_tile[1:, :] & valid_tile[:-1, :]
            winner_boundary_px += int(horizontal.sum()) + int(vertical.sum())
            if previous_edge is not None:
                edge_ids, edge_valid = previous_edge
                seam_row = (ids_tile[0] != edge_ids) & valid_tile[0] & edge_valid
                winner_boundary_px += int(seam_row.sum())
            previous_edge = (ids_tile[-1].copy(), valid_tile[-1].copy())
        seam_stats["winner_topology"] = {
            "boundary_px": winner_boundary_px,
            "valid_px": winner_valid_px,
            "boundary_crossings_per_m": (
                winner_boundary_px / max(1, winner_valid_px) / res
            ),
        }
        if disk_backed:
            store.flush(release=True)
        _memory_trace_probe(memory_trace, "occlusion_fill_done")
        seam_stats["fixed_domain_displacement"] = displacement
        displacement_quantiles = displacement["quantiles"]
        for source_name, target_name in (
            ("median_m", "local_displacement_median_m"),
            ("p75_m", "local_displacement_p75_m"),
            ("p90_m", "local_displacement_p90_m"),
            ("p95_m", "local_displacement_p95_m"),
            ("maximum_m", "local_displacement_maximum_m"),
        ):
            value = displacement_quantiles.get(source_name)
            if isinstance(value, (int, float)) and math.isfinite(value):
                seam_stats[target_name] = round(float(value), 3)
        seam_stats["local_displacement_samples"] = int(displacement["measured_window_count"])
        seam_stats["local_displacement_candidate_samples"] = int(displacement["planned_window_count"])
        seam_stats["local_displacement_measurable_fraction"] = round(
            float(displacement["measurable_fraction"]), 4
        )
        seam_stats["local_displacement_coverage_penalized_p90_m"] = displacement.get(
            "coverage_penalized_p90_m"
        )
        measured_windows = [
            item for item in displacement["windows"] if item.get("status") == "measured"
        ]
        seam_stats["local_displacement_severe_samples"] = sum(
            float(item.get("magnitude_px") or 0.0) > 24.0 for item in measured_windows
        )
        seam_stats["local_displacement_low_confidence_samples"] = sum(
            count
            for reason, count in displacement["rejection_counts"].items()
            if reason in {"weak_correlation", "ambiguous_repeated_texture"}
        )
        seam_stats["displacement_vectors"] = displacement["windows"]
    else:
        for row0, row1, _, _ in _row_windows(H, tile_rows):
            tile_valid = sum_w[row0:row1] > 0
            valid[row0:row1] = tile_valid
            tile_rgb = np.zeros((row1 - row0, W, 3), dtype=np.uint8)
            if tile_valid.any():
                weights = sum_w[row0:row1]
                blended = sum_rgb[row0:row1][tile_valid] / weights[tile_valid][:, None]
                tile_rgb[tile_valid] = np.clip(blended, 0, 255).astype(np.uint8)
            rgb8[row0:row1] = tile_rgb

    confidence = None
    multiview_difference_raster = None
    invalidation_reason = None
    invalidation_histogram = np.zeros(8, dtype=np.int64)
    confidence_summary: dict[str, object] = {
        "status": "not_generated",
        "meaning": "relative reconstruction evidence; not absolute positional accuracy",
    }
    if debug_dir:
        confidence = store.allocate("relative_confidence", (H, W), np.uint8)
        if wta:
            # 255 is NoData (no independently ranked runner-up); measurable
            # disagreement is encoded as 0..254 mean absolute RGB levels.
            multiview_difference_raster = store.allocate(
                "multiview_difference", (H, W), np.uint8, 255
            )
        invalidation_reason = store.allocate("invalidation_reason", (H, W), np.uint8)
        confidence_histogram = np.zeros(101, dtype=np.int64)
        confidence_sum = 0
        confidence_count = 0
        low_confidence_count = 0
        measured_surface_count = 0
        pdal_neighborhood_count = 0
        bounded_fill_count = 0
        x_coordinates = xmin + (np.arange(W, dtype=np.float64) + 0.5) * res
        dsm_x = np.floor((x_coordinates - gt[0]) / gt[1]).astype(np.int64)
        dsm_x_ok = (dsm_x >= 0) & (dsm_x < raw_support.shape[1])
        dsm_x_safe = np.clip(dsm_x, 0, raw_support.shape[1] - 1)
        confidence_windows = list(_row_windows(H, tile_rows))
        for window_index, (row0, row1, _, _) in enumerate(confidence_windows, 1):
            y_coordinates = ymax - (np.arange(row0, row1, dtype=np.float64) + 0.5) * res
            dsm_y = np.floor((y_coordinates - gt[3]) / gt[5]).astype(np.int64)
            dsm_y_ok = (dsm_y >= 0) & (dsm_y < raw_support.shape[0])
            dsm_y_safe = np.clip(dsm_y, 0, raw_support.shape[0] - 1)
            in_surface = dsm_y_ok[:, None] & dsm_x_ok[None, :]
            raw_tile = raw_support[dsm_y_safe[:, None], dsm_x_safe[None, :]] & in_surface
            pdal_tile = (
                pdal_neighborhood_support[
                    dsm_y_safe[:, None],
                    dsm_x_safe[None, :],
                ]
                & in_surface
            )
            bounded_tile = bounded_support[dsm_y_safe[:, None], dsm_x_safe[None, :]] & in_surface
            difference = (
                np.abs(best_rgb[row0:row1] - second_rgb[row0:row1]).mean(axis=2)
                if wta else None
            )
            if multiview_difference_raster is not None and difference is not None:
                measurable_difference = (
                    np.asarray(valid[row0:row1], dtype=bool)
                    & (np.asarray(second_w[row0:row1]) > 0)
                )
                encoded_difference = np.full(difference.shape, 255, dtype=np.uint8)
                encoded_difference[measurable_difference] = np.clip(
                    np.rint(difference[measurable_difference]), 0, 254
                ).astype(np.uint8)
                multiview_difference_raster[row0:row1] = encoded_difference
            tile = relative_evidence_confidence(
                valid[row0:row1],
                overlap[row0:row1],
                raw_tile,
                bounded_tile,
                best_view_weight=best_w[row0:row1] if wta else None,
                multiview_difference=difference,
            )
            confidence[row0:row1] = tile
            values = tile[tile > 0]
            if values.size:
                confidence_histogram += np.bincount(values, minlength=101)[:101]
                confidence_sum += int(values.sum(dtype=np.int64))
            confidence_count += int(values.size)
            low_confidence_count += int((values < 50).sum())
            if disk_backed and window_index % 3 == 0:
                store.flush(release=True)
            valid_tile = valid[row0:row1]
            measured_surface_count += int((valid_tile & raw_tile).sum())
            pdal_neighborhood_count += int((valid_tile & pdal_tile).sum())
            bounded_fill_count += int(
                (valid_tile & bounded_tile & ~raw_tile & ~pdal_tile).sum()
            )
            projected_tile = np.asarray(projected_count[row0:row1]) > 0
            strict_tile = np.asarray(overlap[row0:row1]) > 0
            flat_footprint_tile = np.asarray(union_mask[row0:row1], dtype=bool)
            reason_tile = np.zeros(valid_tile.shape, dtype=np.uint8)
            reason_tile[flat_footprint_tile & ~bounded_tile] = 3
            reason_tile[flat_footprint_tile & bounded_tile & ~projected_tile] = 4
            reason_tile[projected_tile & ~strict_tile] = 5
            reason_tile[projected_tile & strict_tile & ~valid_tile] = 6
            if wta:
                policy_excluded = (np.asarray(best_id[row0:row1]) >= 0) & ~valid_tile
                reason_tile[policy_excluded] = 7
            reason_tile[valid_tile] = 1
            invalidation_reason[row0:row1] = reason_tile
            invalidation_histogram += np.bincount(
                reason_tile.ravel(), minlength=len(invalidation_histogram)
            )[: len(invalidation_histogram)]
            print(
                f"[ortho] confidence evidence {window_index}/{len(confidence_windows)} windows; "
                f"rows={row0 + 1}-{row1}"
            )

        confidence_summary = {
            "status": "generated",
            "artifact": "confidence.tif",
            "scale": "1-100; 0=NoData",
            "meaning": "relative reconstruction evidence; not absolute positional accuracy",
            **summarize_confidence_histogram(
                confidence_histogram,
                value_sum=confidence_sum,
                value_count=confidence_count,
                low_confidence_count=low_confidence_count,
                measured_surface_count=measured_surface_count,
                pdal_neighborhood_count=pdal_neighborhood_count,
                bounded_fill_count=bounded_fill_count,
            ),
            "inputs": ["source_view_count", "view_incidence", "multiview_appearance_disagreement", "dsm_support_origin"],
        }

    out = drv.Create(str(candidate_ortho), W, H, 4, gdal.GDT_Byte,
                     options=["COMPRESS=LZW", "TILED=YES", "PHOTOMETRIC=RGB", "ALPHA=YES"])
    if out is None:
        raise RuntimeError("GDAL could not create the candidate orthomosaic")
    out.SetGeoTransform(ortho_output_gt)
    if output_projection:
        out.SetProjection(output_projection)
    out.SetMetadataItem("AREA_OR_POINT", "Area")
    out.SetMetadataItem("DRONESTRATA_NODATA_MODE", "ALPHA")
    out.SetMetadataItem("DRONESTRATA_ALPHA_NODATA_VALUE", "0")
    if georef_manifest is not None:
        out.SetMetadataItem("DRONESTRATA_GEOREFERENCE_SCHEMA", georef_manifest["schema"])
        out.SetMetadataItem("DRONESTRATA_EPSG", str(georef_manifest["epsg"]))
    color_interpretations = (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)
    color_bands = [out.GetRasterBand(ch + 1) for ch in range(3)]
    for ch, color_band in enumerate(color_bands):
        color_band.SetColorInterpretation(color_interpretations[ch])
    ab = out.GetRasterBand(4)
    ab.SetColorInterpretation(gdal.GCI_AlphaBand)
    ab.SetDescription("Validity alpha: 0=nodata, 255=valid")
    ab.SetMetadataItem("DRONESTRATA_NODATA_ROLE", "TRANSPARENCY")
    output_windows = list(_row_windows(H, tile_rows))
    for window_index, (row0, row1, _, _) in enumerate(output_windows, 1):
        output_rgb, output_alpha = encode_rgba_output_tile(
            rgb8[row0:row1],
            valid[row0:row1],
        )
        for ch, color_band in enumerate(color_bands):
            color_band.WriteArray(output_rgb[:, :, ch], 0, row0)
        ab.WriteArray(output_alpha, 0, row0)
        print(
            f"[ortho] writing output {window_index}/{len(output_windows)} windows; "
            f"rows={row0 + 1}-{row1}"
        )
    out.FlushCache()
    out = None

    if disk_backed:
        store.flush(release=True)
    _memory_trace_probe(memory_trace, "compose_export_done")
    # -- 6. Debug artifacts ------------------------------------------------------
    metrics_domain = qa_expected_domain if wta else union_mask
    image_metrics = tiled_image_metrics(rgb8, valid, overlap, metrics_domain, tile_rows=tile_rows)
    image_metrics["coverage_domain"] = (
        qa_domain_name if wta else "flat_plane_registered_source_footprint_union"
    )
    cov_in_union = float(image_metrics["coverage_within_footprint_union"])
    frag = largest_fragment_fraction(valid)
    raster_integrity = fragmentation_metrics(
        valid,
        metrics_domain,
        pixel_size_m=res,
        supporting_masks={
            "winner": (best_id >= 0) if wta else valid,
            "strictly_visible_source": overlap > 0,
            "flat_plane_source_overlap_at_least_two": footprint_overlap >= 2,
        },
        domain_name=image_metrics["coverage_domain"],
    )
    integrity_masks = fragmentation_analysis_masks(
        valid,
        metrics_domain,
        pixel_size_m=res,
    )
    imgs_ok = sum(1 for s in stats_images if s.get("sampled_px", 0) > 0)
    # Fixed-coordinate hotspot checks: local sharpness and best-vs-second colour
    # difference in named windows, so regression gating can hold KNOWN artifact
    # sites to account (a candidate cannot pass on global averages alone).
    crop_checks = []
    if args.check_crops and wta:
        half_c = 48
        for token in args.check_crops.split(";"):
            try:
                nx, ny = (float(v) for v in token.split(","))
            except ValueError:
                continue
            x = int(np.clip(nx * W, half_c, W - half_c - 1))
            y = int(np.clip(ny * H, half_c, H - half_c - 1))
            slc = (slice(y - half_c, y + half_c), slice(x - half_c, x + half_c))
            v_ok = valid[slc]
            entry = {"nx": round(nx, 4), "ny": round(ny, 4)}
            crop_gray = rgb8[slc].astype(np.float32).mean(axis=2)
            entry["lapvar"] = round(laplacian_variance(crop_gray, v_ok), 1)
            b2 = v_ok & (second_w[slc] > 0)
            entry["seam_diff"] = round(float(np.abs(best_rgb[slc] - second_rgb[slc]).mean(axis=2)[b2].mean()), 2) if b2.any() else None
            crop_checks.append(entry)
    anchor_x = float(georef_manifest["anchor"]["x"]) if georef_manifest is not None else 0.0
    anchor_y = float(georef_manifest["anchor"]["y"]) if georef_manifest is not None else 0.0
    global_extent = [xmin + anchor_x, ymin + anchor_y, xmax + anchor_x, ymax + anchor_y]
    published_footprint_validation = _validate_published_footprint(global_extent, georef_manifest)
    stats = {
        "schema": "dronestrata.ortho-stats/v2",
        "schema_version": 2,
        "dataset_fingerprint": dataset_fingerprint,
        "crop_checks": crop_checks,
        "canvas_px": [W, H],
        "resolution_m": res,
        "extent_m": [round(xmax - xmin, 1), round(ymax - ymin, 1)],
        "extent": global_extent,
        "geo_transform": list(ortho_output_gt),
        "coordinate_frame": "global_utm" if georef_manifest is not None else "local_reconstruction",
        "crs": (
            {
                "epsg": georef_manifest["epsg"],
                "wkt": output_projection,
                "units": "metre",
            }
            if georef_manifest is not None else None
        ),
        "working_frame_anchor": dict(georef_manifest["anchor"]) if georef_manifest is not None else None,
        "blend_mode": args.blend,
        "source_image_px": [next(iter(cams.values()))["w"], next(iter(cams.values()))["h"]],
        "images_total": expected_count,
        "images_registered": registered_from_source,
        "registration_ratio": round(registration_ratio, 4),
        "unregistered_images": sorted(set(source_names) - registered_names),
        "images_contributing": imgs_ok,
        "coverage_within_footprint_union": round(cov_in_union, 4),
        "coverage_within_expected_domain": round(cov_in_union, 4),
        "coverage_domain": image_metrics["coverage_domain"],
        "required_coverage_fraction": round(float(args.min_coverage), 4),
        "coverage_of_canvas": round(float(image_metrics["coverage_of_canvas"]), 4),
        "largest_fragment_fraction": round(frag, 4),
        "raster_integrity": raster_integrity,
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "valid_rgb_fraction_within_expected_footprint": round(
            float(raster_integrity["valid_rgb_fraction_within_expected_footprint"]), 6
        ),
        "internal_nodata_fraction": round(float(raster_integrity["internal_nodata_fraction"]), 6),
        "low_valid_density_fraction": round(float(raster_integrity["low_density_fraction"]), 6),
        "largest_internal_hole_area_m2": round(
            float(raster_integrity["largest_internal_hole_area_m2"]), 3
        ),
        "dsm_raw_fill_fraction": round(dsm_fill_frac, 4),
        "dsm_bounded_support_fraction": round(bounded_support_frac, 4),
        "dsm_raw_fill_fraction_full_extent": round(raw_support_full_extent_frac, 4),
        "dsm_bounded_support_fraction_full_extent": round(bounded_support_full_extent_frac, 4),
        "dsm_support_measurement": support_measurement,
        "dsm_coverage_preflight": coverage_preflight,
        "dsm_fill_distance_m": selected_fill_distance_m,
        "dsm_fill_distance_mode": "explicit" if fill_option_was_supplied else "automatic",
        "relative_confidence": confidence_summary,
        "invalidation_reasons": {
            "artifact": "invalidation_reason.tif" if invalidation_reason is not None else None,
            "class_pixel_counts": {
                "outside_diagnostic_domain": int(invalidation_histogram[0]),
                "published_strict_visibility": int(invalidation_histogram[1]),
                "retired_unsafe_occlusion_publication_class": int(invalidation_histogram[2]),
                "missing_bounded_surface": int(invalidation_histogram[3]),
                "bounded_surface_without_source_projection": int(invalidation_histogram[4]),
                "all_projected_sources_failed_strict_visibility": int(invalidation_histogram[5]),
                "strict_support_not_published": int(invalidation_histogram[6]),
                "legacy_publication_policy_exclusion": int(invalidation_histogram[7]),
            },
        },
        "memory_preflight": memory_preflight,
        "occlusion_rejected_px": sum(int(item.get("occluded_px", 0)) for item in stats_images),
        "mean_overlap_where_valid": round(float(image_metrics["mean_overlap_where_valid"]), 2),
        "sharpness_laplacian_var": round(float(image_metrics["sharpness_laplacian_var"]), 1),
        "color_mean_rgb": [round(float(value), 2) for value in image_metrics["color_mean_rgb"]] if image_metrics["color_mean_rgb"] else None,
        "color_std_rgb": [round(float(value), 2) for value in image_metrics["color_std_rgb"]] if image_metrics["color_std_rgb"] else None,
        **seam_stats,
        "per_image": stats_images,
        "radiometry": stats_radiometry,
        "memory_trace": memory_trace,
        "warp_field": {
            "sampled_px": warp_step_px,
            "fold_fraction": warp_fold_px / max(1, warp_step_px),
            "tear_fraction": warp_tear_px / max(1, warp_step_px),
        },
    }
    if georef_manifest is not None:
        georeference_validation = dict(georef_manifest.get("validation") or {})
        georeference_validation["gps_footprint_overlap"] = published_footprint_validation
        stats["georeference"] = {
            "schema": georef_manifest["schema"],
            "manifest_path": georef_manifest["manifest_path"],
            "epsg": georef_manifest["epsg"],
            "anchor": dict(georef_manifest["anchor"]),
            "expected_horizontal_accuracy_m": georef_manifest.get("expected_horizontal_accuracy_m"),
            "projected_gps_footprint": georef_manifest.get("projected_gps_footprint"),
            "residuals": georef_manifest.get("residuals"),
            "validation": georeference_validation,
            "basemap_verification": georef_manifest.get("basemap_verification"),
        }
    alignment_penalty = stats.get("local_displacement_coverage_penalized_p90_m")
    alignment_tolerance_m = max(1.5, 12.0 * res)
    alignment_evidence_incomplete = (
        isinstance(alignment_penalty, (int, float))
        and float(alignment_penalty) > alignment_tolerance_m
    )
    if debug_dir and georef_manifest is not None and alignment_evidence_incomplete:
        try:
            alignment_infill_plan = _targeted_alignment_infill_evidence(
                stats.get("fixed_domain_displacement"),
                images=images,
                cameras=cams,
                support_plane_z=support_plane_z,
                geotransform=tuple(float(value) for value in ortho_output_gt),
                epsg=int(georef_manifest["epsg"]),
            )
            if alignment_infill_plan:
                infill_plan = alignment_infill_plan
                _write_targeted_infill_artifacts(
                    debug_dir,
                    infill_plan,
                    output_projection=output_projection,
                    osr=osr,
                )
                stats["targeted_infill_plan"] = _targeted_infill_summary(infill_plan) or {
                    "status": infill_plan.get("status"),
                    "reason": (infill_plan.get("execution") or {}).get("reason"),
                }
        except Exception as exc:  # planning evidence cannot change product QA
            stats["targeted_infill_plan"] = {
                "status": "unavailable",
                "reason": str(exc),
            }
    metric_evidence = {
        "coverage_within_footprint_union": {
            "status": "measured",
            "method": image_metrics["coverage_domain"],
            "legacy_metric_name": True,
        },
        "coverage_within_expected_domain": {
            "status": "measured",
            "method": image_metrics["coverage_domain"],
        },
        "coverage_of_canvas": {"status": "measured", "method": "orthomosaic alpha"},
        "largest_fragment_fraction": {"status": "measured", "method": "4-connected orthomosaic alpha"},
        "valid_rgb_fraction_within_expected_footprint": {
            "status": "measured",
            "method": f"orthomosaic alpha inside {image_metrics['coverage_domain']}",
            "metric_definition_version": METRIC_DEFINITION_VERSION,
        },
        "internal_nodata_fraction": {
            "status": "measured",
            "method": f"orthomosaic alpha inside edge-eroded {image_metrics['coverage_domain']}",
            "metric_definition_version": METRIC_DEFINITION_VERSION,
        },
        "low_valid_density_fraction": {
            "status": "measured",
            "method": f"block-valid density inside edge-eroded {image_metrics['coverage_domain']}",
            "metric_definition_version": METRIC_DEFINITION_VERSION,
        },
        "largest_internal_hole_area_m2": {
            "status": "measured",
            "method": "four-connected fully missing cells inside the edge-eroded expected footprint",
            "metric_definition_version": METRIC_DEFINITION_VERSION,
        },
        "images_contributing": {"status": "measured", "method": "source-camera projection contributions"},
        "sharpness_laplacian_var": {"status": "measured", "method": "valid-pixel full-resolution Laplacian variance"},
        "color_mean_rgb": {"status": "measured", "method": "valid orthomosaic pixels"},
        "color_std_rgb": {"status": "measured", "method": "valid orthomosaic pixels"},
        "relative_confidence": {
            "status": "measured" if confidence_summary.get("status") == "generated" else "not_observable",
            "method": "source count, view incidence, multiview disagreement, and DSM support origin",
            "limitation": "Relative evidence score only; not a probability or absolute-accuracy estimate",
        },
    }
    optional_methods = {
        "seam_visibility_ratio": "winner-boundary gradient versus interior texture",
        "local_displacement_p90_m": (
            "Hann-windowed normalized phase correlation on a deterministic 150-window grid over "
            "projected two-view source-footprint overlap"
        ),
        "overlap_color_diff_mean": (
            "winner/runner-up appearance disagreement; diagnostic includes canopy parallax and is not "
            "used alone as a radiometry rejection"
        ),
    }
    for metric, method in optional_methods.items():
        value = stats.get(metric)
        metric_evidence[metric] = {
            "status": "measured" if isinstance(value, (int, float)) and math.isfinite(value) else "not_observable",
            "method": method,
            **({} if isinstance(value, (int, float)) and math.isfinite(value) else {
                "reason": "Insufficient independently visible overlap or reliable texture",
            }),
        }
    stats["metric_evidence"] = metric_evidence
    if debug_dir:
        mask_metadata = {
            "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
        }
        _write_debug_raster_atomic(
            drv,
            debug_dir / "expected_footprint.tif",
            np.where(metrics_domain, 1, 0).astype(np.uint8),
            gdal.GDT_Byte,
            ortho_output_gt,
            output_projection,
            nodata=0,
            description="QA expected domain for the selected publication policy: 1=inside, 0=outside",
            metadata={
                **mask_metadata,
                "DRONESTRATA_MASK_SEMANTICS": image_metrics["coverage_domain"],
            },
        )
        _write_debug_raster_atomic(
            drv,
            debug_dir / "projected_source_count.tif",
            projected_count,
            gdal.GDT_Byte,
            ortho_output_gt,
            output_projection,
            nodata=0,
            description="Number of source images whose frusta contain the DSM-projected cell before visibility filtering",
            metadata={
                **mask_metadata,
                "DRONESTRATA_MASK_SEMANTICS": "ACTUAL_DSM_PROJECTED_SOURCE_COUNT_BEFORE_VISIBILITY",
            },
        )
        if invalidation_reason is not None:
            _write_debug_raster_atomic(
                drv,
                debug_dir / "invalidation_reason.tif",
                invalidation_reason,
                gdal.GDT_Byte,
                ortho_output_gt,
                output_projection,
                nodata=0,
                description="Per-pixel publication or invalidation reason; see class metadata",
                metadata={
                    **mask_metadata,
                    "DRONESTRATA_MASK_SEMANTICS": "ORTHOMOSAIC_INVALIDATION_REASON",
                    "DRONESTRATA_CLASS_0": "OUTSIDE_DIAGNOSTIC_DOMAIN",
                    "DRONESTRATA_CLASS_1": "PUBLISHED_STRICT_VISIBILITY",
                    "DRONESTRATA_CLASS_2": "RETIRED_UNSAFE_OCCLUSION_PUBLICATION_CLASS",
                    "DRONESTRATA_CLASS_3": "MISSING_BOUNDED_SURFACE",
                    "DRONESTRATA_CLASS_4": "BOUNDED_SURFACE_WITHOUT_SOURCE_PROJECTION",
                    "DRONESTRATA_CLASS_5": "ALL_PROJECTED_SOURCES_FAILED_STRICT_VISIBILITY",
                    "DRONESTRATA_CLASS_6": "STRICT_SUPPORT_NOT_PUBLISHED",
                    "DRONESTRATA_CLASS_7": "LEGACY_PUBLICATION_POLICY_EXCLUSION",
                },
            )
        if wta and occ_w is not None and occ_id is not None:
            _write_debug_raster_atomic(
                drv,
                debug_dir / "occlusion_candidate_best_id.tif",
                occ_id,
                gdal.GDT_Int16,
                ortho_output_gt,
                output_projection,
                nodata=-1,
                description=(
                    "Best source image whose projected ray failed the strict "
                    "z-buffer; invalidation evidence only, never published"
                ),
                metadata={
                    **mask_metadata,
                    "DRONESTRATA_MASK_SEMANTICS": "OCCLUDED_SOURCE_CANDIDATE_ID",
                    "DRONESTRATA_PUBLICATION_ALLOWED": "NO",
                },
            )
            _write_debug_raster_atomic(
                drv,
                debug_dir / "occlusion_candidate_weight.tif",
                occ_w,
                gdal.GDT_Float32,
                ortho_output_gt,
                output_projection,
                nodata=0.0,
                description=(
                    "View-ranking weight of the best z-buffer-rejected source; "
                    "invalidation evidence only, never publication confidence"
                ),
                metadata={
                    **mask_metadata,
                    "DRONESTRATA_MASK_SEMANTICS": "OCCLUDED_SOURCE_CANDIDATE_WEIGHT",
                    "DRONESTRATA_PUBLICATION_ALLOWED": "NO",
                },
            )
        _write_debug_raster_atomic(
            drv,
            debug_dir / "rgb_validity.tif",
            np.where(valid, 1, 0).astype(np.uint8),
            gdal.GDT_Byte,
            ortho_output_gt,
            output_projection,
            nodata=0,
            description="Final orthomosaic RGB validity: 1=rendered source imagery, 0=NoData",
            metadata={
                **mask_metadata,
                "DRONESTRATA_MASK_SEMANTICS": "ORTHOMOSAIC_RGB_VALIDITY",
            },
        )
        analysis_factor = int(integrity_masks["analysis_downsample_factor"])
        analysis_transform = (
            ortho_output_gt[0],
            ortho_output_gt[1] * analysis_factor,
            ortho_output_gt[2],
            ortho_output_gt[3],
            ortho_output_gt[4],
            ortho_output_gt[5] * analysis_factor,
        )
        _write_debug_raster_atomic(
            drv,
            debug_dir / "valid_density.tif",
            np.asarray(integrity_masks["valid_density"], dtype=np.uint8),
            gdal.GDT_Byte,
            analysis_transform,
            output_projection,
            nodata=0,
            description="Valid RGB density within expected footprint blocks: 0-100 percent",
            metadata={
                **mask_metadata,
                "DRONESTRATA_MASK_SEMANTICS": "LOCAL_RGB_VALID_DENSITY_PERCENT",
                "DRONESTRATA_ANALYSIS_DOWNSAMPLE_FACTOR": str(analysis_factor),
            },
        )
        _write_debug_raster_atomic(
            drv,
            debug_dir / "internal_nodata.tif",
            np.asarray(integrity_masks["internal_nodata"], dtype=np.uint8),
            gdal.GDT_Byte,
            analysis_transform,
            output_projection,
            nodata=0,
            description="Internal fully missing orthomosaic blocks: 1=internal hole, 0=not a hole",
            metadata={
                **mask_metadata,
                "DRONESTRATA_MASK_SEMANTICS": "EDGE_DISTANCE_AWARE_INTERNAL_NODATA",
                "DRONESTRATA_ANALYSIS_DOWNSAMPLE_FACTOR": str(analysis_factor),
            },
        )
        global_footprints = []
        for footprint in footprints:
            global_quad = _global_footprint_quad(
                footprint["quad"],
                georef_manifest,
            )
            global_legacy_quad = _global_footprint_quad(
                footprint["legacy_pinhole_median_quad"],
                georef_manifest,
            )
            relief_xmin, relief_ymin, relief_xmax, relief_ymax = (
                float(value)
                for value in footprint["relief_aware_warp_bounds"]
            )
            if georef_manifest is not None:
                anchor = georef_manifest["anchor"]
                relief_xmin += float(anchor["x"])
                relief_xmax += float(anchor["x"])
                relief_ymin += float(anchor["y"])
                relief_ymax += float(anchor["y"])
            global_footprints.append({
                "name": footprint["name"],
                "quad": global_quad,
                "legacy_pinhole_median_quad": global_legacy_quad,
                "relief_aware_warp_bounds": [
                    relief_xmin,
                    relief_ymin,
                    relief_xmax,
                    relief_ymax,
                ],
                "relief_surface_z_range_m": footprint[
                    "relief_surface_z_range_m"
                ],
                "distorted_boundary_samples_per_edge": footprint[
                    "distorted_boundary_samples_per_edge"
                ],
                "warp_bbox_expansion_beyond_flat_plane_m": footprint[
                    "warp_bbox_expansion_beyond_flat_plane_m"
                ],
            })
        _write_json_atomic(debug_dir / "footprints.geojson", {
            "type": "FeatureCollection",
            "note": (
                f"global WGS84 / UTM EPSG:{georef_manifest['epsg']}"
                if georef_manifest is not None else "local reconstruction frame"
            ),
            **(
                {
                    "crs": {
                        "type": "name",
                        "properties": {"name": f"EPSG:{georef_manifest['epsg']}"},
                    }
                }
                if georef_manifest is not None else {}
            ),
            "features": [{
                "type": "Feature",
                "properties": {
                    "image": f["name"],
                    "legacy_pinhole_median_quad": f[
                        "legacy_pinhole_median_quad"
                    ],
                    "relief_aware_warp_bounds": f[
                        "relief_aware_warp_bounds"
                    ],
                    "relief_surface_z_range_m": f[
                        "relief_surface_z_range_m"
                    ],
                    "distorted_boundary_samples_per_edge": f[
                        "distorted_boundary_samples_per_edge"
                    ],
                    "warp_bbox_expansion_beyond_flat_plane_m": f[
                        "warp_bbox_expansion_beyond_flat_plane_m"
                    ],
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [f["quad"] + [f["quad"][0]]],
                },
            } for f in global_footprints],
        })
        if georef_manifest is not None:
            _write_json_atomic(debug_dir / "georeference_publication.json", stats["georeference"])
        _write_debug_raster_atomic(
            drv,
            debug_dir / "overlap_count.tif",
            overlap,
            gdal.GDT_Byte,
            ortho_output_gt,
            output_projection,
            description="Number of contributing source images",
        )
        _write_debug_raster_atomic(
            drv,
            debug_dir / "source_footprint_overlap.tif",
            footprint_overlap,
            gdal.GDT_Byte,
            ortho_output_gt,
            output_projection,
            nodata=0,
            description="Median-height flat-plane source-footprint count; approximate planning evidence only",
            metadata={
                "DRONESTRATA_MASK_SEMANTICS": "APPROXIMATE_FLAT_PLANE_SOURCE_FOOTPRINT_COUNT",
                "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
            },
        )
        if confidence is not None:
            _write_debug_raster_atomic(
                drv,
                debug_dir / "confidence.tif",
                confidence,
                gdal.GDT_Byte,
                ortho_output_gt,
                output_projection,
                nodata=0,
                description="Relative reconstruction evidence: 1=weak, 100=strong, 0=NoData",
                metadata={
                    "DRONESTRATA_CONFIDENCE_ROLE": "RELATIVE_RECONSTRUCTION_EVIDENCE",
                    "DRONESTRATA_CONFIDENCE_SCALE": "1-100",
                    "DRONESTRATA_CONFIDENCE_NODATA": "0",
                    "DRONESTRATA_CONFIDENCE_IS_ABSOLUTE_ACCURACY": "NO",
                    "DRONESTRATA_CONFIDENCE_INPUTS": "SOURCE_COUNT,VIEW_INCIDENCE,MULTIVIEW_DISAGREEMENT,DSM_SUPPORT_ORIGIN",
                },
            )
        if multiview_difference_raster is not None:
            _write_debug_raster_atomic(
                drv,
                debug_dir / "multiview_appearance_disagreement.tif",
                multiview_difference_raster,
                gdal.GDT_Byte,
                ortho_output_gt,
                output_projection,
                nodata=255,
                description=(
                    "Mean absolute RGB difference between the winning and "
                    "runner-up source observations; 255=not independently observable"
                ),
                metadata={
                    "DRONESTRATA_MASK_SEMANTICS": "WINNER_RUNNER_UP_MEAN_ABSOLUTE_RGB_DIFFERENCE",
                    "DRONESTRATA_LIMITATION": (
                        "Appearance disagreement combines parallax, occlusion, "
                        "radiometry, and scene motion; it is not a geometric residual alone"
                    ),
                    "DRONESTRATA_METRIC_DEFINITION_VERSION": METRIC_DEFINITION_VERSION,
                },
            )
        if wta:
            # Full-resolution winner map (georeferenced) so any defect in the
            # mosaic can be mapped back to its contributing source image.
            _write_debug_raster_atomic(
                drv,
                debug_dir / "winner_id.tif",
                best_id,
                gdal.GDT_Int16,
                ortho_output_gt,
                output_projection,
                nodata=-1,
                description="Winning source image identifier",
            )
            stats["winner_observation_provenance"] = write_winner_observation_provenance(
                debug_dir,
                gdal=gdal,
                images=images,
                cameras=cams,
                winner_id=best_id,
                winner_weight=best_w,
                valid=valid,
                surface=z_dsm,
                surface_geotransform=tuple(float(value) for value in gt),
                working_ortho_geotransform=tuple(float(value) for value in ortho_gt),
                output_geotransform=tuple(float(value) for value in ortho_output_gt),
                projection=output_projection,
                width=W,
                height=H,
                model_dir=model_dir,
                published_rgb=rgb8,
                images_dir=images_dir,
                radiometric=radiometric,
                scalar_means=means,
                global_median=global_med,
                tile_rows=tile_rows,
            )
            source_agreement = stats["winner_observation_provenance"][
                "published_source_observation_agreement"
            ]
            stats["metric_evidence"]["published_source_observation_agreement"] = {
                "status": (
                    "measured"
                    if source_agreement.get("status") in {"passed", "failed"}
                    else "not_observable"
                ),
                "method": source_agreement.get("method"),
                "sampled_pixel_count": source_agreement.get("sampled_pixel_count"),
                "result": source_agreement.get("status"),
            }
            _write_json_atomic(
                debug_dir / "winner_id_mapping.json",
                {
                    "schema": "dronestrata.winner-id-mapping/v1",
                    "images": stats["winner_observation_provenance"]["winner_id_mapping"],
                },
            )
            # Seamline map: which image won each cell (colour-hashed), plus the
            # best-vs-second colour-difference raster (misregistration proxy).
            ds_prev2 = max(1, int(np.ceil(max(H, W) / 1600)))
            wm = best_id[::ds_prev2, ::ds_prev2].astype(np.int32)
            wm_rgb = np.stack([(wm * 73) % 255, (wm * 151) % 255, (wm * 37) % 255], axis=-1).astype(np.uint8)
            wm_rgb[wm < 0] = 0
            mem_w = gdal.GetDriverByName("MEM").Create("", wm_rgb.shape[1], wm_rgb.shape[0], 3, gdal.GDT_Byte)
            for ch in range(3):
                mem_w.GetRasterBand(ch + 1).WriteArray(wm_rgb[:, :, ch])
            gdal.GetDriverByName("PNG").CreateCopy(str(debug_dir / "seamlines.png"), mem_w)
            best_preview = best_rgb[::ds_prev2, ::ds_prev2]
            second_preview = second_rgb[::ds_prev2, ::ds_prev2]
            both_preview = (best_w[::ds_prev2, ::ds_prev2] > 0) & (second_w[::ds_prev2, ::ds_prev2] > 0)
            diff_preview = np.zeros(both_preview.shape, dtype=np.float32)
            diff_preview[both_preview] = np.abs(best_preview - second_preview).mean(axis=2)[both_preview]
            dprev = np.clip(diff_preview * 3, 0, 255).astype(np.uint8)
            mem_d = gdal.GetDriverByName("MEM").Create("", dprev.shape[1], dprev.shape[0], 1, gdal.GDT_Byte)
            mem_d.GetRasterBand(1).WriteArray(dprev)
            gdal.GetDriverByName("PNG").CreateCopy(str(debug_dir / "overlap_misregistration.png"), mem_d)
        # Canonical preview preserves straight alpha. Explicit composites make
        # black RGB, transparency, and a UI background independently visible.
        ds_prev = max(1, int(np.ceil(max(H, W) / 1600)))
        vprev = valid[::ds_prev, ::ds_prev]
        sampled_rgb = np.asarray(rgb8[::ds_prev, ::ds_prev], dtype=np.uint8)
        preview_rgba = np.zeros((*vprev.shape, 4), dtype=np.uint8)
        preview_rgba[:, :, :3][vprev] = sampled_rgb[vprev]
        preview_rgba[:, :, 3] = np.where(vprev, 255, 0).astype(np.uint8)
        mem = gdal.GetDriverByName("MEM").Create("", vprev.shape[1], vprev.shape[0], 4, gdal.GDT_Byte)
        for ch, interpretation in enumerate(
            (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand, gdal.GCI_AlphaBand)
        ):
            band = mem.GetRasterBand(ch + 1)
            band.WriteArray(preview_rgba[:, :, ch])
            band.SetColorInterpretation(interpretation)
        gdal.GetDriverByName("PNG").CreateCopy(str(debug_dir / "ortho_preview.png"), mem)
        checker_size = 16
        checker_rows, checker_cols = np.indices(vprev.shape)
        checker = ((checker_rows // checker_size + checker_cols // checker_size) % 2) != 0
        preview_backgrounds = {
            "checkerboard": np.where(checker[:, :, None], 210, 142).astype(np.uint8),
            "black": np.zeros((*vprev.shape, 1), dtype=np.uint8),
            "white": np.full((*vprev.shape, 1), 255, dtype=np.uint8),
        }
        for label, background_channel in preview_backgrounds.items():
            background = np.repeat(background_channel, 3, axis=2)
            composite = background.copy()
            composite[vprev] = sampled_rgb[vprev]
            composite_mem = gdal.GetDriverByName("MEM").Create(
                "", composite.shape[1], composite.shape[0], 3, gdal.GDT_Byte
            )
            for ch, interpretation in enumerate(
                (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)
            ):
                band = composite_mem.GetRasterBand(ch + 1)
                band.WriteArray(composite[:, :, ch])
                band.SetColorInterpretation(interpretation)
            gdal.GetDriverByName("PNG").CreateCopy(
                str(debug_dir / f"ortho_preview_{label}.png"), composite_mem
            )
        stats["preview"] = {
            "schema": "dronestrata.raster-preview/v1",
            "source": "final_orthomosaic_rgb_and_alpha",
            "sampling": "nearest_pixel_at_fixed_stride",
            "downsample_factor": ds_prev,
            "dimensions_px": [int(vprev.shape[1]), int(vprev.shape[0])],
            "alpha": "straight_unpremultiplied_0_or_255",
            "pixel_encoding": "row-major-rgba8",
            "rgba_pixel_sha256": hashlib.sha256(preview_rgba.tobytes(order="C")).hexdigest(),
            "diagnostic_backgrounds": ["checkerboard", "black", "white"],
        }
        from dronestrata.evidence_map import write_evidence_map

        stats["evidence_map"] = write_evidence_map(debug_dir)
        _write_json_atomic(debug_dir / "stats.json", stats)
    print(
        "[ortho] stats: "
        + json.dumps({k: v for k, v in stats.items() if k != "per_image"}, default=_json_scalar)
    )

    if disk_backed:
        store.flush(release=True)
    _memory_trace_probe(memory_trace, "debug_artifacts_done")
    # -- 7. Validation gates ------------------------------------------------------
    failures: list[dict] = []

    def fail(code: str, message: str, *, overrideable: bool = True) -> None:
        failure = {
            "code": code,
            "message": message,
            "overrideable": overrideable,
            "overridden": bool(overrideable and _override_enabled(overrides, code)),
        }
        infill_summary = _targeted_infill_summary(infill_plan)
        if infill_summary is not None and code in {
            "coverage",
            "fragmentation",
            "fragmented_product",
            "dsm_raw_support",
            "dsm_support",
            "misregistration_evidence_incomplete",
            "local_misregistration",
        }:
            failure["context"] = {"targeted_infill_plan": infill_summary}
        failures.append(failure)

    if published_footprint_validation.get("status") == "failed":
        fail(
            "georeference_footprint",
            "Published raster does not overlap the GPS footprint within the expected positioning accuracy",
            overrideable=False,
        )

    if cov_in_union < args.min_coverage:
        fail("coverage", f"coverage within footprint union {cov_in_union:.1%} < required {args.min_coverage:.0%}")
    if frag < args.min_fragment:
        fail("fragmentation", f"largest connected fragment {frag:.1%} of valid pixels < required {args.min_fragment:.0%}")
    if raster_integrity["status"] == "fragmented":
        fail(
            "fragmented_product",
            "orthomosaic contains unexplained internal NoData: "
            f"{float(raster_integrity['internal_nodata_fraction']):.1%} of the interior domain; "
            f"largest hole {float(raster_integrity['largest_internal_hole_area_m2']):,.1f} m2",
        )
        failures[-1]["evidence"] = raster_integrity
    source_observation_agreement = (
        (stats.get("winner_observation_provenance") or {}).get(
            "published_source_observation_agreement"
        )
        if isinstance(stats.get("winner_observation_provenance"), dict)
        else None
    )
    if (
        isinstance(source_observation_agreement, dict)
        and source_observation_agreement.get("status") == "failed"
    ):
        fail(
            "source_observation_provenance_mismatch",
            "published RGB disagrees with its cited source-image observation",
            overrideable=False,
        )
        failures[-1]["evidence"] = source_observation_agreement
    if registration_ratio < args.min_registration:
        fail("partial_registration", f"only {registered_from_source}/{expected_count} source photos registered ({registration_ratio:.1%})")
    if imgs_ok < max(2, int(0.9 * expected_count)):
        fail("image_contribution", f"only {imgs_ok}/{expected_count} source images contributed pixels")
    if dsm_fill_frac < args.min_dsm_raw_support:
        fail(
            "dsm_raw_support",
            "source DSM support within the registered-camera footprint union "
            f"{dsm_fill_frac:.1%} < required {args.min_dsm_raw_support:.0%}",
        )
    if bounded_support_frac < args.min_dsm_support:
        fail(
            "dsm_support",
            "bounded DSM support within the registered-camera footprint union "
            f"{bounded_support_frac:.1%} < required {args.min_dsm_support:.0%}",
        )
    if W <= 0 or H <= 0 or abs(W - (xmax - xmin) / res) > 2 or abs(H - (ymax - ymin) / res) > 2:
        fail("canvas_invalid", "canvas dimensions inconsistent with extent/resolution", overrideable=False)
    severe_samples = int(stats.get("local_displacement_severe_samples") or 0)
    displacement_samples = int(stats.get("local_displacement_samples") or 0)
    displacement_candidates = int(stats.get("local_displacement_candidate_samples") or 0)
    displacement_measurable_fraction = float(stats.get("local_displacement_measurable_fraction") or 0.0)
    if displacement_candidates >= 30 and displacement_measurable_fraction < 0.5:
        fail(
            "misregistration_evidence_incomplete",
            "only "
            f"{displacement_samples}/{displacement_candidates} fixed-domain displacement windows were measurable; "
            "missing RGB, runner-up views, or ambiguous repetitive texture cannot be silently excluded",
        )
    if displacement_samples and severe_samples / displacement_samples > 0.1:
        fail(
            "local_misregistration",
            f"{severe_samples}/{displacement_samples} displacement checks exceed 24 pixels",
        )
    displacement_p90 = stats.get("local_displacement_p90_m")
    if isinstance(displacement_p90, (int, float)) and displacement_p90 > max(1.5, 12.0 * res):
        if not any(item["code"] == "local_misregistration" for item in failures):
            fail(
                "local_misregistration",
                f"90th-percentile local displacement is {displacement_p90:.2f} m",
            )
    penalized_displacement_p90 = stats.get("local_displacement_coverage_penalized_p90_m")
    if (
        isinstance(penalized_displacement_p90, (int, float))
        and penalized_displacement_p90 > max(1.5, 12.0 * res)
        and not any(
            item["code"] in {"local_misregistration", "misregistration_evidence_incomplete"}
            for item in failures
        )
    ):
        measured_p90 = float(displacement_p90) if isinstance(displacement_p90, (int, float)) else None
        rejection_counts = (
            stats.get("fixed_domain_displacement", {}).get("rejection_counts", {})
            if isinstance(stats.get("fixed_domain_displacement"), dict) else {}
        )
        fail(
            "misregistration_evidence_incomplete",
            "fixed-domain alignment evidence is incomplete: "
            f"{displacement_samples}/{displacement_candidates} windows measured"
            + (f" at {measured_p90:.2f} m p90" if measured_p90 is not None else "")
            + f"; conservative rejected-window penalty yields {penalized_displacement_p90:.2f} m p90",
        )
        failures[-1]["evidence"] = {
            "measured_windows": displacement_samples,
            "planned_windows": displacement_candidates,
            "measured_p90_m": measured_p90,
            "coverage_penalized_p90_m": float(penalized_displacement_p90),
            "rejection_counts": dict(rejection_counts),
        }
    seam_ratio = stats.get("seam_visibility_ratio")
    if isinstance(seam_ratio, (int, float)) and seam_ratio > 2.5:
        fail("seam_visibility", f"seam boundary contrast is {seam_ratio:.2f}x interior texture")
    winner_topology = stats.get("winner_topology") or {}
    boundary_per_m = winner_topology.get("boundary_crossings_per_m")
    if isinstance(boundary_per_m, (int, float)) and boundary_per_m > MAX_WINNER_BOUNDARY_CROSSINGS_PER_M:
        fail(
            "winner_regions_fragmented",
            f"winner-view regions cross a boundary {boundary_per_m:.2f} times per metre "
            f"(limit {MAX_WINNER_BOUNDARY_CROSSINGS_PER_M}); the mosaic is stitched from speckle-scale pieces",
        )
    warp_field = stats.get("warp_field") or {}
    fold_fraction = warp_field.get("fold_fraction")
    if isinstance(fold_fraction, (int, float)) and fold_fraction > MAX_WARP_FOLD_FRACTION:
        fail(
            "warp_field_incoherent",
            f"{fold_fraction:.2%} of adjacent output cells re-sample already-used source content "
            f"(fold-over duplication; limit {MAX_WARP_FOLD_FRACTION:.2%})",
        )
    # Raw winner/runner disagreement is deliberately not an acceptance gate.
    # In tall canopy it includes real parallax between different leaves even
    # when the selected WTA mosaic has invisible seams and registered texture.
    # Seam visibility and phase-correlation displacement are the output-quality
    # gates; this metric remains available for baseline regression diagnostics.
    stats["validation_failures"] = failures
    stats["validation_status"] = (
        "failed" if any(not failure["overridden"] for failure in failures)
        else "overridden" if failures else "passed"
    )
    if debug_dir:
        _write_json_atomic(debug_dir / "stats.json", stats)
    active_failures = [failure for failure in failures if not failure["overridden"]]
    structural_failures = [failure for failure in active_failures if not failure["overrideable"]]
    if structural_failures:
        summary = "; ".join(failure["message"] for failure in structural_failures)
        _write_stage_result(
            debug_dir, status="rejected", code="ortho.structural_validation",
            summary=summary, category="structural_validation", exit_code=2,
            evidence={"failures": structural_failures}, retryable=True,
        )
        store.close()
        print("[ortho] VALIDATION FAILED: " + summary)
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "qa_rejected")
        return 2
    _write_stage_result(
        debug_dir,
        status="candidate" if active_failures else "passed",
        code="ortho.qa_candidate" if active_failures else "ortho.passed",
        summary=(
            "; ".join(failure["message"] for failure in active_failures)
            if active_failures else "Orthomosaic rendering and validation completed"
        ),
        category="quality_validation" if active_failures else "success",
        exit_code=0,
        evidence={
            "failures": active_failures,
            "renderer": memory_preflight["renderer"],
            "targeted_infill_plan": _targeted_infill_summary(infill_plan),
        },
        retryable=bool(active_failures),
        overrideable=bool(active_failures),
    )
    store.close()
    _publish_raster_pair(candidate_ortho, candidate_dsm, requested_ortho, requested_dsm)
    try:
        candidate_dir.rmdir()
    except OSError:
        pass
    if active_failures:
        print(
            "[ortho] QA CANDIDATE: " + "; ".join(failure["message"] for failure in active_failures)
            + ". Candidate was staged for common product-contract rejection/inspection."
        )
    else:
        print(
            f"[ortho] OK: supported true-ortho, {cov_in_union:.1%} coverage in expected domain, "
            f"largest fragment {frag:.1%}, raw DSM support {dsm_fill_frac:.1%}"
        )
    return 0


def main() -> int:
    """Run the stage with machine-readable evidence and bounded cleanup."""
    global _ACTIVE_ARRAY_STORE, _ACTIVE_CANDIDATE_DIR, _ACTIVE_OUTPUT_PARENT
    try:
        return _main()
    except Exception as exc:  # noqa: BLE001 - subprocess boundary must serialize every failure
        traceback_lines = traceback.format_exc().splitlines()
        debug_dir = None
        try:
            index = sys.argv.index("--debug-dir")
            debug_dir = Path(sys.argv[index + 1]).expanduser().resolve()
        except (ValueError, IndexError):
            pass
        summary = f"Orthomosaic rendering stopped unexpectedly: {exc}"
        _write_stage_result(
            debug_dir,
            status="failed",
            code="ortho.unexpected_failure",
            summary=summary,
            category="unexpected",
            exit_code=1,
            evidence={
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "traceback_tail": traceback_lines[-40:],
            },
            retryable=True,
            actions=[{"code": "retry", "label": "Retry build"}],
        )
        if _ACTIVE_ARRAY_STORE is not None:
            try:
                _ACTIVE_ARRAY_STORE.close()
            except Exception:
                pass
        if (
            _ACTIVE_CANDIDATE_DIR is not None
            and _ACTIVE_CANDIDATE_DIR.exists()
            and _ACTIVE_OUTPUT_PARENT is not None
        ):
            try:
                _quarantine_candidate_dir(_ACTIVE_CANDIDATE_DIR, _ACTIVE_OUTPUT_PARENT, "unexpected_failure")
            except Exception:
                pass
        print(f"[ortho] UNEXPECTED FAILURE [{type(exc).__name__}]: {exc}", file=sys.stderr)
        print("\n".join(traceback_lines), file=sys.stderr)
        return 1
    finally:
        _ACTIVE_ARRAY_STORE = None
        _ACTIVE_CANDIDATE_DIR = None
        _ACTIVE_OUTPUT_PARENT = None


if __name__ == "__main__":
    sys.exit(main())
