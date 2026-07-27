# SPDX-License-Identifier: AGPL-3.0-or-later
"""Camera geometry from COLMAP text models: poses, footprints, view counts.

Pure numpy — shared by the evidence store (per-cell view coverage where no
rendered overlap raster exists) and, later, the counterfactual planner's
visibility simulation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


def quaternion_rotation(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """World→camera rotation matrix from a COLMAP quaternion."""

    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 0:
        raise ValueError("Degenerate quaternion")
    w, x, y, z = qw / norm, qx / norm, qy / norm, qz / norm
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def load_text_model(model_dir: Path) -> dict[str, Any]:
    """Parse COLMAP cameras.txt + images.txt (poses only, points ignored)."""

    cameras: dict[int, dict[str, Any]] = {}
    for line in (model_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        camera_id, model = int(fields[0]), fields[1]
        width, height = int(fields[2]), int(fields[3])
        params = [float(value) for value in fields[4:]]
        if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        elif model in {"PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"}:
            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        else:
            raise ValueError(f"Unsupported camera model for footprint geometry: {model}")
        cameras[camera_id] = {
            "model": model, "width": width, "height": height,
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        }

    images: list[dict[str, Any]] = []
    lines = [
        line for line in (model_dir / "images.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    for header in lines[0::2]:
        fields = header.split()
        qw, qx, qy, qz = (float(value) for value in fields[1:5])
        translation = np.asarray([float(value) for value in fields[5:8]], dtype=np.float64)
        rotation = quaternion_rotation(qw, qx, qy, qz)
        images.append({
            "image_id": int(fields[0]),
            "camera_id": int(fields[8]),
            "name": fields[9],
            "rotation": rotation,
            "center": -rotation.T @ translation,
        })
    images.sort(key=lambda item: item["image_id"])
    return {"cameras": cameras, "images": images}


def ground_footprint(image: dict[str, Any], camera: dict[str, Any], ground_z: float) -> np.ndarray | None:
    """Project the image corners onto the horizontal plane z=ground_z.

    Returns a convex [4, 2] polygon in model coordinates, or None when any
    corner ray fails to intersect the plane below the camera (extreme tilt).
    """

    corners_px = np.asarray([
        [0.0, 0.0],
        [camera["width"], 0.0],
        [camera["width"], camera["height"]],
        [0.0, camera["height"]],
    ])
    directions_cam = np.column_stack([
        (corners_px[:, 0] - camera["cx"]) / camera["fx"],
        (corners_px[:, 1] - camera["cy"]) / camera["fy"],
        np.ones(4),
    ])
    directions_world = directions_cam @ image["rotation"]
    center = image["center"]
    dz = directions_world[:, 2]
    if not np.all(np.abs(dz) > 1e-9):
        return None
    scale = (ground_z - center[2]) / dz
    if not np.all(scale > 0):
        return None
    return (center[None, :2] + scale[:, None] * directions_world[:, :2]).astype(np.float64)


def rasterize_convex_polygon(polygon: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Boolean mask of grid cells whose centers fall inside a convex polygon.

    ``xs``/``ys`` are 1D cell-center coordinate vectors; result is [len(ys), len(xs)].
    Winding order is normalized internally.
    """

    area = 0.0
    for index in range(len(polygon)):
        x0, y0 = polygon[index]
        x1, y1 = polygon[(index + 1) % len(polygon)]
        area += x0 * y1 - x1 * y0
    vertices = polygon if area >= 0 else polygon[::-1]
    grid_x, grid_y = np.meshgrid(xs, ys)
    inside = np.ones(grid_x.shape, dtype=bool)
    for index in range(len(vertices)):
        x0, y0 = vertices[index]
        x1, y1 = vertices[(index + 1) % len(vertices)]
        inside &= (x1 - x0) * (grid_y - y0) - (y1 - y0) * (grid_x - x0) >= 0
        if not inside.any():
            break
    return inside


def count_views_on_grid(
    model: dict[str, Any],
    *,
    geotransform: tuple[float, ...],
    shape: tuple[int, int],
    ground_z: float,
    offset_xy: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Per-cell count of cameras whose ground footprint covers the cell.

    ``offset_xy`` converts model coordinates into the raster's frame (e.g. the
    georeference anchor when the raster is UTM and the model is anchored-local).
    """

    height, width = shape
    xs = geotransform[0] + (np.arange(width) + 0.5) * geotransform[1] - offset_xy[0]
    ys = geotransform[3] + (np.arange(height) + 0.5) * geotransform[5] - offset_xy[1]
    counts = np.zeros(shape, dtype=np.uint16)
    for image in model["images"]:
        polygon = ground_footprint(image, model["cameras"][image["camera_id"]], ground_z)
        if polygon is None:
            continue
        counts += rasterize_convex_polygon(polygon, xs, ys)
    return np.minimum(counts, 255).astype(np.uint8)
