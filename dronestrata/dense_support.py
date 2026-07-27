# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrity and coverage evidence for COLMAP dense depth products."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


DEPTH_PRODUCT_AUDIT_SCHEMA = "dronestrata.colmap-depth-products/v1"


def _read_colmap_array_header(path: Path) -> tuple[int, int, int, int]:
    """Read COLMAP's ``width&height&channels&`` binary-array header."""

    with path.open("rb") as handle:
        header = bytearray()
        while header.count(b"&") < 3 and len(header) < 128:
            value = handle.read(1)
            if not value:
                break
            header.extend(value)
        offset = handle.tell()
    if header.count(b"&") != 3:
        raise ValueError("missing COLMAP binary-array header")
    fields = bytes(header).split(b"&")[:3]
    try:
        width, height, channels = (int(field) for field in fields)
    except ValueError as exc:
        raise ValueError("invalid COLMAP binary-array dimensions") from exc
    if width <= 0 or height <= 0 or channels <= 0 or channels > 4:
        raise ValueError("implausible COLMAP binary-array dimensions")
    expected_bytes = offset + width * height * channels * np.dtype("<f4").itemsize
    if path.stat().st_size < expected_bytes:
        raise ValueError("truncated COLMAP binary-array payload")
    return width, height, channels, offset


def inspect_depth_product(path: Path) -> dict[str, Any]:
    """Measure finite positive depth support without loading a full map copy."""

    product_type = (
        "photometric" if path.name.endswith(".photometric.bin")
        else "geometric" if path.name.endswith(".geometric.bin")
        else "unknown"
    )
    view_name = path.name.removesuffix(f".{product_type}.bin") if product_type != "unknown" else path.stem
    result: dict[str, Any] = {
        "path": str(path),
        "view_name": view_name,
        "product_type": product_type,
        "file_bytes": path.stat().st_size,
        "status": "invalid",
    }
    try:
        width, height, channels, offset = _read_colmap_array_header(path)
        values = np.memmap(
            path,
            dtype="<f4",
            mode="r",
            offset=offset,
            shape=(width * height * channels,),
        )
        valid_count = int(np.count_nonzero(np.isfinite(values) & (values > 0.0)))
        value_count = int(values.size)
    except (OSError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update({
        "status": "passed",
        "width": width,
        "height": height,
        "channels": channels,
        "value_count": value_count,
        "valid_value_count": valid_count,
        "valid_fraction": valid_count / value_count,
    })
    return result


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "minimum": None,
            "p10": None,
            "median": None,
            "p90": None,
            "maximum": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "minimum": float(np.min(array)),
        "p10": float(np.percentile(array, 10)),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "maximum": float(np.max(array)),
    }


def audit_depth_products(depth_dir: Path, *, registered_images: int) -> dict[str, Any]:
    """Audit per-view depth validity and decide whether fusion-only recovery is safe."""

    paths = sorted(depth_dir.glob("*.bin")) if depth_dir.is_dir() else []
    products = [inspect_depth_product(path) for path in paths]
    valid_products = [item for item in products if item["status"] == "passed"]
    photo = [item for item in valid_products if item["product_type"] == "photometric"]
    geometry = [item for item in valid_products if item["product_type"] == "geometric"]
    photo_views = {str(item["view_name"]) for item in photo}
    geometry_views = {str(item["view_name"]) for item in geometry}
    registered_images = max(0, int(registered_images))
    required_photo_views = max(1, int(math.ceil(registered_images * 0.90)))
    photo_distribution = _distribution([float(item["valid_fraction"]) for item in photo])
    geometry_distribution = _distribution([float(item["valid_fraction"]) for item in geometry])

    reason_codes: list[str] = []
    if registered_images <= 0:
        reason_codes.append("registered_image_count_unavailable")
    if len(photo_views) < required_photo_views:
        reason_codes.append("insufficient_photometric_depth_views")
    if any(item["status"] != "passed" and item["product_type"] == "photometric" for item in products):
        reason_codes.append("invalid_photometric_depth_product")
    photo_median = photo_distribution["median"]
    if not isinstance(photo_median, float) or photo_median < 0.50:
        reason_codes.append("photometric_depth_support_too_sparse")

    geometry_fractions = [float(item["valid_fraction"]) for item in geometry]
    low_geometry_count = sum(value < 0.25 for value in geometry_fractions)
    geometry_spatial_risk = bool(
        geometry_fractions
        and (
            float(geometry_distribution["median"] or 0.0) < 0.35
            or low_geometry_count / len(geometry_fractions) > 0.50
        )
    )
    return {
        "schema": DEPTH_PRODUCT_AUDIT_SCHEMA,
        "status": "passed" if not reason_codes else "rejected",
        "registered_image_count": registered_images,
        "product_count": len(products),
        "valid_product_count": len(valid_products),
        "invalid_product_count": len(products) - len(valid_products),
        "photometric_view_count": len(photo_views),
        "geometric_view_count": len(geometry_views),
        "paired_view_count": len(photo_views & geometry_views),
        "required_photometric_view_count_for_recovery": required_photo_views,
        "photometric_valid_fraction": photo_distribution,
        "geometric_valid_fraction": geometry_distribution,
        "geometric_views_below_25_percent_valid": low_geometry_count,
        "geometric_consistency_spatial_risk": geometry_spatial_risk,
        "fusion_only_recovery_eligible": not reason_codes,
        "reason_codes": reason_codes,
        "products": products,
    }
