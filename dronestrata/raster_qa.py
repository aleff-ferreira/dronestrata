# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded-memory, engine-neutral raster and source-overlap quality analysis."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from pathlib import Path
from typing import Any, Iterable


QA_STATS_SCHEMA = "dronestrata.raster-qa/v1"


def _largest_fragment_fraction(mask: Any) -> float:
    import numpy as np

    valid = np.asarray(mask, dtype=bool)
    total = int(valid.sum())
    if total == 0:
        return 0.0
    height, width = valid.shape
    seen = np.zeros_like(valid)
    largest = 0
    for row, col in zip(*np.nonzero(valid & ~seen)):
        if seen[row, col]:
            continue
        queue = [(int(row), int(col))]
        seen[row, col] = True
        size = 0
        while queue:
            y, x = queue.pop()
            size += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < height and 0 <= nx < width and valid[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        largest = max(largest, size)
    return largest / total


def _inferred_footprint(valid: Any) -> Any:
    """Fill only invalid holes not connected to the canvas exterior."""
    import numpy as np

    valid = np.asarray(valid, dtype=bool)
    height, width = valid.shape
    exterior = np.zeros_like(valid)
    queue: deque[tuple[int, int]] = deque()
    for x in range(width):
        for y in (0, height - 1):
            if not valid[y, x] and not exterior[y, x]:
                exterior[y, x] = True
                queue.append((y, x))
    for y in range(height):
        for x in (0, width - 1):
            if not valid[y, x] and not exterior[y, x]:
                exterior[y, x] = True
                queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < height and 0 <= nx < width and not valid[ny, nx] and not exterior[ny, nx]:
                exterior[ny, nx] = True
                queue.append((ny, nx))
    return ~exterior


def _laplacian_variance(gray: Any, valid: Any) -> float:
    import numpy as np

    gray = np.asarray(gray, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    laplacian = (
        -4.0 * gray
        + np.roll(gray, 1, axis=0)
        + np.roll(gray, -1, axis=0)
        + np.roll(gray, 1, axis=1)
        + np.roll(gray, -1, axis=1)
    )
    core = (
        valid
        & np.roll(valid, 1, axis=0)
        & np.roll(valid, -1, axis=0)
        & np.roll(valid, 1, axis=1)
        & np.roll(valid, -1, axis=1)
    )
    core[[0, -1], :] = False
    core[:, [0, -1]] = False
    return float(laplacian[core].var()) if core.any() else 0.0


def _preview(dataset: Any, max_size: int) -> tuple[Any, Any, int, int]:
    import numpy as np
    from osgeo import gdal

    width, height = dataset.RasterXSize, dataset.RasterYSize
    scale = min(1.0, max_size / max(width, height))
    out_width, out_height = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    rgb = np.stack([
        dataset.GetRasterBand(index).ReadAsArray(buf_xsize=out_width, buf_ysize=out_height)
        for index in range(1, min(3, dataset.RasterCount) + 1)
    ], axis=2).astype(np.float32)
    if rgb.shape[2] == 1:
        rgb = np.repeat(rgb, 3, axis=2)
    elif rgb.shape[2] == 2:
        rgb = np.concatenate([rgb, rgb[:, :, -1:]], axis=2)
    alpha_index = next(
        (
            index for index in range(1, dataset.RasterCount + 1)
            if dataset.GetRasterBand(index).GetColorInterpretation() == gdal.GCI_AlphaBand
        ),
        None,
    )
    if alpha_index is not None:
        valid = dataset.GetRasterBand(alpha_index).ReadAsArray(
            buf_xsize=out_width, buf_ysize=out_height,
        ) > 0
    else:
        valid = dataset.GetRasterBand(1).GetMaskBand().ReadAsArray(
            buf_xsize=out_width, buf_ysize=out_height,
        ) > 0
        nodata = dataset.GetRasterBand(1).GetNoDataValue()
        if nodata is not None:
            valid &= rgb[:, :, 0] != nodata
    valid &= np.isfinite(rgb).all(axis=2)
    return rgb[:, :, :3], valid, out_width, out_height


def _discover_overlap_tiles(root: Path | None, primary: Path, patterns: Iterable[str], limit: int) -> list[Path]:
    if root is None or not root.is_dir():
        return []
    candidates: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            resolved = path.resolve(strict=False)
            if not path.is_file() or resolved == primary.resolve(strict=False) or resolved in seen:
                continue
            if "quarantine" in {part.lower() for part in path.parts}:
                continue
            seen.add(resolved)
            candidates.append(path)
    if len(candidates) <= limit:
        return candidates
    indices = sorted({round(index * (len(candidates) - 1) / (limit - 1)) for index in range(limit)})
    return [candidates[index] for index in indices]


def _warp_tile(path: Path, bounds: tuple[float, float, float, float], width: int, height: int) -> tuple[Any, Any] | None:
    import numpy as np
    from osgeo import gdal

    source = gdal.Open(str(path), gdal.GA_ReadOnly)
    if source is None or source.RasterCount < 3:
        return None
    try:
        warped = gdal.Warp(
            "",
            source,
            format="MEM",
            outputBounds=bounds,
            width=width,
            height=height,
            resampleAlg="bilinear",
            dstAlpha=True,
            multithread=False,
        )
    except Exception:
        return None
    if warped is None or warped.RasterCount < 4:
        return None
    array = warped.ReadAsArray()
    if array is None or array.ndim != 3:
        return None
    rgb = np.transpose(array[:3], (1, 2, 0)).astype(np.float32)
    valid = array[-1] > 0
    valid &= np.isfinite(rgb).all(axis=2)
    return rgb, valid


def _phase_shift(first: Any, second: Any) -> tuple[int, int, float]:
    import numpy as np

    height, width = first.shape
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    fa = np.fft.fft2((first - first.mean()) * window)
    fb = np.fft.fft2((second - second.mean()) * window)
    cross = fa * np.conj(fb)
    cross /= np.maximum(np.abs(cross), 1e-9)
    correlation = np.abs(np.fft.ifft2(cross))
    py, px = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    dy = int(py if py <= height // 2 else py - height)
    dx = int(px if px <= width // 2 else px - width)
    confidence = float(correlation[py, px] / max(float(correlation.mean()), 1e-9))
    return dx, dy, confidence


def _overlap_metrics(
    views: list[tuple[Path, Any, Any]],
    final_gray: Any,
    final_valid: Any,
    pixel_size_m: float,
) -> dict[str, Any]:
    import numpy as np

    if len(views) < 2:
        return {}
    height, width = final_valid.shape
    overlap_count = np.zeros((height, width), dtype=np.uint16)
    boundary_x = np.zeros((height, width - 1), dtype=bool)
    boundary_y = np.zeros((height - 1, width), dtype=bool)
    for _path, _rgb, valid in views:
        overlap_count += valid
        boundary_x |= valid[:, :-1] != valid[:, 1:]
        boundary_y |= valid[:-1, :] != valid[1:, :]

    color_differences: list[Any] = []
    displacement: list[dict[str, Any]] = []
    rng = np.random.default_rng(17)
    half = 32
    for left in range(len(views)):
        for right in range(left + 1, len(views)):
            left_path, left_rgb, left_valid = views[left]
            right_path, right_rgb, right_valid = views[right]
            overlap = left_valid & right_valid
            count = int(overlap.sum())
            if count < 1024:
                continue
            differences = np.abs(left_rgb - right_rgb).mean(axis=2)[overlap]
            step = max(1, len(differences) // 20_000)
            color_differences.append(differences[::step])
            ys, xs = np.nonzero(overlap)
            order = rng.permutation(len(ys))
            accepted = 0
            for index in order[: min(len(order), 1500)]:
                y, x = int(ys[index]), int(xs[index])
                if y < half or x < half or y >= height - half or x >= width - half:
                    continue
                region = (slice(y - half, y + half), slice(x - half, x + half))
                if float(overlap[region].mean()) < 0.85:
                    continue
                first = left_rgb[region].mean(axis=2)
                second = right_rgb[region].mean(axis=2)
                if first.std() < 3 or second.std() < 3:
                    continue
                dx, dy, confidence = _phase_shift(first, second)
                displacement.append({
                    "x_px": x,
                    "y_px": y,
                    "dx_px": dx,
                    "dy_px": dy,
                    "mag_m": round(float(math.hypot(dx, dy) * pixel_size_m), 3),
                    "confidence": round(confidence, 2),
                    "left": left_path.name,
                    "right": right_path.name,
                    "severe": abs(dx) > 24 or abs(dy) > 24,
                })
                accepted += 1
                if accepted >= 3 or len(displacement) >= 80:
                    break
            if len(displacement) >= 80:
                break
        if len(displacement) >= 80:
            break

    result: dict[str, Any] = {
        "overlap_view_count": len(views),
        "overlap_pixel_fraction": round(float((overlap_count >= 2).mean()), 4),
    }
    if color_differences:
        values = np.concatenate(color_differences)
        result["overlap_color_diff_mean"] = round(float(values.mean()), 3)
    if displacement:
        reliable = [item for item in displacement if float(item.get("confidence", 0)) >= 5.0]
        magnitudes = [item["mag_m"] for item in reliable]
    else:
        reliable = []
        magnitudes = []
    if magnitudes:
        result.update({
            "local_displacement_p90_m": round(float(np.percentile(magnitudes, 90)), 3),
            "local_displacement_samples": len(reliable),
            "local_displacement_candidate_samples": len(displacement),
            "local_displacement_severe_samples": sum(bool(item["severe"]) for item in reliable),
            "displacement_vectors": displacement,
        })

    gradient_x = np.abs(final_gray[:, :-1] - final_gray[:, 1:])
    gradient_y = np.abs(final_gray[:-1, :] - final_gray[1:, :])
    seam_x = boundary_x & final_valid[:, :-1] & final_valid[:, 1:] & (
        (overlap_count[:, :-1] > 0) & (overlap_count[:, 1:] > 0)
    )
    seam_y = boundary_y & final_valid[:-1, :] & final_valid[1:, :] & (
        (overlap_count[:-1, :] > 0) & (overlap_count[1:, :] > 0)
    )
    interior_x = ~boundary_x & final_valid[:, :-1] & final_valid[:, 1:]
    interior_y = ~boundary_y & final_valid[:-1, :] & final_valid[1:, :]
    seam_values = np.concatenate([gradient_x[seam_x], gradient_y[seam_y]])
    interior_values = np.concatenate([gradient_x[interior_x], gradient_y[interior_y]])
    if len(seam_values) and len(interior_values) and float(interior_values.mean()) > 0:
        result["seam_visibility_ratio"] = round(float(seam_values.mean() / interior_values.mean()), 4)
        result["seam_boundary_gradient"] = round(float(seam_values.mean()), 3)
        result["interior_gradient"] = round(float(interior_values.mean()), 3)
    return result


def measure_raster_qa(
    ortho_path: str | Path,
    *,
    images_contributing: int,
    overlap_root: str | Path | None = None,
    overlap_patterns: Iterable[str] = ("**/Ort_*.tif",),
    max_size: int = 1024,
    max_overlap_views: int = 12,
) -> dict[str, Any]:
    import numpy as np
    from osgeo import gdal

    gdal.UseExceptions()
    ortho = Path(ortho_path).expanduser().resolve()
    dataset = gdal.Open(str(ortho), gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"Cannot open orthomosaic for QA: {ortho}")
    rgb, valid, width, height = _preview(dataset, max(128, int(max_size)))
    transform = tuple(float(value) for value in dataset.GetGeoTransform())
    full_width, full_height = dataset.RasterXSize, dataset.RasterYSize
    xmin = transform[0]
    ymax = transform[3]
    xmax = transform[0] + full_width * transform[1] + full_height * transform[2]
    ymin = transform[3] + full_width * transform[4] + full_height * transform[5]
    bounds = (min(xmin, xmax), min(ymin, ymax), max(xmin, xmax), max(ymin, ymax))
    pixel_size_m = math.sqrt(abs((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) / max(1, width * height)))
    footprint = _inferred_footprint(valid)
    gray = rgb.mean(axis=2)
    metrics: dict[str, Any] = {
        "schema": QA_STATS_SCHEMA,
        "canvas_px": [full_width, full_height],
        "qa_preview_px": [width, height],
        "extent": list(bounds),
        "geo_transform": list(transform),
        "coverage_within_footprint_union": round(float((valid & footprint).sum() / max(1, footprint.sum())), 4),
        "coverage_of_canvas": round(float(valid.mean()), 4),
        "largest_fragment_fraction": round(float(_largest_fragment_fraction(valid)), 4),
        "images_contributing": int(images_contributing),
        "sharpness_laplacian_var": round(_laplacian_variance(gray, valid), 3),
        "color_mean_rgb": [round(float(rgb[:, :, channel][valid].mean()), 3) for channel in range(3)] if valid.any() else None,
        "color_std_rgb": [round(float(rgb[:, :, channel][valid].std()), 3) for channel in range(3)] if valid.any() else None,
        "coverage_method": "alpha/mask with interior-hole footprint inference",
        "overlap_method": "co-registered individual orthophoto views",
    }
    evidence: dict[str, dict[str, Any]] = {
        "coverage_within_footprint_union": {
            "status": "estimated",
            "method": "alpha/mask with interior-hole footprint inference",
            "reason": "No independent source-view union has been measured yet",
        },
        "coverage_of_canvas": {"status": "measured", "method": "orthomosaic alpha or mask preview"},
        "largest_fragment_fraction": {"status": "measured", "method": "4-connected orthomosaic alpha or mask"},
        "images_contributing": {"status": "measured", "method": "reconstruction registration report"},
        "sharpness_laplacian_var": {"status": "measured", "method": "valid-pixel preview Laplacian variance"},
        "color_mean_rgb": {"status": "measured", "method": "valid-pixel orthomosaic preview"},
        "color_std_rgb": {"status": "measured", "method": "valid-pixel orthomosaic preview"},
    }
    root = Path(overlap_root).expanduser().resolve() if overlap_root else None
    tiles = _discover_overlap_tiles(root, ortho, overlap_patterns, max(2, int(max_overlap_views)))
    views: list[tuple[Path, Any, Any]] = []
    for tile in tiles:
        warped = _warp_tile(tile, bounds, width, height)
        if warped is not None and int(warped[1].sum()) >= 1024:
            views.append((tile, warped[0], warped[1]))
    if views:
        source_union = np.logical_or.reduce([view[2] for view in views])
        if source_union.any():
            metrics["coverage_within_footprint_union"] = round(
                float((valid & source_union).sum() / source_union.sum()), 4,
            )
            metrics["coverage_method"] = "alpha/mask coverage inside co-registered source-ortho union"
            evidence["coverage_within_footprint_union"] = {
                "status": "measured",
                "method": "orthomosaic alpha/mask inside co-registered source-ortho union",
                "view_count": len(views),
            }
    overlap_metrics = _overlap_metrics(views, gray, valid, pixel_size_m)
    metrics.update(overlap_metrics)
    overlap_methods = {
        "seam_visibility_ratio": "gradient at source-view support boundaries versus interior texture",
        "local_displacement_p90_m": "phase correlation of independently warped source-view overlap windows",
        "overlap_color_diff_mean": "absolute color difference between independently warped source views",
    }
    for name, method in overlap_methods.items():
        if name in overlap_metrics:
            evidence[name] = {
                "status": "estimated" if name == "seam_visibility_ratio" else "measured",
                "method": method,
                "view_count": len(views),
                "sample_count": int(overlap_metrics.get("local_displacement_samples") or 0)
                if name == "local_displacement_p90_m" else None,
            }
        else:
            evidence[name] = {
                "status": "not_observable",
                "method": method,
                "reason": "Fewer than two usable independent source views, insufficient overlap, or insufficient texture",
                "tiles_discovered": len(tiles),
                "tiles_warped": len(views),
            }
    failures: list[dict[str, Any]] = []
    if metrics["coverage_within_footprint_union"] < 0.85:
        failures.append({"code": "coverage", "message": "Orthomosaic coverage is below 85%", "overrideable": True})
    if metrics["largest_fragment_fraction"] < 0.9:
        failures.append({"code": "fragmentation", "message": "Largest valid fragment is below 90%", "overrideable": True})
    if metrics["sharpness_laplacian_var"] <= 1.0:
        failures.append({"code": "sharpness", "message": "Orthomosaic has near-zero measurable texture", "overrideable": True})
    seam_ratio = metrics.get("seam_visibility_ratio")
    if isinstance(seam_ratio, (int, float)) and seam_ratio > 2.5:
        failures.append({
            "code": "seam_visibility",
            "message": f"Source-view boundary contrast is {seam_ratio:.2f}x normal interior texture",
            "overrideable": True,
        })
    displacement = metrics.get("local_displacement_p90_m")
    displacement_limit = max(1.5, pixel_size_m * 12.0)
    if isinstance(displacement, (int, float)) and displacement > displacement_limit:
        failures.append({
            "code": "local_misregistration",
            "message": f"90th-percentile local source-view displacement is {displacement:.2f} m",
            "overrideable": True,
            "context": {"suggested_max_m": round(displacement_limit, 3)},
        })
    color_difference = metrics.get("overlap_color_diff_mean")
    if isinstance(color_difference, (int, float)) and color_difference > 60.0:
        failures.append({
            "code": "overlap_radiometry",
            "message": f"Mean source-view overlap color difference is {color_difference:.1f}/255",
            "overrideable": True,
        })
    missing_overlap = [name for name in overlap_methods if name not in metrics]
    warnings: list[dict[str, Any]] = []
    if missing_overlap:
        warnings.append({
            "code": "overlap_evidence_limited",
            "message": "Source-overlap diagnostics were not observable: " + ", ".join(missing_overlap),
            "overrideable": False,
            "context": {"tiles_discovered": len(tiles), "tiles_warped": len(views)},
        })
    metrics["metric_evidence"] = evidence
    metrics["validation_failures"] = failures
    metrics["validation_warnings"] = warnings
    return json.loads(json.dumps(metrics, allow_nan=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ortho", required=True)
    parser.add_argument("--images-contributing", required=True, type=int)
    parser.add_argument("--overlap-root")
    parser.add_argument("--overlap-pattern", action="append", default=[])
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--max-overlap-views", type=int, default=12)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    patterns = args.overlap_pattern or ["**/Ort_*.tif"]
    stats = measure_raster_qa(
        args.ortho,
        images_contributing=args.images_contributing,
        overlap_root=args.overlap_root,
        overlap_patterns=patterns,
        max_size=args.max_size,
        max_overlap_views=args.max_overlap_views,
    )
    output = Path(args.out).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(stats, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
