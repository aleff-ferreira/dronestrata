"""True orthorectification: project source images onto a DSM and blend a mosaic.

This replaces the old point-splatting product stage (which rasterized the dense
POINT CLOUD, colouring only cells that happened to contain 3D points — yielding a
sparse "patch cloud" with white nodata holes, square window artifacts, and no
ground/roads/water). A real orthophoto is made the other way around: for every
output ground cell, sample Z from a CONTINUOUS surface, project that 3D point
into each camera that sees it, and take the image colour — so every valid source
pixel contributes and the mosaic is continuous wherever any image has coverage.

Pipeline (runs under the COLMAP conda env's python: numpy + GDAL):
  1. Load the raw DSM raster (from the cleaned dense cloud) and fill ALL holes by
     iterative neighbourhood-mean dilation -> a continuous surface (interpolated
     Z is fine for orthorectification; it only steers the projection).
  2. Parse the geo-aligned UNDISTORTED COLMAP model (PINHOLE, TXT export).
  3. Output canvas = DSM extent at the requested resolution (the DSM is built
     from all images' points, i.e. the union of warped image bounds).
  4. Per image: intersect its ground footprint with the canvas, project the
     cells' (X, Y, Z_dsm) into the camera, bilinear-sample RGB, and accumulate
     with a radial feather weight (centre-of-image favoured). Weighted-average
     blending is order-independent -> no z-order seams; feathering removes hard
     seamlines; per-image exposure gains are normalised against the global
     median so radiometry stays consistent.
  5. Export RGBA GeoTIFF: alpha=255 ONLY where at least one image truly covers
     the cell; nothing valid is masked away and white is never used as fill.
  6. Emit debug artifacts (footprints GeoJSON, overlap-count raster, coverage
     preview, per-image stats) and enforce validation gates (coverage within
     the footprint union, fragmentation, dimensions) — the run FAILS loudly on
     a patchy/implausible product instead of shipping it.

Usage (invoked by colmap_engine via `micromamba run -p env_colmap python ...`):
  python orthorectify.py --model-dir dense/sparse_txt --images-dir dense/images \
      --dsm dsm_raw.tif --out-ortho Orthomosaic.tif --out-dsm dsm.tif \
      --resolution 0.19 --debug-dir ortho_debug
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np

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
            raise ValueError(f"Unsupported camera model '{model}'.")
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
        p = stripped.split()
        qw, qx, qy, qz = (float(v) for v in p[1:5])
        t = np.array([float(v) for v in p[5:8]], dtype=np.float64)
        R = qvec2rotmat(qw, qx, qy, qz)
        images.append({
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


def fill_holes(z: np.ndarray, nodata_mask: np.ndarray, max_iter: int = 8) -> np.ndarray:
    """Interpolate only within ``max_iter`` cells of measured DSM support.

    Remaining cells stay NaN and become declared DSM nodata.  Filling every hole
    with a global median made unsupported terrain look measured and allowed weak
    dense reconstructions to pass orthomosaic coverage gates.
    """
    z = z.astype(np.float32).copy()
    valid = ~nodata_mask
    z[~valid] = np.nan
    for _ in range(max_iter):
        nan_mask = np.isnan(z)
        if not nan_mask.any():
            break
        zp = np.pad(z, 1, mode="edge")
        stack = np.stack([
            zp[0:-2, 0:-2], zp[0:-2, 1:-1], zp[0:-2, 2:],
            zp[1:-1, 0:-2], zp[1:-1, 2:],
            zp[2:, 0:-2], zp[2:, 1:-1], zp[2:, 2:],
        ])
        counts = np.isfinite(stack).sum(axis=0)
        sums = np.nansum(stack, axis=0)
        neigh = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        newly = nan_mask & ~np.isnan(neigh)
        z[newly] = neigh[newly]
        if not newly.any():
            break
    return z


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
    bytes_per_pixel = 200 if blend == "wta-consensus" else 164 if blend == "wta" else 128
    return (
        int(width) * int(height) * bytes_per_pixel
        + int(dsm_pixels) * 40
        + max(0, int(max_source_pixels)) * 16
    )


def available_memory_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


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


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def laplacian_variance(gray: np.ndarray, valid: np.ndarray) -> float:
    """Sharpness metric: variance of the Laplacian over valid pixels."""
    lap = (-4.0 * gray
           + np.roll(gray, 1, 0) + np.roll(gray, -1, 0)
           + np.roll(gray, 1, 1) + np.roll(gray, -1, 1))
    core = valid & np.roll(valid, 1, 0) & np.roll(valid, -1, 0) & np.roll(valid, 1, 1) & np.roll(valid, -1, 1)
    return float(lap[core].var()) if core.any() else 0.0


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


def rasterize_quad(mask: np.ndarray, quad_px: np.ndarray) -> None:
    """OR a convex quad (pixel coords, 4x2 as x,y) into a boolean mask."""
    h, w = mask.shape
    xmin = max(0, int(np.floor(quad_px[:, 0].min())))
    xmax = min(w - 1, int(np.ceil(quad_px[:, 0].max())))
    ymin = max(0, int(np.floor(quad_px[:, 1].min())))
    ymax = min(h - 1, int(np.ceil(quad_px[:, 1].max())))
    if xmin > xmax or ymin > ymax:
        return
    ys, xs = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
    inside = np.ones(xs.shape, dtype=bool)
    for i in range(4):
        x1, y1 = quad_px[i]
        x2, y2 = quad_px[(i + 1) % 4]
        cross = (x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1)
        inside &= (cross <= 0) if _quad_is_cw(quad_px) else (cross >= 0)
    mask[ymin:ymax + 1, xmin:xmax + 1] |= inside


def _quad_is_cw(quad: np.ndarray) -> bool:
    s = 0.0
    for i in range(4):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % 4]
        s += (x2 - x1) * (y2 + y1)
    return s > 0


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="COLMAP TXT model dir (undistorted, geo-aligned)")
    ap.add_argument("--images-dir", required=True, help="Undistorted images dir")
    ap.add_argument("--dsm", required=True, help="Raw DSM GeoTIFF from the dense cloud (may contain nodata)")
    ap.add_argument("--out-ortho", required=True)
    ap.add_argument("--out-dsm", required=True, help="Filled continuous DSM output")
    ap.add_argument("--resolution", type=float, default=0.15, help="Ortho ground resolution (m/px)")
    ap.add_argument("--debug-dir", default=None)
    ap.add_argument("--min-coverage", type=float, default=0.85, help="Fail if valid coverage within the footprint union is below this")
    ap.add_argument("--min-fragment", type=float, default=0.90, help="Fail if the largest connected valid fragment is below this fraction")
    ap.add_argument("--blend", choices=["wta", "wta-consensus", "feather"], default="wta",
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
    ap.add_argument("--min-registration", type=float, default=0.8,
                    help="Minimum fraction of source-manifest photos present in the selected COLMAP model")
    ap.add_argument("--min-dsm-support", type=float, default=0.6,
                    help="Minimum fraction of DSM cells directly observed by dense reconstruction")
    ap.add_argument("--dsm-fill-distance-m", type=float, default=4.0,
                    help="Maximum distance from measured DSM support that may be interpolated")
    ap.add_argument("--max-memory-gb", type=float, default=0.0,
                    help="Hard working-set limit; 0 uses 65% of currently available RAM")
    ap.add_argument("--qa-overrides", default="",
                    help="Explicit JSON object of operator-approved QA override codes")
    ap.add_argument("--visibility-bin", type=int, default=2,
                    help="Source-image z-buffer bin size in pixels")
    ap.add_argument("--visibility-tolerance-m", type=float, default=1.0,
                    help="Depth tolerance for DSM visibility filtering")
    args = ap.parse_args()
    overrides = _parse_overrides(args.qa_overrides)

    requested_ortho = Path(args.out_ortho).expanduser().resolve()
    requested_dsm = Path(args.out_dsm).expanduser().resolve()
    if requested_ortho.exists() or requested_dsm.exists():
        raise FileExistsError("Orthorectification output already exists; use a unique run/staging path")
    candidate_dir = requested_ortho.parent / f".orthorectify-stage-{uuid.uuid4().hex}"
    candidate_dir.mkdir(parents=True, exist_ok=False)
    candidate_ortho = candidate_dir / "Orthomosaic.tif"
    candidate_dsm = candidate_dir / "DSM.tif"

    from osgeo import gdal

    gdal.UseExceptions()

    model_dir = Path(args.model_dir)
    images_dir = Path(args.images_dir)
    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)

    # -- 1. DSM: bounded interpolation, preserving unsupported cells as nodata --
    ds = gdal.Open(args.dsm)
    if ds is None:
        raise RuntimeError(f"Cannot open raw DSM: {args.dsm}")
    gt = ds.GetGeoTransform()
    projection = ds.GetProjection()
    band = ds.GetRasterBand(1)
    z_raw = band.ReadAsArray().astype(np.float32)
    nodata = band.GetNoDataValue()
    nodata_mask = ~np.isfinite(z_raw) if nodata is None else (~np.isfinite(z_raw) | (z_raw == np.float32(nodata)))
    dsm_fill_frac = 1.0 - float(nodata_mask.mean())
    dsm_cell_m = max(abs(float(gt[1])), abs(float(gt[5])), 1e-6)
    fill_iterations = max(0, int(math.ceil(max(0.0, args.dsm_fill_distance_m) / dsm_cell_m)))
    z_dsm = fill_holes(z_raw, nodata_mask, max_iter=fill_iterations)
    bounded_support = np.isfinite(z_dsm)
    level = 0 if args.no_dsm_smooth else args.dsm_smooth_level
    if level >= 1:
        zp = np.pad(z_dsm, 1, mode="edge")
        stack = np.stack([zp[dy:dy + z_dsm.shape[0], dx:dx + z_dsm.shape[1]] for dy in range(3) for dx in range(3)])
        with np.errstate(all="ignore"):
            z_dsm = np.nanmedian(stack, axis=0).astype(np.float32)
        z_dsm[~bounded_support] = np.nan
    for _ in range(0 if level < 2 else (1 if level == 2 else 3)):
        zp2 = np.pad(z_dsm, 2, mode="edge")
        acc = np.zeros_like(z_dsm, dtype=np.float32)
        counts = np.zeros_like(z_dsm, dtype=np.float32)
        for dy in range(5):
            for dx in range(5):
                sample = zp2[dy:dy + z_dsm.shape[0], dx:dx + z_dsm.shape[1]]
                finite = np.isfinite(sample)
                acc += np.where(finite, sample, 0.0)
                counts += finite
        z_dsm = np.where(counts > 0, acc / np.maximum(counts, 1), np.nan).astype(np.float32)
        z_dsm[~bounded_support] = np.nan
    print(
        f"[ortho] DSM {z_dsm.shape[1]}x{z_dsm.shape[0]} @ {gt[1]:g}m, "
        f"raw support {dsm_fill_frac:.1%}, bounded support {bounded_support.mean():.1%} "
        f"({args.dsm_fill_distance_m:g}m interpolation, smooth level {level})"
    )

    drv = gdal.GetDriverByName("GTiff")
    out_dsm = drv.Create(str(candidate_dsm), z_dsm.shape[1], z_dsm.shape[0], 1, gdal.GDT_Float32,
                         options=["COMPRESS=LZW", "TILED=YES"])
    out_dsm.SetGeoTransform(gt)
    if projection:
        out_dsm.SetProjection(projection)
    dsm_band = out_dsm.GetRasterBand(1)
    dsm_band.SetNoDataValue(-9999.0)
    dsm_band.WriteArray(np.where(np.isfinite(z_dsm), z_dsm, -9999.0).astype(np.float32))
    out_dsm.FlushCache()
    out_dsm = None

    # -- 2. Model --------------------------------------------------------------
    cams = parse_cameras_txt(model_dir / "cameras.txt")
    images = parse_images_txt(model_dir / "images.txt")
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

    # -- 3. Canvas = DSM extent (built from ALL images' points) ---------------
    res = float(args.resolution)
    if not math.isfinite(res) or res <= 0:
        raise ValueError("Orthomosaic resolution must be a positive finite number")
    xmin = gt[0]
    ymax = gt[3]
    xmax = gt[0] + gt[1] * z_dsm.shape[1]
    ymin = gt[3] + gt[5] * z_dsm.shape[0]
    W = int(math.ceil((xmax - xmin) / res))
    H = int(math.ceil((ymax - ymin) / res))
    ortho_gt = (xmin, res, 0.0, ymax, 0.0, -res)
    print(f"[ortho] canvas {W}x{H} px @ {res:g} m ({xmax - xmin:.0f}x{ymax - ymin:.0f} m)")

    max_source_pixels = max((int(cam["w"]) * int(cam["h"]) for cam in cams.values()), default=0)
    memory_estimate = estimate_working_set_bytes(
        W,
        H,
        int(z_dsm.size),
        args.blend,
        max_source_pixels=max_source_pixels,
    )
    available = available_memory_bytes()
    memory_budget = int(args.max_memory_gb * (1024 ** 3)) if args.max_memory_gb > 0 else (
        int(available * 0.65) if available else 8 * 1024 ** 3
    )
    memory_preflight = {
        "estimated_bytes": memory_estimate,
        "budget_bytes": memory_budget,
        "available_bytes": available,
        "overridden": _override_enabled(overrides, "memory_preflight"),
    }
    if memory_estimate > memory_budget:
        memory_preflight["recommended_resolution_m"] = round(
            res * math.sqrt(memory_estimate / max(memory_budget, 1)) * 1.08,
            4,
        )
    if memory_estimate > memory_budget and not memory_preflight["overridden"]:
        if debug_dir:
            _write_json_atomic(debug_dir / "stats.json", {
                "schema": "dronesuit.ortho-stats/v2",
                "dataset_fingerprint": dataset_fingerprint,
                "canvas_px": [W, H],
                "memory_preflight": memory_preflight,
                "validation_failures": [{
                    "code": "memory_preflight",
                    "message": f"Estimated {memory_estimate / 1024**3:.1f} GiB exceeds {memory_budget / 1024**3:.1f} GiB budget",
                    "overrideable": True,
                }],
            })
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "memory_preflight")
        print(
            f"[ortho] MEMORY PREFLIGHT FAILED: estimated {memory_estimate / 1024**3:.1f} GiB, "
            f"budget {memory_budget / 1024**3:.1f} GiB; try at least "
            f"{memory_preflight['recommended_resolution_m']:.3f} m/px or explicitly override memory_preflight"
        )
        return 3

    # Worst-case uncompressed output plus temporary GTiff blocks. Compression is
    # not credited because noisy canopy imagery can be close to incompressible.
    disk_required = int(W) * int(H) * 6 + int(z_dsm.size) * 8 + 256 * 1024 * 1024
    disk_free = shutil.disk_usage(candidate_dir).free
    disk_preflight = {
        "required_bytes": disk_required,
        "free_bytes": disk_free,
        "overridden": _override_enabled(overrides, "disk_preflight"),
    }
    memory_preflight["disk"] = disk_preflight
    if disk_free < disk_required and not disk_preflight["overridden"]:
        if debug_dir:
            _write_json_atomic(debug_dir / "stats.json", {
                "schema": "dronesuit.ortho-stats/v2",
                "dataset_fingerprint": dataset_fingerprint,
                "canvas_px": [W, H],
                "memory_preflight": memory_preflight,
                "validation_failures": [{
                    "code": "disk_preflight",
                    "message": f"Product needs about {disk_required / 1024**3:.1f} GiB but only {disk_free / 1024**3:.1f} GiB is free",
                    "overrideable": True,
                }],
            })
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "disk_preflight")
        print(
            f"[ortho] DISK PREFLIGHT FAILED: need {disk_required / 1024**3:.1f} GiB, "
            f"only {disk_free / 1024**3:.1f} GiB is free"
        )
        return 3

    wta = args.blend in ("wta", "wta-consensus")
    consensus = args.blend == "wta-consensus"
    if wta:
        # Winner-take-all: track the best (most-nadir) view's colour per cell and
        # the runner-up for seam/misregistration diagnostics — never average views.
        best_rgb = np.zeros((H, W, 3), dtype=np.float32)
        best_w = np.zeros((H, W), dtype=np.float32)
        best_id = np.full((H, W), -1, dtype=np.int16)
        second_rgb = np.zeros((H, W, 3), dtype=np.float32)
        second_w = np.zeros((H, W), dtype=np.float32)
        second_id = np.full((H, W), -1, dtype=np.int16)
        if consensus:
            # Feathered multi-view mean, used ONLY as a consensus reference for
            # seam placement — never as output colour (that would smear).
            cons_rgb = np.zeros((H, W, 3), dtype=np.float32)
            cons_w = np.zeros((H, W), dtype=np.float32)
    else:
        sum_rgb = np.zeros((H, W, 3), dtype=np.float32)
        sum_w = np.zeros((H, W), dtype=np.float32)
    overlap = np.zeros((H, W), dtype=np.uint8)
    union_mask = np.zeros((H, W), dtype=bool)

    if not np.isfinite(z_dsm).any():
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "dsm_no_support")
        print("[ortho] VALIDATION FAILED: DSM contains no measured or bounded-interpolation support")
        return 2
    z_med = float(np.nanmedian(z_dsm))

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

    # -- 4b. Warp + blend every image ------------------------------------------
    stats_images = []
    footprints = []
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
        footprints.append({"name": img["name"], "quad": quad.tolist()})
        quad_px = np.stack([(quad[:, 0] - xmin) / res, (ymax - quad[:, 1]) / res], axis=1)
        rasterize_quad(union_mask, quad_px)

        pad = 10.0  # metres beyond the flat-plane footprint (terrain relief)
        c0 = max(0, int((quad[:, 0].min() - pad - xmin) / res))
        c1 = min(W, int(math.ceil((quad[:, 0].max() + pad - xmin) / res)))
        r0 = max(0, int((ymax - (quad[:, 1].max() + pad)) / res))
        r1 = min(H, int(math.ceil((ymax - (quad[:, 1].min() - pad)) / res)))
        if c0 >= c1 or r0 >= r1:
            stats_images.append({"name": img["name"], "sampled_px": 0, "note": "footprint outside canvas"})
            continue

        cols = np.arange(c0, c1, dtype=np.float32)
        rows = np.arange(r0, r1, dtype=np.float32)
        Xg = xmin + (cols + 0.5) * res
        Yg = ymax - (rows + 0.5) * res
        XX, YY = np.meshgrid(Xg, Yg)
        # Z from the continuous DSM (bilinear in DSM pixel space)
        dsm_px = (XX - gt[0]) / gt[1]
        dsm_py = (YY - gt[3]) / gt[5]
        ZZ = bilinear(z_dsm, dsm_px, dsm_py)

        R, t = img["R"], img["t"]
        Pc_x = R[0, 0] * XX + R[0, 1] * YY + R[0, 2] * ZZ + t[0]
        Pc_y = R[1, 0] * XX + R[1, 1] * YY + R[1, 2] * ZZ + t[1]
        Pc_z = R[2, 0] * XX + R[2, 1] * YY + R[2, 2] * ZZ + t[2]
        in_front = np.isfinite(ZZ) & np.isfinite(Pc_z) & (Pc_z > 0.1)
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = Pc_x / Pc_z
            yn = Pc_y / Pc_z
            # Forward radial distortion (SIMPLE_RADIAL/RADIAL) so the ORIGINAL
            # full-resolution photos can be sampled directly — texture is
            # resampled exactly once, at final export resolution.
            if cam["k1"] != 0.0 or cam["k2"] != 0.0:
                r2 = xn * xn + yn * yn
                factor = 1.0 + cam["k1"] * r2 + cam["k2"] * r2 * r2
                xn = xn * factor
                yn = yn * factor
            u = cam["fx"] * xn + cam["cx"]
            v = cam["fy"] * yn + cam["cy"]
        inside_projected = in_front & (u >= 0) & (u <= cam["w"] - 1) & (v >= 0) & (v <= cam["h"] - 1)
        inside = camera_visibility_mask(
            u,
            v,
            Pc_z,
            inside_projected,
            cam["w"],
            cam["h"],
            bin_size=max(1, args.visibility_bin),
            tolerance_m=max(0.0, args.visibility_tolerance_m),
        )
        n_sampled = int(inside.sum())
        if n_sampled == 0:
            stats_images.append({"name": img["name"], "sampled_px": 0, "note": "no cells project inside frame"})
            continue

        d = gdal.Open(str(path))
        rgb = np.transpose(d.ReadAsArray()[:3], (1, 2, 0)).astype(np.float32)
        gain = 1.0
        if img["name"] in means and means[img["name"]] > 1:
            gain = float(np.clip(global_med / means[img["name"]], 0.8, 1.25))

        uu = np.where(inside, u, 0).astype(np.float32)
        vv = np.where(inside, v, 0).astype(np.float32)
        colors = bilinear(rgb, uu, vv) * gain
        # Geometry/quality weight: incidence angle plus distance from the source
        # image edge. Hidden DSM cells were already removed by the z-buffer above.
        C = img["center"]
        view_distance = np.sqrt((XX - C[0]) ** 2 + (YY - C[1]) ** 2 + (ZZ - C[2]) ** 2)
        cos_incidence = np.clip(np.abs(C[2] - ZZ) / np.maximum(view_distance, 1e-3), 0.0, 1.0)
        edge_x = 1.0 - np.abs((u - cam["cx"]) / max(cam["w"] * 0.5, 1.0))
        edge_y = 1.0 - np.abs((v - cam["cy"]) / max(cam["h"] * 0.5, 1.0))
        edge_quality = np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0)
        quality = cos_incidence ** 4 * (0.15 + 0.85 * edge_quality ** 2)
        wgt = np.where(inside, quality, 0.0).astype(np.float32)

        sl = (slice(r0, r1), slice(c0, c1))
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
        else:
            w_feather = wgt
            sum_rgb[sl] += colors * w_feather[..., None]
            sum_w[sl] += w_feather
        overlap[sl] = np.minimum(
            overlap[sl].astype(np.uint16) + inside.astype(np.uint16),
            255,
        ).astype(np.uint8)
        stats_images.append({
            "name": img["name"],
            "projected_px": int(inside_projected.sum()),
            "sampled_px": n_sampled,
            "occluded_px": int((inside_projected & ~inside).sum()),
            "gain": round(gain, 3),
        })
        if idx % 20 == 0 or idx == len(images):
            print(f"[ortho] warped {idx}/{len(images)} images")

    # -- 5. Compose + export ------------------------------------------------------
    seam_stats: dict = {}
    if wta:
        valid = best_w > 0
        both_pre = valid & (second_w > 0)
        if consensus and both_pre.any():
            # Parallax risk (Zhang 2018): relief above the broadly-smoothed surface
            # predicts relief displacement; combined below with the measured
            # misregistration to gate WHERE reselection is allowed to act harder.
            relief = None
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
                gy, gx = np.mgrid[0:H, 0:W]
                rpx = (xmin + (gx + 0.5) * res - gt[0]) / gt[1]
                rpy = (ymax - (gy + 0.5) * res - gt[3]) / gt[5]
                relief = bilinear(relief_dsm, rpx.astype(np.float32), rpy.astype(np.float32))
                del gy, gx, rpx, rpy
            # Consensus reselection: where the nadir-winner's content disagrees
            # with the multi-view mean but the runner-up agrees, EXCHANGE them —
            # in spatially coherent regions only (box-blurred decision field, no
            # per-pixel speckle). Seams migrate into well-aligned content; output
            # colour still comes from a single view, so sharpness is untouched.
            with np.errstate(divide="ignore", invalid="ignore"):
                mean_ref = cons_rgb / np.maximum(cons_w, 1e-6)[..., None]
            d_best = np.abs(best_rgb - mean_ref).mean(axis=2)
            d_sec = np.abs(second_rgb - mean_ref).mean(axis=2)
            if relief is not None:
                # Risky = tall local relief OR strong measured view disagreement.
                risk = (relief > 2.0) | (np.abs(best_rgb - second_rgb).mean(axis=2) > 30.0)
                elig_ratio = np.where(risk, 0.20, 0.35).astype(np.float32)
                swap_thresh = np.where(risk, 3.0, 6.0).astype(np.float32)
            else:
                elig_ratio, swap_thresh = 0.35, 6.0
            eligible = both_pre & (second_w > elig_ratio * best_w)
            S = np.where(eligible, d_best - d_sec, 0.0).astype(np.float32)
            k = 4  # ~1 m coherence radius at 0.12 m cells
            csum = np.cumsum(np.cumsum(np.pad(S, ((k + 1, k), (k + 1, k))), axis=0), axis=1)
            n = 2 * k + 1
            S_blur = (csum[n:, n:] - csum[:-n, n:] - csum[n:, :-n] + csum[:-n, :-n]) / (n * n)
            swap = eligible & (S_blur > swap_thresh)
            if swap.any():
                for arr_a, arr_b in ((best_rgb, second_rgb),):
                    tmp = arr_a[swap].copy()
                    arr_a[swap] = arr_b[swap]
                    arr_b[swap] = tmp
                tw = best_w[swap].copy(); best_w[swap] = second_w[swap]; second_w[swap] = tw
                ti = best_id[swap].copy(); best_id[swap] = second_id[swap]; second_id[swap] = ti
            seam_stats["consensus_swapped_fraction"] = round(float(swap.mean()), 4)
        rgb8 = np.clip(best_rgb, 0, 255).astype(np.uint8)
        rgb8[~valid] = 0
        # Misregistration diagnostic: where a runner-up view exists, the colour
        # difference best-vs-second measures the ghosting that AVERAGING would
        # have produced (a proxy for local parallax displacement).
        both = valid & (second_w > 0)
        if both.any():
            diff = np.abs(best_rgb - second_rgb).mean(axis=2)
            vals = diff[both]
            seam_stats.update({
                "overlap_color_diff_mean": round(float(vals.mean()), 2),
                "overlap_color_diff_median": round(float(np.median(vals)), 2),
                "overlap_color_diff_p90": round(float(np.percentile(vals, 90)), 2),
            })
        # Seam visibility: colour step across winner boundaries vs the interior
        # texture gradient. ~1.0 = seams as invisible as normal texture.
        gray_f = rgb8.astype(np.float32).mean(axis=2)
        same_r = (best_id[:, :-1] == best_id[:, 1:]) & valid[:, :-1] & valid[:, 1:]
        seam_r = (best_id[:, :-1] != best_id[:, 1:]) & valid[:, :-1] & valid[:, 1:] & (best_id[:, :-1] >= 0) & (best_id[:, 1:] >= 0)
        grad_r = np.abs(gray_f[:, :-1] - gray_f[:, 1:])
        interior_grad = float(grad_r[same_r].mean()) if same_r.any() else 0.0
        boundary_grad = float(grad_r[seam_r].mean()) if seam_r.any() else 0.0
        seam_stats["seam_boundary_gradient"] = round(boundary_grad, 2)
        seam_stats["interior_gradient"] = round(interior_grad, 2)
        seam_stats["seam_visibility_ratio"] = round(boundary_grad / interior_grad, 3) if interior_grad > 0 else None
        # Local displacement vectors: FFT cross-correlate best-vs-runner-up
        # patches at the highest-disagreement seam windows -> the actual local
        # misregistration (px and metres) between overlapping views.
        disp_vectors = []
        if both.any():
            gb_ = best_rgb.mean(axis=2)
            gs_ = second_rgb.mean(axis=2)
            ys, xs = np.nonzero(both & (diff > np.percentile(vals, 85)))
            if len(ys):
                order = np.random.default_rng(7).permutation(len(ys))
                half = 32
                # ~150 windows: p90 of a heavy-tailed displacement distribution is
                # far too noisy at small n to gate on (run-to-run quantile jitter).
                for j in order[:5000]:
                    y, x = int(ys[j]), int(xs[j])
                    if len(disp_vectors) >= 150 or y < half or x < half or y >= H - half or x >= W - half:
                        continue
                    if any(abs(v["y_px"] - y) < 80 and abs(v["x_px"] - x) < 80 for v in disp_vectors):
                        continue
                    a = gb_[y - half:y + half, x - half:x + half]
                    b = gs_[y - half:y + half, x - half:x + half]
                    if a.std() < 3 or b.std() < 3:
                        continue
                    fa = np.fft.fft2(a - a.mean())
                    fb = np.fft.fft2(b - b.mean())
                    cc = np.abs(np.fft.ifft2(fa * np.conj(fb)))
                    py_, px_ = np.unravel_index(int(np.argmax(cc)), cc.shape)
                    dy_ = py_ if py_ <= half else py_ - 2 * half
                    dx_ = px_ if px_ <= half else px_ - 2 * half
                    confidence = float(cc[py_, px_] / max(float(np.mean(cc)), 1e-6))
                    severe = abs(dy_) > 24 or abs(dx_) > 24
                    disp_vectors.append({
                        "x_px": x, "y_px": y,
                        "dx_px": int(dx_), "dy_px": int(dy_),
                        "mag_m": round(float(np.hypot(dx_, dy_)) * res, 2),
                        "winner": int(best_id[y, x]),
                        "confidence": round(confidence, 2),
                        "severe": severe,
                    })
        if disp_vectors:
            reliable = [v for v in disp_vectors if float(v.get("confidence", 0)) >= 5.0]
            mags = [v["mag_m"] for v in reliable]
            if mags:
                seam_stats["local_displacement_median_m"] = round(float(np.median(mags)), 2)
                seam_stats["local_displacement_p90_m"] = round(float(np.percentile(mags, 90)), 2)
            seam_stats["local_displacement_samples"] = len(mags)
            seam_stats["local_displacement_candidate_samples"] = len(disp_vectors)
            seam_stats["local_displacement_severe_samples"] = sum(bool(v.get("severe")) for v in reliable)
            seam_stats["local_displacement_low_confidence_samples"] = sum(float(v.get("confidence", 0)) < 5 for v in disp_vectors)
            seam_stats["displacement_vectors"] = disp_vectors[:60]
    else:
        valid = sum_w > 0
        rgb8 = np.zeros((H, W, 3), dtype=np.uint8)
        if valid.any():
            blended = sum_rgb[valid] / sum_w[valid][:, None]
            rgb8[valid] = np.clip(blended, 0, 255).astype(np.uint8)
    alpha = np.where(valid, 255, 0).astype(np.uint8)

    out = drv.Create(str(candidate_ortho), W, H, 4, gdal.GDT_Byte,
                     options=["COMPRESS=LZW", "TILED=YES", "ALPHA=YES"])
    out.SetGeoTransform(ortho_gt)
    if projection:
        out.SetProjection(projection)
    for ch in range(3):
        out.GetRasterBand(ch + 1).WriteArray(rgb8[:, :, ch])
    ab = out.GetRasterBand(4)
    ab.WriteArray(alpha)
    ab.SetColorInterpretation(gdal.GCI_AlphaBand)
    out.FlushCache()
    out = None

    # -- 6. Debug artifacts ------------------------------------------------------
    cov_in_union = float((valid & union_mask).sum() / max(1, union_mask.sum()))
    frag = largest_fragment_fraction(valid)
    imgs_ok = sum(1 for s in stats_images if s.get("sampled_px", 0) > 0)
    gray = rgb8.astype(np.float32).mean(axis=2)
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
            entry["lapvar"] = round(laplacian_variance(gray[slc], v_ok), 1)
            b2 = v_ok & (second_w[slc] > 0)
            entry["seam_diff"] = round(float(np.abs(best_rgb[slc] - second_rgb[slc]).mean(axis=2)[b2].mean()), 2) if b2.any() else None
            crop_checks.append(entry)
    stats = {
        "schema": "dronesuit.ortho-stats/v2",
        "schema_version": 2,
        "dataset_fingerprint": dataset_fingerprint,
        "crop_checks": crop_checks,
        "canvas_px": [W, H],
        "resolution_m": res,
        "extent_m": [round(xmax - xmin, 1), round(ymax - ymin, 1)],
        "extent": [xmin, ymin, xmax, ymax],
        "geo_transform": list(ortho_gt),
        "blend_mode": args.blend,
        "source_image_px": [next(iter(cams.values()))["w"], next(iter(cams.values()))["h"]],
        "images_total": expected_count,
        "images_registered": registered_from_source,
        "registration_ratio": round(registration_ratio, 4),
        "unregistered_images": sorted(set(source_names) - registered_names),
        "images_contributing": imgs_ok,
        "coverage_within_footprint_union": round(cov_in_union, 4),
        "coverage_of_canvas": round(float(valid.mean()), 4),
        "largest_fragment_fraction": round(frag, 4),
        "dsm_raw_fill_fraction": round(dsm_fill_frac, 4),
        "dsm_bounded_support_fraction": round(float(bounded_support.mean()), 4),
        "dsm_fill_distance_m": args.dsm_fill_distance_m,
        "memory_preflight": memory_preflight,
        "occlusion_rejected_px": sum(int(item.get("occluded_px", 0)) for item in stats_images),
        "mean_overlap_where_valid": round(float(overlap[valid].mean()) if valid.any() else 0.0, 2),
        "sharpness_laplacian_var": round(laplacian_variance(gray, valid), 1),
        "color_mean_rgb": [round(float(rgb8[..., ch][valid].mean()), 2) for ch in range(3)] if valid.any() else None,
        "color_std_rgb": [round(float(rgb8[..., ch][valid].std()), 2) for ch in range(3)] if valid.any() else None,
        **seam_stats,
        "per_image": stats_images,
    }
    metric_evidence = {
        "coverage_within_footprint_union": {"status": "measured", "method": "projected source-camera footprint union"},
        "coverage_of_canvas": {"status": "measured", "method": "orthomosaic alpha"},
        "largest_fragment_fraction": {"status": "measured", "method": "4-connected orthomosaic alpha"},
        "images_contributing": {"status": "measured", "method": "source-camera projection contributions"},
        "sharpness_laplacian_var": {"status": "measured", "method": "valid-pixel full-resolution Laplacian variance"},
        "color_mean_rgb": {"status": "measured", "method": "valid orthomosaic pixels"},
        "color_std_rgb": {"status": "measured", "method": "valid orthomosaic pixels"},
    }
    optional_methods = {
        "seam_visibility_ratio": "winner-boundary gradient versus interior texture",
        "local_displacement_p90_m": "phase correlation of reliable winner/runner-up overlap windows",
        "overlap_color_diff_mean": "winner/runner-up overlap color difference",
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
        _write_json_atomic(debug_dir / "footprints.geojson", {
            "type": "FeatureCollection",
            "note": "local reconstruction frame; product publication records and applies the camera/GPS UTM control fit",
            "features": [{
                "type": "Feature", "properties": {"image": f["name"]},
                "geometry": {"type": "Polygon", "coordinates": [f["quad"] + [f["quad"][0]]]},
            } for f in footprints],
        })
        cov_ds = drv.Create(str(debug_dir / "overlap_count.tif"), W, H, 1, gdal.GDT_Byte, options=["COMPRESS=LZW"])
        cov_ds.SetGeoTransform(ortho_gt)
        cov_ds.GetRasterBand(1).WriteArray(overlap)
        cov_ds.FlushCache(); cov_ds = None
        if wta:
            # Full-resolution winner map (georeferenced) so any defect in the
            # mosaic can be mapped back to its contributing source image.
            wid_ds = drv.Create(str(debug_dir / "winner_id.tif"), W, H, 1, gdal.GDT_Int16, options=["COMPRESS=LZW"])
            wid_ds.SetGeoTransform(ortho_gt)
            wid_ds.GetRasterBand(1).WriteArray(best_id)
            wid_ds.FlushCache(); wid_ds = None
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
            both_mask = (best_w > 0) & (second_w > 0)
            diff_full = np.zeros((H, W), dtype=np.float32)
            diff_full[both_mask] = np.abs(best_rgb - second_rgb).mean(axis=2)[both_mask]
            dprev = np.clip(diff_full[::ds_prev2, ::ds_prev2] * 3, 0, 255).astype(np.uint8)
            mem_d = gdal.GetDriverByName("MEM").Create("", dprev.shape[1], dprev.shape[0], 1, gdal.GDT_Byte)
            mem_d.GetRasterBand(1).WriteArray(dprev)
            gdal.GetDriverByName("PNG").CreateCopy(str(debug_dir / "overlap_misregistration.png"), mem_d)
        # Preview: valid pixels over neutral grey (white is NEVER data fill).
        ds_prev = max(1, int(np.ceil(max(H, W) / 1600)))
        prev = np.full((len(range(0, H, ds_prev)), len(range(0, W, ds_prev)), 3), 72, dtype=np.uint8)
        vprev = valid[::ds_prev, ::ds_prev]
        prev[vprev] = rgb8[::ds_prev, ::ds_prev][vprev]
        mem = gdal.GetDriverByName("MEM").Create("", prev.shape[1], prev.shape[0], 3, gdal.GDT_Byte)
        for ch in range(3):
            mem.GetRasterBand(ch + 1).WriteArray(prev[:, :, ch])
        gdal.GetDriverByName("PNG").CreateCopy(str(debug_dir / "ortho_preview.png"), mem)
        _write_json_atomic(debug_dir / "stats.json", stats)
    print("[ortho] stats: " + json.dumps({k: v for k, v in stats.items() if k != "per_image"}))

    # -- 7. Validation gates ------------------------------------------------------
    failures: list[dict] = []

    def fail(code: str, message: str, *, overrideable: bool = True) -> None:
        failures.append({
            "code": code,
            "message": message,
            "overrideable": overrideable,
            "overridden": bool(overrideable and _override_enabled(overrides, code)),
        })

    if cov_in_union < args.min_coverage:
        fail("coverage", f"coverage within footprint union {cov_in_union:.1%} < required {args.min_coverage:.0%}")
    if frag < args.min_fragment:
        fail("fragmentation", f"largest connected fragment {frag:.1%} of valid pixels < required {args.min_fragment:.0%}")
    if registration_ratio < args.min_registration:
        fail("partial_registration", f"only {registered_from_source}/{expected_count} source photos registered ({registration_ratio:.1%})")
    if imgs_ok < max(2, int(0.9 * expected_count)):
        fail("image_contribution", f"only {imgs_ok}/{expected_count} source images contributed pixels")
    if dsm_fill_frac < args.min_dsm_support:
        fail("dsm_support", f"measured DSM support {dsm_fill_frac:.1%} < required {args.min_dsm_support:.0%}")
    if W <= 0 or H <= 0 or abs(W - (xmax - xmin) / res) > 2 or abs(H - (ymax - ymin) / res) > 2:
        fail("canvas_invalid", "canvas dimensions inconsistent with extent/resolution", overrideable=False)
    severe_samples = int(stats.get("local_displacement_severe_samples") or 0)
    displacement_samples = int(stats.get("local_displacement_samples") or 0)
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
    seam_ratio = stats.get("seam_visibility_ratio")
    if isinstance(seam_ratio, (int, float)) and seam_ratio > 2.5:
        fail("seam_visibility", f"seam boundary contrast is {seam_ratio:.2f}x interior texture")
    overlap_difference = stats.get("overlap_color_diff_mean")
    if isinstance(overlap_difference, (int, float)) and overlap_difference > 60.0:
        fail("overlap_radiometry", f"mean overlap color difference is {overlap_difference:.1f}/255")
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
        print("[ortho] VALIDATION FAILED: " + "; ".join(failure["message"] for failure in structural_failures))
        _quarantine_candidate_dir(candidate_dir, requested_ortho.parent, "qa_rejected")
        return 2
    requested_ortho.parent.mkdir(parents=True, exist_ok=True)
    requested_dsm.parent.mkdir(parents=True, exist_ok=True)
    os.replace(candidate_ortho, requested_ortho)
    os.replace(candidate_dsm, requested_dsm)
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
            f"[ortho] OK: supported true-ortho, {cov_in_union:.1%} coverage in footprint union, "
            f"largest fragment {frag:.1%}, raw DSM support {dsm_fill_frac:.1%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
