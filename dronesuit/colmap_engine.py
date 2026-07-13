"""GPU-accelerated map-build engine using COLMAP (+ PDAL/GDAL).

The bundled MicMac engine is CPU-only (its binary is not CUDA-compiled) and its
orientation is weak on repetitive-vegetation surveys. When a CUDA GPU and a
CUDA-enabled COLMAP are present, this engine reconstructs the survey on the GPU —
feature extraction, matching and dense stereo all run on the GPU — and produces a
georeferenced orthophoto from the colored dense point cloud.

Pipeline: feature_extractor(GPU) -> exhaustive/spatial_matcher(GPU) -> mapper ->
model_aligner (GPS georeference) -> image_undistorter -> patch_match_stereo(GPU)
-> stereo_fusion -> PDAL/GDAL rasterization to Orthomosaic.tif + DSM.

COLMAP lives in the local .dronesuit_tools/env_colmap conda env and is invoked
through `micromamba run` so its libraries resolve; nothing here needs root.
"""

from __future__ import annotations

import json
import math
import os
import queue
import shutil
import signal
import struct
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any, Iterator, Mapping

from .paths import MANAGED_TOOLS_ROOT, OP_LOG_DIR
from .process_guard import guarded_popen, guarded_run, terminate_guarded_process

TOOLS_ROOT = MANAGED_TOOLS_ROOT
COLMAP_ENV = TOOLS_ROOT / "env_colmap"
MICROMAMBA = TOOLS_ROOT / "micromamba"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
RESTART_SUPPORT = {
    "supported": False,
    "mode": "retry_new_run",
    "reason": "COLMAP stage checkpoints are not yet content-addressed; retry creates a new run and preserves prior evidence.",
}
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_EVENTS: dict[str, threading.Event] = {}


class EngineCancelled(RuntimeError):
    pass


def colmap_available() -> bool:
    return (COLMAP_ENV / "bin" / "colmap").exists() and MICROMAMBA.exists()


def restart_support() -> dict[str, object]:
    return dict(RESTART_SUPPORT)


BASELINE_DIR = OP_LOG_DIR / "ortho_baseline"


def baseline_path_for(photos_dir: str | Path, *, dataset_digest: str | None = None) -> Path:
    """Content-bound baseline path; moving a dataset does not change its identity."""
    root = Path(photos_dir).expanduser().resolve(strict=False)
    if not root.is_dir():
        raise FileNotFoundError(root)
    if dataset_digest is None:
        from .product_contract import fingerprint_dataset

        dataset_digest = str(fingerprint_dataset(root, recursive=False)["digest"])
    key = dataset_digest[:24]
    return BASELINE_DIR / f"{key}.json"


def resolve_baseline(photos_dir: str | Path, *, dataset_digest: str | None = None) -> Path | None:
    """Env override first (explicit), else the photoset's own locked baseline."""
    env_path = os.environ.get("DRONESUIT_ORTHO_BASELINE")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    per_set = baseline_path_for(photos_dir, dataset_digest=dataset_digest)
    return per_set if per_set.is_file() else None


def _image_gps(path: Path) -> tuple[float, float] | None:
    try:
        import exifread

        with path.open("rb") as fh:
            tags = exifread.process_file(fh, details=False, strict=False)
        lat, lon = tags.get("GPS GPSLatitude"), tags.get("GPS GPSLongitude")
        lat_ref, lon_ref = tags.get("GPS GPSLatitudeRef"), tags.get("GPS GPSLongitudeRef")
        if not (lat and lon and lat_ref and lon_ref):
            return None

        def _deg(value: Any) -> float:
            d, m, s = (float(x.num) / float(x.den) for x in value.values)
            return d + m / 60.0 + s / 3600.0

        la, lo = _deg(lat), _deg(lon)
        if str(lat_ref.values[0]).upper() == "S":
            la = -la
        if str(lon_ref.values[0]).upper() == "W":
            lo = -lo
        return la, lo
    except Exception:
        return None


def _first_image_gps(images_dir: Path) -> tuple[float, float] | None:
    """(lat, lon) of the first geotagged image, COLMAP's ENU origin."""
    for path in sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS):
        gps = _image_gps(path)
        if gps is not None:
            return gps
    return None


def _source_manifest(images: list[Path], photos_dir: Path) -> dict[str, Any]:
    entries = []
    for image in images:
        stat = image.stat()
        entries.append({
            "name": image.name,
            "relative_path": image.relative_to(photos_dir).as_posix(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    try:
        from .product_contract import fingerprint_dataset

        dataset = fingerprint_dataset(images, root=photos_dir)
        fingerprint = dataset["digest"]
    except (ImportError, AttributeError, TypeError):
        import hashlib

        digest = hashlib.sha256()
        for entry in entries:
            digest.update(json.dumps(entry, sort_keys=True).encode("utf-8"))
        fingerprint = digest.hexdigest()
        dataset = {
            "schema": "dronesuit.dataset-fingerprint/v1",
            "algorithm": "sha256",
            "digest": fingerprint,
            "file_count": len(entries),
            "total_bytes": sum(entry["size"] for entry in entries),
            "files": entries,
        }
    return {"schema_version": 1, "dataset_fingerprint": fingerprint, "dataset": dataset, "images": entries}


def _model_image_names(model: Path) -> list[str]:
    text_path = model / "images.txt"
    if text_path.is_file():
        lines = [line.strip() for line in text_path.read_text(errors="ignore").splitlines()
                 if line.strip() and not line.startswith("#")]
        return [lines[idx].split()[-1] for idx in range(0, len(lines), 2) if len(lines[idx].split()) >= 10]
    binary = model / "images.bin"
    if not binary.is_file():
        return []
    names: list[str] = []
    try:
        with binary.open("rb") as fh:
            count_raw = fh.read(8)
            if len(count_raw) != 8:
                return []
            count = struct.unpack("<Q", count_raw)[0]
            if count > 10_000_000:
                return []
            for _ in range(count):
                header = fh.read(64)  # image_id + qvec + tvec + camera_id
                if len(header) != 64:
                    return []
                name_raw = bytearray()
                while True:
                    char = fh.read(1)
                    if not char:
                        return []
                    if char == b"\0":
                        break
                    name_raw.extend(char)
                    if len(name_raw) > 16_384:
                        return []
                names.append(name_raw.decode("utf-8", errors="replace"))
                points_raw = fh.read(8)
                if len(points_raw) != 8:
                    return []
                points = struct.unpack("<Q", points_raw)[0]
                fh.seek(points * 24, os.SEEK_CUR)
    except (OSError, struct.error):
        return []
    return names


def _model_image_count(model: Path) -> int:
    names = _model_image_names(model)
    if names:
        return len(names)
    binary = model / "images.bin"
    try:
        with binary.open("rb") as fh:
            return int(struct.unpack("<Q", fh.read(8))[0])
    except (OSError, struct.error):
        return 0


def _gps_extent_ratio(images_dir: Path, source_names: list[str], registered_names: set[str]) -> float | None:
    source: list[tuple[float, float]] = []
    registered: list[tuple[float, float]] = []
    for name in source_names:
        gps = _image_gps(images_dir / name)
        if gps is None:
            continue
        source.append(gps)
        if name in registered_names:
            registered.append(gps)
    if len(source) < 4 or len(registered) < 2:
        return None

    def area(points: list[tuple[float, float]]) -> float:
        lat0 = sum(p[0] for p in points) / len(points)
        xs = [p[1] * 111_320.0 * max(0.01, abs(math.cos(math.radians(lat0)))) for p in points]
        ys = [p[0] * 110_540.0 for p in points]
        return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))

    source_area = area(source)
    return min(1.0, area(registered) / source_area) if source_area > 1.0 else None


def _assign_exact_utm_crs(
    raster: Path,
    origin_lat: float,
    origin_lon: float,
    *,
    gdal_bin: str,
    env: Mapping[str, str],
) -> bool:
    """Compose local ENU axes with the UTM projection, including convergence/scale."""
    from .geo_output import utm_epsg

    if not raster.is_file():
        return False
    command_env = dict(env)
    env_root = Path(gdal_bin).parent
    command_env.setdefault("GDAL_DATA", str(env_root / "share" / "gdal"))
    command_env.setdefault("PROJ_LIB", str(env_root / "share" / "proj"))
    command_env.setdefault("PROJ_DATA", str(env_root / "share" / "proj"))
    epsg = utm_epsg(origin_lat, origin_lon)
    phi = math.radians(origin_lat)
    semi_major = 6_378_137.0
    eccentricity_sq = 6.69437999014e-3
    denom = math.sqrt(1.0 - eccentricity_sq * math.sin(phi) ** 2)
    prime_vertical = semi_major / denom
    meridional = semi_major * (1.0 - eccentricity_sq) / (denom ** 3)
    east_lon = origin_lon + math.degrees(1.0 / max(prime_vertical * abs(math.cos(phi)), 1.0))
    north_lat = origin_lat + math.degrees(1.0 / meridional)
    try:
        transformed = guarded_run(
            [f"{gdal_bin}/gdaltransform", "-s_srs", "EPSG:4326", "-t_srs", f"EPSG:{epsg}"],
            input=(
                f"{origin_lon:.12f} {origin_lat:.12f}\n"
                f"{east_lon:.12f} {origin_lat:.12f}\n"
                f"{origin_lon:.12f} {north_lat:.12f}\n"
            ),
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=30,
        )
        points = [tuple(float(value) for value in line.split()[:2]) for line in transformed.stdout.splitlines() if line.strip()]
        if len(points) != 3:
            return False
        (e0, n0), (east_e, east_n), (north_e, north_n) = points
        axis = (east_e - e0, east_n - n0, north_e - e0, north_n - n0)
        if not all(math.isfinite(value) for value in axis):
            return False
        info = guarded_run(
            [f"{gdal_bin}/gdalinfo", "-json", str(raster)],
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=30,
        )
        metadata = json.loads(info.stdout)
        gt = [float(value) for value in metadata["geoTransform"]]
        width, height = (int(value) for value in metadata["size"])

        def project(local_x: float, local_y: float) -> tuple[float, float]:
            return (
                e0 + axis[0] * local_x + axis[2] * local_y,
                n0 + axis[1] * local_x + axis[3] * local_y,
            )

        ul = project(gt[0], gt[3])
        ur = project(gt[0] + width * gt[1], gt[3] + width * gt[4])
        ll = project(gt[0] + height * gt[2], gt[3] + height * gt[5])
        guarded_run(
            [
                f"{gdal_bin}/gdal_edit.py", "-a_srs", f"EPSG:{epsg}", "-a_ulurll",
                str(ul[0]), str(ul[1]), str(ur[0]), str(ur[1]), str(ll[0]), str(ll[1]), str(raster),
            ],
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=30,
        )
        return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError, subprocess.SubprocessError):
        return False


def estimate_enu_origin(
    controls: list[tuple[float, float, float, float]],
) -> tuple[float, float] | None:
    """Estimate the WGS84 origin of local east/north controls robustly.

    Controls are ``(local_east_m, local_north_m, latitude, longitude)`` from
    MicMac's RAWGNSS_N orientations paired with the source EXIF fixes.
    """
    origins: list[tuple[float, float]] = []
    for east, north, latitude, longitude in controls:
        if not all(math.isfinite(value) for value in (east, north, latitude, longitude)):
            continue
        phi = math.radians(latitude)
        semi_major = 6_378_137.0
        eccentricity_sq = 6.69437999014e-3
        denom = math.sqrt(1.0 - eccentricity_sq * math.sin(phi) ** 2)
        prime_vertical = semi_major / denom
        meridional = semi_major * (1.0 - eccentricity_sq) / (denom ** 3)
        cos_phi = math.cos(phi)
        if abs(cos_phi) < 1e-9:
            continue
        origin_lat = latitude - math.degrees(north / meridional)
        origin_lon = longitude - math.degrees(east / (prime_vertical * cos_phi))
        origins.append((origin_lat, origin_lon))
    if not origins:
        return None
    latitudes = sorted(value[0] for value in origins)
    longitudes = sorted(value[1] for value in origins)
    middle = len(origins) // 2
    if len(origins) % 2:
        return latitudes[middle], longitudes[middle]
    return (
        (latitudes[middle - 1] + latitudes[middle]) / 2.0,
        (longitudes[middle - 1] + longitudes[middle]) / 2.0,
    )


def _solve_linear_system(matrix: list[list[float]], values: list[float]) -> list[float]:
    size = len(values)
    augmented = [list(map(float, matrix[row])) + [float(values[row])] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Georeference controls do not span a stable 2D solution")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * reference
                for value, reference in zip(augmented[row], augmented[column])
            ]
    return [augmented[row][-1] for row in range(size)]


def _fit_similarity(
    controls: list[tuple[float, float, float, float]],
) -> tuple[tuple[float, float, float, float], list[float]]:
    """Fit E=a*x-b*y+tx, N=b*x+a*y+ty and return residuals."""

    if len(controls) < 3:
        raise ValueError("At least three camera/GPS controls are required")
    normal = [[0.0] * 4 for _ in range(4)]
    rhs = [0.0] * 4
    for x, y, east, north in controls:
        for row, target in (([x, -y, 1.0, 0.0], east), ([y, x, 0.0, 1.0], north)):
            for i in range(4):
                rhs[i] += row[i] * target
                for j in range(4):
                    normal[i][j] += row[i] * row[j]
    a, b, tx, ty = _solve_linear_system(normal, rhs)
    residuals = [
        math.hypot((a * x - b * y + tx) - east, (b * x + a * y + ty) - north)
        for x, y, east, north in controls
    ]
    return (a, b, tx, ty), residuals


def _stamp_utm_affine(
    raster: Path,
    *,
    epsg: int,
    transform: tuple[float, float, float, float],
    gdal_bin: str,
    env: Mapping[str, str],
) -> None:
    a, b, tx, ty = transform
    info = guarded_run(
        [f"{gdal_bin}/gdalinfo", "-json", str(raster)],
        capture_output=True,
        text=True,
        env=dict(env),
        check=True,
        timeout=60,
    )
    metadata = json.loads(info.stdout)
    gt = [float(value) for value in metadata["geoTransform"]]
    width, height = (int(value) for value in metadata["size"])

    def pixel_to_map(pixel: float, line: float) -> tuple[float, float]:
        local_x = gt[0] + pixel * gt[1] + line * gt[2]
        local_y = gt[3] + pixel * gt[4] + line * gt[5]
        return a * local_x - b * local_y + tx, b * local_x + a * local_y + ty

    ul = pixel_to_map(0, 0)
    ur = pixel_to_map(width, 0)
    ll = pixel_to_map(0, height)
    guarded_run(
        [
            f"{gdal_bin}/gdal_edit.py", "-a_srs", f"EPSG:{epsg}", "-a_ulurll",
            str(ul[0]), str(ul[1]), str(ur[0]), str(ur[1]), str(ll[0]), str(ll[1]), str(raster),
        ],
        capture_output=True,
        text=True,
        env=dict(env),
        check=True,
        timeout=60,
    )


def assign_utm_from_controls(
    rasters: list[Path] | tuple[Path, ...],
    controls: list[tuple[float, float, float, float]],
    *,
    gdal_bin: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Fit and stamp a control-verified UTM affine onto local metric rasters.

    Controls are ``(local_x, local_y, latitude, longitude)``.  A robust conformal
    fit captures translation, grid convergence, and reconstruction scale without
    assuming COLMAP or MicMac chose a particular ENU origin.
    """

    from .geo_output import utm_epsg

    usable = [tuple(map(float, item)) for item in controls if len(item) == 4 and all(math.isfinite(v) for v in item)]
    if len(usable) < 3:
        return {"ok": False, "status": "insufficient_controls", "control_count": len(usable)}
    latitudes = sorted(item[2] for item in usable)
    longitudes = sorted(item[3] for item in usable)
    latitude = latitudes[len(latitudes) // 2]
    longitude = longitudes[len(longitudes) // 2]
    epsg = utm_epsg(latitude, longitude)
    command_env = dict(env)
    env_root = Path(gdal_bin).parent
    command_env.setdefault("GDAL_DATA", str(env_root / "share" / "gdal"))
    command_env.setdefault("PROJ_LIB", str(env_root / "share" / "proj"))
    command_env.setdefault("PROJ_DATA", str(env_root / "share" / "proj"))
    try:
        projected = guarded_run(
            [f"{gdal_bin}/gdaltransform", "-s_srs", "EPSG:4326", "-t_srs", f"EPSG:{epsg}"],
            input="".join(f"{lon:.12f} {lat:.12f}\n" for _x, _y, lat, lon in usable),
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=60,
        )
        targets = [tuple(float(value) for value in line.split()[:2]) for line in projected.stdout.splitlines() if line.strip()]
        if len(targets) != len(usable):
            raise ValueError("GDAL returned an incomplete control transformation")
        fit_controls = [
            (source[0], source[1], target[0], target[1])
            for source, target in zip(usable, targets)
        ]
        transform, residuals = _fit_similarity(fit_controls)
        ordered = sorted(residuals)
        median = ordered[len(ordered) // 2]
        threshold = max(5.0, 3.0 * median)
        inliers = [item for item, residual in zip(fit_controls, residuals) if residual <= threshold]
        if len(inliers) >= 3 and len(inliers) < len(fit_controls):
            transform, residuals = _fit_similarity(inliers)
        else:
            inliers = fit_controls
        a, b, tx, ty = transform
        all_residuals = [
            math.hypot((a * x - b * y + tx) - east, (b * x + a * y + ty) - north)
            for x, y, east, north in fit_controls
        ]
        for raster in rasters:
            if not raster.is_file():
                raise FileNotFoundError(raster)
            _stamp_utm_affine(raster, epsg=epsg, transform=transform, gdal_bin=gdal_bin, env=command_env)
        rmse = math.sqrt(sum(value * value for value in residuals) / len(residuals))
        return {
            "ok": True,
            "status": "utm",
            "epsg": epsg,
            "control_count": len(usable),
            "inlier_count": len(inliers),
            "rmse_m": round(rmse, 3),
            "max_inlier_residual_m": round(max(residuals), 3),
            "max_residual_m": round(max(all_residuals), 3),
            "outlier_count": len(fit_controls) - len(inliers),
            "scale": math.hypot(a, b),
            "rotation_deg": math.degrees(math.atan2(b, a)),
            "method": "robust 2D similarity fit from reconstructed camera centres to EXIF GPS",
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        return {"ok": False, "status": "fit_failed", "control_count": len(usable), "reason": str(exc)}


def _model_gps_controls(model_txt: Path, images_dir: Path) -> list[tuple[float, float, float, float]]:
    try:
        lines = (model_txt / "images.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    controls: list[tuple[float, float, float, float]] = []
    expecting_pose = True
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if not expecting_pose:
            expecting_pose = True
            continue
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 10:
            continue
        expecting_pose = False
        try:
            qw, qx, qy, qz = map(float, parts[1:5])
            tx, ty, tz = map(float, parts[5:8])
            rotation = (
                (1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw),
                (2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw),
                (2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy),
            )
            centre = tuple(-sum(rotation[row][column] * (tx, ty, tz)[row] for row in range(3)) for column in range(3))
        except (TypeError, ValueError):
            continue
        gps = _image_gps(images_dir / parts[9])
        if gps is not None:
            controls.append((centre[0], centre[1], gps[0], gps[1]))
    return controls


def _env_run(*args: str) -> list[str]:
    """Wrap a command to run inside the COLMAP conda env."""
    return [str(MICROMAMBA), "run", "-p", str(COLMAP_ENV), *args]


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["MAMBA_ROOT_PREFIX"] = str(TOOLS_ROOT / "mamba_root")
    return env


def _terminate_process_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if terminate_guarded_process(proc, timeout=8):
        return
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            if os.name != "nt":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            pass


def cancel_active_run(output_root: str | Path | None = None) -> bool:
    """Request cancellation of one run, or all active COLMAP runs."""
    key = str(Path(output_root).expanduser().resolve(strict=False)) if output_root else None
    with _ACTIVE_LOCK:
        events = [event for path, event in _ACTIVE_EVENTS.items() if key is None or path == key]
    for event in events:
        event.set()
    return bool(events)


def _stream(
    cmd: list[str],
    stage: str,
    run_dir: Path,
    *,
    stop_event: threading.Event | None = None,
) -> Iterator[dict]:
    """Run a colmap/pdal command, streaming stdout lines as log updates."""
    yield {"status": stage, "running": True, "run_dir": str(run_dir), "log": "$ " + " ".join(cmd[-6:])}
    popen_kwargs: dict[str, Any] = {} if os.name != "nt" else {
        "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    }
    proc = guarded_popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=_base_env(),
        **popen_kwargs,
    )
    assert proc.stdout is not None
    output: queue.Queue[str | None] = queue.Queue(maxsize=2000)

    def drain() -> None:
        try:
            for raw in iter(proc.stdout.readline, ""):
                output.put(raw.rstrip())
        finally:
            output.put(None)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    saw_eof = False
    while not saw_eof or proc.poll() is None:
        if stop_event is not None and stop_event.is_set():
            _terminate_process_group(proc)
            raise EngineCancelled(f"{stage} cancelled by operator")
        try:
            line = output.get(timeout=0.25)
        except queue.Empty:
            continue
        if line is None:
            saw_eof = True
        elif line:
            yield {"status": stage, "running": True, "run_dir": str(run_dir), "log": line}
    proc.wait()
    reader.join(timeout=2)
    if proc.returncode != 0:
        raise RuntimeError(f"{stage} failed (exit {proc.returncode})")


def _override_enabled(overrides: Mapping[str, object] | None, code: str) -> bool:
    value = (overrides or {}).get(code)
    if value is None:
        value = (overrides or {}).get("*")
    return value is True or (isinstance(value, str) and value.lower() in {"1", "true", "yes"})


def _quarantine_staging(run_dir: Path, reason: str) -> Path | None:
    staging = run_dir / ".staging"
    if not staging.is_dir():
        return None
    try:
        from .product_contract import quarantine_artifacts

        return quarantine_artifacts(staging, run_dir / "quarantine", reason=reason)
    except Exception:
        destination = run_dir / "quarantine" / f"{reason}-{uuid.uuid4().hex[:8]}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(destination))
        return destination


def _qa_failures_from_run(run_dir: Path) -> list[dict[str, Any]]:
    for path in (run_dir / "ortho_debug" / "stats.json", run_dir / "QA" / "registration.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        failures = data.get("validation_failures")
        if isinstance(failures, list):
            return [dict(item) for item in failures if isinstance(item, dict)]
    return []


def _validate_and_publish(
    ortho: Path,
    dsm: Path,
    run_dir: Path,
    *,
    engine: str,
    dataset: Mapping[str, Any],
    require_utm: bool,
    qa_overrides: Mapping[str, object] | None,
    qa: Mapping[str, Any],
    baseline: Path | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    from .product_contract import (
        build_product_contract,
        commit_product_directory,
        gate_against_baseline,
        override_qa_failures,
        quarantine_artifacts,
        write_product_contract,
    )

    stats_path = run_dir / "ortho_debug" / "stats.json"
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        stats = {}
    registration = dict(qa.get("registration") or {})
    qa_failures: list[dict[str, Any]] = [
        dict(failure) for failure in (stats.get("validation_failures") or []) if isinstance(failure, dict)
    ]
    failure_codes = {str(failure.get("code")) for failure in qa_failures}
    ratio = registration.get("registration_ratio")
    minimum = registration.get("min_registration_ratio")
    if (isinstance(ratio, (int, float)) and isinstance(minimum, (int, float))
            and ratio < minimum and "partial_registration" not in failure_codes):
        qa_failures.append({
            "code": "partial_registration",
            "message": f"Only {ratio:.1%} of source photos registered",
            "overrideable": True,
            "context": registration,
        })
    extent = registration.get("aoi_extent_ratio")
    min_extent = registration.get("min_aoi_extent_ratio")
    if (isinstance(extent, (int, float)) and isinstance(min_extent, (int, float))
            and extent < min_extent and "aoi_coverage" not in failure_codes):
        qa_failures.append({
            "code": "aoi_coverage",
            "message": f"Registered photos span only {extent:.1%} of the source GPS extent",
            "overrideable": True,
            "context": registration,
        })
    georeference = registration.get("georeference")
    if isinstance(georeference, Mapping) and georeference.get("ok"):
        rmse = georeference.get("rmse_m")
        if isinstance(rmse, (int, float)) and rmse > 8.0:
            qa_failures.append({
                "code": "georeference_residual",
                "message": f"Camera/GPS control fit RMSE is {rmse:.2f} m",
                "overrideable": True,
                "context": dict(georeference),
            })
        scale = georeference.get("scale")
        if isinstance(scale, (int, float)) and not 0.8 <= scale <= 1.2:
            qa_failures.append({
                "code": "georeference_scale",
                "message": f"Camera/GPS control fit changed reconstruction scale to {scale:.3f}",
                "overrideable": True,
                "context": dict(georeference),
            })
    elif isinstance(georeference, Mapping):
        qa_failures.append({
            "code": "georeference_control_fit",
            "message": "The UTM grid could not be verified against camera/GPS controls",
            "overrideable": False,
            "context": dict(georeference),
        })
    overrides = {
        str(code): ({"reason": "Explicit operator override", "actor": "user"} if value is True else value)
        for code, value in (qa_overrides or {}).items()
        if value
    }
    contract = build_product_contract(
        engine=engine,
        dataset=dataset,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=stats,
        qa_hotspots=stats.get("crop_checks") or (),
        qa_failures=qa_failures,
        overrides=overrides,
        run_id=run_dir.name,
        require_utm=require_utm,
        require_dsm_nodata=True,
        stop_event=stop_event,
    )
    if contract["state"] == "accepted":
        contract = gate_against_baseline(contract, baseline, overrides=overrides)
    if _override_enabled(qa_overrides, "*"):
        contract = override_qa_failures(
            contract,
            "*",
            reason="Explicit operator override of all QA suggestions",
        )

    contract_path = run_dir / "QA" / "product_contract.json"
    contract_path.parent.mkdir(exist_ok=True)
    if contract["state"] == "accepted":
        destination = run_dir / "products"
        if destination.exists():
            raise FileExistsError(f"Refusing to replace an existing published product: {destination}")
        temporary = run_dir / f".products-{uuid.uuid4().hex}"
        temporary.mkdir()
        published_ortho = temporary / "Orthomosaic.tif"
        published_dsm = temporary / "DSM.tif"
        os.replace(ortho, published_ortho)
        os.replace(dsm, published_dsm)
        published_ortho = destination / "Orthomosaic.tif"
        published_dsm = destination / "DSM.tif"
        contract["artifacts"]["ortho"]["path"] = str(published_ortho)
        contract["artifacts"]["dsm"]["path"] = str(published_dsm)
        commit_product_directory(temporary, destination, contract, contract_path, stop_event=stop_event)
        shutil.rmtree(run_dir / ".staging", ignore_errors=True)
        return contract, published_ortho, published_dsm

    write_product_contract(contract, contract_path)
    staging = run_dir / ".staging"
    quarantine = quarantine_artifacts(
        staging,
        run_dir / "quarantine",
        reason=f"product-{contract['state']}",
        contract=contract,
    )
    contract["artifacts"]["ortho"]["path"] = str(quarantine / ortho.name)
    contract["artifacts"]["dsm"]["path"] = str(quarantine / dsm.name)
    write_product_contract(contract, contract_path)
    return contract, None, None


# Dense-stereo tiers: (max_image_size, geom_consistency). Higher = denser/solider
# ortho, slower. The single-GPU-bound dense stage dominates wall-clock.
_DENSE_TIERS = {"fast": (1000, False), "balanced": (1600, True), "high": (2400, True)}


def run_colmap(
    photos_dir: str | Path,
    output_root: str | Path,
    *,
    ortho_resolution_m: float = 0.1,
    dense_quality: str = "balanced",
    stop_event: threading.Event | None = None,
    qa_overrides: Mapping[str, object] | None = None,
    min_registration_ratio: float = 0.8,
    min_aoi_extent_ratio: float = 0.8,
    require_utm: bool = True,
    matching_strategy: str = "auto",
    resume_run_dir: str | Path | None = None,
) -> Iterator[dict]:
    """Full GPU reconstruction to a georeferenced orthophoto. Yields progress updates."""
    if resume_run_dir is not None:
        yield {"status": "failed", "running": False, "ok": False, "restart_support": restart_support(),
               "log": "This COLMAP build cannot safely resume an unverified partial run. Retry starts a new run and preserves the prior evidence."}
        return
    if not colmap_available():
        yield {"status": "failed", "running": False, "ok": False,
               "log": "COLMAP GPU engine is not installed (.dronesuit_tools/env_colmap missing)."}
        return
    photos = Path(photos_dir).expanduser().resolve(strict=False)
    if not photos.is_dir():
        yield {"status": "failed", "running": False, "ok": False, "log": f"Photo folder not found: {photos}"}
        return

    run_dir = Path(output_root).expanduser().resolve(strict=False)
    if run_dir.is_dir() and any(run_dir.iterdir()):
        yield {
            "status": "failed",
            "running": False,
            "ok": False,
            "run_dir": str(run_dir),
            "restart_support": restart_support(),
            "log": "COLMAP output directory is not empty; retry must use a new run directory so stale evidence cannot be reused.",
        }
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    event = stop_event or threading.Event()
    run_key = str(run_dir)
    with _ACTIVE_LOCK:
        _ACTIVE_EVENTS[run_key] = event
    if event.is_set():
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(run_key, None)
        yield {"status": "stopped", "running": False, "ok": False, "run_dir": str(run_dir),
               "restart_support": restart_support(), "log": "COLMAP build cancelled before launch."}
        return
    images_dir = run_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    source_images = sorted(item for item in photos.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTS)
    if len(source_images) < 2:
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(run_key, None)
        yield {"status": "failed", "running": False, "ok": False, "run_dir": str(run_dir),
               "log": "COLMAP needs at least two readable source images."}
        return
    for item in source_images:
        if event.is_set():
            with _ACTIVE_LOCK:
                _ACTIVE_EVENTS.pop(run_key, None)
            yield {"status": "stopped", "running": False, "ok": False, "run_dir": str(run_dir),
                   "restart_support": restart_support(), "log": "COLMAP build cancelled while staging photos."}
            return
        dst = images_dir / item.name
        if not dst.exists() or (dst.is_symlink() and not dst.resolve(strict=False).is_file()):
            dst.unlink(missing_ok=True)
            try:
                dst.symlink_to(item.resolve())
            except OSError:
                shutil.copy2(item, dst)
    source_manifest = _source_manifest(source_images, photos)
    manifest_path = run_dir / "source_manifest.json"
    manifest_tmp = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex}.tmp")
    manifest_tmp.write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
    manifest_tmp.chmod(0o600)
    os.replace(manifest_tmp, manifest_path)

    db = run_dir / "db.db"
    sparse = run_dir / "sparse"
    sparse.mkdir(exist_ok=True)
    colmap = str(COLMAP_ENV / "bin" / "colmap")

    try:
        # 1. GPU feature extraction (also reads EXIF GPS for georeferencing).
        yield from _stream(_env_run(colmap, "feature_extractor",
            "--database_path", str(db), "--image_path", str(images_dir),
            "--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera", "1",
            "--FeatureExtraction.use_gpu", "1", "--SiftExtraction.max_num_features", "16384"),
            "COLMAP feature extraction (GPU)", run_dir, stop_event=event)

        # 2. GPS-aware matching for geotagged aerial blocks. A sequential pass is
        # added to keep along-track connectivity; operators can explicitly select
        # exhaustive matching for unusual/non-geotagged datasets.
        gps_count = sum(_image_gps(path) is not None for path in source_images)
        strategy = matching_strategy.lower()
        if strategy == "auto":
            strategy = "spatial" if gps_count / len(source_images) >= 0.65 else "sequential"
        if strategy not in {"spatial", "sequential", "exhaustive"}:
            raise ValueError(f"Unknown COLMAP matching strategy: {matching_strategy}")
        matcher = f"{strategy}_matcher"
        yield from _stream(_env_run(colmap, matcher,
            "--database_path", str(db), "--FeatureMatching.use_gpu", "1",
            "--FeatureMatching.guided_matching", "1"),
            f"COLMAP {strategy} matching (GPU)", run_dir, stop_event=event)
        if strategy == "spatial":
            yield from _stream(_env_run(colmap, "sequential_matcher",
                "--database_path", str(db), "--FeatureMatching.use_gpu", "1",
                "--FeatureMatching.guided_matching", "1"),
                "COLMAP along-track matching (GPU)", run_dir, stop_event=event)

        # 3. Incremental SfM with thresholds relaxed for low-texture aerial data.
        yield from _stream(_env_run(colmap, "mapper",
            "--database_path", str(db), "--image_path", str(images_dir), "--output_path", str(sparse),
            "--Mapper.init_min_num_inliers", "15", "--Mapper.abs_pose_min_num_inliers", "10",
            "--Mapper.min_num_matches", "10"),
            "COLMAP SfM mapper", run_dir, stop_event=event)

        model = _largest_model(sparse)
        if model is None:
            raise RuntimeError("COLMAP produced no reconstruction.")

        registered_names = set(_model_image_names(model))
        registered = len(registered_names) or _model_image_count(model)
        registration_ratio = registered / len(source_images)
        extent_ratio = _gps_extent_ratio(images_dir, [path.name for path in source_images], registered_names)
        reconstruction_attempts: list[dict[str, Any]] = [{
            "name": "initial",
            "matching": strategy,
            "registered_images": registered,
            "registration_ratio": registration_ratio,
            "aoi_extent_ratio": extent_ratio,
            "model": str(model.relative_to(run_dir)),
            "selected": True,
        }]
        needs_recovery = registration_ratio < min_registration_ratio or (
            extent_ratio is not None and extent_ratio < min_aoi_extent_ratio
        )
        if needs_recovery and strategy != "exhaustive":
            retry_sparse = run_dir / "sparse_recovery"
            retry_sparse.mkdir(exist_ok=True)
            recovery_matcher = "exhaustive" if len(source_images) <= 350 else "wide-sequential"
            yield {
                "status": "Registration recovery",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    f"Initial model registered {registered}/{len(source_images)} photos; "
                    f"trying one bounded {recovery_matcher} recovery pass."
                ),
            }
            try:
                if recovery_matcher == "exhaustive":
                    yield from _stream(
                        _env_run(
                            colmap, "exhaustive_matcher", "--database_path", str(db),
                            "--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1",
                        ),
                        "COLMAP recovery matching (exhaustive)",
                        run_dir,
                        stop_event=event,
                    )
                else:
                    yield from _stream(
                        _env_run(
                            colmap, "sequential_matcher", "--database_path", str(db),
                            "--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1",
                            "--SequentialMatching.overlap", "30",
                        ),
                        "COLMAP recovery matching (wide sequential)",
                        run_dir,
                        stop_event=event,
                    )
                yield from _stream(
                    _env_run(
                        colmap, "mapper", "--database_path", str(db), "--image_path", str(images_dir),
                        "--output_path", str(retry_sparse), "--Mapper.init_min_num_inliers", "15",
                        "--Mapper.abs_pose_min_num_inliers", "10", "--Mapper.min_num_matches", "10",
                    ),
                    "COLMAP recovery mapper",
                    run_dir,
                    stop_event=event,
                )
                retry_model = _largest_model(retry_sparse)
                if retry_model is None:
                    raise RuntimeError("Recovery mapper produced no model")
                retry_names = set(_model_image_names(retry_model))
                retry_registered = len(retry_names) or _model_image_count(retry_model)
                retry_extent = _gps_extent_ratio(
                    images_dir,
                    [path.name for path in source_images],
                    retry_names,
                )
                retry_record = {
                    "name": "recovery",
                    "matching": recovery_matcher,
                    "registered_images": retry_registered,
                    "registration_ratio": retry_registered / len(source_images),
                    "aoi_extent_ratio": retry_extent,
                    "model": str(retry_model.relative_to(run_dir)),
                    "selected": False,
                }
                initial_score = (registered, extent_ratio if extent_ratio is not None else -1.0)
                retry_score = (retry_registered, retry_extent if retry_extent is not None else -1.0)
                if retry_score > initial_score:
                    reconstruction_attempts[0]["selected"] = False
                    retry_record["selected"] = True
                    model = retry_model
                    registered_names = retry_names
                    registered = retry_registered
                    registration_ratio = retry_registered / len(source_images)
                    extent_ratio = retry_extent
                reconstruction_attempts.append(retry_record)
            except EngineCancelled:
                raise
            except RuntimeError as exc:
                reconstruction_attempts.append({
                    "name": "recovery",
                    "matching": recovery_matcher,
                    "selected": False,
                    "error": str(exc),
                })
                yield {"status": "Registration recovery incomplete", "running": True, "run_dir": str(run_dir),
                       "log": f"Recovery pass did not improve the model: {exc}"}
        registration_qa = {
            "schema_version": 1,
            "dataset_fingerprint": source_manifest["dataset_fingerprint"],
            "source_images": len(source_images),
            "registered_images": registered,
            "registration_ratio": registration_ratio,
            "min_registration_ratio": min_registration_ratio,
            "aoi_extent_ratio": extent_ratio,
            "min_aoi_extent_ratio": min_aoi_extent_ratio,
            "selected_component": model.name,
            "attempts": reconstruction_attempts,
            "components": [
                {"name": candidate.name, "registered_images": _model_image_count(candidate)}
                for candidate in sorted(path for path in sparse.iterdir() if path.is_dir())
            ],
        }
        qa_dir = run_dir / "QA"
        qa_dir.mkdir(exist_ok=True)
        (qa_dir / "registration.json").write_text(json.dumps(registration_qa, indent=2), encoding="utf-8")
        if registration_ratio < min_registration_ratio:
            yield {
                "status": "Registration QA warning",
                "running": True,
                "run_dir": str(run_dir),
                "qa_warning": {
                    "code": "partial_registration",
                    "message": f"COLMAP registered {registered}/{len(source_images)} photos ({registration_ratio:.1%})",
                    "overrideable": True,
                    "overridden": _override_enabled(qa_overrides, "partial_registration"),
                    "context": registration_qa,
                },
                "log": "Continuing to build a quarantinable candidate so the operator can inspect and explicitly override this QA suggestion.",
            }
        if extent_ratio is not None and extent_ratio < min_aoi_extent_ratio:
            yield {
                "status": "AOI QA warning",
                "running": True,
                "run_dir": str(run_dir),
                "qa_warning": {
                    "code": "aoi_coverage",
                    "message": f"Selected component spans {extent_ratio:.1%} of source GPS extent",
                    "overrideable": True,
                    "overridden": _override_enabled(qa_overrides, "aoi_coverage"),
                    "context": registration_qa,
                },
                "log": "Continuing to build a quarantinable candidate so the operator can inspect and explicitly override this QA suggestion.",
            }

        # 4. Georeference to GPS (metric ENU frame).  [validated separately]
        geo_model = run_dir / "geo"
        geo_model.mkdir(exist_ok=True)
        georeferenced = False
        try:
            yield from _georeference(colmap, db, model, geo_model, run_dir, stop_event=event)
            georeferenced = (geo_model / "images.bin").is_file()
        except EngineCancelled:
            raise
        except RuntimeError as initial_error:
            shutil.rmtree(geo_model, ignore_errors=True)
            geo_model.mkdir()
            yield {
                "status": "GPS alignment recovery",
                "running": True,
                "run_dir": str(run_dir),
                "log": f"Strict 5 m GPS alignment failed ({initial_error}); retrying once with a 20 m control threshold.",
            }
            try:
                yield from _georeference(
                    colmap,
                    db,
                    model,
                    geo_model,
                    run_dir,
                    stop_event=event,
                    max_error_m=20.0,
                )
                georeferenced = (geo_model / "images.bin").is_file()
            except EngineCancelled:
                raise
            except RuntimeError:
                if require_utm:
                    raise
                yield {"status": "Georeferencing unavailable", "running": True, "run_dir": str(run_dir),
                       "log": "Continuing as an explicitly unreferenced candidate."}

        # 5-7. Dense stereo on GPU + fusion.  [validated separately]
        dense = run_dir / "dense"
        dense.mkdir(exist_ok=True)
        max_size, geom = _DENSE_TIERS.get(dense_quality, _DENSE_TIERS["balanced"])
        fused = yield from _dense(colmap, images_dir, geo_model if (geo_model / "images.bin").exists() else model,
                                  dense, run_dir, max_image_size=max_size, geom_consistency=geom, stop_event=event)

        # 8. Rasterize colored cloud -> orthophoto + DSM.  [validated separately]
        staging = run_dir / ".staging"
        staging.mkdir(exist_ok=True)
        ortho_candidate = staging / "Orthomosaic.tif"
        dsm_candidate = staging / "dsm.tif"
        baseline = resolve_baseline(photos, dataset_digest=source_manifest["dataset_fingerprint"])
        yield from _rasterize(
            fused,
            ortho_candidate,
            run_dir,
            ortho_resolution_m,
            baseline=baseline,
            stop_event=event,
            source_manifest=manifest_path,
            dsm_out=dsm_candidate,
            qa_overrides=qa_overrides,
        )
        from .product_contract import fingerprint_dataset

        final_dataset = fingerprint_dataset(images_dir, recursive=False)
        if final_dataset["digest"] != source_manifest["dataset_fingerprint"]:
            raise RuntimeError("Source photos changed while COLMAP was running; the candidate cannot be bound to its input manifest.")

        # 9. Fit the local reconstruction to every available camera/GPS control.
        # A single assumed ENU origin can create a correctly-labelled but shifted
        # GeoTIFF, so publication records the actual residual evidence.
        georef_evidence: dict[str, Any] = {"ok": False, "status": "model_not_georeferenced"}
        if georeferenced and ortho_candidate.is_file():
            gdal_env = _base_env()
            gdal_env["LD_LIBRARY_PATH"] = str(COLMAP_ENV / "lib") + ":" + gdal_env.get("LD_LIBRARY_PATH", "")
            gb = str(COLMAP_ENV / "bin")
            controls = _model_gps_controls(run_dir / "model_txt", images_dir)
            georef_evidence = assign_utm_from_controls(
                [ortho_candidate, dsm_candidate],
                controls,
                gdal_bin=gb,
                env=gdal_env,
            )
            if georef_evidence.get("ok"):
                debug_rasters = [
                    path for path in (
                        run_dir / "ortho_debug" / "overlap_count.tif",
                        run_dir / "ortho_debug" / "winner_id.tif",
                    ) if path.is_file()
                ]
                if debug_rasters:
                    georef_evidence["debug_rasters"] = assign_utm_from_controls(
                        debug_rasters,
                        controls,
                        gdal_bin=gb,
                        env=gdal_env,
                    )
                yield {
                    "status": "Georeferenced (UTM)",
                    "running": True,
                    "run_dir": str(run_dir),
                    "log": (
                        f"Assigned EPSG:{georef_evidence['epsg']} from {georef_evidence['inlier_count']}/"
                        f"{georef_evidence['control_count']} controls (RMSE {georef_evidence['rmse_m']:.2f} m)."
                    ),
                }
            else:
                yield {"status": "Georeferencing evidence failed", "running": True, "run_dir": str(run_dir),
                       "log": f"UTM control fit failed: {georef_evidence.get('reason') or georef_evidence.get('status')}"}
        registration_qa["georeference"] = georef_evidence
        (qa_dir / "registration.json").write_text(json.dumps(registration_qa, indent=2), encoding="utf-8")

        yield {
            "status": "Validating product integrity",
            "running": True,
            "run_dir": str(run_dir),
            "log": "Decoding and hashing every orthomosaic and DSM block before atomic publication.",
        }
        try:
            product, published_ortho, published_dsm = _validate_and_publish(
                ortho_candidate,
                dsm_candidate,
                run_dir,
                engine="colmap",
                dataset=source_manifest["dataset"],
                require_utm=require_utm,
                qa_overrides=qa_overrides,
                qa={"registration": registration_qa},
                baseline=baseline,
                stop_event=event,
            )
        except Exception as exc:
            from .product_contract import ProductValidationCancelled

            if isinstance(exc, ProductValidationCancelled):
                raise EngineCancelled(str(exc)) from exc
            raise
        accepted = product.get("state") == "accepted"
        failures = (product.get("qa") or {}).get("failures") or []
        yield {
            "status": "complete" if accepted else product.get("state", "rejected"),
            "product_status": product.get("state"),
            "running": False,
            "ok": accepted,
            "run_dir": str(run_dir),
            "ortho_path": str(published_ortho) if accepted else None,
            "dsm_path": str(published_dsm) if accepted else None,
            "product": product,
            "restart_support": restart_support(),
            "qa_failures": [failure for failure in failures if not failure.get("overridden")],
            "overrideable_failures": [failure for failure in failures if failure.get("overrideable")],
            "log": f"Validated GPU map product: {published_ortho}" if accepted else "Candidate map did not satisfy the product contract.",
        }
    except EngineCancelled as exc:
        _quarantine_staging(run_dir, "cancelled")
        yield {"status": "stopped", "running": False, "ok": False, "run_dir": str(run_dir),
               "restart_support": restart_support(), "log": str(exc)}
    except Exception as exc:  # noqa: BLE001
        _quarantine_staging(run_dir, "failed")
        failures = _qa_failures_from_run(run_dir)
        yield {"status": "failed", "running": False, "ok": False, "run_dir": str(run_dir),
               "restart_support": restart_support(),
               "qa_failures": failures,
               "overrideable_failures": [failure for failure in failures if failure.get("overrideable")],
               "log": str(exc)}
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(run_key, None)


def _largest_model(sparse: Path) -> Path | None:
    models = [d for d in sparse.iterdir() if d.is_dir() and (d / "images.bin").exists()]
    if not models:
        return None
    return max(models, key=lambda d: (_model_image_count(d), (d / "images.bin").stat().st_size))


def _georeference(colmap, db, model, out_model, run_dir, *, stop_event=None, max_error_m: float = 5.0):
    """Align the model to the EXIF GPS in a local ENU metric frame."""
    yield from _stream(_env_run(colmap, "model_aligner",
        "--input_path", str(model), "--output_path", str(out_model), "--database_path", str(db),
        "--ref_is_gps", "1", "--alignment_type", "enu", "--alignment_max_error", f"{max_error_m:g}"),
        "COLMAP GPS georeference", run_dir, stop_event=stop_event)


def _dense(
    colmap,
    images_dir,
    model,
    dense,
    run_dir,
    *,
    max_image_size=1500,
    geom_consistency=True,
    stop_event=None,
):
    """Undistort, GPU patch-match stereo, and fuse to a colored point cloud."""
    yield from _stream(_env_run(colmap, "image_undistorter",
        "--image_path", str(images_dir), "--input_path", str(model), "--output_path", str(dense),
        "--output_type", "COLMAP", "--max_image_size", str(max_image_size)),
        "COLMAP undistort", run_dir, stop_event=stop_event)
    yield from _stream(_env_run(colmap, "patch_match_stereo",
        "--workspace_path", str(dense), "--workspace_format", "COLMAP",
        "--PatchMatchStereo.geom_consistency", "1" if geom_consistency else "0",
        "--PatchMatchStereo.max_image_size", str(max_image_size), "--PatchMatchStereo.cache_size", "8"),
        "COLMAP dense stereo (GPU)", run_dir, stop_event=stop_event)
    fused = dense / "fused.ply"
    input_type = "geometric" if geom_consistency else "photometric"
    yield from _stream(_env_run(colmap, "stereo_fusion",
        "--workspace_path", str(dense), "--workspace_format", "COLMAP",
        "--input_type", input_type, "--output_path", str(fused)),
        "COLMAP fusion", run_dir, stop_event=stop_event)
    return fused


def _rasterize(
    fused,
    ortho,
    run_dir,
    resolution_m,
    baseline=None,
    *,
    stop_event=None,
    source_manifest: Path | None = None,
    dsm_out: Path | None = None,
    qa_overrides: Mapping[str, object] | None = None,
):
    """TRUE orthorectification: DSM surface + per-image projection + blended mosaic.

    The dense point cloud is used ONLY to build the DSM surface. The orthophoto
    itself is made by projecting every output ground cell into each source image
    and blending the sampled RGB (see orthorectify.py) — never by rasterizing
    points, which produced a sparse 'patch cloud' with nodata holes instead of a
    continuous mosaic. orthorectify.py also enforces validation gates (coverage,
    fragmentation) and fails the build rather than shipping a patchy product.
    """
    pdal = str(COLMAP_ENV / "bin" / "pdal")
    colmap = str(COLMAP_ENV / "bin" / "colmap")
    dense = fused.parent
    clean = dense / "clean.las"
    pipeline = run_dir / "clean.json"
    import json as _json

    pipeline.write_text(_json.dumps({"pipeline": [
        {"type": "readers.ply", "filename": str(fused)},
        {"type": "filters.outlier", "method": "statistical", "mean_k": 12, "multiplier": 2.0},
        {"type": "filters.range", "limits": "Classification![7:7]"},
        {"type": "writers.las", "filename": str(clean), "extra_dims": "all"},
    ]}))
    yield from _stream(_env_run(pdal, "pipeline", str(pipeline)), "Cleaning point cloud", run_dir, stop_event=stop_event)

    # Surface for orthorectification (canopy-top max-Z; holes are filled to a
    # continuous surface inside orthorectify.py).
    dsm_raw = run_dir / "dsm_raw.tif"
    yield from _stream(_env_run(pdal, "translate", str(clean), str(dsm_raw),
        "--writers.gdal.dimension=Z", "--writers.gdal.output_type=max",
        "--writers.gdal.resolution=0.5", "--writers.gdal.window_size=4"),
        "Building DSM surface", run_dir, stop_event=stop_event)

    # Texture comes from the ORIGINAL full-resolution photos with the distorted
    # (SIMPLE_RADIAL) geo-aligned model — not the downscaled undistorted copies
    # made for dense stereo, which cost 3-4x texture resolution. Fall back to the
    # undistorted model only if the geo model is missing.
    geo_model = run_dir / "geo"
    if (geo_model / "images.bin").exists():
        model_src, images_src = geo_model, run_dir / "images"
    else:
        model_src, images_src = dense / "sparse", dense / "images"
    model_txt = run_dir / "model_txt"
    model_txt.mkdir(exist_ok=True)
    yield from _stream(_env_run(colmap, "model_converter",
        "--input_path", str(model_src), "--output_path", str(model_txt),
        "--output_type", "TXT"), "Exporting camera model", run_dir, stop_event=stop_event)
    # Tie-point / reprojection diagnostics for the debug bundle.
    try:
        yield from _stream(_env_run(colmap, "model_analyzer", "--path", str(model_src)),
                           "Model QA (reprojection stats)", run_dir, stop_event=stop_event)
    except EngineCancelled:
        raise
    except RuntimeError:
        pass  # diagnostics only — never block the build

    script = Path(__file__).resolve().parent / "orthorectify.py"
    dsm_out = dsm_out or (run_dir / "dsm.tif")
    # When a locked baseline exists, gate the exact hotspot windows it recorded
    # (its worst displacement vectors) so a rebuild cannot pass on global
    # averages while regressing known artifact sites.
    crops = ""
    baseline_is_contract = False
    if baseline is not None and Path(baseline).is_file():
        try:
            import json as _json

            baseline_doc = _json.loads(Path(baseline).read_text())
            baseline_is_contract = baseline_doc.get("schema") == "dronesuit.product-contract/v1"
            bstats = (baseline_doc.get("qa") or {}).get("metrics") if baseline_is_contract else baseline_doc
            bstats = bstats or {}
            bw, bh = bstats.get("canvas_px") or [0, 0]
            vecs = sorted(bstats.get("displacement_vectors") or [], key=lambda v: -v.get("mag_m", 0))[:6]
            if bw and bh:
                crops = ";".join(f"{v['x_px'] / bw:.4f},{v['y_px'] / bh:.4f}" for v in vecs)
        except Exception:
            crops = ""
    yield from _stream(_env_run("python", str(script),
        "--model-dir", str(model_txt), "--images-dir", str(images_src),
        "--dsm", str(dsm_raw), "--out-ortho", str(ortho), "--out-dsm", str(dsm_out),
        "--resolution", str(resolution_m), "--blend", "wta-consensus",
        "--consensus-risk-adapt",
        *(["--source-manifest", str(source_manifest)] if source_manifest else []),
        *(["--qa-overrides", json.dumps(dict(qa_overrides or {}), separators=(",", ":"))] if qa_overrides else []),
        *(["--check-crops", crops] if crops else []),
        "--debug-dir", str(run_dir / "ortho_debug")),
        "Orthorectifying (seamline mosaic)", run_dir, stop_event=stop_event)

    # Regression gate: when a locked baseline exists for this photoset (or the
    # DRONESUIT_ORTHO_BASELINE override is set), reject any output whose coverage,
    # sharpness, radiometry, seam visibility or misregistration regressed.
    if baseline is not None and Path(baseline).is_file() and not baseline_is_contract:
        import sys as _sys

        yield from _stream([_sys.executable, "-m", "dronesuit.ortho_regression",
                            "--baseline", str(baseline),
                            "--candidate", str(run_dir / "ortho_debug" / "stats.json")],
                           "Regression gate vs locked baseline", run_dir, stop_event=stop_event)
    yield {"status": "Orthophoto rasterized", "running": True, "run_dir": str(run_dir), "log": f"Wrote {ortho}"}
