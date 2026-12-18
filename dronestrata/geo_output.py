# SPDX-License-Identifier: AGPL-3.0-or-later
"""Assign a real-world projected CRS (UTM/WGS84) to a produced orthophoto/DSM.

Reconstructions are computed in a LOCAL metric frame (COLMAP's ENU, MicMac's RTL)
whose origin is the survey's first GPS fix — this keeps coordinates small so dense
matching stays well-conditioned (projecting to UTM *before* Malt reintroduces the
9,000,000 m northings that blow up the terrain grid). The correct place to attach
real UTM coordinates is therefore the OUTPUT raster: the local frame is a pure
translation from UTM (curvature over a few-hundred-metre survey is sub-metre, well
under consumer-GNSS error), so we shift the geotransform by the origin's UTM
easting/northing and stamp the UTM CRS. Best-effort and non-fatal — a failure
leaves the usable local-metric raster untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .paths import MANAGED_TOOLS_ROOT
from .process_guard import guarded_run


def gdal_edit_command(gdal_bin: str) -> list[str]:
    """Managed GDAL scripts can retain the old installation prefix after relocation."""
    directory = Path(gdal_bin).resolve()
    editor = directory / "gdal_edit.py"
    if directory.is_relative_to(MANAGED_TOOLS_ROOT.resolve()):
        # Use the same environment's bindings. Never search PATH for a Python interpreter.
        return [str(directory / "python"), "-I", "-B", str(editor)]
    return [str(Path(gdal_bin) / "gdal_edit.py")]


def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180.0) / 6.0) + 1
    return (32700 if lat < 0 else 32600) + zone


def assign_utm_crs(raster: str | Path, origin_lat: float, origin_lon: float, *, gdal_bin: str, env: dict[str, Any]) -> bool:
    """Georeference a local-ENU/RTL raster to UTM in place. Returns True on success."""
    raster = Path(raster)
    if not raster.is_file():
        return False
    # gdaltransform needs the PROJ/GDAL data dirs of the env the binaries came
    # from; without them the EPSG lookup fails silently and the raster ships
    # without a CRS. Derive them from gdal_bin so callers cannot forget.
    env = dict(env)
    env_root = Path(gdal_bin).parent
    env.setdefault("GDAL_DATA", str(env_root / "share" / "gdal"))
    env.setdefault("PROJ_LIB", str(env_root / "share" / "proj"))
    env.setdefault("PROJ_DATA", str(env_root / "share" / "proj"))
    epsg = utm_epsg(origin_lat, origin_lon)
    try:
        proc = guarded_run(
            [f"{gdal_bin}/gdaltransform", "-s_srs", "EPSG:4326", "-t_srs", f"EPSG:{epsg}"],
            input=f"{origin_lon} {origin_lat}\n", capture_output=True, text=True, env=env, check=True, timeout=60,
        )
        e0, n0 = (float(v) for v in proc.stdout.split()[:2])
        # Current (local-metre) geotransform.
        info = guarded_run(
            [f"{gdal_bin}/gdalinfo", "-json", str(raster)],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=60,
        )
        import json as _json

        j = _json.loads(info.stdout)
        gt = j["geoTransform"]  # [ulx, xres, 0, uly, 0, yres]
        w, h = j["size"]
        ulx = e0 + gt[0]
        uly = n0 + gt[3]
        lrx = ulx + w * gt[1]
        lry = uly + h * gt[5]
        guarded_run(
            [*gdal_edit_command(gdal_bin), "-a_srs", f"EPSG:{epsg}", "-a_ullr", str(ulx), str(uly), str(lrx), str(lry), str(raster)],
            check=True, capture_output=True, text=True, env=env, timeout=60,
        )
        return True
    except Exception:
        return False
