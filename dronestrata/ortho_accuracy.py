# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure blind horizontal marks on a delivered DroneStrata GeoTIFF."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def unique_rows(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of points")
    result = {}
    for row in rows:
        name = row.get("id") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name.strip() or name in result:
            raise ValueError("Every point needs a unique, nonempty id")
        result[name] = row
    return result


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Coordinates must be finite numbers")
    return float(value)


def measure(raster_path: Path, survey_path: Path, marks_path: Path, *, verified_raster_sha256: str | None = None) -> dict:
    """The survey is the previously admitted Phase 1 file. Report raw discrepancies only."""
    from osgeo import gdal, osr

    gdal.UseExceptions()
    survey_bytes, mark_bytes = survey_path.read_bytes(), marks_path.read_bytes()
    survey, marks = json.loads(survey_bytes), json.loads(mark_bytes)
    if survey.get("schema") != "dronestrata.survey-points/v1":
        raise ValueError("Expected a Phase 1 survey-points file")
    if marks.get("schema") != "dronestrata.ortho-pixel-marks/v1" or marks.get("pixel_origin") != "gdal-corner":
        raise ValueError("Expected ortho-pixel-marks/v1 with gdal-corner coordinates")
    initial_stat = raster_path.stat()
    raster_digest = verified_raster_sha256 or sha256(raster_path)
    survey_digest = hashlib.sha256(survey_bytes).hexdigest()
    if (raster_digest, survey_digest) != (marks.get("raster_sha256"), marks.get("survey_sha256")):
        raise ValueError("Marks do not identify these exact raster and survey files")
    roster = unique_rows(survey.get("points"))
    marked = unique_rows(marks.get("marks"))
    if any(point.get("role") not in ("control", "check") for point in roster.values()):
        raise ValueError("The roster contains an unknown role")
    checks = {key: point for key, point in roster.items() if point["role"] == "check"}
    if not marked.keys() <= checks.keys():
        raise ValueError("A raster mark names a control or an unknown point")

    ds = gdal.OpenEx(str(raster_path), gdal.OF_RASTER | gdal.OF_READONLY, allowed_drivers=["GTiff"])
    if len(ds.GetFileList()) != 1:
        raise ValueError("This pilot requires a self-contained GeoTIFF, including its georeferencing and masks")
    crs = survey["coordinate_system"]
    epsg = crs.get("epsg")
    if type(epsg) is not int or crs.get("units") != "metre":
        raise ValueError("The survey requires a metre-based horizontal EPSG code")
    declared = osr.SpatialReference()
    declared.ImportFromEPSG(epsg)
    reference = ds.GetSpatialRef()
    if (reference is None or not reference.IsSame(declared) or not declared.IsProjected()
            or not math.isclose(declared.GetLinearUnits(), 1.0)):
        raise ValueError("Survey and raster must share the same projected horizontal CRS in metres")
    transform = ds.GetGeoTransform(can_return_null=True)
    if (transform is None or not all(math.isfinite(v) for v in transform)
            or gdal.InvGeoTransform(transform) is None):
        raise ValueError("The GeoTIFF requires a finite, invertible affine transform")
    if ds.RasterCount != 4 or ds.GetRasterBand(4).GetColorInterpretation() != gdal.GCI_AlphaBand:
        raise ValueError("This pilot requires the delivered RGBA orthomosaic")
    alpha = ds.GetRasterBand(4)
    rows = []
    for name, point in checks.items():
        east, north = finite(point["easting"]), finite(point["northing"])
        row = {"id": name}
        rows.append(row)
        if name not in marked:
            row["reason"] = "unmarked"
            continue
        col, line = finite(marked[name]["column"]), finite(marked[name]["row"])
        if not (0 <= col < ds.RasterXSize and 0 <= line < ds.RasterYSize):
            row["reason"] = "outside_raster"
            continue
        x, y = math.floor(col), math.floor(line)
        if not alpha.ReadAsArray(x, y, 1, 1).item() or any(
            not ds.GetRasterBand(i).GetMaskBand().ReadAsArray(x, y, 1, 1).item() for i in (1, 2, 3)
        ):
            row["reason"] = "nodata"
            continue
        mapped_east, mapped_north = gdal.ApplyGeoTransform(transform, col, line)
        de, dn = mapped_east - east, mapped_north - north
        row.update(delta_e_m=de, delta_n_m=dn, radial_m=math.hypot(de, dn))
    measured = [row for row in rows if "radial_m" in row]
    n = len(measured)
    final_stat = raster_path.stat()
    if any(getattr(final_stat, key) != getattr(initial_stat, key)
           for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")):
        raise ValueError("The ortho changed during measurement")
    return {
        "schema": "dronestrata.ortho-horizontal-measurement/v1",
        "scope": "horizontal_discrepancies_at_marked_raster_points",
        "residual_convention": "mapped_minus_surveyed_metres",
        "raster_sha256": raster_digest, "survey_sha256": survey_digest,
        "marks_sha256": hashlib.sha256(mark_bytes).hexdigest(), "epsg": epsg,
        "declared": len(checks), "measured": n, "control_rows_excluded": len(roster) - len(checks),
        "mean_delta_e_m": math.fsum(row["delta_e_m"] for row in measured) / n if n else None,
        "mean_delta_n_m": math.fsum(row["delta_n_m"] for row in measured) / n if n else None,
        "raw_horizontal_rmse_m": math.sqrt(math.fsum(row["radial_m"] ** 2 for row in measured) / n) if n else None,
        "maximum_m": max((row["radial_m"] for row in measured), default=None),
        "observations": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raster", type=Path)
    parser.add_argument("survey", type=Path)
    parser.add_argument("marks", type=Path)
    args = parser.parse_args()
    try:
        result = measure(args.raster, args.survey, args.marks)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["measured"] == result["declared"] and result["declared"] else 1


if __name__ == "__main__":
    sys.exit(main())
