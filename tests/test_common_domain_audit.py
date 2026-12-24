# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np

from dronestrata import common_domain_audit
from dronestrata.common_domain_audit import common_domain_metrics
from dronestrata.displacement_integrity import DISPLACEMENT_METHOD_VERSION


def test_managed_gdal_environment_bootstrap_preserves_explicit_overrides(
    tmp_path, monkeypatch
) -> None:
    managed = tmp_path / "managed"
    (managed / "share" / "proj").mkdir(parents=True)
    (managed / "share" / "proj" / "proj.db").write_bytes(b"registry")
    (managed / "share" / "gdal").mkdir(parents=True)
    monkeypatch.setattr(common_domain_audit.sys, "prefix", str(managed))
    environment = {"PROJ_LIB": "/operator/proj"}

    configured = common_domain_audit._configure_managed_gdal_data(environment)

    assert configured["PROJ_DATA"] == str(managed / "share" / "proj")
    assert configured["PROJ_LIB"] == "/operator/proj"
    assert configured["GDAL_DATA"] == str(managed / "share" / "gdal")
    assert environment == configured


def test_common_domain_keeps_candidate_missing_pixels_in_denominator() -> None:
    rng = np.random.default_rng(7)
    baseline = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    candidate = baseline.copy()
    expected = np.ones((256, 256), dtype=bool)
    baseline_valid = expected.copy()
    candidate_valid = expected.copy()
    candidate_valid[:, :64] = False

    result = common_domain_metrics(
        baseline,
        candidate,
        baseline_valid,
        candidate_valid,
        expected,
        pixel_size_m=0.08,
    )

    assert result["candidate_valid_fraction_within_common_expected_domain"] == 0.75
    assert result["candidate_missing_pixel_count"] == 256 * 64
    assert result["candidate_continuity"]["boundary_connected_missing_pixel_count"] > 0
    assert (
        result["candidate_vs_baseline_fixed_domain_displacement"]["method_version"]
        == DISPLACEMENT_METHOD_VERSION
    )


def _check_gdal_grid(tmp: Path) -> None:
    common_domain_audit._configure_managed_gdal_data()
    from osgeo import gdal, osr

    gdal.UseExceptions()
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32720)
    reference = tmp / "reference.tif"
    crop = tmp / "crop.tif"
    domain = tmp / "domain.tif"
    driver = gdal.GetDriverByName("GTiff")
    ds = driver.Create(str(reference), 128, 128, 4, gdal.GDT_Byte)
    affine = (442000, 0.1, 0, 9111000, 0, -0.1)
    ds.SetGeoTransform(affine)
    ds.SetProjection(crs.ExportToWkt())
    ds.GetRasterBand(4).SetColorInterpretation(gdal.GCI_AlphaBand)
    ds.GetRasterBand(4).Fill(255)
    ds.Close()
    gdal.Translate(str(crop), str(reference), srcWin=[32, 0, 96, 128]).Close()
    output = tmp / "report.json"
    common_domain_audit.audit_common_domain(reference, crop, output)
    result = json.loads(output.read_text())
    assert result["candidate_missing_fraction"] == 0.25
    assert result["grid"]["source"] == "baseline"
    assert result["expected_pixel_count"] == 128 * 128

    mask = driver.Create(str(domain), 128, 128, 1, gdal.GDT_Byte)
    mask.SetProjection(crs.ExportToWkt())
    mask.SetGeoTransform(affine)
    values = np.ones((128, 128), np.uint8)
    values[:, :32] = 255
    mask.GetRasterBand(1).SetNoDataValue(255)
    mask.GetRasterBand(1).WriteArray(values)
    mask.Close()
    common_domain_audit.audit_common_domain(reference, crop, output, expected_domain_path=domain)
    result = json.loads(output.read_text())
    assert result["expected_pixel_count"] == 96 * 128
    assert result["candidate_missing_fraction"] == 0
    assert len(result["expected_domain_sha256"]) == 64
    assert result["grid"]["source"] == "expected_domain"

    crs.ImportFromEPSG(32620)
    mask = gdal.Open(str(domain), gdal.GA_Update)
    mask.SetProjection(crs.ExportToWkt())
    mask.Close()
    try:
        common_domain_audit.audit_common_domain(reference, crop, output, expected_domain_path=domain)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("Opposite-hemisphere mask at the same numeric coordinates was accepted")


def test_locked_domain_through_managed_gdal(tmp_path: Path) -> None:
    import pytest

    root = Path(__file__).resolve().parents[1]
    python = root / ".dronestrata_tools/env_colmap/bin/python"
    if not python.is_file():
        pytest.skip("Managed GDAL interpreter unavailable")
    subprocess.run([
        str(python), "-B", "-c",
        "import runpy,sys; from pathlib import Path; "
        "runpy.run_path(sys.argv[1])['_check_gdal_grid'](Path(sys.argv[2]))",
        str(Path(__file__).resolve()), str(tmp_path),
    ], cwd=root, check=True)
