# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path
import subprocess
import sys


def _exercise_scorer(folder):
    from osgeo import gdal, osr
    from dronestrata.common_domain_audit import _configure_managed_gdal_data
    from dronestrata.ortho_accuracy import measure, sha256

    _configure_managed_gdal_data()
    gdal.UseExceptions()
    raster = folder / "map.tif"
    survey = folder / "survey.json"
    marks = folder / "marks.json"
    ds = gdal.GetDriverByName("GTiff").Create(str(raster), 4, 4, 4, gdal.GDT_Byte)
    affine = (442000, 0.20, 0.04, 9111000, 0.04, -0.20)
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32720)
    ds.SetGeoTransform(affine)
    ds.SetSpatialRef(crs)
    alpha = ds.GetRasterBand(4)
    alpha.SetColorInterpretation(gdal.GCI_AlphaBand)
    alpha.Fill(255)
    alpha.WriteRaster(0, 0, 1, 1, bytes([0]))
    ds.Close()
    east, north = gdal.ApplyGeoTransform(affine, 1.5, 1.5)
    rows = [dict(id=name, role="check", easting=east, northing=north)
            for name in ["measured", "nodata", "outside", "unseen"]]
    survey.write_text(json.dumps(dict(schema="dronestrata.survey-points/v1", points=rows + [dict(id="C", role="control")],
                                      coordinate_system=dict(epsg=32720, units="metre"))))
    marked = [dict(id="measured", column=2.5, row=1.5), dict(id="outside", column=4.0, row=3.5),
              dict(id="nodata", column=0.5, row=0.5)]
    spec = dict(schema="dronestrata.ortho-pixel-marks/v1", pixel_origin="gdal-corner",
                raster_sha256=sha256(raster), survey_sha256=sha256(survey), marks=marked)
    marks.write_text(json.dumps(spec))
    cmd = [sys.executable, "-B", "-m", "dronestrata.ortho_accuracy", str(raster), str(survey), str(marks)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode == 1, run.stderr
    result = json.loads(run.stdout)
    assert result["measured"] == 1 and result["declared"] == 4 and result["control_rows_excluded"] == 1
    obs = {entry["id"]: entry for entry in result["observations"]}
    assert abs(obs["measured"]["delta_e_m"] - 0.20) < 1e-8
    assert abs(obs["measured"]["delta_n_m"] - 0.04) < 1e-8
    assert [obs[name]["reason"] for name in ("outside", "nodata", "unseen")] == ["outside_raster", "nodata", "unmarked"]
    for extra, error in ((marked[:1], "unique"), ([dict(id="C", column=1, row=1)], "control")):
        marks.write_text(json.dumps(dict(spec, marks=marked + extra)))
        try:
            measure(raster, survey, marks)
        except ValueError as exc:
            assert error in str(exc)
        else:
            raise AssertionError("Invalid mark was accepted")


def test_rotated_raster_measures_only_declared_visible_checks(tmp_path):
    from importlib.util import find_spec
    import pytest

    root = Path(__file__).resolve().parents[1]
    managed = root / ".dronestrata_tools/env_colmap/bin/python"
    python = Path(sys.executable) if find_spec("osgeo") else managed
    if not python.is_file():
        pytest.skip("GDAL interpreter unavailable")
    subprocess.run([str(python), "-B", "-c",
                    "import runpy,sys; from pathlib import Path; "
                    "runpy.run_path(sys.argv[1])['_exercise_scorer'](Path(sys.argv[2]))",
                    str(Path(__file__).resolve()), str(tmp_path)], cwd=root, check=True)
