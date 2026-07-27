# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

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
