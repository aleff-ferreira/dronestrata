# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dronestrata import georeference as geo


def _crs() -> geo.ProjectedCRS:
    return geo.ProjectedCRS(32720, 20, "south", 'PROJCRS["WGS 84 / UTM zone 20S"]')


def _rotation_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    return np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ]
    )


def _synthetic_controls(*, outliers: int = 0) -> tuple[list[geo.GeolocationControl], geo.Similarity3D]:
    rng = np.random.default_rng(19)
    xy = rng.uniform([-150.0, -90.0], [170.0, 130.0], size=(30, 2))
    # A normal aerial block is close to planar. Rank two must be accepted.
    source = np.column_stack((xy, 25.0 + 0.015 * xy[:, 0] - 0.01 * xy[:, 1]))
    rotation = _rotation_xyz(0.08, -0.12, 0.31)
    expected = geo.Similarity3D(
        3.7,
        tuple(tuple(float(value) for value in row) for row in rotation),
        (442_000.0, 9_111_000.0, 172.0),
    )
    target = expected.apply(source) + rng.normal(0.0, 0.08, size=source.shape)
    if outliers:
        target[:outliers, :2] += rng.uniform(80.0, 250.0, size=(outliers, 2))
        target[:outliers, 2] += rng.uniform(40.0, 90.0, size=outliers)
    controls = [
        geo.GeolocationControl(
            name=f"IMG_{index:04d}.JPG",
            source_xyz=tuple(source[index]),
            target_xyz=tuple(target[index]),
            latitude=-8.04,
            longitude=-63.52,
            horizontal_accuracy_m=2.0,
            vertical_accuracy_m=4.0,
            altitude_source="exif_gps_altitude",
            vertical_reference="camera GPS",
            crs=_crs(),
        )
        for index in range(len(source))
    ]
    return controls, expected


def test_planar_3d_similarity_is_robust_to_thirty_percent_outliers() -> None:
    controls, expected = _synthetic_controls(outliers=9)

    solution = geo.estimate_similarity_3d(controls)

    assert 20 <= solution.validation["inlier_count"] <= 22
    assert solution.global_transform.scale == pytest.approx(expected.scale, rel=5e-4)
    assert np.allclose(
        np.asarray(solution.global_transform.rotation),
        np.asarray(expected.rotation),
        atol=7e-4,
    )
    assert solution.validation["horizontal_rmse_m"] < 0.25
    assert solution.validation["vertical_rmse_m"] < 0.25


def test_centered_and_global_transforms_compose_exactly(tmp_path: Path) -> None:
    controls, _expected = _synthetic_controls()
    solution = geo.estimate_similarity_3d(controls)
    centered = geo.center_georeference(solution)
    source = np.asarray([control.source_xyz for control in controls])

    global_points = centered.global_transform.apply(source)
    restored = centered.working_transform.apply(source) + np.asarray(centered.anchor_utm_m)

    assert restored == pytest.approx(global_points, abs=1e-8)
    assert np.max(np.abs(centered.working_transform.apply(source))) < 1_000.0
    transform_path = geo.write_colmap_transform(centered.working_transform, tmp_path / "transform.txt")
    assert len(transform_path.read_text().split()) == 8
    report_path = geo.write_georeference_report(centered, tmp_path / "georeference.json", dataset_digest="abc")
    report = json.loads(report_path.read_text())
    assert report["schema"] == geo.GEOREFERENCE_SCHEMA
    assert report["status"] == "accepted" and report["epsg"] == 32720
    assert report["basemap_verification"]["status"] == "not_independently_verified"


def test_colmap_camera_centres_use_negative_rotated_translation(tmp_path: Path) -> None:
    images = tmp_path / "images.txt"
    images.write_text(
        "# Image list\n"
        "1 1 0 0 0 10 20 30 1 A.JPG\n"
        "\n"
        "2 1 0 0 0 -4 5 -6 1 B.JPG\n"
        "12 0 0 1 20 30\n"
    )

    centers = geo.parse_colmap_camera_centers(images)

    assert centers == {"A.JPG": (-10.0, -20.0, -30.0), "B.JPG": (4.0, -5.0, 6.0)}


def test_degenerate_camera_track_is_rejected() -> None:
    controls, _ = _synthetic_controls()
    collinear = [
        geo.GeolocationControl(
            **{
                **control.__dict__,
                "source_xyz": (float(index), 0.0, 0.0),
                "target_xyz": (442_000.0 + index, 9_111_000.0, 170.0),
            }
        )
        for index, control in enumerate(controls[:8])
    ]

    with pytest.raises(geo.GeoreferenceError, match="collinear") as caught:
        geo.estimate_similarity_3d(collinear)

    assert caught.value.code == "controls_degenerate"


def test_missing_3d_controls_fail_structurally() -> None:
    with pytest.raises(geo.GeoreferenceError) as caught:
        geo.estimate_similarity_3d([])
    assert caught.value.code == "insufficient_3d_controls"


@pytest.mark.parametrize(
    ("latitude", "longitude", "expected_epsg"),
    [
        (60.0, 5.0, 32632),  # Norway exception
        (78.0, 15.0, 32633),  # Svalbard exception
        (10.0, 180.0, 32660),  # Dateline clamp, never invalid zone 61
        (-8.0, -63.5, 32720),
    ],
)
def test_utm_selection_handles_special_zones(latitude: float, longitude: float, expected_epsg: int) -> None:
    fix = geo.GeoFix("A.JPG", latitude, longitude, 100.0)
    assert geo.choose_utm_crs([fix]).epsg == expected_epsg


def test_mixed_utm_zones_and_hemispheres_are_rejected() -> None:
    with pytest.raises(geo.GeoreferenceError) as zones:
        geo.choose_utm_crs([geo.GeoFix("A", 1.0, -1.0, 10.0), geo.GeoFix("B", 1.0, 7.0, 10.0)])
    assert zones.value.code == "gps_crs_inconsistent"
    with pytest.raises(geo.GeoreferenceError) as hemispheres:
        geo.choose_utm_crs([geo.GeoFix("A", -0.1, -63.0, 10.0), geo.GeoFix("B", 0.1, -63.0, 10.0)])
    assert hemispheres.value.code == "gps_crs_inconsistent"


def test_extract_fix_requires_absolute_altitude_and_rejects_disagreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = tmp_path / "A.JPG"
    image.write_bytes(b"jpeg")

    class Tag:
        def __init__(self, values):
            self.values = values

    tags = {
        "GPS GPSLatitude": Tag([8, 2, 30]),
        "GPS GPSLatitudeRef": Tag(["S"]),
        "GPS GPSLongitude": Tag([63, 31, 30]),
        "GPS GPSLongitudeRef": Tag(["W"]),
        "GPS GPSMapDatum": Tag(["WGS-84"]),
        "GPS GPSAltitude": Tag([172]),
        "GPS GPSAltitudeRef": Tag([0]),
    }
    monkeypatch.setitem(sys.modules, "exifread", SimpleNamespace(process_file=lambda *_args, **_kwargs: tags))
    monkeypatch.setattr(geo, "_xmp_values", lambda _path: {"absolute_altitude_m": 172.2})
    fix = geo.extract_geo_fix(image)
    assert fix.latitude < 0 and fix.longitude < 0 and fix.altitude_m == pytest.approx(172.2)

    monkeypatch.setattr(geo, "_xmp_values", lambda _path: {"absolute_altitude_m": 250.0})
    with pytest.raises(geo.GeoreferenceError) as disagreement:
        geo.extract_geo_fix(image)
    assert disagreement.value.code == "altitude_inconsistent"

    tags.pop("GPS GPSAltitude")
    monkeypatch.setattr(geo, "_xmp_values", lambda _path: {})
    with pytest.raises(geo.GeoreferenceError) as missing:
        geo.extract_geo_fix(image)
    assert missing.value.code == "absolute_altitude_missing"


def test_utm_plausibility_and_gps_footprint_overlap_reject_metadata_only_stamp() -> None:
    expected = [441_900.0, 9_111_000.0, 442_250.0, 9_111_320.0]
    valid = geo.validate_global_footprint(
        [441_850.0, 9_110_950.0, 442_300.0, 9_111_370.0],
        expected,
        epsg=32720,
        expected_accuracy_m=5.0,
    )
    assert valid["status"] == "passed"

    local_with_epsg = geo.validate_global_footprint(
        [-330.0, -35.0, 80.0, 370.0],
        expected,
        epsg=32720,
        expected_accuracy_m=5.0,
    )
    assert local_with_epsg["status"] == "failed"
    assert local_with_epsg["plausible_utm"]["plausible"] is False


def test_independent_basemap_check_has_honest_observability_and_accuracy_gate() -> None:
    unavailable = geo.validate_independent_checkpoints([], [], expected_accuracy_m=3.0)
    assert unavailable["status"] == "not_independently_verified"

    passed = geo.validate_independent_checkpoints(
        [[442_000.0, 9_111_000.0], [442_100.0, 9_111_100.0]],
        [[442_001.0, 9_111_000.5], [442_101.5, 9_111_100.5]],
        expected_accuracy_m=3.0,
    )
    assert passed["status"] == "passed" and passed["independent"] is True

    failed = geo.validate_independent_checkpoints(
        [[442_000.0, 9_111_000.0]],
        [[442_020.0, 9_111_000.0]],
        expected_accuracy_m=3.0,
    )
    assert failed["status"] == "failed"


def test_vertical_frame_classification_consumer_vs_survey(tmp_path: Path) -> None:
    controls, _ = _synthetic_controls()
    solution = geo.estimate_similarity_3d(controls)
    centered = geo.center_georeference(solution)
    report = json.loads(
        geo.write_georeference_report(centered, tmp_path / "a.json").read_text()
    )
    block = report["vertical_reference"]
    assert block["frame"] == "camera_reported_unverified"  # 2 m accuracy fixtures
    assert block["egm2008_geoid_undulation_m"] is None  # no gdal_bin supplied

    rtk_controls = [
        geo.GeolocationControl(
            name=c.name, source_xyz=c.source_xyz, target_xyz=c.target_xyz,
            latitude=c.latitude, longitude=c.longitude,
            horizontal_accuracy_m=0.011, vertical_accuracy_m=0.021,
            altitude_source="rtk", vertical_reference="ellipsoidal", crs=c.crs,
        )
        for c in controls
    ]
    rtk_solution = geo.estimate_similarity_3d(rtk_controls)
    rtk_centered = geo.center_georeference(rtk_solution)
    rtk_report = json.loads(
        geo.write_georeference_report(rtk_centered, tmp_path / "b.json").read_text()
    )
    assert rtk_report["vertical_reference"]["frame"] == "wgs84_ellipsoidal_verified_rtk"


def test_undulation_helper_is_advisory_on_missing_tooling(tmp_path: Path) -> None:
    assert geo._egm2008_undulation_m(-8.04, -63.52, tmp_path) is None
