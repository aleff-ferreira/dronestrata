# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageFilter

from dronestrata import colmap_engine, photo_preflight
from dronestrata.app_server import _map_georeference_preflight
from dronestrata.orthorectify import relative_evidence_confidence
from dronestrata.photo_map_engine import config_from_payload, inspect_photo_set, suggest_map_build


def _pattern(path: Path, seed: int, *, blurred: bool = False) -> None:
    rng = np.random.default_rng(seed)
    values = rng.integers(30, 225, size=(180, 240, 3), dtype=np.uint8)
    image = Image.fromarray(values, mode="RGB")
    if blurred:
        image = image.filter(ImageFilter.GaussianBlur(radius=7))
    image.save(path, quality=94)


def test_preflight_finds_only_verified_duplicate_for_safe_exclusion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(photo_preflight, "OP_LOG_DIR", tmp_path / "ops")
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        _pattern(photos / f"IMG_{index:04d}.JPG", index)
    shutil.copyfile(photos / "IMG_0000.JPG", photos / "IMG_0003.JPG")
    names = sorted(path.name for path in photos.iterdir())

    first = photo_preflight.assess_photo_set(photos, names)
    second = photo_preflight.assess_photo_set(photos, names)

    assert first["schema"] == "dronestrata.photo-preflight/v1"
    assert first["summary"]["exact_duplicate_count"] == 1
    assert first["recommended_exclusions"] == ["IMG_0003.JPG"]
    assert first["summary"]["usable_count"] == 3
    assert first["status"] == "needs_review"
    assert second["cache_hit"] is True


def test_selected_photo_view_is_incremental_and_bound_to_source_identity(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(photo_preflight, "OP_LOG_DIR", tmp_path / "ops")
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(4):
        _pattern(photos / f"IMG_{index:04d}.JPG", index)
    names = sorted(path.name for path in photos.iterdir())
    signature = photo_preflight.photo_set_signature(photos, names)

    created = photo_preflight.prepare_selected_photo_set(
        photos,
        ["IMG_0002.JPG"],
        expected_signature=signature,
    )
    reused = photo_preflight.prepare_selected_photo_set(
        photos,
        ["IMG_0002.JPG"],
        expected_signature=signature,
    )

    selected = Path(created["effective_path"])
    assert created["included_count"] == 3
    assert created["excluded_images"] == ["IMG_0002.JPG"]
    assert not (selected / "IMG_0002.JPG").exists()
    assert all((selected / name).samefile(photos / name) for name in created["included_images"])
    assert reused["cache_hit"] is True

    _pattern(photos / "IMG_0003.JPG", 99)
    with pytest.raises(ValueError, match="changed after inspection"):
        photo_preflight.prepare_selected_photo_set(
            photos,
            ["IMG_0002.JPG"],
            expected_signature=signature,
        )


def test_flight_relative_sharpness_flags_an_outlier_without_unsafe_removal(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(photo_preflight, "OP_LOG_DIR", tmp_path / "ops")
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(7):
        _pattern(photos / f"IMG_{index:04d}.JPG", index, blurred=index == 6)

    result = photo_preflight.assess_photo_set(photos, sorted(path.name for path in photos.iterdir()))

    sharpness = next(item for item in result["findings"] if item["code"] == "image_sharpness")
    assert "IMG_0006.JPG" in sharpness["files"]
    assert "IMG_0006.JPG" not in result["recommended_exclusions"]
    assert result["thresholds"]["method"] == "flight_relative_robust_thresholds"


def test_inspection_suggestion_carries_reversible_selection_provenance(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(photo_preflight, "OP_LOG_DIR", tmp_path / "ops")
    for index in range(3):
        _pattern(tmp_path / f"IMG_{index:04d}.JPG", index)
    shutil.copyfile(tmp_path / "IMG_0000.JPG", tmp_path / "IMG_0003.JPG")

    inspection = inspect_photo_set(tmp_path)
    suggestion = suggest_map_build(inspection)
    keep_all = config_from_payload({"photo_selection_policy": "keep_all"}, inspection)

    assert inspection.photo_quality["summary"]["exact_duplicate_count"] == 1
    assert suggestion.excluded_images == ["IMG_0003.JPG"]
    assert suggestion.photo_preflight_signature == inspection.photo_quality["signature"]
    assert keep_all.photo_selection_policy == "keep_all"
    assert keep_all.excluded_images == ["IMG_0003.JPG"]
    with pytest.raises(ValueError, match="direct photo filenames"):
        config_from_payload({"excluded_images": ["../outside.JPG"]}, inspection)


def test_relative_confidence_preserves_nodata_and_penalizes_fill_and_disagreement() -> None:
    valid = np.ones((1, 6), dtype=bool)
    valid[0, 0] = False
    overlap = np.asarray([[0, 1, 2, 3, 2, 3]], dtype=np.uint8)
    raw = np.ones((1, 6), dtype=bool)
    raw[0, 5] = False
    bounded = np.ones((1, 6), dtype=bool)
    difference = np.asarray([[0, 0, 0, 0, 80, 0]], dtype=np.float32)

    result = relative_evidence_confidence(
        valid,
        overlap,
        raw,
        bounded,
        multiview_difference=difference,
    )

    assert result.tolist() == [[0, 48, 70, 84, 40, 55]]
    assert result.dtype == np.uint8


def test_utm_preflight_blocks_missing_3d_gps_but_preserves_explicit_alternatives() -> None:
    inspection = SimpleNamespace(photo_quality={
        "summary": {"complete_3d_gps_count": 2},
        "georeference": {"utm_epsg": None, "utm_epsg_candidates": [], "issue_counts": {"absolute_altitude_missing": 4}},
    })

    blocked = _map_georeference_preflight(
        SimpleNamespace(georef_mode="exif", require_utm=True, gcp_def=None, gcp_meas=None),
        inspection,
    )
    diagnostic = _map_georeference_preflight(
        SimpleNamespace(georef_mode="none", require_utm=False, gcp_def=None, gcp_meas=None),
        inspection,
    )

    assert blocked["ok"] is False
    assert blocked["status"] == "insufficient_3d_controls"
    assert blocked["measured"]["complete_3d_gps_count"] == 2
    assert diagnostic["ok"] is True
    assert diagnostic["status"] == "unreferenced_diagnostic_allowed"


def test_colmap_mixed_dimensions_receive_independent_shared_calibrations(tmp_path: Path) -> None:
    images = tmp_path / "images"
    qa = tmp_path / "QA"
    images.mkdir()
    qa.mkdir()
    Image.new("RGB", (240, 180), (30, 80, 120)).save(images / "A.JPG")
    Image.new("RGB", (240, 180), (31, 81, 121)).save(images / "B.JPG")
    Image.new("RGB", (180, 240), (32, 82, 122)).save(images / "C.JPG")
    Image.new("RGB", (180, 240), (33, 83, 123)).save(images / "D.JPG")

    groups = colmap_engine._camera_calibration_groups(images, ["A.JPG", "B.JPG", "C.JPG", "D.JPG"])
    lists = colmap_engine._write_camera_group_lists(qa, groups)
    commands = [
        colmap_engine._feature_extractor_command(
            "colmap",
            tmp_path / "db.db",
            images,
            tiepoint_profile="standard",
            image_list_path=path,
        )
        for path in lists
    ]

    assert [group["image_count"] for group in groups] == [2, 2]
    assert len(lists) == 2
    assert all("--image_list_path" in command for command in commands)
    assert sorted(line for path in lists for line in Path(path).read_text(encoding="utf-8").splitlines()) == ["A.JPG", "B.JPG", "C.JPG", "D.JPG"]


def test_ui_exposes_preflight_evidence_selection_override_and_confidence_artifact() -> None:
    root = Path(__file__).resolve().parents[1]
    index = (root / "dronestrata" / "web" / "index.html").read_text(encoding="utf-8")
    script = (root / "dronestrata" / "web" / "app.js").read_text(encoding="utf-8")

    for identifier in ("qualityReadiness", "qualitySignals", "qualityFindings", "photo_selection_policy"):
        assert identifier in index + script
    assert "Keep every readable photo" in index
    assert "relative reconstruction evidence" in script.lower()
    assert 'lower === "confidence.tif"' in script
