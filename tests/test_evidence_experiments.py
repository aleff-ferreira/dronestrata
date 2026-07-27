# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import pytest

from dronestrata.evidence.experiments import (
    filter_fusion_cfg,
    filter_images_txt,
    identify_strips,
    summarize_variance_floor,
)


def _lawnmower_track() -> list[dict[str, object]]:
    points = []
    index = 0
    for leg in range(3):
        y = leg * 30.0
        xs = range(0, 100, 10) if leg % 2 == 0 else range(90, -10, -10)
        for x in xs:
            points.append({"name": f"IMG_{index:04d}.JPG", "x": float(x), "y": y})
            index += 1
    return points


def test_identify_strips_splits_lawnmower_legs_and_keeps_order() -> None:
    strips = identify_strips(_lawnmower_track())
    assert len(strips) == 3
    assert strips[0]["strip_id"] == "strip-01"
    assert strips[0]["photo_count"] == 10
    assert strips[0]["image_names"][0] == "IMG_0000.JPG"
    assert strips[1]["image_names"][0].endswith("0010.JPG")
    names = [name for strip in strips for name in strip["image_names"]]
    assert len(names) == len(set(names)) == 30


def test_identify_strips_ignores_tiny_fragments_and_stationary_points() -> None:
    track = [{"name": "A.JPG", "x": 0.0, "y": 0.0}, {"name": "B.JPG", "x": 0.1, "y": 0.0}]
    assert identify_strips(track) == []


def test_filter_fusion_cfg_removes_only_excluded_and_refuses_empty() -> None:
    text = "a.jpg\nb.jpg\nc.jpg\n"
    assert filter_fusion_cfg(text, ["b.jpg"]) == "a.jpg\nc.jpg\n"
    with pytest.raises(ValueError, match="every fusion input"):
        filter_fusion_cfg(text, ["a.jpg", "b.jpg", "c.jpg"])


def test_filter_images_txt_drops_two_line_records_by_name() -> None:
    text = (
        "# comment\n"
        "1 0.1 0.2 0.3 0.4 1.0 2.0 3.0 1 keep.jpg\n"
        "10 20 -1\n"
        "2 0.1 0.2 0.3 0.4 1.0 2.0 3.0 1 drop.jpg\n"
        "30 40 -1\n"
    )
    filtered = filter_images_txt(text, ["drop.jpg"])
    assert "keep.jpg" in filtered and "drop.jpg" not in filtered
    assert "30 40 -1" not in filtered and "10 20 -1" in filtered
    assert filtered.startswith("# comment")


def _repeat_record(support: float, p90: float, windows: list[tuple[int, float]]) -> dict:
    return {
        "experiment_type": "repeat",
        "status": "completed",
        "qa_summary": {
            "raw_support_fraction": support,
            "bounded_support_fraction": support + 0.2,
            "local_displacement_p90_m": p90,
            "local_displacement_coverage_penalized_p90_m": p90 + 1.0,
            "valid_rgb_fraction_within_expected_footprint": 0.9,
            "windows": [{"index": i, "magnitude_m": m} for i, m in windows],
        },
    }


def test_variance_floor_reports_spread_and_per_window_stats() -> None:
    records = [
        _repeat_record(0.69, 0.80, [(0, 0.5), (1, 1.0)]),
        _repeat_record(0.71, 0.84, [(0, 0.7), (1, 1.0)]),
        _repeat_record(0.70, 0.82, [(0, 0.6), (1, 1.1)]),
        {"experiment_type": "fusion_drop", "status": "completed", "qa_summary": {"raw_support_fraction": 0.2}},
    ]
    floor = summarize_variance_floor(records)
    assert floor["repeat_count"] == 3
    raw = floor["metrics"]["raw_support_fraction"]
    assert raw["count"] == 3
    assert raw["spread"] == pytest.approx(0.02)
    per_window = floor["per_window_magnitude_spread_m"]
    assert per_window["window_count"] == 2
    assert per_window["maximum"] == pytest.approx(0.2)


def test_variance_floor_flags_insufficient_repeats() -> None:
    floor = summarize_variance_floor([_repeat_record(0.7, 0.8, [])])
    assert floor["metrics"]["raw_support_fraction"]["status"] == "insufficient_repeats"
