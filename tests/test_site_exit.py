# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from dronestrata.site_exit import (
    derive_verdict,
    parse_quick_model_images,
    select_risk_photos,
)


IMAGES_TXT = """# comments
1 0.1 0.2 0.3 0.4 1 2 3 1 a.jpg
10 20 5 30 40 -1 50 60 7
2 0.1 0.2 0.3 0.4 1 2 3 1 b.jpg
10 20 -1 30 40 -1
"""


def test_parse_quick_model_counts_only_triangulated_points() -> None:
    observations = parse_quick_model_images(IMAGES_TXT)
    assert observations == {"a.jpg": 2, "b.jpg": 0}


def test_risk_selection_flags_unregistered_and_weak_ties() -> None:
    names = [f"p{i}.jpg" for i in range(10)]
    observations = {name: 400 for name in names[:8]}
    observations[names[7]] = 40
    risk = select_risk_photos(photo_names=names, observations=observations)
    assert set(risk["unregistered"]) == {names[8], names[9]}
    assert risk["weakly_tied"] == [names[7]]


def test_verdict_insufficient_on_gaps_or_mass_registration_failure() -> None:
    verdict = derive_verdict(
        photo_count=100, unreadable=0, capture_gap_count=2,
        risk={"unregistered": [], "weakly_tied": []}, quick_sparse_ran=True,
    )
    assert verdict["status"] == "insufficient"
    verdict = derive_verdict(
        photo_count=100, unreadable=0, capture_gap_count=0,
        risk={"unregistered": [f"x{i}" for i in range(10)], "weakly_tied": []},
        quick_sparse_ran=True,
    )
    assert verdict["status"] == "insufficient"


def test_verdict_review_on_weak_ties_and_sufficient_when_clean() -> None:
    verdict = derive_verdict(
        photo_count=100, unreadable=0, capture_gap_count=0,
        risk={"unregistered": [], "weakly_tied": ["a.jpg"]}, quick_sparse_ran=True,
    )
    assert verdict["status"] == "review"
    codes = [finding["code"] for finding in verdict["findings"]]
    assert "weak_tie_geometry" in codes
    verdict = derive_verdict(
        photo_count=100, unreadable=0, capture_gap_count=0,
        risk={"unregistered": [], "weakly_tied": []}, quick_sparse_ran=True,
    )
    assert verdict["status"] == "sufficient"


def test_missing_quick_sparse_downgrades_to_review_never_silent() -> None:
    verdict = derive_verdict(
        photo_count=100, unreadable=0, capture_gap_count=0,
        risk={}, quick_sparse_ran=False,
    )
    assert verdict["status"] == "review"
    assert verdict["findings"][0]["code"] == "quick_sparse_unavailable"
