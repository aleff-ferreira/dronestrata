# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import pytest

from mission_planner.analyzer import inspect_kmz


def test_user_golden_samples_when_present() -> None:
    samples = sorted(Path("samples").glob("*.kmz"))
    if not samples:
        pytest.skip("No user-supplied DJI Fly golden KMZ samples are present.")
    for sample in samples:
        report = inspect_kmz(sample)
        assert report.has_template
        assert report.has_waylines
        assert "droneEnumValue" in report.classification
