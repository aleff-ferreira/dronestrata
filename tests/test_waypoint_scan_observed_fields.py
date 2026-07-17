# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import io
import zipfile

from mission_planner.dji_fly_install import _kmz_stats


def test_kmz_stats_accepts_dji_fly_waypoint_gimbal_pitch_field() -> None:
    waylines = b"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.uav.com/wpmz/1.0.2">
  <Document>
    <Folder>
      <Placemark>
        <Point><coordinates>-105.0,40.0</coordinates></Point>
        <wpml:index>0</wpml:index>
        <wpml:executeHeight>100</wpml:executeHeight>
        <wpml:waypointSpeed>7</wpml:waypointSpeed>
        <wpml:waypointGimbalHeadingParam>
          <wpml:waypointGimbalPitchAngle>-90</wpml:waypointGimbalPitchAngle>
        </wpml:waypointGimbalHeadingParam>
        <wpml:action><wpml:actionActuatorFunc>takePhoto</wpml:actionActuatorFunc></wpml:action>
      </Placemark>
    </Folder>
  </Document>
</kml>"""
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as zf:
        zf.writestr("wpmz/template.kml", b"<kml/>")
        zf.writestr("wpmz/waylines.wpml", waylines)

    stats = _kmz_stats(raw.getvalue())

    assert stats["waypoint_count"] == 1
    assert stats["take_photo_count"] == 1
    assert stats["gimbal_pitch_deg"] == [-90.0]
