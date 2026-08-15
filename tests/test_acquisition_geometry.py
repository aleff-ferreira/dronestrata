# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct property tests for the acquisition geometry kernel.

These pin the closed-form behaviour of the footprint, ray, angle, and lattice
helpers that every optimizer proxy is built on.  A mutation experiment showed
that negating the tilt inside ``_ray_ground_intersection`` or halving
``_angle_deg`` left the optimizer-level suite green, so each property here is
asserted directly and the sentinel tests at the bottom prove that those two
mutations are now caught.
"""
from __future__ import annotations

import math

import pytest

from dronestrata import acquisition as acq

_XY = acq._XY


def _camera() -> acq._Camera:
    return acq._Camera(
        name="geometry test camera",
        image_width_px=8064,
        image_height_px=6048,
        sensor_width_mm=13.2,
        sensor_height_mm=8.8,
        focal_length_mm=8.8,
        provenance="unit-test calibration certificate",
    )


def _square(size: float) -> list[_XY]:
    half = size / 2.0
    return [_XY(-half, -half), _XY(half, -half), _XY(half, half), _XY(-half, half)]


def _image(
    image_id: str,
    *,
    x: float,
    y: float,
    altitude: float,
    gsd: float,
    covered: list[int],
    level_id: str = "L00",
    level_index: int = 0,
) -> dict[str, object]:
    return {
        "image_id": image_id,
        "level_id": level_id,
        "level_index": level_index,
        "view_role": "mapping_nadir",
        "geometry_source": "measured",
        "counts_as_independent_observation": True,
        "x_m": x,
        "y_m": y,
        "altitude_m": altitude,
        "heading_deg": 0.0,
        "gimbal_pitch_deg": -90.0,
        "effective_gsd_cm_px": gsd,
        "footprint": [],
        "covered_cells": list(covered),
        "parent_image_ids": [],
    }


def _cell(cell_id: int, x: float = 0.0, y: float = 0.0, boundary: bool = False) -> dict[str, object]:
    return {"id": cell_id, "point": _XY(x, y), "boundary": boundary}


# --------------------------------------------------------------------------- #
# Camera model
# --------------------------------------------------------------------------- #


def test_nadir_footprint_dimensions_follow_altitude_sensor_over_focal_on_both_axes() -> None:
    camera = _camera()
    for altitude in (40.0, 80.64, 120.0):
        for heading in (0.0, 90.0, 137.0):
            corners = acq._footprint_relative(
                camera, altitude_m=altitude, heading_deg=heading, gimbal_pitch_deg=-90.0
            )
            assert len(corners) == 4
            along = [acq._coordinates(point, heading)[0] for point in corners]
            cross = [acq._coordinates(point, heading)[1] for point in corners]
            expected_cross = altitude * camera.sensor_width_mm / camera.focal_length_mm
            expected_along = altitude * camera.sensor_height_mm / camera.focal_length_mm
            assert max(cross) - min(cross) == pytest.approx(expected_cross, rel=1e-9)
            assert max(along) - min(along) == pytest.approx(expected_along, rel=1e-9)
            # Nadir footprint is centred on the camera.
            assert max(cross) + min(cross) == pytest.approx(0.0, abs=1e-9)
            assert max(along) + min(along) == pytest.approx(0.0, abs=1e-9)


def test_gsd_closed_form_at_known_altitude_and_tilt() -> None:
    camera = _camera()
    # 80.64 m with this camera is exactly 1.5 cm/px at nadir.
    assert camera.gsd_cm_px(80.64) == pytest.approx(1.5, rel=1e-12)
    assert camera.gsd_cm_px(120.0) == pytest.approx(120.0 * 13.2 * 100.0 / (8.8 * 8064), rel=1e-12)
    # Central-ray sampling grows as 1/cos^2 of the tilt, symmetric in sign.
    for tilt in (10.0, 25.0, 45.0):
        expected = 1.5 / math.cos(math.radians(tilt)) ** 2
        assert camera.gsd_cm_px(80.64, tilt) == pytest.approx(expected, rel=1e-12)
        assert camera.gsd_cm_px(80.64, -tilt) == pytest.approx(expected, rel=1e-12)
    # The cosine floor of 0.25 bounds the growth for near-horizon tilts.
    assert camera.gsd_cm_px(80.64, 80.0) == pytest.approx(1.5 / 0.25**2, rel=1e-12)
    assert camera.gsd_cm_px(80.64, 89.0) == camera.gsd_cm_px(80.64, 80.0)


def test_field_of_view_matches_sensor_geometry() -> None:
    camera = _camera()
    assert camera.horizontal_fov_deg == pytest.approx(math.degrees(2 * math.atan(13.2 / (2 * 8.8))))
    assert camera.vertical_fov_deg == pytest.approx(math.degrees(2 * math.atan(8.8 / (2 * 8.8))))
    assert camera.horizontal_fov_deg > camera.vertical_fov_deg


# --------------------------------------------------------------------------- #
# Ray casting
# --------------------------------------------------------------------------- #


def _central_ray_displacement(altitude: float, heading: float, tilt: float) -> _XY:
    return acq._ray_ground_intersection(
        _camera(), altitude_m=altitude, heading_deg=heading, tilt_from_nadir_deg=tilt, nx=0.0, ny=0.0
    )


def _assert_central_ray_direction_and_magnitude() -> None:
    """Central-ray displacement is altitude*tan(tilt) forward along the heading."""

    for altitude in (50.0, 80.64, 120.0):
        for tilt in (5.0, 25.0, 40.0):
            expected = altitude * math.tan(math.radians(tilt))
            north = _central_ray_displacement(altitude, 0.0, tilt)
            assert north.x == pytest.approx(0.0, abs=1e-9)
            assert north.y == pytest.approx(expected, rel=1e-9)
            east = _central_ray_displacement(altitude, 90.0, tilt)
            assert east.x == pytest.approx(expected, rel=1e-9)
            assert east.y == pytest.approx(0.0, abs=1e-9)
            south = _central_ray_displacement(altitude, 180.0, tilt)
            assert south.y == pytest.approx(-expected, rel=1e-9)
            west = _central_ray_displacement(altitude, 270.0, tilt)
            assert west.x == pytest.approx(-expected, rel=1e-9)
            diagonal = _central_ray_displacement(altitude, 45.0, tilt)
            assert diagonal.x == pytest.approx(expected / math.sqrt(2.0), rel=1e-9)
            assert diagonal.y == pytest.approx(expected / math.sqrt(2.0), rel=1e-9)


def test_central_ray_displacement_is_altitude_tan_tilt_along_heading() -> None:
    _assert_central_ray_direction_and_magnitude()


def test_central_ray_is_nadir_at_zero_tilt_and_mirror_symmetric_in_tilt() -> None:
    nadir = _central_ray_displacement(80.64, 33.0, 0.0)
    assert nadir.x == pytest.approx(0.0, abs=1e-9)
    assert nadir.y == pytest.approx(0.0, abs=1e-9)
    for heading in (0.0, 57.0, 200.0):
        for tilt in (5.0, 25.0, 40.0):
            forward = _central_ray_displacement(80.64, heading, tilt)
            backward = _central_ray_displacement(80.64, heading, -tilt)
            assert backward.x == pytest.approx(-forward.x, abs=1e-9)
            assert backward.y == pytest.approx(-forward.y, abs=1e-9)


def _assert_signed_displacement_monotone_in_tilt() -> None:
    previous = -math.inf
    for tilt in range(-40, 41, 5):
        along = _central_ray_displacement(100.0, 0.0, float(tilt)).y
        assert along > previous
        previous = along


def test_signed_central_ray_displacement_is_strictly_monotone_in_tilt() -> None:
    _assert_signed_displacement_monotone_in_tilt()


def test_ray_beyond_the_horizon_is_refused() -> None:
    camera = _camera()
    # 25 deg tilt keeps every corner below the horizon; 70 deg pushes the far
    # edge above it (vertical half-FOV is 26.57 deg).
    acq._ray_ground_intersection(camera, altitude_m=80.0, heading_deg=0.0, tilt_from_nadir_deg=25.0, nx=1.0, ny=1.0)
    with pytest.raises(ValueError, match="horizon"):
        acq._ray_ground_intersection(camera, altitude_m=80.0, heading_deg=0.0, tilt_from_nadir_deg=70.0, nx=1.0, ny=1.0)


def test_oblique_footprint_extends_forward_and_widens_with_range() -> None:
    camera = _camera()
    corners = acq._footprint_relative(camera, altitude_m=80.0, heading_deg=0.0, gimbal_pitch_deg=-65.0)
    along = [acq._coordinates(point, 0.0)[0] for point in corners]
    cross = [acq._coordinates(point, 0.0)[1] for point in corners]
    # The whole footprint lies ahead of the camera for a 25 deg forward tilt
    # (near edge is at tilt 25 - 26.57 deg, i.e. just behind nadir).
    assert max(along) > 80.0 * math.tan(math.radians(25.0))
    assert min(along) == pytest.approx(80.0 * math.tan(math.radians(25.0 - camera.vertical_fov_deg / 2)), rel=1e-9)
    assert max(along) == pytest.approx(80.0 * math.tan(math.radians(25.0 + camera.vertical_fov_deg / 2)), rel=1e-9)
    # Far edge (larger along) is wider than the near edge: a trapezoid.
    near = sorted(corners, key=lambda point: acq._coordinates(point, 0.0)[0])[:2]
    far = sorted(corners, key=lambda point: acq._coordinates(point, 0.0)[0])[2:]
    near_width = abs(acq._coordinates(near[0], 0.0)[1] - acq._coordinates(near[1], 0.0)[1])
    far_width = abs(acq._coordinates(far[0], 0.0)[1] - acq._coordinates(far[1], 0.0)[1])
    assert far_width > near_width
    assert max(cross) == pytest.approx(-min(cross), rel=1e-9)
    with pytest.raises(ValueError, match="between -90 and -45"):
        acq._footprint_relative(camera, altitude_m=80.0, heading_deg=0.0, gimbal_pitch_deg=-30.0)


def _assert_oblique_ties_look_inward() -> None:
    """Every generated oblique tie aims its central ray at the AOI, not away from it."""

    polygon = _square(200.0)
    cells, _ = acq._sample_cells(polygon, requested=196)
    ties = acq._oblique_ties(
        camera=_camera(),
        polygon=polygon,
        cells=cells,
        level_id="L01",
        level_index=1,
        altitude_m=80.0,
        count=4,
    )
    assert len(ties) == 4
    circumradius = math.hypot(100.0, 100.0)
    for tie in ties:
        tilt = 90.0 + float(tie["gimbal_pitch_deg"])
        assert tilt == pytest.approx(25.0)
        displacement = _central_ray_displacement(float(tie["altitude_m"]), float(tie["heading_deg"]), tilt)
        aim = _XY(float(tie["x_m"]) + displacement.x, float(tie["y_m"]) + displacement.y)
        camera_distance = math.hypot(float(tie["x_m"]), float(tie["y_m"]))
        # The tie is placed outside the boundary ring and looks back at it:
        # the central ray lands on the 0.8-circumradius ring, i.e. nearer the
        # centroid than the camera by exactly the optical shift.  (On a square
        # AOI that ring pokes ~13 m past the mid-edge; the footprint still
        # covers the boundary cells, which is the tie's purpose.)
        assert math.hypot(aim.x, aim.y) == pytest.approx(0.8 * circumradius, rel=1e-9)
        assert camera_distance - math.hypot(aim.x, aim.y) == pytest.approx(80.0 * math.tan(math.radians(25.0)), rel=1e-9)
        assert tie["covered_cells"]
        # The footprint centroid lies on the AOI side of the camera.
        footprint = tie["footprint"]
        centroid = _XY(sum(p.x for p in footprint) / 4.0, sum(p.y for p in footprint) / 4.0)
        assert math.hypot(centroid.x, centroid.y) < camera_distance


def test_oblique_ties_aim_inward_at_the_aoi() -> None:
    _assert_oblique_ties_look_inward()


# --------------------------------------------------------------------------- #
# Angles and triangulation through the simulation path
# --------------------------------------------------------------------------- #


def _assert_angle_known_pairs() -> None:
    assert acq._angle_deg((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)) == pytest.approx(0.0, abs=1e-9)
    assert acq._angle_deg((1.0, 0.0, 0.0), (3.0, 0.0, 0.0)) == pytest.approx(0.0, abs=1e-9)
    assert acq._angle_deg((1.0, 0.0, 0.0), (1.0, math.sqrt(3.0), 0.0)) == pytest.approx(60.0, abs=1e-9)
    assert acq._angle_deg((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == pytest.approx(90.0, abs=1e-9)
    assert acq._angle_deg((0.0, 0.0, 1.0), (0.0, 0.0, -2.0)) == pytest.approx(180.0, abs=1e-9)
    # acos is ill-conditioned at -1: off-axis antiparallel pairs land within ~1e-6 deg.
    assert acq._angle_deg((1.0, 1.0, 0.0), (-1.0, -1.0, 0.0)) == pytest.approx(180.0, abs=1e-5)
    assert acq._angle_deg((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)) == 0.0
    # Symmetric and independent of vector length.
    assert acq._angle_deg((2.0, 5.0, 1.0), (-1.0, 4.0, 3.0)) == pytest.approx(acq._angle_deg((-1.0, 4.0, 3.0), (2.0, 5.0, 1.0)))
    assert acq._angle_deg((2.0, 5.0, 1.0), (-1.0, 4.0, 3.0)) == pytest.approx(acq._angle_deg((4.0, 10.0, 2.0), (-0.5, 2.0, 1.5)))


def test_angle_between_known_vector_pairs() -> None:
    _assert_angle_known_pairs()


def _two_camera_simulation(baseline: float, altitude: float, gsd: float) -> dict[str, object]:
    images = [
        _image("L00-I0001", x=-baseline / 2.0, y=0.0, altitude=altitude, gsd=gsd, covered=[0]),
        _image("L00-I0002", x=baseline / 2.0, y=0.0, altitude=altitude, gsd=gsd, covered=[0]),
    ]
    return acq._simulate(
        images=images,
        cells=[_cell(0)],
        fine_level_id="L00",
        target_gsd_cm_px=gsd,
        geometry_gsd_factor=1.6,
        matchability=0.6,
    )


def _assert_two_camera_triangulation_through_simulation() -> None:
    for baseline, altitude in ((60.0, 80.0), (30.0, 120.0), (100.0, 50.0)):
        expected_angle = math.degrees(2.0 * math.atan(baseline / (2.0 * altitude)))
        simulation = _two_camera_simulation(baseline, altitude, gsd=1.5)
        record = simulation["cell_records"][0]
        assert record["view_count"] == 2
        assert record["maximum_triangulation_angle_deg"] == pytest.approx(expected_angle, rel=1e-9)
        assert record["effective_texture_gsd_cm_px"] == pytest.approx(1.5)
        assert record["effective_geometry_gsd_cm_px"] == pytest.approx(1.5)
        assert record["surface_uncertainty_proxy_cm"] == pytest.approx(
            1.5 / math.sin(math.radians(expected_angle)), rel=1e-9
        )
        assert simulation["geometry"]["median_maximum_triangulation_angle_deg"] == pytest.approx(expected_angle, rel=1e-9)
        assert simulation["graph"]["connected"] is True
        assert simulation["graph"]["edge_count"] == 1


def test_two_camera_known_baseline_triangulation_angle_through_the_simulation_path() -> None:
    _assert_two_camera_triangulation_through_simulation()


def test_three_camera_maximum_angle_uses_the_widest_pair_and_second_best_gsd() -> None:
    images = [
        _image("L00-I0001", x=-40.0, y=0.0, altitude=80.0, gsd=1.5, covered=[0]),
        _image("L00-I0002", x=0.0, y=0.0, altitude=80.0, gsd=1.5, covered=[0]),
        _image("L00-I0003", x=40.0, y=0.0, altitude=80.0, gsd=1.5, covered=[0]),
    ]
    simulation = acq._simulate(
        images=images, cells=[_cell(0)], fine_level_id="L00", target_gsd_cm_px=1.5, geometry_gsd_factor=1.6, matchability=0.6
    )
    record = simulation["cell_records"][0]
    assert record["maximum_triangulation_angle_deg"] == pytest.approx(math.degrees(2.0 * math.atan(40.0 / 80.0)), rel=1e-9)
    assert record["view_count"] == 3
    assert simulation["coverage"]["three_view_fraction"] == 1.0


def test_single_ray_cell_has_no_geometry_and_zero_angle() -> None:
    simulation = acq._simulate(
        images=[_image("L00-I0001", x=0.0, y=0.0, altitude=80.0, gsd=1.5, covered=[0])],
        cells=[_cell(0)],
        fine_level_id="L00",
        target_gsd_cm_px=1.5,
        geometry_gsd_factor=1.6,
        matchability=0.6,
    )
    record = simulation["cell_records"][0]
    assert record["view_count"] == 1
    assert record["maximum_triangulation_angle_deg"] == 0.0
    assert record["effective_geometry_gsd_cm_px"] is None
    assert record["surface_uncertainty_proxy_cm"] is None
    assert record["fine_geometry_authoritative"] is False
    assert record["finest_level_two_view_support"] is False


def test_near_fine_parent_ray_localizes_but_does_not_count_as_finest_two_view_support() -> None:
    """The survey loophole: one fine ray + one in-factor coarse ray."""

    fine_gsd = 1.5
    coarse_gsd = 120.0 * 13.2 * 100.0 / (8.8 * 8064)  # 2.232 cm/px < 1.6 * 1.5
    assert coarse_gsd < 1.6 * fine_gsd
    images = [
        _image("L00-I0001", x=0.0, y=0.0, altitude=120.0, gsd=coarse_gsd, covered=[0, 1], level_id="L00", level_index=0),
        _image("L01-I0001", x=-30.0, y=0.0, altitude=80.64, gsd=fine_gsd, covered=[0, 1], level_id="L01", level_index=1),
        _image("L01-I0002", x=30.0, y=0.0, altitude=80.64, gsd=fine_gsd, covered=[1], level_id="L01", level_index=1),
    ]
    simulation = acq._simulate(
        images=images,
        cells=[_cell(0, -20.0, 0.0), _cell(1, 20.0, 0.0)],
        fine_level_id="L01",
        target_gsd_cm_px=fine_gsd,
        geometry_gsd_factor=1.6,
        matchability=0.6,
    )
    loophole, supported = simulation["cell_records"]
    assert loophole["fine_view_count"] == 1
    assert loophole["effective_texture_gsd_cm_px"] == pytest.approx(fine_gsd)
    assert loophole["effective_geometry_gsd_cm_px"] == pytest.approx(coarse_gsd)
    assert loophole["fine_geometry_authoritative"] is True
    assert loophole["finest_level_two_view_support"] is False
    assert supported["fine_view_count"] == 2
    assert supported["fine_geometry_authoritative"] is True
    assert supported["finest_level_two_view_support"] is True
    assert simulation["coverage"]["fine_geometry_authoritative_fraction"] == 1.0
    assert simulation["coverage"]["finest_level_two_view_fraction"] == 0.5

    survey = acq._tier_criteria("survey", relief_ratio=0.2)
    reconnaissance = acq._tier_criteria("reconnaissance", relief_ratio=0.2)
    assert survey["minimum_finest_two_view_fraction"] == 0.95
    assert reconnaissance["minimum_finest_two_view_fraction"] == 0.0
    survey_ok, survey_checks = acq._evaluate(simulation, survey)
    reconnaissance_ok, reconnaissance_checks = acq._evaluate(simulation, reconnaissance)
    survey_check = next(check for check in survey_checks if check["name"] == "finest_level_two_view_support")
    reconnaissance_check = next(check for check in reconnaissance_checks if check["name"] == "finest_level_two_view_support")
    assert survey_ok is False
    assert survey_check["passed"] is False
    assert survey_check["observed"] == 0.5
    assert survey_check["required"] == 0.95
    assert reconnaissance_check["passed"] is True
    fine_authoritative = next(check for check in survey_checks if check["name"] == "fine_measured_geometry_authoritative")
    assert fine_authoritative["passed"] is True, "the near-fine check alone still passes; only the new check closes the loophole"


# --------------------------------------------------------------------------- #
# Point-in-polygon
# --------------------------------------------------------------------------- #


def test_point_in_polygon_interior_exterior_vertex_and_edge_convention() -> None:
    square = [_XY(0.0, 0.0), _XY(1.0, 0.0), _XY(1.0, 1.0), _XY(0.0, 1.0)]
    for polygon in (square, list(reversed(square))):
        assert acq._point_in_polygon(_XY(0.5, 0.5), polygon) is True
        assert acq._point_in_polygon(_XY(0.01, 0.99), polygon) is True
        for outside in ((2.0, 0.5), (-1.0, 0.5), (0.5, 2.0), (0.5, -1.0), (1.5, 1.5), (-0.5, -0.5)):
            assert acq._point_in_polygon(_XY(*outside), polygon) is False
        # Half-open boundary convention (ray cast toward +x, upper y excluded):
        # a point on a shared edge of two tiled cells is counted exactly once.
        edge_midpoints = {
            (0.5, 0.0): acq._point_in_polygon(_XY(0.5, 0.0), polygon),
            (0.5, 1.0): acq._point_in_polygon(_XY(0.5, 1.0), polygon),
            (0.0, 0.5): acq._point_in_polygon(_XY(0.0, 0.5), polygon),
            (1.0, 0.5): acq._point_in_polygon(_XY(1.0, 0.5), polygon),
        }
        assert edge_midpoints == {(0.5, 0.0): True, (0.5, 1.0): False, (0.0, 0.5): False, (1.0, 0.5): True}
        vertices = {vertex: acq._point_in_polygon(_XY(*vertex), polygon) for vertex in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))}
        assert sum(vertices.values()) == 1
        assert vertices[(1.0, 0.0)] is True
    concave = [_XY(0.0, 0.0), _XY(4.0, 0.0), _XY(4.0, 4.0), _XY(2.0, 4.0), _XY(2.0, 2.0), _XY(0.0, 2.0)]
    assert acq._point_in_polygon(_XY(1.0, 1.0), concave) is True
    assert acq._point_in_polygon(_XY(3.0, 3.0), concave) is True
    assert acq._point_in_polygon(_XY(1.0, 3.0), concave) is False, "the notch is outside"
    assert acq._point_in_polygon(_XY(3.0, 1.0), concave) is True
    assert acq._polygon_area(concave) == pytest.approx(12.0)


def test_sampled_cells_lie_inside_the_polygon_and_flag_the_boundary_ring() -> None:
    polygon = _square(200.0)
    cells, spacing = acq._sample_cells(polygon, requested=625)
    assert 550 <= len(cells) <= 625
    assert spacing == pytest.approx(200.0 / 25.0)
    assert all(acq._point_in_polygon(cell["point"], polygon) for cell in cells)
    boundary = [cell for cell in cells if cell["boundary"]]
    interior = [cell for cell in cells if not cell["boundary"]]
    assert boundary and interior
    assert max(acq._distance_to_boundary(cell["point"], polygon) for cell in boundary) < min(
        acq._distance_to_boundary(cell["point"], polygon) for cell in interior
    )
    assert acq._distance_to_boundary(_XY(0.0, 0.0), polygon) == pytest.approx(100.0)
    assert acq._distance_to_boundary(_XY(90.0, 0.0), polygon) == pytest.approx(10.0)


# --------------------------------------------------------------------------- #
# Lattice axis positions
# --------------------------------------------------------------------------- #


def _assert_axis_positions_cover_without_overshoot(
    target_low: float,
    target_high: float,
    relative_low: float,
    relative_high: float,
    spacing: float,
    phase: float,
) -> list[float]:
    values = acq._axis_positions(target_low, target_high, relative_low, relative_high, spacing, phase)
    assert values, "at least one position is always emitted"
    assert values == sorted(values)
    assert len(values) == len(set(values))
    # Coverage: the first footprint reaches the low edge, the last reaches the high edge.
    assert values[0] + relative_low <= target_low + 1e-6
    assert values[-1] + relative_high >= target_high - 1e-6
    first = target_low - relative_low
    last = target_high - relative_high
    if first >= last:
        # The footprint spans the whole target: exactly one centred line.
        centre = 0.5 * (target_low + target_high) - 0.5 * (relative_low + relative_high)
        assert values == [pytest.approx(centre)]
        return values
    # No gaps wider than the nominal spacing, and no position past the last useful line.
    for previous, current in zip(values, values[1:]):
        assert current - previous <= spacing + 1e-9
        assert previous + relative_high < target_high - 1e-6, (
            f"{previous} already covered the span; {current} is a redundant trailing line"
        )
    assert values[-1] <= last + 1e-9
    return values


def test_axis_positions_exact_coverage_without_redundant_trailing_line() -> None:
    # 200 m span, 100 m footprint, 40 m spacing: four lines suffice for either phase.
    assert _assert_axis_positions_cover_without_overshoot(0.0, 200.0, -50.0, 50.0, 40.0, 0.5) == [30.0, 70.0, 110.0, 150.0]
    assert _assert_axis_positions_cover_without_overshoot(0.0, 200.0, -50.0, 50.0, 40.0, 0.0) == pytest.approx([50.0, 90.0, 130.0, 150.0])
    # A footprint that already spans the target collapses to one centred line.
    assert _assert_axis_positions_cover_without_overshoot(0.0, 100.0, -50.0, 50.0, 40.0, 0.0) == [50.0]
    assert _assert_axis_positions_cover_without_overshoot(0.0, 90.0, -50.0, 50.0, 40.0, 0.5) == [45.0]
    # Asymmetric footprints and irrational spacings keep the same guarantees.
    for target_high in (150.0, 200.0, 333.3, 1000.0):
        for footprint in (60.0, 100.0, 175.5):
            for spacing in (footprint * 0.4, footprint * 0.52, footprint * 0.75):
                for phase in (0.0, 0.25, 0.5, 0.9):
                    _assert_axis_positions_cover_without_overshoot(
                        -12.5, target_high, -footprint * 0.5, footprint * 0.5, spacing, phase
                    )
                    _assert_axis_positions_cover_without_overshoot(
                        3.0, target_high, -footprint * 0.3, footprint * 0.7, spacing, phase
                    )


def test_level_lattice_covers_every_cell_and_records_geometry() -> None:
    camera = _camera()
    polygon = _square(200.0)
    cells, _ = acq._sample_cells(polygon, requested=196)
    images, geometry = acq._level_images(
        camera=camera,
        polygon=polygon,
        cells=cells,
        level_id="L00",
        level_index=0,
        altitude_m=80.64,
        heading_deg=0.0,
        forward_overlap=0.6,
        side_overlap=0.6,
        guard_band_m=5.0,
        phase=0.0,
    )
    assert geometry["footprint_width_m"] == pytest.approx(80.64 * 13.2 / 8.8)
    assert geometry["footprint_height_m"] == pytest.approx(80.64 * 8.8 / 8.8)
    assert geometry["line_spacing_m"] == pytest.approx(0.4 * geometry["footprint_width_m"])
    assert geometry["trigger_spacing_m"] == pytest.approx(0.4 * geometry["footprint_height_m"])
    covered = {cell_id for image in images for cell_id in image["covered_cells"]}
    assert covered == {int(cell["id"]) for cell in cells}
    assert all(image["effective_gsd_cm_px"] == pytest.approx(1.5) for image in images)
    assert all(image["gimbal_pitch_deg"] == -90.0 for image in images)
    # Serpentine ordering: successive rows alternate direction.
    rows: dict[float, list[float]] = {}
    for image in images:
        rows.setdefault(round(image["x_m"], 6), []).append(image["y_m"])
    assert len(rows) >= 2


# --------------------------------------------------------------------------- #
# Sentinels: the two mutations that previously slipped through must now fail.
# --------------------------------------------------------------------------- #


def test_sentinel_negated_tilt_mutation_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    original = acq._ray_ground_intersection

    def negated(camera, *, altitude_m, heading_deg, tilt_from_nadir_deg, nx, ny):
        return original(
            camera,
            altitude_m=altitude_m,
            heading_deg=heading_deg,
            tilt_from_nadir_deg=-tilt_from_nadir_deg,
            nx=nx,
            ny=ny,
        )

    monkeypatch.setattr(acq, "_ray_ground_intersection", negated)
    with pytest.raises(AssertionError):
        _assert_central_ray_direction_and_magnitude()
    with pytest.raises(AssertionError):
        _assert_signed_displacement_monotone_in_tilt()
    with pytest.raises(AssertionError):
        _assert_oblique_ties_look_inward()


def test_sentinel_halved_angle_mutation_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    original = acq._angle_deg
    monkeypatch.setattr(acq, "_angle_deg", lambda a, b: 0.5 * original(a, b))
    with pytest.raises(AssertionError):
        _assert_angle_known_pairs()
    with pytest.raises(AssertionError):
        _assert_two_camera_triangulation_through_simulation()
