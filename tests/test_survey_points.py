# SPDX-License-Identifier: AGPL-3.0-or-later
"""The survey-points file: fixed roles, stated conventions, nothing guessed.

These tests pin the admission rules of ``dronestrata.survey_points``:

* a point's role (``control`` or ``check``) is stated in the file, is part of
  its content identity, and is never inferred by an importer;
* malformed content is refused with every reason, while content that merely
  leaves a physical fact unstated is admitted with that gap recorded;
* image marks carry an explicit pixel origin, and the MicMac exporter shifts
  them by the measured half pixel and writes one role at a time;
* legacy MicMac ground-control files are described as what they are: every
  point fitted, none withheld.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

from dronestrata import survey_points as sp


ACCURACY = {"horizontal_rmse_m": 0.02, "vertical_rmse_m": 0.03, "basis": "RTK receiver report"}


def _marks(*images: str, x: float = 1200.5, y: float = 800.5, sigma: float | None = 0.5) -> list[dict]:
    return [
        {"image": image, "x": x + 10.0 * index, "y": y + 5.0 * index, "sigma_px": sigma}
        for index, image in enumerate(images)
    ]


def _point(identifier: str, role: str, east: float, north: float, *, height: float = 812.4, **changes) -> dict:
    point = {
        "id": identifier,
        "role": role,
        "kind": "target",
        "easting": 442000.0 + east,
        "northing": 9112000.0 + north,
        "height": height,
        "accuracy": dict(ACCURACY),
        "observations": _marks("DJI_0001.JPG", "DJI_0002.JPG", x=100.5 + east, y=200.5 + north),
    }
    point.update(changes)
    return point


def _document(points: list[dict] | None = None, **changes) -> dict:
    document = {
        "schema": sp.SCHEMA,
        "coordinate_system": {
            "epsg": 32720,
            "units": "metre",
            "vertical": {"kind": "orthometric", "datum": "EGM2008"},
            "epoch": "2026.4",
        },
        "survey": {"method": "RTK GNSS", "instrument": "dual-frequency rover", "surveyed_on": "2026-05-02"},
        "pixel_origin": "corner",
        "points": points if points is not None else [
            _point("C1", "control", 0.0, 0.0),
            _point("C2", "control", 100.0, 0.0),
            _point("C3", "control", 100.0, 100.0),
            _point("C4", "control", 0.0, 100.0),
            _point("K1", "check", 50.0, 50.0),
            _point("K2", "check", 25.0, 75.0),
        ],
    }
    document.update(changes)
    return document


def _codes(error: pytest.ExceptionInfo) -> set[str]:
    return {issue["code"] for issue in error.value.issues}


def _refused(document: dict) -> set[str]:
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.validate(document)
    return _codes(error)


# --------------------------------------------------------------------------
# Admission, summary and identity


def test_a_complete_file_is_admitted_with_facts_and_no_limitations() -> None:
    admitted = sp.validate(_document())

    assert admitted.limitations == ()
    assert len(admitted.sha256) == 64
    summary = admitted.summary
    assert summary["point_count"] == 6
    assert summary["roles"]["control"]["count"] == 4
    assert summary["roles"]["check"]["count"] == 2
    assert summary["roles"]["control"]["observation_count"] == 8
    assert summary["roles"]["control"]["observed_in_two_or_more_images"] == 4
    assert summary["roles"]["control"]["with_survey_accuracy"] == 4
    assert summary["roles"]["control"]["extent_m"] == [442000.0, 9112000.0, 442100.0, 9112100.0]
    # Four corners of a 100 m square; an interior point would not change the hull.
    assert summary["roles"]["control"]["hull_area_m2"] == pytest.approx(10000.0)
    # Two points span no area: the summary reports the fact, it does not judge it.
    assert summary["roles"]["check"]["hull_area_m2"] == 0.0
    assert summary["image_count"] == 2
    assert summary["coordinate_system"] == {
        "epsg": 32720, "wgs84_utm": True, "zone": 20, "hemisphere": "south", "vertical_kind": "orthometric",
    }
    assert summary["pixel_origin"] == "corner"
    assert [point["id"] for point in admitted.points("check")] == ["K1", "K2"]
    assert [point["id"] for point in admitted.points()] == ["C1", "C2", "C3", "C4", "K1", "K2"]


def test_hull_area_ignores_interior_and_repeated_positions() -> None:
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert sp._hull_area(square + [(5.0, 5.0), (0.0, 0.0), (5.0, 0.0)]) == pytest.approx(100.0)
    assert sp._hull_area([(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)]) == 0.0
    # UTM-sized coordinates keep the same area as the same shape at the origin.
    shifted = [(x + 442000.0, y + 9112000.0) for x, y in square]
    assert sp._hull_area(shifted) == pytest.approx(100.0, abs=1e-6)


def test_identity_ignores_order_and_number_spelling_but_binds_roles_and_coordinates() -> None:
    document = _document()
    reference = sp.validate(document).sha256

    reordered = _document(points=list(reversed(document["points"])))
    for point in reordered["points"]:
        point["observations"] = list(reversed(point["observations"]))
        point["height"] = 812.4
    reordered["points"][0]["easting"] = int(reordered["points"][0]["easting"])  # 442025 as an integer
    assert sp.validate(reordered).sha256 == reference

    # The same point with the other role is a different file.
    reassigned = _document()
    reassigned["points"][0]["role"] = "check"
    assert sp.validate(reassigned).sha256 != reference

    moved = _document()
    moved["points"][0]["northing"] += 0.001
    assert sp.validate(moved).sha256 != reference

    remarked = _document()
    remarked["points"][0]["observations"][0]["x"] += 0.25
    assert sp.validate(remarked).sha256 != reference

    other_origin = _document(pixel_origin="center")
    assert sp.validate(other_origin).sha256 != reference


@pytest.mark.parametrize("role", [None, "", "gcp", "Control", "CHECK", "checkpoint", 1])
def test_a_role_outside_the_two_fixed_words_is_refused(role) -> None:
    document = _document()
    document["points"][0]["role"] = role
    assert _refused(document) == {"role_invalid"}


def test_a_point_without_a_role_field_is_refused() -> None:
    document = _document()
    del document["points"][0]["role"]
    assert _refused(document) == {"role_invalid"}


def test_malformed_content_is_refused_with_every_reason_at_once() -> None:
    document = _document()
    document["notes"] = "extra"
    document["coordinate_system"]["units"] = "us-ft"
    document["points"][0]["northing"] = math.nan
    document["points"][1]["id"] = "c3"  # differs from C3 only in case
    document["points"][3]["id"] = "bad id"
    document["points"][4]["observations"][0]["image"] = "photos/DJI_0001.JPG"
    document["points"][5]["observations"].append(dict(document["points"][5]["observations"][0]))
    document["points"][5]["weight"] = 3

    with pytest.raises(sp.SurveyPointsError) as error:
        sp.validate(document)

    assert _codes(error) == {
        "unknown_field", "units_invalid", "coordinate_invalid", "id_duplicate", "id_invalid",
        "observation_invalid", "observation_duplicate",
    }
    assert len(error.value.issues) == 8  # two unknown fields: the document's and the point's
    assert "units must be 'metre'" in str(error.value)


def test_a_point_may_carry_a_note_and_nothing_else_unlisted() -> None:
    document = _document()
    document["points"][0]["note"] = "  nail in the NE corner of the slab "
    admitted = sp.validate(document)
    assert admitted.points()[0]["note"] == "nail in the NE corner of the slab"
    assert admitted.points()[1]["note"] is None
    assert admitted.sha256 != sp.validate(_document()).sha256

    for note in ("", "line one\nline two", "x" * 401, 7):
        document = _document()
        document["points"][0]["note"] = note
        assert _refused(document) == {"note_invalid"}

    # A misspelt field is refused rather than read as an absent one.
    document = _document()
    document["points"][0]["roel"] = document["points"][0].pop("role")
    assert _refused(document) == {"unknown_field", "role_invalid"}


def test_other_schema_versions_are_not_read() -> None:
    assert _refused(_document(schema="dronestrata.survey-points/v2")) == {"schema_unsupported"}
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.validate([_document()])
    assert _codes(error) == {"schema_unsupported"}


def test_one_physical_mark_cannot_appear_twice_or_in_both_roles() -> None:
    # 3 cm apart in plan, 40 cm apart in height: one mark fixed twice, GNSS height noise included.
    twice = _document(points=[
        _point("C1", "control", 0.0, 0.0),
        _point("K1", "check", 0.03, 0.0, height=812.8, observations=_marks("DJI_0003.JPG", "DJI_0004.JPG")),
    ])
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.validate(twice)
    assert _codes(error) == {"same_location"}
    assert error.value.issues[0]["points"] == ["C1", "K1"]

    apart = _document(points=[
        _point("C1", "control", 0.0, 0.0),
        _point("K1", "check", 0.06, 0.0, observations=_marks("DJI_0003.JPG", "DJI_0004.JPG")),
    ])
    assert sp.validate(apart).summary["point_count"] == 2


def test_utm_range_catches_swapped_columns_and_implausible_heights() -> None:
    swapped = _document(points=[_point("C1", "control", 0.0, 0.0, easting=9112000.0, northing=442000.0)])
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.validate(swapped)
    assert _codes(error) == {"coordinate_implausible"}
    assert "look swapped" in error.value.issues[0]["message"]

    assert _refused(_document(points=[_point("C1", "control", 0.0, 0.0, height=12000.0)])) == {"coordinate_implausible"}


def test_marks_need_a_stated_pixel_origin() -> None:
    assert _refused(_document(pixel_origin=None)) == {"pixel_origin_invalid"}
    assert _refused(_document(pixel_origin="top-left")) == {"pixel_origin_invalid"}

    unmarked = _document(points=[_point("C1", "control", 0.0, 0.0, observations=[])], pixel_origin=None)
    admitted = sp.validate(unmarked)
    assert admitted.document["pixel_origin"] is None
    assert "points_without_observations" in {item["code"] for item in admitted.limitations}


def test_two_points_cannot_be_marked_at_one_pixel() -> None:
    shared = _marks("DJI_0001.JPG", "DJI_0002.JPG")
    document = _document(points=[
        _point("C1", "control", 0.0, 0.0, observations=[dict(mark) for mark in shared]),
        _point("C2", "control", 80.0, 0.0, observations=[dict(shared[0]), {"image": "DJI_0005.JPG", "x": 9.5, "y": 9.5, "sigma_px": 0.5}]),
    ])
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.validate(document)
    assert _codes(error) == {"observation_shared_pixel"}
    assert error.value.issues[0]["image"] == "DJI_0001.JPG"


@pytest.mark.parametrize("vertical", [
    {"kind": "orthometric", "datum": None},
    {"kind": "orthometric", "datum": "unknown"},
    {"kind": "ellipsoidal"},
    {"kind": "unknown", "datum": "EGM96"},
    {"kind": "msl", "datum": "EGM96"},
    "EGM96",
])
def test_a_vertical_reference_is_either_named_or_declared_unknown(vertical) -> None:
    document = _document()
    document["coordinate_system"]["vertical"] = vertical
    assert _refused(document) == {"vertical_invalid"}


def test_accuracy_needs_both_figures_and_their_source() -> None:
    for accuracy in (
        {"horizontal_rmse_m": 0.02, "basis": "report"},
        {"horizontal_rmse_m": 0.0, "vertical_rmse_m": 0.03, "basis": "report"},
        {"horizontal_rmse_m": 0.02, "vertical_rmse_m": 0.03},
        {"horizontal_rmse_m": "0.02", "vertical_rmse_m": 0.03, "basis": "report"},
        0.02,
    ):
        document = _document()
        document["points"][0]["accuracy"] = accuracy
        assert _refused(document) == {"accuracy_invalid"}


def test_unstated_physical_facts_are_admitted_and_recorded_as_limitations() -> None:
    document = _document(
        points=[
            _point("C1", "control", 0.0, 0.0, accuracy=None, observations=_marks("DJI_0001.JPG", sigma=None)),
            _point("C2", "control", 90.0, 0.0, kind="feature", observations=[]),
        ],
        survey=None,
    )
    document["coordinate_system"] = {"epsg": 31980, "units": "metre", "vertical": {"kind": "unknown"}}

    admitted = sp.validate(document)

    recorded = {item["code"]: item for item in admitted.limitations}
    assert set(recorded) == {
        "no_check_points", "vertical_datum_unknown", "crs_not_wgs84_utm", "survey_date_missing",
        "survey_accuracy_missing", "natural_features", "points_without_observations",
        "control_marked_once", "marking_uncertainty_missing",
    }
    assert recorded["survey_accuracy_missing"]["points"] == ["C1"]
    assert recorded["control_marked_once"]["points"] == ["C1"]
    assert recorded["natural_features"]["points"] == ["C2"]
    assert "cannot support an independent accuracy statement" in recorded["no_check_points"]["message"]

    only_checks = _document(points=[_point("K1", "check", 0.0, 0.0), _point("K2", "check", 50.0, 0.0)])
    assert {item["code"] for item in sp.validate(only_checks).limitations} == {"no_control_points"}


# --------------------------------------------------------------------------
# Files on disk


def test_loading_binds_the_bytes_and_refuses_ambiguous_json(tmp_path: Path) -> None:
    admitted = sp.validate(_document())
    path = sp.write_new(tmp_path / "points.json", admitted)

    loaded = sp.load(path)
    assert loaded.sha256 == admitted.sha256
    assert loaded.source["bytes"] == path.stat().st_size
    assert len(loaded.source["sha256"]) == 64
    assert sp.report(loaded)["content_sha256"] == admitted.sha256

    # An existing file is never replaced.
    with pytest.raises(FileExistsError):
        sp.write_new(path, admitted)

    text = path.read_text(encoding="utf-8")
    with_bom = tmp_path / "bom.json"
    with_bom.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    assert sp.load(with_bom).sha256 == admitted.sha256

    # Two "role" keys: which one a reader keeps would decide the point's role.
    doubled = tmp_path / "doubled.json"
    doubled.write_text(text.replace('"role": "check"', '"role": "control", "role": "check"', 1), encoding="utf-8")
    not_finite = tmp_path / "nan.json"
    not_finite.write_text(text.replace("812.4", "NaN", 1), encoding="utf-8")
    truncated = tmp_path / "cut.json"
    truncated.write_text(text[: len(text) // 2], encoding="utf-8")
    for bad in (doubled, not_finite, truncated, tmp_path / "missing.json"):
        with pytest.raises(sp.SurveyPointsError) as error:
            sp.load(bad)
        assert _codes(error) <= {"json_invalid", "file_unreadable"}


# --------------------------------------------------------------------------
# Pixel conventions


def test_the_two_pixel_origins_differ_by_half_a_pixel() -> None:
    # Centre of the top-left pixel: (0, 0) counted from centres, (0.5, 0.5) from the corner.
    assert sp.convert_pixel(0.0, 0.0, source="center", target="corner") == (0.5, 0.5)
    assert sp.convert_pixel(0.5, 0.5, source="corner", target="center") == (0.0, 0.0)
    assert sp.convert_pixel(12.25, 7.75, source="corner", target="corner") == (12.25, 7.75)
    there = sp.convert_pixel(1201.3, 804.9, source="corner", target="center")
    assert sp.convert_pixel(*there, source="center", target="corner") == pytest.approx((1201.3, 804.9))
    with pytest.raises(ValueError):
        sp.convert_pixel(0.0, 0.0, source="corner", target="middle")


# --------------------------------------------------------------------------
# Surveyor CSV tables


POINTS_CSV = (
    "ID,Easting,Northing,Height,Role,Horizontal_RMSE_m,Vertical_RMSE_m,Code,Note\n"
    "T01,442000.000,9112000.000,812.400,control,0.02,0.03,nail,gate post\n"
    "T02,442100.000,9112000.000,811.900,control,0.02,0.03,nail,\n"
    "\n"
    "T03,442050.000,9112060.000,812.100,CHECK,0.02,0.03,paint,\"slab, NE corner\"\n"
)
MARKS_CSV = (
    "id,image,x,y,sigma_px\n"
    "T01,DJI_0001.JPG,1200.5,800.5,0.5\n"
    "T01,DJI_0002.JPG,1310.5,812.5,\n"
    "T03,DJI_0001.JPG,2400.5,1600.5,0.7\n"
)
DECLARED = {"epsg": 32720, "vertical_kind": "orthometric", "vertical_datum": "EGM2008"}


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_csv_tables_become_one_file_with_the_stated_roles(tmp_path: Path) -> None:
    points = _write(tmp_path / "points.csv", POINTS_CSV)
    marks = _write(tmp_path / "marks.csv", MARKS_CSV)

    admitted, unused = sp.from_csv(
        points, marks, **DECLARED, pixel_origin="corner", kind="target",
        accuracy_basis="RTK receiver report", surveyed_on="2026-05-02",
    )

    assert unused == ["points.csv: code"]
    by_id = {point["id"]: point for point in admitted.points()}
    assert {identifier: point["role"] for identifier, point in by_id.items()} == {
        "T01": "control", "T02": "control", "T03": "check",
    }
    assert by_id["T01"]["easting"] == 442000.0 and by_id["T01"]["height"] == 812.4
    assert by_id["T01"]["accuracy"] == {"horizontal_rmse_m": 0.02, "vertical_rmse_m": 0.03, "basis": "RTK receiver report"}
    assert by_id["T01"]["observations"] == [
        {"image": "DJI_0001.JPG", "x": 1200.5, "y": 800.5, "sigma_px": 0.5},
        {"image": "DJI_0002.JPG", "x": 1310.5, "y": 812.5, "sigma_px": None},
    ]
    assert by_id["T02"]["observations"] == []
    assert [by_id[name]["note"] for name in ("T01", "T02", "T03")] == ["gate post", None, "slab, NE corner"]
    assert admitted.document["pixel_origin"] == "corner"
    assert admitted.document["survey"]["surveyed_on"] == "2026-05-02"


def test_csv_roles_are_stated_never_guessed(tmp_path: Path) -> None:
    plain = _write(tmp_path / "plain.csv", "id,easting,northing,height\nT01,442000,9112000,812\nT02,442100,9112000,811\n")
    declared = {**DECLARED, "kind": "target"}

    for roles in ({}, {"check_ids": []}, {"check_ids": ["T09"]}, {"check_ids": ["T02"], "all_control": True}):
        with pytest.raises(sp.SurveyPointsError) as error:
            sp.from_csv(plain, **declared, **roles)
        assert _codes(error) == {"role_invalid"}

    withheld, _ = sp.from_csv(plain, **declared, check_ids=["T02"])
    assert [point["role"] for point in withheld.points()] == ["control", "check"]

    fitted, _ = sp.from_csv(plain, **declared, all_control=True)
    assert [point["role"] for point in fitted.points()] == ["control", "control"]
    assert "no_check_points" in {item["code"] for item in fitted.limitations}

    # A table that states roles cannot also be given roles from outside, and a
    # blank role cell is not a default.
    stated = _write(tmp_path / "stated.csv", POINTS_CSV)
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(stated, **declared, check_ids=["T03"], accuracy_basis="report")
    assert _codes(error) == {"role_invalid"}
    blank = _write(tmp_path / "blank.csv", "id,easting,northing,height,role\nT01,442000,9112000,812,\n")
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(blank, **declared)
    assert _codes(error) == {"role_invalid"}


def test_csv_kind_is_stated_once(tmp_path: Path) -> None:
    plain = _write(tmp_path / "plain.csv", "id,easting,northing,height,role\nT01,442000,9112000,812,control\n")
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(plain, **DECLARED)
    assert _codes(error) == {"kind_invalid"}

    with_kind = _write(tmp_path / "kind.csv", "id,easting,northing,height,role,kind\nT01,442000,9112000,812,control,Feature\n")
    admitted, _ = sp.from_csv(with_kind, **DECLARED)
    assert admitted.points()[0]["kind"] == "feature"
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(with_kind, **DECLARED, kind="target")
    assert _codes(error) == {"kind_invalid"}


def test_csv_number_and_delimiter_mistakes_are_named(tmp_path: Path) -> None:
    semicolons = _write(
        tmp_path / "semi.csv",
        "id;easting;northing;height;role\nT01;442000,25;9112000,5;812,4;control\n",
    )
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(semicolons, **DECLARED, kind="target")
    assert "state that delimiter" in str(error.value)

    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(semicolons, **DECLARED, kind="target", delimiter=";")
    assert _codes(error) == {"csv_invalid"}
    assert len(error.value.issues) == 3 and "uses a comma" in error.value.issues[0]["message"]

    ragged = _write(tmp_path / "ragged.csv", "id,easting,northing,height,role\nT01,442000,9112000,control\n")
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(ragged, **DECLARED, kind="target")
    assert "row 2 has 4 cells for 5 columns" in str(error.value)

    words = _write(tmp_path / "words.csv", "id,easting,northing,height,role\nT01,east,9112000,812,control\n")
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(words, **DECLARED, kind="target")
    assert "is not a number" in str(error.value)

    half = _write(
        tmp_path / "half.csv",
        "id,easting,northing,height,role,horizontal_rmse_m,vertical_rmse_m\nT01,442000,9112000,812,control,0.02,\n",
    )
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(half, **DECLARED, kind="target", accuracy_basis="report")
    assert "both horizontal_rmse_m and vertical_rmse_m or neither" in str(error.value)


def test_csv_marks_must_belong_to_a_surveyed_point_and_state_their_origin(tmp_path: Path) -> None:
    points = _write(tmp_path / "points.csv", POINTS_CSV)
    stray = _write(tmp_path / "stray.csv", "id,image,x,y\nT77,DJI_0001.JPG,10.5,10.5\n")
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(points, stray, **DECLARED, kind="target", pixel_origin="corner", accuracy_basis="report")
    assert "no surveyed point is called 'T77'" in str(error.value)

    marks = _write(tmp_path / "marks.csv", MARKS_CSV)
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_csv(points, marks, **DECLARED, kind="target", accuracy_basis="report")
    assert _codes(error) == {"pixel_origin_invalid"}


# --------------------------------------------------------------------------
# MicMac ground-control XML


GROUND_XML = """<?xml version="1.0" ?>
<DicoAppuisFlottant>
     <OneAppuisDAF>
          <Pt>442000 9112000 812.4</Pt>
          <NamePt>T01</NamePt>
          <Incertitude>1 1 1</Incertitude>
     </OneAppuisDAF>
     <OneAppuisDAF>
          <Pt>442100.25 9112000.5 811.9</Pt>
          <NamePt>T02</NamePt>
          <Incertitude>1 1 1</Incertitude>
     </OneAppuisDAF>
     <OneAppuisDAF>
          <Pt>442050 9112060 812.1</Pt>
          <NamePt>T03</NamePt>
          <Incertitude>1 1 1</Incertitude>
     </OneAppuisDAF>
</DicoAppuisFlottant>
"""
MEASURES_XML = """<?xml version="1.0" ?>
<SetOfMesureAppuisFlottants>
     <MesureAppuiFlottant1Im>
          <NameIm>DJI_0001.JPG</NameIm>
          <OneMesureAF1I>
               <NamePt>T01</NamePt>
               <PtIm>1200 800</PtIm>
          </OneMesureAF1I>
          <OneMesureAF1I>
               <PrecPointe>0.7</PrecPointe>
               <NamePt>T03</NamePt>
               <PtIm>2400.25 1600.75</PtIm>
          </OneMesureAF1I>
     </MesureAppuiFlottant1Im>
     <MesureAppuiFlottant1Im>
          <NameIm>DJI_0002.JPG</NameIm>
          <PrecPointeByIm>0.9</PrecPointeByIm>
          <OneMesureAF1I>
               <NamePt>T01</NamePt>
               <PtIm>1310 812</PtIm>
          </OneMesureAF1I>
          <OneMesureAF1I>
               <PrecPointe>-1</PrecPointe>
               <NamePt>T03</NamePt>
               <PtIm>2500 1650</PtIm>
          </OneMesureAF1I>
     </MesureAppuiFlottant1Im>
</SetOfMesureAppuisFlottants>
"""


def _micmac_pair(tmp_path: Path, ground: str = GROUND_XML, measures: str = MEASURES_XML) -> tuple[Path, Path]:
    return _write(tmp_path / "ground.xml", ground), _write(tmp_path / "measures.xml", measures)


def test_micmac_files_import_with_centre_origin_marks_and_explicit_roles(tmp_path: Path) -> None:
    ground, measures = _micmac_pair(tmp_path)

    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_micmac_xml(ground, measures, **DECLARED, kind="target")
    assert _codes(error) == {"role_invalid"}

    admitted = sp.from_micmac_xml(ground, measures, **DECLARED, kind="target", check_ids=["T03"])

    assert admitted.document["pixel_origin"] == "center"
    by_id = {point["id"]: point for point in admitted.points()}
    assert {identifier: point["role"] for identifier, point in by_id.items()} == {
        "T01": "control", "T02": "control", "T03": "check",
    }
    assert (by_id["T02"]["easting"], by_id["T02"]["northing"], by_id["T02"]["height"]) == (442100.25, 9112000.5, 811.9)
    # The file's own numbers, untouched: marks stay in MicMac's frame and say so.
    assert by_id["T01"]["observations"] == [
        {"image": "DJI_0001.JPG", "x": 1200.0, "y": 800.0, "sigma_px": None},
        {"image": "DJI_0002.JPG", "x": 1310.0, "y": 812.0, "sigma_px": 0.9},
    ]
    # A per-mark precision wins over the per-image one; MicMac ignores a non-positive one, so does the import.
    assert [mark["sigma_px"] for mark in by_id["T03"]["observations"]] == [0.7, None]
    # "1 1 1" is a placeholder scaled later by the bundle, not a survey result.
    assert all(point["accuracy"] is None for point in by_id.values())
    assert "survey_accuracy_missing" in {item["code"] for item in admitted.limitations}


def test_micmac_incertitude_is_survey_accuracy_only_when_declared(tmp_path: Path) -> None:
    ground, measures = _micmac_pair(tmp_path, GROUND_XML.replace("<Incertitude>1 1 1</Incertitude>", "<Incertitude>0.03 0.04 0.06</Incertitude>"))

    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_micmac_xml(ground, measures, **DECLARED, kind="target", all_control=True, incertitude_is_survey_accuracy=True)
    assert _codes(error) == {"accuracy_invalid"}

    admitted = sp.from_micmac_xml(
        ground, measures, **DECLARED, kind="target", all_control=True,
        incertitude_is_survey_accuracy=True, accuracy_basis="network adjustment report",
    )
    accuracy = admitted.points()[0]["accuracy"]
    assert accuracy["horizontal_rmse_m"] == pytest.approx(0.05)  # radial: hypot(0.03, 0.04)
    assert accuracy["vertical_rmse_m"] == 0.06


def test_micmac_files_wrapped_in_a_global_element_are_read(tmp_path: Path) -> None:
    wrapped = GROUND_XML.replace("<DicoAppuisFlottant>", "<Global>\n<DicoAppuisFlottant>").replace(
        "</DicoAppuisFlottant>", "</DicoAppuisFlottant>\n</Global>")
    ground, measures = _micmac_pair(tmp_path, wrapped)
    admitted = sp.from_micmac_xml(ground, measures, **DECLARED, kind="target", all_control=True)
    assert admitted.summary["point_count"] == 3


def test_micmac_files_that_are_not_plain_ground_control_are_refused(tmp_path: Path) -> None:
    bomb = (
        '<?xml version="1.0"?>\n<!DOCTYPE lolz [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]>\n'
        "<DicoAppuisFlottant><OneAppuisDAF><Pt>1 2 3</Pt><NamePt>&b;</NamePt><Incertitude>1 1 1</Incertitude>"
        "</OneAppuisDAF></DicoAppuisFlottant>\n"
    )
    cases = {
        "declares a document type": (bomb, MEASURES_XML),
        "not well-formed": (GROUND_XML.replace("</DicoAppuisFlottant>", ""), MEASURES_XML),
        "holds no <DicoAppuisFlottant>": (MEASURES_XML, MEASURES_XML),
        "needs NamePt, Pt (three numbers) and Incertitude": (GROUND_XML.replace("<Pt>442000 9112000 812.4</Pt>", "<Pt>442000 9112000</Pt>"), MEASURES_XML),
        "needs NamePt and PtIm": (GROUND_XML, MEASURES_XML.replace("<PtIm>1200 800</PtIm>", "<PtIm>1200</PtIm>")),
        "does not survey: T09": (GROUND_XML, MEASURES_XML.replace("<NamePt>T03</NamePt>", "<NamePt>T09</NamePt>", 1)),
    }
    for index, (expected, (ground_text, measures_text)) in enumerate(cases.items()):
        folder = tmp_path / str(index)
        folder.mkdir()
        ground, measures = _micmac_pair(folder, ground_text, measures_text)
        with pytest.raises(sp.SurveyPointsError) as error:
            sp.from_micmac_xml(ground, measures, **DECLARED, kind="target", all_control=True)
        assert expected in str(error.value), expected

    # The same refusal holds when the declaration is hidden from a byte search by the encoding.
    folder = tmp_path / "utf16"
    folder.mkdir()
    encoded = folder / "ground.xml"
    encoded.write_bytes(bomb.replace('<?xml version="1.0"?>', '<?xml version="1.0" encoding="UTF-16"?>').encode("utf-16"))
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.from_micmac_xml(encoded, _write(folder / "measures.xml", MEASURES_XML), **DECLARED, kind="target", all_control=True)
    assert "declares a document type" in str(error.value)


def _export_document() -> dict:
    return _document(points=[
        _point("C1", "control", 0.0, 0.0, observations=[
            {"image": "DJI_0001.JPG", "x": 1200.5, "y": 800.5, "sigma_px": 0.5},
            {"image": "DJI_0002.JPG", "x": 1310.75, "y": 812.25, "sigma_px": None},
        ]),
        _point("C2", "control", 100.0, 0.0, observations=[{"image": "DJI_0001.JPG", "x": 300.5, "y": 400.5, "sigma_px": 0.5}]),
        _point("K1", "check", 50.0, 50.0, accuracy=None, observations=[
            {"image": "DJI_0002.JPG", "x": 2000.5, "y": 1500.5, "sigma_px": 0.5},
            {"image": "DJI_0003.JPG", "x": 2100.5, "y": 1400.5, "sigma_px": 0.5},
        ]),
    ])


def test_micmac_export_writes_one_role_and_shifts_corner_marks_to_centres() -> None:
    admitted = sp.validate(_export_document())

    control = sp.to_micmac_xml(admitted, role="control", incertitude="survey")

    assert control.included == ("C1",)
    assert control.excluded == {"C2": "marked in 1 photo(s); at least 2 are needed"}
    assert control.pixel_origin == "center"
    ground = ET.fromstring(control.ground_xml)
    assert ground.tag == "DicoAppuisFlottant"
    assert [node.findtext("NamePt") for node in ground.findall("OneAppuisDAF")] == ["C1"]
    assert ground.findtext("OneAppuisDAF/Pt").split() == ["442000.0", "9112000.0", "812.4"]
    # Radial 0.02 m is 0.02 / sqrt(2) per axis; the vertical figure is used as it is.
    stated = [float(value) for value in ground.findtext("OneAppuisDAF/Incertitude").split()]
    assert stated == pytest.approx([0.02 / math.sqrt(2), 0.02 / math.sqrt(2), 0.03])
    measures = ET.fromstring(control.measures_xml)
    blocks = {block.findtext("NameIm"): block for block in measures.findall("MesureAppuiFlottant1Im")}
    assert sorted(blocks) == ["DJI_0001.JPG", "DJI_0002.JPG"]
    # Corner-origin 1200.5 is the centre of pixel 1200: MicMac calls it 1200.
    assert blocks["DJI_0001.JPG"].findtext("OneMesureAF1I/PtIm").split() == ["1200.0", "800.0"]
    assert blocks["DJI_0001.JPG"].findtext("OneMesureAF1I/PrecPointe") == "0.5"
    assert blocks["DJI_0002.JPG"].findtext("OneMesureAF1I/PtIm").split() == ["1310.25", "811.75"]
    assert blocks["DJI_0002.JPG"].find("OneMesureAF1I/PrecPointe") is None
    # No check point reaches a file meant for a fit, in either XML.
    assert "K1" not in control.ground_xml and "K1" not in control.measures_xml
    assert "DJI_0003.JPG" not in control.measures_xml

    check = sp.to_micmac_xml(admitted, role="check", incertitude="survey")
    assert check.included == ("K1",) and check.excluded == {}
    assert "C1" not in check.ground_xml and "C1" not in check.measures_xml and "C2" not in check.measures_xml
    # A check is only compared, so one without survey accuracy is still written, with the neutral weight.
    assert ET.fromstring(check.ground_xml).findtext("OneAppuisDAF/Incertitude").split() == ["1.0", "1.0", "1.0"]

    lone = sp.to_micmac_xml(admitted, role="control", incertitude="survey", min_observations=1)
    assert lone.included == ("C1", "C2") and lone.excluded == {}
    with pytest.raises(ValueError):
        sp.to_micmac_xml(admitted, role="both", incertitude="survey")
    with pytest.raises(ValueError):
        sp.to_micmac_xml(admitted, role="control", incertitude="default")
    with pytest.raises(TypeError):
        sp.to_micmac_xml(admitted, role="control")  # the weighting is never left unsaid


def test_what_the_ground_file_says_about_accuracy_is_chosen_with_micmacs_multiplier() -> None:
    """MicMac multiplies ``Incertitude`` by its ground-uncertainty argument.

    Real sigmas are right only for a multiplier of 1; the build's existing
    ground-control fields pass 0.01, which fits the ``1 1 1`` placeholder and
    would shrink real sigmas a hundredfold.
    """

    admitted = sp.validate(_export_document())

    surveyed = sp.to_micmac_xml(admitted, role="control", incertitude="survey")
    stated = [float(value) for value in ET.fromstring(surveyed.ground_xml).findtext("OneAppuisDAF/Incertitude").split()]
    assert stated == pytest.approx([0.02 / math.sqrt(2), 0.02 / math.sqrt(2), 0.03])
    assert surveyed.incertitude == "survey" and "multiplier of 1" in surveyed.run_micmac_with

    placeholder = sp.to_micmac_xml(admitted, role="control", incertitude="placeholder")
    assert ET.fromstring(placeholder.ground_xml).findtext("OneAppuisDAF/Incertitude").split() == ["1.0", "1.0", "1.0"]
    assert placeholder.incertitude == "placeholder"
    assert "multiplier as the ground sigma in metres" in placeholder.run_micmac_with
    # Only the stated accuracy differs: same points, same marks, same shift.
    assert placeholder.included == surveyed.included and placeholder.excluded == surveyed.excluded
    assert placeholder.measures_xml == surveyed.measures_xml


def test_centre_origin_marks_are_exported_unshifted() -> None:
    document = _export_document()
    document["pixel_origin"] = "center"
    exported = sp.to_micmac_xml(sp.validate(document), role="control", incertitude="survey")
    first = ET.fromstring(exported.measures_xml).find("MesureAppuiFlottant1Im")
    assert first.findtext("OneMesureAF1I/PtIm").split() == ["1200.5", "800.5"]


def test_control_without_survey_accuracy_cannot_carry_surveyed_weights() -> None:
    document = _export_document()
    document["points"][0]["accuracy"] = None
    admitted = sp.validate(document)
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.to_micmac_xml(admitted, role="control", incertitude="survey")
    assert _codes(error) == {"accuracy_invalid"}
    assert error.value.issues[0]["points"] == ["C1"]

    # With the placeholder no surveyed weight is claimed, so the point can be written.
    assert sp.to_micmac_xml(admitted, role="control", incertitude="placeholder").included == ("C1",)


def test_photo_names_that_xml_would_alter_are_not_exported() -> None:
    document = _export_document()
    document["points"][0]["observations"][0]["image"] = "A&B_0001.JPG"
    admitted = sp.validate(document)
    with pytest.raises(sp.SurveyPointsError) as error:
        sp.to_micmac_xml(admitted, role="control", incertitude="placeholder")
    assert _codes(error) == {"observation_invalid"}


def test_export_then_import_keeps_positions_marks_and_weights(tmp_path: Path) -> None:
    document = _document(pixel_origin="center")
    admitted = sp.validate(document)

    restored_points: dict[str, dict] = {}
    for role in sp.ROLES:
        files = sp.to_micmac_xml(admitted, role=role, incertitude="survey")
        folder = tmp_path / role
        folder.mkdir()
        ground, measures = _micmac_pair(folder, files.ground_xml, files.measures_xml)
        restored = sp.from_micmac_xml(
            ground, measures, **DECLARED, kind="target",
            **({"all_control": True} if role == "control" else {"check_ids": list(files.included)}),
            incertitude_is_survey_accuracy=True, accuracy_basis=ACCURACY["basis"],
        )
        assert {point["role"] for point in restored.points()} == {role}
        restored_points.update({point["id"]: point for point in restored.points()})

    assert sorted(restored_points) == [point["id"] for point in admitted.points()]
    for original in admitted.points():
        copy = restored_points[original["id"]]
        for key in ("easting", "northing", "height", "role", "kind", "observations"):
            assert copy[key] == original[key], (original["id"], key)
        assert copy["accuracy"]["horizontal_rmse_m"] == pytest.approx(original["accuracy"]["horizontal_rmse_m"], rel=1e-12)
        assert copy["accuracy"]["vertical_rmse_m"] == original["accuracy"]["vertical_rmse_m"]


# --------------------------------------------------------------------------
# Legacy ground-control files, described as what they are


def test_legacy_micmac_ground_control_is_described_as_all_fitted_none_withheld(tmp_path: Path) -> None:
    ground, measures = _micmac_pair(tmp_path)

    record = sp.describe_micmac_ground_control(
        ground.as_posix(), measures.as_posix(), ground_uncertainty_multiplier=0.01, image_uncertainty_px=0.5,
    )

    assert record["schema"] == sp.GROUND_CONTROL_EVIDENCE_SCHEMA
    assert record["status"] == "described"
    assert record["roles"] == {"control": 3, "check": 0}
    assert record["withheld_check_count"] == 0
    assert record["statement"] == sp.ALL_POINTS_FITTED_STATEMENT
    assert record["point_ids"] == ["T01", "T02", "T03"]
    assert record["measurement_count"] == 4 and record["image_count"] == 2
    assert record["points_marked_in_two_or_more_images"] == 2
    assert record["points_without_marks"] == ["T02"]
    assert record["marks_for_unsurveyed_points"] == []
    assert record["repeated_point_names"] == []
    assert record["pixel_origin"] == "center"
    assert record["weights_passed_to_micmac"]["ground_uncertainty_multiplier"] == 0.01
    assert record["weights_passed_to_micmac"]["image_uncertainty_px"] == 0.5
    assert record["stated_incertitude"] == {"minimum": [1.0, 1.0, 1.0], "maximum": [1.0, 1.0, 1.0]}
    # What MicMac actually weights the points with: the placeholder times the multiplier.
    assert record["effective_ground_sigma_m"] == {"minimum": [0.01] * 3, "maximum": [0.01] * 3}
    assert len(record["files"]["ground"]["sha256"]) == 64
    assert record["files"]["measures"]["bytes"] == measures.stat().st_size
    json.dumps(record, allow_nan=False)


def test_describing_ground_control_never_raises(tmp_path: Path) -> None:
    ground, measures = _micmac_pair(tmp_path)
    empty = _write(tmp_path / "empty.xml", "<DicoAppuisFlottant />")
    broken = _write(tmp_path / "broken.xml", "<DicoAppuisFlottant>")

    for arguments in (
        (None, None),
        (ground.as_posix(), None),
        ((tmp_path / "absent.xml").as_posix(), measures.as_posix()),
        (broken.as_posix(), measures.as_posix()),
        (tmp_path.as_posix(), measures.as_posix()),
    ):
        record = sp.describe_micmac_ground_control(*arguments, ground_uncertainty_multiplier="n/a")
        assert record["status"] == "unreadable" and record["reason"]
        assert record["roles"] == {"control": None, "check": 0}
        assert record["withheld_check_count"] == 0
        assert record["weights_passed_to_micmac"]["ground_uncertainty_multiplier"] is None
        json.dumps(record, allow_nan=False)

    # A well-formed file with no points is described, not rejected.
    described = sp.describe_micmac_ground_control(empty.as_posix(), measures.as_posix())
    assert described["status"] == "described"
    assert described["roles"] == {"control": 0, "check": 0}
    assert described["marks_for_unsurveyed_points"] == ["T01", "T03"]
    assert described["stated_incertitude"] is None and described["effective_ground_sigma_m"] is None


# --------------------------------------------------------------------------
# Marks against the photographs


def test_marks_are_checked_against_the_photographs(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (400, 300), (90, 120, 70)).save(photos / "DJI_0001.JPG")
    rotated = Image.new("RGB", (400, 300), (90, 120, 70))
    exif = Image.Exif()
    exif[274] = 6
    rotated.save(photos / "DJI_0002.JPG", exif=exif)
    Image.new("RGB", (400, 300), (90, 120, 70)).save(photos / "dji_0003.jpg")

    def marked(image: str, x: float, y: float, identifier: str, east: float) -> dict:
        return _point(identifier, "check", east, 0.0, observations=[{"image": image, "x": x, "y": y, "sigma_px": 0.5}])

    inside = sp.validate(_document(points=[marked("DJI_0001.JPG", 399.5, 299.5, "K1", 0.0)]))
    assert sp.check_against_photos(inside, photos) == []

    # With centres counted from zero the last pixel centre is 399; 400 is past the raster edge at 400.5 from the corner.
    centred = sp.validate(_document(points=[marked("DJI_0001.JPG", 400.0, 10.0, "K1", 0.0)], pixel_origin="center"))
    assert [issue["code"] for issue in sp.check_against_photos(centred, photos)] == ["mark_outside_photo"]

    troubled = sp.validate(_document(points=[
        marked("DJI_0001.JPG", 450.5, 10.5, "K1", 0.0),
        marked("DJI_0002.JPG", 10.5, 10.5, "K2", 20.0),
        marked("DJI_0003.JPG", 20.5, 20.5, "K3", 40.0),
    ]))
    issues = sp.check_against_photos(troubled, photos)
    assert [(issue["code"], issue["point"]) for issue in issues] == [
        ("mark_outside_photo", "K1"), ("photo_rotated_by_exif", "K2"), ("photo_missing", "K3"),
    ]
    assert "found dji_0003.jpg" in issues[2]["message"]

    assert [issue["code"] for issue in sp.check_against_photos(inside, tmp_path / "nowhere")] == ["photos_unreadable"]


# --------------------------------------------------------------------------
# Command line


def test_command_line_imports_validates_exports_and_never_overwrites(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    points = _write(tmp_path / "points.csv", POINTS_CSV)
    marks = _write(tmp_path / "marks.csv", MARKS_CSV.replace("T03,DJI_0001.JPG,2400.5,1600.5,0.7\n", "T03,DJI_0001.JPG,2400.5,1600.5,0.7\nT03,DJI_0002.JPG,2500.5,1650.5,0.7\n"))
    out = tmp_path / "survey.json"
    arguments = [
        "import-csv", "--points", str(points), "--observations", str(marks), "--pixel-origin", "corner",
        "--epsg", "32720", "--vertical-kind", "orthometric", "--vertical-datum", "EGM2008", "--kind", "target",
        "--accuracy-basis", "RTK receiver report", "--surveyed-on", "2026-05-02", "--out", str(out),
    ]

    assert sp.main(arguments) == 0
    written = json.loads(capsys.readouterr().out)
    assert written["summary"]["roles"]["check"]["count"] == 1
    assert written["unused_columns"] == ["points.csv: code"]
    before = out.read_bytes()

    assert sp.main(arguments) == 2
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "output_exists"
    assert out.read_bytes() == before

    assert sp.main(["validate", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["content_sha256"] == written["content_sha256"]

    exported = tmp_path / "micmac-check"
    export = ["export-micmac", str(out), "--role", "check", "--out-dir", str(exported)]
    # The weighting must be stated: there is no default to fall into.
    with pytest.raises(SystemExit) as stopped:
        sp.main(export)
    assert stopped.value.code == 2 and "--incertitude" in capsys.readouterr().err
    assert not exported.exists()
    assert sp.main([*export, "--incertitude", "placeholder"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["included"] == ["T03"] and result["incertitude"] == "placeholder"
    assert "multiplier as the ground sigma in metres" in result["run_micmac_with"]
    assert sorted(item.name for item in exported.iterdir()) == ["check-ground.xml", "check-measures.xml"]
    assert "T01" not in (exported / "check-ground.xml").read_text(encoding="utf-8")
    assert sp.main([*export, "--incertitude", "placeholder"]) == 2
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "output_exists"

    ground, measures = _micmac_pair(tmp_path)
    from_micmac = tmp_path / "from-micmac.json"
    declared = ["--epsg", "32720", "--vertical-kind", "unknown", "--out", str(from_micmac)]
    assert sp.main(["import-micmac", "--ground", str(ground), "--measures", str(measures), "--all-control", *declared]) == 2
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "kind_invalid"
    assert sp.main(["import-micmac", "--ground", str(ground), "--measures", str(measures), "--kind", "target", *declared]) == 2
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "role_invalid"
    assert not from_micmac.exists()
    assert sp.main([
        "import-micmac", "--ground", str(ground), "--measures", str(measures), "--kind", "target",
        "--check-ids", "T03", *declared,
    ]) == 0
    imported = json.loads(capsys.readouterr().out)
    assert imported["summary"]["pixel_origin"] == "center"
    assert {item["code"] for item in imported["limitations"]} >= {"vertical_datum_unknown", "survey_accuracy_missing"}

    assert sp.main(["validate", str(tmp_path / "absent.json")]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "refused"
