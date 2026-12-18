# SPDX-License-Identifier: AGPL-3.0-or-later
"""Surveyed control and check points as one versioned file with fixed roles.

A map's accuracy can only be measured against points that took no part in
producing it.  This module defines the input that makes that separation
checkable: every surveyed point states, in the file, whether it is ``control``
(it may be fitted) or ``check`` (it is withheld and only ever compared).  The
role is part of the file's content identity, so a role cannot change without
the identity changing.

The module reads and validates that file, imports it from surveyor CSV tables
and from MicMac's ground-control XML pair, and writes MicMac XML for one role at
a time.  It does not align or measure anything; a later stage does, and only
with the role each point was given here.

The file
--------
``schema``             ``dronestrata.survey-points/v1``
``coordinate_system``  ``epsg`` (a projected system in metres), ``units``
                       (``metre``), ``vertical`` (``kind``: ellipsoidal,
                       orthometric or unknown; ``datum`` named when the kind is
                       known), optional ``epoch``
``survey``             optional ``method``, ``instrument``, ``surveyed_on``, ``note``
``pixel_origin``       ``corner`` or ``center``; required once any point is marked
``points``             each with ``id``, ``role`` (control or check), ``kind``
                       (target or feature), ``easting``, ``northing``, ``height``,
                       optional ``accuracy`` (``horizontal_rmse_m`` radial,
                       ``vertical_rmse_m``, ``basis``), optional ``note``, and
                       ``observations``: ``image`` (file name), ``x`` to the
                       right and ``y`` down in pixels of the stored raster,
                       never of an EXIF-rotated view, optional ``sigma_px``

Fields outside this list are refused, so a misspelt ``role`` cannot pass as a
missing one.

What rests on what
------------------
Measured (local tools, 2026-11-21).  One continuous synthetic scene was sampled
at pitch 1 and at pitch 2; between matched coordinates of the two images a
corner origin predicts an intercept of 0 px and a centre origin -0.25 px.
MicMac (mm3d v1.0.beta14-2382, Tapioca tie points) gave -0.248 and -0.256 px
(standard error 0.003, 644 pairs); COLMAP (4.1.0, verified matches) gave 0.004
and -0.003 px (standard error 0.002, 1015 pairs).  Hence:

* MicMac numbers pixel CENTRES from zero: the centre of the top-left pixel is
  (0, 0).  COLMAP puts the image CORNER at (0, 0), so that centre is
  (0.5, 0.5).  One mark therefore differs by half a pixel between the two, and
  a file must say which origin its marks use.  ``corner = center + 0.5`` on
  both axes.

Read from MicMac's own source and converter output:

* ``DicoAppuisFlottant`` / ``SetOfMesureAppuisFlottants`` element names and
  layout, and that the bundle step MULTIPLIES each point's ``Incertitude`` by
  its ground-uncertainty argument (``IsMult`` in ``Apero-Compense.xml``).
* A mark's optional ``PrecPointe`` is its standard deviation in pixels: the
  bundle weights the mark by ``1 / PrecPointe**2`` when the value is positive
  and by the global image uncertainty otherwise (``PtsFlottant.cpp``).

Deduced from the source, not measured: a ground-control mark enters the bundle
as ``PtIm`` plus an image offset whose default is zero and which no shipped
template sets, so marks are taken to share the measured tie-point frame.  The
convention of MicMac's own marking tool was not measured.

Standard statistics, under the stated assumption of equal, uncorrelated easting
and northing errors: a radial horizontal RMSE ``h`` corresponds to ``h / sqrt(2)``
per axis.

Explicit admission choices of this format, not metrology results: the 0.05 m
same-location tolerance, the identifier alphabet, and the size limits.

Malformed or unsafe content is rejected with every problem listed.  Content that
is well formed but leaves something physical unstated (an unknown vertical
datum, no survey accuracy, nothing withheld) is admitted and the gap is recorded
as a limitation, because it limits what can later be claimed rather than making
the file wrong.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from xml.parsers import expat


SCHEMA = "dronestrata.survey-points/v1"
GROUND_CONTROL_EVIDENCE_SCHEMA = "dronestrata.ground-control-evidence/v1"
ALL_POINTS_FITTED_STATEMENT = (
    "Every supplied point is handed to the fit; none is withheld as an independent check."
)

ROLES = ("control", "check")
KINDS = ("target", "feature")
# What a MicMac ground file says about each point's accuracy.  MicMac multiplies
# that figure by its ground-uncertainty argument, so the two must be chosen
# together: real sigmas with a multiplier other than 1 misweight the fit.
MICMAC_RUN_WITH = {
    "survey": (
        "a ground-uncertainty multiplier of 1: every point carries its own surveyed sigma, "
        "and any other multiplier scales it"
    ),
    "placeholder": (
        "the ground-uncertainty multiplier as the ground sigma in metres: every point is "
        "written as 1 1 1 and weighted alike"
    ),
}
INCERTITUDE_MODES = tuple(MICMAC_RUN_WITH)
PIXEL_ORIGINS = ("corner", "center")
VERTICAL_KINDS = ("ellipsoidal", "orthometric", "unknown")

# Two surveyed points closer than this on the ground plane are treated as one
# physical mark.  A mark surveyed twice must not be able to serve as its own
# check, or to count twice.  Height is left out on purpose: two fixes of one mark
# agree far better in plan than in height, and a map compares positions in plan.
SAME_LOCATION_TOLERANCE_M = 0.05

MAX_POINTS = 5000
MAX_OBSERVATIONS_PER_POINT = 2000
MAX_FILE_BYTES = 32 * 1024 * 1024

_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

_TOP_KEYS = {"schema", "coordinate_system", "survey", "pixel_origin", "points"}
_CRS_KEYS = {"epsg", "units", "vertical", "epoch"}
_VERTICAL_KEYS = {"kind", "datum"}
_SURVEY_KEYS = {"method", "instrument", "surveyed_on", "note"}
_POINT_KEYS = {"id", "role", "kind", "easting", "northing", "height", "accuracy", "note", "observations"}
_ACCURACY_KEYS = {"horizontal_rmse_m", "vertical_rmse_m", "basis"}
_OBSERVATION_KEYS = {"image", "x", "y", "sigma_px"}


class SurveyPointsError(ValueError):
    """The content cannot be admitted.  ``issues`` lists every reason found."""

    def __init__(self, issues: Sequence[Mapping[str, Any]]) -> None:
        self.issues: list[dict[str, Any]] = [dict(item) for item in issues]
        summary = "; ".join(str(item.get("message")) for item in self.issues[:4])
        if len(self.issues) > 4:
            summary += f"; and {len(self.issues) - 4} more"
        super().__init__(summary or "survey points are invalid")


@dataclass(frozen=True)
class SurveyPoints:
    """A validated survey-points document and what can be said about it."""

    document: dict[str, Any]
    sha256: str
    summary: dict[str, Any]
    limitations: tuple[dict[str, Any], ...]
    source: dict[str, Any] | None = None

    def points(self, role: str | None = None) -> list[dict[str, Any]]:
        return [point for point in self.document["points"] if role is None or point["role"] == role]


@dataclass(frozen=True)
class MicmacFiles:
    """MicMac ground and image-measurement XML for the points of one role."""

    role: str
    incertitude: str
    ground_xml: str
    measures_xml: str
    included: tuple[str, ...]
    excluded: dict[str, str] = field(default_factory=dict)
    pixel_origin: str = "center"

    @property
    def run_micmac_with(self) -> str:
        """How MicMac must be run for the written ground weights to hold."""

        return MICMAC_RUN_WITH[self.incertitude]


def _issue(code: str, message: str, **context: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **context}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _text(value: Any, *, limit: int = 400) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and len(text) <= limit and not any(ord(char) < 32 for char in text) else None


def _iso_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        return None


def wgs84_utm_zone(epsg: int) -> tuple[int, str] | None:
    """Zone and hemisphere for a WGS 84 / UTM code, the family map products use."""

    if 32601 <= epsg <= 32660:
        return epsg - 32600, "north"
    if 32701 <= epsg <= 32760:
        return epsg - 32700, "south"
    return None


def convert_pixel(x: float, y: float, *, source: str, target: str) -> tuple[float, float]:
    """Move one image mark between the two pixel-origin conventions."""

    if source not in PIXEL_ORIGINS or target not in PIXEL_ORIGINS:
        raise ValueError("pixel origin must be 'corner' or 'center'")
    shift = 0.0 if source == target else (0.5 if target == "corner" else -0.5)
    return x + shift, y + shift


def _hull_area(points: Sequence[tuple[float, float]]) -> float:
    unique = sorted(set(points))
    if len(unique) < 3:
        return 0.0

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) > 1 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) > 1 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    # Shift to the first vertex: UTM magnitudes would otherwise cost digits.
    ox, oy = hull[0]
    area = 0.0
    for index, (x, y) in enumerate(hull):
        nx, ny = hull[(index + 1) % len(hull)]
        area += (x - ox) * (ny - oy) - (nx - ox) * (y - oy)
    return abs(area) / 2.0


def canonical_json(document: Mapping[str, Any]) -> str:
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def content_sha256(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(document).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Validation


def _unknown_keys(value: Mapping[str, Any], allowed: set[str], where: str, issues: list[dict[str, Any]]) -> None:
    extra = sorted(str(key) for key in value if key not in allowed)
    if extra:
        issues.append(_issue("unknown_field", f"{where} has unrecognised field(s): {', '.join(extra)}", fields=extra))


def _validate_coordinate_system(raw: Any, issues: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"epsg": None, "units": "metre", "vertical": {"kind": "unknown", "datum": None}, "epoch": None}
    if not isinstance(raw, Mapping):
        issues.append(_issue("crs_invalid", "coordinate_system must state the EPSG code, units and vertical datum"))
        return result
    _unknown_keys(raw, _CRS_KEYS, "coordinate_system", issues)
    epsg = raw.get("epsg")
    if isinstance(epsg, bool) or not isinstance(epsg, int) or not 1024 <= epsg <= 32767:
        issues.append(_issue("crs_invalid", "coordinate_system.epsg must be the integer EPSG code of a projected metric system"))
    else:
        result["epsg"] = epsg
    if raw.get("units") != "metre":
        issues.append(_issue("units_invalid", "coordinate_system.units must be 'metre'; convert feet before import"))
    vertical = raw.get("vertical")
    if not isinstance(vertical, Mapping):
        issues.append(_issue("vertical_invalid", "coordinate_system.vertical must state kind and datum (kind may be 'unknown')"))
    else:
        _unknown_keys(vertical, _VERTICAL_KEYS, "coordinate_system.vertical", issues)
        kind = vertical.get("kind")
        datum = vertical.get("datum")
        if kind not in VERTICAL_KINDS:
            issues.append(_issue("vertical_invalid", f"coordinate_system.vertical.kind must be one of {', '.join(VERTICAL_KINDS)}"))
        elif kind == "unknown":
            if datum is not None:
                issues.append(_issue("vertical_invalid", "an unknown vertical kind cannot name a datum; state the kind or omit the datum"))
        else:
            named = _text(datum, limit=120)
            if named is None or named.casefold() in {"unknown", "unspecified", "tbd"}:
                issues.append(_issue("vertical_invalid", f"a {kind} height needs the name of its datum (for example the geoid model or ellipsoid)"))
            result["vertical"] = {"kind": kind, "datum": named}
    epoch = raw.get("epoch")
    if epoch is not None:
        named = _text(epoch, limit=32)
        if named is None:
            issues.append(_issue("date_invalid", "coordinate_system.epoch must be a short text such as '2010.0' or an ISO date"))
        result["epoch"] = named
    return result


def _validate_survey(raw: Any, issues: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {key: None for key in sorted(_SURVEY_KEYS)}
    if raw is None:
        return result
    if not isinstance(raw, Mapping):
        issues.append(_issue("survey_invalid", "survey must be an object describing how and when the points were surveyed"))
        return result
    _unknown_keys(raw, _SURVEY_KEYS, "survey", issues)
    for key in ("method", "instrument", "note"):
        if raw.get(key) is not None:
            value = _text(raw.get(key))
            if value is None:
                issues.append(_issue("survey_invalid", f"survey.{key} must be plain text of at most 400 characters"))
            result[key] = value
    if raw.get("surveyed_on") is not None:
        value = _iso_date(raw.get("surveyed_on"))
        if value is None:
            issues.append(_issue("date_invalid", "survey.surveyed_on must be an ISO date such as 2026-05-02"))
        result["surveyed_on"] = value
    return result


def _validate_accuracy(raw: Any, point_id: str, issues: list[dict[str, Any]]) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        issues.append(_issue("accuracy_invalid", f"{point_id}: accuracy must be an object or null", point=point_id))
        return None
    _unknown_keys(raw, _ACCURACY_KEYS, f"{point_id}: accuracy", issues)
    horizontal = _number(raw.get("horizontal_rmse_m"))
    vertical = _number(raw.get("vertical_rmse_m"))
    basis = _text(raw.get("basis"), limit=200)
    if horizontal is None or not 0 < horizontal <= 100 or vertical is None or not 0 < vertical <= 100:
        issues.append(_issue(
            "accuracy_invalid",
            f"{point_id}: accuracy needs horizontal_rmse_m and vertical_rmse_m as positive metres",
            point=point_id,
        ))
        return None
    if basis is None:
        issues.append(_issue(
            "accuracy_invalid",
            f"{point_id}: accuracy.basis must say where the figures come from (for example the receiver report)",
            point=point_id,
        ))
        return None
    return {"horizontal_rmse_m": horizontal, "vertical_rmse_m": vertical, "basis": basis}


def _validate_observations(raw: Any, point_id: str, issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        issues.append(_issue("observation_invalid", f"{point_id}: observations must be a list", point=point_id))
        return []
    if len(raw) > MAX_OBSERVATIONS_PER_POINT:
        issues.append(_issue("observation_invalid", f"{point_id}: more than {MAX_OBSERVATIONS_PER_POINT} observations", point=point_id))
        return []
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            issues.append(_issue("observation_invalid", f"{point_id}: observation {index + 1} is not an object", point=point_id))
            continue
        _unknown_keys(item, _OBSERVATION_KEYS, f"{point_id}: observation {index + 1}", issues)
        image = item.get("image")
        name = image.strip() if isinstance(image, str) else ""
        if (
            not name or name != image or len(name) > 255 or name in {".", ".."}
            or any(char in name for char in "/\\") or any(ord(char) < 32 for char in name)
        ):
            issues.append(_issue(
                "observation_invalid",
                f"{point_id}: observation {index + 1} must name the photo by its file name alone",
                point=point_id,
            ))
            continue
        x, y = _number(item.get("x")), _number(item.get("y"))
        if x is None or y is None or not -1 <= x <= 1_000_000 or not -1 <= y <= 1_000_000:
            issues.append(_issue("observation_invalid", f"{point_id}: {name} needs finite pixel coordinates x and y", point=point_id, image=name))
            continue
        sigma = item.get("sigma_px")
        if sigma is not None:
            sigma_value = _number(sigma)
            if sigma_value is None or not 0 < sigma_value <= 1000:
                issues.append(_issue("observation_invalid", f"{point_id}: {name} sigma_px must be a positive number of pixels or null", point=point_id, image=name))
                continue
            sigma = sigma_value
        if name in seen:
            issues.append(_issue("observation_duplicate", f"{point_id}: {name} is marked more than once", point=point_id, image=name))
            continue
        seen.add(name)
        result.append({"image": name, "x": x, "y": y, "sigma_px": sigma})
    return sorted(result, key=lambda item: item["image"])


def validate(document: Any) -> SurveyPoints:
    """Admit a survey-points document, or raise with every reason it is refused."""

    issues: list[dict[str, Any]] = []
    if not isinstance(document, Mapping):
        raise SurveyPointsError([_issue("schema_unsupported", "survey points must be a JSON object")])
    if document.get("schema") != SCHEMA:
        raise SurveyPointsError([_issue("schema_unsupported", f"schema must be {SCHEMA!r}", found=document.get("schema"))])
    _unknown_keys(document, _TOP_KEYS, "document", issues)
    crs = _validate_coordinate_system(document.get("coordinate_system"), issues)
    survey = _validate_survey(document.get("survey"), issues)

    raw_points = document.get("points")
    if not isinstance(raw_points, list) or not raw_points:
        issues.append(_issue("points_missing", "points must be a non-empty list"))
        raw_points = []
    if len(raw_points) > MAX_POINTS:
        raise SurveyPointsError([_issue("too_many_points", f"a file may hold at most {MAX_POINTS} points")])

    utm = wgs84_utm_zone(crs["epsg"]) if isinstance(crs["epsg"], int) else None
    points: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}
    for index, raw in enumerate(raw_points):
        if not isinstance(raw, Mapping):
            issues.append(_issue("point_invalid", f"point {index + 1} is not an object"))
            continue
        identifier = raw.get("id")
        if not isinstance(identifier, str) or not _ID_PATTERN.fullmatch(identifier):
            issues.append(_issue(
                "id_invalid",
                f"point {index + 1}: id must be 1-64 letters, digits, '.', '_' or '-' and start with a letter or digit",
                found=identifier if isinstance(identifier, str) else None,
            ))
            continue
        folded = identifier.casefold()
        if folded in seen_ids:
            issues.append(_issue("id_duplicate", f"{identifier}: the id is used more than once (ids differing only in case count as one)", point=identifier, other=seen_ids[folded]))
            continue
        seen_ids[folded] = identifier
        _unknown_keys(raw, _POINT_KEYS, identifier, issues)
        role, kind = raw.get("role"), raw.get("kind")
        if role not in ROLES:
            issues.append(_issue("role_invalid", f"{identifier}: role must be 'control' (may be fitted) or 'check' (withheld)", point=identifier))
        if kind not in KINDS:
            issues.append(_issue("kind_invalid", f"{identifier}: kind must be 'target' (a placed, signalised mark) or 'feature' (a natural detail)", point=identifier))
        easting, northing, height = (_number(raw.get(key)) for key in ("easting", "northing", "height"))
        if easting is None or northing is None or height is None:
            issues.append(_issue("coordinate_invalid", f"{identifier}: easting, northing and height must be finite numbers in metres", point=identifier))
            continue
        if not -500 <= height <= 9000:
            issues.append(_issue("coordinate_implausible", f"{identifier}: height {height:g} m is outside -500..9000 m", point=identifier))
        if utm is not None and (not 100_000 <= easting <= 900_000 or not 0 <= northing <= 10_000_000):
            swapped = 100_000 <= northing <= 900_000 and 0 <= easting <= 10_000_000
            issues.append(_issue(
                "coordinate_implausible",
                f"{identifier}: easting {easting:.3f}, northing {northing:.3f} is outside UTM zone {utm[0]} {utm[1]}"
                + (" (the two look swapped)" if swapped else ""),
                point=identifier,
            ))
        note = None
        if raw.get("note") is not None:
            note = _text(raw.get("note"))
            if note is None:
                issues.append(_issue("note_invalid", f"{identifier}: note must be plain text of at most 400 characters", point=identifier))
        points.append({
            "id": identifier,
            "role": role,
            "kind": kind,
            "easting": easting,
            "northing": northing,
            "height": height,
            "accuracy": _validate_accuracy(raw.get("accuracy"), identifier, issues),
            "note": note,
            "observations": _validate_observations(raw.get("observations"), identifier, issues),
        })
    points.sort(key=lambda item: item["id"])

    # One physical mark, one point: a sweep over easting finds every close pair.
    ordered = sorted(points, key=lambda item: item["easting"])
    for index, first in enumerate(ordered):
        for second in ordered[index + 1:]:
            if second["easting"] - first["easting"] >= SAME_LOCATION_TOLERANCE_M:
                break
            distance = math.hypot(second["easting"] - first["easting"], second["northing"] - first["northing"])
            if distance < SAME_LOCATION_TOLERANCE_M:
                pair = sorted((first["id"], second["id"]))
                issues.append(_issue(
                    "same_location",
                    f"{pair[0]} and {pair[1]} are {distance:.3f} m apart in plan; within {SAME_LOCATION_TOLERANCE_M} m they "
                    "are one physical mark, which may not appear twice or in both roles",
                    points=pair,
                ))

    observation_total = sum(len(point["observations"]) for point in points)
    pixel_origin = document.get("pixel_origin")
    if observation_total:
        if pixel_origin not in PIXEL_ORIGINS:
            issues.append(_issue(
                "pixel_origin_invalid",
                "pixel_origin must be 'corner' (image corner is 0,0; first pixel centre 0.5,0.5; COLMAP) or "
                "'center' (first pixel centre is 0,0; MicMac) when points carry image observations",
            ))
    elif pixel_origin is not None and pixel_origin not in PIXEL_ORIGINS:
        issues.append(_issue("pixel_origin_invalid", "pixel_origin must be 'corner', 'center' or omitted"))
    shared: dict[tuple[str, float, float], str] = {}
    for point in points:
        for observation in point["observations"]:
            key = (observation["image"], observation["x"], observation["y"])
            if key in shared:
                issues.append(_issue(
                    "observation_shared_pixel",
                    f"{shared[key]} and {point['id']} are marked at the same pixel of {observation['image']}",
                    points=sorted((shared[key], point["id"])), image=observation["image"],
                ))
            else:
                shared[key] = point["id"]

    if issues:
        raise SurveyPointsError(issues)

    normalised = {
        "schema": SCHEMA,
        "coordinate_system": crs,
        "survey": survey,
        "pixel_origin": pixel_origin if pixel_origin in PIXEL_ORIGINS else None,
        "points": points,
    }
    return SurveyPoints(
        document=normalised,
        sha256=content_sha256(normalised),
        summary=_summarise(normalised),
        limitations=tuple(_limitations(normalised)),
    )


def _summarise(document: Mapping[str, Any]) -> dict[str, Any]:
    points = document["points"]
    roles: dict[str, Any] = {}
    for role in ROLES:
        members = [point for point in points if point["role"] == role]
        positions = [(point["easting"], point["northing"]) for point in members]
        roles[role] = {
            "count": len(members),
            "targets": sum(1 for point in members if point["kind"] == "target"),
            "with_survey_accuracy": sum(1 for point in members if point["accuracy"] is not None),
            "observation_count": sum(len(point["observations"]) for point in members),
            "observed_in_two_or_more_images": sum(1 for point in members if len(point["observations"]) >= 2),
            "extent_m": (
                [min(p[0] for p in positions), min(p[1] for p in positions),
                 max(p[0] for p in positions), max(p[1] for p in positions)] if positions else None
            ),
            "hull_area_m2": _hull_area(positions) if positions else None,
        }
    epsg = document["coordinate_system"]["epsg"]
    utm = wgs84_utm_zone(epsg)
    return {
        "point_count": len(points),
        "roles": roles,
        "observation_count": sum(len(point["observations"]) for point in points),
        "image_count": len({observation["image"] for point in points for observation in point["observations"]}),
        "coordinate_system": {
            "epsg": epsg,
            "wgs84_utm": utm is not None,
            "zone": utm[0] if utm else None,
            "hemisphere": utm[1] if utm else None,
            "vertical_kind": document["coordinate_system"]["vertical"]["kind"],
        },
        "pixel_origin": document["pixel_origin"],
    }


def _limitations(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Facts that leave the file valid but limit what can later be claimed."""

    points = document["points"]
    crs = document["coordinate_system"]
    found: list[dict[str, Any]] = []

    def ids(predicate: Any) -> list[str]:
        return [point["id"] for point in points if predicate(point)]

    if not ids(lambda point: point["role"] == "check"):
        found.append(_issue("no_check_points", "No point is withheld as a check, so this file cannot support an independent accuracy statement."))
    if not ids(lambda point: point["role"] == "control"):
        found.append(_issue("no_control_points", "No point is marked as control; the file can only be used to check a map referenced some other way."))
    if crs["vertical"]["kind"] == "unknown":
        found.append(_issue("vertical_datum_unknown", "The vertical datum is not stated, so heights cannot be compared with a map and vertical accuracy cannot be assessed."))
    if wgs84_utm_zone(crs["epsg"]) is None:
        found.append(_issue(
            "crs_not_wgs84_utm",
            f"EPSG:{crs['epsg']} is not a WGS 84 / UTM zone. Map products are WGS 84 / UTM, and a different datum or "
            "realisation can differ by decimetres; coordinates need a stated transformation before they are compared.",
        ))
    if document["survey"]["surveyed_on"] is None:
        found.append(_issue("survey_date_missing", "The survey date is not stated, so a change of the site between survey and flight cannot be ruled out from the file."))
    without_accuracy = ids(lambda point: point["accuracy"] is None)
    if without_accuracy:
        found.append(_issue(
            "survey_accuracy_missing",
            f"{len(without_accuracy)} point(s) carry no survey accuracy, so it cannot be shown that they are accurate enough to judge a map.",
            points=without_accuracy,
        ))
    features = ids(lambda point: point["kind"] == "feature")
    if features:
        found.append(_issue(
            "natural_features",
            f"{len(features)} point(s) are natural features, not placed targets; identifying them in a photo is less certain.",
            points=features,
        ))
    unobserved = ids(lambda point: not point["observations"])
    if unobserved:
        found.append(_issue("points_without_observations", f"{len(unobserved)} point(s) are not marked in any photo.", points=unobserved))
    weak_control = ids(lambda point: point["role"] == "control" and len(point["observations"]) == 1)
    if weak_control:
        found.append(_issue(
            "control_marked_once",
            f"{len(weak_control)} control point(s) are marked in a single photo and cannot be located in three dimensions from photos.",
            points=weak_control,
        ))
    unsized = ids(lambda point: any(observation["sigma_px"] is None for observation in point["observations"]))
    if unsized:
        found.append(_issue(
            "marking_uncertainty_missing",
            f"{len(unsized)} point(s) have photo marks with no stated marking uncertainty.",
            points=unsized,
        ))
    return found


# --------------------------------------------------------------------------
# Reading and writing


def _read_bytes(path: str | Path) -> bytes:
    target = Path(path).expanduser()
    try:
        size = target.stat().st_size
    except OSError as exc:
        raise SurveyPointsError([_issue("file_unreadable", f"cannot read {target}: {exc}")]) from exc
    if size > MAX_FILE_BYTES:
        raise SurveyPointsError([_issue("file_too_large", f"{target.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MiB")])
    try:
        return target.read_bytes()
    except OSError as exc:
        raise SurveyPointsError([_issue("file_unreadable", f"cannot read {target}: {exc}")]) from exc


def _strict_json(text: str) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate field {key!r}")
            result[key] = value
        return result

    def constant(value: str) -> Any:
        raise ValueError(f"non-finite number {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def load(path: str | Path) -> SurveyPoints:
    """Read and admit a survey-points file, binding its bytes."""

    data = _read_bytes(path)
    try:
        document = _strict_json(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise SurveyPointsError([_issue("json_invalid", f"{Path(path).name} is not valid JSON: {exc}")]) from exc
    admitted = validate(document)
    return SurveyPoints(
        document=admitted.document,
        sha256=admitted.sha256,
        summary=admitted.summary,
        limitations=admitted.limitations,
        source={
            "path": str(Path(path).expanduser().resolve(strict=False)),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        },
    )


def write_new(path: str | Path, points: SurveyPoints) -> Path:
    """Write the document to a file that must not exist yet."""

    target = Path(path).expanduser()
    content = json.dumps(points.document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return target


def report(points: SurveyPoints) -> dict[str, Any]:
    """What a caller may show or record about an admitted file."""

    return {
        "schema": SCHEMA,
        "content_sha256": points.sha256,
        "source": points.source,
        "summary": points.summary,
        "limitations": list(points.limitations),
    }


# --------------------------------------------------------------------------
# Surveyor CSV tables


def _csv_rows(path: str | Path, delimiter: str, required: Sequence[str], optional: Sequence[str]) -> tuple[list[dict[str, str]], list[str]]:
    if len(delimiter) != 1:
        raise SurveyPointsError([_issue("csv_invalid", "the delimiter must be a single character")])
    try:
        text = _read_bytes(path).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SurveyPointsError([_issue("csv_invalid", f"{Path(path).name} is not UTF-8 text: {exc}")]) from exc
    try:
        table = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))
    except csv.Error as exc:
        raise SurveyPointsError([_issue("csv_invalid", f"{Path(path).name} cannot be read as a table: {exc}")]) from exc
    if not table:
        raise SurveyPointsError([_issue("csv_invalid", f"{Path(path).name} is empty")])
    names = [cell.strip().casefold() for cell in table[0]]
    if len(set(names)) != len(names):
        raise SurveyPointsError([_issue("csv_invalid", f"{Path(path).name} repeats a column name")])
    missing = [name for name in required if name not in names]
    if missing:
        other = next((mark for mark in (";", "\t", ",") if mark != delimiter and len(names) == 1 and mark in names[0]), None)
        raise SurveyPointsError([_issue(
            "csv_invalid",
            f"{Path(path).name} needs the column(s) {', '.join(missing)}; found {', '.join(names) or 'none'}"
            + (f" (the header looks separated by {other!r}; state that delimiter)" if other else ""),
        )])
    known = set(required) | set(optional)
    rows: list[dict[str, str]] = []
    for line, cells in enumerate(table[1:], start=2):
        if not any(cell.strip() for cell in cells):
            continue
        if len(cells) != len(names):
            raise SurveyPointsError([_issue("csv_invalid", f"{Path(path).name} row {line} has {len(cells)} cells for {len(names)} columns")])
        row = {name: cell.strip() for name, cell in zip(names, cells) if name in known}
        row["__line__"] = str(line)
        rows.append(row)
    return rows, [name for name in names if name not in known]


def _csv_number(row: Mapping[str, str], column: str, file_name: str, issues: list[dict[str, Any]]) -> float | None:
    raw = row.get(column, "")
    if "," in raw:
        issues.append(_issue(
            "csv_invalid",
            f"{file_name} row {row['__line__']}: {column} '{raw}' uses a comma; write decimals with a point and no thousands separator",
        ))
        return None
    try:
        value = float(raw)
    except ValueError:
        issues.append(_issue("csv_invalid", f"{file_name} row {row['__line__']}: {column} '{raw}' is not a number"))
        return None
    if not math.isfinite(value):
        issues.append(_issue("csv_invalid", f"{file_name} row {row['__line__']}: {column} is not finite"))
        return None
    return value


def _assign_roles(identifiers: Sequence[str], check_ids: Iterable[str] | None, all_control: bool) -> dict[str, str]:
    """Roles are never guessed: every point is named a check or declared control."""

    checks = {str(item) for item in (check_ids or ())}
    if all_control and checks:
        raise SurveyPointsError([_issue("role_invalid", "choose either all points as control or a list of check ids, not both")])
    if not all_control and not checks:
        raise SurveyPointsError([_issue(
            "role_invalid",
            "no roles were given: supply a role column, name the withheld check ids, or state that every point is control",
        )])
    unknown = sorted(checks - set(identifiers))
    if unknown:
        raise SurveyPointsError([_issue("role_invalid", f"check id(s) not among the points: {', '.join(unknown)}", points=unknown)])
    return {identifier: ("check" if identifier in checks else "control") for identifier in identifiers}


def from_csv(
    points_csv: str | Path,
    observations_csv: str | Path | None = None,
    *,
    epsg: int,
    vertical_kind: str,
    vertical_datum: str | None = None,
    pixel_origin: str | None = None,
    kind: str | None = None,
    check_ids: Iterable[str] | None = None,
    all_control: bool = False,
    accuracy_basis: str | None = None,
    surveyed_on: str | None = None,
    survey_method: str | None = None,
    delimiter: str = ",",
) -> tuple[SurveyPoints, list[str]]:
    """Build a document from a point table and an optional table of photo marks.

    Point columns: ``id, easting, northing, height`` and optionally ``role, kind,
    horizontal_rmse_m, vertical_rmse_m, accuracy_basis, note``.  Mark columns:
    ``id, image, x, y`` and optionally ``sigma_px``.  Returns the admitted
    points and the names of any columns that were not used.
    """

    file_name = Path(points_csv).name
    rows, ignored = _csv_rows(
        points_csv, delimiter, ("id", "easting", "northing", "height"),
        ("role", "kind", "horizontal_rmse_m", "vertical_rmse_m", "accuracy_basis", "note"),
    )
    if not rows:
        raise SurveyPointsError([_issue("points_missing", f"{file_name} has no points")])
    issues: list[dict[str, Any]] = []
    has_role = "role" in rows[0]
    has_kind = "kind" in rows[0]
    if has_role and (check_ids is not None or all_control):
        raise SurveyPointsError([_issue("role_invalid", f"{file_name} already has a role column; do not also assign roles separately")])
    if has_kind and kind is not None:
        raise SurveyPointsError([_issue("kind_invalid", f"{file_name} already has a kind column; do not also state a kind separately")])
    if not has_kind and kind is None:
        raise SurveyPointsError([_issue("kind_invalid", "no kind was given: supply a kind column or state whether the points are targets or features")])
    roles = None if has_role else _assign_roles([row["id"] for row in rows], check_ids, all_control)
    points: list[dict[str, Any]] = []
    for row in rows:
        easting = _csv_number(row, "easting", file_name, issues)
        northing = _csv_number(row, "northing", file_name, issues)
        height = _csv_number(row, "height", file_name, issues)
        accuracy = None
        horizontal_raw, vertical_raw = row.get("horizontal_rmse_m", ""), row.get("vertical_rmse_m", "")
        if horizontal_raw or vertical_raw:
            if not (horizontal_raw and vertical_raw):
                issues.append(_issue("csv_invalid", f"{file_name} row {row['__line__']}: give both horizontal_rmse_m and vertical_rmse_m or neither"))
            else:
                accuracy = {
                    "horizontal_rmse_m": _csv_number(row, "horizontal_rmse_m", file_name, issues),
                    "vertical_rmse_m": _csv_number(row, "vertical_rmse_m", file_name, issues),
                    "basis": row.get("accuracy_basis") or accuracy_basis,
                }
        points.append({
            "id": row["id"],
            "role": row["role"].casefold() if has_role else roles[row["id"]] if roles and row["id"] in roles else None,
            "kind": (row["kind"].casefold() if has_kind else kind),
            "easting": easting,
            "northing": northing,
            "height": height,
            "accuracy": accuracy,
            "note": row.get("note") or None,
            "observations": [],
        })
    unused = [f"{file_name}: {name}" for name in ignored]
    if observations_csv is not None:
        marks_name = Path(observations_csv).name
        mark_rows, mark_ignored = _csv_rows(observations_csv, delimiter, ("id", "image", "x", "y"), ("sigma_px",))
        unused.extend(f"{marks_name}: {name}" for name in mark_ignored)
        by_id = {point["id"]: point for point in points}
        for row in mark_rows:
            if row["id"] not in by_id:
                issues.append(_issue("observation_invalid", f"{marks_name} row {row['__line__']}: no surveyed point is called '{row['id']}'"))
                continue
            sigma = _csv_number(row, "sigma_px", marks_name, issues) if row.get("sigma_px") else None
            by_id[row["id"]]["observations"].append({
                "image": row["image"],
                "x": _csv_number(row, "x", marks_name, issues),
                "y": _csv_number(row, "y", marks_name, issues),
                "sigma_px": sigma,
            })
    if issues:
        raise SurveyPointsError(issues)
    document = {
        "schema": SCHEMA,
        "coordinate_system": {
            "epsg": epsg,
            "units": "metre",
            "vertical": {"kind": vertical_kind, "datum": vertical_datum},
        },
        "survey": {"method": survey_method, "surveyed_on": surveyed_on},
        "pixel_origin": pixel_origin,
        "points": points,
    }
    return validate(document), unused


# --------------------------------------------------------------------------
# MicMac ground-control XML


class _DeclarationFound(Exception):
    pass


def _refuse_declaration(*_arguments: Any) -> None:
    raise _DeclarationFound()


def _parse_xml(path: str | Path, root_tag: str) -> ET.Element:
    data = _read_bytes(path)
    name = Path(path).name
    # Ground-control files are plain element trees.  A first pass with the bare
    # parser stops at any document type or entity declaration, in whatever
    # encoding the file uses, before anything could be expanded.
    probe = expat.ParserCreate()
    probe.StartDoctypeDeclHandler = _refuse_declaration
    probe.EntityDeclHandler = _refuse_declaration
    try:
        probe.Parse(data, True)
        root = ET.fromstring(data)
    except _DeclarationFound:
        raise SurveyPointsError([_issue(
            "xml_invalid", f"{name} declares a document type or entities, which a ground-control file never needs",
        )]) from None
    except (expat.ExpatError, ET.ParseError) as exc:
        raise SurveyPointsError([_issue("xml_invalid", f"{name} is not well-formed XML: {exc}")]) from exc
    if root.tag == root_tag:
        return root
    nested = root.find(f".//{root_tag}")
    if nested is None:
        raise SurveyPointsError([_issue("xml_invalid", f"{Path(path).name} holds no <{root_tag}> element")])
    return nested


def _floats(text: str | None, count: int) -> tuple[float, ...] | None:
    try:
        values = tuple(float(part) for part in (text or "").split())
    except ValueError:
        return None
    return values if len(values) == count and all(math.isfinite(value) for value in values) else None


def _micmac_ground(path: str | Path) -> list[dict[str, Any]]:
    root = _parse_xml(path, "DicoAppuisFlottant")
    name = Path(path).name
    points: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for index, element in enumerate(root.findall("OneAppuisDAF"), start=1):
        label = (element.findtext("NamePt") or "").strip()
        position = _floats(element.findtext("Pt"), 3)
        stated = _floats(element.findtext("Incertitude"), 3)
        if not label or position is None or stated is None:
            issues.append(_issue("xml_invalid", f"{name}: point {index} needs NamePt, Pt (three numbers) and Incertitude (three numbers)"))
            continue
        points.append({"name": label, "position": position, "incertitude": stated})
    if issues:
        raise SurveyPointsError(issues)
    return points


def _micmac_measures(path: str | Path) -> list[dict[str, Any]]:
    root = _parse_xml(path, "SetOfMesureAppuisFlottants")
    name = Path(path).name
    marks: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for block in root.findall("MesureAppuiFlottant1Im"):
        image = (block.findtext("NameIm") or "").strip()
        default_precision = _floats(block.findtext("PrecPointeByIm"), 1)
        if not image:
            issues.append(_issue("xml_invalid", f"{name}: an image block has no NameIm"))
            continue
        for element in block.findall("OneMesureAF1I"):
            label = (element.findtext("NamePt") or "").strip()
            position = _floats(element.findtext("PtIm"), 2)
            precision = _floats(element.findtext("PrecPointe"), 1) or default_precision
            if not label or position is None:
                issues.append(_issue("xml_invalid", f"{name}: a mark on {image} needs NamePt and PtIm (two numbers)"))
                continue
            # MicMac uses a stated precision only when it is positive.
            stated = precision[0] if precision and precision[0] > 0 else None
            marks.append({"image": image, "name": label, "pixel": position, "precision": stated})
    if issues:
        raise SurveyPointsError(issues)
    return marks


def from_micmac_xml(
    ground_xml: str | Path,
    measures_xml: str | Path,
    *,
    epsg: int,
    vertical_kind: str,
    vertical_datum: str | None = None,
    kind: str,
    check_ids: Iterable[str] | None = None,
    all_control: bool = False,
    incertitude_is_survey_accuracy: bool = False,
    accuracy_basis: str | None = None,
    surveyed_on: str | None = None,
    survey_method: str | None = None,
) -> SurveyPoints:
    """Build a document from MicMac's ground-point and image-measurement files.

    MicMac files name no roles, so the caller must: either list the ids to
    withhold as checks or state that every point is control.  ``Incertitude`` is
    often the placeholder ``1 1 1`` scaled later by the bundle step, so it is
    read as survey accuracy only when the caller says it is one.
    """

    ground = _micmac_ground(ground_xml)
    marks = _micmac_measures(measures_xml)
    names = [item["name"] for item in ground]
    roles = _assign_roles(names, check_ids, all_control)
    unknown = sorted({mark["name"] for mark in marks} - set(names))
    if unknown:
        raise SurveyPointsError([_issue(
            "observation_invalid",
            f"{Path(measures_xml).name} marks point(s) that {Path(ground_xml).name} does not survey: {', '.join(unknown)}",
            points=unknown,
        )])
    if incertitude_is_survey_accuracy and not accuracy_basis:
        raise SurveyPointsError([_issue("accuracy_invalid", "state where the Incertitude figures come from when reading them as survey accuracy")])
    marks_of: dict[str, list[dict[str, Any]]] = {}
    for mark in marks:
        marks_of.setdefault(mark["name"], []).append(mark)
    points = []
    for item in ground:
        accuracy = None
        if incertitude_is_survey_accuracy:
            sx, sy, sz = item["incertitude"]
            accuracy = {"horizontal_rmse_m": math.hypot(sx, sy), "vertical_rmse_m": sz, "basis": accuracy_basis}
        points.append({
            "id": item["name"],
            "role": roles.get(item["name"]),
            "kind": kind,
            "easting": item["position"][0],
            "northing": item["position"][1],
            "height": item["position"][2],
            "accuracy": accuracy,
            "observations": [
                {"image": mark["image"], "x": mark["pixel"][0], "y": mark["pixel"][1], "sigma_px": mark["precision"]}
                for mark in marks_of.get(item["name"], ())
            ],
        })
    return validate({
        "schema": SCHEMA,
        "coordinate_system": {
            "epsg": epsg,
            "units": "metre",
            "vertical": {"kind": vertical_kind, "datum": vertical_datum},
        },
        "survey": {"method": survey_method, "surveyed_on": surveyed_on},
        # Measured: MicMac numbers pixel centres from zero (see the module note).
        "pixel_origin": "center" if marks else None,
        "points": points,
    })


def _xml_number(value: float) -> str:
    return repr(float(value))


def to_micmac_xml(points: SurveyPoints, *, role: str, incertitude: str, min_observations: int = 2) -> MicmacFiles:
    """MicMac ground and measurement XML for the points of exactly one role.

    A fit must never be handed a check point, so the role is required and only
    that role is written.  Points marked in fewer than ``min_observations``
    photos are left out and listed with the reason, never dropped silently.

    MicMac multiplies each point's ``Incertitude`` by the ground-uncertainty
    argument it is run with, so what is written and how MicMac is run must be
    chosen together.  ``incertitude`` is therefore required:

    ``survey``       each point's own survey accuracy (equal, uncorrelated
                     easting and northing errors assumed).  Right only for a
                     multiplier of 1.  A control point without survey accuracy
                     cannot be weighted and refuses the export; a check point is
                     only compared, so it falls back to ``1 1 1``.
    ``placeholder``  ``1 1 1`` for every point, leaving the multiplier as the
                     ground sigma in metres.  This is what the build's existing
                     ground-control fields expect: they pass 0.01, which would
                     shrink real sigmas a hundredfold.

    A mark with a stated uncertainty is written with ``PrecPointe`` in either
    mode; the others fall back to MicMac's global image uncertainty.
    """

    if role not in ROLES:
        raise ValueError("role must be 'control' or 'check'")
    if incertitude not in INCERTITUDE_MODES:
        raise ValueError("incertitude must be 'survey' or 'placeholder'")
    if min_observations < 1:
        raise ValueError("min_observations must be at least 1")
    origin = points.document["pixel_origin"]
    members = points.points(role)
    excluded: dict[str, str] = {}
    included: list[dict[str, Any]] = []
    for point in members:
        seen = len(point["observations"])
        if seen < min_observations:
            excluded[point["id"]] = f"marked in {seen} photo(s); at least {min_observations} are needed"
        else:
            included.append(point)
    refusals: list[dict[str, Any]] = []
    if role == "control" and incertitude == "survey":
        unweighted = [point["id"] for point in included if point["accuracy"] is None]
        if unweighted:
            refusals.append(_issue(
                "accuracy_invalid",
                f"control point(s) without survey accuracy cannot be weighted in a fit: {', '.join(unweighted)}",
                points=unweighted,
            ))
    # MicMac's reader is not known to decode XML character references, so a name
    # that would need one cannot be written faithfully and is refused instead.
    unwritable = sorted({
        observation["image"] for point in included for observation in point["observations"]
        if any(char in observation["image"] for char in "<>&")
    })
    if unwritable:
        refusals.append(_issue(
            "observation_invalid",
            f"photo name(s) containing '<', '>' or '&' cannot be written for MicMac: {', '.join(unwritable)}",
            images=unwritable,
        ))
    if refusals:
        raise SurveyPointsError(refusals)
    ground = ['<?xml version="1.0" ?>', "<DicoAppuisFlottant>"]
    for point in included:
        if incertitude == "placeholder" or point["accuracy"] is None:
            stated = (1.0, 1.0, 1.0)
        else:
            per_axis = point["accuracy"]["horizontal_rmse_m"] / math.sqrt(2.0)
            stated = (per_axis, per_axis, point["accuracy"]["vertical_rmse_m"])
        ground += [
            "     <OneAppuisDAF>",
            f"          <Pt>{_xml_number(point['easting'])} {_xml_number(point['northing'])} {_xml_number(point['height'])}</Pt>",
            f"          <NamePt>{point['id']}</NamePt>",
            f"          <Incertitude>{' '.join(_xml_number(value) for value in stated)}</Incertitude>",
            "     </OneAppuisDAF>",
        ]
    ground.append("</DicoAppuisFlottant>")

    by_image: dict[str, list[tuple[str, float, float, float | None]]] = {}
    for point in included:
        for observation in point["observations"]:
            x, y = convert_pixel(observation["x"], observation["y"], source=origin, target="center")
            by_image.setdefault(observation["image"], []).append((point["id"], x, y, observation["sigma_px"]))
    measures = ['<?xml version="1.0" ?>', "<SetOfMesureAppuisFlottants>"]
    for image in sorted(by_image):
        measures += ["     <MesureAppuiFlottant1Im>", f"          <NameIm>{image}</NameIm>"]
        for identifier, x, y, sigma in sorted(by_image[image], key=lambda mark: mark[0]):
            measures.append("          <OneMesureAF1I>")
            if sigma is not None:
                measures.append(f"               <PrecPointe>{_xml_number(sigma)}</PrecPointe>")
            measures += [
                f"               <NamePt>{identifier}</NamePt>",
                f"               <PtIm>{_xml_number(x)} {_xml_number(y)}</PtIm>",
                "          </OneMesureAF1I>",
            ]
        measures.append("     </MesureAppuiFlottant1Im>")
    measures.append("</SetOfMesureAppuisFlottants>")
    return MicmacFiles(
        role=role,
        incertitude=incertitude,
        ground_xml="\n".join(ground) + "\n",
        measures_xml="\n".join(measures) + "\n",
        included=tuple(point["id"] for point in included),
        excluded=excluded,
    )


def describe_micmac_ground_control(
    ground_xml: str | Path | None,
    measures_xml: str | Path | None,
    *,
    ground_uncertainty_multiplier: float | None = None,
    image_uncertainty_px: float | None = None,
) -> dict[str, Any]:
    """Evidence record for a build that is handed MicMac ground-control files.

    Those files name no roles and the engine hands every point in them to the
    fit, so the record says exactly that: every point is control, none is
    withheld.  It keeps the two weights as MicMac receives them, with MicMac's
    meaning for each, and the ground sigma they amount to.  Whether the fit was
    then applied is the caller's to record.  Describing never raises: a file that
    cannot be read is recorded as such, and the engine, which parses the files
    itself, is not held up.
    """

    multiplier = _number(ground_uncertainty_multiplier)
    record: dict[str, Any] = {
        "schema": GROUND_CONTROL_EVIDENCE_SCHEMA,
        "source": "micmac_xml",
        "status": "unreadable",
        "roles": {"control": None, "check": 0},
        "withheld_check_count": 0,
        "role_basis": "MicMac ground-control files name no roles; the engine hands every point in them to the fit.",
        "statement": ALL_POINTS_FITTED_STATEMENT,
        "weights_passed_to_micmac": {
            "ground_uncertainty_multiplier": multiplier,
            "image_uncertainty_px": _number(image_uncertainty_px),
            "meaning": (
                "MicMac multiplies each point's stated Incertitude by the ground multiplier to get the "
                "ground sigma in metres; the image value is a sigma in pixels."
            ),
        },
        "files": {},
    }
    try:
        for label, path in (("ground", ground_xml), ("measures", measures_xml)):
            if not path:
                raise SurveyPointsError([_issue("file_unreadable", f"no {label} file was supplied")])
            data = _read_bytes(path)
            record["files"][label] = {
                "path": str(Path(path).expanduser().resolve(strict=False)),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        ground = _micmac_ground(ground_xml)  # type: ignore[arg-type]
        marks = _micmac_measures(measures_xml)  # type: ignore[arg-type]
    except Exception as exc:  # Evidence only: nothing here may stop a build.
        record["reason"] = str(exc) or type(exc).__name__
        return record
    names = [item["name"] for item in ground]
    entries: dict[str, int] = {}
    for name in names:
        entries[name] = entries.get(name, 0) + 1
    counts: dict[str, int] = {}
    for mark in marks:
        counts[mark["name"]] = counts.get(mark["name"], 0) + 1
    stated = [item["incertitude"] for item in ground]
    bounds = {
        "minimum": [min(item[axis] for item in stated) for axis in range(3)],
        "maximum": [max(item[axis] for item in stated) for axis in range(3)],
    } if stated else None
    record.update({
        "status": "described",
        "roles": {"control": len(names), "check": 0},
        "point_count": len(names),
        "point_ids": names[:500],
        "measurement_count": len(marks),
        "image_count": len({mark["image"] for mark in marks}),
        "points_marked_in_two_or_more_images": sum(1 for name in names if counts.get(name, 0) >= 2),
        "points_without_marks": sorted(name for name in names if not counts.get(name))[:500],
        "marks_for_unsurveyed_points": sorted(set(counts) - set(names))[:500],
        "repeated_point_names": sorted(name for name, times in entries.items() if times > 1)[:500],
        "pixel_origin": "center",
        "stated_incertitude": bounds,
        "effective_ground_sigma_m": {
            key: [multiplier * value for value in values] for key, values in bounds.items()
        } if bounds and multiplier is not None else None,
    })
    return record


# --------------------------------------------------------------------------
# Checking the marks against the photographs


def check_against_photos(points: SurveyPoints, photos_dir: str | Path) -> list[dict[str, Any]]:
    """Problems that only show once the photographs are at hand.

    Marks are coordinates on the stored raster.  A photo whose EXIF orientation
    asks a viewer to rotate it may have been marked on the rotated view, which
    would put the mark somewhere else on the stored raster, so such photos are
    reported rather than trusted.
    """

    from PIL import Image

    directory = Path(photos_dir).expanduser()
    try:
        present = {item.name for item in directory.iterdir() if item.is_file()}
    except OSError as exc:
        return [_issue("photos_unreadable", f"cannot list {directory}: {exc}")]
    folded = {name.casefold(): name for name in present}
    origin = points.document["pixel_origin"]
    issues: list[dict[str, Any]] = []
    sizes: dict[str, tuple[int, int, int] | None] = {}
    for point in points.document["points"]:
        for observation in point["observations"]:
            image = observation["image"]
            if image not in present:
                near = folded.get(image.casefold())
                issues.append(_issue(
                    "photo_missing",
                    f"{point['id']}: {image} is not in the photo folder" + (f" (found {near})" if near else ""),
                    point=point["id"], image=image,
                ))
                continue
            if image not in sizes:
                try:
                    with Image.open(directory / image) as handle:
                        sizes[image] = (handle.width, handle.height, int(handle.getexif().get(274, 1) or 1))
                except Exception as exc:  # Pillow raises format-specific errors.
                    sizes[image] = None
                    issues.append(_issue("photo_unreadable", f"{image} cannot be opened: {exc}", image=image))
            size = sizes[image]
            if size is None:
                continue
            width, height, orientation = size
            x, y = convert_pixel(observation["x"], observation["y"], source=origin, target="corner")
            if not (0 <= x <= width and 0 <= y <= height):
                issues.append(_issue(
                    "mark_outside_photo",
                    f"{point['id']}: the mark on {image} is outside its {width} x {height} raster",
                    point=point["id"], image=image,
                ))
            if orientation != 1:
                issues.append(_issue(
                    "photo_rotated_by_exif",
                    f"{point['id']}: {image} has EXIF orientation {orientation}; confirm the mark was made on the stored, unrotated raster",
                    point=point["id"], image=image,
                ))
    return issues


# --------------------------------------------------------------------------
# Command line


def _print(value: Any) -> None:
    sys.stdout.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _add_declarations(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epsg", required=True, type=int, help="EPSG code of the projected metric coordinate system")
    parser.add_argument("--vertical-kind", required=True, choices=VERTICAL_KINDS)
    parser.add_argument("--vertical-datum", help="name of the geoid model or ellipsoid; required unless the kind is unknown")
    parser.add_argument("--kind", choices=KINDS, help="whether the points are placed targets or natural features")
    roles = parser.add_mutually_exclusive_group()
    roles.add_argument("--check-ids", help="comma-separated ids to withhold as checks; every other point is control")
    roles.add_argument("--all-control", action="store_true", help="every point is control; nothing is withheld")
    parser.add_argument("--accuracy-basis", help="where the survey accuracy figures come from")
    parser.add_argument("--surveyed-on", help="ISO date of the field survey")
    parser.add_argument("--survey-method")
    parser.add_argument("--out", required=True, type=Path, help="file to create; an existing file is never replaced")


def _check_ids(raw: str | None) -> list[str] | None:
    return [item.strip() for item in raw.split(",") if item.strip()] if raw is not None else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dronestrata.survey_points", description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("validate", help="admit a survey-points file and report what limits it")
    check.add_argument("file", type=Path)
    check.add_argument("--photos", type=Path, help="photo folder to check the marks against")

    table = commands.add_parser("import-csv", help="build a file from surveyor CSV tables")
    table.add_argument("--points", required=True, type=Path)
    table.add_argument("--observations", type=Path)
    table.add_argument("--pixel-origin", choices=PIXEL_ORIGINS, help="origin of the photo marks; required with --observations")
    table.add_argument("--delimiter", default=",")
    _add_declarations(table)

    micmac = commands.add_parser("import-micmac", help="build a file from MicMac ground and measurement XML")
    micmac.add_argument("--ground", required=True, type=Path)
    micmac.add_argument("--measures", required=True, type=Path)
    micmac.add_argument("--incertitude-is-survey-accuracy", action="store_true")
    _add_declarations(micmac)

    export = commands.add_parser("export-micmac", help="write MicMac XML for the points of one role")
    export.add_argument("file", type=Path)
    export.add_argument("--role", required=True, choices=ROLES)
    export.add_argument(
        "--incertitude", required=True, choices=INCERTITUDE_MODES,
        help=(
            "what the ground file says about each point's accuracy: 'survey' writes the surveyed sigmas and is "
            "right only for a MicMac ground-uncertainty multiplier of 1; 'placeholder' writes 1 1 1 and leaves "
            "the multiplier as the sigma, which is what this build's ground-control fields expect"
        ),
    )
    export.add_argument("--min-observations", type=int, default=2)
    export.add_argument("--out-dir", required=True, type=Path, help="directory to create; an existing one is never reused")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            points = load(args.file)
            result = report(points)
            if args.photos is not None:
                result["photo_issues"] = check_against_photos(points, args.photos)
            _print(result)
            return 2 if result.get("photo_issues") else 0
        if args.command == "import-csv":
            points, unused = from_csv(
                args.points, args.observations, epsg=args.epsg, vertical_kind=args.vertical_kind,
                vertical_datum=args.vertical_datum, pixel_origin=args.pixel_origin, kind=args.kind,
                check_ids=_check_ids(args.check_ids), all_control=args.all_control,
                accuracy_basis=args.accuracy_basis, surveyed_on=args.surveyed_on,
                survey_method=args.survey_method, delimiter=args.delimiter,
            )
            write_new(args.out, points)
            _print({**report(points), "written": str(args.out), "unused_columns": unused})
            return 0
        if args.command == "import-micmac":
            if args.kind is None:
                raise SurveyPointsError([_issue("kind_invalid", "state --kind: MicMac files do not say whether points are targets or features")])
            points = from_micmac_xml(
                args.ground, args.measures, epsg=args.epsg, vertical_kind=args.vertical_kind,
                vertical_datum=args.vertical_datum, kind=args.kind, check_ids=_check_ids(args.check_ids),
                all_control=args.all_control, incertitude_is_survey_accuracy=args.incertitude_is_survey_accuracy,
                accuracy_basis=args.accuracy_basis, surveyed_on=args.surveyed_on, survey_method=args.survey_method,
            )
            write_new(args.out, points)
            _print({**report(points), "written": str(args.out)})
            return 0
        points = load(args.file)
        files = to_micmac_xml(
            points, role=args.role, incertitude=args.incertitude, min_observations=args.min_observations,
        )
        args.out_dir.mkdir(parents=True, exist_ok=False)
        ground_path = args.out_dir / f"{args.role}-ground.xml"
        measures_path = args.out_dir / f"{args.role}-measures.xml"
        for path, text in ((ground_path, files.ground_xml), (measures_path, files.measures_xml)):
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        _print({
            "role": files.role,
            "content_sha256": points.sha256,
            "ground": str(ground_path),
            "measures": str(measures_path),
            "included": list(files.included),
            "excluded": files.excluded,
            "pixel_origin": files.pixel_origin,
            "incertitude": files.incertitude,
            "run_micmac_with": files.run_micmac_with,
        })
        return 0
    except SurveyPointsError as exc:
        _print({"status": "refused", "issues": exc.issues})
        return 2
    except FileExistsError as exc:
        _print({"status": "refused", "issues": [_issue("output_exists", f"refusing to replace {exc.filename}")]})
        return 2
    except OSError as exc:
        _print({"status": "refused", "issues": [_issue("output_unwritable", f"cannot write the output: {exc}")]})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
