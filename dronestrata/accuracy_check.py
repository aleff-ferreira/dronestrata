# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure a map's solved cameras against withheld survey check points.

What is measured
----------------
Each surveyed point marked in two or more photographs is located from those
marks with the cameras the reconstruction solved, in the map's coordinates, and
that position is compared with the surveyed one.  A point with the role
``check`` took no part in any fit, so its residual is independent evidence.

This tests where the solved, georeferenced cameras place a point.  It does not
test the rendered rasters: an orthomosaic is displaced further wherever its
surface model is wrong (by the height error times the tangent of the viewing
angle), and nothing here looks at the raster itself.  The report says so.

What rests on what
------------------
Established: the residual is "photo-located minus surveyed"; RMSE, mean and
maximum are their usual definitions; radial horizontal RMSE is
``sqrt(RMSE_E**2 + RMSE_N**2)``.  The 95th percentile is the upper adjacent
order statistic, as in the qualified-mapping contract: a sample statistic, not
a population bound.

From the ASPRS Positional Accuracy Standards, Edition 2 (read from two secondary
summaries, not the standard's own text): accuracy is stated as RMSE; the survey
accuracy of the check points is combined into the tested figure,
``sqrt(fit**2 + survey**2)``; check points must be at least twice as accurate as
the target; a statement of conformance needs at least 30 check points.

From this project's frozen qualification contract
(``dronestrata/qualified_mapping``): at least 20 eligible measured checks, all
four quadrants of the mapped area occupied, a check hull of at least half that
area, only placed targets with stated survey accuracy count, every declared
check must be measured, and a failure outranks missing evidence.  Those numbers
are that contract's choices, applied here to the area the cameras cover.

Not established: that this method agrees with an independently surveyed real
site.  It has been verified on synthetic scenes with injected errors and against
saved reconstructions.  Until it is qualified on real surveyed data its verdict
is evidence for the operator, not a published accuracy claim, and every report
carries that statement.

Rules that keep the evidence honest
-----------------------------------
* A check is never dropped: one that cannot be measured, or cannot count, is
  listed with its reason and prevents a positive verdict.
* No outlier is removed and nothing is refitted.
* A point's role comes from the survey file alone.  A fitted check is refused.
* A product keeps a ledger of the files it was measured with.  A check that was
  measured before and is missing or has become control prevents a positive
  verdict, so a bad check cannot be removed after the fact unnoticed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from .survey_points import (
    SAME_LOCATION_TOLERANCE_M,
    SurveyPoints,
    SurveyPointsError,
    _hull_area,
    convert_pixel,
    load as load_survey_points,
    wgs84_utm_zone,
)


SCHEMA = "dronestrata.accuracy-report/v1"
HISTORY_SCHEMA = "dronestrata.accuracy-history/v1"

VALIDATED = "validated"
FAILED = "failed"
INSUFFICIENT = "insufficient-evidence"
NOT_TESTED = "not-tested"

# The frozen qualification contract's adequacy rules (see the module note).
MIN_CHECKS_FOR_VERDICT = 20
MIN_OCCUPIED_QUADRANTS = 4
MIN_HULL_FRACTION = 0.5
# ASPRS Positional Accuracy Standards, Edition 2 (secondary summaries).
MIN_CHECKS_FOR_ASPRS_STATEMENT = 30
MAX_SURVEY_TO_TARGET_RATIO = 0.5
# A mark with no stated uncertainty is weighted as one pixel.
DEFAULT_MARK_SIGMA_PX = 1.0

TESTED = "georeferenced camera solution at withheld check points"
SCOPE_STATEMENT = (
    "Each point is located from its photo marks with the solved cameras and compared with its "
    "surveyed position. This tests the georeferenced camera solution, not the rendered rasters: "
    "surface-model errors displace an orthomosaic further, and the rasters were not examined."
)
METHOD_QUALIFICATION = {
    "status": "synthetic-and-saved-runs-only",
    "published_claim": False,
    "statement": (
        "This measurement has been verified on synthetic scenes with injected errors and against saved "
        "reconstructions, not yet against an independently surveyed real site. Its verdict is evidence "
        "for the operator and is not a published accuracy claim."
    ),
}


@dataclass(frozen=True)
class Measurement:
    """Where the photographs place one surveyed point, or why they cannot."""

    status: str  # "measured" or "unavailable"
    map_xyz: tuple[float, float, float] | None = None
    reason: str | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def unavailable(cls, reason: str, **detail: Any) -> "Measurement":
        return cls("unavailable", None, reason, detail)


def _reason(code: str, message: str, **context: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **context}


def _rmse(values: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in values) / len(values))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _upper_p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * (len(ordered) - 1)))]


def _positive(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of metres")
    return float(value)


# --------------------------------------------------------------------------
# Locating points from their photo marks


def measure_with_views(
    points: SurveyPoints,
    views: Mapping[str, Any],
    *,
    map_offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> dict[str, Measurement]:
    """Locate every surveyed point from its marks with the given solved cameras.

    ``views`` maps photo names to calibrated views whose frame becomes map
    coordinates by adding ``map_offset``.  Marks are converted to the cameras'
    corner-origin pixels from whatever origin the file states.  A point is
    located only when two or more of its marks fall in solved photos; the fit
    minimises pixel residuals weighted by each mark's stated uncertainty.
    """

    import numpy as np

    from .qualified_mapping.cameras import triangulate

    by_base: dict[str, list[str]] = {}
    for name in views:
        by_base.setdefault(PurePosixPath(str(name).replace("\\", "/")).name, []).append(name)

    def resolve(image: str) -> str | None:
        if image in views:
            return image
        candidates = by_base.get(image, [])
        return candidates[0] if len(candidates) == 1 else None

    offset = np.asarray(map_offset, dtype=np.float64)
    origin = points.document["pixel_origin"]
    results: dict[str, Measurement] = {}
    for point in points.points():
        marked = len(point["observations"])
        usable: list[dict[str, Any]] = []
        unsolved: list[str] = []
        for observation in point["observations"]:
            name = resolve(observation["image"])
            if name is None:
                unsolved.append(observation["image"])
                continue
            x, y = convert_pixel(observation["x"], observation["y"], source=origin, target="corner")
            usable.append({
                "image": name,
                "pixel": (x, y),
                "sigma_px": observation["sigma_px"] if observation["sigma_px"] is not None else DEFAULT_MARK_SIGMA_PX,
            })
        base = {"marks": marked, "marks_used": len(usable), "marks_in_unsolved_photos": unsolved}
        if len(usable) < 2:
            results[point["id"]] = Measurement.unavailable(
                f"marked in {marked} photo(s), {len(usable)} of them among the solved cameras; two are needed",
                **base,
            )
            continue
        try:
            working, covariance, _ = triangulate(usable, views)
        except ValueError as exc:
            results[point["id"]] = Measurement.unavailable(f"could not be located from its marks: {exc}", **base)
            continue
        residuals = []
        rays = []
        for mark in usable:
            view = views[mark["image"]]
            u, v, _, _ = view.project(working[None, :])
            residuals.append(math.hypot(float(u[0]) - mark["pixel"][0], float(v[0]) - mark["pixel"][1]))
            ray = np.asarray(view.center) - working
            rays.append(ray / np.linalg.norm(ray))
        widest = 0.0
        for first in range(len(rays)):
            for second in range(first + 1, len(rays)):
                cosine = float(np.clip(rays[first] @ rays[second], -1.0, 1.0))
                widest = max(widest, math.degrees(math.acos(cosine)))
        located = working + offset
        results[point["id"]] = Measurement(
            "measured",
            tuple(float(value) for value in located),
            None,
            {
                **base,
                "reprojection_rms_px": _rmse(residuals),
                "reprojection_max_px": max(residuals),
                "intersection_angle_deg": widest,
                # Conditional on the solved cameras: it leaves out their own error.
                "conditional_sigma_m": [float(math.sqrt(max(0.0, value))) for value in np.diag(covariance)],
                "largest_mark_sigma_px": max(mark["sigma_px"] for mark in usable),
            },
        )
    return results


# --------------------------------------------------------------------------
# Assessment


def _eligibility(point: Mapping[str, Any], component: str, target: float | None) -> str | None:
    """Why a check cannot count towards one component's verdict, or ``None``."""

    if point["kind"] != "target":
        return "a natural feature, not a placed target"
    accuracy = point["accuracy"]
    if accuracy is None:
        return "no survey accuracy stated"
    stated = accuracy["horizontal_rmse_m" if component == "horizontal" else "vertical_rmse_m"]
    if target is not None and stated > MAX_SURVEY_TO_TARGET_RATIO * target:
        return f"survey accuracy {stated:g} m is worse than half the {target:g} m target"
    return None


def _rows(
    points: SurveyPoints,
    role: str,
    measurements: Mapping[str, Measurement],
    *,
    comparable: bool,
    vertical_comparable: bool,
    targets: Mapping[str, float | None],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for point in points.points(role):
        measurement = measurements.get(point["id"]) or Measurement.unavailable("no measurement was made for this point")
        detail = dict(measurement.detail)
        row: dict[str, Any] = {
            "id": point["id"],
            "role": role,
            "kind": point["kind"],
            "status": measurement.status,
            "reason": measurement.reason,
            "surveyed": {key: point[key] for key in ("easting", "northing", "height")},
            "survey_accuracy": point["accuracy"],
            "located": None,
            "residual": None,
            "detail": detail,
            "cautions": [],
        }
        if measurement.status == "measured" and measurement.map_xyz is not None:
            east, north, height = measurement.map_xyz
            row["located"] = {"easting": east, "northing": north, "height": height}
            if comparable:
                d_east, d_north = east - point["easting"], north - point["northing"]
                row["residual"] = {
                    "easting_m": d_east,
                    "northing_m": d_north,
                    "horizontal_m": math.hypot(d_east, d_north),
                    "height_m": height - point["height"] if vertical_comparable else None,
                }
            rms, sigma = detail.get("reprojection_rms_px"), detail.get("largest_mark_sigma_px")
            if isinstance(rms, float) and isinstance(sigma, float) and rms > 3.0 * sigma:
                row["cautions"].append(
                    f"marks disagree by {rms:.1f} px RMS, more than three times their stated {sigma:g} px; "
                    "check the marks before trusting this residual"
                )
        if role == "check":
            reasons = {name: _eligibility(point, name, targets[name]) for name in ("horizontal", "vertical")}
            row["ineligible"] = reasons
        rows.append(row)
    return rows


def _horizontal_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    east = [row["residual"]["easting_m"] for row in rows]
    north = [row["residual"]["northing_m"] for row in rows]
    radial = [row["residual"]["horizontal_m"] for row in rows]
    if not radial:
        return {"count": 0}
    return {
        "count": len(radial),
        "mean_easting_m": _mean(east),
        "mean_northing_m": _mean(north),
        "rmse_easting_m": _rmse(east),
        "rmse_northing_m": _rmse(north),
        "rmse_m": math.hypot(_rmse(east), _rmse(north)),
        "p95_m": _upper_p95(radial),
        "maximum_m": max(radial),
    }


def _vertical_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    height = [row["residual"]["height_m"] for row in rows]
    if not height:
        return {"count": 0}
    return {
        "count": len(height),
        "mean_m": _mean(height),
        "rmse_m": _rmse(height),
        "p95_m": _upper_p95([abs(value) for value in height]),
        "maximum_m": max(abs(value) for value in height),
    }


def _distribution(rows: Sequence[Mapping[str, Any]], area: Mapping[str, Any] | None) -> dict[str, Any]:
    positions = [(row["surveyed"]["easting"], row["surveyed"]["northing"]) for row in rows]
    result: dict[str, Any] = {
        "occupied_quadrants": None,
        "hull_area_m2": _hull_area(positions) if positions else 0.0,
        "hull_fraction": None,
        "area": dict(area) if area else None,
    }
    if not area:
        return result
    xmin, ymin, xmax, ymax = (float(value) for value in area["bounds"])
    mid_x, mid_y = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    result["occupied_quadrants"] = len({(x >= mid_x, y >= mid_y) for x, y in positions})
    reference = float(area.get("hull_area_m2") or 0.0)
    result["hull_fraction"] = result["hull_area_m2"] / reference if reference > 0 else None
    return result


def _component(
    name: str,
    checks: Sequence[Mapping[str, Any]],
    *,
    target: float | None,
    area: Mapping[str, Any] | None,
    comparable: bool,
    not_comparable: str | None,
    shared_reasons: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """One tested quantity (horizontal or vertical) and what blocks its verdict."""

    statistics = _horizontal_statistics if name == "horizontal" else _vertical_statistics
    key = "horizontal_m" if name == "horizontal" else "height_m"
    measured = [row for row in checks if row["residual"] is not None and row["residual"][key] is not None]
    eligible = [row for row in measured if row["ineligible"][name] is None]
    result: dict[str, Any] = {
        "target_rmse_m": target,
        "comparable": comparable,
        "eligible": statistics(eligible),
        # Every measured check, eligible or not: shown, never used for the verdict.
        "all_measured": statistics(measured),
        "survey_rmse_m": None,
        "rmse_fit_m": None,
        "rmse_tested_m": None,
        "distribution": _distribution(eligible, area),
        "asprs_statement_supported": False,
        "reasons": [],
        "failures": [],
    }
    reasons: list[dict[str, Any]] = list(shared_reasons)
    if not comparable and not_comparable:
        reasons.append(_reason(f"{name}_not_comparable", not_comparable))
    unavailable = [row for row in checks if row["status"] != "measured"]
    if unavailable:
        reasons.append(_reason(
            "checks_unavailable",
            f"{len(unavailable)} declared check point(s) could not be measured: "
            + "; ".join(f"{row['id']} ({row['reason']})" for row in unavailable),
            points=[row["id"] for row in unavailable],
        ))
    ineligible = [row for row in checks if row["status"] == "measured" and row["ineligible"][name] is not None]
    if ineligible:
        reasons.append(_reason(
            "checks_ineligible",
            f"{len(ineligible)} declared check point(s) cannot count for the {name} verdict: "
            + "; ".join(f"{row['id']} ({row['ineligible'][name]})" for row in ineligible),
            points=[row["id"] for row in ineligible],
        ))
    count = len(eligible)
    if count < MIN_CHECKS_FOR_VERDICT:
        reasons.append(_reason(
            "too_few_checks",
            f"{count} eligible measured check point(s); a verdict needs at least {MIN_CHECKS_FOR_VERDICT}",
            count=count, minimum=MIN_CHECKS_FOR_VERDICT,
        ))
    distribution = result["distribution"]
    if area is None:
        reasons.append(_reason("area_unknown", "the mapped area is not known, so the spread of the checks cannot be judged"))
    elif count and (
        distribution["occupied_quadrants"] < MIN_OCCUPIED_QUADRANTS
        or distribution["hull_fraction"] is None
        or distribution["hull_fraction"] < MIN_HULL_FRACTION
    ):
        fraction = distribution["hull_fraction"]
        reasons.append(_reason(
            "checks_poorly_distributed",
            f"eligible checks occupy {distribution['occupied_quadrants']} of 4 quadrants and their hull covers "
            f"{'an unknown share' if fraction is None else f'{fraction:.0%}'} of the mapped area; all four quadrants and "
            f"at least {MIN_HULL_FRACTION:.0%} are needed",
        ))
    if count:
        fit = result["eligible"]["rmse_m"]
        accuracy_key = "horizontal_rmse_m" if name == "horizontal" else "vertical_rmse_m"
        survey = _rmse([row["survey_accuracy"][accuracy_key] for row in eligible])
        tested = math.hypot(fit, survey)
        result.update({"rmse_fit_m": fit, "survey_rmse_m": survey, "rmse_tested_m": tested})
        if target is not None and tested > target:
            result["failures"].append(_reason(
                f"{name}_target_exceeded",
                f"tested {name} RMSE {tested:.3f} m (fit {fit:.3f} m combined with survey {survey:.3f} m) "
                f"exceeds the {target:g} m target at {count} check point(s)",
                rmse_tested_m=tested, target_rmse_m=target, count=count,
            ))
    if target is None:
        result["verdict"] = NOT_TESTED
        result["reasons"] = reasons
        return result
    result["reasons"] = reasons
    result["verdict"] = FAILED if result["failures"] else INSUFFICIENT if reasons else VALIDATED
    # Sample count alone cannot establish conformance to the full field protocol.
    result["meets_asprs_count_floor"] = count >= MIN_CHECKS_FOR_ASPRS_STATEMENT
    return result


def _history_findings(points: SurveyPoints, history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Checks measured before for this product that are gone or have become control."""

    def near(entry: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> bool:
        return any(
            math.hypot(entry["easting"] - other["easting"], entry["northing"] - other["northing"])
            < SAME_LOCATION_TOLERANCE_M
            for other in candidates
        )

    checks, control = points.points("check"), points.points("control")
    withdrawn: dict[str, dict[str, Any]] = {}
    became_control: dict[str, dict[str, Any]] = {}
    for record in history:
        for earlier in record.get("checks") or []:
            if near(earlier, checks):
                continue
            target = became_control if near(earlier, control) else withdrawn
            target.setdefault(str(earlier["id"]), {
                "id": earlier["id"],
                "easting": earlier["easting"],
                "northing": earlier["northing"],
                "measured_with": record.get("points_sha256"),
                "sequence": record.get("sequence"),
            })
    return {
        "earlier_measurements": [
            {key: record.get(key) for key in ("sequence", "measured_at", "points_sha256", "verdict", "targets")}
            for record in history
        ],
        "withdrawn_checks": sorted(withdrawn.values(), key=lambda item: str(item["id"])),
        "checks_now_control": sorted(became_control.values(), key=lambda item: str(item["id"])),
    }


def assess(
    points: SurveyPoints,
    measurements: Mapping[str, Measurement],
    *,
    product: Mapping[str, Any],
    area: Mapping[str, Any] | None,
    method: Mapping[str, Any],
    fitted_roles: Iterable[str] = (),
    target_horizontal_rmse_m: float | None = None,
    target_vertical_rmse_m: float | None = None,
    history: Sequence[Mapping[str, Any]] = (),
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Turn located points into residuals, statistics and a verdict.

    ``product`` states what was tested: ``referenced`` (it has an accepted map
    reference), ``epsg``, ``vertical_comparable`` with ``vertical_note``, and an
    ``identity``.  ``fitted_roles`` names the roles the engine fitted; it may
    hold ``control`` and never ``check``.  ``area`` gives the mapped area as
    ``bounds`` and ``hull_area_m2``.
    """

    fitted = tuple(fitted_roles)
    if any(role != "control" for role in fitted):
        raise ValueError("only control points may be fitted; a fitted check point is not a check")
    targets = {
        "horizontal": _positive(target_horizontal_rmse_m, "the horizontal target"),
        "vertical": _positive(target_vertical_rmse_m, "the vertical target"),
    }
    document = points.document
    file_epsg = document["coordinate_system"]["epsg"]
    referenced = bool(product.get("referenced"))
    comparable = referenced and product.get("epsg") == file_epsg
    vertical_comparable = comparable and bool(product.get("vertical_comparable"))

    shared: list[dict[str, Any]] = []
    if not referenced:
        shared.append(_reason(
            "product_unreferenced",
            str(product.get("reference_note") or "the product has no accepted map reference, so nothing can be compared"),
        ))
    elif not comparable:
        shared.append(_reason(
            "crs_mismatch",
            f"the points are in EPSG:{file_epsg} and the product in EPSG:{product.get('epsg')}; coordinates in different "
            "systems are not compared, and no transformation is applied",
            points_epsg=file_epsg, product_epsg=product.get("epsg"),
        ))
    checks = _rows(points, "check", measurements, comparable=comparable, vertical_comparable=vertical_comparable, targets=targets)
    control = _rows(points, "control", measurements, comparable=comparable, vertical_comparable=vertical_comparable, targets=targets)
    if not checks:
        shared.append(_reason("no_check_points", "the survey file withholds no check point, so nothing independent was measured"))
    if document["survey"]["surveyed_on"] is None:
        shared.append(_reason(
            "survey_date_missing",
            "the survey date is not stated, so a change of the site between survey and flight cannot be ruled out",
        ))
    findings = _history_findings(points, history)
    if findings["withdrawn_checks"]:
        shared.append(_reason(
            "checks_withdrawn",
            "check point(s) measured earlier for this product are missing from this file: "
            + ", ".join(str(item["id"]) for item in findings["withdrawn_checks"]),
            points=[item["id"] for item in findings["withdrawn_checks"]],
        ))
    if findings["checks_now_control"]:
        shared.append(_reason(
            "checks_became_control",
            "point(s) measured earlier as checks for this product are control in this file: "
            + ", ".join(str(item["id"]) for item in findings["checks_now_control"]),
            points=[item["id"] for item in findings["checks_now_control"]],
        ))
    if targets["horizontal"] is None and targets["vertical"] is None:
        shared.append(_reason(
            "no_target",
            "no required accuracy was declared, so the measured accuracy is reported without a verdict",
        ))

    horizontal = _component(
        "horizontal", checks, target=targets["horizontal"], area=area, comparable=comparable,
        not_comparable=None, shared_reasons=shared,
    )
    vertical = _component(
        "vertical", checks, target=targets["vertical"], area=area, comparable=vertical_comparable,
        not_comparable=str(product.get("vertical_note") or "heights cannot be compared") if comparable else None,
        shared_reasons=shared,
    )
    tested = [component for component in (horizontal, vertical) if component["verdict"] != NOT_TESTED]
    if any(component["verdict"] == FAILED for component in tested):
        verdict = FAILED
    elif not tested or any(component["verdict"] == INSUFFICIENT for component in tested):
        verdict = INSUFFICIENT
    else:
        verdict = VALIDATED

    three_dimensional = None
    both = [row for row in checks if row["residual"] is not None and row["residual"]["height_m"] is not None]
    if both:
        three_dimensional = {
            "basis": "every measured check with a comparable height, eligible or not",
            "count": len(both),
            "rmse_m": _rmse([math.hypot(row["residual"]["horizontal_m"], row["residual"]["height_m"]) for row in both]),
        }

    control_measured = [row for row in control if row["residual"] is not None]
    control_use = "fitted" if "control" in fitted else "not-fitted"
    return {
        "schema": SCHEMA,
        "generated_at": generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "tested": TESTED,
        "scope": SCOPE_STATEMENT,
        "method": dict(method),
        "method_qualification": dict(METHOD_QUALIFICATION),
        "product": dict(product),
        "points": {
            "content_sha256": points.sha256,
            "source": points.source,
            "summary": points.summary,
            "limitations": list(points.limitations),
        },
        "targets": {"horizontal_rmse_m": targets["horizontal"], "vertical_rmse_m": targets["vertical"]},
        "horizontal": horizontal,
        "vertical": vertical,
        "three_dimensional": three_dimensional,
        "minimums": {
            "checks_for_verdict": MIN_CHECKS_FOR_VERDICT,
            "checks_for_asprs_statement": MIN_CHECKS_FOR_ASPRS_STATEMENT,
            "occupied_quadrants": MIN_OCCUPIED_QUADRANTS,
            "hull_fraction": MIN_HULL_FRACTION,
            "survey_to_target_ratio": MAX_SURVEY_TO_TARGET_RATIO,
        },
        "checks": checks,
        "control": {
            "use": control_use,
            "statement": (
                "Control points were fitted by the engine: their residuals describe that fit, not independent accuracy."
                if control_use == "fitted" else
                "This engine fitted no control point. Control residuals are listed for information and count towards nothing."
            ),
            "horizontal": _horizontal_statistics(control_measured),
            "vertical": _vertical_statistics([row for row in control_measured if row["residual"]["height_m"] is not None]),
            "rows": control,
        },
        "history": findings,
    }


# --------------------------------------------------------------------------
# Recording: one report per measurement, and a ledger that forgets nothing


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_history(run_dir: str | Path) -> list[dict[str, Any]]:
    """Every earlier measurement recorded for this run, oldest first."""

    path = Path(run_dir) / "QA" / "accuracy_history.json"
    if not path.is_file():
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != HISTORY_SCHEMA or not isinstance(document.get("measurements"), list):
        raise ValueError(f"{path} is not an accuracy history this build can read")
    return [dict(item) for item in document["measurements"]]


def history_for(run_dir: str | Path, solution_sha256: str | None) -> list[dict[str, Any]]:
    """Earlier measurements of the same solved cameras only."""

    return [item for item in read_history(run_dir) if solution_sha256 and item.get("solution_sha256") == solution_sha256]


def record_report(run_dir: str | Path, report: Mapping[str, Any]) -> Path:
    """Keep the report, append it to the run's ledger and expose it as the latest.

    Earlier reports are never replaced: each is kept under ``QA/accuracy_reports``
    and listed in ``QA/accuracy_history.json``.  ``QA/accuracy_report.json`` is
    the most recent one.
    """

    if (Path(run_dir) / ".accuracy/binding.json").is_file():
        raise ValueError("This run has a frozen delivered-map assessment. Use delivery_accuracy review to record raster marks.")
    qa = Path(run_dir) / "QA"
    reports = qa / "accuracy_reports"
    reports.mkdir(parents=True, exist_ok=True)
    history = read_history(run_dir)
    sequence = max((int(item.get("sequence") or 0) for item in history), default=0) + 1
    points_sha = str(report["points"]["content_sha256"])
    kept = reports / f"{sequence:04d}-{points_sha[:12]}.json"
    with kept.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    history.append({
        "sequence": sequence,
        "measured_at": report["generated_at"],
        "solution_sha256": (report["product"].get("identity") or {}).get("solution_sha256"),
        "points_sha256": points_sha,
        "targets": report["targets"],
        "verdict": report["verdict"],
        "checks": [
            {"id": row["id"], "easting": row["surveyed"]["easting"], "northing": row["surveyed"]["northing"]}
            for row in report["checks"]
        ],
        "control": [
            {"id": row["id"], "easting": row["surveyed"]["easting"], "northing": row["surveyed"]["northing"]}
            for row in report["control"]["rows"]
        ],
        "report": f"accuracy_reports/{kept.name}",
        "report_sha256": _sha256_file(kept),
    })
    _atomic_json(qa / "accuracy_history.json", {"schema": HISTORY_SCHEMA, "measurements": history})
    _atomic_json(qa / "accuracy_report.json", dict(report))
    return kept


# --------------------------------------------------------------------------
# COLMAP runs


_WGS84_NAME = re.compile(r"wgs84")


def _area_from_positions(positions: Sequence[tuple[float, float]], basis: str) -> dict[str, Any] | None:
    if len(positions) < 3:
        return None
    xs, ys = [p[0] for p in positions], [p[1] for p in positions]
    return {
        "bounds": [min(xs), min(ys), max(xs), max(ys)],
        "hull_area_m2": _hull_area(positions),
        "basis": basis,
    }


def _colmap_vertical(points: SurveyPoints, frame: str | None) -> tuple[bool, str]:
    vertical = points.document["coordinate_system"]["vertical"]
    if frame != "wgs84_ellipsoidal_verified_rtk":
        return False, (
            f"the product's heights are in the frame '{frame or 'unknown'}', which is not a verified datum; "
            "heights were not compared"
        )
    if vertical["kind"] != "ellipsoidal":
        return False, (
            f"the points carry {vertical['kind']} heights and the product WGS 84 ellipsoidal heights; "
            "no geoid conversion is applied, so heights were not compared"
        )
    if not _WGS84_NAME.search(re.sub(r"[^a-z0-9]", "", str(vertical["datum"]).casefold())):
        return False, (
            f"the points' ellipsoidal heights name '{vertical['datum']}', not the product's WGS 84; "
            "heights were not compared"
        )
    return True, "product and points both carry WGS 84 ellipsoidal heights"


def measure_colmap_run(
    run_dir: str | Path,
    points: SurveyPoints,
    *,
    target_horizontal_rmse_m: float | None = None,
    target_vertical_rmse_m: float | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Measure the survey points against a finished COLMAP run directory.

    Reads the run's centred camera model (``model_txt``) and its georeference
    record, and nothing else: no matching, dense or raster step is repeated and
    nothing in the run is changed.  COLMAP fits no control point here, so every
    surveyed point is independent of the solution; only ``check`` rows count.
    """

    from .orthorectify import parse_cameras_txt, parse_images_txt
    from .qualified_mapping.cameras import View

    run = Path(run_dir)
    georeference_path = run / "QA" / "georeference.json"
    cameras_path, images_path = run / "model_txt" / "cameras.txt", run / "model_txt" / "images.txt"
    product: dict[str, Any] = {
        "engine": "colmap",
        "run": run.name,
        "referenced": False,
        "epsg": None,
        "vertical_comparable": False,
        "vertical_note": None,
        "identity": {"solution_sha256": None},
    }
    method = {
        "engine": "colmap",
        "basis": "triangulated-from-photo-marks",
        "statement": (
            "Points were located by a pixel-residual fit of their marks through the run's solved, "
            "georeferenced cameras. No control point was fitted by this engine."
        ),
        "unusable_photos": {},
    }
    georeference: dict[str, Any] = {}
    if georeference_path.is_file():
        try:
            georeference = json.loads(georeference_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            georeference = {}
    anchor = georeference.get("anchor") if isinstance(georeference.get("anchor"), Mapping) else {}
    accepted = (
        georeference.get("schema") == "dronestrata.georeference/v1"
        and georeference.get("ok") is True
        and georeference.get("accepted") is True
        and isinstance(georeference.get("epsg"), int)
        and all(isinstance(anchor.get(axis), (int, float)) and math.isfinite(anchor[axis]) for axis in "xyz")
    )
    measurements: dict[str, Measurement] = {}
    area = None
    if not accepted:
        product["reference_note"] = "the run has no accepted georeference record, so nothing can be compared"
    elif not (cameras_path.is_file() and images_path.is_file()):
        product["reference_note"] = "the run's solved camera model (model_txt) is missing, so nothing can be measured"
    else:
        offset = tuple(float(anchor[axis]) for axis in "xyz")
        cameras = parse_cameras_txt(cameras_path)
        views: dict[str, Any] = {}
        for pose in parse_images_txt(images_path):
            try:
                views[pose["name"]] = View(pose["name"], cameras[pose["camera_id"]], pose["R"], pose["center"])
            except (KeyError, ValueError) as exc:
                method["unusable_photos"][pose["name"]] = str(exc)
        vertical_comparable, vertical_note = _colmap_vertical(points, (georeference.get("vertical_reference") or {}).get("frame"))
        product.update({
            "referenced": True,
            "epsg": georeference["epsg"],
            "vertical_frame": (georeference.get("vertical_reference") or {}).get("frame"),
            "vertical_comparable": vertical_comparable,
            "vertical_note": vertical_note,
            "solved_photos": len(views),
            "identity": {
                "dataset_digest": georeference.get("dataset_digest"),
                "cameras_sha256": _sha256_file(cameras_path),
                "images_sha256": _sha256_file(images_path),
                "georeference_sha256": _sha256_file(georeference_path),
            },
        })
        identity = product["identity"]
        identity["solution_sha256"] = hashlib.sha256(
            "\n".join(str(identity[key]) for key in ("cameras_sha256", "images_sha256", "georeference_sha256")).encode("ascii")
        ).hexdigest()
        measurements = measure_with_views(points, views, map_offset=offset)
        area = _area_from_positions(
            [(float(view.center[0]) + offset[0], float(view.center[1]) + offset[1]) for view in views.values()],
            "convex hull of the solved camera positions",
        )
    return assess(
        points,
        measurements,
        product=product,
        area=area,
        method=method,
        fitted_roles=(),
        target_horizontal_rmse_m=target_horizontal_rmse_m,
        target_vertical_rmse_m=target_vertical_rmse_m,
        history=history_for(run, product["identity"]["solution_sha256"]),
        generated_at=generated_at,
    )


# --------------------------------------------------------------------------
# MicMac: residuals as its own GCPCtrl reports them


# Measured on a real MicMac project (mm3d v1.0.beta14-2382): shifting one ground
# point by (+0.100, -0.050, +0.020) changed its P by exactly that, and changed no
# other point.  So P is surveyed minus photo-located, and GCPCtrl refits nothing.
_GCPCTRL_LINE = re.compile(r"^\s*Ctrl\s+(\S+)\s+GCP-Bundle,\s*D=\S+\s+P=\[([^\]]+)\]")


def parse_gcpctrl(lines: Iterable[str]) -> dict[str, tuple[float, float, float]]:
    """``name -> (dE, dN, dH)`` as printed by ``mm3d GCPCtrl``: surveyed minus photo-located.

    GCPCtrl prints one line per point it could intersect and silently omits a
    point with fewer than two usable marks; the caller must account for those.
    """

    found: dict[str, tuple[float, float, float]] = {}
    for line in lines:
        match = _GCPCTRL_LINE.match(str(line))
        if not match:
            continue
        try:
            values = tuple(float(part) for part in match.group(2).split(","))
        except ValueError:
            continue
        if len(values) == 3 and all(math.isfinite(value) for value in values):
            found[match.group(1)] = values  # type: ignore[assignment]
    return found


def measurements_from_gcpctrl(
    points: SurveyPoints,
    role: str,
    reported: Mapping[str, tuple[float, float, float]],
) -> dict[str, Measurement]:
    """Photo-located positions of one role's points from GCPCtrl's residuals."""

    results: dict[str, Measurement] = {}
    for point in points.points(role):
        marks = len(point["observations"])
        residual = reported.get(point["id"])
        if residual is None:
            results[point["id"]] = Measurement.unavailable(
                f"marked in {marks} photo(s) and not reported by MicMac, which needs two marks in oriented photos",
                marks=marks,
            )
            continue
        results[point["id"]] = Measurement(
            "measured",
            (point["easting"] - residual[0], point["northing"] - residual[1], point["height"] - residual[2]),
            None,
            {"marks": marks, "source": "mm3d GCPCtrl"},
        )
    return results


# --------------------------------------------------------------------------
# Command line


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dronestrata.accuracy_check",
        description="Measure a finished run's solved cameras against withheld survey check points.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    colmap = commands.add_parser("colmap", help="measure a finished COLMAP run directory")
    colmap.add_argument("run_dir", type=Path)
    colmap.add_argument("--points", required=True, type=Path, help="survey-points file with fixed roles")
    colmap.add_argument("--target-horizontal", type=float, help="required horizontal RMSE in metres")
    colmap.add_argument("--target-vertical", type=float, help="required vertical RMSE in metres")
    colmap.add_argument(
        "--record", action="store_true",
        help="keep the report in the run's QA folder and ledger; without it nothing is written",
    )
    args = parser.parse_args(argv)
    try:
        points = load_survey_points(args.points)
        report = measure_colmap_run(
            args.run_dir, points,
            target_horizontal_rmse_m=args.target_horizontal, target_vertical_rmse_m=args.target_vertical,
        )
        if args.record:
            report = {**report, "recorded_as": str(record_report(args.run_dir, report))}
    except SurveyPointsError as exc:
        sys.stdout.write(json.dumps({"status": "refused", "issues": exc.issues}, indent=2) + "\n")
        return 2
    except (OSError, ValueError) as exc:
        sys.stdout.write(json.dumps({"status": "refused", "issues": [_reason("measurement_failed", str(exc))]}, indent=2) + "\n")
        return 2
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0 if report["verdict"] == VALIDATED else 1 if report["verdict"] == INSUFFICIENT else 3


if __name__ == "__main__":
    raise SystemExit(main())
