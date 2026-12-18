# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure exported map pixels and elevations on a frozen, independent survey roster."""

import json
import math
from pathlib import Path
import re

import numpy as np

from . import accuracy_check as camera
from . import ortho_accuracy as pixels
from .common_domain_audit import _configure_managed_gdal_data
from .survey_points import load

PASS, FAIL, SHORT, OFF = "measured_pass", "failed", "insufficient_evidence", "not_requested"


def _area(box):
    if not box:
        return None
    return {
        "bounds": box,
        "hull_area_m2": (box[2] - box[0]) * (box[3] - box[1]),
        "source": "frozen requested AOI",
    }


def _geometry(polygon):
    from osgeo import ogr

    return ogr.CreateGeometryFromJson(json.dumps(polygon))


def validate_polygon(path):
    _configure_managed_gdal_data()
    shape = _geometry(json.loads(path.read_bytes()))
    if shape is None or not shape.IsValid() or shape.IsEmpty() or shape.GetArea() <= 0:
        raise ValueError("The requested AOI has invalid polygon topology")
    return {"area_m2": shape.GetArea()}


def _rect(box):
    x, y, r, t = box
    return _geometry({"type": "Polygon", "coordinates": [[[x, y], [r, y], [r, t], [x, t], [x, y]]]})


def _point(point):
    from osgeo import ogr

    value = ogr.Geometry(ogr.wkbPoint)
    value.AddPoint_2D(point["easting"], point["northing"])
    return value


def _row_domain(rings, box, w, h, row):
    if not rings:
        return np.ones(w, dtype=bool)
    result = np.zeros(w, dtype=bool)
    y = box[3] - (row + 0.5) * (box[3] - box[1]) / h
    scale = w / (box[2] - box[0])
    for a, b in rings:
        cut = (a[:, 1] > y) != (b[:, 1] > y)
        x = a[cut, 0] + (y - a[cut, 1]) * (b[cut, 0] - a[cut, 0]) / (b[cut, 1] - a[cut, 1])
        for left, right in np.sort(x).reshape(-1, 2):
            i, j = (max(0, min(w, math.ceil((v - box[0]) * scale - 0.5))) for v in (left, right))
            result[i:j] ^= True
    return result


def _inside(point, box):
    return box[0] <= point["easting"] <= box[2] and box[1] <= point["northing"] <= box[3]


def _component(name, points, residuals, reasons, plan, shared, comparable):
    geom = _geometry(plan["aoi_polygon"]) if plan.get("aoi_polygon") else None
    rows = []
    for point in points:
        ident = point["id"]
        eligibility = camera._eligibility(point, name, plan[name + "_rmse_m"])
        if (plan["aoi_bounds"] and not _inside(point, plan["aoi_bounds"])) or (
            geom is not None and not geom.Intersects(_point(point))
        ):
            eligibility = "outside frozen AOI"
        residual = residuals.get(ident)
        rows.append(
            dict(
                id=ident,
                residual=residual,
                surveyed=point,
                survey_accuracy=point["accuracy"],
                ineligible={name: eligibility},
                status="measured" if residual else "unmeasured",
                reason=reasons.get(ident),
            )
        )

    def score(subset, box):
        area = _area(box)
        clipped = geom.Intersection(_rect(box)) if geom is not None else None
        if clipped is not None:
            area["hull_area_m2"] = clipped.GetArea()
        result = camera._component(
            name,
            subset,
            target=plan[name + "_rmse_m"],
            area=area,
            comparable=bool(comparable),
            not_comparable="The delivered raster and the survey have no verified common reference"
            if not comparable
            else None,
            shared_reasons=shared,
        )
        if box and plan[name + "_rmse_m"] is not None:
            sites = [r["surveyed"] for r in subset if r["residual"] and r["ineligible"][name] is None]
            cells = {
                (
                    min(2, int(3 * (p["easting"] - box[0]) / (box[2] - box[0]))),
                    min(2, int(3 * (p["northing"] - box[1]) / (box[3] - box[1]))),
                )
                for p in sites
            }
            required = {(i, j) for i in range(3) for j in range(3)}
            if clipped is not None:
                from osgeo import ogr

                dx, dy = (box[2] - box[0]) / 3, (box[3] - box[1]) / 3
                required = {
                    (i, j)
                    for i, j in required
                    if clipped.Intersection(
                        _rect(
                            [box[0] + i * dx, box[1] + j * dy, box[0] + (i + 1) * dx, box[1] + (j + 1) * dy]
                        )
                    ).GetArea()
                    > 1e-10
                }
                cloud = ogr.Geometry(ogr.wkbMultiPoint)
                for point in sites:
                    cloud.AddGeometry(_point(point))
                covered = cloud.ConvexHull().Intersection(clipped).GetArea() if sites else 0
                fraction = covered / clipped.GetArea() if clipped.GetArea() > 0 else 0
                result["distribution"].update(hull_area_m2=covered, hull_fraction=fraction)
                if fraction < camera.MIN_HULL_FRACTION and result["verdict"] == camera.VALIDATED:
                    result["verdict"] = camera.INSUFFICIENT
                    result["reasons"].append(
                        {
                            "code": "insufficient_polygon_span",
                            "message": "Check hull covers too little of the requested polygon",
                        }
                    )
            result["occupied_ninths"] = len(cells & required)
            result["required_ninths"] = len(required)
            if not required.issubset(cells) or not required:
                result["reasons"].append(
                    {
                        "code": "missing_interior_coverage",
                        "message": "Every occupied AOI ninth needs eligible checks",
                    }
                )
                if result["verdict"] == camera.VALIDATED:
                    result["verdict"] = camera.INSUFFICIENT
        result.pop("asprs_statement_supported")
        state = {
            camera.NOT_TESTED: OFF,
            camera.VALIDATED: PASS,
            camera.INSUFFICIENT: SHORT,
            camera.FAILED: FAIL,
        }
        result["state"] = state[result.pop("verdict")]
        return result

    result = score(rows, plan["aoi_bounds"])
    result["strata"] = {}
    for label, box in plan["strata"].items():
        subset = [r for r in rows if _inside(r["surveyed"], box)]
        stratum = score(subset, box)
        result["strata"][label] = {
            "declared": len(subset),
            "state": stratum["state"],
            "eligible": stratum["eligible"],
            "rmse_tested_m": stratum["rmse_tested_m"],
        }
        if stratum["state"] == FAIL or (result["state"] == PASS and stratum["state"] != PASS):
            result["state"] = stratum["state"]
    result["observations"] = [
        {k: r[k] for k in ("id", "status", "residual", "reason", "ineligible")} for r in rows
    ]
    result["declared"] = len(rows)
    return result


def _raster(path, epsg):
    from osgeo import gdal, osr

    ds = gdal.OpenEx(str(path), gdal.OF_READONLY | gdal.OF_RASTER, allowed_drivers=["GTiff"])
    if ds is None or len(ds.GetFileList()) != 1:
        raise ValueError("Delivered accuracy requires a self-contained GeoTIFF")
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    ref = ds.GetSpatialRef()
    gt = ds.GetGeoTransform(can_return_null=True)
    comparable = (
        ref is not None
        and ref.IsSame(srs)
        and srs.IsProjected()
        and math.isclose(srs.GetLinearUnits(), 1)
        and gt is not None
        and all(math.isfinite(v) for v in gt)
        and gdal.InvGeoTransform(gt) is not None
    )
    return ds, bool(comparable)


def _valid_pixel(ds, column, row):
    x, y = math.floor(column), math.floor(row)
    if not (0 <= x < ds.RasterXSize and 0 <= y < ds.RasterYSize):
        return False
    return all(ds.GetRasterBand(i).GetMaskBand().ReadAsArray(x, y, 1, 1).item() for i in (1, 2, 3)) and bool(
        ds.GetRasterBand(4).ReadAsArray(x, y, 1, 1).item()
    )


def _pair_metrics(marks, plan, ortho):
    def coords(record):
        return (pixels.finite(record.get("column")), pixels.finite(record.get("row")))

    observed = pixels.unique_rows(marks.get("marks", []))
    repeats = pixels.unique_rows(marks.get("repeat_marks", []))
    seams = pixels.unique_rows(marks.get("seams", []))
    if not repeats.keys() <= set(plan["repeat_ids"]) or not seams.keys() <= set(plan["seam_ids"]):
        raise ValueError("Unregistered repeat or seam identity")
    if not repeats.keys() <= observed.keys():
        raise ValueError("A repeat requires a primary mark")

    def distances(ids, kind):
        rows = []
        for ident in ids:
            item = repeats.get(ident) if kind == "repeat" else seams.get(ident)
            row = {"id": ident, "distance_px": None}
            if item:
                if kind == "repeat":
                    a, b = coords(observed[ident]), coords(item)
                else:
                    if not all(isinstance(item.get(k), dict) for k in ("left", "right")):
                        raise ValueError("A seam pair requires left and right pixel observations")
                    a, b = coords(item["left"]), coords(item["right"])
                near_window = True
                if kind == "seam" and ident in plan.get("seam_windows", {}):
                    from osgeo import gdal

                    window = plan["seam_windows"][ident]
                    gt = ortho.GetGeoTransform()
                    for col, line in (a, b):
                        x, y = gdal.ApplyGeoTransform(gt, col, line)
                        near_window = (
                            near_window and window[0] <= x <= window[2] and window[1] <= y <= window[3]
                        )
                    if not near_window:
                        row["reason"] = "outside frozen seam window"
                if near_window and _valid_pixel(ortho, *a) and _valid_pixel(ortho, *b):
                    row["distance_px"] = math.dist(a, b)
            rows.append(row)
        values = [r["distance_px"] for r in rows if r["distance_px"] is not None]
        p95 = camera._upper_p95(values) if values else None
        return rows, p95

    rows, p95 = distances(plan["seam_ids"], "seam")
    blind = marks.get("blind_to_survey") is True and bool(str(marks.get("observer") or "").strip())
    seam_state = (
        FAIL
        if p95 is not None and p95 > 2
        else PASS
        if rows
        and blind
        and set(plan.get("seam_windows", {})) == set(plan["seam_ids"])
        and all(r["distance_px"] is not None for r in rows)
        else SHORT
    )
    repeat_rows, repeat_p95 = distances(plan["repeat_ids"], "repeat")
    independent = (
        blind
        and marks.get("repeat_blind") is True
        and bool(str(marks.get("repeat_observer") or "").strip())
        and marks["repeat_observer"].strip().casefold() != marks["observer"].strip().casefold()
    )
    return (
        {"state": seam_state, "target_p95_px": 2, "p95_px": p95, "observations": rows},
        {"independent_repeat": independent, "p95_px": repeat_p95, "observations": repeat_rows},
    )


class HoleCounter:
    """Count four-connected internal gaps with only two rows of runs in memory."""

    def __init__(self):
        self.previous = []
        self.sizes = {}
        self.largest = 0

    def row(self, mask, edge, exterior=None):
        transitions = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        active = []
        parents = {}
        sizes = dict(self.sizes)
        next_id = max(sizes, default=-1) + 1

        def root(k):
            while k in parents:
                k = parents[k]
            return k

        j = 0
        for start, end in transitions.reshape(-1, 2):
            start, end = int(start), int(end)
            while j < len(self.previous) and self.previous[j][1] <= start:
                j += 1
            links = set()
            k = j
            while k < len(self.previous) and self.previous[k][0] < end:
                links.add(root(self.previous[k][2]))
                k += 1
            label = min(links) if links else next_id
            if not links:
                next_id += 1
            total, border = end - start, edge or start == 0 or end == len(mask)
            if exterior is not None and exterior[start:end].any():
                border = True
            for old in links:
                area, touches = sizes.pop(old)
                total += area
                border = border or touches
                if old != label:
                    parents[old] = label
            sizes[label] = total, border
            active.append((start, end, label))
        self.previous = [(a, b, root(k)) for a, b, k in active]
        live = {r[2] for r in self.previous}
        for label, (size, border) in sizes.items():
            if label not in live and not border:
                self.largest = max(size, self.largest)
        self.sizes = {k: sizes[k] for k in live}


def _coverage(run, ortho, comparable, plan, engine, hash_cache=None):
    from osgeo import gdal

    box = plan["aoi_bounds"]
    result = {
        "state": SHORT,
        "requested_bounds": box,
        "minimum_direct_fraction": 0.98,
        "maximum_internal_hole_m2": 4.0,
    }
    if not box or not comparable:
        return dict(result, reason="A fixed AOI and matching projected raster CRS are required")
    gt = ortho.GetGeoTransform()
    resolution = math.sqrt(abs(gt[1] * gt[5] - gt[2] * gt[4]))
    w, h = (math.ceil((box[i + 2] - box[i]) / resolution) for i in (0, 1))
    if w * h > 1_000_000_000 or w > 150000 or h > 150000:
        return dict(result, reason="Requested AOI exceeds the bounded coverage evaluation grid")
    views = []
    if hash_cache is None:
        hash_cache = {}

    def file_hash(path):
        if path not in hash_cache:
            hash_cache[path] = pixels.sha256(path)
        return hash_cache[path]

    def grid(ds, band, fill):
        src = gdal.Translate("", ds, format="VRT", bandList=[band], maskBand="none")
        dst = gdal.Warp(
            "",
            src,
            format="VRT",
            outputBounds=box,
            width=w,
            height=h,
            dstSRS=ortho.GetProjection(),
            resampleAlg="near",
            srcAlpha=False,
            dstAlpha=False,
            srcNodata=fill,
            dstNodata=fill,
            overviewLevel="NONE",
        )
        views.extend((ds, src, dst))
        return dst.GetRasterBand(1)

    alpha = grid(ortho, 4, 0)
    paths = {}

    def support(filename, band, fill):
        path = run / "ortho_debug" / filename
        ds, ok = _raster(path, int(ortho.GetSpatialRef().GetAuthorityCode(None)))
        if not ok:
            raise ValueError("Support raster has a different spatial reference")
        paths[filename] = file_hash(path)
        return grid(ds, band, fill)

    support_bands = []
    verified_winners = []
    debug = run / "ortho_debug"
    stats_file = debug / "stats.json"
    if engine == "colmap" and stats_file.is_file():
        stats = json.loads(stats_file.read_bytes())
        provenance = stats.get("winner_observation_provenance") or {}
        agreement = provenance.get("published_source_observation_agreement") or {}
        sources_by_id = {s["winner_id"]: s["name"] for s in provenance.get("winner_id_mapping", [])}
        verified_winners = [
            record["winner_id"]
            for record in agreement.get("per_image", [])
            if record.get("name")
            and record["name"] == sources_by_id.get(record.get("winner_id"))
            and record.get("sampled_pixel_count", 0) > 0
            and record.get("pixel_mismatch_count_above_one_level") == 0
        ]
        sources = [
            ("winner_source_pixel.tif", 1, 65535),
            ("winner_source_pixel.tif", 2, 65535),
            ("overlap_count.tif", 1, 0),
            ("dsm_support_origin.tif", 1, 0),
            ("winner_id.tif", 1, -1),
        ]
        if (
            verified_winners
            and agreement.get("status") == "passed"
            and all((debug / f).is_file() for f, _, _ in sources)
        ):
            support_bands = [support(*item) for item in sources]
            if (debug / "occlusion_filled.tif").is_file():
                support_bands.append(support("occlusion_filled.tif", 1, 0))
            paths["stats.json"] = file_hash(stats_file)
    tawny = None
    grid_record = run / ".accuracy/tawny.json"
    if engine == "micmac" and grid_record.is_file():
        record = json.loads(grid_record.read_bytes())
        path = (run / record["label"]).resolve()
        if run.resolve() not in path.parents or file_hash(path) != record["label_sha256"]:
            raise ValueError("Tawny source labels differ from the frozen build")
        labels = gdal.Open(str(path))
        if (
            [labels.RasterXSize, labels.RasterYSize]
            == record["size"]
            == [ortho.RasterXSize, ortho.RasterYSize]
        ):
            # Porto writes 255 when its source index is negative. Zero denotes
            # the first source. Labels and RGB share the exact output canvas.
            virtual = gdal.Translate("", labels, format="VRT")
            virtual.SetGeoTransform(ortho.GetGeoTransform())
            virtual.SetProjection(ortho.GetProjection())
            views.extend((labels, virtual))
            tawny = grid(virtual, 1, 255)
            paths.update(
                {
                    "Label.tif": record["label_sha256"],
                    "MTDOrtho.xml": record["metadata_sha256"],
                    "world_file": record["world_sha256"],
                }
            )
    has_support = bool(support_bands) or tawny is not None
    rings = [
        (a, np.roll(a, -1, axis=0))
        for a in (np.asarray(r) for r in (plan.get("aoi_polygon") or {}).get("coordinates", []))
    ]
    total = opaque = direct = identified_fill = 0
    holes = HoleCounter()
    alpha_holes = HoleCounter()
    for top in range(0, h, 64):
        n = min(64, h - top)
        valid = alpha.ReadAsArray(0, top, w, n) > 0
        if support_bands:
            bands = [b.ReadAsArray(0, top, w, n) for b in support_bands]
            observed = valid & (bands[0] != 65535) & (bands[1] != 65535) & (bands[2] > 0) & (bands[3] == 1)
            observed &= np.isin(bands[4], verified_winners)
            filled = valid & np.isin(bands[3], (2, 3))
            if len(bands) > 5:
                observed &= bands[5] == 0
                filled |= valid & (bands[5] != 0)
        elif tawny is not None:
            observed = valid & (tawny.ReadAsArray(0, top, w, n) != 255)
        for i, row in enumerate(valid):
            edge = top + i in (0, h - 1)
            domain = _row_domain(rings, box, w, h, top + i)
            exterior = ~domain if rings else None
            total += int(domain.sum())
            opaque += int((row & domain).sum())
            alpha_holes.row(~(row & domain), edge, exterior)
            if has_support:
                direct += int((observed[i] & domain).sum())
                if support_bands:
                    identified_fill += int((filled[i] & domain).sum())
                holes.row(~(observed[i] & domain), edge, exterior)
    if not total:
        return dict(result, reason="Requested area contains no sample cell centres")
    cell_area = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
    result.update(
        grid=[w, h],
        cell_area_m2=cell_area,
        requested_cells=total,
        alpha_fraction=opaque / total,
        outside_or_void_cells=total - opaque,
        alpha_internal_hole_m2=alpha_holes.largest * cell_area,
        support_sha256=paths,
        direct_fraction=direct / total if has_support else None,
        identified_fill_fraction=identified_fill / total if support_bands else None,
        unknown_opaque_fraction=(opaque - direct - identified_fill) / total,
        largest_internal_unsupported_m2=holes.largest * cell_area if has_support else None,
        support_basis="winner source coordinate, contributing overlap, directly reconstructed surface and sampled RGB agreement"
        if support_bands
        else f"Tawny winning source label and {record.get('mask_method') or 'measured output alpha'}"
        if tawny is not None
        else "direct source support unavailable",
    )
    if result["alpha_fraction"] < 0.98 or (
        has_support and (result["direct_fraction"] < 0.98 or holes.largest * cell_area > 4)
    ):
        result["state"] = FAIL
    elif has_support:
        result["state"] = PASS
    result["strata"] = {}
    for label, subset in plan["strata"].items():
        sub = _coverage(run, ortho, comparable, dict(plan, aoi_bounds=subset, strata={}), engine, hash_cache)
        result["strata"][label] = {
            k: sub.get(k)
            for k in (
                "state",
                "requested_cells",
                "alpha_fraction",
                "direct_fraction",
                "largest_internal_unsupported_m2",
            )
        }
        if sub["state"] == FAIL or (result["state"] == PASS and sub["state"] != PASS):
            result["state"] = sub["state"]
    return result


def evaluate(run, ortho_path, dsm_path, markpath, task_path):
    _configure_managed_gdal_data()
    from osgeo import gdal

    gdal.UseExceptions()
    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
    private = run / ".accuracy"
    points = load(private / "survey.json")
    plan = json.loads((private / "plan.json").read_bytes())
    task = json.loads(task_path.read_bytes())
    camera_report = json.loads((private / "camera.json").read_bytes())

    def identity(path):
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    before = {p: identity(p) for p in (ortho_path, dsm_path)}
    for name, path in (("ortho", ortho_path), ("dsm", dsm_path)):
        if pixels.sha256(path) != task["identities"][name]:
            raise ValueError(f"Delivered {name} bytes changed after product validation")
    ortho, xy_ok = _raster(ortho_path, points.document["coordinate_system"]["epsg"])
    dsm, z_xy_ok = _raster(dsm_path, points.document["coordinate_system"]["epsg"])
    if ortho.RasterCount != 4 or ortho.GetRasterBand(4).GetColorInterpretation() != gdal.GCI_AlphaBand:
        raise ValueError("Expected the exported RGBA orthomosaic")
    checks = points.points("check")
    marks = json.loads(markpath.read_bytes()) if markpath.is_file() else {}
    shared = [
        {"code": "missing_" + k, "message": k + " was not declared before reconstruction"}
        for k in ("independence_basis", "epoch_basis", "aoi_bounds")
        if not plan[k]
    ]
    survey_epoch = points.document["coordinate_system"].get("epoch")
    epochs = {
        "survey": survey_epoch,
        "declared_map": plan.get("map_coordinate_epoch"),
        "fitted_control_frame": survey_epoch if camera_report["control"]["use"] == "fitted" else None,
    }
    for name, dataset in (("ortho", ortho), ("dsm", dsm)):
        srs = dataset.GetSpatialRef()
        epochs[name] = (srs.GetCoordinateEpoch() or None) if srs else None

    def normalized_epoch(value):
        text = str(value).strip()
        return float(text) if re.fullmatch(r"[0-9]{4}(?:\.[0-9]+)?", text) else text

    if not survey_epoch or not any(
        epochs[k] for k in ("declared_map", "fitted_control_frame", "ortho", "dsm")
    ):
        shared.append(
            {
                "code": "unknown_coordinate_epoch",
                "message": "Both survey and map reference epochs are required",
            }
        )
    if len({normalized_epoch(e) for e in epochs.values() if e}) > 1:
        shared.append({"code": "epoch_mismatch", "message": "Survey and map reference epochs disagree"})
        xy_ok = z_xy_ok = False
    if not points.document["survey"]["surveyed_on"]:
        shared.append({"code": "survey_date_missing", "message": "Survey date unavailable"})
    if marks and (
        marks.get("schema") != "dronestrata.ortho-pixel-marks/v1"
        or marks.get("pixel_origin") != "gdal-corner"
    ):
        raise ValueError("Expected ortho-pixel-marks/v1 in GDAL corner coordinates")
    marked = pixels.unique_rows(marks.get("marks", []))
    if not marked.keys() <= {p["id"] for p in checks}:
        raise ValueError("Only admitted check IDs can receive raster marks")
    for item in marked.values():
        pixels.finite(item.get("column"))
        pixels.finite(item.get("row"))
    seams, repeats = _pair_metrics(marks, plan, ortho)
    reasons = {p["id"]: "unmarked" if xy_ok else "horizontal CRS unavailable or incompatible" for p in checks}
    xy = {}
    if xy_ok and marks:
        raw = pixels.measure(
            ortho_path, private / "survey.json", markpath, verified_raster_sha256=task["identities"]["ortho"]
        )
        for row in raw["observations"]:
            ident = row["id"]
            if "radial_m" in row:
                xy[ident] = {
                    "easting_m": row["delta_e_m"],
                    "northing_m": row["delta_n_m"],
                    "horizontal_m": row["radial_m"],
                }
                reasons.pop(ident)
            else:
                reasons[ident] = row["reason"]
    xy_shared = list(shared)
    if marks.get("blind_to_survey") is not True or not str(marks.get("observer") or "").strip():
        xy_shared.append(
            {"code": "blind_marking_missing", "message": "Primary blind observer evidence unavailable"}
        )
    if (
        not repeats["independent_repeat"]
        or not repeats["observations"]
        or any(r["distance_px"] is None for r in repeats["observations"])
    ):
        xy_shared.append({"code": "repeat_marks_missing", "message": "Independent repeats are incomplete"})
    horizontal = _component("horizontal", checks, xy, reasons, plan, xy_shared, xy_ok)
    horizontal["repeatability"] = repeats
    if repeats["p95_px"] is not None and xy_ok and plan["horizontal_rmse_m"] is not None:
        gt = ortho.GetGeoTransform()
        repeat_by_id = pixels.unique_rows(marks.get("repeat_marks", []))
        metre_values = []
        for r in repeats["observations"]:
            if r["distance_px"] is None:
                continue
            a, b = marked[r["id"]], repeat_by_id[r["id"]]
            dx, dy = b["column"] - a["column"], b["row"] - a["row"]
            metre_values.append(math.hypot(dx * gt[1] + dy * gt[2], dx * gt[4] + dy * gt[5]))
        repeats["p95_m"] = camera._upper_p95(metre_values)
        if repeats["p95_m"] > plan["horizontal_rmse_m"] / 2 and horizontal["state"] != FAIL:
            horizontal["state"] = SHORT
            horizontal["reasons"].append(
                {
                    "code": "repeat_disagreement",
                    "message": "Repeat marking exceeds half the horizontal error budget",
                }
            )
    comparable_z = z_xy_ok and camera_report["product"].get("vertical_comparable")
    if task["engine"] == "micmac":
        comparable_z = (
            comparable_z and dsm.GetMetadataItem("DRONESTRATA_DSM_HEIGHT_ENCODING") == "METRIC_CONFIRMED"
        )
    z, reasons = {}, {}
    band = dsm.GetRasterBand(1)
    surface = [p for p in checks if p["id"] in plan["surface_check_ids"]]
    for point in surface:
        ident = point["id"]
        if not comparable_z:
            reasons[ident] = "unverified datum or delivered height encoding"
            continue
        inv = gdal.InvGeoTransform(dsm.GetGeoTransform())
        x, y = map(math.floor, gdal.ApplyGeoTransform(inv, point["easting"], point["northing"]))
        if not (0 <= x < dsm.RasterXSize and 0 <= y < dsm.RasterYSize):
            reasons[ident] = "outside_raster"
            continue
        val = band.ReadAsArray(x, y, 1, 1).item()
        if (
            not band.GetMaskBand().ReadAsArray(x, y, 1, 1).item()
            or val == band.GetNoDataValue()
            or not math.isfinite(val)
        ):
            reasons[ident] = "nodata"
            continue
        scale = band.GetScale()
        height = val * (scale if scale is not None else 1) + (band.GetOffset() or 0)
        z[ident] = {"height_m": height - point["height"]}
    vertical = _component("vertical", surface, z, reasons, plan, shared, comparable_z)
    vertical.update(
        sampling="containing native cell, mask and band scale/offset",
        comparable=bool(comparable_z),
        surface_excluded_ids=[p["id"] for p in checks if p["id"] not in plan["surface_check_ids"]],
    )
    coverage = task.get("frozen_coverage") or _coverage(run, ortho, xy_ok, plan, task["engine"])
    if any(identity(p) != token for p, token in before.items()):
        raise ValueError("A delivered raster changed during measurement")
    return {
        "ortho": horizontal,
        "dsm": vertical,
        "coverage": coverage,
        "seams": seams,
        "coordinate_epochs": epochs,
    }


def stamp_survey_frame(run, ortho_path, dsm_path):
    """Embed a fitted ground CRS and native Malt elevation semantics before hashing."""
    from .survey_points import _parse_xml

    _configure_managed_gdal_data()
    from osgeo import gdal, osr

    gdal.UseExceptions()
    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
    points = load(run / ".accuracy/survey.json")
    cam = json.loads((run / ".accuracy/camera.json").read_bytes())
    if not cam["product"]["referenced"] or cam["control"]["use"] != "fitted":
        raise ValueError("Ground CRS assignment requires a verified control-only orientation")
    epsg = points.document["coordinate_system"]["epsg"]
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    for path in (ortho_path, dsm_path):
        ds = gdal.Open(str(path), gdal.GA_Update)
        ref = ds.GetSpatialRef()
        if ref and not ref.IsSame(srs):
            raise ValueError("The raster carries a spatial reference different from the fitted controls")
        gt = ds.GetGeoTransform(can_return_null=True)
        inv = gdal.InvGeoTransform(gt) if gt else None
        if not inv:
            raise ValueError("MicMac raster has no invertible terrain geotransform")
        controls = [
            gdal.ApplyGeoTransform(inv, p["easting"], p["northing"]) for p in points.points("control")
        ]
        if not any(0 <= x < ds.RasterXSize and 0 <= y < ds.RasterYSize for x, y in controls):
            raise ValueError("Surveyed controls fall outside the delivered MicMac raster")
        ds.SetGeoTransform(gt)
        ds.SetProjection(srs.ExportToWkt())
        ds.FlushCache()
        ds = None
    # Only terminal Malt FileOriMnt metadata can certify the height encoding.
    # Carry the native terrain mask into the delivered band's NoData values.
    xml = dsm_path.with_suffix(".xml")
    if not xml.is_file():
        return {"height_encoding": "unknown"}
    metadata = _parse_xml(xml, "FileOriMnt")
    native = metadata.findtext("NameFileMnt") or ""
    mask_name = metadata.findtext("NameFileMasque") or ""
    if Path(native).name != dsm_path.name or not mask_name:
        return {"height_encoding": "unknown"}
    candidates = [dsm_path.parent / mask_name, run / mask_name]
    mask_path = next(
        (p.resolve() for p in candidates if p.is_file() and run.resolve() in p.resolve().parents), None
    )
    if not mask_path:
        return {"height_encoding": "unknown"}
    offset, scale = float(metadata.findtext("OrigineAlti")), float(metadata.findtext("ResolutionAlti"))
    if not all(map(math.isfinite, (offset, scale))) or scale <= 0:
        raise ValueError("Invalid Malt elevation encoding")
    ds = gdal.Open(str(dsm_path), gdal.GA_Update)
    mask = gdal.Open(str(mask_path))
    expected = tuple(map(int, metadata.findtext("NombrePixels").split()))
    if (ds.RasterXSize, ds.RasterYSize) != expected or (mask.RasterXSize, mask.RasterYSize) != expected:
        return {"height_encoding": "unknown"}
    band = ds.GetRasterBand(1)
    nd = band.GetNoDataValue()
    if nd is None:
        return {"height_encoding": "unknown"}
    for y in range(0, expected[1], 128):
        h = min(128, expected[1] - y)
        block = band.ReadAsArray(0, y, expected[0], h)
        block[mask.GetRasterBand(1).ReadAsArray(0, y, expected[0], h) == 0] = nd
        band.WriteArray(block, 0, y)
    band.SetScale(scale)
    band.SetOffset(offset)
    band.SetUnitType("m")
    ds.SetMetadataItem("DRONESTRATA_DSM_HEIGHT_ENCODING", "METRIC_CONFIRMED")
    ds.FlushCache()
    return {"height_encoding": "metric", "scale": scale, "offset": offset}
