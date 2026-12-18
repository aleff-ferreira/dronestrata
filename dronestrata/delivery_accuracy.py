# SPDX-License-Identifier: AGPL-3.0-or-later
"""Freeze independent survey inputs before reconstruction and bind assessments to delivered bytes."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from . import accuracy_check as camera
from . import survey_points as survey
from .paths import OP_LOG_DIR

REPORT = "QA/accuracy_report.json"
SCHEMA = "dronestrata.delivered-accuracy/v1"
HEX = re.compile("[0-9a-f]{64}")


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _bounds(value):
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(type(n) not in (float, int) or not math.isfinite(n) for n in value)
    ):
        raise ValueError("AOI bounds require four finite projected metre coordinates")
    if value[0] >= value[2] or value[1] >= value[3]:
        raise ValueError("AOI bounds must have positive width and height")
    return list(map(float, value))


def normalize_plan(spec, points):
    if not isinstance(spec, dict):
        raise ValueError("The accuracy plan must be a JSON object")
    allowed = {
        "horizontal_rmse_m",
        "vertical_rmse_m",
        "aoi_bounds",
        "strata",
        "independence_basis",
        "epoch_basis",
        "map_coordinate_epoch",
        "surface_check_ids",
        "seam_ids",
        "repeat_ids",
        "evidence_kind",
        "aoi_polygon",
        "seam_windows",
    }
    if set(spec) - allowed:
        raise ValueError(f"Unknown accuracy plan fields: {sorted(set(spec) - allowed)}")
    kind = spec.get("evidence_kind", "unspecified")
    if kind not in ("field", "fixture", "unspecified"):
        raise ValueError("evidence_kind must be field, fixture or unspecified")
    result = {"evidence_kind": kind}
    for key, default in (("horizontal_rmse_m", 0.10), ("vertical_rmse_m", 0.15)):
        value = spec.get(key, default)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{key} requires a positive finite target or null")
        result[key] = value
    if all(result[k] is None for k in result):
        raise ValueError("Declare at least one accuracy target")
    result["aoi_bounds"] = _bounds(spec["aoi_bounds"]) if spec.get("aoi_bounds") is not None else None
    if "aoi_polygon" in spec:
        polygon = spec["aoi_polygon"]
        if (
            not isinstance(polygon, dict)
            or set(polygon) != {"type", "coordinates"}
            or polygon["type"] != "Polygon"
        ):
            raise ValueError("aoi_polygon must be a projected GeoJSON Polygon geometry")
        rings = polygon["coordinates"]
        if (
            not isinstance(rings, list)
            or not rings
            or len(rings) > 100
            or any(not isinstance(r, list) for r in rings)
            or sum(map(len, rings)) > 4096
        ):
            raise ValueError("Invalid number of AOI rings or vertices")
        for ring in rings:
            if (
                len(ring) < 4
                or ring[0] != ring[-1]
                or any(
                    not isinstance(p, list)
                    or len(p) != 2
                    or any(type(n) not in (int, float) or not math.isfinite(n) for n in p)
                    for p in ring
                )
            ):
                raise ValueError("AOI rings must close and contain finite projected XY coordinates")
        xs, ys = zip(*rings[0])
        box = _bounds([min(xs), min(ys), max(xs), max(ys)])
        if result["aoi_bounds"] and result["aoi_bounds"] != box:
            raise ValueError("AOI bounds must match the polygon envelope")
        result.update(aoi_polygon=polygon, aoi_bounds=box)
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "polygon.json"
            data.write_bytes(encoded(polygon))
            run_worker([data], "_polygon")
    strata = spec.get("strata", {})
    if not isinstance(strata, dict) or len(strata) > 100:
        raise ValueError("Expected at most 100 named strata")
    result["strata"] = {}
    for label, box in strata.items():
        if not isinstance(label, str) or not 0 < len(label.strip()) <= 80:
            raise ValueError("Each stratum requires a name")
        box = _bounds(box)
        aoi = result["aoi_bounds"]
        if not aoi or box[0] < aoi[0] or box[1] < aoi[1] or box[2] > aoi[2] or box[3] > aoi[3]:
            raise ValueError("Every stratum must lie inside the frozen AOI")
        result["strata"][label] = box
    roster = {p["id"] for p in points.points("check")}
    for key in ("surface_check_ids", "seam_ids", "repeat_ids"):
        ids = spec.get(key, [])
        if (
            not isinstance(ids, list)
            or len(ids) > 10000
            or any(
                not isinstance(i, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", i) for i in ids
            )
            or len(ids) != len(set(ids))
        ):
            raise ValueError(f"{key} must contain unique identifiers")
        if key != "seam_ids" and not set(ids) <= roster:
            raise ValueError(f"{key} must refer only to declared check points")
        result[key] = sorted(ids)
    windows = spec.get("seam_windows", {})
    if not isinstance(windows, dict) or not set(windows) <= set(result["seam_ids"]):
        raise ValueError("Every seam window must name a registered seam")
    result["seam_windows"] = {key: _bounds(bounds) for key, bounds in windows.items()}
    if "map_coordinate_epoch" in spec:
        epoch = spec["map_coordinate_epoch"]
        if not isinstance(epoch, str) or not 0 < len(epoch.strip()) <= 32:
            raise ValueError("map_coordinate_epoch must identify the product reference epoch")
        result["map_coordinate_epoch"] = epoch.strip()
    for key in ("independence_basis", "epoch_basis"):
        value = spec.get(key, "")
        if not isinstance(value, str) or len(value) > 1000:
            raise ValueError(f"{key} must be a short description")
        result[key] = value.strip()
    return result


def _plan_id(raw, plan):
    return digest(raw + b"\x00" + encoded(plan))


def admit(raw, spec, root=None):
    """Keep the operator's exact survey bytes, including its original pixel convention."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= survey.MAX_FILE_BYTES:
        raise ValueError("Invalid size for survey points")
    points = survey.validate(survey._strict_json(raw.decode("utf-8-sig")))
    plan = normalize_plan(spec, points)
    base = Path(root or OP_LOG_DIR / "accuracy_plans")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = _plan_id(raw, plan)
    directory = base / key
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        staged = Path(tmp) / "plan"
        staged.mkdir(mode=0o700)
        atomic(staged / "survey.json", raw)
        atomic(staged / "plan.json", encoded(plan))
        try:
            staged.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
    load_plan(directory, key)
    return {
        "plan_id": key,
        "survey_sha256": digest(raw),
        "controls": len(points.points("control")),
        "checks": len(points.points("check")),
        "targets": {k: plan[k] for k in ("horizontal_rmse_m", "vertical_rmse_m")},
    }


def load_plan(directory, key):
    if not isinstance(key, str) or not HEX.fullmatch(key):
        raise ValueError("Invalid accuracy plan identity")
    raw = (directory / "survey.json").read_bytes()
    plan = json.loads((directory / "plan.json").read_bytes())
    if _plan_id(raw, plan) != key:
        raise ValueError("The frozen survey or accuracy plan has changed")
    return survey.load(directory / "survey.json"), plan


def admitted(key):
    if not isinstance(key, str) or not HEX.fullmatch(key):
        raise ValueError("Invalid accuracy plan identity")
    return load_plan(OP_LOG_DIR / "accuracy_plans" / key, key)


def control_files(points):
    files = survey.to_micmac_xml(points, role="control", incertitude="survey")
    xy = [(p["easting"], p["northing"]) for p in points.points("control") if p["id"] in files.included]
    if files.excluded or len(xy) < 3 or survey._hull_area(xy) <= 1e-8:
        raise ValueError(
            "GCP fitting requires three noncollinear controls with at least two image marks each"
        )
    return files


def prepare_run(run, key, photos, engine, mode, legacy_gcp=False, *, parent=None):
    if parent and (Path(parent) / ".accuracy" / "binding.json").is_file():
        prior_dir = Path(parent) / ".accuracy"
        prior = json.loads((prior_dir / "binding.json").read_bytes())
        if key and key != prior["plan_id"]:
            raise ValueError("This resume belongs to a different frozen accuracy plan")
        key = prior["plan_id"]
        source = prior_dir
    elif key:
        if parent:
            raise ValueError(
                "A new accuracy plan requires a fresh build. The selected checkpoint predates the frozen survey."
            )
        if not isinstance(key, str) or not HEX.fullmatch(key):
            raise ValueError("Invalid accuracy plan identity")
        source = OP_LOG_DIR / "accuracy_plans" / key
    else:
        return None
    points, _ = load_plan(source, key)
    if legacy_gcp:
        raise ValueError(
            "Use the admitted control roles for an assessed run. Legacy GCP XML has no independent role ledger."
        )
    issues = survey.check_against_photos(points, photos)
    if issues:
        raise survey.SurveyPointsError(issues)
    private = run / ".accuracy"
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic(private / "survey.json", (source / "survey.json").read_bytes())
    atomic(private / "plan.json", (source / "plan.json").read_bytes())
    load_plan(private, key)
    binding = {"plan_id": key, "engine": engine, "georef_mode": mode, "control_ids_fitted": []}
    if engine == "micmac" and mode == "gcp":
        files = control_files(points)
        for filename, content in (
            ("controls.xml", files.ground_xml),
            ("control_marks.xml", files.measures_xml),
        ):
            atomic(private / filename, content.encode())
        binding["control_ids_fitted"] = list(files.included)
    atomic(private / "binding.json", encoded(binding))
    return binding


def micmac_camera(run, orientation, georef_ok, pattern, mm3d, env=None, *, gps_fit=None):
    """Intersect marks on frozen cameras. EXIF projects XY with the same similarity as the TIFF."""
    import xml.etree.ElementTree as ET

    private = run / ".accuracy"
    binding = json.loads((private / "binding.json").read_bytes())
    points, plan = load_plan(private, binding["plan_id"])
    frame = points.document["coordinate_system"]
    controlled = binding["georef_mode"] == "gcp" and bool(binding["control_ids_fitted"]) and georef_ok
    transform = (gps_fit or {}).get("local_to_grid") if georef_ok and (gps_fit or {}).get("ok") else None
    gps_ok = bool(transform and gps_fit.get("epsg") == frame["epsg"])
    ori = run / f"Ori-{orientation}"
    named = sorted(ori.glob("*.xml"))
    identity = (
        digest(encoded({"xml": {p.name: camera._sha256_file(p) for p in named}, "local_to_grid": transform}))
        if named
        else None
    )
    measured, positions = {}, []
    method = {"engine": "micmac", "basis": "GCPCtrl on sealed orientation"}
    if (controlled or gps_ok) and identity:
        for role in ("control", "check"):
            files = survey.to_micmac_xml(points, role=role, incertitude="placeholder")
            reported = {}
            if files.included:
                ground = private / f"evaluate_{role}.xml"
                marks = private / f"evaluate_{role}_marks.xml"
                xml = ET.fromstring(files.ground_xml)
                if gps_ok:
                    # Use a zero reference in the local frame. The negative of
                    # GCPCtrl's residual is then the photo-intersected position.
                    for node in xml.findall("OneAppuisDAF/Pt"):
                        node.text = "0 0 0"
                atomic(ground, ET.tostring(xml, encoding="utf-8"))
                atomic(marks, files.measures_xml.encode())
                args = [
                    str(mm3d),
                    "GCPCtrl",
                    pattern,
                    orientation,
                    str(ground.relative_to(run)),
                    str(marks.relative_to(run)),
                ]
                log = private / f"GCPCtrl_{role}.log"
                with log.open("w") as output:
                    proc = subprocess.run(
                        args, cwd=run, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=180
                    )
                method[role + "_exit"] = proc.returncode
                if proc.returncode == 0:
                    reported = camera.parse_gcpctrl(log.read_text(errors="replace").splitlines())
            if controlled and role == "control" and set(reported) != set(binding["control_ids_fitted"]):
                raise ValueError("The sealed MicMac orientation could not reproduce all fitted controls")
            measurements = camera.measurements_from_gcpctrl(points, role, reported)
            if gps_ok:
                a, b, tx, ty = transform
                for ident, (dx, dy, dz) in reported.items():
                    measurements[ident] = camera.Measurement(
                        "measured",
                        (tx - a * dx + b * dy, ty - b * dx - a * dy, -dz),
                        detail={"source": "GCPCtrl, EXIF map similarity"},
                    )
            measured.update(measurements)
        for file in sorted(ori.glob("Orientation-*.xml")):
            center = ET.parse(file).findtext(".//Externe/Centre")
            if center:
                x, y, _ = map(float, center.split())
                if gps_ok:
                    a, b, tx, ty = transform
                    x, y = tx + a * x - b * y, ty + b * x + a * y
                positions.append((x, y))
    ref = bool((controlled or gps_ok) and identity)
    product = {
        "engine": "micmac",
        "identity": {"solution_sha256": identity},
        "referenced": ref,
        "epsg": frame["epsg"] if ref else None,
        "vertical_comparable": bool(ref and controlled and frame["vertical"]["kind"] != "unknown"),
        "vertical_note": "Surveyed control height frame"
        if controlled
        else "EXIF alignment supplies horizontal coordinates only",
    }
    report = camera.assess(
        points,
        measured,
        product=product,
        area=camera._area_from_positions(positions, "oriented camera centres"),
        method=method,
        fitted_roles=("control",) if controlled else (),
        target_horizontal_rmse_m=plan["horizontal_rmse_m"],
        target_vertical_rmse_m=plan["vertical_rmse_m"],
    )
    atomic(private / "camera.json", encoded(report))
    return report


@contextmanager
def _run_lock(directory):
    # Every writer, including command-line and web workers, uses this per-run lock.
    with (directory / "write.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def run_worker(args, command="_raster"):
    from importlib import import_module
    from .paths import MANAGED_TOOLS_ROOT as TOOLS_ROOT

    try:
        import_module("osgeo.gdal")
    except ImportError:
        candidates = (
            TOOLS_ROOT / "env_colmap/bin/python",
            Path(__file__).resolve().parents[1] / ".dronestrata_tools/env_colmap/bin/python",
            TOOLS_ROOT / "env_colmap/python.exe",
        )
        python = next((p for p in candidates if p.is_file()), None)
        if not python:
            raise ValueError("The managed GDAL interpreter is required for delivered-map checks")
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]), GDAL_PAM_ENABLED="NO")
        result = subprocess.run(
            [str(python), "-B", "-m", "dronestrata.delivery_accuracy", command, *map(str, args)],
            env=env,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise ValueError(result.stderr.strip()[-1000:] or "Delivered-map worker failed")
        return json.loads(result.stdout)
    from .delivered_rasters import evaluate, stamp_survey_frame, validate_polygon

    function = {"_raster": evaluate, "_stamp": stamp_survey_frame, "_polygon": validate_polygon}[command]
    return function(*map(Path, args))


def remember_tawny_grid(run, directory, ortho, coverage):
    """Bind the source label to the Tawny grid before any output CRS assignment."""
    from .survey_points import _parse_xml

    root = run / directory
    label, metadata = root / "Label.tif", root / "MTDOrtho.xml"
    if coverage.get("status") != "measured" or not label.is_file() or not metadata.is_file():
        return
    world = ortho.with_suffix(".tfw")
    if not world.is_file():
        return
    mtd = _parse_xml(metadata, "FileOriMnt")
    origin = list(map(float, mtd.findtext("OriginePlani").split()))
    res = list(map(float, mtd.findtext("ResolutionPlani").split()))
    w = list(map(float, world.read_text().split()))
    expected = [res[0], 0.0, 0.0, res[1], *origin]
    # MicMac world files round the projected coordinates to decimal text.
    if len(w) != 6 or any(
        abs(a - b) > max(1e-9, min(abs(t) for t in res) * 0.05) for a, b in zip(w, expected)
    ):
        return
    atomic(
        run / ".accuracy/tawny.json",
        encoded(
            {
                "label": str(label.relative_to(run)),
                "label_sha256": camera._sha256_file(label),
                "size": list(map(int, mtd.findtext("NombrePixels").split())),
                "metadata_sha256": camera._sha256_file(metadata),
                "world_sha256": camera._sha256_file(world),
                "mask_method": coverage.get("method"),
            }
        ),
    )


def stamp_micmac(run, ortho, dsm):
    return run_worker([run, ortho, dsm], "_stamp")


def summarize_camera(raw):
    return {
        "state": raw["verdict"],
        "method": raw["method"]["basis"],
        "solution": raw["product"].get("identity", {}),
        "horizontal": raw["horizontal"],
        "vertical": raw["vertical"],
        "control_use": raw["control"]["use"],
        "checks": [
            {"id": p["id"], "status": p["status"], "reason": p.get("reason"), "residual": p["residual"]}
            for p in raw["checks"]
        ],
    }


def assess_product(run, contract, ortho, dsm, marks_bytes=None):
    run = Path(run)
    private = run / ".accuracy"
    binding_path = private / "binding.json"
    if not binding_path.exists():
        return None
    with _run_lock(private):
        binding = json.loads(binding_path.read_bytes())
        points, plan = load_plan(private, binding["plan_id"])
        inputs = {k: contract["artifacts"][k].get("content_sha256") for k in ("ortho", "dsm")}
        if not all(isinstance(v, str) and HEX.fullmatch(v) for v in inputs.values()):
            raise ValueError("Both delivered rasters require validated byte identities")
        camera_file = private / "camera.json"
        if binding["engine"] == "colmap" and not camera_file.exists():
            raw = camera.measure_colmap_run(
                run,
                points,
                target_horizontal_rmse_m=plan["horizontal_rmse_m"],
                target_vertical_rmse_m=plan["vertical_rmse_m"],
            )
            atomic(camera_file, encoded(raw))
        if not camera_file.is_file():
            raise ValueError("The camera assessment for this run was not recorded")
        saved = read_current(run, contract) if (run / REPORT).exists() else None

        def verified_previous_report():
            for kind, path in (("ortho", ortho), ("dsm", dsm)):
                if camera._sha256_file(Path(path)) != inputs[kind]:
                    raise ValueError(f"Delivered {kind} bytes changed after assessment")
            return saved

        if saved and (marks_bytes is None or saved.get("marks_sha256") == digest(marks_bytes)):
            return verified_previous_report()
        if marks_bytes is not None:
            if len(marks_bytes) > survey.MAX_FILE_BYTES:
                raise ValueError("Raster marks exceed the input limit")
            marks = survey._strict_json(marks_bytes.decode("utf-8-sig"))
            if not isinstance(marks, dict) or (marks.get("raster_sha256"), marks.get("survey_sha256")) != (
                inputs["ortho"],
                points.source["sha256"],
            ):
                raise ValueError("Marks must identify the exact delivered raster and frozen survey")
            if (
                marks.get("schema") != "dronestrata.ortho-pixel-marks/v1"
                or marks.get("pixel_origin") != "gdal-corner"
            ):
                raise ValueError("Expected ortho-pixel-marks/v1 in GDAL corner coordinates")
            for field in ("observer", "repeat_observer"):
                value = marks.get(field, "")
                if not isinstance(value, str) or len(value) > 200:
                    raise ValueError(f"{field} must be a short text identifier")
            for field in ("blind_to_survey", "repeat_blind"):
                if type(marks.get(field, False)) is not bool:
                    raise ValueError(f"{field} must be true or false")
            for group in ("marks", "repeat_marks", "seams"):
                rows = marks.get(group, [])
                if not isinstance(rows, list) or any(
                    not isinstance(r, dict) or not isinstance(r.get("id"), str) for r in rows
                ):
                    raise ValueError(f"{group} requires a list of observations with IDs")
            if saved and saved.get("marks_sha256"):
                previous = json.loads((private / "marks" / (saved["marks_sha256"] + ".json")).read_bytes())
                unchanged = True
                for field, group in (
                    ("observer", "marks"),
                    ("blind_to_survey", "marks"),
                    ("repeat_observer", "repeat_marks"),
                    ("repeat_blind", "repeat_marks"),
                ):
                    if previous.get(group) and marks.get(field) != previous.get(field):
                        raise ValueError("Recorded observer identity and blinding statements are immutable")
                    unchanged = unchanged and marks.get(field) == previous.get(field)
                for group in ("marks", "repeat_marks", "seams"):
                    updated = {m["id"]: m for m in marks.get(group, [])}
                    if len(updated) != len(marks.get(group, [])):
                        raise ValueError("A marking group contains a duplicate ID")
                    if any(updated.get(m["id"]) != m for m in previous.get(group, [])):
                        raise ValueError(
                            "A recorded observation cannot be edited or removed from this assessment"
                        )
                    unchanged = unchanged and len(updated) == len(previous.get(group, []))
                if unchanged:
                    return verified_previous_report()
            marksha = digest(marks_bytes)
            markpath = private / "marks" / (marksha + ".json")
            atomic(markpath, marks_bytes)
        else:
            marksha = None
            markpath = private / "no_marks"
        with tempfile.TemporaryDirectory(dir=private) as tmp:
            task = Path(tmp) / "task.json"
            atomic(
                task,
                encoded(
                    {
                        "identities": inputs,
                        "engine": binding["engine"],
                        "frozen_coverage": saved["coverage"] if saved else None,
                    }
                ),
            )
            raster = run_worker([run, ortho, dsm, markpath, task])
        raw = json.loads(camera_file.read_bytes())
        components = [
            raster[k]["state"]
            for k in ("ortho", "dsm", "coverage", "seams")
            if raster[k]["state"] != "not_requested"
        ]
        state = (
            "failed"
            if "failed" in components or raw["verdict"] == camera.FAILED
            else (
                "measured_pass"
                if components
                and all(s == "measured_pass" for s in components)
                and raw["verdict"] == camera.VALIDATED
                else "insufficient_evidence"
            )
        )
        supplemental = bool(saved and saved.get("marks_sha256"))
        if supplemental and state == "measured_pass":
            state = "insufficient_evidence"
        report = {
            "schema": SCHEMA,
            "evidence_kind": plan.get("evidence_kind", "unspecified"),
            "supplemental_after_scoring": supplemental,
            "engine": binding["engine"],
            "plan_id": binding["plan_id"],
            "survey_sha256": points.source["sha256"],
            "dataset_sha256": (contract.get("dataset") or {}).get("digest"),
            "raster_sha256": inputs,
            "marks_sha256": marksha,
            "previous_report_sha256": digest(encoded(saved)) if saved else None,
            "state": state,
            "claim": "project engineering screen",
            "standards_claim": False,
            "camera": summarize_camera(raw),
            **raster,
        }
        data = encoded(report)
        atomic(private / "reports" / (digest(data) + ".json"), data)
        atomic(run / REPORT, data)
        return report


def read_current(run, contract):
    path = Path(run) / REPORT
    if not path.exists():
        if contract.get("accuracy_unavailable") and contract.get("state") != "accepted":
            return None
        if contract.get("accuracy_plan_id"):
            raise ValueError("The bound delivered-map assessment is missing")
        return None
    data = path.read_bytes()
    report = json.loads(data)
    if report.get("schema") != SCHEMA:
        if contract.get("accuracy_plan_id"):
            raise ValueError("The expected delivered-map assessment has been replaced")
        return None
    archive = Path(run) / ".accuracy" / "reports" / (digest(data) + ".json")
    if (
        not contract.get("accuracy_plan_id")
        or report["plan_id"] != contract["accuracy_plan_id"]
        or report["raster_sha256"]
        != {k: contract["artifacts"][k].get("content_sha256") for k in ("ortho", "dsm")}
        or report["dataset_sha256"] != (contract.get("dataset") or {}).get("digest")
        or not archive.is_file()
        or archive.read_bytes() != data
    ):
        raise ValueError("The assessment does not match the selected product")
    return report


def attach(run, contract, ortho, dsm):
    binding = Path(run) / ".accuracy/binding.json"
    if binding.is_file():
        contract["accuracy_plan_id"] = json.loads(binding.read_bytes())["plan_id"]
        if all((contract["artifacts"].get(k) or {}).get("content_sha256") for k in ("ortho", "dsm")):
            try:
                assess_product(run, contract, ortho, dsm)
            except (RuntimeError, ValueError) as exc:
                if contract["state"] == "accepted":
                    raise
                contract["accuracy_unavailable"] = f"Candidate could not be assessed: {exc}"
        else:
            contract["accuracy_unavailable"] = (
                "Both candidate rasters must decode before measuring the delivered map"
            )


def receipt(run, contract, report):
    private = Path(run) / ".accuracy"
    points, plan = load_plan(private, report["plan_id"])
    return {
        "state": report["state"],
        "report_sha256": digest(encoded(report)),
        "components": {k: report[k]["state"] for k in ("camera", "ortho", "dsm", "coverage", "seams")},
        "raster_sha256": report["raster_sha256"],
        "survey_sha256": report["survey_sha256"],
        "check_ids": [p["id"] for p in points.points("check")],
        "repeat_ids": plan["repeat_ids"],
        "seam_ids": plan["seam_ids"],
        "seam_windows": plan.get("seam_windows", {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("admit")
    reg.add_argument("survey", type=Path)
    reg.add_argument("plan", type=Path)
    score = sub.add_parser("review")
    score.add_argument("run", type=Path)
    score.add_argument("marks", type=Path)
    polygon = sub.add_parser("_polygon")
    polygon.add_argument("path", type=Path)
    stamp = sub.add_parser("_stamp")
    stamp.add_argument("paths", type=Path, nargs=3)
    worker = sub.add_parser("_raster")
    worker.add_argument("paths", type=Path, nargs=5)
    args = parser.parse_args()
    try:
        if args.command == "admit":
            result = admit(args.survey.read_bytes(), json.loads(args.plan.read_bytes()))
        elif args.command == "review":
            contract = json.loads((args.run / "QA/product_contract.json").read_bytes())
            result = review(args.run, contract, args.marks.read_bytes())
        elif args.command == "_polygon":
            from .delivered_rasters import validate_polygon

            result = validate_polygon(args.path)
        elif args.command == "_stamp":
            from .delivered_rasters import stamp_survey_frame

            result = stamp_survey_frame(*args.paths)
        else:
            from .delivered_rasters import evaluate

            result = evaluate(*args.paths)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, allow_nan=False))


def review(run, contract, marks):
    run = Path(run).resolve()
    if not contract.get("accuracy_plan_id"):
        raise ValueError("This run has no frozen accuracy plan")
    paths = [Path(contract["artifacts"][k]["path"]).resolve(strict=True) for k in ("ortho", "dsm")]
    if any(run not in p.parents for p in paths):
        raise ValueError("Delivered rasters must belong to the selected run")
    return assess_product(run, contract, *paths, marks_bytes=marks)


if __name__ == "__main__":
    main()
