# SPDX-License-Identifier: AGPL-3.0-or-later
"""P1 calibration harness: fusion-drop and repeat-fusion experiments.

Every experiment reuses a verified post-dense checkpoint: the camera solution,
georeference, and PatchMatch depth products are retained byte-identical, and
only fusion, filtering, DSM, orthomosaic, and QA run again.  A *fusion-drop*
experiment removes a chosen image subset (typically one flight strip) from the
fusion list, the sparse model text, and the staged images, so the produced
map is what the survey would have yielded had that strip never been flown —
its measured QA delta is a supervised label for predicted acquisition gain.
A *repeat* experiment changes nothing and quantifies the run-to-run variance
floor that bounds every claim a predictor may later make.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


EXPERIMENT_SCHEMA = "dronestrata.evidence-experiment/v1"
VARIANCE_FLOOR_SCHEMA = "dronestrata.evidence-variance-floor/v1"
_MINIMUM_STRIP_PHOTOS = 3
_STRIP_SPLIT_HEADING_DEG = 55.0
_VARIANCE_METRICS = (
    "raw_support_fraction",
    "bounded_support_fraction",
    "local_displacement_p90_m",
    "local_displacement_coverage_penalized_p90_m",
    "valid_rgb_fraction_within_expected_footprint",
)


# ── Strip identification ────────────────────────────────────────────────────

def identify_strips(
    points: Sequence[Mapping[str, Any]],
    *,
    split_heading_deg: float = _STRIP_SPLIT_HEADING_DEG,
    minimum_photos: int = _MINIMUM_STRIP_PHOTOS,
) -> list[dict[str, Any]]:
    """Segment an ordered photo track into flight strips by heading breaks.

    ``points`` are mappings with ``name``, ``x`` and ``y`` (any metric local
    frame), already in capture order.  Reciprocal legs are distinct strips.
    """

    ordered = [
        {"name": str(p["name"]), "x": float(p["x"]), "y": float(p["y"])}
        for p in points
        if math.isfinite(float(p.get("x", math.nan))) and math.isfinite(float(p.get("y", math.nan)))
    ]
    if len(ordered) < 2:
        return []
    strips: list[list[dict[str, Any]]] = [[ordered[0]]]
    previous_heading: float | None = None
    for before, current in zip(ordered, ordered[1:]):
        dx, dy = current["x"] - before["x"], current["y"] - before["y"]
        if math.hypot(dx, dy) < 0.5:
            strips[-1].append(current)
            continue
        heading = math.degrees(math.atan2(dy, dx)) % 360.0
        if previous_heading is not None:
            difference = abs((heading - previous_heading + 180.0) % 360.0 - 180.0)
            if difference > split_heading_deg:
                # The turn photo opens the next leg; reset the heading baseline
                # so the leg's own first segment cannot re-split it into a
                # one-photo fragment.
                strips.append([current])
                previous_heading = None
                continue
        strips[-1].append(current)
        previous_heading = heading
    records = []
    for index, strip in enumerate(strip for strip in strips if len(strip) >= minimum_photos):
        xs = [item["x"] for item in strip]
        ys = [item["y"] for item in strip]
        records.append({
            "strip_id": f"strip-{index + 1:02d}",
            "photo_count": len(strip),
            "image_names": [item["name"] for item in strip],
            "bounds_local": [min(xs), min(ys), max(xs), max(ys)],
            "length_m": math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]),
        })
    return records


def photo_strips_for_run(source_run: Path) -> list[dict[str, Any]]:
    """Identify strips from the staged source images' EXIF track."""

    from ..capture_success import extract_photo_points

    points = extract_photo_points(source_run / "images", quality_sample=0)
    located = [p for p in points if p.lat is not None and p.lon is not None]
    if len(located) < 2:
        return []
    mean_lat = math.radians(sum(p.lat for p in located) / len(located))
    metre_per_deg_lat = 111_320.0
    metre_per_deg_lon = metre_per_deg_lat * math.cos(mean_lat)
    return identify_strips([
        {
            "name": p.name,
            "x": p.lon * metre_per_deg_lon,
            "y": p.lat * metre_per_deg_lat,
        }
        for p in located
    ])


# ── Workspace filtering ─────────────────────────────────────────────────────

def filter_fusion_cfg(text: str, exclude: Iterable[str]) -> str:
    excluded = {str(name) for name in exclude}
    kept = [line for line in text.splitlines() if line.strip() and line.strip() not in excluded]
    if not kept:
        raise ValueError("Fusion-drop would remove every fusion input")
    return "\n".join(kept) + "\n"


def filter_images_txt(text: str, exclude: Iterable[str]) -> str:
    """Drop the two-line records of excluded images from a COLMAP images.txt."""

    excluded = {str(name) for name in exclude}
    lines = text.splitlines()
    kept: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("#") or not line.strip():
            kept.append(line)
            index += 1
            continue
        fields = line.split()
        name = fields[9] if len(fields) >= 10 else ""
        record = lines[index : index + 2]
        if name not in excluded:
            kept.extend(record)
        index += 2
    return "\n".join(kept) + "\n"


# ── Experiment execution ────────────────────────────────────────────────────

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _stats_summary(stats: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in (
        "dsm_bounded_support_fraction",
        "valid_rgb_fraction_within_expected_footprint",
        "local_displacement_p90_m",
        "local_displacement_coverage_penalized_p90_m",
        "local_displacement_measurable_fraction",
    ):
        value = stats.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            target = "bounded_support_fraction" if key == "dsm_bounded_support_fraction" else key
            summary[target] = float(value)
    measurement = stats.get("dsm_support_measurement")
    if isinstance(measurement, Mapping):
        raw = measurement.get("raw_supported_cell_count_within_footprint_union")
        union = measurement.get("footprint_union_cell_count")
        if isinstance(raw, int) and isinstance(union, int) and union > 0:
            summary["raw_support_fraction"] = raw / union
    fixed = stats.get("fixed_domain_displacement")
    if isinstance(fixed, Mapping):
        summary["fixed_domain"] = {
            key: fixed.get(key)
            for key in ("status", "measured_window_count", "planned_window_count", "coverage_penalized_p90_m")
        }
        windows = fixed.get("windows")
        if isinstance(windows, list):
            summary["windows"] = [
                {
                    key: window.get(key)
                    for key in ("index", "normalized_x", "normalized_y", "magnitude_m", "status")
                }
                for window in windows
                if isinstance(window, Mapping)
            ]
    evidence_map = stats.get("evidence_map")
    if isinstance(evidence_map, Mapping) and evidence_map.get("status") == "rendered":
        summary["evidence_map_fractions"] = evidence_map.get("class_fractions_of_expected")
    return summary


def run_fusion_experiment(
    source_run: Path,
    output: Path,
    *,
    experiment_type: str,
    exclude_images: Sequence[str] = (),
    strip_id: str | None = None,
    reference_product: Path | None = None,
    fusion_input_type: str = "geometric",
    fusion_profile: str | None = None,
) -> dict[str, Any]:
    """Run one fusion-onward experiment from a verified checkpoint.

    The staged workspace reuses the source run's PatchMatch outputs read-only;
    excluded images are removed from the fusion list, the sparse model text,
    and the staged images so neither the surface nor the mosaic can use them.
    """

    from .. import colmap_engine as engine
    from ..dense_ablation import _copy_checkpoint_tree, _drain, _stage_images, _write_json
    from ..product_contract import fingerprint_dataset

    source_run = source_run.expanduser().resolve(strict=True)
    output = output.expanduser().resolve(strict=False)
    if output == source_run or source_run in output.parents:
        raise ValueError("Experiment output must not be inside the immutable source run")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Experiment output is not empty: {output}")
    excluded = sorted({str(name) for name in exclude_images})
    if experiment_type not in {"fusion_drop", "repeat"}:
        raise ValueError("experiment_type must be fusion_drop or repeat")
    if experiment_type == "fusion_drop" and not excluded:
        raise ValueError("A fusion-drop experiment requires at least one excluded image")
    if experiment_type == "repeat" and excluded:
        raise ValueError("A repeat experiment must not exclude images")

    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    record: dict[str, Any] = {
        "schema": EXPERIMENT_SCHEMA,
        "status": "running",
        "experiment_type": experiment_type,
        "strip_id": strip_id,
        "excluded_images": excluded,
        "excluded_count": len(excluded),
        "fusion": {"input_type": fusion_input_type, "profile": fusion_profile},
        "started_at": _utc_now(),
        "source_run": str(source_run),
        "timings_seconds": {},
    }
    record_path = output / "experiment.json"
    _write_json(record_path, record)

    source_manifest = json.loads((source_run / "source_manifest.json").read_text(encoding="utf-8"))
    checkpoint = json.loads(
        (source_run / "checkpoints" / "post_dense" / "checkpoint.json").read_text(encoding="utf-8")
    )
    validation = engine.validate_post_dense_checkpoint(
        source_run,
        expected_dataset_digest=str(source_manifest["dataset_fingerprint"]),
        expected_upstream_config=checkpoint["upstream_config"],
        verify_files=True,
    )
    validated = validation["artifacts"]
    record["source_checkpoint_id"] = checkpoint["checkpoint_id"]

    images_dir = _stage_images(source_run, output)
    staged_dataset = fingerprint_dataset(images_dir, recursive=False)
    if staged_dataset["digest"] != source_manifest["dataset_fingerprint"]:
        raise RuntimeError("Source image bytes no longer match the checkpoint dataset")
    for name in excluded:
        staged = images_dir / name
        if not staged.is_symlink() and not staged.is_file():
            raise FileNotFoundError(f"Excluded image is not part of the source run: {name}")
        staged.unlink()
    shutil.copy2(source_run / "source_manifest.json", output / "source_manifest.json")
    for prefix in ("geo", "model_txt"):
        _copy_checkpoint_tree(validated, prefix, output / prefix)
    images_txt = output / "model_txt" / "images.txt"
    if excluded:
        images_txt.write_text(
            filter_images_txt(images_txt.read_text(encoding="utf-8"), excluded),
            encoding="utf-8",
        )
    qa_dir = output / "QA"
    qa_dir.mkdir()
    for name in (
        "dense_crop.json",
        "georeference.json",
        "georeference_preflight.json",
        "registration.json",
        "sparse_frame.json",
        "transform_global.txt",
        "transform_working.txt",
    ):
        source = validated.get(f"QA/{name}")
        if source is not None:
            shutil.copy2(source, qa_dir / name)
    _write_json(qa_dir / "code_provenance.json", engine._capture_code_provenance())
    staging = output / ".staging"
    staging.mkdir()
    _copy_checkpoint_tree(validated, ".staging/SparseModel", staging / "SparseModel")

    # Fusion workspace: PatchMatch outputs are reused read-only via symlinks;
    # only the fusion list changes.
    source_dense = source_run / "dense"
    dense = output / "dense"
    (dense / "stereo").mkdir(parents=True)
    for entry in ("images", "sparse"):
        (dense / entry).symlink_to((source_dense / entry).resolve(strict=True))
    for entry in ("depth_maps", "normal_maps"):
        (dense / "stereo" / entry).symlink_to((source_dense / "stereo" / entry).resolve(strict=True))
    for name in ("patch-match.cfg",):
        shutil.copy2(source_dense / "stereo" / name, dense / "stereo" / name)
    fusion_cfg = (source_dense / "stereo" / "fusion.cfg").read_text(encoding="utf-8")
    (dense / "stereo" / "fusion.cfg").write_text(
        filter_fusion_cfg(fusion_cfg, excluded), encoding="utf-8"
    )

    crop = json.loads((qa_dir / "dense_crop.json").read_text(encoding="utf-8"))
    bounds = tuple(tuple(float(value) for value in crop["bounds_local"][axis]) for axis in ("x", "y", "z"))
    georef = json.loads((qa_dir / "georeference.json").read_text(encoding="utf-8"))
    gps = [float(value) for value in georef["projected_gps_footprint"]]

    phase = time.monotonic()
    fused = dense / "fused.ply"
    colmap = str(engine.COLMAP_ENV / "bin" / "colmap")
    _drain(engine._stream(
        engine._stereo_fusion_command(
            colmap, dense, fused,
            input_type=fusion_input_type,
            canopy_tolerant=False,
            profile_name=fusion_profile,
        ),
        "experiment stereo fusion",
        output,
        progress_stage="build_surface",
        stop_event=None,
    ))
    record["timings_seconds"]["fusion"] = round(time.monotonic() - phase, 3)
    _write_json(record_path, record)

    phase = time.monotonic()
    anchor = georef["anchor"]
    global_cloud = staging / "DenseCloud.laz"
    _drain(engine._export_global_dense(
        str(engine.COLMAP_ENV / "bin" / "pdal"),
        fused,
        global_cloud,
        output,
        anchor_utm_m=(float(anchor["x"]), float(anchor["y"]), float(anchor["z"])),
        srs=str(georef.get("wkt") or f"EPSG:{int(georef['epsg'])}"),
        crop_bounds=str(crop["pdal_bounds"]),
        stop_event=None,
        progress_stage="build_surface",
    ))
    record["timings_seconds"]["global_export"] = round(time.monotonic() - phase, 3)

    phase = time.monotonic()
    ortho = staging / "Orthomosaic.tif"
    dsm = staging / "dsm.tif"
    preflight_stop: dict[str, Any] | None = None
    try:
        _drain(engine._rasterize(
            fused,
            ortho,
            output,
            0.08,
            baseline=None,
            source_manifest=output / "source_manifest.json",
            georef_manifest=qa_dir / "georeference.json",
            dsm_out=dsm,
            prepared_model_txt=output / "model_txt",
            prepared_crop_contract=crop,
        ))
    except (engine.ExternalProcessFailure, engine.PipelineStageFailure):
        # A measured raster-preflight stop is a *result*, not an infrastructure
        # failure: the withheld evidence fragmented the surface below the
        # publishable threshold. Harvest the measured support evidence and the
        # corrective plan the pipeline produced for exactly this deficit.
        sidecar_path = output / "ortho_debug" / "stage_result.json"
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise
        if sidecar.get("component") != "orthorectify" or not isinstance(sidecar.get("evidence"), Mapping):
            raise
        preflight_stop = sidecar
    record["timings_seconds"]["dsm_ortho_qa"] = round(time.monotonic() - phase, 3)

    if preflight_stop is not None:
        evidence = preflight_stop["evidence"]
        summary: dict[str, Any] = {
            key: float(evidence[key])
            for key in ("raw_support_fraction", "bounded_support_fraction")
            if isinstance(evidence.get(key), (int, float))
        }
        try:
            stats = json.loads((output / "ortho_debug" / "stats.json").read_text(encoding="utf-8"))
            summary = {**_stats_summary(stats), **summary}
        except (OSError, json.JSONDecodeError):
            pass
        record["qa_summary"] = summary
        record["preflight_stop"] = {
            "code": preflight_stop.get("code"),
            "surface_integrity": evidence.get("surface_integrity"),
        }
        plan_path = output / "ortho_debug" / "targeted_infill_plan.json"
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            record["corrective_plan"] = {
                "status": plan.get("status"),
                "material_component_count": (plan.get("source_masks") or {}).get("material_component_count"),
                "estimate": plan.get("estimate"),
            }
        except (OSError, json.JSONDecodeError):
            pass
        record.update({
            "status": "completed_preflight_stop",
            "finished_at": _utc_now(),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "orthomosaic": None,
            "dsm": None,
        })
        _write_json(record_path, record)
        return record

    stats = json.loads((output / "ortho_debug" / "stats.json").read_text(encoding="utf-8"))
    record["qa_summary"] = _stats_summary(stats)

    if reference_product is not None:
        phase = time.monotonic()
        audit_path = engine._run_common_domain_audit_in_env(
            Path(reference_product).expanduser().resolve(strict=True),
            ortho,
            output / "QA" / "reference_common_domain.json",
        )
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        displacement = audit.get("candidate_vs_baseline_fixed_domain_displacement") or {}
        record["reference_comparison"] = {
            "reference_product": str(reference_product),
            "audit_path": str(audit_path),
            "candidate_valid_fraction_within_common_expected_domain": audit.get(
                "candidate_valid_fraction_within_common_expected_domain"
            ),
            "candidate_missing_fraction": audit.get("candidate_missing_fraction"),
            "displacement_quantiles": displacement.get("quantiles"),
            "coverage_penalized_p90_m": displacement.get("coverage_penalized_p90_m"),
            "measured_window_count": displacement.get("measured_window_count"),
            "windows": [
                {
                    key: window.get(key)
                    for key in ("index", "normalized_x", "normalized_y", "magnitude_m", "status")
                }
                for window in displacement.get("windows") or []
                if isinstance(window, Mapping)
            ],
        }
        record["timings_seconds"]["reference_audit"] = round(time.monotonic() - phase, 3)

    record.update({
        "status": "completed",
        "finished_at": _utc_now(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "orthomosaic": str(ortho),
        "dsm": str(dsm),
    })
    _write_json(record_path, record)
    return record


def run_split_displacement_measurement(
    source_run: Path,
    output: Path,
    *,
    fused_ply: Path | None = None,
) -> dict[str, Any]:
    """Displacement metric v2: correlate two mosaics from disjoint source halves.

    The fused surface and DSM are held fixed; the source images are split by
    name-sort parity (a partition no mosaic optimizer can influence) and two
    independent orthomosaics are rendered. Their fixed-window displacement is
    an optimizer-independent alignment measurement: a seam or winner optimizer
    can never improve it by choosing which views to compare.
    """

    from .. import colmap_engine as engine
    from ..dense_ablation import _copy_checkpoint_tree, _drain, _stage_images, _write_json
    from ..product_contract import fingerprint_dataset

    source_run = source_run.expanduser().resolve(strict=True)
    output = output.expanduser().resolve(strict=False)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Measurement output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    source_manifest = json.loads((source_run / "source_manifest.json").read_text(encoding="utf-8"))
    checkpoint = json.loads(
        (source_run / "checkpoints" / "post_dense" / "checkpoint.json").read_text(encoding="utf-8")
    )
    validation = engine.validate_post_dense_checkpoint(
        source_run,
        expected_dataset_digest=str(source_manifest["dataset_fingerprint"]),
        expected_upstream_config=checkpoint["upstream_config"],
        verify_files=True,
    )
    validated = validation["artifacts"]
    images_dir = _stage_images(source_run, output)
    if fingerprint_dataset(images_dir, recursive=False)["digest"] != source_manifest["dataset_fingerprint"]:
        raise RuntimeError("Source image bytes no longer match the checkpoint dataset")
    shutil.copy2(source_run / "source_manifest.json", output / "source_manifest.json")
    for prefix in ("geo", "model_txt"):
        _copy_checkpoint_tree(validated, prefix, output / prefix)
    qa_dir = output / "QA"
    qa_dir.mkdir()
    for name in (
        "dense_crop.json", "georeference.json", "georeference_preflight.json",
        "registration.json", "sparse_frame.json", "transform_global.txt", "transform_working.txt",
    ):
        source = validated.get(f"QA/{name}")
        if source is not None:
            shutil.copy2(source, qa_dir / name)
    _write_json(qa_dir / "code_provenance.json", engine._capture_code_provenance())
    (output / ".staging").mkdir()

    dense = output / "dense"
    dense.mkdir()
    fused = dense / "fused.ply"
    surface_source = Path(fused_ply) if fused_ply is not None else source_run / "dense" / "fused.ply"
    shutil.copy2(surface_source, fused)
    source_vis = Path(f"{surface_source}.vis")
    if source_vis.is_file():
        shutil.copy2(source_vis, Path(f"{fused}.vis"))

    images_txt = (output / "model_txt" / "images.txt").read_text(encoding="utf-8")
    model_lines = [
        line for line in images_txt.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    # Image records are line pairs; only the header line of each pair names an
    # image (points2D lines would otherwise leak numeric tokens into the list).
    all_names = sorted(
        line.split()[9] for line in model_lines[0::2] if len(line.split()) >= 10
    )
    halves = {"odd": all_names[0::2], "even": all_names[1::2]}
    crop = json.loads((qa_dir / "dense_crop.json").read_text(encoding="utf-8"))
    orthos: dict[str, Path] = {}
    record: dict[str, Any] = {
        "schema": "dronestrata.displacement-v2/v1",
        "method": "disjoint_source_halves_fixed_windows",
        "partition": "image_name_sort_parity",
        "source_run": str(source_run),
        "half_sizes": {key: len(value) for key, value in halves.items()},
        "timings_seconds": {},
    }
    for label, keep in halves.items():
        exclude = [name for name in all_names if name not in set(keep)]
        model_dir = output / f"model_txt_{label}"
        shutil.copytree(output / "model_txt", model_dir)
        (model_dir / "images.txt").write_text(
            filter_images_txt(images_txt, exclude), encoding="utf-8"
        )
        phase = time.monotonic()
        ortho = output / ".staging" / f"Orthomosaic_{label}.tif"
        _drain(engine._rasterize(
            fused,
            ortho,
            output,
            0.08,
            baseline=None,
            source_manifest=output / "source_manifest.json",
            georef_manifest=qa_dir / "georeference.json",
            dsm_out=output / ".staging" / f"dsm_{label}.tif",
            prepared_model_txt=model_dir,
            prepared_crop_contract=crop,
        ))
        debug_dir = output / "ortho_debug"
        if debug_dir.exists():
            archived = output / f"ortho_debug_{label}"
            if archived.exists():
                shutil.rmtree(archived)
            os.replace(debug_dir, archived)
        orthos[label] = ortho
        record["timings_seconds"][f"render_{label}"] = round(time.monotonic() - phase, 3)

    phase = time.monotonic()
    audit_path = engine._run_common_domain_audit_in_env(
        orthos["even"], orthos["odd"], qa_dir / "split_displacement.json"
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    displacement = audit.get("candidate_vs_baseline_fixed_domain_displacement") or {}
    record["timings_seconds"]["correlation"] = round(time.monotonic() - phase, 3)
    record.update({
        "status": "completed",
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "audit_path": str(audit_path),
        "quantiles": displacement.get("quantiles"),
        "measured_window_count": displacement.get("measured_window_count"),
        "planned_window_count": displacement.get("planned_window_count"),
        "coverage_penalized_p90_m": displacement.get("coverage_penalized_p90_m"),
        "common_valid_fraction": audit.get("candidate_valid_fraction_within_common_expected_domain"),
    })
    _write_json(output / "displacement_v2.json", record)
    return record


# ── Variance floor ──────────────────────────────────────────────────────────

def summarize_variance_floor(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate repeat-experiment spread into the program variance floor."""

    repeats = [r for r in records if r.get("experiment_type") == "repeat" and r.get("status") == "completed"]
    metrics: dict[str, Any] = {}
    for key in _VARIANCE_METRICS:
        values = [
            float(r["qa_summary"][key])
            for r in repeats
            if isinstance(r.get("qa_summary"), Mapping)
            and isinstance(r["qa_summary"].get(key), (int, float))
            and math.isfinite(float(r["qa_summary"][key]))
        ]
        if len(values) < 2:
            metrics[key] = {"count": len(values), "status": "insufficient_repeats"}
            continue
        array = np.asarray(values, dtype=np.float64)
        metrics[key] = {
            "count": len(values),
            "minimum": float(array.min()),
            "maximum": float(array.max()),
            "mean": float(array.mean()),
            "spread": float(array.max() - array.min()),
            "sample_standard_deviation": float(array.std(ddof=1)),
        }
    per_window: dict[int, list[float]] = {}
    for r in repeats:
        for window in (r.get("qa_summary") or {}).get("windows") or []:
            magnitude = window.get("magnitude_m")
            if isinstance(window.get("index"), int) and isinstance(magnitude, (int, float)):
                per_window.setdefault(int(window["index"]), []).append(float(magnitude))
    window_spreads = [
        max(values) - min(values) for values in per_window.values() if len(values) >= 2
    ]
    return {
        "schema": VARIANCE_FLOOR_SCHEMA,
        "repeat_count": len(repeats),
        "metrics": metrics,
        "per_window_magnitude_spread_m": {
            "window_count": len(window_spreads),
            "median": float(np.median(window_spreads)) if window_spreads else None,
            "p90": float(np.percentile(window_spreads, 90)) if window_spreads else None,
            "maximum": float(max(window_spreads)) if window_spreads else None,
        },
        "interpretation": (
            "No predictor may claim a per-metric gain smaller than this floor; "
            "prediction intervals must be at least this wide."
        ),
    }


# ── CLI ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    strips = commands.add_parser("strips", help="List flight strips of a source run")
    strips.add_argument("--source-run", required=True, type=Path)

    drop = commands.add_parser("fusion-drop", help="Withhold a strip from fusion and re-measure QA")
    drop.add_argument("--source-run", required=True, type=Path)
    drop.add_argument("--output", required=True, type=Path)
    drop.add_argument("--strip", help="strip_id from the strips command")
    drop.add_argument("--images", help="comma-separated image names to exclude")
    drop.add_argument("--reference-product", type=Path)
    drop.add_argument("--fusion-input-type", choices=("geometric", "photometric"), default="geometric")
    drop.add_argument("--fusion-profile")

    repeat = commands.add_parser("repeat", help="Re-run fusion unchanged to measure variance")
    repeat.add_argument("--source-run", required=True, type=Path)
    repeat.add_argument("--output", required=True, type=Path)
    repeat.add_argument("--reference-product", type=Path)
    repeat.add_argument("--fusion-input-type", choices=("geometric", "photometric"), default="geometric")
    repeat.add_argument("--fusion-profile")

    floor = commands.add_parser("variance-floor", help="Summarize repeat experiments into the variance floor")
    floor.add_argument("--experiments-root", required=True, type=Path)
    floor.add_argument("--output", type=Path)

    split = commands.add_parser(
        "split-displacement",
        help="Metric v2: displacement between mosaics rendered from disjoint source halves",
    )
    split.add_argument("--source-run", required=True, type=Path)
    split.add_argument("--output", required=True, type=Path)
    split.add_argument("--fused-ply", type=Path, help="Surface override (e.g. a policy composite)")

    args = parser.parse_args(argv)
    if args.command == "split-displacement":
        record = run_split_displacement_measurement(args.source_run, args.output, fused_ply=args.fused_ply)
        print(json.dumps({k: v for k, v in record.items() if k != "quantiles"}, indent=2, sort_keys=True))
        return 0
    if args.command == "strips":
        print(json.dumps(photo_strips_for_run(args.source_run), indent=2))
        return 0
    if args.command == "variance-floor":
        records = []
        for path in sorted(args.experiments_root.glob("*/experiment.json")):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        summary = summarize_variance_floor(records)
        text = json.dumps(summary, indent=2, sort_keys=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    exclude: list[str] = []
    strip_id = None
    if args.command == "fusion-drop":
        if args.images:
            exclude = [name.strip() for name in args.images.split(",") if name.strip()]
        elif args.strip:
            matching = [s for s in photo_strips_for_run(args.source_run) if s["strip_id"] == args.strip]
            if not matching:
                raise SystemExit(f"Unknown strip id: {args.strip}")
            strip_id = args.strip
            exclude = list(matching[0]["image_names"])
        else:
            raise SystemExit("fusion-drop requires --strip or --images")
    record = run_fusion_experiment(
        args.source_run,
        args.output,
        experiment_type="fusion_drop" if args.command == "fusion-drop" else "repeat",
        exclude_images=exclude,
        strip_id=strip_id,
        reference_product=args.reference_product,
        fusion_input_type=args.fusion_input_type,
        fusion_profile=args.fusion_profile,
    )
    print(json.dumps({k: v for k, v in record.items() if k not in {"qa_summary", "reference_comparison"}}, indent=2, sort_keys=True))
    return 0 if record["status"] in {"completed", "completed_preflight_stop"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
