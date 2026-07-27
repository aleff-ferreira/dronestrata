# SPDX-License-Identifier: AGPL-3.0-or-later
"""Re-run dense stereo and publication from a verified DroneStrata checkpoint.

This is an evidence tool for regression isolation. It never mutates the source
run and deliberately reuses only the accepted sparse/global-frame artifacts;
PatchMatch, fusion, DSM, orthorectification, QA, and publication run again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from . import colmap_engine as engine
from .product_contract import fingerprint_dataset


ABLATION_SCHEMA = "dronestrata.dense-ablation/v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _record_terminal_failure(
    output: Path,
    source_run: Path,
    exc: BaseException,
) -> tuple[dict[str, Any], int]:
    """Atomically agree the failure record and primary ablation manifest."""
    status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
    exit_code = 130 if status == "cancelled" else 1
    finished = datetime.now(timezone.utc)
    failure = {
        "schema": ABLATION_SCHEMA,
        "status": status,
        "source_run": str(source_run.expanduser().resolve(strict=False)),
        "finished_at": finished.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    failure_path = output / "ablation_failure.json"
    _write_json(failure_path, failure)

    manifest_path = output / "ablation_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        manifest = {
            "schema": ABLATION_SCHEMA,
            "source_run": failure["source_run"],
            "timings_seconds": {},
        }
    manifest.update({
        "status": status,
        "finished_at": failure["finished_at"],
        "failure": {
            "path": failure_path.name,
            "sha256": _sha256(failure_path),
            "error_type": failure["error_type"],
            "error": failure["error"],
        },
    })
    started_at = manifest.get("started_at")
    if isinstance(started_at, str):
        try:
            started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            manifest["elapsed_seconds"] = round((finished - started).total_seconds(), 3)
        except ValueError:
            pass
    _write_json(manifest_path, manifest)
    return failure, exit_code


def _drain(operation: Iterator[dict[str, Any]]) -> Any:
    while True:
        try:
            update = next(operation)
        except StopIteration as completed:
            return completed.value
        print(json.dumps(update, sort_keys=True), flush=True)


def _persist_active_stage(
    manifest_path: Path,
    evidence: dict[str, Any],
    stage: str,
) -> None:
    evidence["active_stage"] = stage
    _write_json(manifest_path, evidence)


def _copy_checkpoint_tree(validated: Mapping[str, Path], prefix: str, output: Path) -> None:
    for target, source in sorted(validated.items()):
        if target == prefix or target.startswith(prefix + "/"):
            relative = Path(target).relative_to(prefix)
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


def _stage_images(source_run: Path, output: Path) -> Path:
    source = source_run / "images"
    if not source.is_dir():
        raise FileNotFoundError(f"Source run has no staged image directory: {source}")
    destination = output / "images"
    destination.mkdir()
    for image in sorted(source.iterdir()):
        if not image.is_file() or image.suffix.casefold() not in engine.IMAGE_EXTS:
            continue
        target = image.resolve(strict=True)
        (destination / image.name).symlink_to(target)
    return destination


def run_dense_ablation(source_run: Path, output: Path) -> dict[str, Any]:
    source_run = source_run.expanduser().resolve(strict=True)
    output = output.expanduser().resolve(strict=False)
    if output == source_run or source_run in output.parents:
        raise ValueError("Ablation output must not be inside the immutable source run")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Ablation output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    manifest_path = output / "ablation_manifest.json"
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
    evidence: dict[str, Any] = {
        "schema": ABLATION_SCHEMA,
        "status": "running",
        "started_at": started_at,
        "source_run": str(source_run),
        "source_checkpoint_id": checkpoint["checkpoint_id"],
        "source_checkpoint_manifest_sha256": _sha256(
            source_run / "checkpoints" / "post_dense" / "checkpoint.json"
        ),
        "dataset_fingerprint": source_manifest["dataset_fingerprint"],
        "changed_stages": [
            "dense_stereo_reconstruction",
            "dense_fusion",
            "dsm_rasterization",
            "orthomosaic_generation",
            "product_qa_and_validation",
        ],
        "retained_stages": [
            "image_ingestion",
            "feature_extraction_and_matching",
            "sparse_reconstruction",
            "bundle_adjustment",
            "global_3d_similarity",
        ],
        "timings_seconds": {},
    }
    _write_json(manifest_path, evidence)

    images_dir = _stage_images(source_run, output)
    final_dataset = fingerprint_dataset(images_dir, recursive=False)
    if final_dataset["digest"] != source_manifest["dataset_fingerprint"]:
        raise RuntimeError("Source image bytes no longer match the checkpoint dataset")
    shutil.copy2(source_run / "source_manifest.json", output / "source_manifest.json")
    for prefix in ("geo", "model_txt"):
        _copy_checkpoint_tree(validated, prefix, output / prefix)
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
    code_provenance = engine._capture_code_provenance()
    _write_json(qa_dir / "code_provenance.json", code_provenance)
    staging = output / ".staging"
    staging.mkdir()
    _copy_checkpoint_tree(validated, ".staging/SparseModel", staging / "SparseModel")

    crop = json.loads((qa_dir / "dense_crop.json").read_text(encoding="utf-8"))
    bounds = tuple(tuple(float(value) for value in crop["bounds_local"][axis]) for axis in ("x", "y", "z"))
    georef = json.loads((qa_dir / "georeference.json").read_text(encoding="utf-8"))
    gps = [float(value) for value in georef["projected_gps_footprint"]]
    expected_area = abs((gps[2] - gps[0]) * (gps[3] - gps[1]))
    phase_started = time.monotonic()
    dense = output / "dense"
    dense.mkdir()
    _persist_active_stage(manifest_path, evidence, "dense_stereo_and_fusion")
    fused = _drain(engine._dense(
        str(engine.COLMAP_ENV / "bin" / "colmap"),
        images_dir,
        output / "geo",
        dense,
        output,
        model_txt=output / "model_txt",
        max_image_size=engine._DENSE_TIERS["balanced"][0],
        geom_consistency=engine._DENSE_TIERS["balanced"][1],
        expected_footprint_area_m2=expected_area,
        crop_bounds_xyz=bounds,
    ))
    evidence["timings_seconds"]["dense_stereo_and_fusion"] = round(time.monotonic() - phase_started, 3)
    _write_json(manifest_path, evidence)

    phase_started = time.monotonic()
    _persist_active_stage(manifest_path, evidence, "global_dense_export_and_validation")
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
    allowed_extent = [
        bounds[0][0] + float(anchor["x"]), bounds[1][0] + float(anchor["y"]),
        bounds[0][1] + float(anchor["x"]), bounds[1][1] + float(anchor["y"]),
    ]
    minimum_points = max(
        engine._DENSE_FUSION_MIN_POINTS,
        engine._model_image_count(output / "geo") * engine._DENSE_FUSION_MIN_POINTS_PER_IMAGE,
        int(math.ceil(expected_area * engine._DENSE_FUSION_MIN_POINTS_PER_SQUARE_METRE)),
    )
    dense_validation = engine._validate_global_dense(
        str(engine.COLMAP_ENV / "bin" / "pdal"),
        global_cloud,
        epsg=int(georef["epsg"]),
        gps_footprint=gps,
        expected_accuracy_m=float(georef["expected_horizontal_accuracy_m"]),
        allowed_scene_extent=allowed_extent,
        minimum_point_count=minimum_points,
    )
    _write_json(staging / "DenseCloud.validation.json", dense_validation)
    _write_json(qa_dir / "dense_cloud.json", dense_validation)
    evidence["timings_seconds"]["global_dense_export_and_validation"] = round(time.monotonic() - phase_started, 3)
    _write_json(manifest_path, evidence)

    checkpoint_document = engine._create_post_dense_checkpoint(
        output,
        dataset_digest=str(source_manifest["dataset_fingerprint"]),
        upstream_config=checkpoint["upstream_config"],
    )
    evidence["new_checkpoint_id"] = checkpoint_document["checkpoint_id"]

    phase_started = time.monotonic()
    _persist_active_stage(manifest_path, evidence, "dsm_orthomosaic_and_qa")
    ortho = staging / "Orthomosaic.tif"
    dsm = staging / "dsm.tif"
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
    evidence["timings_seconds"]["dsm_orthomosaic_and_qa"] = round(time.monotonic() - phase_started, 3)
    _write_json(manifest_path, evidence)

    georef = engine._validate_global_raster_footprint(
        qa_dir / "georeference.json", output / "ortho_debug" / "stats.json"
    )
    registration = json.loads((qa_dir / "registration.json").read_text(encoding="utf-8"))
    registration["georeference"] = georef
    _write_json(qa_dir / "registration.json", registration)
    shutil.copy2(qa_dir / "georeference.json", staging / "SparseModel" / "georeference.json")
    extras = {
        "SparseModel": staging / "SparseModel",
        "DenseCloud.laz": global_cloud,
        "DenseCloud.validation.json": staging / "DenseCloud.validation.json",
    }
    engine._stage_publication_debug_artifacts(output, staging, extras)
    phase_started = time.monotonic()
    _persist_active_stage(manifest_path, evidence, "atomic_validation_and_publication")
    product, published_ortho, published_dsm = engine._validate_and_publish(
        ortho,
        dsm,
        output,
        engine="colmap",
        dataset=source_manifest["dataset"],
        require_utm=True,
        qa_overrides=None,
        qa={"registration": registration},
        baseline=None,
        extra_artifacts=extras,
    )
    evidence["timings_seconds"]["atomic_validation_and_publication"] = round(time.monotonic() - phase_started, 3)
    evidence.update({
        "status": str(product["state"]),
        "product_contract": str(qa_dir / "product_contract.json"),
        "orthomosaic": str(published_ortho) if published_ortho else None,
        "dsm": str(published_dsm) if published_dsm else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    })
    evidence.pop("active_stage", None)
    _write_json(manifest_path, evidence)
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    try:
        result = run_dense_ablation(arguments.source_run, arguments.output)
    except BaseException as exc:
        output = arguments.output.expanduser().resolve(strict=False)
        try:
            failure, exit_code = _record_terminal_failure(output, arguments.source_run, exc)
        except OSError:
            failure = {
                "schema": ABLATION_SCHEMA,
                "status": "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                "source_run": str(arguments.source_run.expanduser().resolve(strict=False)),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        print(json.dumps(failure, sort_keys=True), file=sys.stderr, flush=True)
        return exit_code
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
