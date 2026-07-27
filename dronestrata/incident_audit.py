# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproducible, read-only audit of an orthomosaic run bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from importlib import metadata as importlib_metadata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .raster_integrity import (
    METRIC_DEFINITION_VERSION,
    fragmentation_analysis_masks,
    fragmentation_metrics,
)


AUDIT_SCHEMA = "dronestrata.orthomosaic-incident-audit/v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _command_version(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (result.stdout or result.stderr).strip()
    return text.splitlines()[0] if text else None


def _raster_extent(transform: tuple[float, ...], width: int, height: int) -> list[float]:
    corners = []
    for col, row in ((0, 0), (width, 0), (0, height), (width, height)):
        corners.append((
            transform[0] + col * transform[1] + row * transform[2],
            transform[3] + col * transform[4] + row * transform[5],
        ))
    return [
        min(point[0] for point in corners),
        min(point[1] for point in corners),
        max(point[0] for point in corners),
        max(point[1] for point in corners),
    ]


def _bbox(polygons: Iterable[list[list[float]]]) -> list[float]:
    points = [point for polygon in polygons for point in polygon]
    return [
        min(point[0] for point in points),
        min(point[1] for point in points),
        max(point[0] for point in points),
        max(point[1] for point in points),
    ]


def _bbox_overlaps(left: list[float], right: list[float]) -> bool:
    return min(left[2], right[2]) > max(left[0], right[0]) and min(left[3], right[3]) > max(left[1], right[1])


def _load_footprints(path: Path) -> list[list[list[float]]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    polygons: list[list[list[float]]] = []
    for feature in document.get("features") or []:
        geometry = feature.get("geometry") if isinstance(feature, dict) else None
        coordinates = geometry.get("coordinates") if isinstance(geometry, dict) else None
        if geometry and geometry.get("type") == "Polygon" and coordinates and coordinates[0]:
            polygon = [[float(point[0]), float(point[1])] for point in coordinates[0]]
            if len(polygon) >= 4:
                polygons.append(polygon)
    if not polygons:
        raise ValueError(f"No usable source footprints in {path}")
    return polygons


def _footprint_mask(dataset: Any, footprint_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    from osgeo import gdal

    from .orthorectify import rasterize_quad

    width, height = dataset.RasterXSize, dataset.RasterYSize
    transform = tuple(float(value) for value in dataset.GetGeoTransform())
    raster_bounds = _raster_extent(transform, width, height)
    polygons = _load_footprints(footprint_path)
    footprint_bounds = _bbox(polygons)
    translation = [0.0, 0.0]
    translation_reason = None
    if not _bbox_overlaps(raster_bounds, footprint_bounds):
        translation = [
            (raster_bounds[0] + raster_bounds[2] - footprint_bounds[0] - footprint_bounds[2]) * 0.5,
            (raster_bounds[1] + raster_bounds[3] - footprint_bounds[1] - footprint_bounds[3]) * 0.5,
        ]
        shifted_bounds = [
            footprint_bounds[0] + translation[0], footprint_bounds[1] + translation[1],
            footprint_bounds[2] + translation[0], footprint_bounds[3] + translation[1],
        ]
        if not _bbox_overlaps(raster_bounds, shifted_bounds):
            raise ValueError("Source footprints and raster have incompatible spatial extents")
        translation_reason = "legacy footprints were recorded in the centered working frame while the raster was stamped in UTM"

    inverse = gdal.InvGeoTransform(transform)
    if inverse is None:
        raise ValueError("Raster geotransform is not invertible")
    mask = np.zeros((height, width), dtype=bool)
    for points in polygons:
        quad = np.asarray([
            [
                gdal.ApplyGeoTransform(inverse, x + translation[0], y + translation[1])[0] - 0.5,
                gdal.ApplyGeoTransform(inverse, x + translation[0], y + translation[1])[1] - 0.5,
            ]
            for x, y in points[:4]
        ], dtype=np.float64)
        rasterize_quad(mask, quad)
    return mask, {
        "source": str(footprint_path),
        "polygon_count": len(polygons),
        "raster_bounds": raster_bounds,
        "recorded_footprint_bounds": footprint_bounds,
        "evaluation_translation": translation,
        "translation_reason": translation_reason,
        "rasterization": "orthorectify.rasterize_quad pixel-center semantics",
    }


def _valid_mask(dataset: Any, *, alpha: bool) -> np.ndarray:
    band = dataset.GetRasterBand(4 if alpha else 1)
    values = band.ReadAsArray()
    if alpha:
        return values > 0
    nodata = band.GetNoDataValue()
    valid = np.isfinite(values)
    if nodata is not None:
        valid &= values != nodata
    mask = band.GetMaskBand().ReadAsArray()
    if mask is not None:
        valid &= mask > 0
    return valid


def _write_geotiff(path: Path, values: np.ndarray, dataset: Any, *, factor: int = 1, description: str) -> None:
    from osgeo import gdal

    driver = gdal.GetDriverByName("GTiff")
    output = driver.Create(
        str(path), values.shape[1], values.shape[0], 1, gdal.GDT_Byte,
        options=["TILED=YES", "COMPRESS=DEFLATE"],
    )
    transform = list(dataset.GetGeoTransform())
    transform[1] *= factor
    transform[2] *= factor
    transform[4] *= factor
    transform[5] *= factor
    output.SetGeoTransform(transform)
    output.SetProjection(dataset.GetProjection())
    band = output.GetRasterBand(1)
    band.WriteArray(values.astype(np.uint8))
    band.SetNoDataValue(0)
    band.SetDescription(description)
    output.FlushCache()
    output = None


def _write_png(path: Path, image: np.ndarray) -> None:
    from osgeo import gdal

    if image.ndim == 2:
        image = image[:, :, None]
    memory = gdal.GetDriverByName("MEM").Create("", image.shape[1], image.shape[0], image.shape[2], gdal.GDT_Byte)
    interpretations = (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand, gdal.GCI_AlphaBand)
    for index in range(image.shape[2]):
        band = memory.GetRasterBand(index + 1)
        band.WriteArray(image[:, :, index])
        if image.shape[2] in {3, 4}:
            band.SetColorInterpretation(interpretations[index])
    gdal.GetDriverByName("PNG").CreateCopy(str(path), memory)


def _preview(dataset: Any, valid: np.ndarray, output: Path, *, maximum_dimension: int = 1600) -> dict[str, Any]:
    from osgeo import gdal

    factor = max(1, int(math.ceil(max(dataset.RasterXSize, dataset.RasterYSize) / maximum_dimension)))
    width = int(math.ceil(dataset.RasterXSize / factor))
    height = int(math.ceil(dataset.RasterYSize / factor))
    channels = [
        dataset.GetRasterBand(index).ReadAsArray(buf_xsize=width, buf_ysize=height, resample_alg=gdal.GRIORA_NearestNeighbour)
        for index in range(1, 4)
    ]
    rgb = np.stack(channels, axis=2).astype(np.uint8)
    alpha = dataset.GetRasterBand(4).ReadAsArray(
        buf_xsize=width, buf_ysize=height, resample_alg=gdal.GRIORA_NearestNeighbour
    ).astype(np.uint8)
    rgba = np.dstack((rgb, alpha))
    rgba[alpha == 0, :3] = 0
    _write_png(output / "canonical_rgba.png", rgba)
    checker_rows, checker_cols = np.indices(alpha.shape)
    checker = ((checker_rows // 16 + checker_cols // 16) % 2) != 0
    backgrounds = {
        "checkerboard": np.repeat(np.where(checker[:, :, None], 210, 142).astype(np.uint8), 3, axis=2),
        "black": np.zeros_like(rgb),
        "white": np.full_like(rgb, 255),
    }
    for name, background in backgrounds.items():
        composite = background.copy()
        composite[alpha > 0] = rgb[alpha > 0]
        _write_png(output / f"canonical_on_{name}.png", composite)
    return {"downsample_factor": factor, "dimensions_px": [width, height], "alpha_values": sorted(int(v) for v in np.unique(alpha))}


def _artifact_report(paths: Iterable[Path], root: Path) -> dict[str, Any]:
    artifacts: dict[str, Any] = {}
    for path in paths:
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = str(path)
        artifacts[relative] = {"path": str(path), "byte_size": path.stat().st_size, "sha256": _sha256(path)}
    return artifacts


def _tree_artifact_report(root: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    total_bytes = 0
    tree_digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        digest = _sha256(path)
        entry = {"path": relative, "byte_size": size, "sha256": digest}
        files.append(entry)
        total_bytes += size
        tree_digest.update(
            json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        )
    return {
        "mode": "complete_regular_file_tree",
        "root": str(root),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "tree_sha256": tree_digest.hexdigest(),
        "files": files,
    }


def _git_state(repository: Path) -> dict[str, Any]:
    def command(*arguments: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            check=False,
            timeout=30,
        )

    revision = command("rev-parse", "HEAD")
    branch = command("branch", "--show-current")
    status = command("status", "--porcelain=v1", "-z", "--untracked-files=all")
    diff = command("diff", "--binary", "HEAD", "--")
    return {
        "revision": revision.stdout.decode("ascii", errors="replace").strip() or None,
        "branch": branch.stdout.decode("utf-8", errors="replace").strip() or None,
        "dirty": bool(status.stdout),
        "changed_entry_count": len([entry for entry in status.stdout.split(b"\0") if entry]),
        "status_sha256": hashlib.sha256(status.stdout).hexdigest(),
        "tracked_diff_sha256": hashlib.sha256(diff.stdout).hexdigest(),
    }


def _source_image_identity(run_dir: Path) -> dict[str, Any]:
    source_manifest = run_dir / "source_manifest.json"
    if source_manifest.is_file():
        document = json.loads(source_manifest.read_text(encoding="utf-8"))
        dataset = document.get("dataset") if isinstance(document, dict) else None
        files = dataset.get("files") if isinstance(dataset, dict) else None
        return {
            "status": "original_source_bytes_content_addressed",
            "manifest": str(source_manifest),
            "manifest_sha256": _sha256(source_manifest),
            "dataset_fingerprint": document.get("dataset_fingerprint"),
            "file_count": dataset.get("file_count") if isinstance(dataset, dict) else None,
            "total_bytes": dataset.get("total_bytes") if isinstance(dataset, dict) else None,
            "first_name": files[0].get("path") if isinstance(files, list) and files else None,
            "last_name": files[-1].get("path") if isinstance(files, list) and files else None,
        }
    retained = run_dir / "dense" / "images"
    images = sorted(path for path in retained.iterdir() if path.is_file()) if retained.is_dir() else []
    digest = hashlib.sha256()
    total_bytes = 0
    for path in images:
        item = {"name": path.name, "byte_size": path.stat().st_size, "sha256": _sha256(path)}
        total_bytes += item["byte_size"]
        digest.update(json.dumps(item, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
    return {
        "status": "original_source_bytes_unavailable_retained_dense_derivatives_content_addressed",
        "limitation": (
            "This legacy run predates source_manifest.json. Names and retained undistorted dense-stage "
            "image bytes are locked, but the original full-resolution source-byte identity cannot be reconstructed."
        ),
        "file_count": len(images),
        "total_bytes": total_bytes,
        "retained_derivative_set_sha256": digest.hexdigest() if images else None,
        "first_name": images[0].name if images else None,
        "last_name": images[-1].name if images else None,
    }


def _declared_product_path(run_dir: Path, role: str) -> Path | None:
    contract_path = run_dir / "QA" / "product_contract.json"
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    artifact = ((contract.get("artifacts") or {}).get(role) or {}) if isinstance(contract, dict) else {}
    path_value = artifact.get("path") if isinstance(artifact, dict) else None
    if not path_value:
        return None
    path = Path(str(path_value)).expanduser().resolve(strict=False)
    return path if path.is_file() else None


def _dependency_inventory(repository: Path) -> dict[str, Any]:
    conda_meta = repository / ".dronestrata_tools" / "env_colmap" / "conda-meta"
    packages: list[dict[str, Any]] = []
    if conda_meta.is_dir():
        for path in sorted(conda_meta.glob("*.json")):
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            packages.append({key: document.get(key) for key in ("name", "version", "build", "channel")})
    application_packages = {}
    for name in ("numpy", "pillow", "pyproj", "rasterio", "scipy", "flask"):
        try:
            application_packages[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            application_packages[name] = None
    return {"application_packages": application_packages, "colmap_environment_packages": packages}


def audit_run(run_dir: Path, output_dir: Path, *, label: str, full_tree_manifest: bool = False) -> Path:
    from osgeo import gdal

    run_dir = run_dir.expanduser().resolve(strict=True)
    output_dir = output_dir.expanduser().resolve(strict=False)
    output_dir.mkdir(parents=True, exist_ok=False)
    ortho_candidates = [
        run_dir / "products" / "Orthomosaic.tif",
        run_dir / "Orthomosaic.tif",
        _declared_product_path(run_dir, "ortho"),
    ]
    dsm_candidates = [
        run_dir / "products" / "DSM.tif",
        run_dir / "dsm.tif",
        _declared_product_path(run_dir, "dsm"),
    ]
    ortho_path = next((path for path in ortho_candidates if path is not None and path.is_file()), None)
    dsm_path = next((path for path in dsm_candidates if path is not None and path.is_file()), None)
    footprint_path = run_dir / "ortho_debug" / "footprints.geojson"
    if ortho_path is None or dsm_path is None or not footprint_path.is_file():
        raise FileNotFoundError("Run does not contain a canonical orthomosaic, DSM, and source footprints")
    ortho = gdal.Open(str(ortho_path), gdal.GA_ReadOnly)
    if ortho is None or ortho.RasterCount != 4:
        raise ValueError("Canonical orthomosaic is not a readable four-band raster")
    transform = tuple(float(value) for value in ortho.GetGeoTransform())
    pixel_size = math.hypot(transform[1], transform[4])
    valid = _valid_mask(ortho, alpha=True)
    expected, footprint_evidence = _footprint_mask(ortho, footprint_path)
    integrity = fragmentation_metrics(valid, expected, pixel_size_m=pixel_size)
    masks = fragmentation_analysis_masks(valid, expected, pixel_size_m=pixel_size)
    _write_geotiff(output_dir / "alpha_validity.tif", valid, ortho, description="Canonical orthomosaic alpha validity")
    _write_geotiff(output_dir / "expected_footprint.tif", expected, ortho, description="Projected source-footprint evaluation domain")
    _write_geotiff(
        output_dir / "internal_nodata.tif",
        np.asarray(masks["internal_nodata"]),
        ortho,
        factor=int(masks["analysis_downsample_factor"]),
        description="Edge-aware internal orthomosaic NoData",
    )
    preview = _preview(ortho, valid, output_dir)

    alpha_values, alpha_counts = np.unique(ortho.GetRasterBand(4).ReadAsArray(), return_counts=True)
    rgb_outside_alpha = 0
    band_reports = []
    for index in range(1, 5):
        band = ortho.GetRasterBand(index)
        band_reports.append({
            "band": index,
            "data_type": gdal.GetDataTypeName(band.DataType),
            "color_interpretation": gdal.GetColorInterpretationName(band.GetColorInterpretation()),
            "nodata": band.GetNoDataValue(),
            "mask_flags": band.GetMaskFlags(),
        })
        if index <= 3:
            rgb_outside_alpha += int(np.count_nonzero(band.ReadAsArray()[~valid]))

    dsm = gdal.Open(str(dsm_path), gdal.GA_ReadOnly)
    dsm_raw_path = run_dir / "dsm_raw.tif"
    dsm_raw = gdal.Open(str(dsm_raw_path), gdal.GA_ReadOnly) if dsm_raw_path.is_file() else None
    dsm_support: dict[str, Any] = {}
    if dsm is not None:
        bounded = _valid_mask(dsm, alpha=False)
        dsm_expected, dsm_footprint = _footprint_mask(dsm, footprint_path)
        dsm_transform = tuple(float(value) for value in dsm.GetGeoTransform())
        dsm_pixel_size = math.hypot(dsm_transform[1], dsm_transform[4])
        dsm_support["bounded"] = {
            "fraction_within_expected_footprint": float((bounded & dsm_expected).sum() / max(1, dsm_expected.sum())),
            "valid_pixel_count": int(bounded.sum()),
            "footprint_evidence": dsm_footprint,
            "surface_integrity": fragmentation_metrics(
                bounded,
                dsm_expected,
                pixel_size_m=dsm_pixel_size,
            ),
        }
        _write_geotiff(output_dir / "dsm_bounded_support.tif", bounded, dsm, description="Bounded/interpolated DSM support")
        if dsm_raw is not None:
            raw = _valid_mask(dsm_raw, alpha=False)
            raw_expected, raw_footprint = _footprint_mask(dsm_raw, footprint_path)
            raw_transform = tuple(float(value) for value in dsm_raw.GetGeoTransform())
            raw_pixel_size = math.hypot(raw_transform[1], raw_transform[4])
            dsm_support["raw"] = {
                "fraction_within_expected_footprint": float((raw & raw_expected).sum() / max(1, raw_expected.sum())),
                "valid_pixel_count": int(raw.sum()),
                "footprint_evidence": raw_footprint,
                "surface_integrity": fragmentation_metrics(
                    raw,
                    raw_expected,
                    pixel_size_m=raw_pixel_size,
                ),
            }
            _write_geotiff(output_dir / "dsm_raw_support.tif", raw, dsm_raw, description="Direct dense-surface DSM support")

    winner_path = run_dir / "ortho_debug" / "winner_id.tif"
    winner_report: dict[str, Any] | None = None
    if winner_path.is_file():
        winner_ds = gdal.Open(str(winner_path), gdal.GA_ReadOnly)
        winner_band = winner_ds.GetRasterBand(1)
        winner = winner_band.ReadAsArray()
        winner_nodata = winner_band.GetNoDataValue()
        winner_valid = winner != winner_nodata if winner_nodata is not None else winner >= 0
        if winner_valid.shape == expected.shape:
            winner_report = {
                "fraction_within_expected_footprint": float((winner_valid & expected).sum() / max(1, expected.sum())),
                "missing_where_alpha_valid": int((valid & ~winner_valid).sum()),
            }

    key_paths = [
        ortho_path, dsm_path, dsm_raw_path, footprint_path, winner_path,
        run_dir / "ortho_debug" / "stats.json",
        run_dir / "ortho_debug" / "ortho_preview.png",
        run_dir / "ortho_debug" / "seamlines.png",
        run_dir / "ortho_debug" / "overlap_misregistration.png",
        run_dir / "ortho_debug" / "confidence.tif",
        run_dir / "QA" / "product_contract.json",
        run_dir / "QA" / "code_provenance.json",
        run_dir / "QA" / "dense_fusion.json",
        run_dir / "QA" / "registration.json",
        run_dir / "QA" / "georeference.json",
        run_dir / "QA" / "dense_crop.json",
        run_dir / "source_manifest.json",
    ]
    repository = Path(__file__).resolve().parent.parent
    generation_provenance_path = run_dir / "QA" / "code_provenance.json"
    generation_provenance = None
    if generation_provenance_path.is_file():
        generation_provenance = json.loads(generation_provenance_path.read_text(encoding="utf-8"))
    configuration_paths = [
        run_dir / "clean.json",
        run_dir / "global_dense.json",
        run_dir / "dronestrata_map_run.json",
        run_dir / "dense" / "stereo" / "patch-match.cfg",
        run_dir / "dense" / "stereo" / "fusion.cfg",
        run_dir / "dense" / "run-colmap-geometric.sh",
        run_dir / "dense" / "run-colmap-photometric.sh",
        run_dir / "ortho_debug" / "stats.json",
        run_dir / "QA" / "product_contract.json",
    ]
    manifest = {
        "schema": AUDIT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "label": label,
        "source_run": str(run_dir),
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "orthomosaic": {
            "path": str(ortho_path),
            "width": ortho.RasterXSize,
            "height": ortho.RasterYSize,
            "band_count": ortho.RasterCount,
            "projection_wkt": ortho.GetProjection(),
            "geo_transform": list(transform),
            "pixel_size_m": pixel_size,
            "extent": _raster_extent(transform, ortho.RasterXSize, ortho.RasterYSize),
            "bands": band_reports,
            "alpha_distribution": {str(int(value)): int(count) for value, count in zip(alpha_values, alpha_counts)},
            "rgb_nonzero_samples_outside_alpha": rgb_outside_alpha,
            "alpha_semantics": "straight binary alpha" if set(int(v) for v in alpha_values).issubset({0, 255}) else "non-binary alpha",
        },
        "expected_footprint": footprint_evidence,
        "raster_integrity": integrity,
        "dsm_support": dsm_support,
        "winner_availability": winner_report,
        "preview": preview,
        "artifacts": _artifact_report(key_paths, run_dir),
        "configuration": _artifact_report(configuration_paths, run_dir),
        "image_set_identity": _source_image_identity(run_dir),
        "preservation": _tree_artifact_report(run_dir) if full_tree_manifest else {
            "mode": "key_artifacts_only",
            "full_tree_manifest_requested": False,
        },
        "reproducibility": {
            "python": sys.version.splitlines()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "gdal": gdal.VersionInfo("--version"),
            "colmap": _command_version([str(Path(__file__).resolve().parent.parent / ".dronestrata_tools" / "env_colmap" / "bin" / "colmap"), "--help"]),
            "pdal": _command_version([str(Path(__file__).resolve().parent.parent / ".dronestrata_tools" / "env_colmap" / "bin" / "pdal"), "--version"]),
            "random_seeds": {"georeference_ransac": 0, "legacy_displacement_sampling": 7, "current_fixed_grid": "deterministic_no_rng"},
            "audit_code": _git_state(repository),
            "generation_code": generation_provenance or {
                "status": "unavailable",
                "reason": "This legacy run predates generation-time code provenance capture.",
            },
            "dependencies": _dependency_inventory(repository),
        },
    }
    manifest_path = output_dir / "audit_manifest.json"
    _atomic_json(manifest_path, manifest)
    manifest_path.chmod(0o444)
    return manifest_path


def supersede_fragmented_contract(run_dir: Path, audit_manifest_path: Path, archive_path: Path) -> Path:
    """Withdraw a falsely accepted product using content-bound audit evidence."""

    from .product_contract import validate_product_contract, verify_product_artifacts, write_product_contract

    run_dir = run_dir.expanduser().resolve(strict=True)
    audit_manifest_path = audit_manifest_path.expanduser().resolve(strict=True)
    contract_path = run_dir / "QA" / "product_contract.json"
    contract_bytes = contract_path.read_bytes()
    contract = json.loads(contract_bytes)
    audit = json.loads(audit_manifest_path.read_text(encoding="utf-8"))
    if audit.get("schema") != AUDIT_SCHEMA or audit.get("raster_integrity", {}).get("status") != "fragmented":
        raise ValueError("Only a content-bound fragmented-product audit can supersede acceptance")
    if contract.get("state") != "accepted":
        raise ValueError("Product contract is not currently accepted")
    identity_issues = verify_product_artifacts(contract)
    if identity_issues:
        raise ValueError("Accepted product bytes changed before supersession")
    ortho = (contract.get("artifacts") or {}).get("ortho") or {}
    audited_artifact = next(
        (
            item
            for name, item in (audit.get("artifacts") or {}).items()
            if name.endswith("Orthomosaic.tif")
        ),
        None,
    )
    if not audited_artifact or audited_artifact.get("sha256") != ortho.get("content_sha256"):
        raise ValueError("Audit does not refer to the accepted orthomosaic bytes")
    archive_path = archive_path.expanduser().resolve(strict=False)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with archive_path.open("xb") as handle:
        handle.write(contract_bytes)
        handle.flush()
        os.fsync(handle.fileno())
    archive_path.chmod(0o444)

    products = run_dir / "products"
    if not products.is_dir():
        raise FileNotFoundError("Accepted product directory is missing")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    quarantine = run_dir / "quarantine" / f"fragmentation-audit-{timestamp}"
    quarantine.parent.mkdir(parents=True, exist_ok=True)
    if quarantine.exists():
        raise FileExistsError(quarantine)
    contract["artifacts"]["ortho"]["path"] = str(quarantine / "Orthomosaic.tif")
    contract["artifacts"]["dsm"]["path"] = str(quarantine / "DSM.tif")
    bundle = contract.get("bundle")
    if isinstance(bundle, dict):
        for item in (bundle.get("artifacts") or {}).values():
            if not isinstance(item, dict):
                continue
            relative = Path(str(item.get("relative_path") or ""))
            if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                raise ValueError("Accepted bundle contains an unsafe relative path")
            item["path"] = str(quarantine / relative)
    integrity = dict(audit["raster_integrity"])
    qa = contract.setdefault("qa", {})
    metrics = qa.setdefault("metrics", {})
    metrics.update({
        "metric_definition_version": audit.get("metric_definition_version"),
        "raster_integrity": integrity,
        "internal_nodata_fraction": integrity.get("internal_nodata_fraction"),
        "low_valid_density_fraction": integrity.get("low_density_fraction"),
        "largest_internal_hole_area_m2": integrity.get("largest_internal_hole_area_m2"),
    })
    evidence = qa.setdefault("evidence", {})
    evidence.update({
        "internal_nodata_fraction": {
            "status": "measured",
            "method": "edge-eroded projected source-footprint union",
            "metric_definition_version": audit.get("metric_definition_version"),
        },
        "low_valid_density_fraction": {
            "status": "measured",
            "method": "fixed local-density grid inside the expected source footprint",
            "metric_definition_version": audit.get("metric_definition_version"),
        },
        "largest_internal_hole_area_m2": {
            "status": "measured",
            "method": "four-connected fully missing cells inside the expected footprint",
            "metric_definition_version": audit.get("metric_definition_version"),
        },
    })
    failures = [item for item in qa.get("failures") or [] if item.get("code") != "fragmented_product"]
    failures.append({
        "code": "fragmented_product",
        "message": (
            "Orthomosaic contains unexplained internal NoData: "
            f"{float(integrity['internal_nodata_fraction']):.1%} of the interior domain; "
            f"largest hole {float(integrity['largest_internal_hole_area_m2']):,.1f} m2"
        ),
        "severity": "error",
        "overrideable": True,
        "overridden": False,
        "context": {
            "audit_manifest": str(audit_manifest_path),
            "audit_manifest_sha256": _sha256(audit_manifest_path),
            "raster_integrity": integrity,
        },
    })
    qa["failures"] = failures
    qa["status"] = "failed"
    qa.setdefault("policy", {})["id"] = "dronestrata-default-aerial/v2"
    qa["policy"]["metric_definition_version"] = audit.get("metric_definition_version")
    contract["state"] = "rejected"
    contract["valid"] = True
    contract["publishable"] = False
    contract["supersession"] = {
        "schema": "dronestrata.product-supersession/v1",
        "reason": "fragmented_product_detected_by_new_mandatory_integrity_contract",
        "superseded_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "previous_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        "previous_contract_archive": str(archive_path),
        "audit_manifest": str(audit_manifest_path),
        "audit_manifest_sha256": _sha256(audit_manifest_path),
    }
    issues = validate_product_contract(contract)
    if issues:
        raise ValueError("Superseding contract is invalid: " + "; ".join(item["message"] for item in issues))
    try:
        os.replace(products, quarantine)
        _atomic_json(quarantine / "quarantine.json", {
            "schema": "dronestrata.quarantine/v1",
            "reason": "fragmented-product-supersession",
            "audit_manifest": str(audit_manifest_path),
            "orthomosaic_sha256": ortho.get("content_sha256"),
        })
        write_product_contract(contract, contract_path)
    except BaseException:
        if quarantine.is_dir() and not products.exists():
            os.replace(quarantine, products)
        raise
    return contract_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--supersede-fragmented-contract", action="store_true")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--full-tree-manifest", action="store_true")
    arguments = parser.parse_args()
    manifest = audit_run(
        arguments.run,
        arguments.output,
        label=arguments.label,
        full_tree_manifest=arguments.full_tree_manifest,
    )
    if arguments.supersede_fragmented_contract:
        if arguments.archive is None:
            parser.error("--archive is required when superseding a fragmented product")
        print(supersede_fragmented_contract(arguments.run, manifest, arguments.archive))
    else:
        print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
