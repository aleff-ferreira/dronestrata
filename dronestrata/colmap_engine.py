# SPDX-License-Identifier: AGPL-3.0-or-later
"""GPU-accelerated map-build engine using COLMAP (+ PDAL/GDAL).

The bundled MicMac engine is CPU-only (its binary is not CUDA-compiled) and its
orientation is weak on repetitive-vegetation surveys. When a CUDA GPU and a
CUDA-enabled COLMAP are present, this engine reconstructs the survey on the GPU —
feature extraction, matching and dense stereo all run on the GPU — and produces a
georeferenced orthophoto from the colored dense point cloud.

Pipeline: feature_extractor(GPU) -> exhaustive/spatial_matcher(GPU) -> mapper ->
robust camera/GPS Sim(3) into centered UTM -> image_undistorter ->
patch_match_stereo(GPU) -> stereo_fusion -> true orthorectification -> globally
referenced Orthomosaic.tif, DSM.tif, sparse model, and dense LAZ.

COLMAP lives in the local .dronestrata_tools/env_colmap conda env and is invoked
through `micromamba run` so its libraries resolve; nothing here needs root.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import math
import os
import queue
import re
import shlex
import shutil
import signal
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
from PIL import Image

from .geo_output import gdal_edit_command
from .paths import DISTRIBUTION_ROOT, MANAGED_TOOLS_ROOT, OP_LOG_DIR
from .product_contract import ProductValidationCancelled
from .process_guard import (
    MEMORY_GUARD_DIAGNOSTIC_PREFIX,
    MEMORY_GUARD_EXIT_CODE,
    guarded_popen,
    guarded_run,
    terminate_guarded_process,
)

TOOLS_ROOT = MANAGED_TOOLS_ROOT
COLMAP_ENV = TOOLS_ROOT / "env_colmap"
MICROMAMBA = TOOLS_ROOT / "micromamba"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
RESTART_SUPPORT = {
    "supported": False,
    "mode": "retry_new_run",
    "reason": "No verified post-dense checkpoint is available; a rebuild starts from the source photos and preserves prior evidence.",
}
POST_DENSE_CHECKPOINT_SCHEMA = "dronestrata.colmap-post-dense-checkpoint/v1"
POST_DENSE_CHECKPOINT_COMPATIBILITY = "colmap-centered-utm-wta-consensus/v1"
POST_DENSE_CHECKPOINT_RELATIVE_PATH = Path("checkpoints") / "post_dense" / "checkpoint.json"
CODE_PROVENANCE_SCHEMA = "dronestrata.code-provenance/v1"
CODE_PROVENANCE_RELATIVE_PATH = Path("QA") / "code_provenance.json"
_CODE_PROVENANCE_MODULES = (
    "dronestrata/acquisition.py",
    "dronestrata/colmap_engine.py",
    "dronestrata/orthorectify.py",
    "dronestrata/raster_integrity.py",
    "dronestrata/displacement_integrity.py",
    "dronestrata/georeference.py",
    "dronestrata/product_contract.py",
    "dronestrata/photo_preflight.py",
    "dronestrata/photo_map_engine.py",
    "dronestrata/project_store.py",
    "dronestrata/app_server.py",
    "dronestrata/process_guard.py",
)
_POST_DENSE_RECOVERY_MODULES = (
    "dronestrata/colmap_engine.py",
    "dronestrata/orthorectify.py",
    "dronestrata/raster_integrity.py",
    "dronestrata/displacement_integrity.py",
    "dronestrata/product_contract.py",
    "dronestrata/fusion_policy.py",
)
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_EVENTS: dict[str, threading.Event] = {}
_MIB = 1024 * 1024
_GIB = 1024 * _MIB
_PROCESS_LOG_MAX_BYTES = 16 * _MIB
_ALIKED_MAX_IMAGE_SIZE = 1600
_ALIKED_MAX_FEATURES = 2048
_COLMAP_MAX_IMAGE_ID = 2147483647
_COLMAP_RANDOM_SEED = 0
_GPS_SEED_MAX_NADIR_DEVIATION_DEG = 15.0
_GPS_SEED_MAX_ROLL_DEG = 15.0
_GPS_SEED_MAX_ANGULAR_ERROR_DEG = 10.0
_SPARSE_GEOMETRY_MIN_MEAN_TRACK_LENGTH = 2.5
_SPARSE_GEOMETRY_MIN_OBSERVATIONS_PER_IMAGE = 400.0
_SPARSE_GEOMETRY_MAX_MEAN_REPROJECTION_ERROR_PX = 2.5
# Two-term radial model. SIMPLE_RADIAL's single k cannot represent raw
# (non-dewarped) wide-angle optics; on the Fazenda Boa Fé RTK benchmark that
# insufficiency made self-calibration collapse the focal 3.5x and bend the
# block into a 21 m dome that GPS Sim(3) alignment cannot remove. RADIAL
# passed the same georeference gate on identical matches. Must stay within
# orthorectify.SUPPORTED_CAMERA_MODELS (tests/test_camera_model_contract.py).
_EXTRACTION_CAMERA_MODEL = "RADIAL"
# Pose-prior policy floors and the accuracy class that switches the prior
# residual to a quadratic (non-robust) loss. A robust loss saturates ~7.82
# sigma and lets bundle adjustment ignore verified survey-grade positions;
# quadratic priors at these floors held the RTK benchmark flat (0.10 m dome).
_PRIOR_SIGMA_FLOOR_XY_M = 0.03
_PRIOR_SIGMA_FLOOR_Z_M = 0.05
_PRIOR_SURVEY_GRADE_MAX_H_ACCURACY_M = 0.5
# Hierarchical acquisition orchestration record (QA/acquisition_orchestration.json).
# The record vouches for exactly one model: the all-level authoritative bundle.
# Any later recovery or refinement that displaces that model rewrites the record
# to the superseded status, and product publication refuses to attach
# acquisition evidence to a model the record does not vouch for.
ACQUISITION_ORCHESTRATION_SCHEMA = "dronestrata.acquisition-orchestration/v1"
ACQUISITION_ORCHESTRATION_COMPLETE = "authoritative_bundle_complete"
ACQUISITION_ORCHESTRATION_SUPERSEDED = "superseded_by_recovery"
# Wall-clock ceiling handed to the pose-prior all-level bundle; COLMAP stops
# silently when it is reached, so the record carries elapsed/cap/truncation.
_HIERARCHY_BUNDLE_MAX_RUNTIME_SECONDS = 1800


def _dsm_cell_size_m(ortho_resolution_m: float) -> float:
    """GSD-scaled DSM grid instead of one fixed 0.5 m cell.

    A 0.1 m orthomosaic sampled through a 0.5 m surface leaves the geometric
    chain 5x coarser than the radiometric one; truth validation against
    survey LiDAR showed the surface, not the poses, carrying the local error.
    Four ortho cells per DSM cell keeps a usable fused-point count per cell,
    the 0.2 m floor keeps cells meaningful at very fine GSDs, and the 0.5 m
    cap preserves the legacy grid for coarse products.
    """

    return min(0.5, max(0.2, 4.0 * float(ortho_resolution_m)))


def _publication_footprint_policy(ortho_resolution_m: float) -> str:
    """Use observed support for native detail without changing coarse products."""

    resolution = float(ortho_resolution_m)
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Orthomosaic resolution must be positive and finite")
    return "observed" if resolution < 0.05 else "overlap2"


def _dsm_neighborhood_window_size(ortho_resolution_m: float) -> int:
    """Do not disguise native direct-support gaps as PDAL raster support."""

    resolution = float(ortho_resolution_m)
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Orthomosaic resolution must be positive and finite")
    return 0 if resolution < 0.05 else 2


_ALIKED_MODEL_ROOT = TOOLS_ROOT / "models" / "colmap-3.13.0"
_ALIKED_MODEL_SPECS = {
    "extractor": (
        "aliked-n16rot.onnx",
        "39c423d0a6f03d39ec89d3d1d61853765c2fb6a8b8381376c703e5758778a547",
    ),
    "matcher": (
        "bruteforce-matcher.onnx",
        "3c1282f96d83f5ffc861a873298d08bbe5219f59af59223f5ceab5c41a182a47",
    ),
}
_CUDA_ROUTING_CONTEXT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "dronestrata_colmap_cuda_routing",
    default=None,
)
_CANONICAL_PROGRESS_STAGES = frozenset({
    "ready",
    "prepare_dataset",
    "match_photos",
    "calibrate_camera",
    "solve_cameras",
    "merge_alignment",
    "refine_alignment",
    "georeference",
    "build_surface",
    "build_orthomosaic",
    "inspect_outputs",
    "stopped",
    "failed",
})


class EngineCancelled(RuntimeError):
    def __init__(self, message: str, *, progress_stage: str = "prepare_dataset") -> None:
        if progress_stage not in _CANONICAL_PROGRESS_STAGES:
            raise ValueError(f"Unknown canonical progress stage: {progress_stage!r}")
        self.progress_stage = progress_stage
        super().__init__(message)


class DatabaseIsolationError(RuntimeError):
    """An isolated recovery could not prove that its source database stayed immutable."""


class ExternalProcessFailure(RuntimeError):
    """A guarded external command failed with retained bounded diagnostics."""

    def __init__(
        self,
        stage: str,
        exit_code: int,
        command: Sequence[str],
        output_tail: Sequence[str],
        *,
        progress_stage: str,
        process_log: Path | None = None,
    ) -> None:
        if progress_stage not in _CANONICAL_PROGRESS_STAGES:
            raise ValueError(f"Unknown canonical progress stage: {progress_stage!r}")
        self.stage = str(stage)
        self.progress_stage = progress_stage
        self.exit_code = int(exit_code)
        self.command = tuple(str(value) for value in command)
        self.output_tail = tuple(str(value) for value in output_tail[-80:])
        self.process_log = process_log
        super().__init__(f"{self.stage} failed (exit {self.exit_code})")


class PipelineStageFailure(RuntimeError):
    """A stage produced a machine-readable terminal decision."""

    def __init__(self, failure: Mapping[str, Any]) -> None:
        self.failure = dict(failure)
        self.payload = self.failure
        super().__init__(str(self.failure.get("summary") or self.failure.get("message") or "Pipeline stage failed"))


class OrthorectifyRestoreError(RuntimeError):
    """A preserved orthorectify attempt could not replace the live candidate safely."""

    def __init__(self, message: str, evidence: Mapping[str, Any]) -> None:
        self.evidence = dict(evidence)
        super().__init__(str(message))


class CheckpointValidationError(RuntimeError):
    """A saved post-dense surface cannot cross the resume trust boundary."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        super().__init__(str(message))


class MemorySafetyStop(RuntimeError):
    """A heavyweight stage was stopped before it could exhaust host memory."""

    def __init__(self, stage: str, *, reason_code: str, diagnostic: str = "") -> None:
        self.stage = str(stage)
        self.reason_code = str(reason_code or "unknown")
        self.diagnostic = str(diagnostic)
        reason = {
            "group_rss_limit": "The stage reached its safe memory limit.",
            "system_memory_reserve": "Available system memory reached the protected reserve.",
            "monitor_unavailable": "Memory monitoring became unavailable, so the stage did not run unprotected.",
        }.get(self.reason_code, "The memory guard reached its safety boundary.")
        super().__init__(
            f"DroneStrata stopped {self.stage} before the computer ran out of memory. {reason} "
            "Your photos and run evidence are preserved, and no incomplete map was published. "
            "Free memory and Retry, or choose different settings or the CPU engine in Expert controls; "
            "DroneStrata will not change those choices automatically."
        )

    def status_payload(self, *, stage: str, stopped_at: str) -> dict[str, Any]:
        return {
            "status": "stopped",
            "code": "memory_safety_stop",
            "reason_code": self.reason_code,
            "stage": str(stage),
            "stage_label": self.stage,
            "stopped_at": str(stopped_at),
            "message": str(self),
            "diagnostic": self.diagnostic or None,
            "automatic_fallback": False,
            "operator_choices": ["retry", "change_expert_settings", "select_cpu_engine"],
        }


def _memory_guard_reason_code(diagnostic: str) -> str:
    match = re.search(r"\[([a-z_]+)\]", str(diagnostic))
    return match.group(1) if match else "unknown"


def colmap_available() -> bool:
    return (COLMAP_ENV / "bin" / "colmap").exists() and MICROMAMBA.exists()


def colmap_resume_preflight(*, verify_runtime: bool = True) -> dict[str, Any]:
    """Verify only the managed raster runtime needed after dense reconstruction."""

    required = {
        "micromamba": MICROMAMBA,
        "python": COLMAP_ENV / "bin" / "python",
        "pdal": COLMAP_ENV / "bin" / "pdal",
        "gdalinfo": COLMAP_ENV / "bin" / "gdalinfo",
    }
    missing = [name for name, path in required.items() if not path.is_file() or not os.access(path, os.X_OK)]
    if missing:
        return {
            "ok": False,
            "status": "dependency_repair_required",
            "error_code": "resume_raster_runtime_missing",
            "error": (
                "The saved surface is intact, but its local raster runtime is incomplete: "
                + ", ".join(missing)
                + ". Repair the COLMAP mapping tools, then resume again."
            ),
            "missing": missing,
            "repairable": True,
        }
    if not verify_runtime:
        return {
            "ok": True,
            "status": "ready",
            "mode": "resume_post_dense",
            "dependencies": sorted(required),
            "runtime_probe": "deferred_to_worker",
        }
    probes = (
        _env_run(str(required["python"]), "-c", "import numpy; from osgeo import gdal; assert gdal.GetDriverByName('GTiff')"),
        _env_run(str(required["pdal"]), "--version"),
    )
    for command in probes:
        try:
            result = subprocess.run(
                command,
                env=_base_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=3,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "ok": False,
                "status": "dependency_repair_required",
                "error_code": "resume_raster_runtime_unusable",
                "error": f"The saved surface raster runtime could not be verified: {exc}",
                "repairable": True,
            }
        if result.returncode != 0:
            diagnostic = (result.stdout or "").strip().splitlines()[-1:] or ["runtime probe failed"]
            return {
                "ok": False,
                "status": "dependency_repair_required",
                "error_code": "resume_raster_runtime_unusable",
                "error": "The saved surface raster runtime failed its self-check: " + diagnostic[0],
                "repairable": True,
            }
    return {
        "ok": True,
        "status": "ready",
        "mode": "resume_post_dense",
        "dependencies": sorted(required),
    }


def _checkpoint_document_digest(document: Mapping[str, Any]) -> str:
    unsigned = {key: value for key, value in document.items() if key != "manifest_sha256"}
    payload = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def post_dense_checkpoint_content_digest(document: Mapping[str, Any]) -> str:
    """Return the stable identity of the reconstruction payload.

    A resumed run recommits the same dense reconstruction into a new immutable
    run directory.  Its checkpoint id and signed manifest may change because
    they include timestamps and code provenance, but that does not constitute
    new reconstruction evidence.  Recovery-loop detection therefore binds to
    the dataset, upstream configuration, and exact retained artifact bytes.
    """

    artifacts = document.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("Checkpoint artifacts must be a list")
    normalized: list[dict[str, Any]] = []
    for item in artifacts:
        if not isinstance(item, Mapping):
            raise ValueError("Checkpoint artifact identity is invalid")
        normalized.append({
            "target": str(item.get("target") or ""),
            "sha256": str(item.get("sha256") or ""),
            "size_bytes": int(item.get("size_bytes") or 0),
        })
    payload = {
        "dataset_digest": str(document.get("dataset_digest") or ""),
        "upstream_config_sha256": str(document.get("upstream_config_sha256") or ""),
        "artifacts": sorted(normalized, key=lambda item: item["target"]),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest()


def _checkpoint_path(run_dir: str | Path) -> Path:
    return Path(run_dir).expanduser().resolve(strict=False) / POST_DENSE_CHECKPOINT_RELATIVE_PATH


def post_dense_checkpoint_config(
    *,
    dense_quality: str,
    require_utm: bool,
    matching_strategy: str,
    tiepoint_profile: str,
    recovery_matching: str,
    sequential_overlap: int | None,
    spatial_max_distance_m: float | None,
    spatial_max_num_neighbors: int | None,
    min_registration_ratio: float,
    min_aoi_extent_ratio: float,
    ortho_resolution_m: float | None = None,
    acquisition_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Return only settings that can change sparse, global-frame, or dense output."""

    registration_gate = float(min_registration_ratio)
    extent_gate = float(min_aoi_extent_ratio)
    if not math.isfinite(registration_gate) or not 0 <= registration_gate <= 1:
        raise ValueError("Minimum registration ratio must be finite and between 0 and 1")
    if not math.isfinite(extent_gate) or not 0 <= extent_gate <= 1:
        raise ValueError("Minimum AOI extent ratio must be finite and between 0 and 1")

    config = {
        # Sparse-calibration semantics version the checkpoint: extraction
        # camera model and the accuracy-derived pose-prior policy both change
        # sparse output, so pre-RADIAL checkpoints must not silently resume
        # under the new geometry (they report retry_new_run instead).
        "camera_model": _EXTRACTION_CAMERA_MODEL,
        "pose_prior_policy": "accuracy-derived/v1",
        "dense_quality": str(dense_quality),
        "require_utm": bool(require_utm),
        "matching_strategy": str(matching_strategy),
        "tiepoint_profile": str(tiepoint_profile),
        "recovery_matching": str(recovery_matching),
        "sequential_overlap": int(sequential_overlap) if sequential_overlap is not None else None,
        "spatial_max_distance_m": float(spatial_max_distance_m) if spatial_max_distance_m is not None else None,
        "spatial_max_num_neighbors": int(spatial_max_num_neighbors) if spatial_max_num_neighbors is not None else None,
        "min_registration_ratio": registration_gate,
        "min_aoi_extent_ratio": extent_gate,
    }
    if acquisition_manifest_sha256 is not None:
        digest = str(acquisition_manifest_sha256)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Acquisition manifest identity must be a SHA-256 digest")
        config["acquisition_manifest_sha256"] = digest
    # Dense fusion historically did not depend on output GSD.  Preserve that
    # exact configuration identity for 6.6 cm and coarser products.  Native
    # high-detail requests use a separately named, content-bound profile
    # because the finer DSM grid needs spatially complete direct support.
    if ortho_resolution_m is not None:
        selected_profile = _dense_fusion_profile_for_request(
            str(dense_quality),
            float(ortho_resolution_m),
        )
        if selected_profile is not None:
            config["dense_fusion_profile"] = selected_profile
    return config


def _checkpoint_config_digest(config: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _checkpoint_file_digest(path: Path, stop_event: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * _MIB), b""):
            if stop_event is not None and stop_event.is_set():
                raise EngineCancelled("Checkpoint verification cancelled by the operator.")
            digest.update(block)
    return digest.hexdigest()


def _code_provenance_digest(document: Mapping[str, Any]) -> str:
    unsigned = {key: value for key, value in document.items() if key != "evidence_sha256"}
    payload = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def post_dense_recovery_implementation_digest(repository_root: Path | None = None) -> str:
    """Bind a recovery attempt to every implementation that can alter its output."""

    root = (repository_root or Path(__file__).resolve().parent.parent).resolve(strict=False)
    modules: dict[str, str] = {}
    for relative in _POST_DENSE_RECOVERY_MODULES:
        modules[relative] = _checkpoint_file_digest(root / relative)
    return hashlib.sha256(
        json.dumps(modules, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest()


def _git_code_state(repository_root: Path) -> dict[str, Any]:
    """Capture bounded Git identity without making provenance a resume gate."""

    try:
        commit_probe = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3,
            check=False,
        )
        status_probe = subprocess.run(
            ["git", "-C", str(repository_root), "status", "--porcelain=v1", "-z", "--untracked-files=normal"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "available": False,
            "commit": None,
            "dirty": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

    commit = commit_probe.stdout.decode("ascii", errors="replace").strip()
    status_bytes = bytes(status_probe.stdout)
    if commit_probe.returncode != 0 or not re.fullmatch(r"[0-9a-fA-F]{40,64}", commit):
        return {
            "available": False,
            "commit": None,
            "dirty": None,
            "error": "Git did not return a valid commit identity.",
        }
    if status_probe.returncode != 0:
        return {
            "available": True,
            "commit": commit.lower(),
            "dirty": None,
            "error": "Git could not inspect the working tree state.",
        }
    entries = [entry for entry in status_bytes.split(b"\0") if entry]
    return {
        "available": True,
        "commit": commit.lower(),
        "dirty": bool(entries),
        "changed_entry_count": len(entries),
        "status_sha256": hashlib.sha256(status_bytes).hexdigest(),
    }


def _capture_code_provenance(
    *,
    stop_event: threading.Event | None = None,
    repository_root: Path | None = None,
) -> dict[str, Any]:
    """Record the exact pipeline bytes used by a new run for later forensics."""

    root = (repository_root or Path(__file__).resolve().parent.parent).resolve(strict=False)
    modules: dict[str, dict[str, Any]] = {}
    for relative in _CODE_PROVENANCE_MODULES:
        if stop_event is not None and stop_event.is_set():
            raise EngineCancelled("Code provenance capture cancelled by the operator.")
        path = root / relative
        try:
            stat = path.stat()
            modules[relative] = {
                "status": "recorded",
                "size_bytes": int(stat.st_size),
                "sha256": _checkpoint_file_digest(path, stop_event),
            }
        except OSError as exc:
            modules[relative] = {
                "status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }
    document: dict[str, Any] = {
        "schema": CODE_PROVENANCE_SCHEMA,
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "git": _git_code_state(root),
        "modules": modules,
        "random_seeds": {
            "colmap_default_random_seed": _COLMAP_RANDOM_SEED,
            "georeference_ransac": 0,
            "fixed_domain_displacement": "deterministic_grid_no_rng",
        },
    }
    document["evidence_sha256"] = _code_provenance_digest(document)
    return document


def _read_run_code_provenance(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / CODE_PROVENANCE_RELATIVE_PATH
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(document, dict)
        or document.get("schema") != CODE_PROVENANCE_SCHEMA
        or document.get("evidence_sha256") != _code_provenance_digest(document)
    ):
        return None
    return document


def _copy_checkpoint_file_verified(
    source: Path,
    destination: Path,
    *,
    stop_event: threading.Event | None = None,
    expected_size: int | None = None,
    expected_digest: str | None = None,
) -> tuple[int, str]:
    """Copy one checkpoint asset and prove the source and copy stayed identical."""

    before = source.stat()
    copied_size = 0
    copied_digest = hashlib.sha256()
    try:
        with source.open("rb") as reader, destination.open("xb") as writer:
            while block := reader.read(4 * _MIB):
                if stop_event is not None and stop_event.is_set():
                    raise EngineCancelled("Checkpoint copy cancelled by the operator.")
                writer.write(block)
                copied_digest.update(block)
                copied_size += len(block)
            writer.flush()
            os.fsync(writer.fileno())
        shutil.copystat(source, destination, follow_symlinks=False)
        after = source.stat()
        destination_stat = destination.stat()
        source_digest = _checkpoint_file_digest(source, stop_event)
        destination_digest = _checkpoint_file_digest(destination, stop_event)
        metadata_changed = (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
        )
        if (
            metadata_changed
            or copied_size != before.st_size
            or destination_stat.st_size != copied_size
            or copied_digest.hexdigest() != source_digest
            or destination_digest != source_digest
        ):
            raise CheckpointValidationError(
                "checkpoint_source_changed",
                f"Checkpoint source changed while it was copied: {source.name}",
            )
        if expected_size is not None and copied_size != int(expected_size):
            raise CheckpointValidationError(
                "checkpoint_artifact_changed",
                f"Saved surface file size changed while it was restored: {source.name}",
            )
        if expected_digest is not None and destination_digest != str(expected_digest):
            raise CheckpointValidationError(
                "checkpoint_artifact_changed",
                f"Saved surface file failed its hash check while it was restored: {source.name}",
            )
        return copied_size, destination_digest
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def _clone_checkpoint_file_verified(
    source: Path,
    destination: Path,
    *,
    stop_event: threading.Event | None = None,
    expected_size: int | None = None,
    expected_digest: str | None = None,
) -> tuple[int, str]:
    """Create a separate-inode copy-on-write clone and verify its contents."""

    import fcntl

    ficlone = 0x40049409
    before = source.stat()
    try:
        with source.open("rb") as reader, destination.open("xb") as writer:
            fcntl.ioctl(writer.fileno(), ficlone, reader.fileno())
            writer.flush()
            os.fsync(writer.fileno())
        shutil.copystat(source, destination, follow_symlinks=False)
        after = source.stat()
        destination_stat = destination.stat()
        source_digest = _checkpoint_file_digest(source, stop_event)
        destination_digest = _checkpoint_file_digest(destination, stop_event)
        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
            or destination_stat.st_size != after.st_size
            or source_digest != destination_digest
        ):
            raise CheckpointValidationError(
                "checkpoint_source_changed",
                f"Checkpoint source changed while it was cloned: {source.name}",
            )
        if expected_size is not None and destination_stat.st_size != int(expected_size):
            raise CheckpointValidationError(
                "checkpoint_artifact_changed",
                f"Saved surface file size changed while it was restored: {source.name}",
            )
        if expected_digest is not None and destination_digest != str(expected_digest):
            raise CheckpointValidationError(
                "checkpoint_artifact_changed",
                f"Saved surface file failed its hash check while it was restored: {source.name}",
            )
        return int(destination_stat.st_size), destination_digest
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def _install_independent_checkpoint_file(
    source: Path,
    destination: Path,
    *,
    stop_event: threading.Event | None = None,
    expected_size: int | None = None,
    expected_digest: str | None = None,
) -> tuple[int, str]:
    try:
        return _clone_checkpoint_file_verified(
            source,
            destination,
            stop_event=stop_event,
            expected_size=expected_size,
            expected_digest=expected_digest,
        )
    except (ImportError, OSError):
        return _copy_checkpoint_file_verified(
            source,
            destination,
            stop_event=stop_event,
            expected_size=expected_size,
            expected_digest=expected_digest,
        )


def restart_support(run_dir: str | Path | None = None) -> dict[str, object]:
    """Report future-run resume support without trusting historical loose files."""

    if run_dir is None:
        return dict(RESTART_SUPPORT)
    path = _checkpoint_path(run_dir)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(RESTART_SUPPORT)
    if not isinstance(document, dict):
        return dict(RESTART_SUPPORT)
    if (
        document.get("schema") != POST_DENSE_CHECKPOINT_SCHEMA
        or document.get("status") != "ready"
        or document.get("stage") != "post_dense"
        or document.get("compatibility") != POST_DENSE_CHECKPOINT_COMPATIBILITY
        or document.get("manifest_sha256") != _checkpoint_document_digest(document)
    ):
        return dict(RESTART_SUPPORT)
    artifacts = document.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return dict(RESTART_SUPPORT)
    upstream_config = document.get("upstream_config")
    if (
        not isinstance(upstream_config, Mapping)
        or "min_registration_ratio" not in upstream_config
        or "min_aoi_extent_ratio" not in upstream_config
        or document.get("upstream_config_sha256") != _checkpoint_config_digest(upstream_config)
    ):
        return dict(RESTART_SUPPORT)
    root = path.parent.resolve(strict=False)
    targets: set[str] = set()
    for item in artifacts:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("path"), str)
            or not isinstance(item.get("target"), str)
        ):
            return dict(RESTART_SUPPORT)
        target = Path(item["target"])
        if target.is_absolute() or any(part in {"", ".", ".."} for part in target.parts):
            return dict(RESTART_SUPPORT)
        target_text = target.as_posix()
        if item["path"] != f"assets/{target_text}" or target_text in targets:
            return dict(RESTART_SUPPORT)
        targets.add(target_text)
        raw_candidate = root / item["path"]
        if raw_candidate.is_symlink():
            return dict(RESTART_SUPPORT)
        candidate = raw_candidate.resolve(strict=False)
        try:
            candidate.relative_to(root)
            stat = candidate.stat()
        except (OSError, ValueError):
            return dict(RESTART_SUPPORT)
        if not candidate.is_file() or candidate.is_symlink() or stat.st_size != item.get("size_bytes"):
            return dict(RESTART_SUPPORT)
    if not _POST_DENSE_REQUIRED_TARGETS.issubset(targets):
        return dict(RESTART_SUPPORT)
    try:
        cache = _checkpoint_cache_summary(document)
    except CheckpointValidationError:
        return dict(RESTART_SUPPORT)
    support: dict[str, object] = {
        "supported": True,
        "mode": "resume_post_dense",
        "checkpoint_stage": "post_dense",
        "checkpoint_id": str(document.get("checkpoint_id") or ""),
        "created_at": document.get("created_at"),
        "label": "Resume from saved surface",
        "reason": (
            "The georeferenced dense reconstruction is saved. DroneStrata will verify and copy it, then rerun "
            "dense-cloud crop/outlier filtering, DSM rasterization, orthomosaic generation, and product QA."
        ),
        "fresh_rebuild_available": True,
        "integrity": "verified_on_resume",
        "artifact_count": cache["artifact_count"],
        "artifact_bytes": cache["artifact_bytes"],
        "retained_stages": cache["retained_stages"],
        "retained_products": cache["retained_products"],
        "pending_stages": cache["pending_stages"],
    }
    if _source_run_needs_saved_depth_recovery(Path(run_dir)):
        depth_audit = _read_json_mapping(Path(run_dir) / "QA" / "depth_product_integrity.json") or {}
        depth_dir = Path(run_dir) / "dense" / "stereo" / "depth_maps"
        normal_dir = Path(run_dir) / "dense" / "stereo" / "normal_maps"
        depth_views = {
            path.name.removesuffix(".photometric.bin")
            for path in depth_dir.glob("*.photometric.bin")
            if path.is_file() and not path.is_symlink()
        }
        normal_views = {
            path.name.removesuffix(".photometric.bin")
            for path in normal_dir.glob("*.photometric.bin")
            if path.is_file() and not path.is_symlink()
        }
        required_views = max(
            1,
            int(
                depth_audit.get("required_photometric_view_count_for_recovery")
                or depth_audit.get("photometric_view_count")
                or 0
            ),
        )
        depth_recovery_candidate = bool(
            depth_audit.get("fusion_only_recovery_eligible")
            and len(depth_views & normal_views) >= required_views
        )
        support.update({
            "recommended": depth_recovery_candidate,
            "known_surface_support_failure": True,
            "recovery_mode": (
                "saved_depth_candidate" if depth_recovery_candidate else "repeat_incomplete_surface"
            ),
            "depth_recovery_candidate": depth_recovery_candidate,
            "depth_recovery_verification": "pending" if depth_recovery_candidate else "unavailable",
            "label": (
                "Verify and repair from saved depths"
                if depth_recovery_candidate else
                "Retry unchanged saved surface"
            ),
            "reason": (
                "The saved run contains a candidate PatchMatch workspace. DroneStrata will verify every required "
                "depth, normal, camera, and image artifact before reuse, then recheck the surface and run "
                "conservative fusion only if the known spatial-support failure repeats. If verification fails, "
                "the repair stops without silently rebuilding; final DSM, orthomosaic, and QA gates stay unchanged."
                if depth_recovery_candidate else
                "This checkpoint contains the surface that already failed spatial-support preflight, and this run "
                "does not retain verified depth products for a fusion-only repair. Retrying remains available as an "
                "expert choice, but is expected to reproduce the same failure; rebuild from photos is recommended."
            ),
        })
        retained_products = dict(support.get("retained_products") or {})
        retained_products["patchmatch_depth_products"] = (
            "candidate_external_workspace_verification_pending"
            if depth_recovery_candidate else "unavailable"
        )
        support["retained_products"] = retained_products
        if depth_recovery_candidate:
            support["pending_stages"] = [
                "checkpoint_integrity_verification",
                "saved_depth_integrity_verification",
                "dense_surface_spatial_preflight",
                "conditional_conservative_depth_fusion",
                "dense_cloud_crop_and_outlier_filtering",
                "dsm_rasterization",
                "orthomosaic_generation",
                "product_qa_and_validation",
            ]
    else:
        support["recommended"] = True
        support["recovery_mode"] = "raster_resume"
    return support


def post_dense_checkpoint_identity(run_dir: str | Path) -> dict[str, Any]:
    """Read identity only from the integrity-protected checkpoint document."""

    path = _checkpoint_path(run_dir)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CheckpointValidationError(
            "checkpoint_missing",
            "This run predates verified saved-surface checkpoints. Rebuild from the source photos.",
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointValidationError("checkpoint_manifest_invalid", "The saved surface manifest cannot be decoded.") from exc
    if not isinstance(document, dict):
        raise CheckpointValidationError("checkpoint_manifest_invalid", "The saved surface manifest is not an object.")
    if (
        document.get("schema") != POST_DENSE_CHECKPOINT_SCHEMA
        or document.get("compatibility") != POST_DENSE_CHECKPOINT_COMPATIBILITY
        or document.get("status") != "ready"
        or document.get("stage") != "post_dense"
        or document.get("manifest_sha256") != _checkpoint_document_digest(document)
    ):
        raise CheckpointValidationError("checkpoint_manifest_changed", "The saved surface manifest failed its integrity check.")
    dataset_digest = document.get("dataset_digest")
    if not isinstance(dataset_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", dataset_digest):
        raise CheckpointValidationError("checkpoint_manifest_invalid", "The saved surface has no valid source-photo identity.")
    upstream_config = document.get("upstream_config")
    if not isinstance(upstream_config, Mapping):
        raise CheckpointValidationError("checkpoint_manifest_invalid", "The saved surface settings are invalid.")
    if document.get("upstream_config_sha256") != _checkpoint_config_digest(upstream_config):
        raise CheckpointValidationError("checkpoint_config_invalid", "The saved reconstruction settings failed their integrity check.")
    content_digest = post_dense_checkpoint_content_digest(document)
    if document.get("content_sha256") not in {None, content_digest}:
        raise CheckpointValidationError("checkpoint_content_invalid", "The saved reconstruction content identity is invalid.")
    code_provenance = document.get("code_provenance")
    if code_provenance is not None and (
        not isinstance(code_provenance, Mapping)
        or code_provenance.get("schema") != CODE_PROVENANCE_SCHEMA
        or code_provenance.get("evidence_sha256") != _code_provenance_digest(code_provenance)
    ):
        raise CheckpointValidationError("checkpoint_provenance_invalid", "The saved surface code provenance is invalid.")
    return {
        "checkpoint_id": str(document.get("checkpoint_id") or ""),
        "checkpoint_content_sha256": content_digest,
        "dataset_digest": dataset_digest,
        "upstream_config": dict(upstream_config),
        "document": document,
    }


BASELINE_DIR = OP_LOG_DIR / "ortho_baseline"


def baseline_path_for(photos_dir: str | Path, *, dataset_digest: str | None = None) -> Path:
    """Content-bound baseline path; moving a dataset does not change its identity."""
    root = Path(photos_dir).expanduser().resolve(strict=False)
    if not root.is_dir():
        raise FileNotFoundError(root)
    if dataset_digest is None:
        from .product_contract import fingerprint_dataset

        dataset_digest = str(fingerprint_dataset(root, recursive=False)["digest"])
    key = dataset_digest[:24]
    return BASELINE_DIR / f"{key}.json"


def resolve_baseline(photos_dir: str | Path, *, dataset_digest: str | None = None) -> Path | None:
    """Env override first (explicit), else the photoset's own locked baseline."""
    env_path = os.environ.get("DRONESTRATA_ORTHO_BASELINE")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    per_set = baseline_path_for(photos_dir, dataset_digest=dataset_digest)
    return per_set if per_set.is_file() else None


def _image_gps(path: Path) -> tuple[float, float] | None:
    try:
        import exifread

        with path.open("rb") as fh:
            tags = exifread.process_file(fh, details=False, strict=False)
        lat, lon = tags.get("GPS GPSLatitude"), tags.get("GPS GPSLongitude")
        lat_ref, lon_ref = tags.get("GPS GPSLatitudeRef"), tags.get("GPS GPSLongitudeRef")
        if not (lat and lon and lat_ref and lon_ref):
            return None

        def _deg(value: Any) -> float:
            d, m, s = (float(x.num) / float(x.den) for x in value.values)
            return d + m / 60.0 + s / 3600.0

        la, lo = _deg(lat), _deg(lon)
        if str(lat_ref.values[0]).upper() == "S":
            la = -la
        if str(lon_ref.values[0]).upper() == "W":
            lo = -lo
        return la, lo
    except Exception:
        return None


def _first_image_gps(images_dir: Path) -> tuple[float, float] | None:
    """(lat, lon) of the first geotagged image, COLMAP's ENU origin."""
    for path in sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS):
        gps = _image_gps(path)
        if gps is not None:
            return gps
    return None


@dataclass(frozen=True)
class _NadirCameraAttitude:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    yaw_source: str

    @property
    def nadir_deviation_deg(self) -> float:
        return abs(self.pitch_deg + 90.0)


def _xmp_camera_attitude(path: Path) -> _NadirCameraAttitude | None:
    """Read a bounded DJI nadir attitude without treating it as survey truth."""

    try:
        text = path.read_bytes()[: 2 * 1024 * 1024].decode("utf-8", errors="ignore")
    except OSError:
        return None

    def number(name: str) -> float | None:
        patterns = (
            rf"(?:[\w.-]+:)?{name}\s*=\s*[\"']\s*([+-]?[0-9]+(?:\.[0-9]+)?)",
            rf"<(?:[\w.-]+:)?{name}\b[^>]*>\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*</",
        )
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                try:
                    value = float(match.group(1))
                except ValueError:
                    continue
                if math.isfinite(value):
                    return value
        return None

    yaw = number("GimbalYawDegree")
    yaw_source = "dji_xmp_gimbal_yaw"
    if yaw is None:
        yaw = number("FlightYawDegree")
        yaw_source = "dji_xmp_flight_yaw"
    pitch = number("GimbalPitchDegree")
    roll = number("GimbalRollDegree")
    if yaw is None or pitch is None or roll is None:
        return None
    yaw = ((yaw + 180.0) % 360.0) - 180.0
    attitude = _NadirCameraAttitude(yaw, pitch, roll, yaw_source)
    if (
        attitude.nadir_deviation_deg > _GPS_SEED_MAX_NADIR_DEVIATION_DEG
        or abs(attitude.roll_deg) > _GPS_SEED_MAX_ROLL_DEG
    ):
        return None
    return attitude


def _source_manifest(
    images: list[Path],
    photos_dir: Path,
    *,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    entries = []
    for image in images:
        stat = image.stat()
        entries.append({
            "name": image.name,
            "relative_path": image.relative_to(photos_dir).as_posix(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    try:
        from .product_contract import fingerprint_dataset

        dataset = fingerprint_dataset(images, root=photos_dir, stop_event=stop_event)
        fingerprint = dataset["digest"]
    except ProductValidationCancelled as exc:
        raise EngineCancelled(str(exc)) from exc
    except (ImportError, AttributeError, TypeError):
        import hashlib

        digest = hashlib.sha256()
        for entry in entries:
            digest.update(json.dumps(entry, sort_keys=True).encode("utf-8"))
        fingerprint = digest.hexdigest()
        dataset = {
            "schema": "dronestrata.dataset-fingerprint/v1",
            "algorithm": "sha256",
            "digest": fingerprint,
            "file_count": len(entries),
            "total_bytes": sum(entry["size"] for entry in entries),
            "files": entries,
        }
    return {"schema_version": 1, "dataset_fingerprint": fingerprint, "dataset": dataset, "images": entries}


def _model_image_names(model: Path) -> list[str]:
    text_path = model / "images.txt"
    if text_path.is_file():
        lines = [line.strip() for line in text_path.read_text(errors="ignore").splitlines()
                 if line.strip() and not line.startswith("#")]
        return [lines[idx].split()[-1] for idx in range(0, len(lines), 2) if len(lines[idx].split()) >= 10]
    binary = model / "images.bin"
    if not binary.is_file():
        return []
    names: list[str] = []
    try:
        with binary.open("rb") as fh:
            count_raw = fh.read(8)
            if len(count_raw) != 8:
                return []
            count = struct.unpack("<Q", count_raw)[0]
            if count > 10_000_000:
                return []
            for _ in range(count):
                header = fh.read(64)  # image_id + qvec + tvec + camera_id
                if len(header) != 64:
                    return []
                name_raw = bytearray()
                while True:
                    char = fh.read(1)
                    if not char:
                        return []
                    if char == b"\0":
                        break
                    name_raw.extend(char)
                    if len(name_raw) > 16_384:
                        return []
                names.append(name_raw.decode("utf-8", errors="replace"))
                points_raw = fh.read(8)
                if len(points_raw) != 8:
                    return []
                points = struct.unpack("<Q", points_raw)[0]
                fh.seek(points * 24, os.SEEK_CUR)
    except (OSError, struct.error):
        return []
    return names


def _model_image_count(model: Path) -> int:
    names = _model_image_names(model)
    if names:
        return len(names)
    binary = model / "images.bin"
    try:
        with binary.open("rb") as fh:
            return int(struct.unpack("<Q", fh.read(8))[0])
    except (OSError, struct.error):
        return 0


def _sparse_model_statistics(model: Path) -> dict[str, float | int]:
    """Read bounded point/track/error evidence directly from points3D.bin."""

    binary = model / "points3D.bin"
    try:
        with binary.open("rb") as stream:
            count_raw = stream.read(8)
            if len(count_raw) != 8:
                raise ValueError("missing point count")
            point_count = int(struct.unpack("<Q", count_raw)[0])
            if point_count > 100_000_000:
                raise ValueError("implausible point count")
            observation_count = 0
            error_sum = 0.0
            for _ in range(point_count):
                record = stream.read(51)
                if len(record) != 51:
                    raise ValueError("truncated point record")
                _point_id, _x, _y, _z, _r, _g, _b, error, track_length = struct.unpack(
                    "<QdddBBBdQ", record
                )
                if not math.isfinite(error) or error < 0 or track_length > 10_000_000:
                    raise ValueError("invalid point quality record")
                observation_count += int(track_length)
                error_sum += float(error)
                stream.seek(int(track_length) * 8, os.SEEK_CUR)
            if stream.read(1):
                raise ValueError("unexpected trailing point data")
    except (OSError, ValueError, struct.error) as exc:
        raise RuntimeError(f"Could not audit sparse reconstruction quality: {exc}") from exc
    return {
        "point_count": point_count,
        "observation_count": observation_count,
        "mean_track_length": observation_count / max(1, point_count),
        "mean_reprojection_error_px": error_sum / max(1, point_count),
    }


def _sparse_geometry_evidence(model: Path, registered_images: int) -> dict[str, Any]:
    """Classify whether registration is backed by useful multi-view geometry."""
    try:
        statistics = _sparse_model_statistics(model)
    except RuntimeError as exc:
        return {
            "schema": "dronestrata.sparse-geometry/v1",
            "status": "unknown",
            "reason_codes": ["sparse_geometry_unreadable"],
            "recovery_recommended": True,
            "error": str(exc),
        }
    observations_per_image = float(statistics["observation_count"]) / max(
        1, int(registered_images)
    )
    reasons: list[str] = []
    if float(statistics["mean_track_length"]) < _SPARSE_GEOMETRY_MIN_MEAN_TRACK_LENGTH:
        reasons.append("short_multiview_tracks")
    if observations_per_image < _SPARSE_GEOMETRY_MIN_OBSERVATIONS_PER_IMAGE:
        reasons.append("few_sparse_observations_per_image")
    if (
        float(statistics["mean_reprojection_error_px"])
        > _SPARSE_GEOMETRY_MAX_MEAN_REPROJECTION_ERROR_PX
    ):
        reasons.append("high_sparse_reprojection_error")
    return {
        "schema": "dronestrata.sparse-geometry/v1",
        **statistics,
        "registered_images": int(registered_images),
        "observations_per_image": observations_per_image,
        "thresholds": {
            "minimum_mean_track_length": _SPARSE_GEOMETRY_MIN_MEAN_TRACK_LENGTH,
            "minimum_observations_per_image": _SPARSE_GEOMETRY_MIN_OBSERVATIONS_PER_IMAGE,
            "maximum_mean_reprojection_error_px": (
                _SPARSE_GEOMETRY_MAX_MEAN_REPROJECTION_ERROR_PX
            ),
        },
        "reason_codes": reasons,
        "status": "weak" if reasons else "passed",
        "recovery_recommended": bool(reasons),
    }


def _sparse_geometry_failure(
    evidence: Mapping[str, Any],
    *,
    selected_model: str,
    learned_recovery_status: str | None,
    overridden: bool,
) -> dict[str, Any]:
    """Describe the early dense-work stop without hiding operator autonomy."""

    track_length = evidence.get("mean_track_length")
    observations_per_image = evidence.get("observations_per_image")
    track_text = f"{float(track_length):.3f}" if isinstance(track_length, (int, float)) else "unavailable"
    observation_text = (
        f"{float(observations_per_image):.1f}"
        if isinstance(observations_per_image, (int, float))
        else "unavailable"
    )
    summary = (
        "Camera-network preflight rejected [sparse_geometry_insufficient]: "
        f"mean track length {track_text}; {observation_text} sparse observations/photo."
    )
    return {
        "schema": "dronestrata.pipeline-failure/v1",
        "status": "action_required",
        "category": "quality_preflight",
        "code": "sparse_geometry_insufficient",
        "stage": "refine_alignment",
        "summary": summary,
        "message": (
            "Registered-photo count is high, but the selected camera network does not have enough "
            "repeated multi-view evidence for a defensible dense surface. Add a nadir cross-grid or "
            "edge pass at the original altitude with at least 85% forward and 80% side overlap, keep "
            "altitude and exposure stable, and extend 20 m beyond the mapped boundary. An explicit "
            "expert exception can continue with the current geometry, but every surface-continuity "
            "and publication gate remains active."
        ),
        "retryable": True,
        "overrideable": True,
        "overridden": bool(overridden),
        "evidence": {
            "selected_model": selected_model,
            "learned_recovery_status": learned_recovery_status,
            "sparse_geometry": dict(evidence),
        },
        "actions": [
            {
                "code": "recapture_overlap",
                "label": "Add a cross-grid or edge overlap pass",
                "mode": "recapture",
                "capture": {
                    "forward_overlap_percent": 85,
                    "side_overlap_percent": 80,
                    "camera_orientation": "nadir",
                    "altitude": "match the original flight and keep it stable",
                    "exposure": "lock after metering representative canopy",
                    "boundary_margin_m": 20,
                },
            },
            {"code": "rebuild_with_exception", "label": "Rebuild with this measured exception"},
        ],
    }


def _require_gps_seed_sparse_quality(
    model: Path,
    *,
    registered_images: int,
    preliminary: bool,
) -> dict[str, Any]:
    statistics = _sparse_model_statistics(model)
    if preliminary:
        minimum_points = max(50, 2 * int(registered_images))
        minimum_observations_per_image = 2.0
        maximum_error = 8.0
    else:
        minimum_points = max(500, 5 * int(registered_images))
        minimum_observations_per_image = 20.0
        maximum_error = 2.5
    observations_per_image = float(statistics["observation_count"]) / max(1, registered_images)
    accepted = (
        int(statistics["point_count"]) >= minimum_points
        and observations_per_image >= minimum_observations_per_image
        and float(statistics["mean_track_length"]) >= 2.0
        and float(statistics["mean_reprojection_error_px"]) <= maximum_error
    )
    evidence = {
        **statistics,
        "registered_images": int(registered_images),
        "observations_per_image": observations_per_image,
        "minimum_point_count": minimum_points,
        "minimum_observations_per_image": minimum_observations_per_image,
        "maximum_mean_reprojection_error_px": maximum_error,
        "status": "passed" if accepted else "failed",
    }
    if not accepted:
        raise RuntimeError(
            "GPS-attitude recovery did not produce a dense enough, low-error sparse model: "
            f"{evidence}"
        )
    return evidence


def _matching_gps_count(
    image_paths: Sequence[Path],
    *,
    validated_gps_by_name: Mapping[str, tuple[float, float]] | None = None,
) -> int:
    """Count GPS fixes using preflight evidence when global alignment requires it.

    Unreferenced builds do not run the 3D preflight, so they retain the legacy
    latitude/longitude-only EXIF fallback used to choose a matching graph.
    """

    if validated_gps_by_name is not None:
        return sum(path.name in validated_gps_by_name for path in image_paths)
    return sum(_image_gps(path) is not None for path in image_paths)


def _gps_extent_ratio(
    images_dir: Path,
    source_names: list[str],
    registered_names: set[str],
    *,
    validated_gps_by_name: Mapping[str, tuple[float, float]] | None = None,
) -> float | None:
    source: list[tuple[float, float]] = []
    registered: list[tuple[float, float]] = []
    for name in source_names:
        gps = (
            validated_gps_by_name.get(name)
            if validated_gps_by_name is not None
            else _image_gps(images_dir / name)
        )
        if gps is None:
            continue
        try:
            latitude, longitude = (float(value) for value in gps)
        except (TypeError, ValueError):
            continue
        if not (
            math.isfinite(latitude)
            and math.isfinite(longitude)
            and -80.0 <= latitude <= 84.0
            and -180.0 <= longitude <= 180.0
        ):
            continue
        coordinate = (latitude, longitude)
        source.append(coordinate)
        if name in registered_names:
            registered.append(coordinate)
    if len(source) < 4 or len(registered) < 2:
        return None

    def area(points: list[tuple[float, float]]) -> float:
        lat0 = sum(p[0] for p in points) / len(points)
        xs = [p[1] * 111_320.0 * max(0.01, abs(math.cos(math.radians(lat0)))) for p in points]
        ys = [p[0] * 110_540.0 for p in points]
        return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))

    source_area = area(source)
    return min(1.0, area(registered) / source_area) if source_area > 1.0 else None


def _assign_exact_utm_crs(
    raster: Path,
    origin_lat: float,
    origin_lon: float,
    *,
    gdal_bin: str,
    env: Mapping[str, str],
) -> bool:
    """Compose local ENU axes with the UTM projection, including convergence/scale."""
    from .geo_output import utm_epsg

    if not raster.is_file():
        return False
    command_env = dict(env)
    env_root = Path(gdal_bin).parent
    command_env.setdefault("GDAL_DATA", str(env_root / "share" / "gdal"))
    command_env.setdefault("PROJ_LIB", str(env_root / "share" / "proj"))
    command_env.setdefault("PROJ_DATA", str(env_root / "share" / "proj"))
    epsg = utm_epsg(origin_lat, origin_lon)
    phi = math.radians(origin_lat)
    semi_major = 6_378_137.0
    eccentricity_sq = 6.69437999014e-3
    denom = math.sqrt(1.0 - eccentricity_sq * math.sin(phi) ** 2)
    prime_vertical = semi_major / denom
    meridional = semi_major * (1.0 - eccentricity_sq) / (denom ** 3)
    east_lon = origin_lon + math.degrees(1.0 / max(prime_vertical * abs(math.cos(phi)), 1.0))
    north_lat = origin_lat + math.degrees(1.0 / meridional)
    try:
        transformed = guarded_run(
            [f"{gdal_bin}/gdaltransform", "-s_srs", "EPSG:4326", "-t_srs", f"EPSG:{epsg}"],
            input=(
                f"{origin_lon:.12f} {origin_lat:.12f}\n"
                f"{east_lon:.12f} {origin_lat:.12f}\n"
                f"{origin_lon:.12f} {north_lat:.12f}\n"
            ),
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=30,
        )
        points = [tuple(float(value) for value in line.split()[:2]) for line in transformed.stdout.splitlines() if line.strip()]
        if len(points) != 3:
            return False
        (e0, n0), (east_e, east_n), (north_e, north_n) = points
        axis = (east_e - e0, east_n - n0, north_e - e0, north_n - n0)
        if not all(math.isfinite(value) for value in axis):
            return False
        info = guarded_run(
            [f"{gdal_bin}/gdalinfo", "-json", str(raster)],
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=30,
        )
        metadata = json.loads(info.stdout)
        gt = [float(value) for value in metadata["geoTransform"]]
        width, height = (int(value) for value in metadata["size"])

        def project(local_x: float, local_y: float) -> tuple[float, float]:
            return (
                e0 + axis[0] * local_x + axis[2] * local_y,
                n0 + axis[1] * local_x + axis[3] * local_y,
            )

        ul = project(gt[0], gt[3])
        ur = project(gt[0] + width * gt[1], gt[3] + width * gt[4])
        ll = project(gt[0] + height * gt[2], gt[3] + height * gt[5])
        guarded_run(
            [
                *gdal_edit_command(gdal_bin), "-a_srs", f"EPSG:{epsg}", "-a_ulurll",
                str(ul[0]), str(ul[1]), str(ur[0]), str(ur[1]), str(ll[0]), str(ll[1]), str(raster),
            ],
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=30,
        )
        return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError, subprocess.SubprocessError):
        return False


def estimate_enu_origin(
    controls: list[tuple[float, float, float, float]],
) -> tuple[float, float] | None:
    """Estimate the WGS84 origin of local east/north controls robustly.

    Controls are ``(local_east_m, local_north_m, latitude, longitude)`` from
    MicMac's RAWGNSS_N orientations paired with the source EXIF fixes.
    """
    origins: list[tuple[float, float]] = []
    for east, north, latitude, longitude in controls:
        if not all(math.isfinite(value) for value in (east, north, latitude, longitude)):
            continue
        phi = math.radians(latitude)
        semi_major = 6_378_137.0
        eccentricity_sq = 6.69437999014e-3
        denom = math.sqrt(1.0 - eccentricity_sq * math.sin(phi) ** 2)
        prime_vertical = semi_major / denom
        meridional = semi_major * (1.0 - eccentricity_sq) / (denom ** 3)
        cos_phi = math.cos(phi)
        if abs(cos_phi) < 1e-9:
            continue
        origin_lat = latitude - math.degrees(north / meridional)
        origin_lon = longitude - math.degrees(east / (prime_vertical * cos_phi))
        origins.append((origin_lat, origin_lon))
    if not origins:
        return None
    latitudes = sorted(value[0] for value in origins)
    longitudes = sorted(value[1] for value in origins)
    middle = len(origins) // 2
    if len(origins) % 2:
        return latitudes[middle], longitudes[middle]
    return (
        (latitudes[middle - 1] + latitudes[middle]) / 2.0,
        (longitudes[middle - 1] + longitudes[middle]) / 2.0,
    )


def _solve_linear_system(matrix: list[list[float]], values: list[float]) -> list[float]:
    size = len(values)
    augmented = [list(map(float, matrix[row])) + [float(values[row])] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Georeference controls do not span a stable 2D solution")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * reference
                for value, reference in zip(augmented[row], augmented[column])
            ]
    return [augmented[row][-1] for row in range(size)]


def _fit_similarity(
    controls: list[tuple[float, float, float, float]],
) -> tuple[tuple[float, float, float, float], list[float]]:
    """Fit E=a*x-b*y+tx, N=b*x+a*y+ty and return residuals."""

    if len(controls) < 3:
        raise ValueError("At least three camera/GPS controls are required")
    normal = [[0.0] * 4 for _ in range(4)]
    rhs = [0.0] * 4
    for x, y, east, north in controls:
        for row, target in (([x, -y, 1.0, 0.0], east), ([y, x, 0.0, 1.0], north)):
            for i in range(4):
                rhs[i] += row[i] * target
                for j in range(4):
                    normal[i][j] += row[i] * row[j]
    a, b, tx, ty = _solve_linear_system(normal, rhs)
    residuals = [
        math.hypot((a * x - b * y + tx) - east, (b * x + a * y + ty) - north)
        for x, y, east, north in controls
    ]
    return (a, b, tx, ty), residuals


def _stamp_utm_affine(
    raster: Path,
    *,
    epsg: int,
    transform: tuple[float, float, float, float],
    gdal_bin: str,
    env: Mapping[str, str],
) -> None:
    a, b, tx, ty = transform
    info = guarded_run(
        [f"{gdal_bin}/gdalinfo", "-json", str(raster)],
        capture_output=True,
        text=True,
        env=dict(env),
        check=True,
        timeout=60,
    )
    metadata = json.loads(info.stdout)
    gt = [float(value) for value in metadata["geoTransform"]]
    width, height = (int(value) for value in metadata["size"])

    def pixel_to_map(pixel: float, line: float) -> tuple[float, float]:
        local_x = gt[0] + pixel * gt[1] + line * gt[2]
        local_y = gt[3] + pixel * gt[4] + line * gt[5]
        return a * local_x - b * local_y + tx, b * local_x + a * local_y + ty

    ul = pixel_to_map(0, 0)
    ur = pixel_to_map(width, 0)
    ll = pixel_to_map(0, height)
    guarded_run(
        [
            *gdal_edit_command(gdal_bin), "-a_srs", f"EPSG:{epsg}", "-a_ulurll",
            str(ul[0]), str(ul[1]), str(ur[0]), str(ur[1]), str(ll[0]), str(ll[1]), str(raster),
        ],
        capture_output=True,
        text=True,
        env=dict(env),
        check=True,
        timeout=60,
    )


def assign_utm_from_controls(
    rasters: list[Path] | tuple[Path, ...],
    controls: list[tuple[float, float, float, float]],
    *,
    gdal_bin: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Fit and stamp a control-verified UTM affine onto local metric rasters.

    Controls are ``(local_x, local_y, latitude, longitude)``.  A robust conformal
    fit captures translation, grid convergence, and reconstruction scale without
    assuming COLMAP or MicMac chose a particular ENU origin.
    """

    from .geo_output import utm_epsg

    usable = [tuple(map(float, item)) for item in controls if len(item) == 4 and all(math.isfinite(v) for v in item)]
    if len(usable) < 3:
        return {"ok": False, "status": "insufficient_controls", "control_count": len(usable)}
    latitudes = sorted(item[2] for item in usable)
    longitudes = sorted(item[3] for item in usable)
    latitude = latitudes[len(latitudes) // 2]
    longitude = longitudes[len(longitudes) // 2]
    epsg = utm_epsg(latitude, longitude)
    command_env = dict(env)
    env_root = Path(gdal_bin).parent
    command_env.setdefault("GDAL_DATA", str(env_root / "share" / "gdal"))
    command_env.setdefault("PROJ_LIB", str(env_root / "share" / "proj"))
    command_env.setdefault("PROJ_DATA", str(env_root / "share" / "proj"))
    try:
        projected = guarded_run(
            [f"{gdal_bin}/gdaltransform", "-s_srs", "EPSG:4326", "-t_srs", f"EPSG:{epsg}"],
            input="".join(f"{lon:.12f} {lat:.12f}\n" for _x, _y, lat, lon in usable),
            capture_output=True,
            text=True,
            env=command_env,
            check=True,
            timeout=60,
        )
        targets = [tuple(float(value) for value in line.split()[:2]) for line in projected.stdout.splitlines() if line.strip()]
        if len(targets) != len(usable):
            raise ValueError("GDAL returned an incomplete control transformation")
        fit_controls = [
            (source[0], source[1], target[0], target[1])
            for source, target in zip(usable, targets)
        ]
        transform, residuals = _fit_similarity(fit_controls)
        ordered = sorted(residuals)
        median = ordered[len(ordered) // 2]
        threshold = max(5.0, 3.0 * median)
        inliers = [item for item, residual in zip(fit_controls, residuals) if residual <= threshold]
        if len(inliers) >= 3 and len(inliers) < len(fit_controls):
            transform, residuals = _fit_similarity(inliers)
        else:
            inliers = fit_controls
        a, b, tx, ty = transform
        all_residuals = [
            math.hypot((a * x - b * y + tx) - east, (b * x + a * y + ty) - north)
            for x, y, east, north in fit_controls
        ]
        for raster in rasters:
            if not raster.is_file():
                raise FileNotFoundError(raster)
            _stamp_utm_affine(raster, epsg=epsg, transform=transform, gdal_bin=gdal_bin, env=command_env)
        rmse = math.sqrt(sum(value * value for value in residuals) / len(residuals))
        return {
            "ok": True,
            "status": "utm",
            "epsg": epsg,
            "control_count": len(usable),
            "inlier_count": len(inliers),
            "rmse_m": round(rmse, 3),
            "max_inlier_residual_m": round(max(residuals), 3),
            "max_residual_m": round(max(all_residuals), 3),
            "outlier_count": len(fit_controls) - len(inliers),
            "scale": math.hypot(a, b),
            "rotation_deg": math.degrees(math.atan2(b, a)),
            "local_to_grid": list(transform),
            "method": "robust 2D similarity fit from reconstructed camera centres to EXIF GPS",
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        return {"ok": False, "status": "fit_failed", "control_count": len(usable), "reason": str(exc)}


def _model_gps_controls(model_txt: Path, images_dir: Path) -> list[tuple[float, float, float, float]]:
    try:
        lines = (model_txt / "images.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    controls: list[tuple[float, float, float, float]] = []
    expecting_pose = True
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if not expecting_pose:
            expecting_pose = True
            continue
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 10:
            continue
        expecting_pose = False
        try:
            qw, qx, qy, qz = map(float, parts[1:5])
            tx, ty, tz = map(float, parts[5:8])
            rotation = (
                (1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw),
                (2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw),
                (2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy),
            )
            centre = tuple(-sum(rotation[row][column] * (tx, ty, tz)[row] for row in range(3)) for column in range(3))
        except (TypeError, ValueError):
            continue
        gps = _image_gps(images_dir / parts[9])
        if gps is not None:
            controls.append((centre[0], centre[1], gps[0], gps[1]))
    return controls


def _env_run(*args: str) -> list[str]:
    """Wrap a command to run inside the COLMAP conda env."""
    return [str(MICROMAMBA), "run", "-p", str(COLMAP_ENV), *args]


def _run_common_domain_audit_in_env(baseline: Path, candidate: Path, output: Path) -> Path:
    """Run the golden common-domain audit under the COLMAP env, where GDAL lives."""

    output.parent.mkdir(parents=True, exist_ok=True)
    command = _env_run(
        "python", "-m", "dronestrata.common_domain_audit",
        "--baseline", str(baseline),
        "--candidate", str(candidate),
        "--output", str(output),
    )
    completed = subprocess.run(
        command,
        cwd=str(DISTRIBUTION_ROOT),
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if completed.returncode != 0 or not output.is_file():
        detail = (completed.stderr or completed.stdout or "").strip()[-500:]
        raise RuntimeError(f"common-domain audit exited {completed.returncode}: {detail}")
    return output


def _resolve_cuda_routing(
    *,
    environ: Mapping[str, str] | None = None,
    hardware_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve one stable physical-to-logical CUDA route for a full run.

    An operator-provided visibility mask is authoritative. When DroneStrata owns
    the decision, it exposes only the GPU selected by hardware discovery. Every
    COLMAP command then addresses logical GPU 0, so SIFT, ALIKED, matching, and
    PatchMatch cannot accidentally use different physical devices.
    """

    source_environment = os.environ if environ is None else environ
    if "CUDA_VISIBLE_DEVICES" in source_environment:
        visible_devices = str(source_environment.get("CUDA_VISIBLE_DEVICES", ""))
        selectors = [value.strip() for value in visible_devices.split(",") if value.strip()]
        return {
            "schema": "dronestrata.cuda-routing/v1",
            "status": "operator_disabled" if not selectors or visible_devices.strip() == "-1" else "selected",
            "source": "operator_environment",
            "operator_override": True,
            "visible_devices": visible_devices,
            "selected_device_selector": selectors[0] if selectors else None,
            "logical_gpu_index": 0,
            "exclusive_visibility": len(selectors) == 1,
        }

    if hardware_profile is None:
        from .hardware import detect_hardware

        hardware_profile = detect_hardware()
    engine_gpu = hardware_profile.get("engine_gpu")
    engine_gpu = engine_gpu if isinstance(engine_gpu, Mapping) else {}
    recommended = hardware_profile.get("recommended")
    recommended = recommended if isinstance(recommended, Mapping) else {}
    selected = engine_gpu.get("selected_gpu_index")
    selection_source = "engine_gpu.selected_gpu_index"
    if selected is None:
        selected = recommended.get("gpu_index")
        selection_source = "recommended.gpu_index"
    if selected is None:
        # Preserve the established single-GPU behavior when hardware discovery
        # cannot report an index. This is evidence-visible rather than silent.
        selected = 0
        selection_source = "compatibility_default"
    selector = str(selected).strip()
    selected_gpu = engine_gpu.get("selected_gpu")
    selected_gpu = selected_gpu if isinstance(selected_gpu, Mapping) else {}
    return {
        "schema": "dronestrata.cuda-routing/v1",
        "status": "selected",
        "source": "hardware_detection",
        "selection_field": selection_source,
        "operator_override": False,
        "visible_devices": selector,
        "selected_device_selector": selector,
        "selected_gpu_name": selected_gpu.get("name"),
        "logical_gpu_index": 0,
        "exclusive_visibility": True,
    }


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["MAMBA_ROOT_PREFIX"] = str(TOOLS_ROOT / "mamba_root")
    cuda_routing = _CUDA_ROUTING_CONTEXT.get()
    if cuda_routing is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_routing.get("visible_devices", ""))
    return env


def _terminate_process_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if terminate_guarded_process(proc, timeout=8):
        return
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            if os.name != "nt":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            pass


def cancel_active_run(output_root: str | Path | None = None) -> bool:
    """Request cancellation of one run, or all active COLMAP runs."""
    key = str(Path(output_root).expanduser().resolve(strict=False)) if output_root else None
    with _ACTIVE_LOCK:
        events = [event for path, event in _ACTIVE_EVENTS.items() if key is None or path == key]
    for event in events:
        event.set()
    return bool(events)


def _cgroup_memory_limit_bytes(
    *,
    membership: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Return the current process' finite cgroup memory limit, when present."""

    try:
        lines = membership.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError):
        return None
    candidates: list[Path] = []
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, relative = fields
        relative_path = Path(relative.lstrip("/"))
        if ".." in relative_path.parts:
            continue
        hierarchy_paths = [relative_path, *relative_path.parents]
        if hierarchy == "0" and not controllers:
            candidates.extend(
                cgroup_root / path / "memory.max"
                for path in hierarchy_paths
            )
        elif "memory" in controllers.split(","):
            for path in hierarchy_paths:
                candidates.extend((
                    cgroup_root / "memory" / path / "memory.limit_in_bytes",
                    cgroup_root / path / "memory.limit_in_bytes",
                ))
    finite_limits: list[int] = []
    for path in candidates:
        try:
            raw = path.read_text(encoding="ascii").strip()
            if raw == "max":
                continue
            value = int(raw)
        except (OSError, UnicodeError, ValueError):
            continue
        # Cgroup v1 uses very large sentinel values for an unlimited group.
        if 0 < value < (1 << 60):
            finite_limits.append(value)
    return min(finite_limits) if finite_limits else None


def _system_memory_total_bytes(*, meminfo: Path = Path("/proc/meminfo")) -> int | None:
    physical_total: int | None = None
    try:
        for line in meminfo.read_text(encoding="ascii").splitlines():
            if line.startswith("MemTotal:"):
                fields = line.split()
                if len(fields) == 3 and fields[2] == "kB":
                    value = int(fields[1]) * 1024
                    physical_total = value if value > 0 else None
                    break
    except (OSError, UnicodeError, ValueError):
        physical_total = None
    cgroup_limit = _cgroup_memory_limit_bytes()
    finite_limits = [value for value in (physical_total, cgroup_limit) if value is not None]
    return min(finite_limits) if finite_limits else None


def _external_memory_guard_kwargs(*, total_memory_bytes: int | None = None) -> dict[str, int]:
    """Keep external map tools below the host's global OOM boundary."""

    if os.name != "posix":
        return {}
    total = total_memory_bytes if total_memory_bytes is not None else _system_memory_total_bytes()
    if total is None or total <= 0:
        # Linux procfs is present but MemTotal could not be sized. Still ask
        # the lower-level guard to reserve memory; it will fail closed before
        # launching the workload if its own procfs accounting is unavailable.
        if sys.platform.startswith("linux"):
            return {"guard_min_system_available_bytes": 512 * _MIB}
        return {}
    # The process group is stopped before it can monopolise RAM. A separate
    # MemAvailable + SwapFree reserve protects the UI and WSL host itself.
    return {
        "guard_max_group_rss_bytes": max(1, int(total * 0.72)),
        "guard_min_system_available_bytes": min(2 * _GIB, max(512 * _MIB, total // 8)),
    }


def _stream(
    cmd: list[str],
    status: str,
    run_dir: Path,
    *,
    progress_stage: str,
    stop_event: threading.Event | None = None,
) -> Iterator[dict]:
    """Run a colmap/pdal command, streaming stdout lines as log updates."""
    if progress_stage not in _CANONICAL_PROGRESS_STAGES:
        raise ValueError(f"Unknown canonical progress stage: {progress_stage!r}")
    command_text = "$ " + shlex.join(cmd)
    process_log_path: Path | None = None
    process_log_handle: Any = None
    process_log_bytes = 0
    process_log_truncated = False
    process_log_last_sync = time.monotonic()
    try:
        log_dir = run_dir / "QA" / "process_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stage_slug = re.sub(r"[^a-z0-9]+", "-", status.lower()).strip("-") or "stage"
        process_log_path = log_dir / f"{stage_slug}-{uuid.uuid4().hex[:10]}.log"
        process_log_handle = process_log_path.open("w", encoding="utf-8", newline="\n")
        process_log_handle.write(command_text + "\n")
        process_log_bytes = len((command_text + "\n").encode("utf-8", errors="replace"))
        process_log_handle.flush()
        os.fsync(process_log_handle.fileno())
    except OSError:
        if process_log_handle is not None:
            try:
                process_log_handle.close()
            except OSError:
                pass
        process_log_path = None
        process_log_handle = None

    def retain_process_output(line: str) -> None:
        nonlocal process_log_bytes, process_log_truncated, process_log_last_sync
        if process_log_handle is None or process_log_truncated:
            return
        payload = (line + "\n").encode("utf-8", errors="replace")
        remaining = _PROCESS_LOG_MAX_BYTES - process_log_bytes
        try:
            if len(payload) <= remaining:
                process_log_handle.write(payload.decode("utf-8", errors="replace"))
                process_log_bytes += len(payload)
                process_log_handle.flush()
                now = time.monotonic()
                if now - process_log_last_sync >= 2.0:
                    os.fsync(process_log_handle.fileno())
                    process_log_last_sync = now
                return
            marker = "\n[DroneStrata process log truncated at 16 MiB]\n"
            marker_bytes = marker.encode("utf-8")
            if remaining > len(marker_bytes):
                prefix = payload[: remaining - len(marker_bytes)]
                process_log_handle.write(prefix.decode("utf-8", errors="ignore"))
                process_log_handle.write(marker)
            process_log_handle.flush()
        except (OSError, ValueError):
            pass
        process_log_truncated = True

    yield {
        "status": status,
        "stage": progress_stage,
        "running": True,
        "run_dir": str(run_dir),
        "current_item": status,
        "log": command_text,
    }
    popen_kwargs: dict[str, Any] = {} if os.name != "nt" else {
        "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    }
    try:
        proc = guarded_popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=_base_env(),
            **_external_memory_guard_kwargs(),
            **popen_kwargs,
        )
    except BaseException:
        if process_log_handle is not None:
            try:
                process_log_handle.write("\n[process launch failed]\n")
                process_log_handle.close()
            except (OSError, ValueError):
                pass
        raise
    assert proc.stdout is not None
    output: queue.Queue[str | None] = queue.Queue(maxsize=2000)
    reader_stop = threading.Event()

    def enqueue(value: str | None) -> bool:
        while not reader_stop.is_set():
            try:
                output.put(value, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def drain() -> None:
        try:
            for raw in iter(proc.stdout.readline, ""):
                if not enqueue(raw.rstrip()):
                    break
        except (OSError, ValueError):
            pass
        finally:
            enqueue(None)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    saw_eof = False
    memory_guard_diagnostic = ""
    output_tail: list[str] = []
    try:
        while not saw_eof or proc.poll() is None:
            if stop_event is not None and stop_event.is_set():
                raise EngineCancelled(
                    f"{status} cancelled by operator",
                    progress_stage=progress_stage,
                )
            try:
                line = output.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                saw_eof = True
            elif line:
                retain_process_output(line)
                output_tail.append(line)
                if len(output_tail) > 80:
                    del output_tail[:-80]
                if MEMORY_GUARD_DIAGNOSTIC_PREFIX in line:
                    memory_guard_diagnostic = line
                yield {
                    "status": status,
                    "stage": progress_stage,
                    "running": True,
                    "run_dir": str(run_dir),
                    "current_item": status,
                    "log": line,
                }
        proc.wait()
        if proc.returncode != 0:
            if proc.returncode == MEMORY_GUARD_EXIT_CODE:
                raise MemorySafetyStop(
                    status,
                    reason_code=_memory_guard_reason_code(memory_guard_diagnostic),
                    diagnostic=memory_guard_diagnostic,
                )
            raise ExternalProcessFailure(
                status,
                proc.returncode,
                cmd,
                output_tail,
                progress_stage=progress_stage,
                process_log=process_log_path,
            )
    finally:
        reader_stop.set()
        if proc.poll() is None:
            _terminate_process_group(proc)
        try:
            proc.stdout.close()
        except (OSError, ValueError):
            pass
        if process_log_handle is not None:
            try:
                process_log_handle.write(f"\n[exit_code={proc.returncode}]\n")
                process_log_handle.flush()
                os.fsync(process_log_handle.fileno())
                process_log_handle.close()
            except (OSError, ValueError):
                pass
        reader.join(timeout=2)


def _export_model_text(
    colmap: str,
    model: Path,
    destination: Path,
    run_dir: Path,
    *,
    stop_event: threading.Event | None,
    progress_stage: str,
    stage: str = "Exporting reconstruction controls",
) -> Iterator[dict]:
    """Export a binary COLMAP model for deterministic camera-centre parsing."""

    if destination.exists():
        if any(destination.iterdir()):
            raise FileExistsError(f"Refusing to reuse a non-empty model export: {destination}")
    else:
        destination.mkdir(parents=True)
    yield from _stream(
        _env_run(
            colmap,
            "model_converter",
            "--input_path",
            str(model),
            "--output_path",
            str(destination),
            "--output_type",
            "TXT",
        ),
        stage,
        run_dir,
        progress_stage=progress_stage,
        stop_event=stop_event,
    )
    if not (destination / "images.txt").is_file():
        raise RuntimeError(f"{stage} did not produce images.txt")


def _transform_sparse_model(
    colmap: str,
    model: Path,
    destination: Path,
    transform_path: Path,
    run_dir: Path,
    *,
    stop_event: threading.Event | None,
    progress_stage: str,
    stage: str,
) -> Iterator[dict]:
    """Apply one audited Sim(3) matrix to cameras and points through COLMAP."""

    if destination.exists():
        if any(destination.iterdir()):
            raise FileExistsError(f"Refusing to replace transformed model: {destination}")
    else:
        destination.mkdir(parents=True)
    yield from _stream(
        _env_run(
            colmap,
            "model_transformer",
            "--input_path",
            str(model),
            "--output_path",
            str(destination),
            "--transform_path",
            str(transform_path),
        ),
        stage,
        run_dir,
        progress_stage=progress_stage,
        stop_event=stop_event,
    )
    required = ("cameras.bin", "images.bin", "points3D.bin")
    missing = [name for name in required if not (destination / name).is_file()]
    if missing:
        raise RuntimeError(f"{stage} produced an incomplete sparse model: {', '.join(missing)}")


def _global_dense_pipeline(
    fused: Path,
    destination: Path,
    *,
    anchor_utm_m: tuple[float, float, float],
    srs: str,
    crop_bounds: str | None = None,
) -> dict[str, Any]:
    """PDAL plan for a precision-preserving, globally referenced LAZ export."""

    east, north, height = (float(value) for value in anchor_utm_m)
    if not all(math.isfinite(value) for value in (east, north, height)):
        raise ValueError("Global dense-cloud anchor must contain three finite coordinates")
    if not str(srs).strip():
        raise ValueError("Global dense-cloud export requires a projected CRS")
    matrix = (
        f"1 0 0 {east:.17g} "
        f"0 1 0 {north:.17g} "
        f"0 0 1 {height:.17g} "
        "0 0 0 1"
    )
    filters: list[dict[str, Any]] = []
    if crop_bounds:
        filters.extend([
            {"type": "filters.crop", "bounds": str(crop_bounds)},
            {"type": "filters.outlier", "method": "statistical", "mean_k": 12, "multiplier": 2.0},
            {"type": "filters.range", "limits": "Classification![7:7]"},
        ])
    return {
        "pipeline": [
            {"type": "readers.ply", "filename": str(fused)},
            *filters,
            {"type": "filters.transformation", "matrix": matrix},
            {
                "type": "writers.las",
                "filename": str(destination),
                "compression": "laszip",
                "a_srs": str(srs),
                "scale_x": 0.001,
                "scale_y": 0.001,
                "scale_z": 0.001,
                "offset_x": "auto",
                "offset_y": "auto",
                "offset_z": "auto",
                "extra_dims": "all",
            },
        ]
    }


def _export_global_dense(
    pdal: str,
    fused: Path,
    destination: Path,
    run_dir: Path,
    *,
    anchor_utm_m: tuple[float, float, float],
    srs: str,
    crop_bounds: str,
    stop_event: threading.Event | None,
    progress_stage: str,
) -> Iterator[dict]:
    """Export centered fused points as a UTM LAZ without float-PLY precision loss."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to replace global dense cloud: {destination}")
    pipeline_path = run_dir / "global_dense.json"
    temporary = pipeline_path.with_name(f".{pipeline_path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(
            _global_dense_pipeline(
                fused,
                destination,
                anchor_utm_m=anchor_utm_m,
                srs=srs,
                crop_bounds=crop_bounds,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, pipeline_path)
    yield from _stream(
        _env_run(pdal, "pipeline", str(pipeline_path)),
        "Exporting globally referenced dense cloud",
        run_dir,
        progress_stage=progress_stage,
        stop_event=stop_event,
    )
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError("PDAL did not produce the globally referenced dense cloud")


def _validate_sparse_frames(
    source_model_txt: Path,
    working_model_txt: Path,
    global_model_txt: Path,
    georef_solution: Any,
) -> dict[str, Any]:
    """Read transformed camera centres back and prove both Sim(3) applications."""

    from . import georeference

    source = georeference.parse_colmap_camera_centers(source_model_txt / "images.txt")
    working = georeference.parse_colmap_camera_centers(working_model_txt / "images.txt")
    global_centres = georeference.parse_colmap_camera_centers(global_model_txt / "images.txt")
    names = sorted(source)
    if set(working) != set(source) or set(global_centres) != set(source):
        raise georeference.GeoreferenceError(
            "sparse_transform_image_mismatch",
            "Transformed sparse models do not contain the same registered cameras as the source model",
            {
                "source_count": len(source),
                "working_count": len(working),
                "global_count": len(global_centres),
            },
        )
    source_xyz = [source[name] for name in names]
    expected_working = georef_solution.working_transform.apply(source_xyz)
    expected_global = georef_solution.global_transform.apply(source_xyz)
    observed_working = np.asarray([working[name] for name in names], dtype=np.float64)
    observed_global = np.asarray([global_centres[name] for name in names], dtype=np.float64)
    working_errors = np.linalg.norm(observed_working - expected_working, axis=1)
    global_errors = np.linalg.norm(observed_global - expected_global, axis=1)
    max_working_error = float(np.max(working_errors))
    max_global_error = float(np.max(global_errors))
    if max(max_working_error, max_global_error) > 1e-5:
        raise georeference.GeoreferenceError(
            "sparse_transform_readback_failed",
            "COLMAP sparse-model transform readback disagrees with the accepted 3D similarity",
            {"working_max_error_m": max_working_error, "global_max_error_m": max_global_error},
        )
    global_extent = [
        float(observed_global[:, 0].min()),
        float(observed_global[:, 1].min()),
        float(observed_global[:, 0].max()),
        float(observed_global[:, 1].max()),
    ]
    plausibility = georeference.plausible_utm_extent(georef_solution.crs.epsg, global_extent)
    if not plausibility.get("plausible"):
        raise georeference.GeoreferenceError(
            "sparse_utm_coordinates_implausible",
            "The transformed sparse cameras are not in plausible UTM coordinates",
            plausibility,
        )
    return {
        "status": "passed",
        "camera_count": len(names),
        "working_max_transform_error_m": max_working_error,
        "global_max_transform_error_m": max_global_error,
        "working_bounds": {
            "min": [float(value) for value in observed_working.min(axis=0)],
            "max": [float(value) for value in observed_working.max(axis=0)],
        },
        "global_bounds": {
            "min": [float(value) for value in observed_global.min(axis=0)],
            "max": [float(value) for value in observed_global.max(axis=0)],
        },
        "utm_plausibility": plausibility,
    }


def _validate_dense_cloud_summary(
    document: Mapping[str, Any],
    *,
    epsg: int,
    gps_footprint: Sequence[float],
    expected_accuracy_m: float,
    allowed_scene_extent: Sequence[float] | None = None,
    minimum_point_count: int = 1,
) -> dict[str, Any]:
    """Validate PDAL header evidence for the physically translated LAZ product."""

    from . import georeference

    try:
        summary = document["summary"]
        bounds = summary["bounds"]
        metadata = summary["metadata"]
        extent = [
            float(bounds["minx"]),
            float(bounds["miny"]),
            float(bounds["maxx"]),
            float(bounds["maxy"]),
        ]
        z_range = [float(bounds["minz"]), float(bounds["maxz"])]
        count = int(metadata["count"])
        wkt = str(metadata.get("comp_spatialreference") or metadata.get("spatialreference") or "")
        scales = [float(metadata[key]) for key in ("scale_x", "scale_y", "scale_z")]
    except (KeyError, TypeError, ValueError) as exc:
        raise georeference.GeoreferenceError(
            "dense_cloud_metadata_missing",
            "PDAL did not return complete dense-cloud bounds, CRS, count, and precision metadata",
        ) from exc
    if count <= 0 or not all(math.isfinite(value) for value in (*extent, *z_range, *scales)):
        raise georeference.GeoreferenceError("dense_cloud_empty", "The global dense cloud is empty or non-finite")
    minimum_point_count = max(1, int(minimum_point_count))
    if count < minimum_point_count:
        raise georeference.GeoreferenceError(
            "dense_cloud_structurally_inadequate",
            "The filtered global dense cloud is too sparse to support the accepted survey surface",
            {"point_count": count, "minimum_point_count": minimum_point_count},
        )
    epsg_patterns = (
        rf'AUTHORITY\s*\[\s*"EPSG"\s*,\s*"?{int(epsg)}"?\s*\]',
        rf'ID\s*\[\s*"EPSG"\s*,\s*{int(epsg)}\s*\]',
    )
    if not any(re.search(pattern, wkt, flags=re.IGNORECASE) for pattern in epsg_patterns):
        raise georeference.GeoreferenceError(
            "dense_cloud_crs_mismatch",
            f"Dense-cloud WKT does not identify EPSG:{epsg}",
        )
    if any(value <= 0 or value > 0.01 for value in scales):
        raise georeference.GeoreferenceError(
            "dense_cloud_precision_invalid",
            "Dense-cloud LAS scale is too coarse for centimetre/sub-metre mapping",
            {"scale_xyz": scales},
        )
    footprint = georeference.validate_global_footprint(
        extent,
        gps_footprint,
        epsg=epsg,
        expected_accuracy_m=expected_accuracy_m,
    )
    if footprint.get("status") != "passed":
        raise georeference.GeoreferenceError(
            "dense_cloud_footprint_mismatch",
            "The global dense cloud does not overlap the accepted GPS footprint",
            footprint,
        )
    if allowed_scene_extent is not None:
        try:
            allowed_extent = [float(value) for value in allowed_scene_extent]
        except (TypeError, ValueError) as exc:
            raise georeference.GeoreferenceError(
                "dense_cloud_scene_extent_invalid",
                "The accepted scene extent is not a finite projected bounding box",
            ) from exc
        if (
            len(allowed_extent) != 4
            or not all(math.isfinite(value) for value in allowed_extent)
            or allowed_extent[2] <= allowed_extent[0]
            or allowed_extent[3] <= allowed_extent[1]
        ):
            raise georeference.GeoreferenceError(
                "dense_cloud_scene_extent_invalid",
                "The accepted scene extent is not a finite increasing projected bounding box",
            )
        extent_padding_m = 0.0
        containment_source = "accepted_dense_crop"
    else:
        gx0, gy0, gx1, gy1 = (float(value) for value in gps_footprint)
        survey_span = max(abs(gx1 - gx0), abs(gy1 - gy0), 1.0)
        extent_padding_m = max(30.0, 4.0 * max(0.0, float(expected_accuracy_m)), 0.05 * survey_span)
        allowed_extent = [
            min(gx0, gx1) - extent_padding_m,
            min(gy0, gy1) - extent_padding_m,
            max(gx0, gx1) + extent_padding_m,
            max(gy0, gy1) + extent_padding_m,
        ]
        containment_source = "buffered_gps_footprint"
    extent_tolerance_m = max(0.05, max(scales) * 2.0)
    if (
        extent[0] < allowed_extent[0] - extent_tolerance_m
        or extent[1] < allowed_extent[1] - extent_tolerance_m
        or extent[2] > allowed_extent[2] + extent_tolerance_m
        or extent[3] > allowed_extent[3] + extent_tolerance_m
    ):
        raise georeference.GeoreferenceError(
            "dense_cloud_extent_excessive",
            "Dense-cloud bounds extend implausibly beyond the buffered GPS survey footprint",
            {
                "dense_extent": extent,
                "allowed_extent": allowed_extent,
                "padding_m": extent_padding_m,
            },
        )
    return {
        "status": "passed",
        "point_count": count,
        "structural_support": {
            "status": "passed",
            "minimum_point_count": minimum_point_count,
        },
        "epsg": int(epsg),
        "bounds": {"extent": extent, "z_range": z_range},
        "scale_xyz_m": scales,
        "compressed": bool(metadata.get("compressed")),
        "gps_footprint_overlap": footprint,
        "extent_containment": {
            "status": "passed",
            "source": containment_source,
            "allowed_extent": allowed_extent,
            "padding_m": extent_padding_m,
        },
    }


def _validate_global_dense(
    pdal: str,
    cloud: Path,
    *,
    epsg: int,
    gps_footprint: Sequence[float],
    expected_accuracy_m: float,
    allowed_scene_extent: Sequence[float] | None = None,
    minimum_point_count: int = 1,
) -> dict[str, Any]:
    command = guarded_run(
        _env_run(pdal, "info", "--summary", str(cloud)),
        capture_output=True,
        text=True,
        env=_base_env(),
        check=True,
        timeout=120,
    )
    try:
        document = json.loads(command.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        from . import georeference

        raise georeference.GeoreferenceError(
            "dense_cloud_metadata_invalid",
            "PDAL returned invalid JSON for the global dense cloud",
        ) from exc
    return _validate_dense_cloud_summary(
        document,
        epsg=epsg,
        gps_footprint=gps_footprint,
        expected_accuracy_m=expected_accuracy_m,
        allowed_scene_extent=allowed_scene_extent,
        minimum_point_count=minimum_point_count,
    )


def _global_georeference_preflight(
    image_paths: Sequence[Path],
    evidence_path: Path,
):
    """Reject structurally unusable GPS metadata before starting GPU work."""

    from . import georeference

    fixes, issues = georeference.extract_geofixes(image_paths)
    document: dict[str, Any] = {
        "schema": "dronestrata.georeference-preflight/v1",
        "ok": False,
        "status": "failed",
        "source_image_count": len(image_paths),
        "complete_3d_fix_count": len(fixes),
        "minimum_3d_fix_count": georeference.MIN_CONTROL_COUNT,
        "extraction_issues": issues,
    }
    try:
        if len(fixes) < georeference.MIN_CONTROL_COUNT:
            raise georeference.GeoreferenceError(
                "insufficient_3d_gps_controls",
                (
                    "At least "
                    f"{georeference.MIN_CONTROL_COUNT} photos with latitude, longitude, and absolute altitude "
                    "are required for global 3D alignment"
                ),
                {
                    "source_image_count": len(image_paths),
                    "complete_3d_fix_count": len(fixes),
                    "minimum_3d_fix_count": georeference.MIN_CONTROL_COUNT,
                },
            )
        crs = georeference.choose_utm_crs(fixes)
        document.update({
            "ok": True,
            "status": "passed",
            "candidate_crs": {
                "epsg": crs.epsg,
                "zone": crs.zone,
                "hemisphere": crs.hemisphere,
            },
        })
    except georeference.GeoreferenceError as exc:
        document["failure"] = exc.to_json()
        _write_json_atomic(evidence_path, document)
        raise
    _write_json_atomic(evidence_path, document)
    return fixes, crs, issues


def _write_json_atomic(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.chmod(0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


_POST_DENSE_REQUIRED_TARGETS = {
    "dense/fused.ply",
    "model_txt/cameras.txt",
    "model_txt/images.txt",
    "model_txt/points3D.txt",
    "geo/cameras.bin",
    "geo/images.bin",
    "geo/points3D.bin",
    "QA/dense_fusion.json",
    "QA/dense_crop.json",
    "QA/registration.json",
    "QA/georeference.json",
    "QA/sparse_frame.json",
    ".staging/SparseModel/cameras.bin",
    ".staging/SparseModel/images.bin",
    ".staging/SparseModel/points3D.bin",
    ".staging/DenseCloud.laz",
    ".staging/DenseCloud.validation.json",
}
_POST_DENSE_ACQUISITION_TARGETS = {
    "dense/fused.ply.vis",
    "dense/stereo/fusion.cfg",
    "QA/acquisition_manifest.json",
    "QA/acquisition_binding.json",
    "QA/acquisition_levels.json",
    "QA/acquisition_orchestration.json",
}
_POST_DENSE_RETAINED_STAGES = (
    "match_photos",
    "calibrate_camera",
    "solve_cameras",
    "merge_alignment",
    "refine_alignment",
    "georeference",
    "dense_stereo_reconstruction",
)
_POST_DENSE_CHECKPOINT_STAGES = (
    "checkpoint_integrity_verification",
    "checkpoint_materialization",
    "checkpoint_recommit",
)
_POST_DENSE_RASTER_STAGES = (
    "dense_cloud_crop_and_outlier_filtering",
    "dsm_rasterization",
    "orthomosaic_generation",
    "product_qa_and_validation",
)
_POST_DENSE_PENDING_STAGES = _POST_DENSE_CHECKPOINT_STAGES + _POST_DENSE_RASTER_STAGES
_CheckpointProgressCallback = Callable[[Mapping[str, Any]], None]


def _checkpoint_cache_summary(document: Mapping[str, Any]) -> dict[str, Any]:
    artifacts = document.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise CheckpointValidationError("checkpoint_artifacts_invalid", "The saved surface artifact list is invalid.")
    artifact_bytes = 0
    targets: list[str] = []
    for item in artifacts:
        if not isinstance(item, Mapping) or not isinstance(item.get("target"), str):
            raise CheckpointValidationError("checkpoint_artifacts_invalid", "The saved surface artifact list is invalid.")
        try:
            size = int(item.get("size_bytes"))
        except (TypeError, ValueError) as exc:
            raise CheckpointValidationError("checkpoint_artifacts_invalid", "A saved surface size is invalid.") from exc
        if size < 0:
            raise CheckpointValidationError("checkpoint_artifacts_invalid", "A saved surface size is invalid.")
        artifact_bytes += size
        targets.append(str(item["target"]))
    return {
        "status": "hit",
        "hit": True,
        "kind": "post_dense_checkpoint",
        "checkpoint_id": str(document.get("checkpoint_id") or ""),
        "checkpoint_stage": "post_dense",
        "artifact_count": len(targets),
        "artifact_bytes": int(artifact_bytes),
        "artifacts": sorted(targets),
        "retained_stages": list(_POST_DENSE_RETAINED_STAGES),
        "retained_products": {
            "georeferenced_camera_solution": "content_bound_checkpoint",
            "fused_dense_surface": "content_bound_checkpoint",
            "patchmatch_depth_products": "not_stored_in_surface_checkpoint",
        },
        "pending_stages": list(_POST_DENSE_PENDING_STAGES),
        "full_reconstruction_required": False,
    }


def _emit_checkpoint_progress(
    callback: _CheckpointProgressCallback | None,
    *,
    completed: int,
    total: int,
    current_item: str,
    subphase: str,
) -> None:
    if callback is None:
        return
    callback({
        "completed_units": int(completed),
        "total_units": int(total),
        "unit": "saved artifacts",
        "current_item": str(current_item),
        "subphase": str(subphase),
    })


def _checkpoint_operation_updates(
    operation: Callable[[_CheckpointProgressCallback], Any],
    *,
    status: str,
    operation_name: str,
    stage: str,
    run_dir: Path,
    cache: Mapping[str, Any],
) -> Iterator[dict[str, Any]]:
    """Keep checkpoint I/O off the progress-yielding thread without changing its checks."""

    events: queue.Queue[tuple[str, object]] = queue.Queue()

    def report(progress: Mapping[str, Any]) -> None:
        events.put(("progress", dict(progress)))

    def work() -> None:
        try:
            result = operation(report)
        except BaseException as exc:  # Propagate the original typed failure on the consumer thread.
            events.put(("error", exc))
        else:
            events.put(("result", result))

    worker = threading.Thread(target=work, name=f"dronestrata-{operation_name}", daemon=True)
    worker.start()
    while True:
        kind, payload = events.get()
        if kind == "progress":
            progress = dict(payload) if isinstance(payload, Mapping) else {}
            current_item = str(progress.get("current_item") or "saved surface")
            yield {
                "status": status,
                "stage": stage,
                "running": True,
                "run_dir": str(run_dir),
                "cache_hit": True,
                "cache": dict(cache),
                "checkpoint_id": cache.get("checkpoint_id"),
                "checkpoint_bytes": cache.get("artifact_bytes"),
                "checkpoint_artifacts": cache.get("artifact_count"),
                "retained_stages": list(cache.get("retained_stages") or []),
                "pending_stages": list(cache.get("pending_stages") or []),
                "checkpoint": {
                    "checkpoint_id": cache.get("checkpoint_id"),
                    "operation": operation_name,
                    "status": "running",
                },
                **progress,
                "log": f"{status}: {current_item}.",
            }
            continue
        worker.join()
        if kind == "error":
            if isinstance(payload, BaseException):
                raise payload
            raise RuntimeError(f"Checkpoint {operation_name} failed without an exception payload")
        return payload


def _safe_checkpoint_relative(value: object, *, field: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise CheckpointValidationError("checkpoint_manifest_invalid", f"Checkpoint {field} is invalid.")
    relative = Path(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise CheckpointValidationError("checkpoint_path_unsafe", f"Checkpoint {field} escapes its saved surface.")
    return relative


def _post_dense_checkpoint_sources(run_dir: Path) -> list[tuple[str, Path]]:
    """Enumerate the immutable files needed to restart immediately before rasterization."""

    exact = set(_POST_DENSE_REQUIRED_TARGETS)
    for optional in (
        "dense/fused.ply.vis",
        "dense/stereo/fusion.cfg",
        "QA/georeference_preflight.json",
        "QA/dense_cloud.json",
        "QA/transform_working.txt",
        "QA/transform_global.txt",
        "QA/acquisition_manifest.json",
        "QA/acquisition_binding.json",
        "QA/acquisition_levels.json",
        "QA/acquisition_orchestration.json",
        "QA/acquisition_pairs.txt",
        "QA/acquisition_scaffold.txt",
    ):
        if (run_dir / optional).is_file():
            exact.add(optional)
    sparse_root = run_dir / ".staging" / "SparseModel"
    if sparse_root.is_dir():
        exact.update(
            path.relative_to(run_dir).as_posix()
            for path in sparse_root.rglob("*")
            if path.is_file() and not path.is_symlink()
        )
    missing = sorted(target for target in _POST_DENSE_REQUIRED_TARGETS if not (run_dir / target).is_file())
    if missing:
        raise CheckpointValidationError(
            "checkpoint_source_incomplete",
            "The dense surface completed without all globally referenced checkpoint evidence: " + ", ".join(missing),
        )
    return [(target, run_dir / target) for target in sorted(exact)]


def _create_post_dense_checkpoint(
    run_dir: Path,
    *,
    dataset_digest: str,
    upstream_config: Mapping[str, Any],
    stop_event: threading.Event | None = None,
    progress_callback: _CheckpointProgressCallback | None = None,
    checkpoint_directory: Path | None = None,
) -> dict[str, Any]:
    """Commit a future-only, content-addressed checkpoint after dense QA passes."""

    if not bool(upstream_config.get("require_utm")):
        raise CheckpointValidationError(
            "checkpoint_requires_global_frame",
            "Post-dense resume is enabled only after an accepted global UTM frame exists.",
        )
    checkpoint_path = (
        Path(checkpoint_directory) / "checkpoint.json"
        if checkpoint_directory is not None else _checkpoint_path(run_dir)
    )
    if checkpoint_path.exists():
        raise CheckpointValidationError("checkpoint_already_exists", "Refusing to replace an existing saved surface checkpoint.")
    checkpoint_parent = checkpoint_path.parent.parent
    checkpoint_parent.mkdir(parents=True, exist_ok=True)
    temporary_root = checkpoint_parent / f".post_dense.tmp-{uuid.uuid4().hex[:10]}"
    assets_root = temporary_root / "assets"
    artifacts: list[dict[str, Any]] = []
    try:
        sources = _post_dense_checkpoint_sources(run_dir)
        if upstream_config.get("acquisition_manifest_sha256"):
            source_targets = {target for target, _source in sources}
            missing_acquisition = sorted(_POST_DENSE_ACQUISITION_TARGETS - source_targets)
            if missing_acquisition:
                raise CheckpointValidationError(
                    "checkpoint_acquisition_evidence_incomplete",
                    "Hierarchical saved surface is missing acquisition evidence: "
                    + ", ".join(missing_acquisition),
                )
        total_sources = len(sources)
        for index, (target, source) in enumerate(sources):
            _emit_checkpoint_progress(
                progress_callback,
                completed=index,
                total=total_sources,
                current_item=target,
                subphase="checkpoint_recommit",
            )
            destination = assets_root / target
            destination.parent.mkdir(parents=True, exist_ok=True)
            size, digest = _install_independent_checkpoint_file(
                source,
                destination,
                stop_event=stop_event,
            )
            artifacts.append({
                "path": f"assets/{target}",
                "target": target,
                "size_bytes": int(size),
                "sha256": digest,
            })
        config = dict(upstream_config)
        code_provenance = _read_run_code_provenance(run_dir) or _capture_code_provenance(stop_event=stop_event)
        identity_payload = {
            "dataset_digest": str(dataset_digest),
            "upstream_config_sha256": _checkpoint_config_digest(config),
            "code_provenance_sha256": code_provenance.get("evidence_sha256"),
            "artifacts": artifacts,
        }
        checkpoint_id = "post-dense-" + hashlib.sha256(
            json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:20]
        document: dict[str, Any] = {
            "schema": POST_DENSE_CHECKPOINT_SCHEMA,
            "status": "ready",
            "stage": "post_dense",
            "compatibility": POST_DENSE_CHECKPOINT_COMPATIBILITY,
            "checkpoint_id": checkpoint_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "dataset_digest": str(dataset_digest),
            "upstream_config": config,
            "upstream_config_sha256": _checkpoint_config_digest(config),
            "code_provenance": code_provenance,
            "artifacts": artifacts,
        }
        document["content_sha256"] = post_dense_checkpoint_content_digest(document)
        document["manifest_sha256"] = _checkpoint_document_digest(document)
        _write_json_atomic(temporary_root / "checkpoint.json", document)
        os.replace(temporary_root, checkpoint_path.parent)
        _emit_checkpoint_progress(
            progress_callback,
            completed=total_sources,
            total=total_sources,
            current_item="New checkpoint committed",
            subphase="checkpoint_recommit",
        )
        return document
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root, ignore_errors=True)


def validate_post_dense_checkpoint(
    source_run_dir: str | Path,
    *,
    expected_dataset_digest: str,
    expected_upstream_config: Mapping[str, Any],
    verify_files: bool = True,
    stop_event: threading.Event | None = None,
    progress_callback: _CheckpointProgressCallback | None = None,
) -> dict[str, Any]:
    """Validate identity, compatibility, paths, hashes, and semantic QA evidence."""

    checkpoint_path = _checkpoint_path(source_run_dir)
    try:
        document = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CheckpointValidationError(
            "checkpoint_missing",
            "This run predates verified saved-surface checkpoints. Rebuild from the source photos.",
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointValidationError("checkpoint_manifest_invalid", "The saved surface manifest cannot be decoded.") from exc
    if not isinstance(document, dict):
        raise CheckpointValidationError("checkpoint_manifest_invalid", "The saved surface manifest is not an object.")
    if document.get("schema") != POST_DENSE_CHECKPOINT_SCHEMA:
        raise CheckpointValidationError("checkpoint_schema_unsupported", "The saved surface uses an unsupported checkpoint schema.")
    if document.get("compatibility") != POST_DENSE_CHECKPOINT_COMPATIBILITY:
        raise CheckpointValidationError(
            "checkpoint_pipeline_changed",
            "The reconstruction implementation changed since this surface was saved. Rebuild from photos to avoid mixing algorithms.",
        )
    if document.get("status") != "ready" or document.get("stage") != "post_dense":
        raise CheckpointValidationError("checkpoint_not_ready", "The selected run never committed a complete dense surface.")
    if document.get("manifest_sha256") != _checkpoint_document_digest(document):
        raise CheckpointValidationError("checkpoint_manifest_changed", "The saved surface manifest failed its integrity check.")
    if document.get("dataset_digest") != str(expected_dataset_digest):
        raise CheckpointValidationError("checkpoint_dataset_changed", "The source photos no longer match the saved dense surface.")
    expected_config = dict(expected_upstream_config)
    if document.get("upstream_config") != expected_config:
        raise CheckpointValidationError(
            "checkpoint_settings_changed",
            "An alignment or dense-surface setting changed. Use Rebuild from photos for these settings.",
        )
    if document.get("upstream_config_sha256") != _checkpoint_config_digest(expected_config):
        raise CheckpointValidationError("checkpoint_config_invalid", "The saved reconstruction settings failed their integrity check.")
    content_digest = post_dense_checkpoint_content_digest(document)
    if document.get("content_sha256") not in {None, content_digest}:
        raise CheckpointValidationError("checkpoint_content_invalid", "The saved reconstruction content identity is invalid.")
    code_provenance = document.get("code_provenance")
    if code_provenance is not None and (
        not isinstance(code_provenance, Mapping)
        or code_provenance.get("schema") != CODE_PROVENANCE_SCHEMA
        or code_provenance.get("evidence_sha256") != _code_provenance_digest(code_provenance)
    ):
        raise CheckpointValidationError("checkpoint_provenance_invalid", "The saved surface code provenance is invalid.")
    artifacts = document.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts or len(artifacts) > 256:
        raise CheckpointValidationError("checkpoint_artifacts_invalid", "The saved surface artifact list is invalid.")
    checkpoint_root = checkpoint_path.parent.resolve(strict=False)
    validated: dict[str, Path] = {}
    total_artifacts = len(artifacts)
    for index, item in enumerate(artifacts):
        if not isinstance(item, dict):
            raise CheckpointValidationError("checkpoint_artifacts_invalid", "The saved surface artifact list is invalid.")
        target = _safe_checkpoint_relative(item.get("target"), field="target")
        relative = _safe_checkpoint_relative(item.get("path"), field="path")
        target_text = target.as_posix()
        _emit_checkpoint_progress(
            progress_callback,
            completed=index,
            total=total_artifacts,
            current_item=target_text,
            subphase="checkpoint_verify",
        )
        if relative.as_posix() != f"assets/{target_text}" or target_text in validated:
            raise CheckpointValidationError("checkpoint_artifacts_invalid", "The saved surface contains duplicate or remapped artifacts.")
        raw_candidate = checkpoint_root / relative
        if raw_candidate.is_symlink():
            raise CheckpointValidationError("checkpoint_artifact_unsafe", f"Saved surface file is not a regular file: {target_text}")
        candidate = raw_candidate.resolve(strict=False)
        try:
            candidate.relative_to(checkpoint_root)
            stat = candidate.stat()
        except (OSError, ValueError) as exc:
            raise CheckpointValidationError("checkpoint_artifact_missing", f"Saved surface file is missing: {target_text}") from exc
        if not candidate.is_file() or candidate.is_symlink():
            raise CheckpointValidationError("checkpoint_artifact_unsafe", f"Saved surface file is not a regular file: {target_text}")
        if stat.st_size != item.get("size_bytes"):
            raise CheckpointValidationError("checkpoint_artifact_changed", f"Saved surface file size changed: {target_text}")
        digest = item.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise CheckpointValidationError("checkpoint_artifacts_invalid", f"Saved surface hash is invalid: {target_text}")
        if verify_files and _checkpoint_file_digest(candidate, stop_event) != digest:
            raise CheckpointValidationError("checkpoint_artifact_changed", f"Saved surface file failed its hash check: {target_text}")
        validated[target_text] = candidate
    missing = sorted(_POST_DENSE_REQUIRED_TARGETS - set(validated))
    if missing:
        raise CheckpointValidationError("checkpoint_artifact_missing", "Saved surface is incomplete: " + ", ".join(missing))

    def evidence(target: str) -> dict[str, Any]:
        try:
            value = json.loads(validated[target].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointValidationError("checkpoint_evidence_invalid", f"Saved evidence cannot be decoded: {target}") from exc
        if not isinstance(value, dict):
            raise CheckpointValidationError("checkpoint_evidence_invalid", f"Saved evidence is invalid: {target}")
        return value

    georef = evidence("QA/georeference.json")
    dense_fusion = evidence("QA/dense_fusion.json")
    sparse_frame = evidence("QA/sparse_frame.json")
    global_dense = evidence(".staging/DenseCloud.validation.json")
    if not georef.get("ok") or not georef.get("accepted") or georef.get("dataset_digest") != expected_dataset_digest:
        raise CheckpointValidationError("checkpoint_georeference_invalid", "The saved surface has no accepted dataset-bound global frame.")
    if not dense_fusion.get("accepted") or dense_fusion.get("status") != "passed":
        raise CheckpointValidationError("checkpoint_dense_invalid", "The saved dense fusion did not pass structural validation.")
    dense_support = global_dense.get("structural_support")
    try:
        global_dense_count = int(global_dense.get("point_count"))
        minimum_dense_count = int(dense_support.get("minimum_point_count"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise CheckpointValidationError(
            "checkpoint_global_frame_invalid",
            "The saved dense-cloud structural evidence is incomplete.",
        ) from exc
    if (
        sparse_frame.get("status") != "passed"
        or global_dense.get("status") != "passed"
        or not isinstance(dense_support, Mapping)
        or dense_support.get("status") != "passed"
        or global_dense_count < minimum_dense_count
        or minimum_dense_count < 1
    ):
        raise CheckpointValidationError("checkpoint_global_frame_invalid", "The saved sparse or dense global frame did not pass validation.")
    _emit_checkpoint_progress(
        progress_callback,
        completed=total_artifacts,
        total=total_artifacts,
        current_item="Integrity and QA verified",
        subphase="checkpoint_verify",
    )
    return {
        "document": document,
        "checkpoint_content_sha256": content_digest,
        "checkpoint_path": checkpoint_path,
        "artifacts": validated,
    }


def estimate_post_dense_resume_storage(
    validation: Mapping[str, Any],
    *,
    ortho_resolution_m: float,
) -> dict[str, Any]:
    """Estimate restore, raster scratch, candidates, and checkpoint headroom."""

    resolution = float(ortho_resolution_m)
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Orthomosaic resolution must be positive for resume storage planning")
    document = validation.get("document")
    artifacts = validation.get("artifacts")
    if not isinstance(document, Mapping) or not isinstance(artifacts, Mapping):
        raise CheckpointValidationError("checkpoint_artifacts_invalid", "The validated surface has no storage metadata.")
    manifest_artifacts = document.get("artifacts")
    if not isinstance(manifest_artifacts, list):
        raise CheckpointValidationError("checkpoint_artifacts_invalid", "The saved surface artifact list is invalid.")
    artifact_bytes = 0
    manifest_by_target: dict[str, Mapping[str, Any]] = {}
    for item in manifest_artifacts:
        if not isinstance(item, Mapping):
            raise CheckpointValidationError("checkpoint_artifacts_invalid", "The saved surface artifact list is invalid.")
        try:
            size = int(item.get("size_bytes"))
        except (TypeError, ValueError) as exc:
            raise CheckpointValidationError("checkpoint_artifacts_invalid", "A saved surface size is invalid.") from exc
        if size < 0:
            raise CheckpointValidationError("checkpoint_artifacts_invalid", "A saved surface size is invalid.")
        artifact_bytes += size
        target = item.get("target")
        if isinstance(target, str):
            manifest_by_target[target] = item

    width = height = pixel_count = None
    crop_path = artifacts.get("QA/dense_crop.json")
    if crop_path is not None:
        try:
            crop_item = manifest_by_target.get("QA/dense_crop.json")
            if not isinstance(crop_item, Mapping):
                raise ValueError("crop metadata is absent")
            crop_file = Path(crop_path)
            if (
                crop_file.stat().st_size != int(crop_item.get("size_bytes"))
                or _checkpoint_file_digest(crop_file) != str(crop_item.get("sha256"))
            ):
                raise ValueError("crop metadata failed its checkpoint hash")
            crop = json.loads(crop_file.read_text(encoding="utf-8"))
            bounds = crop.get("bounds_local") if isinstance(crop, Mapping) else None
            x_bounds = bounds.get("x") if isinstance(bounds, Mapping) else None
            y_bounds = bounds.get("y") if isinstance(bounds, Mapping) else None
            if (
                isinstance(x_bounds, Sequence)
                and not isinstance(x_bounds, (str, bytes))
                and isinstance(y_bounds, Sequence)
                and not isinstance(y_bounds, (str, bytes))
                and len(x_bounds) == 2
                and len(y_bounds) == 2
            ):
                span_x = float(x_bounds[1]) - float(x_bounds[0])
                span_y = float(y_bounds[1]) - float(y_bounds[0])
                if math.isfinite(span_x) and math.isfinite(span_y) and span_x > 0 and span_y > 0:
                    width = max(1, int(math.ceil(span_x / resolution)))
                    height = max(1, int(math.ceil(span_y / resolution)))
                    pixel_count = width * height
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            width = height = pixel_count = None

    # A resume may allocate two separate-inode copies: checkpoint -> working
    # files, then working files -> the new immutable checkpoint. Reflinks avoid
    # physical duplication when supported, but capacity planning cannot assume it.
    restore_and_checkpoint_bytes = artifact_bytes * 2
    if pixel_count is not None:
        from .orthorectify import estimate_tiled_scratch_bytes

        scratch_bytes = estimate_tiled_scratch_bytes(width, height, "wta-consensus")
        # Raw/filled DSMs, orthomosaic candidates, debug rasters, and atomic
        # publication can coexist briefly. Use an uncompressed upper bound.
        output_and_intermediate_bytes = pixel_count * 32
    else:
        # Older-but-compatible evidence may lack explicit crop bounds. Tie the
        # fallback to the actual dense assets instead of an unrelated fixed size.
        scratch_bytes = max(2 * _GIB, artifact_bytes * 3)
        output_and_intermediate_bytes = max(_GIB, artifact_bytes)
    subtotal = restore_and_checkpoint_bytes + scratch_bytes + output_and_intermediate_bytes
    headroom_bytes = max(_GIB, int(math.ceil(subtotal * 0.20)))
    required_bytes = subtotal + headroom_bytes
    return {
        "required_bytes": int(required_bytes),
        "artifact_bytes": int(artifact_bytes),
        "restore_and_checkpoint_bytes": int(restore_and_checkpoint_bytes),
        "scratch_bytes": int(scratch_bytes),
        "output_and_intermediate_bytes": int(output_and_intermediate_bytes),
        "headroom_bytes": int(headroom_bytes),
        "ortho_resolution_m": resolution,
        "canvas_px": [width, height] if width is not None and height is not None else None,
        "canvas_estimate_available": pixel_count is not None,
    }


def _materialize_post_dense_checkpoint(
    run_dir: Path,
    validation: Mapping[str, Any],
    *,
    stop_event: threading.Event | None = None,
    progress_callback: _CheckpointProgressCallback | None = None,
) -> None:
    artifacts = validation.get("artifacts")
    document = validation.get("document")
    manifest_artifacts = document.get("artifacts") if isinstance(document, Mapping) else None
    if not isinstance(artifacts, Mapping) or not isinstance(manifest_artifacts, list):
        raise CheckpointValidationError("checkpoint_artifacts_invalid", "The validated surface has no reusable artifacts.")
    expected = {
        str(item.get("target")): item
        for item in manifest_artifacts
        if isinstance(item, Mapping) and isinstance(item.get("target"), str)
    }
    created: list[Path] = []
    try:
        total_artifacts = len(artifacts)
        for index, (target_text, source_value) in enumerate(artifacts.items()):
            _emit_checkpoint_progress(
                progress_callback,
                completed=index,
                total=total_artifacts,
                current_item=str(target_text),
                subphase="checkpoint_materialize",
            )
            target = _safe_checkpoint_relative(target_text, field="target")
            source = Path(source_value)
            destination = run_dir / target
            item = expected.get(str(target_text))
            if not isinstance(item, Mapping):
                raise CheckpointValidationError("checkpoint_artifacts_invalid", f"Saved surface metadata is missing: {target_text}")
            if destination.exists() or destination.is_symlink():
                raise CheckpointValidationError("checkpoint_restore_collision", f"Resume destination already exists: {target_text}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            _install_independent_checkpoint_file(
                source,
                destination,
                stop_event=stop_event,
                expected_size=int(item.get("size_bytes")),
                expected_digest=str(item.get("sha256")),
            )
            created.append(destination)
        _emit_checkpoint_progress(
            progress_callback,
            completed=total_artifacts,
            total=total_artifacts,
            current_item="Saved artifacts restored",
            subphase="checkpoint_materialize",
        )
    except BaseException:
        for destination in reversed(created):
            destination.unlink(missing_ok=True)
        raise


def _solve_global_frame(
    model_txt: Path,
    images_dir: Path,
    registered_names: set[str],
    *,
    gdal_bin: str,
    env: Mapping[str, str],
    source_fixes: Sequence[Any] | None = None,
):
    """Build the accepted centered UTM Sim(3), or raise a structural error."""

    from . import georeference

    centers = georeference.parse_colmap_camera_centers(model_txt / "images.txt")
    image_paths: list[Path] = []
    for name in sorted(registered_names):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise georeference.GeoreferenceError(
                "unsafe_image_name",
                f"COLMAP registered an unsafe image path: {name}",
            )
        path = images_dir / relative
        if path.is_file() and name in centers:
            image_paths.append(path)
    if source_fixes is None:
        fixes, extraction_issues = georeference.extract_geofixes(image_paths)
    else:
        eligible_names = {path.name for path in image_paths}
        fixes = [fix for fix in source_fixes if fix.name in eligible_names]
        extraction_issues = []
    crs, projected = georeference.project_fixes_to_utm(
        fixes,
        gdal_bin=gdal_bin,
        env=dict(env),
    )
    controls = georeference.build_geolocation_controls(centers, projected)
    solution = georeference.estimate_similarity_3d(controls)
    centered = georeference.center_georeference(solution)
    if centered.crs.epsg != crs.epsg:
        raise georeference.GeoreferenceError(
            "crs_mismatch",
            "The fitted transform and projected GPS controls disagree on the UTM CRS",
            {"solution_epsg": centered.crs.epsg, "controls_epsg": crs.epsg},
        )
    return centered, projected, extraction_issues


def _write_failed_georeference(path: Path, error: BaseException, issues: list[dict[str, Any]]) -> None:
    """Persist why a global frame was rejected before expensive dense processing."""

    detail = error.to_json() if callable(getattr(error, "to_json", None)) else {
        "code": "georeference_failed",
        "message": str(error),
    }
    document = {
        "schema": "dronestrata.georeference/v1",
        "ok": False,
        "accepted": False,
        "status": "failed",
        "failure": detail,
        "extraction_issues": list(issues),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_global_raster_footprint(georef_manifest: Path, stats_path: Path) -> dict[str, Any]:
    """Bind the generated raster extent back to the accepted GPS control footprint."""

    from . import georeference

    try:
        report = json.loads(georef_manifest.read_text(encoding="utf-8"))
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        extent = stats["extent"]
        epsg = int(report["epsg"])
        expected_accuracy = float(report["expected_horizontal_accuracy_m"])
        gps_footprint = report["projected_gps_footprint"]
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise georeference.GeoreferenceError(
            "raster_footprint_evidence_missing",
            "The global raster footprint could not be verified from run evidence",
        ) from exc
    if stats.get("coordinate_frame") != "global_utm" or int((stats.get("crs") or {}).get("epsg", -1)) != epsg:
        raise georeference.GeoreferenceError(
            "raster_coordinate_frame_mismatch",
            "Orthorectification did not report the accepted global UTM frame",
            {"stats_coordinate_frame": stats.get("coordinate_frame"), "stats_crs": stats.get("crs")},
        )
    validation = georeference.validate_global_footprint(
        extent,
        gps_footprint,
        epsg=epsg,
        expected_accuracy_m=expected_accuracy,
    )
    report.setdefault("validation", {})["gps_footprint_overlap"] = validation
    if validation.get("status") != "passed":
        report.update({"ok": False, "accepted": False, "status": "failed"})
    temporary = georef_manifest.with_name(f".{georef_manifest.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, georef_manifest)
    finally:
        temporary.unlink(missing_ok=True)
    if validation.get("status") != "passed":
        raise georeference.GeoreferenceError(
            "raster_footprint_mismatch",
            "The generated raster does not overlap the plausible UTM GPS footprint",
            validation,
        )
    return report


def _override_enabled(overrides: Mapping[str, object] | None, code: str) -> bool:
    value = (overrides or {}).get(code)
    if value is None:
        value = (overrides or {}).get("*")
    return value is True or (isinstance(value, str) and value.lower() in {"1", "true", "yes"})


def _quarantine_staging(run_dir: Path, reason: str) -> Path | None:
    staging = run_dir / ".staging"
    if not staging.is_dir():
        return None
    try:
        from .product_contract import quarantine_artifacts

        return quarantine_artifacts(staging, run_dir / "quarantine", reason=reason)
    except Exception:
        destination = run_dir / "quarantine" / f"{reason}-{uuid.uuid4().hex[:8]}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(destination))
        return destination


def _attach_regression_candidate_preservation(
    failure: Mapping[str, Any],
    quarantine_path: Path | None,
) -> dict[str, Any]:
    """Point a regression rejection at the candidate retained by run cleanup."""
    result = dict(failure)
    if str(result.get("category") or "") != "regression":
        return result
    evidence = dict(result.get("evidence") or {})
    evidence["candidate_preserved"] = quarantine_path is not None and quarantine_path.is_dir()
    evidence["candidate_quarantine_path"] = str(quarantine_path) if quarantine_path is not None else None
    if quarantine_path is not None and quarantine_path.is_dir():
        original_artifacts = evidence.get("candidate_artifacts")
        original_artifacts = dict(original_artifacts) if isinstance(original_artifacts, Mapping) else {}
        ortho_name = Path(str(original_artifacts.get("orthomosaic") or "Orthomosaic.tif")).name
        dsm_name = Path(str(original_artifacts.get("dsm") or "dsm.tif")).name
        evidence["candidate_artifacts"] = {
            "orthomosaic": str(quarantine_path / ortho_name),
            "dsm": str(quarantine_path / dsm_name),
        }
    result["evidence"] = evidence
    return result


def _qa_failures_from_run(run_dir: Path) -> list[dict[str, Any]]:
    for path in (run_dir / "ortho_debug" / "stats.json", run_dir / "QA" / "registration.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        failures = data.get("validation_failures")
        if isinstance(failures, list):
            return [dict(item) for item in failures if isinstance(item, dict)]
    return []


def _orthorectify_failure_from_sidecar(
    path: Path,
    process_failure: ExternalProcessFailure,
) -> dict[str, Any] | None:
    """Validate and enrich the orthorectifier's terminal stage contract."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(document, dict):
        return None
    if (
        document.get("schema") != "dronestrata.stage-result/v1"
        or document.get("component") != "orthorectify"
        or document.get("stage") != "build_orthomosaic"
    ):
        return None
    try:
        sidecar_exit = int(document.get("exit_code"))
    except (TypeError, ValueError):
        return None
    if sidecar_exit != process_failure.exit_code or sidecar_exit == 0:
        return None
    evidence = document.get("evidence")
    evidence = dict(evidence) if isinstance(evidence, Mapping) else {}
    evidence.update({
        "process_exit_code": process_failure.exit_code,
        "output_tail": list(process_failure.output_tail),
        "stage_result_path": str(path),
    })
    if process_failure.process_log is not None:
        evidence["process_log_path"] = str(process_failure.process_log)
    return {
        **document,
        "schema": "dronestrata.pipeline-failure/v1",
        "message": str(document.get("summary") or process_failure),
        "evidence": evidence,
    }


def _enrich_surface_support_failure(
    run_dir: Path,
    failure: Mapping[str, Any],
) -> dict[str, Any]:
    """Join an ortho support rejection to the camera/dense evidence that caused it."""
    result = dict(failure)
    if str(result.get("code") or "") != "ortho.dsm_support":
        return result

    upstream: dict[str, Any] = {}
    for key, relative in (
        ("dense_mvs", Path("QA") / "dense_mvs_preflight.json"),
        ("dense_fusion", Path("QA") / "dense_fusion.json"),
        ("dense_filter", Path("QA") / "dense_filter.json"),
        ("learned_recovery", Path("QA") / "aliked_recovery.json"),
    ):
        try:
            document = json.loads((run_dir / relative).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(document, Mapping):
            upstream[key] = dict(document)

    evidence = dict(result.get("evidence") or {})
    evidence["upstream_reconstruction"] = upstream
    recovery_trace = _read_json_mapping(run_dir / "QA" / "dense_surface_recovery.json")
    saved_depth_source = _read_json_mapping(run_dir / "QA" / "saved_depth_recovery_source.json")
    software_recovery_state = "unavailable"
    if recovery_trace is None:
        source_audit = (
            saved_depth_source.get("depth_product_audit")
            if isinstance(saved_depth_source, Mapping)
            and saved_depth_source.get("status") == "passed"
            else None
        )
        if isinstance(source_audit, Mapping):
            depth_audit = dict(source_audit)
            recovery_source = "verified_external_workspace"
        else:
            try:
                from .dense_support import audit_depth_products

                registered_images = _model_image_count(
                    run_dir / "geo" if (run_dir / "geo" / "images.bin").is_file() else run_dir / "dense" / "sparse"
                )
                depth_audit = audit_depth_products(
                    run_dir / "dense" / "stereo" / "depth_maps",
                    registered_images=registered_images,
                )
                _write_json_atomic(run_dir / "QA" / "depth_product_integrity.json", depth_audit)
                recovery_source = "current_run_workspace"
            except (OSError, ValueError):
                depth_audit = None
                recovery_source = None
        if isinstance(depth_audit, Mapping):
            eligible = bool(depth_audit.get("fusion_only_recovery_eligible"))
            software_recovery_state = "available" if eligible else "unavailable"
            evidence["saved_depth_recovery"] = {
                "eligible": eligible,
                "source": recovery_source,
                "photometric_view_count": depth_audit.get("photometric_view_count"),
                "paired_view_count": depth_audit.get("paired_view_count"),
                "geometric_valid_fraction_median": (
                    (depth_audit.get("geometric_valid_fraction") or {}).get("median")
                ),
                "photometric_valid_fraction_median": (
                    (depth_audit.get("photometric_valid_fraction") or {}).get("median")
                ),
                "geometric_consistency_spatial_risk": depth_audit.get(
                    "geometric_consistency_spatial_risk"
                ),
            }
    else:
        recovery_status = str(recovery_trace.get("status") or "unknown")
        binding = recovery_trace.get("global_surface_binding")
        binding_passed = isinstance(binding, Mapping) and binding.get("status") == "passed"
        software_recovery_state = (
            "completed" if binding_passed else
            "in_progress" if recovery_status in {"checking_saved_depth_products", "candidate_selected"} else
            "exhausted"
        )
        evidence["saved_depth_recovery"] = {
            "eligible": False,
            "already_attempted": True,
            "status": recovery_status,
            "decision_trace": str(run_dir / "QA" / "dense_surface_recovery.json"),
        }
    evidence["software_recovery"] = {
        "state": software_recovery_state,
        "must_complete_before_acquisition_plan": software_recovery_state in {"available", "in_progress"},
        "message": (
            "Verified saved depth evidence can still repair the surface; no additional flight is justified yet."
            if software_recovery_state == "available" else
            "Surface recovery has started but has not produced a provenance-bound checkpoint yet; no additional flight is justified yet."
            if software_recovery_state == "in_progress" else
            "The saved-depth recovery path has completed."
            if software_recovery_state == "completed" else
            "No eligible saved-depth recovery is currently available."
        ),
    }
    targeted_infill = _read_json_mapping(run_dir / "ortho_debug" / "targeted_infill_plan.json")
    if targeted_infill is not None:
        targeted_estimate = targeted_infill.get("estimate")
        targeted_masks = targeted_infill.get("source_masks")
        targeted_precondition = targeted_infill.get("software_recovery_precondition")
        plan_blocked = software_recovery_state in {"available", "in_progress"}
        evidence["targeted_infill_plan"] = {
            "schema": targeted_infill.get("schema"),
            "method_version": targeted_infill.get("method_version"),
            "status": (
                "blocked_pending_software_recovery"
                if plan_blocked and targeted_infill.get("status") == "plan_required"
                else targeted_infill.get("status")
            ),
            "plan_type": targeted_infill.get("plan_type", "surface_support_gaps"),
            "estimate": (
                {} if plan_blocked else
                dict(targeted_estimate) if isinstance(targeted_estimate, Mapping) else {}
            ),
            "source_masks": dict(targeted_masks) if isinstance(targeted_masks, Mapping) else {},
            "software_recovery_precondition": dict(
                targeted_precondition
            ) if isinstance(targeted_precondition, Mapping) else {},
            "plan_artifact": "QA/TargetedInfillPlan.json",
            "map_artifact": "QA/TargetedInfill.geojson",
            "automatic_aircraft_control": False,
            "blocked_reason": (
                "Verified software recovery has not been exhausted; the provisional route estimate is not actionable."
                if plan_blocked else None
            ),
        }
    result["evidence"] = evidence
    sparse_quality = (upstream.get("dense_mvs") or {}).get("sparse_quality") or {}
    geometry = sparse_quality.get("geometry_contract") if isinstance(sparse_quality, Mapping) else None
    if not isinstance(geometry, Mapping) and isinstance(sparse_quality, Mapping):
        # Checkpoints created before the geometry-contract field still contain
        # the audited track and observation values needed for an honest resume.
        geometry = sparse_quality
    weak_geometry = isinstance(geometry, Mapping) and (
        geometry.get("status") == "weak" or geometry.get("weak_covisibility") is True
    )
    learned_status = str((upstream.get("learned_recovery") or {}).get("status") or "not_run")

    actions = [dict(item) for item in result.get("actions") or [] if isinstance(item, Mapping)]
    if software_recovery_state in {"available", "in_progress"}:
        actions = [
            item for item in actions
            if str(item.get("code") or "") not in {"review_targeted_infill", "recapture_cross_grid"}
        ]
    existing_codes = {str(item.get("code") or "") for item in actions}
    saved_depth = evidence.get("saved_depth_recovery")
    if (
        isinstance(saved_depth, Mapping)
        and saved_depth.get("eligible") is True
        and "resume_saved_depth_recovery" not in existing_codes
    ):
        actions.insert(0, {
            "code": "resume_saved_depth_recovery",
            "label": "Repair from saved depth maps",
            "mode": "resume_post_dense",
            "retains": [
                "source photo identity",
                "feature matches",
                "registered cameras",
                "bundle adjustment",
                "UTM georeference",
                "PatchMatch depth maps",
            ],
            "runs": [
                "content verification",
                "conservative three-view depth fusion",
                "surface filtering and DSM",
                "orthomosaic and complete product QA",
            ],
            "reason": "Photometric depth evidence is intact even though geometric-consistency fusion left spatial gaps.",
        })
    if weak_geometry and learned_status == "not_run" and "rebuild_learned_geometry" not in existing_codes:
        actions.insert(0, {
            "code": "rebuild_learned_geometry",
            "label": "Rebuild weak camera geometry",
            "mode": "rebuild_from_photos",
            "retains": ["source photos", "failed surface evidence", "prior run"],
            "runs": [
                "learned feature recovery",
                "camera solve and georeferencing",
                "dense reconstruction",
                "surface and orthomosaic QA",
            ],
            "reason": "The saved surface has spatial gaps; resuming it would reproduce them.",
        })
    targeted_summary = evidence.get("targeted_infill_plan")
    if (
        isinstance(targeted_summary, Mapping)
        and targeted_summary.get("status") == "plan_required"
        and "review_targeted_infill" not in existing_codes
    ):
        estimate = targeted_summary.get("estimate")
        estimate = dict(estimate) if isinstance(estimate, Mapping) else {}
        actions.append({
            "code": "review_targeted_infill",
            "label": "Review targeted infill after software recovery",
            "mode": "recapture_planning",
            "requires_software_recovery_exhausted": True,
            "estimated_additional_photos": estimate.get("additional_photos"),
            "estimated_capture_time_min": estimate.get("capture_time_min"),
            "estimated_battery_segments": estimate.get("battery_segments"),
            "plan_artifact": "QA/TargetedInfillPlan.json",
            "map_artifact": "QA/TargetedInfill.geojson",
            "automatic_aircraft_control": False,
        })
    elif "recapture_cross_grid" not in existing_codes:
        actions.append({
            "code": "recapture_cross_grid",
            "label": "Plan gap-focused flight after software recovery",
            "mode": "recapture",
            "requires_software_recovery_exhausted": True,
            "target": "exported internal surface-gap overlay plus a 20 m margin",
            "capture": {
                "forward_overlap_percent": 85,
                "side_overlap_percent": 80,
                "camera_orientation": "nadir",
                "altitude": "hold the original flight altitude consistently",
                "exposure": "lock exposure after metering representative canopy",
            },
        })
    result["actions"] = actions

    if weak_geometry:
        track = float(geometry.get("mean_track_length") or 0.0)
        observations = float(geometry.get("observations_per_image") or 0.0)
        explanation = (
            f" Camera registration is high, but its sparse network is weak "
            f"(mean track {track:.2f} views; {observations:.0f} observations/photo)."
        )
        if learned_status == "not_run":
            explanation += " Rebuild camera geometry with learned recovery before considering recapture."
        else:
            explanation += f" Learned recovery status: {learned_status}."
        result["message"] = str(result.get("message") or result.get("summary") or "") + explanation
        result["guidance"] = explanation.strip()
    return result


def _regression_metrics(document: Mapping[str, Any]) -> Mapping[str, Any]:
    if document.get("schema") == "dronestrata.product-contract/v1":
        qa = document.get("qa")
        return qa.get("metrics") if isinstance(qa, Mapping) and isinstance(qa.get("metrics"), Mapping) else {}
    metrics = document.get("metrics")
    return metrics if isinstance(metrics, Mapping) else document


def _regression_metric_deficits(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return the comparator's numeric limits without parsing process output."""
    from . import ortho_regression

    baseline_metrics = _regression_metrics(baseline)
    candidate_metrics = _regression_metrics(candidate)
    deficits: list[dict[str, Any]] = []
    for metric, direction, tolerance, kind in ortho_regression.CHECKS:
        baseline_value = _finite_metric(baseline_metrics, metric)
        candidate_value = _finite_metric(candidate_metrics, metric)
        if baseline_value is None or candidate_value is None:
            continue
        margin = tolerance * abs(baseline_value) if kind == "rel" else tolerance
        if metric == "local_displacement_p90_m":
            margin = max(margin, ortho_regression.DISPLACEMENT_ABS_FLOOR_M)
        limit = baseline_value - margin if direction == "min" else baseline_value + margin
        deficit = limit - candidate_value if direction == "min" else candidate_value - limit
        if deficit <= 0:
            continue
        deficits.append({
            "metric": metric,
            "direction": "minimum" if direction == "min" else "maximum",
            "baseline": baseline_value,
            "candidate": candidate_value,
            "tolerance_kind": "relative" if kind == "rel" else "absolute",
            "tolerance": float(tolerance),
            "tolerance_margin": float(margin),
            "allowed_limit": float(limit),
            "deficit": float(deficit),
        })

    baseline_means = baseline_metrics.get("color_mean_rgb")
    candidate_means = candidate_metrics.get("color_mean_rgb")
    if (
        isinstance(baseline_means, Sequence)
        and not isinstance(baseline_means, (str, bytes))
        and isinstance(candidate_means, Sequence)
        and not isinstance(candidate_means, (str, bytes))
        and len(baseline_means) == len(candidate_means) == 3
    ):
        for channel, (baseline_value, candidate_value) in enumerate(zip(baseline_means, candidate_means)):
            if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                       for value in (baseline_value, candidate_value)):
                continue
            difference = abs(float(candidate_value) - float(baseline_value))
            if difference <= ortho_regression.COLOR_MEAN_TOL:
                continue
            deficits.append({
                "metric": f"color_mean_rgb[{channel}]",
                "direction": "absolute_difference",
                "baseline": float(baseline_value),
                "candidate": float(candidate_value),
                "tolerance_kind": "absolute",
                "tolerance": float(ortho_regression.COLOR_MEAN_TOL),
                "tolerance_margin": float(ortho_regression.COLOR_MEAN_TOL),
                "allowed_limit": float(ortho_regression.COLOR_MEAN_TOL),
                "deficit": difference - float(ortho_regression.COLOR_MEAN_TOL),
            })
    return deficits


def _orthorectify_regression_failure(
    process_failure: ExternalProcessFailure,
    *,
    baseline_path: Path,
    candidate_stats_path: Path,
    candidate_ortho: Path,
    candidate_dsm: Path,
    run_dir: Path,
) -> dict[str, Any] | None:
    """Translate only the locked-baseline CLI gate into a durable rejection."""
    command = list(process_failure.command)
    if (
        process_failure.stage != "Regression gate vs locked baseline"
        or process_failure.progress_stage != "build_orthomosaic"
        or "-m" not in command
    ):
        return None
    module_index = command.index("-m")
    if module_index + 1 >= len(command) or command[module_index + 1] != "dronestrata.ortho_regression":
        return None
    try:
        command_baseline = Path(command[command.index("--baseline") + 1]).expanduser().resolve()
        command_candidate = Path(command[command.index("--candidate") + 1]).expanduser().resolve()
    except (ValueError, IndexError, OSError):
        return None
    if (
        command_baseline != baseline_path.expanduser().resolve()
        or command_candidate != candidate_stats_path.expanduser().resolve()
    ):
        return None

    load_errors: list[str] = []
    baseline = _read_json_mapping(baseline_path)
    candidate = _read_json_mapping(candidate_stats_path)
    if baseline is None:
        load_errors.append("locked baseline is missing, unreadable, or not a JSON object")
    if candidate is None:
        load_errors.append("candidate statistics are missing, unreadable, or not a JSON object")

    from . import ortho_regression

    comparison_failures = (
        ortho_regression.compare(baseline, candidate)
        if baseline is not None and candidate is not None else load_errors
    )
    metric_deficits = (
        _regression_metric_deficits(baseline, candidate)
        if baseline is not None and candidate is not None else []
    )
    if not comparison_failures:
        comparison_failures = [
            "Regression subprocess rejected the candidate, but the comparison could not reproduce a deficit"
        ]

    concise_deficits = []
    for item in metric_deficits[:8]:
        relation = "at least" if item["direction"] == "minimum" else "at most"
        concise_deficits.append(
            f"{item['metric']}: candidate {item['candidate']:.6g}, baseline {item['baseline']:.6g}, "
            f"allowed {relation} {item['allowed_limit']:.6g}, deficit {item['deficit']:.6g}"
        )
    if not concise_deficits:
        concise_deficits = [str(item) for item in comparison_failures[:8]]

    checkpoint_path = run_dir / "checkpoints" / "post_dense" / "checkpoint.json"
    debug_dir = run_dir / "ortho_debug"
    report_path = run_dir / "QA" / "orthomosaic_regression.json"
    evidence: dict[str, Any] = {
        "baseline_stats_path": str(baseline_path),
        "candidate_stats_path": str(candidate_stats_path),
        "candidate_debug_dir": str(debug_dir),
        "candidate_artifacts": {
            "orthomosaic": str(candidate_ortho),
            "dsm": str(candidate_dsm),
        },
        "saved_surface_checkpoint_path": str(checkpoint_path) if checkpoint_path.is_file() else None,
        "comparison_failure_count": len(comparison_failures),
        "comparison_failures": [str(item) for item in comparison_failures],
        "metric_deficits": metric_deficits,
        "concise_deficits": concise_deficits,
        "process_exit_code": process_failure.exit_code,
        "command": shlex.join(process_failure.command),
        "output_tail": list(process_failure.output_tail),
    }
    if process_failure.process_log is not None:
        evidence["process_log_path"] = str(process_failure.process_log)
    report = {
        "schema": "dronestrata.orthomosaic-regression/v1",
        "status": "rejected",
        "baseline_stats_path": str(baseline_path),
        "candidate_stats_path": str(candidate_stats_path),
        "comparison_failures": evidence["comparison_failures"],
        "metric_deficits": metric_deficits,
    }
    try:
        _write_json_atomic(report_path, report)
    except OSError as exc:
        evidence["regression_report_write_error"] = f"{type(exc).__name__}: {exc}"
    else:
        evidence["regression_report_path"] = str(report_path)

    summary = "Orthomosaic rejected because it regressed the locked quality baseline"
    message = summary + ": " + "; ".join(concise_deficits[:4])
    if len(concise_deficits) > 4:
        message += f"; and {len(concise_deficits) - 4} more"
    evidence_invalid = bool(load_errors) or process_failure.exit_code != 1
    return {
        "schema": "dronestrata.pipeline-failure/v1",
        "status": "failed" if evidence_invalid else "rejected",
        "category": "regression",
        "code": "baseline_regression_evidence_invalid" if evidence_invalid else "baseline_regression",
        "stage": "build_orthomosaic",
        "summary": summary if not evidence_invalid else "Locked-baseline regression evidence could not be validated",
        "message": message,
        "exit_code": process_failure.exit_code,
        "retryable": True,
        "overrideable": not evidence_invalid,
        "evidence": evidence,
        "actions": [
            {
                "code": "inspect_regression_candidate",
                "label": "Inspect candidate and baseline measurements",
            },
            {
                "code": "resume_post_dense",
                "label": "Resume from the saved surface with adjusted settings",
                "mode": "resume_post_dense",
                "available": checkpoint_path.is_file(),
            },
            {
                "code": "fresh_rebuild",
                "label": "Rebuild from photos",
            },
        ],
    }


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return dict(document) if isinstance(document, Mapping) else None


def _active_qa_failure_codes(document: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(document, Mapping):
        return []
    failures = document.get("validation_failures")
    if not isinstance(failures, list):
        evidence = document.get("evidence")
        failures = evidence.get("failures") if isinstance(evidence, Mapping) else None
    if not isinstance(failures, list):
        return []
    return [
        str(failure.get("code"))
        for failure in failures
        if (
            isinstance(failure, Mapping)
            and failure.get("code")
            and not bool(failure.get("overridden"))
        )
    ]


def _finite_metric(document: Mapping[str, Any], name: str) -> float | None:
    value = document.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _orthorectify_coverage_retry_eligibility(
    stage_result: Mapping[str, Any] | None,
    stats: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Approve one narrow 4 m -> 6 m recovery only from complete QA evidence."""

    reasons: list[str] = []
    if not isinstance(stage_result, Mapping) or not isinstance(stats, Mapping):
        reasons.append("missing_stage_evidence")
        return {"eligible": False, "reason_codes": reasons}
    if (
        stage_result.get("schema") != "dronestrata.stage-result/v1"
        or stage_result.get("component") != "orthorectify"
        or stage_result.get("stage") != "build_orthomosaic"
        or stage_result.get("status") != "candidate"
        or stage_result.get("code") != "ortho.qa_candidate"
        or stage_result.get("exit_code") != 0
    ):
        reasons.append("stage_not_coverage_candidate")
    if _active_qa_failure_codes(stage_result) != ["coverage"]:
        reasons.append("stage_failure_not_coverage_only")
    if _active_qa_failure_codes(stats) != ["coverage"]:
        reasons.append("stats_failure_not_coverage_only")
    if stats.get("validation_status") != "failed":
        reasons.append("stats_not_failed")
    fill_distance = _finite_metric(stats, "dsm_fill_distance_m")
    if stats.get("dsm_fill_distance_mode") != "automatic" or fill_distance != 4.0:
        reasons.append("initial_fill_not_automatic_4m")
    coverage = _finite_metric(stats, "coverage_within_footprint_union")
    required = _finite_metric(stats, "required_coverage_fraction")
    shortfall = None if coverage is None or required is None else required - coverage
    if (
        shortfall is None
        or coverage is None
        or required is None
        or not 0.0 <= coverage <= 1.0
        or not 0.0 < required <= 1.0
        or shortfall <= 0.0
        or shortfall > 0.05 + 1e-9
    ):
        reasons.append("coverage_shortfall_outside_retry_window")
    return {
        "eligible": not reasons,
        "reason_codes": reasons,
        "coverage_fraction": coverage,
        "required_coverage_fraction": required,
        "shortfall_fraction": shortfall,
        "initial_fill_distance_m": fill_distance,
    }


def _orthorectify_retry_selection(
    initial_stats: Mapping[str, Any],
    retry_stage_result: Mapping[str, Any] | None,
    retry_stats: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Select a 6 m candidate only when absolute and relative quality both pass."""

    reasons: list[str] = []
    if not isinstance(retry_stage_result, Mapping) or not isinstance(retry_stats, Mapping):
        return {"accepted": False, "reason_codes": ["missing_retry_evidence"]}
    if (
        retry_stage_result.get("schema") != "dronestrata.stage-result/v1"
        or retry_stage_result.get("component") != "orthorectify"
        or retry_stage_result.get("stage") != "build_orthomosaic"
        or retry_stage_result.get("status") != "passed"
        or retry_stage_result.get("code") != "ortho.passed"
        or retry_stage_result.get("exit_code") != 0
        or retry_stats.get("validation_status") != "passed"
        or _active_qa_failure_codes(retry_stage_result)
        or _active_qa_failure_codes(retry_stats)
    ):
        reasons.append("retry_absolute_qa_not_passed")
    if (
        retry_stats.get("dsm_fill_distance_mode") != "explicit"
        or _finite_metric(retry_stats, "dsm_fill_distance_m") != 6.0
    ):
        reasons.append("retry_fill_not_explicit_6m")

    initial_sharpness = _finite_metric(initial_stats, "sharpness_laplacian_var")
    retry_sharpness = _finite_metric(retry_stats, "sharpness_laplacian_var")
    sharpness_ratio = None
    if initial_sharpness is None or initial_sharpness <= 0.0 or retry_sharpness is None:
        reasons.append("sharpness_not_observable")
    else:
        sharpness_ratio = retry_sharpness / initial_sharpness
        if sharpness_ratio < 0.95 - 1e-9:
            reasons.append("sharpness_regressed")

    initial_seam = _finite_metric(initial_stats, "seam_visibility_ratio")
    retry_seam = _finite_metric(retry_stats, "seam_visibility_ratio")
    seam_ratio = None
    if initial_seam is None or initial_seam < 0.0 or retry_seam is None or retry_seam < 0.0:
        reasons.append("seam_visibility_not_observable")
    else:
        seam_ratio = retry_seam / initial_seam if initial_seam > 0.0 else (1.0 if retry_seam == 0.0 else math.inf)
        if retry_seam > 2.5 + 1e-9:
            reasons.append("seam_visibility_absolute_limit")
        if seam_ratio > 1.10 + 1e-9:
            reasons.append("seam_visibility_regressed")

    initial_displacement = _finite_metric(initial_stats, "local_displacement_p90_m")
    retry_displacement = _finite_metric(retry_stats, "local_displacement_p90_m")
    displacement_increase = None
    if (
        initial_displacement is None
        or initial_displacement < 0.0
        or retry_displacement is None
        or retry_displacement < 0.0
    ):
        reasons.append("local_displacement_not_observable")
    else:
        displacement_increase = retry_displacement - initial_displacement
        if retry_displacement > 1.5 + 1e-9:
            reasons.append("local_displacement_absolute_limit")
        if displacement_increase > 0.5 + 1e-9:
            reasons.append("local_displacement_regressed")

    displacement_samples = _finite_metric(retry_stats, "local_displacement_samples")
    severe_samples = _finite_metric(retry_stats, "local_displacement_severe_samples")
    severe_ratio = None
    if (
        displacement_samples is None
        or displacement_samples <= 0.0
        or severe_samples is None
        or severe_samples < 0.0
    ):
        reasons.append("local_displacement_samples_not_observable")
    else:
        severe_ratio = severe_samples / displacement_samples
        if severe_ratio > 0.10 + 1e-9:
            reasons.append("local_displacement_severe_ratio")

    invariant_keys = (
        "dataset_fingerprint",
        "crs",
        "coordinate_frame",
        "working_frame_anchor",
        "geo_transform",
        "extent",
        "extent_m",
        "canvas_px",
        "resolution_m",
        "images_total",
        "images_registered",
        "registration_ratio",
        "unregistered_images",
    )
    changed_invariants = [
        key for key in invariant_keys
        if key not in initial_stats or key not in retry_stats or initial_stats.get(key) != retry_stats.get(key)
    ]
    if changed_invariants:
        reasons.append("geospatial_or_registration_contract_changed")
    return {
        "accepted": not reasons,
        "reason_codes": reasons,
        "relative_metrics": {
            "sharpness_ratio": sharpness_ratio,
            "seam_visibility_ratio_to_initial": seam_ratio,
            "local_displacement_increase_m": displacement_increase,
            "local_displacement_severe_ratio": severe_ratio,
        },
        "changed_invariants": changed_invariants,
    }


def _link_or_copy_file(source: Path, destination: Path) -> None:
    """Preserve evidence in a separate inode (reflink when supported)."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    _install_independent_checkpoint_file(source, destination)


def _snapshot_orthorectify_attempt(
    attempt_dir: Path,
    *,
    ortho: Path,
    dsm: Path,
    debug_dir: Path,
    label: str,
    require_outputs: bool,
    extra_evidence: Mapping[str, Any] | None = None,
) -> Path:
    """Commit a write-once attempt bundle before any candidate is replaced."""

    if attempt_dir.exists():
        raise FileExistsError(f"Orthorectify attempt evidence already exists: {attempt_dir}")
    temporary = attempt_dir.with_name(f".{attempt_dir.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.mkdir(parents=True, exist_ok=False)
        archived_outputs: dict[str, str] = {}
        for key, source in (("ortho", ortho), ("dsm", dsm)):
            if not source.is_file():
                if require_outputs:
                    raise FileNotFoundError(f"Missing {key} candidate while preserving {label}")
                continue
            destination = temporary / "outputs" / f"{key}.tif"
            _link_or_copy_file(source, destination)
            archived_outputs[key] = str(destination.relative_to(temporary))
        if debug_dir.is_dir():
            shutil.copytree(debug_dir, temporary / "debug")
        elif require_outputs:
            raise FileNotFoundError(f"Missing debug evidence while preserving {label}")
        manifest = {
            "schema": "dronestrata.orthorectify-attempt/v1",
            "label": label,
            "outputs": archived_outputs,
            "debug": "debug" if (temporary / "debug").is_dir() else None,
            "evidence": dict(extra_evidence or {}),
        }
        _write_json_atomic(temporary / "attempt.json", manifest)
        attempt_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, attempt_dir)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
    return attempt_dir


def _clear_orthorectify_candidate(ortho: Path, dsm: Path, debug_dir: Path) -> None:
    ortho.unlink(missing_ok=True)
    dsm.unlink(missing_ok=True)
    if debug_dir.exists():
        shutil.rmtree(debug_dir)


def _orthorectify_debug_tree_summary(debug_dir: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    file_count = 0
    for path in sorted(debug_dir.rglob("*"), key=lambda item: item.relative_to(debug_dir).as_posix()):
        relative = path.relative_to(debug_dir).as_posix()
        if path.is_symlink():
            raise ValueError(f"Orthorectify debug evidence contains a symlink: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Orthorectify debug evidence contains an unsupported entry: {relative}")
        size = path.stat().st_size
        file_digest = _checkpoint_file_digest(path)
        digest.update(relative.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
        file_count += 1
    return {"debug_file_count": file_count, "debug_tree_sha256": digest.hexdigest()}


def _validate_orthorectify_attempt_bundle(attempt_dir: Path) -> dict[str, Any]:
    """Validate a complete archived attempt before any live path is touched."""

    if not attempt_dir.is_dir() or attempt_dir.is_symlink():
        raise FileNotFoundError(f"Archived orthorectify attempt is missing: {attempt_dir}")
    manifest_path = attempt_dir / "attempt.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Archived orthorectify attempt manifest is invalid: {manifest_path}") from exc
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema") != "dronestrata.orthorectify-attempt/v1"
        or manifest.get("outputs") != {
            "ortho": "outputs/ortho.tif",
            "dsm": "outputs/dsm.tif",
        }
        or manifest.get("debug") != "debug"
    ):
        raise ValueError("Archived orthorectify attempt does not declare the required output and debug bundle")
    outputs: dict[str, dict[str, Any]] = {}
    for key in ("ortho", "dsm"):
        path = attempt_dir / "outputs" / f"{key}.tif"
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise FileNotFoundError(f"Archived orthorectify {key} output is missing or empty: {path}")
        outputs[key] = {
            "size_bytes": path.stat().st_size,
            "sha256": _checkpoint_file_digest(path),
        }
    debug_dir = attempt_dir / "debug"
    if not debug_dir.is_dir() or debug_dir.is_symlink():
        raise FileNotFoundError(f"Archived orthorectify debug evidence is missing: {debug_dir}")
    for filename, schema in (
        ("stage_result.json", "dronestrata.stage-result/v1"),
        ("stats.json", "dronestrata.ortho-stats/"),
    ):
        path = debug_dir / filename
        document = _read_json_mapping(path)
        if document is None or not str(document.get("schema") or "").startswith(schema):
            raise ValueError(f"Archived orthorectify debug evidence is invalid: {path}")
    return {
        "label": str(manifest.get("label") or ""),
        "outputs": outputs,
        **_orthorectify_debug_tree_summary(debug_dir),
    }


def _remove_orthorectify_restore_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _restore_orthorectify_attempt(
    attempt_dir: Path,
    *,
    ortho: Path,
    dsm: Path,
    debug_dir: Path,
) -> None:
    """Restore an attempt with prevalidation, staged copies, and group rollback."""

    try:
        archived_summary = _validate_orthorectify_attempt_bundle(attempt_dir)
    except (OSError, ValueError) as exc:
        raise OrthorectifyRestoreError(
            "The preserved orthorectify candidate failed validation before restore",
            {
                "archived_attempt": str(attempt_dir),
                "archived_fallback_valid": False,
                "live_candidate_rolled_back": True,
                "restore_error": f"{type(exc).__name__}: {exc}",
                "rollback_errors": [],
            },
        ) from exc
    temporary = attempt_dir.parent / f".{attempt_dir.name}.restore-{uuid.uuid4().hex}.tmp"
    backups: dict[str, Path] = {}
    installed: set[str] = set()
    rollback_errors: list[str] = []
    live_paths = {"ortho": ortho, "dsm": dsm, "debug": debug_dir}
    staged_paths = {
        "ortho": temporary / "outputs" / "ortho.tif",
        "dsm": temporary / "outputs" / "dsm.tif",
        "debug": temporary / "debug",
    }
    try:
        temporary.mkdir(parents=True, exist_ok=False)
        (temporary / "outputs").mkdir()
        _install_independent_checkpoint_file(
            attempt_dir / "outputs" / "ortho.tif",
            staged_paths["ortho"],
            expected_size=archived_summary["outputs"]["ortho"]["size_bytes"],
            expected_digest=archived_summary["outputs"]["ortho"]["sha256"],
        )
        _install_independent_checkpoint_file(
            attempt_dir / "outputs" / "dsm.tif",
            staged_paths["dsm"],
            expected_size=archived_summary["outputs"]["dsm"]["size_bytes"],
            expected_digest=archived_summary["outputs"]["dsm"]["sha256"],
        )
        shutil.copytree(attempt_dir / "debug", staged_paths["debug"])
        _install_independent_checkpoint_file(
            attempt_dir / "attempt.json",
            temporary / "attempt.json",
        )
        staged_summary = _validate_orthorectify_attempt_bundle(temporary)
        source_summary_after_staging = _validate_orthorectify_attempt_bundle(attempt_dir)
        if staged_summary != archived_summary or source_summary_after_staging != archived_summary:
            raise ValueError("Archived orthorectify evidence changed while its restore bundle was staged")

        transaction_id = uuid.uuid4().hex
        for key, live in live_paths.items():
            live.parent.mkdir(parents=True, exist_ok=True)
            if not live.exists() and not live.is_symlink():
                continue
            backup = live.with_name(f".{live.name}.{transaction_id}.restore-backup")
            os.replace(live, backup)
            backups[key] = backup
        for key in ("ortho", "dsm", "debug"):
            os.replace(staged_paths[key], live_paths[key])
            installed.add(key)

        restored_summary = {
            "label": archived_summary["label"],
            "outputs": {
                key: {
                    "size_bytes": live_paths[key].stat().st_size,
                    "sha256": _checkpoint_file_digest(live_paths[key]),
                }
                for key in ("ortho", "dsm")
            },
            **_orthorectify_debug_tree_summary(debug_dir),
        }
        if restored_summary != archived_summary:
            raise ValueError("Restored orthorectify candidate does not match its validated archive")
    except BaseException as exc:
        for key in reversed(("ortho", "dsm", "debug")):
            live = live_paths[key]
            if key in installed:
                try:
                    _remove_orthorectify_restore_path(live)
                except OSError as rollback_exc:
                    rollback_errors.append(f"remove {key}: {rollback_exc}")
            backup = backups.get(key)
            if backup is not None and backup.exists():
                try:
                    os.replace(backup, live)
                except OSError as rollback_exc:
                    rollback_errors.append(f"restore {key}: {rollback_exc}")
        try:
            _validate_orthorectify_attempt_bundle(attempt_dir)
            archived_fallback_valid = True
        except (OSError, ValueError):
            archived_fallback_valid = False
        evidence = {
            "archived_attempt": str(attempt_dir),
            "archived_fallback_valid": archived_fallback_valid,
            "live_candidate_rolled_back": not rollback_errors,
            "restore_error": f"{type(exc).__name__}: {exc}",
            "rollback_errors": rollback_errors,
        }
        raise OrthorectifyRestoreError(
            "The preserved orthorectify candidate could not be restored transactionally",
            evidence,
        ) from exc
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
    for backup in backups.values():
        try:
            _remove_orthorectify_restore_path(backup)
        except OSError:
            pass


def _try_restore_orthorectify_attempt(
    attempt_dir: Path,
    *,
    ortho: Path,
    dsm: Path,
    debug_dir: Path,
) -> dict[str, Any] | None:
    try:
        _restore_orthorectify_attempt(
            attempt_dir,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug_dir,
        )
    except OrthorectifyRestoreError as exc:
        return dict(exc.evidence)
    return None


def _orthorectify_retry_restore_failure(
    *,
    code: str,
    summary: str,
    primary_failure: Mapping[str, Any],
    restore_failure: Mapping[str, Any],
    initial_attempt: Path,
) -> PipelineStageFailure:
    return PipelineStageFailure({
        "schema": "dronestrata.pipeline-failure/v1",
        "status": "failed",
        "category": "recovery_integrity",
        "code": str(code),
        "stage": "build_orthomosaic",
        "summary": str(summary),
        "message": (
            f"{summary}. The original 4 m attempt remains preserved at {initial_attempt}, "
            "but it could not replace the live retry candidate safely."
        ),
        "retryable": True,
        "overrideable": False,
        "evidence": {
            "primary_retry_failure": dict(primary_failure),
            "restore_failure": dict(restore_failure),
            "archived_fallback": str(initial_attempt),
        },
        "actions": [
            {"code": "resume_post_dense", "label": "Resume from the verified saved surface"},
            {"code": "rebuild", "label": "Rebuild from photos"},
        ],
    })


def _external_process_evidence(exc: ExternalProcessFailure) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "stage": exc.stage,
        "progress_stage": exc.progress_stage,
        "exit_code": exc.exit_code,
        "command": shlex.join(exc.command),
        "output_tail": list(exc.output_tail),
    }
    if exc.process_log is not None:
        evidence["process_log_path"] = str(exc.process_log)
    return evidence


def _bounded_orthorectify_coverage_retry(
    *,
    ortho_command: list[str],
    ortho: Path,
    dsm: Path,
    run_dir: Path,
    stop_event: threading.Event | None,
) -> Iterator[dict[str, Any]]:
    """Run at most one 6 m orth-only retry and retain the 4 m candidate on doubt."""

    debug_dir = run_dir / "ortho_debug"
    stage_result_path = debug_dir / "stage_result.json"
    stats_path = debug_dir / "stats.json"
    initial_stage_result = _read_json_mapping(stage_result_path)
    initial_stats = _read_json_mapping(stats_path)
    eligibility = _orthorectify_coverage_retry_eligibility(initial_stage_result, initial_stats)
    if not eligibility["eligible"]:
        return

    attempts_root = run_dir / "QA" / "orthorectify_attempts"
    initial_attempt = attempts_root / "01-automatic-4m"
    retry_attempt = attempts_root / "02-explicit-6m"
    recovery_path = run_dir / "QA" / "orthorectify_automatic_recovery.json"
    recovery: dict[str, Any] = {
        "schema": "dronestrata.orthorectify-automatic-recovery/v1",
        "status": "started",
        "policy": {
            "initial_fill_distance_m": 4.0,
            "retry_fill_distance_m": 6.0,
            "maximum_retry_count": 1,
            "maximum_automatic_fill_distance_m": 6.0,
            "maximum_coverage_shortfall_fraction": 0.05,
            "minimum_sharpness_ratio": 0.95,
            "maximum_seam_visibility_ratio": 2.5,
            "maximum_seam_regression_ratio": 1.10,
            "maximum_local_displacement_p90_m": 1.5,
            "maximum_local_displacement_increase_m": 0.5,
            "maximum_severe_displacement_ratio": 0.10,
        },
        "trigger": eligibility,
        "attempts": {
            "initial": str(initial_attempt),
            "retry": str(retry_attempt),
        },
    }
    try:
        _snapshot_orthorectify_attempt(
            initial_attempt,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug_dir,
            label="automatic-4m",
            require_outputs=True,
            extra_evidence={"selection_state": "coverage_candidate"},
        )
    except (OSError, shutil.Error, CheckpointValidationError) as exc:
        recovery.update({
            "status": "skipped",
            "selected_attempt": "automatic-4m",
            "reason": "initial_attempt_could_not_be_preserved",
            "error": f"{type(exc).__name__}: {exc}",
        })
        _write_json_atomic(recovery_path, recovery)
        yield {
            "status": "Coverage needs review",
            "stage": "build_orthomosaic",
            "running": True,
            "run_dir": str(run_dir),
            "log": "The 4 m candidate could not be snapshotted safely, so DroneStrata left it unchanged for explicit review instead of retrying.",
        }
        return

    yield {
        "status": "Improving map coverage",
        "stage": "build_orthomosaic",
        "running": True,
        "run_dir": str(run_dir),
        "log": (
            f"The automatic 4 m mosaic missed coverage by {float(eligibility['shortfall_fraction']):.1%}. "
            "Its outputs and QA are preserved; DroneStrata is trying one orthomosaic-only 6 m fill with strict quality guards."
        ),
    }
    try:
        _clear_orthorectify_candidate(ortho, dsm, debug_dir)
    except OSError as exc:
        restore_failure = _try_restore_orthorectify_attempt(
            initial_attempt,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug_dir,
        )
        recovery.update({
            "status": "restore_failed" if restore_failure else "restored_initial",
            "selected_attempt": "archived-automatic-4m" if restore_failure else "automatic-4m",
            "reason": "retry_preparation_failed",
            "error": f"{type(exc).__name__}: {exc}",
            **({"restore_failure": restore_failure} if restore_failure else {}),
        })
        _write_json_atomic(recovery_path, recovery)
        if restore_failure is not None:
            raise _orthorectify_retry_restore_failure(
                code="orthorectify_retry_preparation_failed",
                summary="Coverage retry preparation failed",
                primary_failure={"exception_type": type(exc).__name__, "message": str(exc)},
                restore_failure=restore_failure,
                initial_attempt=initial_attempt,
            ) from exc
        return

    retry_command = [*ortho_command, "--dsm-fill-distance-m", "6"]
    try:
        yield from _stream(
            retry_command,
            "Orthorectifying coverage recovery (6 m DSM fill)",
            run_dir,
            progress_stage="build_orthomosaic",
            stop_event=stop_event,
        )
    except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError) as exc:
        try:
            _snapshot_orthorectify_attempt(
                retry_attempt,
                ortho=ortho,
                dsm=dsm,
                debug_dir=debug_dir,
                label="explicit-6m-interrupted",
                require_outputs=False,
            )
        except (OSError, shutil.Error, CheckpointValidationError):
            pass
        restore_failure = _try_restore_orthorectify_attempt(
            initial_attempt,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug_dir,
        )
        recovery.update({
            "status": "interrupted",
            "selected_attempt": "archived-automatic-4m" if restore_failure else "automatic-4m",
            "reason": "retry_interrupted",
            "retry_interruption": {"exception_type": type(exc).__name__, "message": str(exc)},
            **({"restore_failure": restore_failure} if restore_failure else {}),
        })
        _write_json_atomic(recovery_path, recovery)
        raise
    except ExternalProcessFailure as exc:
        process_evidence = _external_process_evidence(exc)
        try:
            _snapshot_orthorectify_attempt(
                retry_attempt,
                ortho=ortho,
                dsm=dsm,
                debug_dir=debug_dir,
                label="explicit-6m-failed",
                require_outputs=False,
                extra_evidence={"process_failure": process_evidence},
            )
        except (OSError, shutil.Error, CheckpointValidationError) as archive_exc:
            process_evidence["archive_error"] = f"{type(archive_exc).__name__}: {archive_exc}"
        restore_failure = _try_restore_orthorectify_attempt(
            initial_attempt,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug_dir,
        )
        recovery.update({
            "status": "restore_failed" if restore_failure else "restored_initial",
            "selected_attempt": "archived-automatic-4m" if restore_failure else "automatic-4m",
            "reason": "retry_process_failed",
            "retry_process_failure": process_evidence,
            **({"restore_failure": restore_failure} if restore_failure else {}),
        })
        _write_json_atomic(recovery_path, recovery)
        if restore_failure is not None:
            raise _orthorectify_retry_restore_failure(
                code="orthorectify_coverage_retry_process_failed",
                summary=str(exc),
                primary_failure=process_evidence,
                restore_failure=restore_failure,
                initial_attempt=initial_attempt,
            ) from exc
        yield {
            "status": "Original coverage candidate restored",
            "stage": "build_orthomosaic",
            "running": True,
            "run_dir": str(run_dir),
            "log": "The single 6 m coverage retry did not complete. DroneStrata restored the preserved 4 m candidate for normal QA review.",
        }
        return
    except Exception as exc:  # noqa: BLE001 - recovery must restore the accepted fallback
        unexpected_evidence = {
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }
        try:
            _snapshot_orthorectify_attempt(
                retry_attempt,
                ortho=ortho,
                dsm=dsm,
                debug_dir=debug_dir,
                label="explicit-6m-failed",
                require_outputs=False,
                extra_evidence={"unexpected_failure": unexpected_evidence},
            )
        except (OSError, shutil.Error, CheckpointValidationError) as archive_exc:
            unexpected_evidence["archive_error"] = f"{type(archive_exc).__name__}: {archive_exc}"
        restore_failure = _try_restore_orthorectify_attempt(
            initial_attempt,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug_dir,
        )
        recovery.update({
            "status": "restore_failed" if restore_failure else "restored_initial",
            "selected_attempt": "archived-automatic-4m" if restore_failure else "automatic-4m",
            "reason": "retry_unexpected_failure",
            "retry_unexpected_failure": unexpected_evidence,
            **({"restore_failure": restore_failure} if restore_failure else {}),
        })
        _write_json_atomic(recovery_path, recovery)
        if restore_failure is not None:
            raise _orthorectify_retry_restore_failure(
                code="orthorectify_coverage_retry_unexpected_failure",
                summary=f"Coverage retry failed: {type(exc).__name__}: {exc}",
                primary_failure=unexpected_evidence,
                restore_failure=restore_failure,
                initial_attempt=initial_attempt,
            ) from exc
        yield {
            "status": "Original coverage candidate restored",
            "stage": "build_orthomosaic",
            "running": True,
            "run_dir": str(run_dir),
            "log": "The single 6 m coverage retry stopped unexpectedly. DroneStrata restored the preserved 4 m candidate and retained the retry evidence.",
        }
        return

    retry_stage_result = _read_json_mapping(stage_result_path)
    retry_stats = _read_json_mapping(stats_path)
    selection = _orthorectify_retry_selection(
        initial_stats or {},
        retry_stage_result,
        retry_stats,
    )
    try:
        _snapshot_orthorectify_attempt(
            retry_attempt,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug_dir,
            label="explicit-6m",
            require_outputs=True,
            extra_evidence={"selection": selection},
        )
    except (OSError, shutil.Error, CheckpointValidationError) as exc:
        selection = {
            **selection,
            "accepted": False,
            "reason_codes": [*selection.get("reason_codes", []), "retry_attempt_could_not_be_preserved"],
            "archive_error": f"{type(exc).__name__}: {exc}",
        }

    recovery["selection"] = selection
    if selection["accepted"]:
        recovery.update({
            "status": "accepted",
            "selected_attempt": "explicit-6m",
            "reason": "coverage_recovered_without_quality_regression",
        })
        _write_json_atomic(recovery_path, recovery)
        yield {
            "status": "Coverage recovered",
            "stage": "build_orthomosaic",
            "running": True,
            "run_dir": str(run_dir),
            "log": "The 6 m orthomosaic passed absolute QA, preserved alignment and georeferencing, and stayed within every no-regression limit.",
        }
        return

    restore_failure = _try_restore_orthorectify_attempt(
        initial_attempt,
        ortho=ortho,
        dsm=dsm,
        debug_dir=debug_dir,
    )
    recovery.update({
        "status": "restore_failed" if restore_failure else "restored_initial",
        "selected_attempt": "archived-automatic-4m" if restore_failure else "automatic-4m",
        "reason": "retry_failed_or_regressed",
        **({"restore_failure": restore_failure} if restore_failure else {}),
    })
    _write_json_atomic(recovery_path, recovery)
    if restore_failure is not None:
        raise _orthorectify_retry_restore_failure(
            code="orthorectify_regressed_candidate_restore_failed",
            summary="The coverage retry regressed and its preserved fallback could not be restored",
            primary_failure={"selection": selection},
            restore_failure=restore_failure,
            initial_attempt=initial_attempt,
        )
    yield {
        "status": "Original coverage candidate restored",
        "stage": "build_orthomosaic",
        "running": True,
        "run_dir": str(run_dir),
        "log": "The 6 m retry failed a quality or invariance guard. DroneStrata restored the untouched 4 m candidate so QA can reject it or the user can explicitly override coverage.",
    }


def _georeference_pipeline_failure(
    exc: Exception,
    *,
    run_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Translate a structural georeference rejection without losing its cause."""

    from . import georeference

    if not isinstance(exc, georeference.GeoreferenceError):
        return None
    code = exc.code
    context = json.loads(json.dumps(exc.context, default=str))
    evidence: dict[str, Any] = {
        "georeference_code": code,
        "context": context,
        "original_error": {
            "code": code,
            "message": str(exc),
            "context": context,
        },
    }
    if run_dir is not None:
        evidence_paths = {
            "georeference_manifest_path": Path(run_dir) / "QA" / "georeference.json",
            "georeference_preflight_path": Path(run_dir) / "QA" / "georeference_preflight.json",
            "registration_report_path": Path(run_dir) / "QA" / "registration.json",
        }
        evidence.update({name: str(path) for name, path in evidence_paths.items() if path.is_file()})

    missing_or_unusable_source = {
        "metadata_unreadable",
        "gps_missing",
        "absolute_altitude_missing",
        "gps_out_of_utm_domain",
        "gps_crs_inconsistent",
        "insufficient_3d_gps_controls",
        "insufficient_3d_controls",
    }
    registration_failures = {
        "insufficient_registered_georef_controls",
        "no_valid_reconstruction_component",
    }
    inconsistent_controls = {
        "controls_nonfinite",
        "controls_degenerate",
        "controls_insufficient_span",
        "controls_inconsistent",
        "controls_clustered",
        "horizontal_accuracy_failed",
        "vertical_accuracy_failed",
        "similarity_unsolved",
        "sim3_residuals_excessive",
    }
    runtime_configuration = {
        "gps_projection_failed",
        "gps_projection_incomplete",
        "crs_wkt_failed",
        "crs_wkt_invalid",
    }
    footprint_failure = (
        "footprint" in code
        or "coordinate_frame" in code
        or code in {
            "sparse_utm_coordinates_implausible",
            "utm_extent_invalid",
            "dense_cloud_extent_excessive",
            "dense_cloud_crs_mismatch",
        }
    )
    if code in missing_or_unusable_source:
        status = "action_required"
        summary = f"Photo geolocation needs attention [{code}]"
        actions = [
            {
                "code": "review_photo_geolocation",
                "label": "Use original drone photos with complete latitude, longitude, and absolute altitude metadata.",
            },
            {
                "code": "choose_consistent_survey",
                "label": "Choose one geographically consistent survey, then start a new build.",
            },
        ]
    elif code in registration_failures:
        status = "action_required"
        summary = f"Not enough GPS-tagged photos joined the reconstruction [{code}]"
        actions = [
            {
                "code": "review_registration_evidence",
                "label": "Review the registered and unregistered photo names preserved in the run evidence.",
            },
            {
                "code": "adjust_matching_or_photos",
                "label": "Change matching settings or the photo set before starting a new build.",
            },
        ]
    elif code in inconsistent_controls:
        status = "action_required"
        summary = f"Camera positions and GPS do not form one trustworthy map frame [{code}]"
        actions = [
            {
                "code": "review_gps_consistency",
                "label": "Review GPS residuals and remove photos from a different flight or with inconsistent altitude metadata.",
            },
            {
                "code": "start_corrected_build",
                "label": "Start a new build only after correcting the photo set or matching settings.",
            },
        ]
    elif code in runtime_configuration:
        status = "action_required"
        summary = f"The coordinate-system runtime could not validate the map frame [{code}]"
        actions = [
            {
                "code": "repair_dependencies",
                "label": "Repair the managed GDAL coordinate-system runtime before starting a new build.",
            },
        ]
    elif footprint_failure:
        status = "rejected"
        summary = f"Global map placement failed validation [{code}]"
        actions = [
            {
                "code": "inspect_georeference_evidence",
                "label": "Inspect the preserved GPS footprint and global extent evidence; do not assign a CRS manually.",
            },
            {
                "code": "review_photo_gps",
                "label": "Verify the source GPS metadata or use independent control before starting a new build.",
            },
        ]
    else:
        status = "rejected"
        summary = f"Georeferencing was rejected [{code}]"
        actions = [
            {
                "code": "inspect_georeference_evidence",
                "label": "Review the preserved georeference report and correct its specific cause before starting a new build.",
            },
        ]
    return {
        "schema": "dronestrata.pipeline-failure/v1",
        "status": status,
        "category": "georeference",
        "code": code,
        "stage": "georeference",
        "summary": summary,
        "message": str(exc),
        "retryable": False,
        "overrideable": False,
        "evidence": evidence,
        "actions": actions,
    }


def _unexpected_pipeline_failure(exc: Exception, *, run_dir: Path | None = None) -> dict[str, Any]:
    """Convert every uncaught engine error into the durable UI failure contract."""
    georeference_failure = _georeference_pipeline_failure(exc, run_dir=run_dir)
    if georeference_failure is not None:
        return georeference_failure
    evidence: dict[str, Any] = {"exception_type": type(exc).__name__}
    stage: str | None = None
    code = "colmap.unexpected_failure"
    if isinstance(exc, ExternalProcessFailure):
        stage = exc.progress_stage
        code = "colmap.external_process_failed"
        evidence.update({
            "process_stage_label": exc.stage,
            "process_exit_code": exc.exit_code,
            "command": shlex.join(exc.command),
            "output_tail": list(exc.output_tail),
        })
        if exc.process_log is not None:
            evidence["process_log_path"] = str(exc.process_log)
    return {
        "schema": "dronestrata.pipeline-failure/v1",
        "status": "failed",
        "category": "engine",
        "code": code,
        **({"stage": stage} if stage else {}),
        "summary": str(exc) or "The reconstruction engine stopped unexpectedly",
        "message": str(exc) or "The reconstruction engine stopped unexpectedly",
        "exit_code": exc.exit_code if isinstance(exc, ExternalProcessFailure) else None,
        "retryable": True,
        "overrideable": False,
        "evidence": evidence,
        "actions": [{"code": "retry", "label": "Retry build"}],
    }


def _stage_publication_debug_artifacts(
    run_dir: Path,
    staging: Path,
    extra_artifacts: dict[str, Path],
) -> None:
    """Copy the canonical QA bundle into the same publication transaction."""

    publication_bundle = staging / "PublicationBundle"
    publication_bundle.mkdir(parents=True, exist_ok=False)
    canonical_debug_artifacts = {
        "Confidence.tif": run_dir / "ortho_debug" / "confidence.tif",
        "Preview.png": run_dir / "ortho_debug" / "ortho_preview.png",
        "QualityReport.json": run_dir / "ortho_debug" / "stats.json",
        "QA/ExpectedFootprint.tif": run_dir / "ortho_debug" / "expected_footprint.tif",
        "QA/RGBValidity.tif": run_dir / "ortho_debug" / "rgb_validity.tif",
        "QA/DSMRawSupport.tif": run_dir / "ortho_debug" / "dsm_raw_support.tif",
        "QA/DSMBoundedSupport.tif": run_dir / "ortho_debug" / "dsm_bounded_support.tif",
        "QA/DSMSupportOrigin.tif": run_dir / "ortho_debug" / "dsm_support_origin.tif",
        "QA/ValidDensity.tif": run_dir / "ortho_debug" / "valid_density.tif",
        "QA/InternalNoData.tif": run_dir / "ortho_debug" / "internal_nodata.tif",
        "QA/WinnerID.tif": run_dir / "ortho_debug" / "winner_id.tif",
        "QA/OverlapCount.tif": run_dir / "ortho_debug" / "overlap_count.tif",
        "QA/SourceFootprintOverlap.tif": run_dir / "ortho_debug" / "source_footprint_overlap.tif",
        "QA/Footprints.geojson": run_dir / "ortho_debug" / "footprints.geojson",
        "QA/Seamlines.png": run_dir / "ortho_debug" / "seamlines.png",
        "QA/Misregistration.png": run_dir / "ortho_debug" / "overlap_misregistration.png",
        "QA/TargetedInfillPlan.json": run_dir / "ortho_debug" / "targeted_infill_plan.json",
        "QA/TargetedInfill.geojson": run_dir / "ortho_debug" / "targeted_infill.geojson",
        "QA/AcquisitionManifest.json": run_dir / "QA" / "acquisition_manifest.json",
        "QA/AcquisitionBinding.json": run_dir / "QA" / "acquisition_binding.json",
        "QA/AcquisitionLevels.json": run_dir / "QA" / "acquisition_levels.json",
        "QA/AcquisitionOrchestration.json": run_dir / "QA" / "acquisition_orchestration.json",
        "QA/ObservationEvidence.tif": run_dir / "evidence" / "evidence_store.tif",
        "QA/ObservationEvidence.json": run_dir / "evidence" / "evidence_store.json",
        "QA/MultiscaleEvidence.tif": run_dir / "evidence" / "multiscale_evidence.tif",
        "QA/MultiscaleEvidence.json": run_dir / "evidence" / "multiscale_evidence.json",
        "QA/PreviewCheckerboard.png": run_dir / "ortho_debug" / "ortho_preview_checkerboard.png",
        "QA/PreviewBlack.png": run_dir / "ortho_debug" / "ortho_preview_black.png",
        "QA/PreviewWhite.png": run_dir / "ortho_debug" / "ortho_preview_white.png",
    }
    for relative_name, source in canonical_debug_artifacts.items():
        if not source.is_file():
            if relative_name in {"Confidence.tif", "Preview.png", "QualityReport.json"}:
                raise FileNotFoundError(f"Required publication artifact is missing: {source}")
            continue
        staged_artifact = publication_bundle / relative_name
        staged_artifact.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, staged_artifact)
        extra_artifacts[relative_name] = staged_artifact


def _build_multiscale_run_evidence(
    run_dir: Path,
    *,
    stop_event: threading.Event,
) -> Iterator[dict[str, Any]]:
    """Rebuild content-bound observation and level evidence after rasterization."""

    checkpoint_path = run_dir / POST_DENSE_CHECKPOINT_RELATIVE_PATH
    if not checkpoint_path.is_file():
        raise RuntimeError(
            "Hierarchical product evidence requires the content-bound post-dense checkpoint; "
            "the acquisition-aware product was refused."
        )
    yield from _stream(
        _env_run(
            "python",
            "-m",
            "dronestrata.evidence.store",
            "build",
            "--run-dir",
            str(run_dir),
        ),
        "Building multiscale raster evidence",
        run_dir,
        progress_stage="inspect_outputs",
        stop_event=stop_event,
    )
    required_evidence = (
        run_dir / "evidence" / "evidence_store.tif",
        run_dir / "evidence" / "evidence_store.json",
        run_dir / "evidence" / "multiscale_evidence.tif",
        run_dir / "evidence" / "multiscale_evidence.json",
        run_dir / "QA" / "multiscale_evidence.json",
    )
    missing_evidence = [str(path) for path in required_evidence if not path.is_file()]
    if missing_evidence:
        raise RuntimeError(
            "Hierarchical evidence builder omitted required artifacts: "
            + ", ".join(missing_evidence)
        )


def _build_publication_bundle(
    temporary: Path,
    destination: Path,
    contract: Mapping[str, Any],
    *,
    metric_definition_version: str | None,
    stop_event: threading.Event | None,
) -> dict[str, Any]:
    """Bind every published companion file to the validated raster bytes."""

    ortho = dict((contract.get("artifacts") or {}).get("ortho") or {})
    ortho_digest = str(ortho.get("content_sha256") or "")
    preview_path = temporary / "Preview.png"
    report_path = temporary / "QualityReport.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        preview_evidence = report["preview"]
        expected_dimensions = [int(value) for value in preview_evidence["dimensions_px"]]
        expected_pixel_digest = str(preview_evidence["rgba_pixel_sha256"])
        if (
            preview_evidence.get("schema") != "dronestrata.raster-preview/v1"
            or preview_evidence.get("pixel_encoding") != "row-major-rgba8"
            or len(expected_dimensions) != 2
            or any(value <= 0 for value in expected_dimensions)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_pixel_digest)
        ):
            raise ValueError("Quality report has an invalid preview-render record")
        with Image.open(preview_path) as image:
            image.load()
            actual_dimensions = [int(image.width), int(image.height)]
            actual_mode = str(image.mode)
            actual_pixel_digest = hashlib.sha256(image.tobytes()).hexdigest()
        if actual_mode != "RGBA" or actual_dimensions != expected_dimensions:
            raise ValueError(
                f"Preview decoded as {actual_mode} {actual_dimensions}; expected RGBA {expected_dimensions}"
            )
        if actual_pixel_digest != expected_pixel_digest:
            raise ValueError("Preview pixels differ from the final orthomosaic preview recorded by QA")
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot bind the browser preview to final raster evidence: {exc}") from exc
    canonical_roles = {
        "Confidence.tif": "confidence",
        "Preview.png": "preview",
        "QualityReport.json": "quality_report",
        "QA/ExpectedFootprint.tif": "expected_footprint",
        "QA/RGBValidity.tif": "rgb_validity",
        "QA/DSMRawSupport.tif": "dsm_raw_support",
        "QA/DSMBoundedSupport.tif": "dsm_bounded_support",
        "QA/DSMSupportOrigin.tif": "dsm_support_origin",
        "QA/ValidDensity.tif": "valid_density",
        "QA/InternalNoData.tif": "internal_nodata",
        "QA/WinnerID.tif": "winner_id",
        "QA/OverlapCount.tif": "overlap_count",
        "QA/SourceFootprintOverlap.tif": "source_footprint_overlap",
        "QA/Footprints.geojson": "source_footprints",
        "QA/Seamlines.png": "seamlines",
        "QA/Misregistration.png": "misregistration",
        "QA/TargetedInfillPlan.json": "targeted_infill_plan",
        "QA/TargetedInfill.geojson": "targeted_infill_map",
        "QA/PreviewCheckerboard.png": "preview_checkerboard",
        "QA/PreviewBlack.png": "preview_black",
        "QA/PreviewWhite.png": "preview_white",
        "DenseCloud.laz": "dense_cloud",
        "DenseCloud.validation.json": "dense_cloud_validation",
    }
    artifacts: dict[str, dict[str, Any]] = {}
    for source in sorted(temporary.rglob("*"), key=lambda item: item.relative_to(temporary).as_posix()):
        if not source.is_file():
            continue
        relative = source.relative_to(temporary).as_posix()
        if relative in {"Orthomosaic.tif", "DSM.tif"}:
            continue
        stat = source.stat()
        role = canonical_roles.get(relative)
        if role is None:
            role = re.sub(r"[^a-z0-9]+", "_", relative.casefold()).strip("_")
        if not role or role in artifacts:
            raise ValueError(f"Publication bundle has a duplicate or invalid role for {relative}")
        artifacts[role] = {
            "path": str(destination / relative),
            "relative_path": relative,
            "content_sha256": _checkpoint_file_digest(source, stop_event),
            "byte_size": int(stat.st_size),
            "source_orthomosaic_sha256": ortho_digest,
        }
    preview_artifact = artifacts.get("preview") or {}
    return {
        "schema": "dronestrata.product-bundle/v1",
        "run_id": str(contract.get("run_id") or ""),
        "source_orthomosaic_sha256": ortho_digest,
        "metric_definition_version": metric_definition_version,
        "preview_render_contract": {
            "schema": "dronestrata.preview-render-contract/v1",
            "source_orthomosaic_sha256": ortho_digest,
            "preview_content_sha256": preview_artifact.get("content_sha256"),
            "dimensions_px": expected_dimensions,
            "mode": "RGBA",
            "alpha": "straight_unpremultiplied_0_or_255",
            "pixel_encoding": "row-major-rgba8",
            "rgba_pixel_sha256": expected_pixel_digest,
            "sampling": "nearest_pixel_at_fixed_stride",
            "downsample_factor": int(preview_evidence["downsample_factor"]),
        },
        "artifacts": artifacts,
    }


def _combined_validation_failures(
    stats: Mapping[str, Any],
    registration: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Keep stage-level QA evidence attached to the final product exactly once."""

    failures: list[dict[str, Any]] = []
    known_codes: set[str] = set()
    for document in (stats, registration):
        for failure in document.get("validation_failures") or []:
            if not isinstance(failure, Mapping):
                continue
            code = str(failure.get("code") or "")
            if code and code in known_codes:
                continue
            failures.append(dict(failure))
            if code:
                known_codes.add(code)
    return failures


_ATTEMPT_SUMMARY_KEYS = (
    "name",
    "matching",
    "model",
    "registered_images",
    "registration_ratio",
    "aoi_extent_ratio",
    "passes_registration_gate",
    "passes_aoi_gate",
    "passes_reconstruction_gates",
    "error",
)


def _reconstruction_attempt_summary(attempt: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if attempt is None:
        return None
    return {key: attempt[key] for key in _ATTEMPT_SUMMARY_KEYS if key in attempt}


def _reconcile_acquisition_orchestration(
    orchestration: Mapping[str, Any],
    *,
    selected_model: str,
    attempts: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Rewrite the orchestration record when it vouches for a displaced model.

    The record asserts one authoritative all-level bundle.  When any recovery
    or refinement attempt is selected in its place, the record must say so
    (status, ``authoritative: false``, the winning attempt and the recorded
    reason) instead of continuing to assert bounded-manifest completeness for
    a model it never produced.  Returns the rewritten record, or None when the
    selected model is the vouched-for one and nothing changes.
    """

    authoritative_model = orchestration.get("authoritative_model")
    if not isinstance(authoritative_model, str) or not authoritative_model:
        raise ValueError("Acquisition orchestration record does not name its authoritative model")
    if str(selected_model) == authoritative_model:
        return None
    winning: Mapping[str, Any] | None = None
    authoritative_attempt: Mapping[str, Any] | None = None
    for attempt in attempts:
        if not isinstance(attempt, Mapping):
            continue
        if authoritative_attempt is None and attempt.get("name") == "hierarchy_authoritative_bundle":
            authoritative_attempt = attempt
        if winning is None and attempt.get("selected") is True and attempt.get("model") == str(selected_model):
            winning = attempt
    if winning is None:
        for attempt in attempts:
            if not isinstance(attempt, Mapping):
                continue
            component_models = {
                component.get("model")
                for component in (attempt.get("components") or [])
                if isinstance(component, Mapping)
            }
            if str(selected_model) in component_models:
                winning = attempt
                break
    winning_name = str((winning or {}).get("name") or "unknown")
    winning_matching = str((winning or {}).get("matching") or "unknown")
    if authoritative_attempt is not None and authoritative_attempt.get("passes_reconstruction_gates") is False:
        reason = (
            "the authoritative all-level bundle failed the recorded reconstruction gates "
            f"(passes_registration_gate={authoritative_attempt.get('passes_registration_gate')}, "
            f"passes_aoi_gate={authoritative_attempt.get('passes_aoi_gate')}, "
            "passes_reconstruction_gates=False); "
            f"the {winning_name!r} attempt ({winning_matching}) was selected in its place"
        )
    else:
        reason = (
            f"the {winning_name!r} attempt ({winning_matching}) was selected over the "
            "authoritative all-level bundle by the recorded selection rule"
        )
    return {
        **dict(orchestration),
        "status": ACQUISITION_ORCHESTRATION_SUPERSEDED,
        "authoritative": False,
        "superseded": {
            "selected_model": str(selected_model),
            "authoritative_model": authoritative_model,
            "winning_attempt": _reconstruction_attempt_summary(winning),
            "authoritative_attempt": _reconstruction_attempt_summary(authoritative_attempt),
            "reason": reason,
        },
    }


def _reconcile_acquisition_orchestration_record(
    path: Path,
    *,
    selected_model: str,
    attempts: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Reconcile the on-disk record; returns the rewritten record or None."""

    orchestration = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(orchestration, Mapping):
        raise ValueError("Acquisition orchestration record is not an object")
    rewritten = _reconcile_acquisition_orchestration(
        orchestration,
        selected_model=selected_model,
        attempts=attempts,
    )
    if rewritten is not None:
        _write_json_atomic(path, rewritten)
    return rewritten


def _acquisition_orchestration_publication_issue(
    orchestration: Mapping[str, Any],
    *,
    selected_model: str | None,
) -> str | None:
    """Explain why acquisition evidence cannot attach to the published model.

    None means the record vouches for exactly the published model.  Anything
    else is a fail-closed refusal with the operator's escapes named.
    """

    status = orchestration.get("status")
    authoritative_model = orchestration.get("authoritative_model")
    superseded = orchestration.get("superseded")
    detail: str | None = None
    if status != ACQUISITION_ORCHESTRATION_COMPLETE or orchestration.get("authoritative") is False:
        detail = (
            f"the orchestration record status is {status!r}"
            + (
                f", not {ACQUISITION_ORCHESTRATION_COMPLETE!r}"
                if status != ACQUISITION_ORCHESTRATION_COMPLETE
                else " but the record is marked non-authoritative"
            )
        )
        if isinstance(superseded, Mapping):
            winning = superseded.get("winning_attempt")
            winning_name = (
                str(winning.get("name") or "unknown") if isinstance(winning, Mapping) else "unknown"
            )
            detail += (
                f" (the authoritative bundle {superseded.get('authoritative_model')!r} was superseded by "
                f"the {winning_name!r} attempt: {superseded.get('reason')})"
            )
    elif not isinstance(authoritative_model, str) or not authoritative_model:
        detail = "the orchestration record does not name its authoritative model"
    elif not selected_model:
        detail = (
            "the published reconstruction identity is not recorded "
            "(QA/registration.json has no selected_component)"
        )
    elif str(selected_model) != authoritative_model:
        detail = (
            f"the published reconstruction {str(selected_model)!r} is not the recorded "
            f"authoritative all-level bundle {authoritative_model!r}"
        )
    if detail is None:
        return None
    return (
        f"Hierarchical product publication was refused: {detail}. The acquisition-evidence claim can "
        "only attach to the model the orchestration record vouches for. Escapes: rerun with recovery "
        "matching set to Off so the authoritative bundle is the only candidate (its registration "
        "shortfall stays an overridable QA gate); rerun without the acquisition manifest (ordinary "
        "matching, and the product carries no acquisition claim); or re-fly the acquisition so the "
        "bounded hierarchy registers on its own."
    )


def _acquisition_orchestration_superseded_failure(
    superseded_orchestration: Mapping[str, Any],
    *,
    selected_model: str,
) -> PipelineStageFailure:
    """Stop before dense work: the product could never carry the acquisition claim."""

    message = _acquisition_orchestration_publication_issue(
        superseded_orchestration,
        selected_model=selected_model,
    ) or "Hierarchical product publication was refused: the orchestration record was superseded."
    superseded = superseded_orchestration.get("superseded")
    return PipelineStageFailure({
        "schema": "dronestrata.pipeline-failure/v1",
        "status": "action_required",
        "category": "provenance",
        "code": "acquisition_orchestration_superseded",
        "stage": "solve_cameras",
        "summary": (
            "Recovery replaced the authoritative all-level bundle "
            "[acquisition_orchestration_superseded]"
        ),
        "message": message,
        "retryable": True,
        "overrideable": False,
        "evidence": {
            "selected_model": selected_model,
            "orchestration_status": superseded_orchestration.get("status"),
            "superseded": dict(superseded) if isinstance(superseded, Mapping) else None,
        },
        "actions": [
            {
                "code": "rebuild_recovery_off",
                "label": "Rebuild with recovery matching Off (authoritative bundle only)",
            },
            {
                "code": "rebuild_without_acquisition_manifest",
                "label": "Rebuild without the acquisition manifest (no acquisition claim)",
            },
            {
                "code": "refly_acquisition",
                "label": "Re-fly the acquisition so the bounded hierarchy registers on its own",
                "mode": "recapture",
            },
        ],
    })


def _product_acquisition_evidence(
    run_dir: Path,
    *,
    selected_model: str | None,
    registered_image_count: int | None = None,
) -> dict[str, Any] | None:
    """Collect the content-bound acquisition evidence the product may claim.

    ``registered_image_count`` is the published reconstruction's registered
    image count from QA/registration.json; the evidence summary's dropout
    block is reconciled against it and against the capture binding because
    the summary document itself is not content-bound.
    """

    manifest_path = run_dir / "QA" / "acquisition_manifest.json"
    binding_path = run_dir / "QA" / "acquisition_binding.json"
    orchestration_path = run_dir / "QA" / "acquisition_orchestration.json"
    if not manifest_path.is_file() and not binding_path.is_file() and not orchestration_path.is_file():
        return None
    if not all(path.is_file() for path in (manifest_path, binding_path, orchestration_path)):
        raise ValueError("Hierarchical acquisition evidence is incomplete; product publication was refused")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    orchestration = json.loads(orchestration_path.read_text(encoding="utf-8"))
    from .acquisition import acquisition_document_digest, validate_acquisition_manifest

    validation = validate_acquisition_manifest(manifest)
    if not validation["ok"]:
        raise ValueError("Acquisition evidence manifest is invalid: " + "; ".join(validation["errors"]))
    if not isinstance(binding, Mapping) or not isinstance(binding.get("integrity"), Mapping):
        raise ValueError("Acquisition binding record is not an object with an integrity record")
    binding_integrity = binding["integrity"]
    binding_digest = acquisition_document_digest(binding)
    if binding_integrity.get("sha256") != binding_digest:
        raise ValueError("Acquisition binding changed after capture-to-plan binding")
    if binding.get("manifest_sha256") != manifest["integrity"]["sha256"]:
        raise ValueError("Acquisition binding belongs to a different manifest")
    if not isinstance(orchestration, Mapping):
        raise ValueError("Acquisition orchestration record is not an object")
    orchestration_issue = _acquisition_orchestration_publication_issue(
        orchestration,
        selected_model=selected_model,
    )
    if orchestration_issue is not None:
        raise ValueError(orchestration_issue)
    if orchestration.get("manifest_sha256") != manifest["integrity"]["sha256"]:
        raise ValueError("Acquisition orchestration belongs to a different manifest")
    level_counts: dict[str, int] = defaultdict(int)
    for image in manifest.get("images") or []:
        if isinstance(image, Mapping):
            level_counts[str(image.get("level_id") or "unknown")] += 1
    raster_summary_path = run_dir / "QA" / "multiscale_evidence.json"
    raster_path = run_dir / "evidence" / "multiscale_evidence.tif"
    if not raster_summary_path.is_file() or not raster_path.is_file():
        raise ValueError("Hierarchical acquisition has no content-bound multiscale raster evidence")
    loaded = json.loads(raster_summary_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError("Multiscale raster evidence summary is invalid")
    raster_summary: Mapping[str, Any] = loaded
    if raster_summary.get("schema") != "dronestrata.multiscale-raster-evidence/v1":
        raise ValueError("Multiscale raster evidence has an unsupported schema")
    if raster_summary.get("manifest_sha256") != manifest["integrity"]["sha256"]:
        raise ValueError("Multiscale raster evidence belongs to a different acquisition manifest")
    if raster_summary.get("binding_sha256") != binding_digest:
        raise ValueError("Multiscale raster evidence belongs to a different capture binding")
    if raster_summary.get("synthetic_observations_count_as_independent") is not False:
        raise ValueError("Multiscale raster evidence assigned independent credit to synthetic observations")
    if raster_summary.get("raster_sha256") != _sha256_file(raster_path):
        raise ValueError("Multiscale raster evidence changed after its summary was written")
    fine_fraction = float(raster_summary.get("fine_measured_geometry_fraction", 0.0))
    coarse_fraction = float(raster_summary.get("coarse_fallback_geometry_fraction", 0.0))
    unresolved_fraction = float(raster_summary.get("unresolved_geometry_fraction", 1.0))
    if not (math.isfinite(fine_fraction) and 0.0 <= fine_fraction <= 1.0):
        raise ValueError("Fine measured geometry fraction is invalid")
    if not (math.isfinite(coarse_fraction) and 0.0 <= coarse_fraction <= 1.0):
        raise ValueError("Coarse fallback geometry fraction is invalid")
    if not (math.isfinite(unresolved_fraction) and 0.0 <= unresolved_fraction <= 1.0):
        raise ValueError("Unresolved geometry fraction is invalid")
    if fine_fraction + coarse_fraction + unresolved_fraction > 1.0 + 1e-6:
        raise ValueError("Multiscale geometry-source fractions are inconsistent")
    # The evidence builder tolerates bound captures that failed to register
    # and records the shortfall verbatim; the tier consumes that fact, so an
    # evidence summary that does not record it cannot support a claim.
    registration_dropout = raster_summary.get("registration_dropout")
    if not isinstance(registration_dropout, Mapping) or not isinstance(registration_dropout.get("present"), bool):
        raise ValueError(
            "Multiscale raster evidence does not record capture-registration dropout; "
            "rebuild the evidence with the current builder"
        )
    # The summary is not content-bound, so its counts are reconciled against
    # the two records that are: the capture binding (bound files) and the
    # published reconstruction (registered images).  A stale or edited
    # summary cannot then keep a survey claim over captures that dropped out.
    bound_filenames = binding.get("filename_by_image_id")
    if not isinstance(bound_filenames, Mapping) or not bound_filenames:
        raise ValueError("Acquisition binding names no captured files")
    bound_names = {str(name) for name in bound_filenames.values()}
    counts: dict[str, int] = {}
    for key in ("bound_image_count", "registered_image_count", "dropped_image_count"):
        value = registration_dropout.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Multiscale raster evidence records an invalid registration dropout {key}")
        counts[key] = int(value)
    dropped_filenames = registration_dropout.get("dropped_filenames")
    if not isinstance(dropped_filenames, list) or any(not isinstance(name, str) for name in dropped_filenames):
        raise ValueError("Multiscale raster evidence records invalid registration dropout filenames")
    dropped_names = {str(name) for name in dropped_filenames}
    if len(dropped_names) != len(dropped_filenames) or len(dropped_filenames) != counts["dropped_image_count"]:
        raise ValueError("Registration dropout filenames do not match the recorded dropped image count")
    if counts["bound_image_count"] != len(bound_names) or counts["bound_image_count"] != int(
        binding.get("captured_file_count") or -1
    ):
        raise ValueError(
            "Registration dropout bound image count "
            f"{counts['bound_image_count']} does not match the capture binding ({len(bound_names)} bound files)"
        )
    if counts["registered_image_count"] + counts["dropped_image_count"] != counts["bound_image_count"]:
        raise ValueError("Registration dropout counts do not add up to the bound capture")
    if not dropped_names <= bound_names:
        raise ValueError("Registration dropout names files outside the capture binding")
    if registration_dropout["present"] is not (counts["dropped_image_count"] > 0):
        raise ValueError("Registration dropout presence flag contradicts its dropped image count")
    if isinstance(registered_image_count, bool) or not isinstance(registered_image_count, int):
        raise ValueError(
            "The published reconstruction's registered image count is not recorded; "
            "capture-registration dropout cannot be reconciled"
        )
    if counts["registered_image_count"] != int(registered_image_count):
        raise ValueError(
            "Registration dropout registered image count "
            f"{counts['registered_image_count']} does not match the published reconstruction "
            f"({int(registered_image_count)} registered images)"
        )
    return {
        "schema": "dronestrata.product-acquisition-evidence/v1",
        "manifest_sha256": manifest["integrity"]["sha256"],
        "binding_sha256": binding_digest,
        "orchestration_status": orchestration["status"],
        "authoritative_model": orchestration.get("authoritative_model"),
        "registration_dropout": dict(registration_dropout),
        "target_product_tier": manifest.get("target_product_tier"),
        "level_count": len(manifest.get("levels") or []),
        "image_count_by_level": dict(sorted(level_counts.items())),
        "geometry_source": "accepted_measured_camera_rays",
        "texture_source": "winner_measured_image_through_accepted_geometry",
        "synthetic_observations_count_as_independent": False,
        "multiscale_raster_sha256": raster_summary["raster_sha256"],
        "fine_measured_geometry_fraction": fine_fraction,
        "coarse_fallback_geometry_fraction": coarse_fraction,
        "unresolved_geometry_fraction": unresolved_fraction,
        "effective_texture_gsd": dict(raster_summary.get("effective_texture_gsd") or {}),
        "effective_geometry_gsd": dict(raster_summary.get("effective_geometry_gsd") or {}),
        "view_count_by_level": dict(raster_summary.get("view_count_by_level") or {}),
        "surface_uncertainty": dict(raster_summary.get("surface_uncertainty") or {}),
        "gsd_basis": raster_summary.get("gsd_basis"),
        "coarse_surface_policy": "prior_or_explicit_qualified_fallback_only",
    }


def _validate_and_publish(
    ortho: Path,
    dsm: Path,
    run_dir: Path,
    *,
    engine: str,
    dataset: Mapping[str, Any],
    require_utm: bool,
    qa_overrides: Mapping[str, object] | None,
    qa: Mapping[str, Any],
    baseline: Path | None = None,
    stop_event: threading.Event | None = None,
    extra_artifacts: Mapping[str, Path] | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    from .product_contract import (
        build_product_contract,
        commit_product_directory,
        gate_against_baseline,
        gate_against_golden,
        override_qa_failures,
        quarantine_artifacts,
        write_product_contract,
    )

    stats_path = run_dir / "ortho_debug" / "stats.json"
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        stats = {}
    registration = dict(qa.get("registration") or {})
    qa_failures = _combined_validation_failures(stats, registration)
    failure_codes = {str(failure.get("code")) for failure in qa_failures}
    ratio = registration.get("registration_ratio")
    minimum = registration.get("min_registration_ratio")
    if (isinstance(ratio, (int, float)) and isinstance(minimum, (int, float))
            and ratio < minimum and "partial_registration" not in failure_codes):
        qa_failures.append({
            "code": "partial_registration",
            "message": f"Only {ratio:.1%} of source photos registered",
            "overrideable": True,
            "context": registration,
        })
    extent = registration.get("aoi_extent_ratio")
    min_extent = registration.get("min_aoi_extent_ratio")
    if (isinstance(extent, (int, float)) and isinstance(min_extent, (int, float))
            and extent < min_extent and "aoi_coverage" not in failure_codes):
        qa_failures.append({
            "code": "aoi_coverage",
            "message": f"Registered photos span only {extent:.1%} of the source GPS extent",
            "overrideable": True,
            "context": registration,
        })
    georeference = registration.get("georeference")
    if isinstance(georeference, Mapping) and georeference.get("ok"):
        # The v1 global-frame solver has already enforced its robust residual,
        # inlier, span, and degeneracy gates. Its raw COLMAP scale is arbitrary
        # by definition and must not be compared with the old post-ENU ~1 scale.
        if georeference.get("schema") != "dronestrata.georeference/v1":
            rmse = georeference.get("rmse_m")
            if isinstance(rmse, (int, float)) and rmse > 8.0:
                qa_failures.append({
                    "code": "georeference_residual",
                    "message": f"Camera/GPS control fit RMSE is {rmse:.2f} m",
                    "overrideable": True,
                    "context": dict(georeference),
                })
            scale = georeference.get("scale")
            if isinstance(scale, (int, float)) and not 0.8 <= scale <= 1.2:
                qa_failures.append({
                    "code": "georeference_scale",
                    "message": f"Camera/GPS control fit changed reconstruction scale to {scale:.3f}",
                    "overrideable": True,
                    "context": dict(georeference),
                })
    elif isinstance(georeference, Mapping):
        qa_failures.append({
            "code": "georeference_control_fit",
            "message": "The UTM grid could not be verified against camera/GPS controls",
            "overrideable": False,
            "context": dict(georeference),
        })
    overrides = {
        str(code): ({"reason": "Explicit operator override", "actor": "user"} if value is True else value)
        for code, value in (qa_overrides or {}).items()
        if value
    }
    selected_component = registration.get("selected_component")
    registered_images = registration.get("registered_images")
    acquisition_evidence = _product_acquisition_evidence(
        run_dir,
        selected_model=str(selected_component) if selected_component else None,
        registered_image_count=(
            int(registered_images)
            if isinstance(registered_images, int) and not isinstance(registered_images, bool)
            else None
        ),
    )
    contract = build_product_contract(
        engine=engine,
        dataset=dataset,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=stats,
        qa_hotspots=stats.get("crop_checks") or (),
        qa_failures=qa_failures,
        overrides=overrides,
        run_id=run_dir.name,
        tier_facts={
            # Classical evidence throughout until a learned-sparse or
            # monocular-fill producer records otherwise (plan S1/S3 wiring).
            "sparse_origin": "classical",
            "monocular_fill_present": False,
            "coarse_fallback_present": bool(
                acquisition_evidence is not None
                and float(acquisition_evidence.get("coarse_fallback_geometry_fraction") or 0.0) > 0.0
            ),
            "fine_geometry_incomplete": bool(
                acquisition_evidence is not None
                and float(acquisition_evidence.get("fine_measured_geometry_fraction") or 0.0) < 1.0 - 1e-9
            ),
            **(
                {
                    "acquisition_target_tier": acquisition_evidence.get("target_product_tier"),
                    # Recorded by the evidence builder; caps the claim at
                    # qualified_fallback and leaves the overridable
                    # partial_registration gate above untouched.
                    "capture_registration_dropout": bool(
                        acquisition_evidence["registration_dropout"]["present"]
                    ),
                }
                if acquisition_evidence is not None else {}
            ),
        },
        acquisition_evidence=acquisition_evidence,
        require_utm=require_utm,
        require_dsm_nodata=True,
        stop_event=stop_event,
    )
    if (run_dir / ".accuracy/binding.json").is_file():
        from .delivery_accuracy import attach
        attach(run_dir, contract, ortho, dsm)
    if contract["state"] == "accepted":
        contract = gate_against_baseline(contract, baseline, overrides=overrides)
    if contract["state"] == "accepted":
        contract = gate_against_golden(
            contract,
            candidate_ortho=ortho,
            dataset_digest=str(dataset.get("digest") or "") if isinstance(dataset, Mapping) else None,
            output_dir=run_dir / "QA",
            overrides=overrides,
            audit_runner=_run_common_domain_audit_in_env,
        )
    if _override_enabled(qa_overrides, "*"):
        contract = override_qa_failures(
            contract,
            "*",
            reason="Explicit operator override of all QA suggestions",
        )

    contract_path = run_dir / "QA" / "product_contract.json"
    contract_path.parent.mkdir(exist_ok=True)
    if contract["state"] == "accepted":
        destination = run_dir / "products"
        if destination.exists():
            raise FileExistsError(f"Refusing to replace an existing published product: {destination}")
        temporary = run_dir / f".products-{uuid.uuid4().hex}"
        temporary.mkdir()
        try:
            prepared_ortho = temporary / "Orthomosaic.tif"
            prepared_dsm = temporary / "DSM.tif"
            os.replace(ortho, prepared_ortho)
            os.replace(dsm, prepared_dsm)
            for relative_name, source in (extra_artifacts or {}).items():
                relative = Path(relative_name)
                if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                    raise ValueError(f"Unsafe product artifact path: {relative_name}")
                if relative.as_posix() in {"Orthomosaic.tif", "DSM.tif"}:
                    raise ValueError(f"Extra artifact collides with a validated raster: {relative_name}")
                source = Path(source)
                if not source.exists():
                    raise FileNotFoundError(source)
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise FileExistsError(f"Duplicate product artifact path: {relative_name}")
                os.replace(source, target)
            published_ortho = destination / "Orthomosaic.tif"
            published_dsm = destination / "DSM.tif"
            contract["artifacts"]["ortho"]["path"] = str(published_ortho)
            contract["artifacts"]["dsm"]["path"] = str(published_dsm)
            if extra_artifacts is not None:
                contract["bundle"] = _build_publication_bundle(
                    temporary,
                    destination,
                    contract,
                    metric_definition_version=(
                        str(stats.get("metric_definition_version"))
                        if stats.get("metric_definition_version") is not None
                        else None
                    ),
                    stop_event=stop_event,
                )
            commit_product_directory(temporary, destination, contract, contract_path, stop_event=stop_event)
        except Exception:
            if temporary.exists():
                quarantine_artifacts(temporary, run_dir / "quarantine", reason="publication-failed")
            raise
        shutil.rmtree(run_dir / ".staging", ignore_errors=True)
        return contract, published_ortho, published_dsm

    write_product_contract(contract, contract_path)
    staging = run_dir / ".staging"
    quarantine = quarantine_artifacts(
        staging,
        run_dir / "quarantine",
        reason=f"product-{contract['state']}",
        contract=contract,
    )
    contract["artifacts"]["ortho"]["path"] = str(quarantine / ortho.name)
    contract["artifacts"]["dsm"]["path"] = str(quarantine / dsm.name)
    write_product_contract(contract, contract_path)
    return contract, None, None


# Dense-stereo tiers: (max_image_size, geom_consistency). Higher = denser/solider
# ortho, slower. The single-GPU-bound dense stage dominates wall-clock.
_DENSE_TIERS = {"fast": (1000, False), "balanced": (1600, True), "high": (2400, True)}
_DENSE_FUSION_MIN_POINTS = 10_000
_DENSE_FUSION_MIN_POINTS_PER_IMAGE = 1_000
_DENSE_FUSION_MIN_POINTS_PER_SQUARE_METRE = 2.0
_DENSE_FUSION_PROFILES: dict[str, dict[str, float | int]] = {
    # Fine-output DSMs require spatially complete *direct* geometric support.
    # The July 2026 forest ablation increased direct expected-domain support
    # from 61.6% to 84.9%, while LiDAR disagreement stayed materially below
    # the old bounded interpolation (NMAD 0.728 m vs 2.381 m on the shared
    # two-view comparison domain).  Agreement limits remain the conservative
    # three-view profile's 3 px / 3% / 20 degrees; only the observation count
    # changes from three to two.
    "native_detail_geometric": {
        "min_num_pixels": 2,
        "max_reproj_error": 3.0,
        "max_depth_error": 0.03,
        "max_normal_error": 20.0,
    },
    # This is deliberately narrower than the last-resort canopy profile. It
    # recovers spatial completeness while retaining three-view consensus and
    # materially tighter geometric agreement on the July 2026 forest case.
    "spatially_balanced_photometric": {
        "min_num_pixels": 3,
        "max_reproj_error": 3.0,
        "max_depth_error": 0.03,
        "max_normal_error": 20.0,
    },
    "canopy_tolerant_photometric": {
        "min_num_pixels": 2,
        "max_reproj_error": 4.0,
        "max_depth_error": 0.05,
        "max_normal_error": 30.0,
    },
}


def _dense_fusion_profile_for_request(
    dense_quality: str,
    ortho_resolution_m: float,
) -> str | None:
    """Select a named dense profile without altering the 6.6 cm workflow."""

    resolution = float(ortho_resolution_m)
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Orthomosaic resolution must be positive and finite")
    _, geometric_consistency = _DENSE_TIERS.get(
        str(dense_quality),
        _DENSE_TIERS["balanced"],
    )
    if geometric_consistency and resolution < 0.05:
        return "native_detail_geometric"
    return None
_PLY_SCALAR_BYTES = {
    "char": 1,
    "int8": 1,
    "uchar": 1,
    "uint8": 1,
    "short": 2,
    "int16": 2,
    "ushort": 2,
    "uint16": 2,
    "int": 4,
    "int32": 4,
    "uint": 4,
    "uint32": 4,
    "float": 4,
    "float32": 4,
    "double": 8,
    "float64": 8,
}
_PLY_SCALAR_FORMAT = {
    "char": "b",
    "int8": "b",
    "uchar": "B",
    "uint8": "B",
    "short": "h",
    "int16": "h",
    "ushort": "H",
    "uint16": "H",
    "int": "i",
    "int32": "i",
    "uint": "I",
    "uint32": "I",
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
}


def _binary_ply_vertex_summary(
    path: Path,
    *,
    crop_bounds_xyz: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Read enough of a COLMAP PLY to prove its vertex payload is complete."""

    normalised_crop: tuple[tuple[float, float], ...] | None = None
    if crop_bounds_xyz is not None:
        try:
            candidate = tuple(
                (float(axis_bounds[0]), float(axis_bounds[1]))
                for axis_bounds in crop_bounds_xyz
            )
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("dense crop bounds must contain three finite [minimum, maximum] pairs") from exc
        if (
            len(candidate) != 3
            or any(
                not math.isfinite(lower)
                or not math.isfinite(upper)
                or upper <= lower
                for lower, upper in candidate
            )
        ):
            raise ValueError("dense crop bounds must contain three finite increasing ranges")
        normalised_crop = candidate

    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("missing PLY signature")
        ply_format = ""
        vertex_count: int | None = None
        vertex_stride = 0
        vertex_properties: set[str] = set()
        coordinate_layout: dict[str, tuple[int, str]] = {}
        current_element = ""
        header_bytes = stream.tell()
        for _ in range(512):
            raw = stream.readline(16_385)
            if not raw or len(raw) > 16_384:
                raise ValueError("truncated or oversized PLY header")
            header_bytes = stream.tell()
            try:
                line = raw.decode("ascii").strip()
            except UnicodeDecodeError as exc:
                raise ValueError("non-ASCII PLY header") from exc
            fields = line.split()
            if not fields or fields[0] in {"comment", "obj_info"}:
                continue
            if fields[0] == "format" and len(fields) == 3:
                ply_format = fields[1]
            elif fields[0] == "element" and len(fields) == 3:
                current_element = fields[1]
                if current_element == "vertex":
                    try:
                        vertex_count = int(fields[2])
                    except ValueError as exc:
                        raise ValueError("invalid PLY vertex count") from exc
            elif fields[0] == "property" and current_element == "vertex":
                if len(fields) != 3 or fields[1] == "list":
                    raise ValueError("unsupported PLY vertex property")
                try:
                    scalar_bytes = _PLY_SCALAR_BYTES[fields[1]]
                except KeyError as exc:
                    raise ValueError(f"unsupported PLY scalar type: {fields[1]}") from exc
                if fields[2] in {"x", "y", "z"}:
                    coordinate_layout[fields[2]] = (vertex_stride, fields[1])
                vertex_stride += scalar_bytes
                vertex_properties.add(fields[2])
            elif fields[0] == "end_header":
                break
        else:
            raise ValueError("PLY header is too long")

    if ply_format not in {"binary_little_endian", "binary_big_endian"}:
        raise ValueError(f"unsupported PLY format: {ply_format or 'missing'}")
    if vertex_count is None or vertex_count < 0:
        raise ValueError("missing or invalid PLY vertex count")
    if not {"x", "y", "z"}.issubset(vertex_properties) or vertex_stride <= 0:
        raise ValueError("PLY vertex records do not contain 3D coordinates")
    file_bytes = path.stat().st_size
    minimum_file_bytes = header_bytes + vertex_count * vertex_stride
    if file_bytes < minimum_file_bytes:
        raise ValueError(
            f"truncated PLY vertex payload ({file_bytes} bytes; expected at least {minimum_file_bytes})"
        )
    crop_retained_point_count: int | None = None
    if normalised_crop is not None and vertex_count:
        endian = "<" if ply_format == "binary_little_endian" else ">"
        retained = 0
        nonfinite = 0
        records_remaining = vertex_count
        with path.open("rb") as stream:
            stream.seek(header_bytes)
            while records_remaining:
                record_count = min(records_remaining, 65_536)
                payload = stream.read(record_count * vertex_stride)
                if len(payload) != record_count * vertex_stride:
                    raise ValueError("truncated PLY record while auditing crop retention")
                inside = np.ones(record_count, dtype=bool)
                finite = np.ones(record_count, dtype=bool)
                for axis_index, axis in enumerate(("x", "y", "z")):
                    offset, scalar_type = coordinate_layout[axis]
                    values = np.ndarray(
                        shape=(record_count,),
                        dtype=np.dtype(endian + _PLY_SCALAR_FORMAT[scalar_type]),
                        buffer=payload,
                        offset=offset,
                        strides=(vertex_stride,),
                    )
                    axis_finite = np.isfinite(values)
                    finite &= axis_finite
                    lower, upper = normalised_crop[axis_index]
                    inside &= axis_finite & (values >= lower) & (values <= upper)
                retained += int(np.count_nonzero(inside))
                nonfinite += int(record_count - np.count_nonzero(finite))
                records_remaining -= record_count
        if nonfinite:
            raise ValueError(f"PLY contains {nonfinite} non-finite vertex coordinates")
        crop_retained_point_count = retained
    sample_count = min(vertex_count, 8_192)
    sampled_coordinates: list[tuple[float, float, float]] = []
    if sample_count:
        endian = "<" if ply_format == "binary_little_endian" else ">"
        step = max(1, vertex_count // sample_count)
        with path.open("rb") as stream:
            for index in range(0, vertex_count, step):
                if len(sampled_coordinates) >= sample_count:
                    break
                stream.seek(header_bytes + index * vertex_stride)
                record = stream.read(vertex_stride)
                if len(record) != vertex_stride:
                    raise ValueError("truncated PLY record while sampling coordinates")
                coordinate = tuple(
                    float(struct.unpack_from(
                        endian + _PLY_SCALAR_FORMAT[coordinate_layout[axis][1]],
                        record,
                        coordinate_layout[axis][0],
                    )[0])
                    for axis in ("x", "y", "z")
                )
                if not all(math.isfinite(value) for value in coordinate):
                    raise ValueError("PLY contains non-finite sampled coordinates")
                sampled_coordinates.append(coordinate)
    if vertex_count > 1:
        spans = [
            max(point[axis] for point in sampled_coordinates)
            - min(point[axis] for point in sampled_coordinates)
            for axis in range(3)
        ]
        robust_spans = []
        for axis in range(3):
            ordered = sorted(point[axis] for point in sampled_coordinates)
            low = ordered[int((len(ordered) - 1) * 0.05)]
            high = ordered[int((len(ordered) - 1) * 0.95)]
            robust_spans.append(high - low)
        if spans[0] <= 1e-3 or spans[1] <= 1e-3:
            raise ValueError("PLY sampled coordinates collapse in the horizontal plane")
    else:
        spans = [0.0, 0.0, 0.0]
        robust_spans = [0.0, 0.0, 0.0]
    result = {
        "format": ply_format,
        "point_count": vertex_count,
        "vertex_record_bytes": vertex_stride,
        "file_bytes": file_bytes,
        "minimum_file_bytes": minimum_file_bytes,
        "coordinate_sample_count": len(sampled_coordinates),
        "sampled_xyz_span_m": spans,
        "sampled_robust_xyz_span_m": robust_spans,
        "sampled_robust_xy_area_m2": robust_spans[0] * robust_spans[1],
    }
    if crop_retained_point_count is not None:
        result.update({
            "crop_bounds_xyz": [list(axis) for axis in normalised_crop or ()],
            "crop_retained_point_count": crop_retained_point_count,
            "crop_retained_fraction": (
                crop_retained_point_count / vertex_count if vertex_count else 0.0
            ),
        })
    return result


def _audit_dense_fusion_candidate(
    path: Path,
    *,
    registered_images: int,
    expected_footprint_area_m2: float | None,
    crop_bounds_xyz: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Reject clouds too sparse to support a survey DSM before rasterization."""

    registered_images = max(0, int(registered_images))
    try:
        area = float(expected_footprint_area_m2)
    except (TypeError, ValueError):
        area = math.nan
    finite_area = area if math.isfinite(area) and area > 0 else None
    minimum_by_images = registered_images * _DENSE_FUSION_MIN_POINTS_PER_IMAGE

    def thresholds_for(area_m2: float | None) -> dict[str, Any]:
        minimum_by_area = (
            int(math.ceil(area_m2 * _DENSE_FUSION_MIN_POINTS_PER_SQUARE_METRE))
            if area_m2 is not None
            else 0
        )
        return {
            "minimum_point_count": max(
                _DENSE_FUSION_MIN_POINTS,
                minimum_by_images,
                minimum_by_area,
            ),
            "absolute_minimum_point_count": _DENSE_FUSION_MIN_POINTS,
            "minimum_points_per_registered_image": _DENSE_FUSION_MIN_POINTS_PER_IMAGE,
            "minimum_points_per_square_metre": _DENSE_FUSION_MIN_POINTS_PER_SQUARE_METRE,
            "expected_footprint_area_m2": finite_area,
            "density_reference_area_m2": area_m2,
        }

    thresholds = thresholds_for(finite_area)
    try:
        summary = _binary_ply_vertex_summary(path, crop_bounds_xyz=crop_bounds_xyz)
    except (OSError, ValueError) as exc:
        return {
            "status": "rejected",
            "accepted": False,
            "reason_codes": ["invalid_or_incomplete_ply"],
            "message": str(exc),
            "thresholds": thresholds,
        }

    source_point_count = int(summary["point_count"])
    retained_point_count = summary.get("crop_retained_point_count")
    point_count = (
        int(retained_point_count)
        if retained_point_count is not None
        else source_point_count
    )
    summary["source_point_count"] = source_point_count
    summary["point_count"] = point_count
    summary["point_count_scope"] = (
        "inside_accepted_dense_crop" if retained_point_count is not None else "complete_ply"
    )
    robust_area = float(summary["sampled_robust_xy_area_m2"])
    # COLMAP's unreferenced frame has arbitrary scale, so its sampled XY area
    # cannot be interpreted as square metres. Once GPS established a metric
    # footprint, the robust cloud span remains useful for detecting outliers
    # that inflate the nominal survey area.
    density_areas = (
        [value for value in (finite_area, robust_area) if value is not None and value > 0]
        if finite_area is not None and retained_point_count is None else
        ([finite_area] if finite_area is not None else [])
    )
    density_reference_area = max(density_areas) if density_areas else None
    thresholds = thresholds_for(density_reference_area)
    minimum_by_area = (
        int(math.ceil(density_reference_area * _DENSE_FUSION_MIN_POINTS_PER_SQUARE_METRE))
        if density_reference_area is not None
        else 0
    )
    minimum_point_count = int(thresholds["minimum_point_count"])
    reasons: list[str] = []
    if registered_images <= 0:
        reasons.append("registered_image_count_unavailable")
    if point_count < _DENSE_FUSION_MIN_POINTS:
        reasons.append("too_few_points")
    if registered_images and point_count < minimum_by_images:
        reasons.append("too_few_points_per_registered_image")
    if minimum_by_area and point_count < minimum_by_area:
        reasons.append("too_few_points_for_surface_area")
    if (
        retained_point_count is not None
        and point_count < minimum_point_count
        and source_point_count >= minimum_point_count
    ):
        reasons.append("too_few_points_after_dense_crop")
    accepted = not reasons and point_count >= minimum_point_count
    return {
        **summary,
        "status": "passed" if accepted else "rejected",
        "accepted": accepted,
        "reason_codes": reasons,
        "registered_image_count": registered_images,
        "points_per_registered_image": (
            point_count / registered_images if registered_images else None
        ),
        "points_per_density_reference_square_metre": (
            point_count / density_reference_area
            if density_reference_area is not None
            else None
        ),
        "thresholds": thresholds,
    }


def _selected_dense_fusion_attempt(
    fusion_report: Mapping[str, Any],
) -> tuple[str, str | None, Mapping[str, Any]]:
    """Resolve one selected fusion attempt without encoding versions in its ID.

    Reports produced by the first region-routing implementation stored values
    such as ``policy_composite(2026-07-18.1)`` in ``selected_strategy`` while
    the corresponding attempt used the stable ``policy_composite`` ID.  Keep
    those reports resumable, but require any declared version to match the
    attempt's separately recorded policy version.
    """

    selected = fusion_report.get("selected_attempt")
    if isinstance(selected, Mapping):
        strategy = str(selected.get("strategy") or "").strip()
        version_value = selected.get("version")
    else:
        strategy = str(fusion_report.get("selected_strategy") or "").strip()
        version_value = fusion_report.get("selected_strategy_version")
    if not strategy:
        raise ValueError("Dense-fusion report has no selected strategy")

    legacy_match = re.fullmatch(r"([^()]+)\(([^()]+)\)", strategy)
    if legacy_match is not None:
        strategy = legacy_match.group(1).strip()
        legacy_version = legacy_match.group(2).strip()
        if version_value not in (None, "", legacy_version):
            raise ValueError("Dense-fusion selected strategy versions disagree")
        version_value = legacy_version
    version = str(version_value).strip() if version_value not in (None, "") else None

    attempts = fusion_report.get("attempts")
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)):
        raise ValueError("Dense-fusion report has no valid attempt list")
    matches = [
        attempt
        for attempt in attempts
        if isinstance(attempt, Mapping) and str(attempt.get("strategy") or "").strip() == strategy
    ]
    if version is not None:
        matches = [
            attempt
            for attempt in matches
            if str(attempt.get("policy_version") or attempt.get("strategy_version") or "").strip()
            == version
        ]
    if len(matches) != 1:
        raise ValueError(
            f"Dense-fusion selection {strategy!r} resolved to {len(matches)} attempts"
        )
    return strategy, version, matches[0]


def _validate_filtered_dense_surface(pdal: str, clean: Path, run_dir: Path) -> dict[str, Any] | None:
    """Reapply the selected dense threshold after the exact PDAL crop/outlier filter."""

    fusion_report_path = Path(run_dir) / "QA" / "dense_fusion.json"
    if not fusion_report_path.is_file():
        return None
    try:
        fusion_report = json.loads(fusion_report_path.read_text(encoding="utf-8"))
        selected_strategy, selected_strategy_version, selected_attempt = (
            _selected_dense_fusion_attempt(fusion_report)
        )
        selected_audit = selected_attempt["audit"]
        minimum_point_count = int(selected_audit["thresholds"]["minimum_point_count"])
        prefilter_point_count = int(selected_audit["point_count"])
    except (OSError, json.JSONDecodeError, KeyError, StopIteration, TypeError, ValueError) as exc:
        raise PipelineStageFailure({
            "schema": "dronestrata.pipeline-failure/v1",
            "status": "failed",
            "category": "integrity",
            "code": "dense_filter_contract_invalid",
            "stage": "build_surface",
            "summary": "The accepted dense-fusion evidence could not be verified after filtering.",
            "message": str(exc),
            "retryable": True,
            "overrideable": False,
            "evidence": {"dense_fusion_report": str(fusion_report_path)},
            "actions": [{"code": "retry", "label": "Retry build"}],
        }) from exc
    try:
        command = guarded_run(
            _env_run(pdal, "info", "--summary", str(clean)),
            capture_output=True,
            text=True,
            env=_base_env(),
            check=True,
            timeout=120,
        )
        document = json.loads(command.stdout)
        filtered_point_count = int(document["summary"]["metadata"]["count"])
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise PipelineStageFailure({
            "schema": "dronestrata.pipeline-failure/v1",
            "status": "failed",
            "category": "integrity",
            "code": "dense_filter_readback_failed",
            "stage": "build_surface",
            "summary": "The filtered dense surface could not be read back for structural validation.",
            "message": str(exc),
            "retryable": True,
            "overrideable": False,
            "evidence": {"filtered_cloud": str(clean)},
            "actions": [{"code": "retry", "label": "Retry build"}],
        }) from exc
    evidence = {
        "schema": "dronestrata.dense-filter/v1",
        "status": "passed" if filtered_point_count >= minimum_point_count else "rejected",
        "selected_strategy": selected_strategy,
        "selected_strategy_version": selected_strategy_version,
        "prefilter_point_count": prefilter_point_count,
        "filtered_point_count": filtered_point_count,
        "retained_fraction": (
            filtered_point_count / prefilter_point_count if prefilter_point_count > 0 else None
        ),
        "minimum_point_count": minimum_point_count,
        "filter_contract": "crop_plus_statistical_outlier_exclusion",
    }
    evidence_path = Path(run_dir) / "QA" / "dense_filter.json"
    _write_json_atomic(evidence_path, evidence)
    if evidence["status"] != "passed":
        summary = (
            "Filtered dense surface rejected [dense_surface_too_sparse_after_filtering]: "
            f"{filtered_point_count:,} usable points remain; at least "
            f"{minimum_point_count:,} are required."
        )
        raise PipelineStageFailure({
            "schema": "dronestrata.pipeline-failure/v1",
            "status": "rejected",
            "category": "quality_preflight",
            "code": "dense_surface_too_sparse_after_filtering",
            "stage": "build_surface",
            "summary": summary,
            "message": summary,
            "retryable": True,
            "overrideable": False,
            "evidence": {
                "dense_filter_report": str(evidence_path),
                "filtered_point_count": filtered_point_count,
                "minimum_point_count": minimum_point_count,
            },
            "actions": [
                {"code": "adjust_dense_settings", "label": "Review dense settings"},
                {"code": "retry", "label": "Retry build"},
            ],
        })
    return evidence


def _stereo_fusion_command(
    colmap: str,
    dense: Path,
    output: Path,
    *,
    input_type: str,
    canopy_tolerant: bool,
    profile_name: str | None = None,
) -> list[str]:
    command = _env_run(
        colmap,
        "stereo_fusion",
        "--workspace_path",
        str(dense),
        "--workspace_format",
        "COLMAP",
        "--input_type",
        input_type,
        "--output_path",
        str(output),
    )
    selected_profile = profile_name or (
        "canopy_tolerant_photometric" if canopy_tolerant else None
    )
    if selected_profile is not None:
        try:
            profile = _DENSE_FUSION_PROFILES[selected_profile]
        except KeyError as exc:
            raise ValueError(f"Unknown dense-fusion profile: {selected_profile}") from exc
        command.extend([
            "--StereoFusion.min_num_pixels",
            f"{int(profile['min_num_pixels'])}",
            "--StereoFusion.max_reproj_error",
            f"{float(profile['max_reproj_error']):g}",
            "--StereoFusion.max_depth_error",
            f"{float(profile['max_depth_error']):g}",
            "--StereoFusion.max_normal_error",
            f"{float(profile['max_normal_error']):g}",
        ])
    return command


def _compose_policy_candidate(
    run_dir: Path,
    dense: Path,
    geometric_fused: Path,
    photometric_candidate: Path,
) -> dict[str, Any] | None:
    """Run the pre-registered region-routing policy composite in the COLMAP env.

    Returns None when the inputs for the policy are unavailable or the
    composite fails; the caller then falls back to the audited whole-cloud
    photometric candidate and records why.
    """

    debug_dir = run_dir / "ortho_debug"
    georef_path = run_dir / "QA" / "georeference.json"
    required = (
        debug_dir / "dsm_expected_footprint.tif",
        debug_dir / "dsm_raw_support.tif",
        georef_path,
    )
    if not all(path.is_file() for path in required):
        return None
    try:
        anchor = json.loads(georef_path.read_text(encoding="utf-8"))["anchor"]
    except (OSError, json.JSONDecodeError, KeyError):
        return None
    output = dense / "fused.policy_composite.candidate.ply"
    output.unlink(missing_ok=True)
    Path(f"{output}.vis").unlink(missing_ok=True)
    command = _env_run(
        "python", "-m", "dronestrata.fusion_policy",
        "--debug-dir", str(debug_dir),
        "--geometric-ply", str(geometric_fused),
        "--photometric-ply", str(photometric_candidate),
        "--anchor-x", f"{float(anchor['x']):.6f}",
        "--anchor-y", f"{float(anchor['y']):.6f}",
        "--output-ply", str(output),
    )
    completed = subprocess.run(
        command,
        cwd=str(DISTRIBUTION_ROOT),
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if completed.returncode != 0 or not output.is_file():
        return None
    report = _read_json_mapping(debug_dir / "fusion_policy.json")
    if not isinstance(report, Mapping):
        return None
    return {"output": output, "report": dict(report)}


def _surface_support_recovery(
    fused: Path,
    *,
    run_dir: Path,
    recovery_workspace: Path | None,
    registered_images: int,
    crop_bounds_xyz: Sequence[Sequence[float]] | None,
    stop_event: threading.Event | None,
) -> Iterator[dict[str, Any]]:
    """Recover a spatially incomplete DSM from saved photometric depth maps.

    The camera solution and PatchMatch products remain immutable. Selection is
    provisional until the normal DSM/orthomosaic quality contract passes.
    """

    from .dense_support import audit_depth_products

    dense = fused.parent
    workspace = Path(recovery_workspace) if recovery_workspace is not None else dense
    qa_dir = run_dir / "QA"
    evidence_path = qa_dir / "dense_surface_recovery.json"
    depth_audit_path = qa_dir / "depth_product_integrity.json"
    depth_audit = audit_depth_products(
        workspace / "stereo" / "depth_maps",
        registered_images=registered_images,
    )
    _write_json_atomic(depth_audit_path, depth_audit)
    recovery: dict[str, Any] = {
        "schema": "dronestrata.dense-surface-recovery/v1",
        "status": "checking_saved_depth_products",
        "trigger": "orthorectification_dsm_support_preflight_failed",
        "retained_stages": [
            "source_ingestion",
            "feature_matching",
            "camera_registration",
            "bundle_adjustment",
            "georeferencing",
            "patch_match_depth_estimation",
        ],
        "rerun_stages": [
            "depth_fusion",
            "dense_filtering",
            "dsm_rasterization",
            "orthorectification",
            "product_qa",
        ],
        "depth_product_audit": str(depth_audit_path),
        "depth_product_summary": {
            key: depth_audit.get(key)
            for key in (
                "registered_image_count",
                "photometric_view_count",
                "geometric_view_count",
                "paired_view_count",
                "photometric_valid_fraction",
                "geometric_valid_fraction",
                "geometric_views_below_25_percent_valid",
                "geometric_consistency_spatial_risk",
            )
        },
        "profile": {
            "name": "spatially_balanced_photometric",
            **_DENSE_FUSION_PROFILES["spatially_balanced_photometric"],
        },
    }
    if not depth_audit["fusion_only_recovery_eligible"]:
        recovery.update({
            "status": "not_eligible",
            "reason_codes": depth_audit["reason_codes"],
            "message": (
                "Saved photometric depth products are missing, corrupt, or too sparse; "
                "DroneStrata will not silently rebuild from photos."
            ),
        })
        _write_json_atomic(evidence_path, recovery)
        return None

    yield {
        "status": "Recovering surface from saved depth evidence",
        "stage": "build_surface",
        "running": True,
        "run_dir": str(run_dir),
        "completed_units": 0,
        "total_units": 4,
        "unit": "recovery steps",
        "current_item": "Conservative photometric fusion",
        "subphase": "surface_recovery_fusion",
        "log": (
            f"The geometric depth maps are spatially weak, while {depth_audit['photometric_view_count']} "
            "verified photometric depth views remain reusable. Running three-view conservative fusion; "
            "camera solving and PatchMatch are retained."
        ),
    }
    candidate = dense / "fused.spatially_balanced_photometric.candidate.ply"
    candidate.unlink(missing_ok=True)
    Path(f"{candidate}.vis").unlink(missing_ok=True)
    colmap = str(COLMAP_ENV / "bin" / "colmap")
    try:
        yield from _stream(
            _stereo_fusion_command(
                colmap,
                workspace,
                candidate,
                input_type="photometric",
                canopy_tolerant=False,
                profile_name="spatially_balanced_photometric",
            ),
            "COLMAP spatial-support fusion recovery",
            run_dir,
            progress_stage="build_surface",
            stop_event=stop_event,
        )
    except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
        recovery["status"] = "stopped"
        _write_json_atomic(evidence_path, recovery)
        raise
    except (ExternalProcessFailure, RuntimeError, OSError) as exc:
        recovery.update({
            "status": "failed",
            "reason_codes": ["fusion_process_failed"],
            "error": f"{type(exc).__name__}: {exc}",
        })
        _write_json_atomic(evidence_path, recovery)
        return None

    if workspace.resolve(strict=False) != dense.resolve(strict=False):
        source_manifest = _read_json_mapping(qa_dir / "saved_depth_recovery_source.json")
        source_root = Path(str((source_manifest or {}).get("source_run") or ""))
        artifacts = (source_manifest or {}).get("artifacts")
        if not source_root.is_dir() or not isinstance(artifacts, list):
            raise DatabaseIsolationError("Saved depth recovery has no valid source-isolation manifest")
        for item in artifacts:
            if not isinstance(item, Mapping):
                raise DatabaseIsolationError("Saved depth recovery source manifest is malformed")
            path = source_root / str(item.get("path") or "")
            try:
                state = path.stat()
                unchanged = (
                    state.st_size == int(item["size_bytes"])
                    and state.st_mtime_ns == int(item["mtime_ns"])
                    and state.st_ctime_ns == int(item["ctime_ns"])
                )
            except (OSError, KeyError, TypeError, ValueError):
                unchanged = False
            if not unchanged:
                raise DatabaseIsolationError(
                    f"Saved depth recovery source changed during read-only fusion: {path.name}"
                )

    fusion_report_path = qa_dir / "dense_fusion.json"
    fusion_report = _read_json_mapping(fusion_report_path) or {
        "schema": "dronestrata.dense-fusion/v1",
        "attempts": [],
    }
    expected_area = fusion_report.get("expected_footprint_area_m2")
    audit = _audit_dense_fusion_candidate(
        candidate,
        registered_images=registered_images,
        expected_footprint_area_m2=expected_area,
        crop_bounds_xyz=crop_bounds_xyz,
    )
    attempt = {
        "strategy": "spatially_balanced_photometric",
        "input_type": "photometric",
        "profile": recovery["profile"],
        "output": str(candidate.relative_to(run_dir)),
        "status": audit["status"],
        "audit": audit,
        "trigger": "geometric_surface_failed_spatial_support_preflight",
    }
    attempts = [
        item for item in list(fusion_report.get("attempts") or [])
        if isinstance(item, Mapping) and item.get("strategy") != attempt["strategy"]
    ]
    attempts.append(attempt)
    fusion_report["attempts"] = attempts
    if not audit.get("accepted"):
        recovery.update({
            "status": "rejected",
            "reason_codes": list(audit.get("reason_codes") or ["fusion_structurally_inadequate"]),
            "candidate_audit": audit,
        })
        _write_json_atomic(evidence_path, recovery)
        _write_json_atomic(fusion_report_path, fusion_report)
        return None

    # Region-routed policy composite: keep strict geometry where it proved
    # support and admit the photometric candidate only where it did not. The
    # audited whole-cloud candidate remains the recorded fallback.
    selected_candidate = candidate
    selected_strategy = "spatially_balanced_photometric"
    selected_strategy_version: str | None = None
    selected_audit = audit
    composite = _compose_policy_candidate(run_dir, dense, fused, candidate)
    if composite is not None:
        composite_audit = _audit_dense_fusion_candidate(
            composite["output"],
            registered_images=registered_images,
            expected_footprint_area_m2=expected_area,
            crop_bounds_xyz=crop_bounds_xyz,
        )
        policy_version = str(composite["report"].get("policy_version") or "unknown")
        attempts.append({
            "strategy": "policy_composite",
            "policy_version": policy_version,
            "input_type": "geometric+photometric",
            "output": str(composite["output"].relative_to(run_dir)),
            "status": composite_audit["status"],
            "audit": composite_audit,
            "policy": composite["report"].get("summary"),
            "trigger": "region_routed_policy_after_photometric_accept",
        })
        fusion_report["attempts"] = attempts
        if composite_audit.get("accepted"):
            selected_candidate = composite["output"]
            selected_strategy = "policy_composite"
            selected_strategy_version = policy_version
            selected_audit = composite_audit
            recovery["fusion_policy"] = {
                "policy_version": policy_version,
                "summary": composite["report"].get("summary"),
                "composite": composite["report"].get("composite"),
                "method_raster": composite["report"].get("method_raster"),
            }
    if selected_candidate is candidate:
        recovery["fusion_policy"] = {
            "status": "fallback_whole_photometric",
            "reason": "policy composite unavailable or rejected by the fusion audit",
        }

    preserved = dense / "fused.geometric_spatially_incomplete.candidate.ply"
    preserved.unlink(missing_ok=True)
    Path(f"{preserved}.vis").unlink(missing_ok=True)
    os.replace(fused, preserved)
    fused_visibility = Path(f"{fused}.vis")
    if fused_visibility.exists():
        os.replace(fused_visibility, Path(f"{preserved}.vis"))
    os.replace(selected_candidate, fused)
    selected_visibility = Path(f"{selected_candidate}.vis")
    if selected_visibility.exists():
        os.replace(selected_visibility, Path(f"{fused}.vis"))

    attempts_root = qa_dir / "dense_surface_attempts" / "01-geometric-spatially-incomplete"
    attempts_root.mkdir(parents=True, exist_ok=True)
    for source in (run_dir / "dsm_raw.tif", dense / "clean.las"):
        if source.exists():
            destination = attempts_root / source.name
            destination.unlink(missing_ok=True)
            os.replace(source, destination)
    debug = run_dir / "ortho_debug"
    if debug.exists():
        archived_debug = attempts_root / "ortho_debug"
        if archived_debug.exists():
            shutil.rmtree(archived_debug)
        os.replace(debug, archived_debug)

    fusion_report.update({
        "status": "recovery_selected_for_spatial_validation",
        "accepted": True,
        "selected_strategy": selected_strategy,
        "selected_strategy_version": selected_strategy_version,
        "selected_attempt": {
            "strategy": selected_strategy,
            **({"version": selected_strategy_version} if selected_strategy_version else {}),
        },
        "selected_output": str(fused.relative_to(run_dir)),
        "selected_point_count": selected_audit.get("point_count"),
        "spatial_recovery": {
            "status": "provisional",
            "decision_trace": str(evidence_path),
            "preserved_geometric_candidate": str(preserved.relative_to(run_dir)),
        },
    })
    _write_json_atomic(fusion_report_path, fusion_report)
    recovery.update({
        "status": "candidate_selected",
        "candidate_audit": audit,
        "selected_surface": str(fused),
        "preserved_geometric_surface": str(preserved),
        "next_gate": "dsm_spatial_support_and_complete_product_qa",
    })
    _write_json_atomic(evidence_path, recovery)
    return fused


def _refresh_global_surface_after_recovery(
    fused: Path,
    *,
    run_dir: Path,
    georef_manifest: Path | None,
    source_manifest: Path | None,
    crop_contract: Mapping[str, Any],
    registered_images: int,
    stop_event: threading.Event | None,
) -> Iterator[dict[str, Any]]:
    """Bind global dense export and checkpoint to the recovered surface bytes."""

    if georef_manifest is None:
        return None
    georef = _read_json_mapping(Path(georef_manifest))
    if not georef or not georef.get("accepted") or not georef.get("ok"):
        raise PipelineStageFailure({
            "schema": "dronestrata.pipeline-failure/v1",
            "status": "failed",
            "category": "provenance",
            "code": "surface_recovery_georeference_unavailable",
            "stage": "build_surface",
            "summary": "Recovered surface could not be bound to the accepted global frame",
            "message": "The recovered DSM passed spatial QA, but its UTM georeference evidence is unavailable or invalid.",
            "retryable": True,
            "overrideable": False,
        })
    try:
        anchor = georef["anchor"]
        anchor_xyz = (float(anchor["x"]), float(anchor["y"]), float(anchor["z"]))
        epsg = int(georef["epsg"])
        footprint = [float(value) for value in georef["projected_gps_footprint"]]
        expected_accuracy = float(georef["expected_horizontal_accuracy_m"])
        bounds = crop_contract["bounds_local"]
        crop_xyz = tuple(
            tuple(float(value) for value in bounds[axis])
            for axis in ("x", "y", "z")
        )
        pdal_bounds = str(crop_contract["pdal_bounds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineStageFailure({
            "schema": "dronestrata.pipeline-failure/v1",
            "status": "failed",
            "category": "provenance",
            "code": "surface_recovery_global_frame_invalid",
            "stage": "build_surface",
            "summary": "Recovered surface global-frame metadata is incomplete",
            "message": str(exc),
            "retryable": True,
            "overrideable": False,
        }) from exc

    yield {
        "status": "Binding recovered surface to UTM",
        "stage": "build_surface",
        "running": True,
        "run_dir": str(run_dir),
        "completed_units": 3,
        "total_units": 4,
        "unit": "recovery steps",
        "current_item": "Global dense cloud and checkpoint",
        "subphase": "surface_recovery_global_export",
        "log": "Exporting the exact recovered surface into the accepted UTM frame before atomic publication.",
    }
    global_cloud = run_dir / ".staging" / "DenseCloud.laz"
    recovered_global_cloud = global_cloud.with_name(
        f".{global_cloud.stem}.surface-recovery-{uuid.uuid4().hex}{global_cloud.suffix}"
    )
    pdal = str(COLMAP_ENV / "bin" / "pdal")
    try:
        yield from _export_global_dense(
            pdal,
            fused,
            recovered_global_cloud,
            run_dir,
            anchor_utm_m=anchor_xyz,
            srs=str(georef.get("wkt") or f"EPSG:{epsg}"),
            crop_bounds=pdal_bounds,
            stop_event=stop_event,
            progress_stage="build_surface",
        )
    except BaseException:
        recovered_global_cloud.unlink(missing_ok=True)
        raise
    expected_area = abs((footprint[2] - footprint[0]) * (footprint[3] - footprint[1]))
    try:
        validation = _validate_global_dense(
            pdal,
            recovered_global_cloud,
            epsg=epsg,
            gps_footprint=footprint,
            expected_accuracy_m=expected_accuracy,
            allowed_scene_extent=[
                crop_xyz[0][0] + anchor_xyz[0],
                crop_xyz[1][0] + anchor_xyz[1],
                crop_xyz[0][1] + anchor_xyz[0],
                crop_xyz[1][1] + anchor_xyz[1],
            ],
            minimum_point_count=max(
                _DENSE_FUSION_MIN_POINTS,
                registered_images * _DENSE_FUSION_MIN_POINTS_PER_IMAGE,
                int(math.ceil(expected_area * _DENSE_FUSION_MIN_POINTS_PER_SQUARE_METRE)),
            ),
        )
    except BaseException:
        recovered_global_cloud.unlink(missing_ok=True)
        raise

    attempts_root = run_dir / "QA" / "dense_surface_attempts" / "01-geometric-spatially-incomplete"
    attempts_root.mkdir(parents=True, exist_ok=True)
    if global_cloud.exists():
        superseded_global_cloud = attempts_root / "DenseCloud.laz"
        if superseded_global_cloud.exists():
            superseded_global_cloud = superseded_global_cloud.with_name(
                f"{superseded_global_cloud.stem}-{uuid.uuid4().hex[:8]}{superseded_global_cloud.suffix}"
            )
        os.replace(global_cloud, superseded_global_cloud)
    else:
        superseded_global_cloud = None
    os.replace(recovered_global_cloud, global_cloud)
    validation_path = run_dir / ".staging" / "DenseCloud.validation.json"
    _write_json_atomic(validation_path, validation)
    _write_json_atomic(run_dir / "QA" / "dense_cloud.json", validation)
    georef_validation = dict(georef.get("validation") or {})
    georef_validation["dense_cloud"] = validation
    georef["validation"] = georef_validation
    _write_json_atomic(Path(georef_manifest), georef)
    for publication_path in (
        run_dir / "ortho_debug" / "georeference_publication.json",
        run_dir / "ortho_debug" / "stats.json",
    ):
        publication = _read_json_mapping(publication_path)
        if not publication:
            continue
        georef_publication = (
            dict(publication.get("georeference") or {})
            if publication_path.name == "stats.json" else dict(publication)
        )
        publication_validation = dict(georef_publication.get("validation") or {})
        publication_validation["dense_cloud"] = validation
        georef_publication["validation"] = publication_validation
        if publication_path.name == "stats.json":
            publication["georeference"] = georef_publication
        else:
            publication = georef_publication
        _write_json_atomic(publication_path, publication)

    fusion_path = run_dir / "QA" / "dense_fusion.json"
    fusion = _read_json_mapping(fusion_path) or {}
    fusion["status"] = "passed"
    fusion["accepted"] = True
    _write_json_atomic(fusion_path, fusion)

    checkpoint_path = _checkpoint_path(run_dir)
    old_checkpoint = _read_json_mapping(checkpoint_path) if checkpoint_path.is_file() else None
    checkpoint_archive: Path | None = None
    new_checkpoint: dict[str, Any] | None = None
    if old_checkpoint is not None and source_manifest is not None:
        source = _read_json_mapping(Path(source_manifest))
        dataset_digest = str((source or {}).get("dataset_fingerprint") or "")
        upstream_config = old_checkpoint.get("upstream_config")
        if dataset_digest and isinstance(upstream_config, Mapping):
            replacement = checkpoint_path.parent.with_name(
                f".post_dense.recovered-{uuid.uuid4().hex[:10]}"
            )
            try:
                new_checkpoint = _create_post_dense_checkpoint(
                    run_dir,
                    dataset_digest=dataset_digest,
                    upstream_config=upstream_config,
                    stop_event=stop_event,
                    checkpoint_directory=replacement,
                )
                checkpoint_archive = checkpoint_path.parent.with_name(
                    "post_dense_geometric_spatially_incomplete"
                )
                if checkpoint_archive.exists():
                    checkpoint_archive = checkpoint_archive.with_name(
                        f"{checkpoint_archive.name}-{uuid.uuid4().hex[:8]}"
                    )
                os.replace(checkpoint_path.parent, checkpoint_archive)
                try:
                    os.replace(replacement, checkpoint_path.parent)
                except BaseException:
                    os.replace(checkpoint_archive, checkpoint_path.parent)
                    checkpoint_archive = None
                    raise
            except (CheckpointValidationError, OSError) as exc:
                _write_json_atomic(run_dir / "QA" / "checkpoint_warning.json", {
                    "schema": "dronestrata.checkpoint-warning/v1",
                    "status": "unavailable_after_surface_recovery",
                    "message": str(exc),
                    "superseded_checkpoint": str(checkpoint_archive) if checkpoint_archive else None,
                })
                new_checkpoint = None
            finally:
                if replacement.exists():
                    shutil.rmtree(replacement, ignore_errors=True)

    recovery_path = run_dir / "QA" / "dense_surface_recovery.json"
    recovery = _read_json_mapping(recovery_path) or {}
    recovery["global_surface_binding"] = {
        "status": "passed",
        "dense_cloud": str(global_cloud),
        "dense_cloud_validation": str(validation_path),
        "superseded_dense_cloud": str(superseded_global_cloud) if superseded_global_cloud else None,
        "superseded_checkpoint": str(checkpoint_archive) if checkpoint_archive else None,
        "new_checkpoint_id": new_checkpoint.get("checkpoint_id") if new_checkpoint else None,
    }
    _write_json_atomic(recovery_path, recovery)
    return new_checkpoint


def _record_surface_recovery_product_qa(run_dir: Path) -> dict[str, Any]:
    """Keep repaired-surface success distinct from final product acceptance."""

    stage_result = _read_json_mapping(run_dir / "ortho_debug" / "stage_result.json") or {}
    product_qa_passed = str(stage_result.get("status") or "").lower() == "passed"
    evidence = stage_result.get("evidence")
    active_product_failures = [
        dict(item)
        for item in ((evidence if isinstance(evidence, Mapping) else {}).get("failures") or [])
        if isinstance(item, Mapping) and not item.get("overridden")
    ]
    product_status = "passed" if product_qa_passed else "candidate"
    recovery_path = run_dir / "QA" / "dense_surface_recovery.json"
    recovery_document = _read_json_mapping(recovery_path) or {}
    recovery_document.update({
        "status": (
            "passed_complete_product_qa"
            if product_qa_passed else "surface_recovered_product_candidate"
        ),
        "completed_stages": [
            "depth_fusion",
            "dense_filtering",
            "dsm_rasterization",
            "orthorectification",
            "product_qa_evaluation",
        ],
        "product_qa": {
            "status": product_status,
            "active_failures": active_product_failures,
        },
        "message": (
            "The saved depth evidence produced a spatially and product-QA valid candidate without rebuilding cameras or depth maps."
            if product_qa_passed else
            "The saved depth evidence repaired surface support without rebuilding cameras or depth maps; the rendered candidate still requires the common product contract to resolve its remaining QA findings."
        ),
    })
    _write_json_atomic(recovery_path, recovery_document)
    fusion_report_path = run_dir / "QA" / "dense_fusion.json"
    fusion_report = _read_json_mapping(fusion_report_path) or {}
    spatial_recovery = dict(fusion_report.get("spatial_recovery") or {})
    spatial_recovery["status"] = (
        "passed_complete_product_qa"
        if product_qa_passed else "passed_spatial_support_product_qa_candidate"
    )
    spatial_recovery["product_qa_failures"] = active_product_failures
    fusion_report["spatial_recovery"] = spatial_recovery
    _write_json_atomic(fusion_report_path, fusion_report)
    return {
        "status": product_status,
        "active_failures": active_product_failures,
    }


def _feature_extractor_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    *,
    tiepoint_profile: str,
    image_list_path: Path | None = None,
) -> list[str]:
    """Build the feature command without changing the established standard profile."""

    command = _env_run(
        colmap,
        "feature_extractor",
        "--database_path",
        str(database),
        "--image_path",
        str(images_dir),
        "--ImageReader.camera_model",
        _EXTRACTION_CAMERA_MODEL,
        "--ImageReader.single_camera",
        "1",
        "--FeatureExtraction.use_gpu",
        "1",
        "--FeatureExtraction.gpu_index",
        "0",
        "--SiftExtraction.max_num_features",
        "16384",
    )
    if image_list_path is not None:
        command.extend(["--image_list_path", str(image_list_path)])
    if str(tiepoint_profile or "standard").lower() == "forest_low_texture":
        command.extend([
            # Covariant SIFT builds a full-resolution pyramid per worker.
            # Serialising that work prevents the vegetation profile from
            # multiplying its peak memory by the host CPU count.
            "--FeatureExtraction.num_threads",
            "1",
            "--SiftExtraction.estimate_affine_shape",
            "1",
            # Lower the detector threshold but retain the hard feature cap above.
            # Affine + domain-size pooling together can consume unbounded memory
            # on full-resolution aerial blocks, so DSP is deliberately excluded.
            "--SiftExtraction.peak_threshold",
            "0.004",
        ])
    return command


def _exif_number(value: object) -> float | None:
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            return float(value.numerator) / float(value.denominator)
        if hasattr(value, "num") and hasattr(value, "den"):
            return float(value.num) / float(value.den)
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _camera_calibration_groups(images_dir: Path, image_names: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, int, float | None], list[str]] = {}
    for name in sorted(str(item) for item in image_names):
        path = images_dir / name
        camera = "unknown-camera"
        width = height = 0
        focal = None
        try:
            with Image.open(path) as image:
                width, height = int(image.width), int(image.height)
                exif = image.getexif()
                make = str(exif.get(271) or "").strip() if exif else ""
                model = str(exif.get(272) or "").strip() if exif else ""
                camera = " ".join(part for part in (make, model) if part) or camera
                exif_ifd = exif.get_ifd(0x8769) if exif else {}
                measured_focal = _exif_number(exif_ifd.get(37386))
                focal = round(measured_focal, 3) if measured_focal is not None else None
        except Exception:
            pass
        groups.setdefault((camera.casefold(), width, height, focal), []).append(name)
    result = []
    for index, (key, names) in enumerate(sorted(groups.items(), key=lambda item: (item[0], item[1][0])), 1):
        camera, width, height, focal = key
        result.append({
            "group_id": f"camera-{index:02d}",
            "camera": camera,
            "width": width,
            "height": height,
            "focal_length_mm": focal,
            "image_count": len(names),
            "images": names,
        })
    return result


def _write_camera_group_lists(qa_dir: Path, groups: Sequence[Mapping[str, Any]]) -> list[Path | None]:
    if len(groups) <= 1:
        return [None]
    target = qa_dir / "camera_groups"
    target.mkdir(parents=True, exist_ok=False)
    paths: list[Path | None] = []
    for group in groups:
        path = target / f"{group['group_id']}.txt"
        names = [str(name) for name in group.get("images", [])]
        path.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
        paths.append(path)
    return paths


def _matcher_command(
    colmap: str,
    matcher: str,
    database: Path,
    *,
    tiepoint_profile: str,
    sequential_overlap: int | None = None,
    spatial_max_distance_m: float | None = None,
    spatial_max_num_neighbors: int | None = None,
    exhaustive_block_size: int | None = None,
    relaxed_forest_matching: bool = True,
) -> list[str]:
    """Build a bounded matcher command while preserving standard defaults."""

    command = _env_run(
        colmap,
        matcher,
        "--database_path",
        str(database),
        "--FeatureMatching.use_gpu",
        "1",
        "--FeatureMatching.gpu_index",
        "0",
        "--FeatureMatching.guided_matching",
        "1",
    )
    if sequential_overlap is not None:
        overlap = int(sequential_overlap)
        if matcher != "sequential_matcher" or overlap <= 0:
            raise ValueError("Sequential overlap requires sequential_matcher and a positive value")
        command.extend(("--SequentialMatching.overlap", str(overlap)))
    if spatial_max_distance_m is not None:
        distance = float(spatial_max_distance_m)
        if matcher != "spatial_matcher" or not math.isfinite(distance) or distance <= 0:
            raise ValueError("Spatial distance requires spatial_matcher and a positive finite value")
        command.extend(("--SpatialMatching.max_distance", f"{distance:g}"))
    if spatial_max_num_neighbors is not None:
        neighbors = int(spatial_max_num_neighbors)
        if matcher != "spatial_matcher" or neighbors <= 0:
            raise ValueError("Spatial degree requires spatial_matcher and a positive value")
        command.extend(("--SpatialMatching.max_num_neighbors", str(neighbors)))
    if exhaustive_block_size is not None:
        block_size = int(exhaustive_block_size)
        if matcher != "exhaustive_matcher" or block_size <= 0:
            raise ValueError("Exhaustive block size requires exhaustive_matcher and a positive value")
        command.extend(("--ExhaustiveMatching.block_size", str(block_size)))
    if (
        relaxed_forest_matching
        and str(tiepoint_profile or "standard").lower() == "forest_low_texture"
    ):
        # Apply the recall boost only to GPS-local/flightline candidates. The
        # exhaustive recovery pass stays strict because canopy is repetitive.
        command.extend((
            "--SiftMatching.max_ratio",
            "0.85",
            "--SiftMatching.max_distance",
            "0.8",
            "--TwoViewGeometry.min_num_inliers",
            "12",
            "--TwoViewGeometry.min_inlier_ratio",
            "0.15",
            "--TwoViewGeometry.max_num_trials",
            "30000",
        ))
    return command


def _acquisition_natural_key(name: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", name)]


def _acquisition_capture_positions(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any] | None] | None:
    """Aligned per-capture GNSS entries for ``bind_acquisition_manifest``.

    Chronological binding is count-preserving, so a swapped or misplaced
    capture binds silently unless the recorded positions are checked against
    the plan.  Each entry carries ``latitude``/``longitude``/``altitude_m``
    (any of them None when unknown); a capture without any position is None,
    and ``None`` overall means no capture carried a position, which the binder
    records as ``not_available`` rather than as a passed check.

    Altitude is compared median-centred by the binder, so every entry must
    share one reference: relative-to-takeoff when every altitude-bearing
    capture has it, else absolute GPS when every one has that, else no
    altitude at all (mixed references are not comparable).
    """

    with_altitude = [
        record for record in records
        if record.get("relative_altitude_m") is not None or record.get("absolute_altitude_m") is not None
    ]
    if with_altitude and all(record.get("relative_altitude_m") is not None for record in with_altitude):
        altitude_key = "relative_altitude_m"
    elif with_altitude and all(record.get("absolute_altitude_m") is not None for record in with_altitude):
        altitude_key = "absolute_altitude_m"
    else:
        altitude_key = None
    positions: list[dict[str, Any] | None] = []
    for record in records:
        latitude = record.get("lat")
        longitude = record.get("lon")
        if latitude is None or longitude is None:
            latitude = longitude = None
        altitude = record.get(altitude_key) if altitude_key is not None else None
        if latitude is None and altitude is None:
            positions.append(None)
            continue
        positions.append({
            "latitude": None if latitude is None else float(latitude),
            "longitude": None if longitude is None else float(longitude),
            "altitude_m": None if altitude is None else float(altitude),
        })
    if all(entry is None for entry in positions):
        return None
    return positions


def _acquisition_capture_order(
    source_images: Sequence[Path],
) -> tuple[list[str], dict[str, Any], list[dict[str, Any] | None] | None]:
    """Recover an unambiguous capture order and per-capture positions from image evidence.

    DateTimeOriginal is the primary sequence evidence. Camera filename sequence
    numbers are used only to break equal-second timestamps; filesystem mtimes
    and lexical order are never treated as chronology.  The recorded GNSS
    position of every capture is returned aligned with the ordered names so
    the binder can refuse count-preserving execution deviations.
    """

    from .capture_success import _extract_photo_point

    records: list[dict[str, Any]] = []
    for path in source_images:
        point = _extract_photo_point(path, include_quality=False)
        captured_at = str(point.captured_at or "").strip()
        try:
            parsed = datetime.fromisoformat(captured_at) if captured_at else None
        except ValueError:
            parsed = None
        records.append({
            "name": path.name,
            "captured_at": captured_at or None,
            "parsed": parsed,
            "sequence": point.sequence,
            # Position fields are optional evidence: absent means "no GNSS
            # record", never a refusal (chronology-only extractors stay valid).
            "lat": getattr(point, "lat", None),
            "lon": getattr(point, "lon", None),
            "relative_altitude_m": getattr(point, "relative_altitude_m", None),
            "absolute_altitude_m": getattr(point, "absolute_altitude_m", None),
        })
    missing = sorted(record["name"] for record in records if record["parsed"] is None)
    if missing:
        raise ValueError(
            "Acquisition hierarchy requires a complete EXIF capture chronology; "
            f"DateTimeOriginal is missing or invalid for {missing[:5]}"
        )
    timezone_modes = {
        record["parsed"].utcoffset() is not None
        for record in records
    }
    if len(timezone_modes) != 1:
        raise ValueError(
            "Acquisition capture chronology mixes timezone-qualified and naive EXIF timestamps"
        )
    groups: dict[datetime, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["parsed"]].append(record)
    for timestamp, tied in groups.items():
        if len(tied) <= 1:
            continue
        sequences = [record["sequence"] for record in tied]
        if any(sequence is None for sequence in sequences) or len(sequences) != len(set(sequences)):
            raise ValueError(
                "Acquisition capture chronology is ambiguous at "
                f"{timestamp.isoformat()}: equal-second images lack unique camera sequence numbers"
            )
    ordered = sorted(
        records,
        key=lambda record: (
            record["parsed"],
            int(record["sequence"]) if record["sequence"] is not None else -1,
            _acquisition_natural_key(str(record["name"])),
        ),
    )
    evidence_records = [
        {
            "name": str(record["name"]),
            "captured_at": str(record["captured_at"]),
            "camera_sequence": record["sequence"],
        }
        for record in ordered
    ]
    positions = _acquisition_capture_positions(ordered)
    return [str(record["name"]) for record in ordered], {
        "status": "verified",
        "method": "exif_datetime_original_then_camera_sequence",
        "record_count": len(evidence_records),
        "same_second_group_count": sum(len(group) > 1 for group in groups.values()),
        "position_record_count": (
            sum(entry is not None for entry in positions) if positions is not None else 0
        ),
        "ordered_records": evidence_records,
        "ordered_records_sha256": hashlib.sha256(
            json.dumps(
                evidence_records,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest(),
    }, positions


def _prepare_acquisition_hierarchy(
    manifest: Mapping[str, Any],
    source_images: Sequence[Path],
    qa_dir: Path,
) -> dict[str, Any]:
    """Validate, bind, and materialize the bounded COLMAP pair graph."""

    from .acquisition import bind_acquisition_manifest

    explicit_names = [
        str(image.get("captured_filename") or "")
        for image in manifest.get("images") or []
        if isinstance(image, Mapping)
    ]
    captured_positions: list[dict[str, Any] | None] | None = None
    if explicit_names and all(explicit_names):
        ordered_names = sorted((path.name for path in source_images), key=_acquisition_natural_key)
        order_evidence = {
            "status": "verified",
            "method": "manifest_explicit_filename",
            "record_count": len(ordered_names),
        }
    else:
        ordered_names, order_evidence, captured_positions = _acquisition_capture_order(source_images)
    binding = bind_acquisition_manifest(
        manifest,
        ordered_names,
        binding_method=str(order_evidence["method"]),
        capture_order_evidence=order_evidence,
        captured_positions=captured_positions,
    )
    pairs_path = qa_dir / "acquisition_pairs.txt"
    scaffold_path = qa_dir / "acquisition_scaffold.txt"
    levels_path = qa_dir / "acquisition_levels.json"
    _write_text_atomic(
        pairs_path,
        "".join(f"{pair['filename_a']} {pair['filename_b']}\n" for pair in binding["pairs"]),
    )
    _write_text_atomic(
        scaffold_path,
        "".join(f"{name}\n" for name in binding["scaffold_filenames"]),
    )
    if len(binding["pairs"]) < max(1, len(source_images) - 1):
        raise ValueError("Acquisition graph does not contain enough pairs to connect every captured image")
    if len(binding["scaffold_filenames"]) < 2:
        raise ValueError("Acquisition scaffold requires at least two captured images")
    level_by_id = {
        str(level["level_id"]): dict(level)
        for level in manifest.get("levels") or []
        if isinstance(level, Mapping)
    }
    filename_by_id = dict(binding["filename_by_image_id"])
    image_records = []
    for image in manifest.get("images") or []:
        if not isinstance(image, Mapping):
            continue
        image_id = str(image["image_id"])
        image_records.append({
            "image_id": image_id,
            "filename": filename_by_id[image_id],
            "level_id": str(image["level_id"]),
            "level_index": int(image["level_index"]),
            "level": level_by_id.get(str(image["level_id"]), {}),
            "geometry_source": str(image.get("geometry_source") or "unknown"),
            "counts_as_independent_observation": image.get("counts_as_independent_observation") is True,
            "effective_gsd_cm_px": image.get("effective_gsd_cm_px"),
            "view_role": image.get("view_role"),
            "parent_image_ids": list(image.get("parent_image_ids") or []),
        })
    level_document = {
        "schema": "dronestrata.acquisition-level-binding/v1",
        "manifest_sha256": binding["manifest_sha256"],
        "binding_sha256": binding["integrity"]["sha256"],
        "images": image_records,
        "synthetic_observation_policy": binding["synthetic_observation_policy"],
    }
    _write_json_atomic(qa_dir / "acquisition_manifest.json", manifest)
    _write_json_atomic(qa_dir / "acquisition_binding.json", binding)
    _write_json_atomic(levels_path, level_document)
    return {
        "binding": binding,
        "pairs_path": pairs_path,
        "scaffold_path": scaffold_path,
        "levels_path": levels_path,
        "pair_count": len(binding["pairs"]),
        "scaffold_count": len(binding["scaffold_filenames"]),
    }


def _hierarchy_matches_command(
    colmap: str,
    database: Path,
    pair_list: Path,
    *,
    tiepoint_profile: str,
) -> list[str]:
    command = _env_run(
        colmap,
        "matches_importer",
        "--database_path",
        str(database),
        "--match_list_path",
        str(pair_list),
        "--match_type",
        "pairs",
        "--FeatureMatching.type",
        "SIFT_BRUTEFORCE",
        "--FeatureMatching.use_gpu",
        "1",
        "--FeatureMatching.gpu_index",
        "0",
        "--FeatureMatching.guided_matching",
        "1",
    )
    if str(tiepoint_profile or "standard").lower() == "forest_low_texture":
        command.extend((
            "--SiftMatching.max_ratio",
            "0.85",
            "--SiftMatching.max_distance",
            "0.8",
            "--TwoViewGeometry.min_num_inliers",
            "12",
            "--TwoViewGeometry.min_inlier_ratio",
            "0.15",
            "--TwoViewGeometry.max_num_trials",
            "30000",
        ))
    return command


def _hierarchy_scaffold_mapper_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    output_path: Path,
    scaffold_list: Path,
    *,
    prior_position_std_xy_m: float | None = None,
    prior_position_std_z_m: float | None = None,
    robust_prior_loss: bool = True,
    refine_principal_point: bool = False,
    fix_focal_length: bool = False,
) -> list[str]:
    if (prior_position_std_xy_m is None) != (prior_position_std_z_m is None):
        raise ValueError("Both hierarchy pose-prior standard deviations must be supplied together")
    if prior_position_std_xy_m is None:
        command = _env_run(
            colmap,
            "mapper",
            "--database_path",
            str(database),
            "--image_path",
            str(images_dir),
            "--output_path",
            str(output_path),
        )
    else:
        command = _pose_prior_mapper_command(
            colmap,
            database,
            images_dir,
            output_path,
            prior_position_std_xy_m=float(prior_position_std_xy_m),
            prior_position_std_z_m=float(prior_position_std_z_m),
            robust_prior_loss=robust_prior_loss,
            refine_principal_point=refine_principal_point,
            fix_focal_length=fix_focal_length,
        )
    command.extend((
        "--Mapper.image_list_path",
        str(scaffold_list),
        "--Mapper.multiple_models",
        "0",
        "--Mapper.init_min_num_inliers",
        "15",
        "--Mapper.abs_pose_min_num_inliers",
        "10",
        "--Mapper.min_num_matches",
        "10",
    ))
    return command


def _hierarchy_image_registrator_command(
    colmap: str,
    database: Path,
    input_path: Path,
    output_path: Path,
) -> list[str]:
    return _env_run(
        colmap,
        "image_registrator",
        "--database_path",
        str(database),
        "--input_path",
        str(input_path),
        "--output_path",
        str(output_path),
        "--Mapper.fix_existing_frames",
        "0",
        "--Mapper.abs_pose_min_num_inliers",
        "10",
        "--Mapper.min_num_matches",
        "10",
    )


def _hierarchy_triangulator_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    input_path: Path,
    output_path: Path,
) -> list[str]:
    return _env_run(
        colmap,
        "point_triangulator",
        "--database_path",
        str(database),
        "--image_path",
        str(images_dir),
        "--input_path",
        str(input_path),
        "--output_path",
        str(output_path),
        "--clear_points",
        "1",
        "--Mapper.tri_ignore_two_view_tracks",
        "0",
        "--Mapper.tri_min_angle",
        "0.5",
        "--Mapper.filter_min_tri_angle",
        "0.75",
    )


def _hierarchy_bundle_adjuster_command(
    colmap: str,
    input_path: Path,
    output_path: Path,
) -> list[str]:
    return _env_run(
        colmap,
        "bundle_adjuster",
        "--input_path",
        str(input_path),
        "--output_path",
        str(output_path),
        "--BundleAdjustment.refine_focal_length",
        "1",
        "--BundleAdjustment.refine_principal_point",
        "0",
        "--BundleAdjustment.refine_extra_params",
        "1",
        "--BundleAdjustment.refine_points3D",
        "1",
        "--BundleAdjustmentCeres.max_num_iterations",
        "100",
    )


def _hierarchy_pose_prior_bundle_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    input_path: Path,
    output_path: Path,
    *,
    prior_position_std_xy_m: float,
    prior_position_std_z_m: float,
    robust_prior_loss: bool,
    refine_principal_point: bool,
    fix_focal_length: bool,
) -> list[str]:
    """Refine the complete hierarchy while retaining GPS uncertainty weights."""

    command = _pose_prior_mapper_command(
        colmap,
        database,
        images_dir,
        output_path,
        input_path=input_path,
        prior_position_std_xy_m=prior_position_std_xy_m,
        prior_position_std_z_m=prior_position_std_z_m,
        robust_prior_loss=robust_prior_loss,
        refine_principal_point=refine_principal_point,
        fix_focal_length=fix_focal_length,
    )
    command.extend((
        "--Mapper.multiple_models",
        "0",
        "--Mapper.fix_existing_frames",
        "0",
        "--Mapper.ba_global_max_num_iterations",
        "100",
        "--Mapper.ba_global_max_refinements",
        "5",
        "--Mapper.max_runtime_seconds",
        str(_HIERARCHY_BUNDLE_MAX_RUNTIME_SECONDS),
    ))
    return command


def _hierarchy_bundle_runtime_record(
    *,
    elapsed_seconds: float,
    cap_seconds: int | None,
) -> dict[str, Any]:
    """Describe the authoritative bundle's wall clock against its runtime cap.

    COLMAP's ``max_runtime_seconds`` stops the mapper between iterations
    without any failure signal, so a capped bundle that ran for at least the
    cap may have been truncated; one that finished under the cap cannot have
    been.  Only the wall clock is observable here, hence "possible".
    """

    elapsed = round(float(elapsed_seconds), 3)
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ValueError("authoritative bundle elapsed time must be a finite, non-negative number of seconds")
    cap = int(cap_seconds) if cap_seconds is not None else None
    if cap is not None and cap <= 0:
        raise ValueError("authoritative bundle runtime cap must be positive when present")
    return {
        "elapsed_seconds": elapsed,
        "cap_seconds": cap,
        "capped": cap is not None,
        "possible_truncation": cap is not None and elapsed >= float(cap),
    }


def _hierarchy_scaffold_model(root: Path) -> Path:
    models = sorted(
        directory
        for directory in root.iterdir()
        if directory.is_dir()
        and ((directory / "images.bin").is_file() or (directory / "images.txt").is_file())
    ) if root.is_dir() else []
    if not models:
        raise RuntimeError("COLMAP did not produce an overview scaffold model")
    return max(models, key=lambda model: (_model_image_count(model), model.name))


def _aliked_feature_extractor_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    *,
    model_path: Path,
    image_list_path: Path | None = None,
) -> list[str]:
    """Build the isolated, memory-bounded ALIKED recovery extractor."""

    command = _env_run(
        colmap,
        "feature_extractor",
        "--database_path",
        str(database),
        "--image_path",
        str(images_dir),
        "--ImageReader.camera_model",
        _EXTRACTION_CAMERA_MODEL,
        "--ImageReader.single_camera",
        "1",
        "--FeatureExtraction.type",
        "ALIKED_N16ROT",
        "--FeatureExtraction.num_threads",
        "1",
        "--FeatureExtraction.use_gpu",
        "1",
        "--FeatureExtraction.gpu_index",
        "0",
        "--FeatureExtraction.max_image_size",
        str(_ALIKED_MAX_IMAGE_SIZE),
        "--AlikedExtraction.max_num_features",
        str(_ALIKED_MAX_FEATURES),
        "--AlikedExtraction.min_score",
        "0.1",
        "--AlikedExtraction.n16rot_model_path",
        str(model_path),
    )
    if image_list_path is not None:
        command.extend(["--image_list_path", str(image_list_path)])
    return command


def _aliked_matcher_command(
    colmap: str,
    matcher: str,
    database: Path,
    *,
    model_path: Path,
    sequential_overlap: int | None = None,
    spatial_max_distance_m: float | None = None,
    spatial_max_num_neighbors: int | None = None,
) -> list[str]:
    """Build a bounded ALIKED brute-force matcher command.

    COLMAP 4.1 aborts when guided matching is combined with ALIKED. Keeping the
    option explicitly disabled is therefore part of this recovery contract.
    """

    if matcher not in {"spatial_matcher", "sequential_matcher"}:
        raise ValueError("ALIKED recovery only permits bounded spatial or sequential matching")
    command = _env_run(
        colmap,
        matcher,
        "--database_path",
        str(database),
        "--FeatureMatching.type",
        "ALIKED_BRUTEFORCE",
        "--FeatureMatching.num_threads",
        "1",
        "--FeatureMatching.use_gpu",
        "1",
        "--FeatureMatching.gpu_index",
        "0",
        "--FeatureMatching.guided_matching",
        "0",
        "--FeatureMatching.max_num_matches",
        str(_ALIKED_MAX_FEATURES),
        "--AlikedMatching.brute_force_min_cossim",
        "0.55",
        "--AlikedMatching.brute_force_max_ratio",
        "1",
        "--AlikedMatching.brute_force_cross_check",
        "1",
        "--AlikedMatching.bruteforce_model_path",
        str(model_path),
        "--TwoViewGeometry.min_num_inliers",
        "12",
        "--TwoViewGeometry.min_inlier_ratio",
        "0.1",
        "--TwoViewGeometry.max_num_trials",
        "30000",
    )
    if matcher == "spatial_matcher":
        distance = float(spatial_max_distance_m or 220.0)
        neighbors = int(spatial_max_num_neighbors or 36)
        if not math.isfinite(distance) or distance <= 0 or neighbors <= 0:
            raise ValueError("ALIKED spatial graph bounds must be positive and finite")
        command.extend((
            "--SpatialMatching.ignore_z",
            "1",
            "--SpatialMatching.max_distance",
            f"{distance:g}",
            "--SpatialMatching.max_num_neighbors",
            str(neighbors),
        ))
    else:
        overlap = int(sequential_overlap or 16)
        if overlap <= 0:
            raise ValueError("ALIKED sequential overlap must be positive")
        command.extend(("--SequentialMatching.overlap", str(overlap)))
    return command


def _verified_aliked_model_paths() -> tuple[dict[str, Path], dict[str, Any]]:
    """Resolve only local, hash-verified models; never download during a build."""

    resolved: dict[str, Path] = {}
    evidence: dict[str, Any] = {}
    for role, (filename, expected_sha256) in _ALIKED_MODEL_SPECS.items():
        path = _ALIKED_MODEL_ROOT / filename
        path = path if path.is_file() and _sha256_file(path) == expected_sha256 else None
        if path is None:
            raise RuntimeError(
                f"Verified ALIKED {role} model is unavailable. Dependency repair must install "
                f"{filename} with SHA256 {expected_sha256} before learned recovery can run."
            )
        resolved[role] = path
        evidence[role] = {
            "path": str(path),
            "sha256": expected_sha256,
            "managed": path.parent == _ALIKED_MODEL_ROOT,
        }
    return resolved, evidence


def _reconstruction_needs_recovery(
    registration_ratio: float,
    aoi_extent_ratio: float | None,
    *,
    min_registration_ratio: float,
    min_aoi_extent_ratio: float,
    require_aoi_evidence: bool = False,
) -> bool:
    return registration_ratio < min_registration_ratio or (
        aoi_extent_ratio is None and require_aoi_evidence
    ) or (
        aoi_extent_ratio is not None and aoi_extent_ratio < min_aoi_extent_ratio
    )


def _reconstruction_score(
    *,
    registered_images: int,
    registration_ratio: float,
    aoi_extent_ratio: float | None,
    min_registration_ratio: float,
    min_aoi_extent_ratio: float,
    require_aoi_evidence: bool = False,
) -> tuple[int, int, float, float, int]:
    """Prefer candidates that clear both publication gates before raw image count."""

    registration_passed = registration_ratio >= min_registration_ratio
    aoi_passed = (
        aoi_extent_ratio is not None and aoi_extent_ratio >= min_aoi_extent_ratio
    ) if require_aoi_evidence else (
        aoi_extent_ratio is None or aoi_extent_ratio >= min_aoi_extent_ratio
    )
    registration_progress = registration_ratio / max(min_registration_ratio, 1e-9)
    aoi_progress = (
        0.0 if require_aoi_evidence else 1.0
    ) if aoi_extent_ratio is None else aoi_extent_ratio / max(min_aoi_extent_ratio, 1e-9)
    return (
        int(registration_passed and aoi_passed),
        int(registration_passed) + int(aoi_passed),
        min(registration_progress, aoi_progress),
        registration_progress + aoi_progress,
        registered_images,
    )


@dataclass(frozen=True)
class _ReconstructionCandidate:
    model: Path
    registered_names: frozenset[str]
    registered_images: int
    registered_control_count: int
    registration_ratio: float
    aoi_extent_ratio: float | None
    passes_registration_gate: bool
    passes_aoi_gate: bool
    score: tuple[int, int, float, float, int]


def _reconstruction_candidates(
    sparse: Path,
    images_dir: Path,
    source_image_names: Sequence[str],
    source_control_names: set[str],
    *,
    min_registration_ratio: float,
    min_aoi_extent_ratio: float,
    require_utm: bool,
    validated_gps_by_name: Mapping[str, tuple[float, float]] | None = None,
) -> list[_ReconstructionCandidate]:
    """Evaluate every mapper component before choosing one for dense work."""

    if not sparse.is_dir():
        return []
    models = sorted(
        directory
        for directory in sparse.iterdir()
        if directory.is_dir()
        and ((directory / "images.bin").is_file() or (directory / "images.txt").is_file())
    )
    candidates: list[_ReconstructionCandidate] = []
    source_count = max(1, len(source_image_names))
    for model in models:
        names = frozenset(_model_image_names(model))
        registered = len(names) or _model_image_count(model)
        registration_ratio = registered / source_count
        if validated_gps_by_name is None:
            extent_ratio = _gps_extent_ratio(images_dir, list(source_image_names), set(names))
        else:
            extent_ratio = _gps_extent_ratio(
                images_dir,
                list(source_image_names),
                set(names),
                validated_gps_by_name=validated_gps_by_name,
            )
        registration_passed = registration_ratio >= min_registration_ratio
        aoi_passed = (
            extent_ratio is not None and extent_ratio >= min_aoi_extent_ratio
        ) if require_utm else (
            extent_ratio is None or extent_ratio >= min_aoi_extent_ratio
        )
        candidates.append(_ReconstructionCandidate(
            model=model,
            registered_names=names,
            registered_images=registered,
            registered_control_count=len(set(names) & source_control_names),
            registration_ratio=registration_ratio,
            aoi_extent_ratio=extent_ratio,
            passes_registration_gate=registration_passed,
            passes_aoi_gate=aoi_passed,
            score=_reconstruction_score(
                registered_images=registered,
                registration_ratio=registration_ratio,
                aoi_extent_ratio=extent_ratio,
                min_registration_ratio=min_registration_ratio,
                min_aoi_extent_ratio=min_aoi_extent_ratio,
                require_aoi_evidence=require_utm,
            ),
        ))
    candidates.sort(key=_candidate_selection_key, reverse=True)
    return candidates


def _candidate_passes_reconstruction_gates(candidate: _ReconstructionCandidate) -> bool:
    sparse_geometry = _sparse_geometry_evidence(
        candidate.model,
        candidate.registered_images,
    )
    return bool(
        candidate.passes_registration_gate
        and candidate.passes_aoi_gate
        and sparse_geometry.get("status") == "passed"
    )


def _candidate_qa(candidate: _ReconstructionCandidate, run_dir: Path) -> dict[str, Any]:
    sparse_geometry = _sparse_geometry_evidence(
        candidate.model,
        candidate.registered_images,
    )
    return {
        "model": str(candidate.model.relative_to(run_dir)),
        "registered_images": candidate.registered_images,
        "readable_registered_names": len(candidate.registered_names),
        "registered_3d_gps_control_count": candidate.registered_control_count,
        "registration_ratio": candidate.registration_ratio,
        "aoi_extent_ratio": candidate.aoi_extent_ratio,
        "passes_registration_gate": candidate.passes_registration_gate,
        "passes_aoi_gate": candidate.passes_aoi_gate,
        "sparse_geometry": sparse_geometry,
        "passes_reconstruction_gates": _candidate_passes_reconstruction_gates(candidate),
    }


def _candidate_selection_key(candidate: _ReconstructionCandidate) -> tuple[Any, ...]:
    """Prefer defensible multiview geometry before registration completeness."""

    sparse_geometry = _sparse_geometry_evidence(
        candidate.model,
        candidate.registered_images,
    )
    return (sparse_geometry.get("status") == "passed", *candidate.score)


def _mark_selected_reconstruction_attempts(
    attempts: Sequence[dict[str, Any]],
    selected_model_path: str,
) -> None:
    """Keep attempt-level summaries consistent with the selected component."""

    metric_keys = (
        "registered_images",
        "readable_registered_names",
        "registered_3d_gps_control_count",
        "registration_ratio",
        "aoi_extent_ratio",
        "passes_registration_gate",
        "passes_aoi_gate",
        "sparse_geometry",
        "passes_reconstruction_gates",
    )
    for attempt in attempts:
        selected_component: dict[str, Any] | None = None
        for component in attempt.get("components") or []:
            component["selected"] = component.get("model") == selected_model_path
            if component["selected"]:
                selected_component = component
        attempt["selected"] = selected_component is not None
        if selected_component is None:
            attempt.pop("selected_component", None)
            continue
        attempt["selected_component"] = selected_model_path
        attempt["model"] = selected_model_path
        for key in metric_keys:
            if key in selected_component:
                attempt[key] = selected_component[key]


def _recovery_enabled(recovery_matching: str) -> bool:
    return str(recovery_matching or "").strip().lower() not in {"", "none", "off", "disabled"}


def colmap_recovery_preflight(recovery_matching: str) -> dict[str, Any]:
    """Verify optional learned recovery before any reconstruction work starts."""

    mode = str(recovery_matching or "").strip().lower()
    if not _recovery_enabled(recovery_matching):
        return {
            "ok": True,
            "enabled": False,
            "mode": mode or "off",
            "detail": "Learned recovery was explicitly disabled; this build will use SIFT only.",
        }

    try:
        from .dependency_doctor import colmap_learned_recovery_readiness

        readiness = colmap_learned_recovery_readiness()
    except Exception as exc:
        readiness = {
            "ok": False,
            "detail": f"The local ALIKED readiness check could not complete: {exc}",
            "install": None,
        }
    if readiness.get("ok"):
        return {
            "ok": True,
            "enabled": True,
            "mode": mode,
            "detail": str(readiness.get("detail") or "Learned recovery is ready."),
            "readiness": readiness,
        }

    install = readiness.get("install") if isinstance(readiness.get("install"), Mapping) else None
    detail = str(readiness.get("detail") or "Verified ALIKED recovery prerequisites are unavailable.")
    error = (
        "Learned registration recovery is enabled, but its verified local prerequisites are not ready. "
        f"{detail} In Local system check, choose Repair for COLMAP and approve the single local repair action. "
        "To continue with the existing SIFT-only pipeline instead, set Recovery matching to Off."
    )
    return {
        "ok": False,
        "enabled": True,
        "mode": mode,
        "error_code": "colmap_learned_recovery_unavailable",
        "error": error,
        "detail": detail,
        "dependency": "colmap",
        "dependency_repair": {
            "name": "colmap",
            "label": "Repair COLMAP",
            "method": "POST",
            "path": "/api/dependencies/install",
            "payload": {"name": "colmap"},
            "requires_approval": True,
            "install": dict(install) if install is not None else None,
        },
        "readiness": readiness,
    }


def _ordinary_recovery_matcher(
    recovery_matching: str,
    *,
    source_image_count: int,
    initial_strategy: str,
) -> str | None:
    if not _recovery_enabled(recovery_matching) or initial_strategy == "exhaustive":
        return None
    mode = str(recovery_matching).strip().lower()
    if mode in {"exhaustive", "thorough", "all"}:
        return "exhaustive"
    return "exhaustive" if source_image_count <= 350 else "wide-sequential"


def _database_pose_prior_count(database: Path) -> int:
    """Count finite 3D pose priors COLMAP imported during feature extraction."""

    if not database.is_file():
        return 0
    try:
        uri = f"file:{database.resolve().as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(pose_priors)")}
            if "position" not in columns:
                return 0
            positions = connection.execute("SELECT position FROM pose_priors").fetchall()
        valid = 0
        for row in positions:
            blob = row[0] if row else None
            if not isinstance(blob, bytes) or len(blob) != 24:
                continue
            coordinates = struct.unpack("<3d", blob)
            if all(math.isfinite(value) for value in coordinates):
                valid += 1
        return valid
    except (OSError, sqlite3.Error, struct.error, TypeError, ValueError):
        return 0


def _enough_pose_priors(pose_prior_count: int) -> bool:
    from . import georeference

    return int(pose_prior_count) >= georeference.MIN_CONTROL_COUNT


def _database_recovery_counts(connection: sqlite3.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in ("pose_priors", "matches", "two_view_geometries"):
        row = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        counts[table] = int(row[0]) if row else 0
    return counts


def _database_file_identity(database: Path) -> dict[str, Any]:
    """Capture logical and physical SQLite identity without opening it writable."""

    if not database.is_file():
        raise FileNotFoundError(database)
    uri = f"file:{database.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        quick_check = connection.execute("PRAGMA quick_check").fetchone()
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        logical_counts = {
            table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in (
                "cameras",
                "images",
                "pose_priors",
                "keypoints",
                "descriptors",
                "matches",
                "two_view_geometries",
            )
            if table in tables
        }
    if not quick_check or str(quick_check[0]).lower() != "ok":
        raise RuntimeError(f"Primary COLMAP database failed SQLite quick_check: {quick_check}")
    files: dict[str, dict[str, Any]] = {}
    for label, path in (
        ("main", database),
        ("wal", database.with_name(database.name + "-wal")),
    ):
        if path.is_file():
            files[label] = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
    return {
        "sqlite_quick_check": str(quick_check[0]),
        "logical_counts": logical_counts,
        "files": files,
    }


def _aliked_database_audit(
    database: Path,
    *,
    expected_image_names: Sequence[str],
    expected_pose_prior_count: int,
    max_features: int = _ALIKED_MAX_FEATURES,
) -> dict[str, Any]:
    """Fail closed on mixed, incomplete, oversized, or non-finite learned data."""

    uri = f"file:{database.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        quick_check = connection.execute("PRAGMA quick_check").fetchone()
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        required_tables = {
            "images",
            "pose_priors",
            "keypoints",
            "descriptors",
            "matches",
            "two_view_geometries",
        }
        missing_tables = sorted(required_tables - tables)
        if missing_tables:
            raise RuntimeError(
                "ALIKED recovery database is missing tables: " + ", ".join(missing_tables)
            )
        image_rows = connection.execute(
            """
            SELECT i.image_id, i.name,
                   k.rows, k.cols, length(k.data),
                   d.type, d.rows, d.cols, length(d.data)
            FROM images AS i
            LEFT JOIN keypoints AS k ON k.image_id = i.image_id
            LEFT JOIN descriptors AS d ON d.image_id = i.image_id
            ORDER BY i.name
            """
        ).fetchall()
        pose_rows = connection.execute("SELECT position FROM pose_priors").fetchall()
        counts = {
            table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in required_tables
        }

    if not quick_check or str(quick_check[0]).lower() != "ok":
        raise RuntimeError(f"ALIKED recovery database failed SQLite quick_check: {quick_check}")
    actual_names = [str(row[1]) for row in image_rows]
    expected_names = sorted(str(name) for name in expected_image_names)
    if actual_names != expected_names:
        missing = sorted(set(expected_names) - set(actual_names))
        unexpected = sorted(set(actual_names) - set(expected_names))
        raise RuntimeError(
            "ALIKED recovery image set differs from the staged source set: "
            f"expected={len(expected_names)}, actual={len(actual_names)}, "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    feature_counts: list[int] = []
    features_by_image_id: dict[int, int] = {}
    for row in image_rows:
        image_id = int(row[0])
        name = str(row[1])
        keypoint_rows, keypoint_cols, keypoint_bytes = row[2:5]
        descriptor_type, descriptor_rows, descriptor_cols, descriptor_bytes = row[5:9]
        if not all(value is not None for value in row[2:9]):
            raise RuntimeError(f"ALIKED recovery has missing feature data for {name}")
        keypoint_rows = int(keypoint_rows)
        descriptor_rows = int(descriptor_rows)
        if not (1 <= keypoint_rows <= int(max_features)) or descriptor_rows != keypoint_rows:
            raise RuntimeError(
                f"ALIKED feature cap or row parity failed for {name}: "
                f"keypoints={keypoint_rows}, descriptors={descriptor_rows}, cap={max_features}"
            )
        if int(keypoint_cols) != 6 or int(keypoint_bytes) != keypoint_rows * 6 * 4:
            raise RuntimeError(f"ALIKED keypoint layout is invalid for {name}")
        if (
            int(descriptor_type) != 1
            or int(descriptor_cols) != 512
            # COLMAP stores learned float descriptors in its byte-matrix
            # container. ALIKED's 128 float32 values are therefore recorded
            # as 512 byte columns per row, not 512 float32 columns.
            or int(descriptor_bytes) != descriptor_rows * 512
        ):
            raise RuntimeError(
                f"ALIKED descriptor layout is invalid or mixed with another feature type for {name}"
            )
        feature_counts.append(keypoint_rows)
        features_by_image_id[image_id] = keypoint_rows

    # Stream one image payload at a time. Fetching all 512-column descriptor
    # blobs at once would itself create avoidable memory pressure in the UI
    # process for large surveys.
    with sqlite3.connect(uri, uri=True) as connection:
        for name, keypoint_data, descriptor_data in connection.execute(
            """
            SELECT i.name, k.data, d.data
            FROM images AS i
            JOIN keypoints AS k ON k.image_id = i.image_id
            JOIN descriptors AS d ON d.image_id = i.image_id
            ORDER BY i.name
            """
        ):
            keypoint_values = np.frombuffer(keypoint_data, dtype="<f4")
            descriptor_values = np.frombuffer(descriptor_data, dtype="<f4")
            if not np.isfinite(keypoint_values).all():
                raise RuntimeError(f"ALIKED keypoints contain non-finite values for {name}")
            if not np.isfinite(descriptor_values).all():
                raise RuntimeError(f"ALIKED descriptors contain non-finite values for {name}")

        pair_record_count = 0
        for table in ("matches", "two_view_geometries"):
            for pair_id, rows, cols, data in connection.execute(
                f"SELECT pair_id, rows, cols, data FROM {table}"
            ):
                pair_record_count += 1
                rows = int(rows)
                cols = int(cols)
                if rows < 0 or rows > int(max_features) or cols != 2:
                    raise RuntimeError(
                        f"ALIKED {table} layout is invalid: rows={rows}, cols={cols}, cap={max_features}"
                    )
                if rows == 0:
                    # COLMAP records attempted pairs that fail geometric
                    # verification as a zero-row geometry with a NULL blob.
                    # NULL is valid only for this empty representation.
                    if data not in (None, b""):
                        raise RuntimeError(
                            f"ALIKED {table} blob length does not match its row/column metadata"
                        )
                    payload = b""
                else:
                    if not isinstance(data, bytes) or len(data) != rows * cols * 4:
                        raise RuntimeError(
                            f"ALIKED {table} blob length does not match its row/column metadata"
                        )
                    payload = data
                image_id2 = int(pair_id) % _COLMAP_MAX_IMAGE_ID
                image_id1 = (int(pair_id) - image_id2) // _COLMAP_MAX_IMAGE_ID
                if image_id1 == image_id2 or image_id1 not in features_by_image_id or image_id2 not in features_by_image_id:
                    raise RuntimeError(f"ALIKED {table} references an unknown or duplicate image pair")
                indices = np.frombuffer(payload, dtype="<u4").reshape(rows, cols)
                if rows and (
                    np.any(indices[:, 0] >= features_by_image_id[image_id1])
                    or np.any(indices[:, 1] >= features_by_image_id[image_id2])
                ):
                    raise RuntimeError(f"ALIKED {table} contains an out-of-range feature index")

    finite_priors = 0
    for row in pose_rows:
        blob = row[0] if row else None
        if not isinstance(blob, bytes) or len(blob) != 24:
            continue
        coordinates = struct.unpack("<3d", blob)
        if all(math.isfinite(value) for value in coordinates):
            finite_priors += 1
    if len(pose_rows) != int(expected_pose_prior_count) or finite_priors != len(pose_rows):
        raise RuntimeError(
            "ALIKED recovery pose priors are missing or non-finite: "
            f"expected={expected_pose_prior_count}, rows={len(pose_rows)}, finite={finite_priors}"
        )
    return {
        "sqlite_quick_check": str(quick_check[0]),
        "image_count": len(image_rows),
        "image_names_sha256": hashlib.sha256(
            "\n".join(actual_names).encode("utf-8")
        ).hexdigest(),
        "finite_pose_prior_count": finite_priors,
        "feature_count": {
            "minimum": min(feature_counts),
            "maximum": max(feature_counts),
            "total": sum(feature_counts),
            "hard_cap_per_image": int(max_features),
        },
        "descriptor_contract": {
            "type": 1,
            "byte_columns": 512,
            "float32_dimensions": 128,
            "storage": "float32_reinterpreted_as_uint8",
        },
        "validated_pair_record_count": pair_record_count,
        "logical_counts": counts,
        "main_file_sha256": _sha256_file(database),
    }


def _recovery_database_audit(database: Path) -> dict[str, Any]:
    uri = f"file:{database.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        quick_check = connection.execute("PRAGMA quick_check").fetchone()
        counts = _database_recovery_counts(connection)
    if not quick_check or str(quick_check[0]).lower() != "ok":
        raise RuntimeError(f"Pose-prior recovery database failed SQLite quick_check: {quick_check}")
    wal = database.with_name(database.name + "-wal")
    return {
        "logical_counts": counts,
        "sqlite_quick_check": str(quick_check[0]),
        "main_file_sha256": _sha256_file(database),
        "wal_present": wal.is_file(),
        "wal_size_bytes": wal.stat().st_size if wal.is_file() else 0,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_pose_prior_recovery_database(
    source: Path,
    destination: Path,
    evidence_path: Path,
    *,
    pose_prior_count: int,
) -> dict[str, Any]:
    """Snapshot SQLite, including WAL state, without mutating the primary DB."""

    if destination.exists():
        raise FileExistsError(f"Pose-prior recovery database already exists: {destination}")
    source_uri = f"file:{source.resolve().as_posix()}?mode=ro"
    try:
        with sqlite3.connect(source_uri, uri=True) as source_connection:
            source_counts = _database_recovery_counts(source_connection)
            with sqlite3.connect(destination) as destination_connection:
                source_connection.backup(destination_connection)
                quick_check = destination_connection.execute("PRAGMA quick_check").fetchone()
                destination_counts = _database_recovery_counts(destination_connection)
        if not quick_check or str(quick_check[0]).lower() != "ok":
            raise RuntimeError(f"Pose-prior recovery database failed SQLite quick_check: {quick_check}")
        if source_counts != destination_counts:
            raise RuntimeError(
                "Pose-prior recovery database logical counts changed during snapshot: "
                f"source={source_counts}, recovery={destination_counts}"
            )
        if source_counts["pose_priors"] != int(pose_prior_count):
            raise RuntimeError(
                "Pose-prior count changed before the recovery snapshot: "
                f"observed={pose_prior_count}, snapshot={source_counts['pose_priors']}"
            )
        destination_sha256 = _sha256_file(destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    evidence = {
        "schema": "dronestrata.colmap-pose-prior-recovery/v1",
        "status": "prepared",
        "source_database": str(source),
        "recovery_database": str(destination),
        "recovery_main_file_sha256_before_mapper": destination_sha256,
        "size_bytes": destination.stat().st_size,
        "pose_prior_count": int(pose_prior_count),
        "source_logical_counts": source_counts,
        "recovery_logical_counts": destination_counts,
        "sqlite_quick_check": str(quick_check[0]),
        "covariance_override_std_m": {"x": 5.0, "y": 5.0, "z": 10.0},
        "robust_prior_loss": True,
        "prior_position_loss_scale": 7.82,
    }
    _write_json_atomic(evidence_path, evidence)
    return evidence


def _pose_prior_mapper_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    output_path: Path,
    *,
    input_path: Path | None = None,
    prior_position_std_xy_m: float = 5.0,
    prior_position_std_z_m: float = 10.0,
    robust_prior_loss: bool = True,
    refine_principal_point: bool = False,
    fix_focal_length: bool = False,
) -> list[str]:
    if (
        not math.isfinite(prior_position_std_xy_m)
        or not math.isfinite(prior_position_std_z_m)
        or prior_position_std_xy_m <= 0
        or prior_position_std_z_m <= 0
    ):
        raise ValueError("Pose-prior standard deviations must be positive and finite")
    command = _env_run(
        colmap,
        "pose_prior_mapper",
        "--database_path",
        str(database),
        "--image_path",
        str(images_dir),
        "--output_path",
        str(output_path),
    )
    if input_path is not None:
        command.extend(("--input_path", str(input_path)))
    command.extend((
        "--Mapper.init_min_num_inliers",
        "15",
        "--Mapper.abs_pose_min_num_inliers",
        "10",
        "--Mapper.min_num_matches",
        "10",
        "--overwrite_priors_covariance",
        "1",
        "--prior_position_std_x",
        f"{prior_position_std_xy_m:g}",
        "--prior_position_std_y",
        f"{prior_position_std_xy_m:g}",
        "--prior_position_std_z",
        f"{prior_position_std_z_m:g}",
        "--use_robust_loss_on_prior_position",
        "1" if robust_prior_loss else "0",
        "--prior_position_loss_scale",
        "7.82",
    ))
    if refine_principal_point:
        command.extend(("--Mapper.ba_refine_principal_point", "1"))
    if fix_focal_length:
        # Survey-grade positions constrain the block scale; the EXIF/XMP
        # focal written at extraction is then more trustworthy than
        # self-calibration, whose drift reappears as a surface-height offset
        # even when priors pin the camera centres (measured: -6.3% focal ->
        # +7.2 m surface on the RTK benchmark).
        command.extend(("--Mapper.ba_refine_focal_length", "0"))
    return command


def _prior_position_policy(geofixes: Sequence[Any] | None) -> dict[str, Any]:
    """Derive pose-prior sigmas and loss shape from validated GPS accuracy.

    Consumer-grade fixes (the 5/10 m EXIF defaults) reproduce the historical
    recovery behaviour: 5/10 m sigmas under a robust loss, because coarse GPS
    carries genuine outliers. Verified survey-grade positions (RTK/PPK class,
    median horizontal accuracy <= 0.5 m) switch to floored centimetre sigmas
    under a quadratic loss and anchor the extraction focal: a robust loss
    saturates beyond ~7.82 sigma, which lets bundle adjustment ignore exactly
    the positions that are most trustworthy.
    """

    def _median(values: list[float]) -> float:
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    horizontal = [
        float(fix.horizontal_accuracy_m)
        for fix in (geofixes or [])
        if math.isfinite(float(fix.horizontal_accuracy_m))
        and float(fix.horizontal_accuracy_m) > 0
    ]
    vertical = [
        float(fix.vertical_accuracy_m)
        for fix in (geofixes or [])
        if math.isfinite(float(fix.vertical_accuracy_m))
        and float(fix.vertical_accuracy_m) > 0
    ]
    if not horizontal or not vertical:
        return {
            "schema": "dronestrata.pose-prior-policy/v1",
            "basis": "no_validated_accuracy",
            "median_horizontal_accuracy_m": None,
            "median_vertical_accuracy_m": None,
            "survey_grade": False,
            "prior_position_std_xy_m": 5.0,
            "prior_position_std_z_m": 10.0,
            "robust_prior_loss": True,
            "fix_focal_length": False,
            "refine_principal_point": True,
        }
    median_h = _median(horizontal)
    median_v = _median(vertical)
    survey_grade = median_h <= _PRIOR_SURVEY_GRADE_MAX_H_ACCURACY_M
    sigma_xy = min(10.0, max(_PRIOR_SIGMA_FLOOR_XY_M, median_h))
    sigma_z = min(20.0, max(_PRIOR_SIGMA_FLOOR_Z_M, median_v))
    return {
        "schema": "dronestrata.pose-prior-policy/v1",
        "basis": "median_validated_gps_accuracy",
        "median_horizontal_accuracy_m": median_h,
        "median_vertical_accuracy_m": median_v,
        "survey_grade": survey_grade,
        "prior_position_std_xy_m": sigma_xy,
        "prior_position_std_z_m": sigma_z,
        "robust_prior_loss": not survey_grade,
        "fix_focal_length": survey_grade,
        "refine_principal_point": True,
    }


# 0.05: a measured 9.8% free-focal drift produced a -31 m product dome on the
# RTK benchmark while staying under a 0.10 threshold. Advisory evidence only.
_FOCAL_DRIFT_SUSPECT_FRACTION = 0.05
_CAMERA_MODEL_PARAM_COUNTS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
}


def _camera_focal_drift(model_dir: Path, database: Path) -> dict[str, Any]:
    """Advisory evidence: refined focals versus extraction-time initials.

    On near-planar nadir blocks, self-calibration can trade focal length
    against block curvature while reprojection stays low; the drift then
    reappears as doming (focal free) or as a surface-height offset (positions
    pinned). This never gates a build by itself — survey-grade inputs anchor
    the focal through the pose-prior policy instead — but the drift is
    recorded so operators and the recovery ladder can see it.
    """

    try:
        payload = (model_dir / "cameras.bin").read_bytes()
        offset = 8
        (count,) = struct.unpack_from("<Q", payload, 0)
        refined: dict[int, tuple[str, float]] = {}
        for _ in range(int(count)):
            camera_id, model_id, _width, _height = struct.unpack_from(
                "<iiQQ", payload, offset
            )
            offset += 24
            name, params = _CAMERA_MODEL_PARAM_COUNTS.get(
                int(model_id), (f"model_{int(model_id)}", None)
            )
            if params is None:
                return {
                    "status": "unavailable",
                    "error": f"unsupported camera model id {int(model_id)}",
                }
            values = struct.unpack_from(f"<{params}d", payload, offset)
            offset += 8 * params
            refined[int(camera_id)] = (name, float(values[0]))
        uri = f"file:{database.resolve().as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            initial = {
                int(row[0]): struct.unpack("<d", row[1][:8])[0]
                for row in connection.execute("SELECT camera_id, params FROM cameras")
                if isinstance(row[1], bytes) and len(row[1]) >= 8
            }
    except (OSError, struct.error, sqlite3.Error, ValueError) as exc:
        return {"status": "unavailable", "error": str(exc)}
    cameras = []
    any_suspected = False
    for camera_id, (model_name, refined_focal) in sorted(refined.items()):
        initial_focal = initial.get(camera_id)
        entry: dict[str, Any] = {
            "camera_id": camera_id,
            "model": model_name,
            "refined_focal_px": refined_focal,
            "initial_focal_px": initial_focal,
        }
        if initial_focal and initial_focal > 0 and math.isfinite(refined_focal):
            drift = abs(refined_focal / initial_focal - 1.0)
            entry["drift_fraction"] = drift
            entry["suspected"] = drift > _FOCAL_DRIFT_SUSPECT_FRACTION
            any_suspected = any_suspected or entry["suspected"]
        cameras.append(entry)
    return {
        "status": "measured",
        "suspect_threshold_fraction": _FOCAL_DRIFT_SUSPECT_FRACTION,
        "any_suspected": any_suspected,
        "cameras": cameras,
    }


def _gps_seed_database_layout(
    database: Path,
    source_image_names: Sequence[str],
) -> tuple[list[dict[str, int | str]], tuple[int, int, int]]:
    """Return a strict one-camera/one-frame layout for a GPS attitude seed."""

    uri = f"file:{database.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        quick_check = connection.execute("PRAGMA quick_check").fetchone()
        camera_ids = {
            int(row[0]) for row in connection.execute("SELECT camera_id FROM cameras")
        }
        rigs = [
            (int(row[0]), int(row[1]), int(row[2]))
            for row in connection.execute(
                "SELECT rig_id, ref_sensor_id, ref_sensor_type FROM rigs ORDER BY rig_id"
            )
        ]
        rows = connection.execute(
            """
            SELECT i.image_id, i.name, i.camera_id,
                   fd.frame_id, f.rig_id, fd.sensor_id, fd.sensor_type
            FROM images AS i
            JOIN frame_data AS fd
              ON fd.data_id = i.image_id AND fd.sensor_type = 0
            JOIN frames AS f ON f.frame_id = fd.frame_id
            ORDER BY i.image_id
            """
        ).fetchall()
    if not quick_check or str(quick_check[0]).lower() != "ok":
        raise RuntimeError(f"GPS seed database failed SQLite quick_check: {quick_check}")
    if len(camera_ids) != 1 or len(rigs) != 1:
        raise RuntimeError(
            "GPS-attitude recovery currently requires COLMAP's single-camera survey layout"
        )
    rig_id, reference_sensor_id, reference_sensor_type = rigs[0]
    camera_id = next(iter(camera_ids))
    if reference_sensor_type != 0 or reference_sensor_id != camera_id:
        raise RuntimeError("GPS seed rig reference does not match the survey camera")
    expected_names = list(source_image_names)
    actual_names = [str(row[1]) for row in rows]
    if len(rows) != len(expected_names) or set(actual_names) != set(expected_names):
        raise RuntimeError(
            "GPS seed database image/frame layout differs from the staged source set"
        )
    if len(set(actual_names)) != len(actual_names):
        raise RuntimeError("GPS seed database contains duplicate image/frame associations")
    result: list[dict[str, int | str]] = []
    for image_id, name, row_camera_id, frame_id, row_rig_id, sensor_id, sensor_type in rows:
        if (
            int(row_camera_id) != camera_id
            or int(row_rig_id) != rig_id
            or int(sensor_id) != camera_id
            or int(sensor_type) != 0
        ):
            raise RuntimeError("GPS seed database contains an inconsistent camera/frame association")
        result.append({
            "image_id": int(image_id),
            "name": str(name),
            "camera_id": camera_id,
            "frame_id": int(frame_id),
            "rig_id": rig_id,
        })
    return result, (rig_id, camera_id, reference_sensor_type)


def _gps_seed_camera_calibration(
    database: Path,
    camera_id: int,
) -> tuple[str, dict[str, Any]]:
    """Read the immutable feature-extraction calibration for a GPS seed."""

    uri = f"file:{database.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        row = connection.execute(
            """
            SELECT model, width, height, params, prior_focal_length
            FROM cameras
            WHERE camera_id = ?
            """,
            (int(camera_id),),
        ).fetchone()
    if row is None:
        raise RuntimeError(f"GPS seed is missing camera calibration {camera_id}")
    model_id, width, height, payload, prior_focal_length = row
    width = int(width)
    height = int(height)
    # COLMAP model ids: 2 = SIMPLE_RADIAL (f, cx, cy, k), 3 = RADIAL
    # (f, cx, cy, k1, k2). Both stay within orthorectify's supported set.
    seed_models = {2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5)}
    if int(model_id) not in seed_models or not isinstance(payload, bytes):
        raise RuntimeError(
            "GPS-attitude recovery requires the SIMPLE_RADIAL or RADIAL "
            "calibration written by DroneStrata feature extraction"
        )
    model_name, param_count = seed_models[int(model_id)]
    if len(payload) != 8 * param_count:
        raise RuntimeError(
            f"GPS seed camera payload does not match {model_name}: "
            f"{len(payload)} bytes for {param_count} parameters"
        )
    values = struct.unpack(f"<{param_count}d", payload)
    focal, principal_x, principal_y = values[0], values[1], values[2]
    radial_terms = list(values[3:])
    maximum_dimension = max(width, height)
    valid = (
        width > 0
        and height > 0
        and width <= 1_000_000
        and height <= 1_000_000
        and all(math.isfinite(value) for value in values)
        and 0.25 * maximum_dimension <= focal <= 4.0 * maximum_dimension
        and 0.0 <= principal_x <= float(width)
        and 0.0 <= principal_y <= float(height)
        and all(abs(term) <= 2.0 for term in radial_terms)
    )
    if not valid:
        raise RuntimeError(
            "GPS seed rejected an implausible feature-database camera calibration: "
            f"size={width}x{height}, focal={focal:.6g}, principal=({principal_x:.6g}, "
            f"{principal_y:.6g}), radial={radial_terms}"
        )
    params_text = " ".join(f"{value:.17g}" for value in values)
    camera_text = "\n".join((
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        "# Number of cameras: 1",
        f"{int(camera_id)} {model_name} {width} {height} {params_text}",
        "",
    ))
    return camera_text, {
        "source": "feature_database",
        "camera_id": int(camera_id),
        "model": model_name,
        "width": width,
        "height": height,
        "focal_length_px": focal,
        "principal_point_px": [principal_x, principal_y],
        "radial_distortion": radial_terms[0],
        "radial_distortion_terms": radial_terms,
        "prior_focal_length": bool(prior_focal_length),
        "validation": "passed",
    }


def _write_gps_attitude_seed_model(
    database: Path,
    images_dir: Path,
    source_image_names: Sequence[str],
    source_geofixes: Sequence[Any],
    destination: Path,
    *,
    min_registration_ratio: float,
    gdal_bin: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Author a local metric COLMAP seed from validated GPS and nadir yaw."""

    from . import georeference

    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to reuse a non-empty GPS seed model: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    layout, (rig_id, camera_id, _sensor_type) = _gps_seed_database_layout(
        database,
        source_image_names,
    )
    camera_text, camera_evidence = _gps_seed_camera_calibration(database, camera_id)

    fixes_by_name = {str(fix.name): fix for fix in source_geofixes}
    attitude_by_name: dict[str, _NadirCameraAttitude] = {}
    rejected: list[dict[str, str]] = []
    for row in layout:
        name = str(row["name"])
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or any(char.isspace() for char in name):
            rejected.append({"image": name, "reason": "unsafe_or_whitespace_image_name"})
            continue
        attitude = _xmp_camera_attitude(images_dir / relative)
        if attitude is None:
            rejected.append({"image": name, "reason": "missing_or_non_nadir_camera_attitude"})
            continue
        if name not in fixes_by_name:
            rejected.append({"image": name, "reason": "missing_validated_3d_gps"})
            continue
        attitude_by_name[name] = attitude

    minimum_seed_images = max(
        georeference.MIN_CONTROL_COUNT,
        int(math.ceil(len(source_image_names) * float(min_registration_ratio))),
    )
    if len(attitude_by_name) < minimum_seed_images:
        raise RuntimeError(
            "GPS-attitude recovery needs validated nadir attitude on enough photos to clear "
            f"the registration gate: usable={len(attitude_by_name)}, required={minimum_seed_images}"
        )
    selected_fixes = [
        fixes_by_name[str(row["name"])]
        for row in layout
        if str(row["name"]) in attitude_by_name
    ]
    crs, projected = georeference.project_fixes_to_utm(
        selected_fixes,
        gdal_bin=gdal_bin,
        env=dict(env),
    )
    projected_by_name = {fix.name: fix for fix in projected}
    anchor = np.median(
        np.asarray(
            [[fix.east_m, fix.north_m, fix.altitude_m] for fix in projected],
            dtype=np.float64,
        ),
        axis=0,
    )

    images: list[tuple[int, str]] = []
    frames: list[tuple[int, str]] = []
    yaw_sources: dict[str, int] = {}
    max_nadir_deviation = 0.0
    max_roll = 0.0
    for row in layout:
        name = str(row["name"])
        attitude = attitude_by_name.get(name)
        if attitude is None:
            continue
        fix = projected_by_name[name]
        center = np.asarray(
            [fix.east_m, fix.north_m, fix.altitude_m], dtype=np.float64
        ) - anchor
        yaw = math.radians(attitude.yaw_deg)
        # DJI yaw is clockwise from north. For a nadir camera, image x points
        # right and image y points opposite the image-up heading in local ENU.
        rotation = np.asarray(
            [
                [math.cos(yaw), -math.sin(yaw), 0.0],
                [-math.sin(yaw), -math.cos(yaw), 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        quaternion = georeference._rotation_quaternion(rotation)
        translation = -(rotation @ center)
        pose = " ".join(
            f"{value:.17g}" for value in (*quaternion, *translation.tolist())
        )
        image_id = int(row["image_id"])
        frame_id = int(row["frame_id"])
        row_camera_id = int(row["camera_id"])
        row_rig_id = int(row["rig_id"])
        images.append((image_id, f"{image_id} {pose} {row_camera_id} {name}"))
        frames.append((
            frame_id,
            f"{frame_id} {row_rig_id} {pose} 1 CAMERA {row_camera_id} {image_id}",
        ))
        yaw_sources[attitude.yaw_source] = yaw_sources.get(attitude.yaw_source, 0) + 1
        max_nadir_deviation = max(max_nadir_deviation, attitude.nadir_deviation_deg)
        max_roll = max(max_roll, abs(attitude.roll_deg))

    frame_lines = [
        "# Frame list with one line of data per frame:",
        "#   FRAME_ID, RIG_ID, RIG_FROM_WORLD[QW, QX, QY, QZ, TX, TY, TZ], NUM_DATA_IDS, DATA_IDS[] as (SENSOR_TYPE, SENSOR_ID, DATA_ID)",
        f"# Number of frames: {len(frames)}",
        *(record for _frame_id, record in sorted(frames)),
    ]
    rig_text = "\n".join((
        "# Rig calib list with one line of data per calib:",
        "#   RIG_ID, NUM_SENSORS, REF_SENSOR_TYPE, REF_SENSOR_ID, SENSORS[] as (SENSOR_TYPE, SENSOR_ID, HAS_POSE, [QW, QX, QY, QZ, TX, TY, TZ])",
        "# Number of rigs: 1",
        f"{rig_id} 1 CAMERA {camera_id}",
        "",
    ))
    _write_text_atomic(destination / "cameras.txt", camera_text)
    _write_text_atomic(destination / "rigs.txt", rig_text)
    _write_text_atomic(destination / "frames.txt", "\n".join(frame_lines) + "\n")
    keypoint_count = _write_gps_seed_images(database, destination / "images.txt", images)
    _write_text_atomic(
        destination / "points3D.txt",
        "# 3D point list\n# Number of points: 0, mean track length: 0\n",
    )
    selected_names = [name for _image_id, record in sorted(images) for name in [record.split()[-1]]]
    return {
        "schema": "dronestrata.colmap-gps-attitude-seed/v1",
        "coordinate_frame": "utm_centered_camera_seed",
        "epsg": crs.epsg,
        "source_image_count": len(source_image_names),
        "seed_image_count": len(images),
        "seed_keypoint_count": keypoint_count,
        "seed_coverage_ratio": len(images) / max(1, len(source_image_names)),
        "minimum_seed_image_count": minimum_seed_images,
        "local_anchor_utm_m": [float(value) for value in anchor],
        "attitude_model": "validated_dji_nadir_yaw",
        "camera_calibration": camera_evidence,
        "yaw_sources": yaw_sources,
        "maximum_nadir_deviation_deg": max_nadir_deviation,
        "maximum_absolute_roll_deg": max_roll,
        "rejected_image_count": len(rejected),
        "rejected_examples": rejected[:20],
        "seed_image_names_sha256": hashlib.sha256(
            "\n".join(selected_names).encode("utf-8")
        ).hexdigest(),
    }


def _write_gps_seed_images(
    database: Path,
    destination: Path,
    images: Sequence[tuple[int, str]],
) -> int:
    """Stream database keypoints into a posed text model without a RAM spike."""

    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    uri = f"file:{database.resolve().as_posix()}?mode=ro"
    total_keypoints = 0
    try:
        with sqlite3.connect(uri, uri=True) as connection, temporary.open(
            "w", encoding="utf-8"
        ) as stream:
            stream.write("# Image list with two lines of data per image:\n")
            stream.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
            stream.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
            stream.write(f"# Number of images: {len(images)}, mean observations per image: 0\n")
            for image_id, record in sorted(images):
                row = connection.execute(
                    "SELECT rows, cols, data FROM keypoints WHERE image_id = ?",
                    (int(image_id),),
                ).fetchone()
                if row is None:
                    raise RuntimeError(f"GPS seed is missing keypoints for image id {image_id}")
                keypoint_rows, keypoint_cols, payload = row
                keypoint_rows = int(keypoint_rows)
                keypoint_cols = int(keypoint_cols)
                if (
                    keypoint_rows <= 0
                    or keypoint_rows > 1_000_000
                    or keypoint_cols not in {2, 4, 6}
                    or not isinstance(payload, bytes)
                    or len(payload) != keypoint_rows * keypoint_cols * 4
                ):
                    raise RuntimeError(
                        f"GPS seed keypoint layout is invalid for image id {image_id}"
                    )
                values = np.frombuffer(payload, dtype="<f4").reshape(
                    keypoint_rows, keypoint_cols
                )
                coordinates = values[:, :2]
                if not np.isfinite(coordinates).all():
                    raise RuntimeError(
                        f"GPS seed keypoints contain non-finite coordinates for image id {image_id}"
                    )
                stream.write(record + "\n")
                for start in range(0, keypoint_rows, 2048):
                    block = coordinates[start : start + 2048]
                    stream.write(
                        " ".join(
                            f"{float(x):.9g} {float(y):.9g} -1" for x, y in block
                        )
                    )
                    if start + len(block) < keypoint_rows:
                        stream.write(" ")
                stream.write("\n")
                total_keypoints += keypoint_rows
        temporary.chmod(0o600)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return total_keypoints


def _gps_seed_triangulator_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    input_path: Path,
    output_path: Path,
) -> list[str]:
    return _env_run(
        colmap,
        "point_triangulator",
        "--database_path",
        str(database),
        "--image_path",
        str(images_dir),
        "--input_path",
        str(input_path),
        "--output_path",
        str(output_path),
        "--clear_points",
        "1",
        "--Mapper.num_threads",
        "1",
        "--Mapper.tri_create_max_angle_error",
        f"{_GPS_SEED_MAX_ANGULAR_ERROR_DEG:g}",
        "--Mapper.tri_continue_max_angle_error",
        f"{_GPS_SEED_MAX_ANGULAR_ERROR_DEG:g}",
        "--Mapper.tri_merge_max_reproj_error",
        "8",
        "--Mapper.tri_complete_max_reproj_error",
        "8",
        "--Mapper.filter_max_reproj_error",
        "8",
        "--Mapper.tri_min_angle",
        "0.25",
        "--Mapper.filter_min_tri_angle",
        "0.5",
        "--Mapper.tri_ignore_two_view_tracks",
        "0",
    )


def _gps_seed_refiner_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    input_path: Path,
    output_path: Path,
) -> list[str]:
    command = _pose_prior_mapper_command(
        colmap,
        database,
        images_dir,
        output_path,
        input_path=input_path,
        prior_position_std_xy_m=2.5,
        prior_position_std_z_m=5.0,
        robust_prior_loss=False,
    )
    command.extend((
        "--Mapper.multiple_models",
        "0",
        "--Mapper.num_threads",
        "1",
        "--Mapper.max_runtime_seconds",
        "1800",
        "--Mapper.fix_existing_frames",
        "0",
        "--Mapper.ba_refine_principal_point",
        "0",
        "--Mapper.init_min_tri_angle",
        "4",
        "--Mapper.tri_min_angle",
        "0.25",
        "--Mapper.filter_min_tri_angle",
        "0.5",
        "--Mapper.tri_ignore_two_view_tracks",
        "0",
    ))
    return command


def _run_gps_attitude_recovery(
    colmap: str,
    primary_database: Path,
    images_dir: Path,
    run_dir: Path,
    qa_dir: Path,
    *,
    source_image_names: Sequence[str],
    source_control_names: set[str],
    source_geofixes: Sequence[Any],
    expected_pose_prior_count: int,
    min_registration_ratio: float,
    min_aoi_extent_ratio: float,
    validated_gps_by_name: Mapping[str, tuple[float, float]],
    gdal_env: Mapping[str, str],
    stop_event: threading.Event | None,
) -> Iterator[dict]:
    """Triangulate SIFT in a validated GPS/nadir seed, then refine with priors."""

    recovery_database = run_dir / "db_gps_attitude_recovery.db"
    recovery_root = run_dir / "gps_attitude_recovery"
    seed_model = recovery_root / "seed_model"
    triangulated = recovery_root / "triangulated"
    candidate_root = recovery_root / "candidates"
    refined = candidate_root / "0"
    evidence_path = qa_dir / "gps_attitude_recovery.json"
    if recovery_database.exists() or recovery_root.exists():
        raise FileExistsError("Refusing to reuse partial GPS-attitude recovery artifacts")
    recovery_root.mkdir(parents=True)
    evidence: dict[str, Any] = {
        "schema": "dronestrata.colmap-gps-attitude-recovery/v1",
        "status": "preparing",
        "database": str(recovery_database.relative_to(run_dir)),
        "camera_calibration_source": "feature_database",
        "commands": [],
    }
    candidates: list[_ReconstructionCandidate] = []
    attempts: list[dict[str, Any]] = []
    caught: BaseException | None = None
    primary_before: dict[str, Any] | None = None
    try:
        primary_before = _database_file_identity(primary_database)
        evidence["primary_database_before"] = primary_before
        snapshot = _copy_pose_prior_recovery_database(
            primary_database,
            recovery_database,
            evidence_path,
            pose_prior_count=expected_pose_prior_count,
        )
        snapshot.update({
            "covariance_override_std_m": {"x": 2.5, "y": 2.5, "z": 5.0},
            "robust_prior_loss": False,
        })
        evidence["database_snapshot"] = snapshot
        seed_evidence = _write_gps_attitude_seed_model(
            recovery_database,
            images_dir,
            source_image_names,
            source_geofixes,
            seed_model,
            min_registration_ratio=min_registration_ratio,
            gdal_bin=str(COLMAP_ENV / "bin"),
            env=gdal_env,
        )
        evidence["seed"] = seed_evidence
        triangulated.mkdir()
        triangulator = _gps_seed_triangulator_command(
            colmap,
            recovery_database,
            images_dir,
            seed_model,
            triangulated,
        )
        evidence["commands"].append({"stage": "triangulation", "command": triangulator})
        evidence["status"] = "triangulating"
        _write_json_atomic(evidence_path, evidence)
        yield from _stream(
            triangulator,
            "Triangulating GPS-guided SIFT structure",
            run_dir,
            progress_stage="solve_cameras",
            stop_event=stop_event,
        )
        seed_image_count = int(seed_evidence["seed_image_count"])
        evidence["preliminary_sparse_quality"] = _require_gps_seed_sparse_quality(
            triangulated,
            registered_images=seed_image_count,
            preliminary=True,
        )
        refined.mkdir(parents=True)
        refiner = _gps_seed_refiner_command(
            colmap,
            recovery_database,
            images_dir,
            triangulated,
            refined,
        )
        evidence["commands"].append({"stage": "prior_refinement", "command": refiner})
        evidence["status"] = "refining"
        _write_json_atomic(evidence_path, evidence)
        yield from _stream(
            refiner,
            "Refining GPS-guided camera poses",
            run_dir,
            progress_stage="solve_cameras",
            stop_event=stop_event,
        )
        evidence["final_sparse_quality"] = _require_gps_seed_sparse_quality(
            refined,
            registered_images=seed_image_count,
            preliminary=False,
        )
        candidates = _reconstruction_candidates(
            candidate_root,
            images_dir,
            source_image_names,
            source_control_names,
            min_registration_ratio=min_registration_ratio,
            min_aoi_extent_ratio=min_aoi_extent_ratio,
            require_utm=True,
            validated_gps_by_name=validated_gps_by_name,
        )
        if not candidates:
            raise RuntimeError("GPS-attitude recovery produced no auditable reconstruction")
        best = candidates[0]
        attempts.append({
            "name": "gps_attitude_recovery",
            "matching": "SIFT_GPS_NADIR_SEED",
            "database": str(recovery_database.relative_to(run_dir)),
            "registered_images": best.registered_images,
            "registration_ratio": best.registration_ratio,
            "aoi_extent_ratio": best.aoi_extent_ratio,
            "passes_registration_gate": best.passes_registration_gate,
            "passes_aoi_gate": best.passes_aoi_gate,
            "passes_reconstruction_gates": _candidate_passes_reconstruction_gates(best),
            "sparse_quality": evidence["final_sparse_quality"],
            "model": str(best.model.relative_to(run_dir)),
            "selected": False,
            "components": [_candidate_qa(candidate, run_dir) for candidate in candidates],
        })
        evidence.update({
            "status": "complete",
            "components": [_candidate_qa(candidate, run_dir) for candidate in candidates],
        })
    except MemorySafetyStop as exc:
        caught = exc
        evidence.update({"status": "memory_safety_stopped", "error": str(exc)})
    except (EngineCancelled, OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
        caught = exc
        evidence.update({"status": "failed", "error": str(exc)})

    isolation_error: DatabaseIsolationError | None = None
    if primary_before is not None:
        try:
            primary_after = _database_file_identity(primary_database)
            evidence["primary_database_after"] = primary_after
            evidence["primary_database_unchanged"] = primary_after == primary_before
            if primary_after != primary_before:
                isolation_error = DatabaseIsolationError(
                    "Primary SIFT database changed during GPS-attitude recovery"
                )
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            isolation_error = DatabaseIsolationError(
                f"Could not prove GPS-attitude database isolation: {exc}"
            )
    if isolation_error is not None:
        evidence["database_isolation_error"] = str(isolation_error)
        if not isinstance(caught, (EngineCancelled, MemorySafetyStop)):
            caught = isolation_error
            evidence.update({"status": "failed", "error": str(isolation_error)})
    _write_json_atomic(evidence_path, evidence)
    if caught is not None:
        raise caught
    return candidates, attempts, evidence


def _aliked_global_mapper_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    output_path: Path,
) -> list[str]:
    return _env_run(
        colmap,
        "global_mapper",
        "--database_path",
        str(database),
        "--image_path",
        str(images_dir),
        "--output_path",
        str(output_path),
        "--GlobalMapper.min_num_matches",
        "12",
        "--GlobalMapper.num_threads",
        "1",
        "--GlobalMapper.track_min_num_views_per_track",
        "2",
        "--GlobalMapper.ba_min_track_length",
        "2",
        "--GlobalMapper.tri_min_angle",
        "0.25",
    )


def _aliked_pose_prior_mapper_command(
    colmap: str,
    database: Path,
    images_dir: Path,
    output_path: Path,
) -> list[str]:
    command = _pose_prior_mapper_command(colmap, database, images_dir, output_path)
    command.extend((
        "--Mapper.num_threads",
        "1",
        "--Mapper.max_runtime_seconds",
        "1800",
        "--Mapper.init_min_tri_angle",
        "4",
        "--Mapper.tri_min_angle",
        "0.25",
        "--Mapper.filter_min_tri_angle",
        "0.5",
        "--Mapper.tri_ignore_two_view_tracks",
        "0",
    ))
    return command


def _run_aliked_recovery(
    colmap: str,
    primary_database: Path,
    images_dir: Path,
    run_dir: Path,
    qa_dir: Path,
    *,
    source_image_names: Sequence[str],
    source_control_names: set[str],
    expected_pose_prior_count: int,
    min_registration_ratio: float,
    min_aoi_extent_ratio: float,
    require_utm: bool,
    sequential_overlap: int | None,
    spatial_max_distance_m: float | None,
    spatial_max_num_neighbors: int | None,
    stop_event: threading.Event | None,
    camera_group_lists: Sequence[Path | None] = (None,),
    validated_gps_by_name: Mapping[str, tuple[float, float]] | None = None,
) -> Iterator[dict]:
    """Run learned recovery without ever sharing feature state with SIFT."""

    learned_database = run_dir / "db_aliked_recovery.db"
    learned_sparse_root = run_dir / "sparse_aliked_recovery"
    evidence_path = qa_dir / "aliked_recovery.json"
    if learned_database.exists() or learned_sparse_root.exists():
        raise FileExistsError("Refusing to reuse partial ALIKED recovery artifacts")

    evidence: dict[str, Any] = {
        "schema": "dronestrata.colmap-aliked-recovery/v1",
        "status": "preparing",
        "database": str(learned_database.relative_to(run_dir)),
        "sparse_root": str(learned_sparse_root.relative_to(run_dir)),
        "feature_contract": {
            "type": "ALIKED_N16ROT",
            "max_image_size": _ALIKED_MAX_IMAGE_SIZE,
            "max_features_per_image": _ALIKED_MAX_FEATURES,
            "threads": 1,
            "calibration_group_count": len(camera_group_lists),
        },
        "matching_contract": {
            "type": "ALIKED_BRUTEFORCE",
            "guided_matching": False,
            "brute_force_min_cossim": 0.55,
            "brute_force_max_ratio": 1.0,
            "cross_check": True,
            "spatial_max_distance_m": float(spatial_max_distance_m or 220.0),
            "spatial_max_num_neighbors": int(spatial_max_num_neighbors or 36),
            "sequential_overlap": int(sequential_overlap or 16),
        },
        "expected": {
            "image_count": len(source_image_names),
            "finite_pose_prior_count": int(expected_pose_prior_count),
        },
        "commands": [],
        "database_audits": [],
        "mapper_attempts": [],
    }
    primary_before: dict[str, Any] | None = None
    recovered_candidates: list[_ReconstructionCandidate] = []
    attempt_records: list[dict[str, Any]] = []
    caught: BaseException | None = None
    try:
        primary_before = _database_file_identity(primary_database)
        evidence["primary_database_before"] = primary_before
        model_paths, model_evidence = _verified_aliked_model_paths()
        evidence["models"] = model_evidence
        evidence["status"] = "extracting"
        for group_index, image_list_path in enumerate(camera_group_lists, 1):
            extractor = _aliked_feature_extractor_command(
                colmap,
                learned_database,
                images_dir,
                model_path=model_paths["extractor"],
                image_list_path=image_list_path,
            )
            evidence["commands"].append({
                "stage": "feature_extraction",
                "calibration_group": group_index,
                "image_list": str(image_list_path) if image_list_path is not None else None,
                "command": extractor,
            })
            _write_json_atomic(evidence_path, evidence)
            yield from _stream(
                extractor,
                (
                    f"COLMAP learned recovery features for calibration group {group_index}/{len(camera_group_lists)}"
                    if len(camera_group_lists) > 1 else "COLMAP learned recovery feature extraction (GPU)"
                ),
                run_dir,
                progress_stage="refine_alignment",
                stop_event=stop_event,
            )
        extraction_audit = _aliked_database_audit(
            learned_database,
            expected_image_names=source_image_names,
            expected_pose_prior_count=expected_pose_prior_count,
        )
        evidence["database_audits"].append({"stage": "feature_extraction", **extraction_audit})

        match_commands = (
            (
                "spatial_matching",
                _aliked_matcher_command(
                    colmap,
                    "spatial_matcher",
                    learned_database,
                    model_path=model_paths["matcher"],
                    spatial_max_distance_m=spatial_max_distance_m,
                    spatial_max_num_neighbors=spatial_max_num_neighbors,
                ),
            ),
            (
                "sequential_matching",
                _aliked_matcher_command(
                    colmap,
                    "sequential_matcher",
                    learned_database,
                    model_path=model_paths["matcher"],
                    sequential_overlap=sequential_overlap,
                ),
            ),
        )
        evidence["status"] = "matching"
        for stage, command in match_commands:
            evidence["commands"].append({"stage": stage, "command": command})
            _write_json_atomic(evidence_path, evidence)
            yield from _stream(
                command,
                f"COLMAP learned recovery {stage.replace('_', ' ')} (GPU)",
                run_dir,
                progress_stage="refine_alignment",
                stop_event=stop_event,
            )
        matching_audit = _aliked_database_audit(
            learned_database,
            expected_image_names=source_image_names,
            expected_pose_prior_count=expected_pose_prior_count,
        )
        evidence["database_audits"].append({"stage": "matching", **matching_audit})

        learned_sparse_root.mkdir()
        mapper_specs = (
            ("aliked_global_mapper", _aliked_global_mapper_command),
            ("aliked_pose_prior_mapper", _aliked_pose_prior_mapper_command),
        )
        evidence["status"] = "mapping"
        for name, command_builder in mapper_specs:
            output_path = learned_sparse_root / name.removeprefix("aliked_")
            output_path.mkdir()
            command = command_builder(colmap, learned_database, images_dir, output_path)
            evidence["commands"].append({"stage": name, "command": command})
            _write_json_atomic(evidence_path, evidence)
            mapper_evidence: dict[str, Any] = {
                "name": name,
                "output": str(output_path.relative_to(run_dir)),
                "status": "running",
            }
            try:
                yield from _stream(
                    command,
                    f"COLMAP {name.replace('_', ' ')}",
                    run_dir,
                    progress_stage="refine_alignment",
                    stop_event=stop_event,
                )
                candidates = _reconstruction_candidates(
                    output_path,
                    images_dir,
                    source_image_names,
                    source_control_names,
                    min_registration_ratio=min_registration_ratio,
                    min_aoi_extent_ratio=min_aoi_extent_ratio,
                    require_utm=require_utm,
                    validated_gps_by_name=validated_gps_by_name,
                )
                if not candidates:
                    raise RuntimeError(f"{name} produced no reconstruction component")
                recovered_candidates.extend(candidates)
                best = candidates[0]
                components = [_candidate_qa(candidate, run_dir) for candidate in candidates]
                mapper_evidence.update({
                    "status": "complete",
                    "components": components,
                })
                attempt_records.append({
                    "name": name,
                    "matching": "ALIKED_BRUTEFORCE",
                    "database": str(learned_database.relative_to(run_dir)),
                    "registered_images": best.registered_images,
                    "registration_ratio": best.registration_ratio,
                    "aoi_extent_ratio": best.aoi_extent_ratio,
                    "passes_registration_gate": best.passes_registration_gate,
                    "passes_aoi_gate": best.passes_aoi_gate,
                    "passes_reconstruction_gates": _candidate_passes_reconstruction_gates(best),
                    "model": str(best.model.relative_to(run_dir)),
                    "selected": False,
                    "components": components,
                })
            except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
                raise
            except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                mapper_evidence.update({"status": "failed", "error": str(exc)})
                attempt_records.append({
                    "name": name,
                    "matching": "ALIKED_BRUTEFORCE",
                    "database": str(learned_database.relative_to(run_dir)),
                    "selected": False,
                    "error": str(exc),
                })
            evidence["mapper_attempts"].append(mapper_evidence)
            _write_json_atomic(evidence_path, evidence)
        if not recovered_candidates:
            raise RuntimeError("Learned recovery produced no reconstruction component")
        evidence["status"] = "complete"
    except MemorySafetyStop as exc:
        caught = exc
        evidence.update({"status": "memory_safety_stopped", "error": str(exc)})
    except (EngineCancelled, OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
        caught = exc
        evidence.update({"status": "failed", "error": str(exc)})

    isolation_error: DatabaseIsolationError | None = None
    if primary_before is not None:
        try:
            primary_after = _database_file_identity(primary_database)
            unchanged = primary_after == primary_before
            evidence["primary_database_after"] = primary_after
            evidence["primary_database_unchanged"] = unchanged
            if not unchanged:
                isolation_error = DatabaseIsolationError(
                    "Primary SIFT database changed during isolated ALIKED recovery"
                )
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            isolation_error = DatabaseIsolationError(
                f"Could not prove primary SIFT database isolation: {exc}"
            )
    if isolation_error is not None:
        evidence["database_isolation_error"] = str(isolation_error)
        if not isinstance(caught, (EngineCancelled, MemorySafetyStop)):
            caught = isolation_error
            evidence.update({"status": "failed", "error": str(isolation_error)})
    _write_json_atomic(evidence_path, evidence)
    if caught is not None:
        raise caught
    return recovered_candidates, attempt_records, evidence


@dataclass(frozen=True)
class _GlobalFrameSelection:
    candidate: _ReconstructionCandidate
    centered_georeference: Any
    projected_fixes: Sequence[Any]
    model_controls: Path
    extraction_issues: tuple[dict[str, Any], ...]


def _global_selection_needs_aliked(
    selection: _GlobalFrameSelection | None,
) -> bool:
    if selection is None:
        return True
    candidate = selection.candidate
    if not (candidate.passes_registration_gate and candidate.passes_aoi_gate):
        return True
    geometry = _sparse_geometry_evidence(candidate.model, candidate.registered_images)
    return bool(geometry.get("recovery_recommended"))


def _learned_selection_improves(
    existing: _GlobalFrameSelection | None,
    learned: _GlobalFrameSelection | None,
) -> bool:
    if learned is None:
        return False
    if existing is None:
        return True
    current = existing.candidate
    candidate = learned.candidate
    current_geometry = _sparse_geometry_evidence(current.model, current.registered_images)
    learned_geometry = _sparse_geometry_evidence(candidate.model, candidate.registered_images)
    both_globally_publishable = all((
        current.passes_registration_gate,
        current.passes_aoi_gate,
        candidate.passes_registration_gate,
        candidate.passes_aoi_gate,
    ))
    if (
        both_globally_publishable
        and learned_geometry.get("status") != "passed"
    ):
        # Registration count must not hide weak or unverifiable multi-view
        # geometry in the recovery candidate.
        return False
    if candidate.score > current.score:
        return True
    if not both_globally_publishable:
        return False

    current_extent = current.aoi_extent_ratio
    learned_extent = candidate.aoi_extent_ratio
    coverage_is_comparable = (
        candidate.registration_ratio >= current.registration_ratio - 0.01
        and current_extent is not None
        and learned_extent is not None
        and learned_extent >= current_extent - 0.01
    )
    return bool(
        coverage_is_comparable
        and current_geometry.get("status") in {"weak", "unknown"}
        and learned_geometry.get("status") == "passed"
    )


def _refinement_frame_improves(
    current_validation: Mapping[str, Any],
    refined_validation: Mapping[str, Any],
) -> bool:
    """Pure frame-quality comparison for prior-refinement adoption.

    A refinement keeps the same registered images, so registration coverage
    cannot distinguish it from its input; the global-frame fit can. Adopt on
    a material improvement: vertical RMSE down by at least 20 percent, or
    inlier span up by at least 0.02 without a vertical regression.
    """

    try:
        current_vertical = float(current_validation["vertical_rmse_m"])
        refined_vertical = float(refined_validation["vertical_rmse_m"])
        current_span = float(current_validation["inlier_span_ratio"])
        refined_span = float(refined_validation["inlier_span_ratio"])
    except (KeyError, TypeError, ValueError):
        return False
    if not all(
        math.isfinite(value)
        for value in (current_vertical, refined_vertical, current_span, refined_span)
    ):
        return False
    if refined_vertical <= 0.8 * current_vertical:
        return True
    return refined_span >= current_span + 0.02 and refined_vertical <= 1.05 * current_vertical


def _refinement_improves(
    current: _GlobalFrameSelection | None,
    refined: _GlobalFrameSelection | None,
) -> bool:
    """Adoption rule for the prior-constrained refinement of a selection.

    Recovery adoption (`_learned_selection_improves`) rewards registration
    coverage, which a same-images refinement can never exceed. Guard against
    any coverage or multi-view-geometry regression, then decide on the
    global-frame fit itself.
    """

    if refined is None or current is None:
        return False
    current_candidate = current.candidate
    refined_candidate = refined.candidate
    if not (
        refined_candidate.passes_registration_gate
        and refined_candidate.passes_aoi_gate
    ):
        return False
    if (
        refined_candidate.registration_ratio
        < current_candidate.registration_ratio - 0.01
    ):
        return False
    current_extent = current_candidate.aoi_extent_ratio
    refined_extent = refined_candidate.aoi_extent_ratio
    if current_extent is not None and (
        refined_extent is None or refined_extent < current_extent - 0.01
    ):
        return False
    refined_geometry = _sparse_geometry_evidence(
        refined_candidate.model, refined_candidate.registered_images
    )
    if refined_geometry.get("status") != "passed":
        return False
    return _refinement_frame_improves(
        getattr(current.centered_georeference, "validation", {}) or {},
        getattr(refined.centered_georeference, "validation", {}) or {},
    )


def _validate_global_frame_candidates(
    candidates: Sequence[_ReconstructionCandidate],
    *,
    phase: str,
    colmap: str,
    images_dir: Path,
    run_dir: Path,
    source_geofixes: Sequence[Any],
    gdal_env: Mapping[str, str],
    stop_event: threading.Event | None,
) -> Iterator[dict]:
    """Apply the identical control, AOI-evidence, and robust Sim(3) gates."""

    from . import georeference

    rejections: list[dict[str, Any]] = []
    progress_stage = "refine_alignment" if phase == "aliked" else "solve_cameras"
    ranked_candidates = sorted(candidates, key=_candidate_selection_key, reverse=True)
    for candidate_index, candidate in enumerate(ranked_candidates):
        candidate_path = str(candidate.model.relative_to(run_dir))
        if candidate.registered_control_count < georeference.MIN_CONTROL_COUNT:
            rejections.append({
                "model": candidate_path,
                "phase": phase,
                "code": "insufficient_registered_georef_controls",
                "message": (
                    f"Only {candidate.registered_control_count} registered 3D GPS controls; "
                    f"{georeference.MIN_CONTROL_COUNT} are required."
                ),
            })
            continue
        if candidate.aoi_extent_ratio is None:
            rejections.append({
                "model": candidate_path,
                "phase": phase,
                "code": "missing_aoi_extent_evidence",
                "message": "The registered GPS footprint could not be measured.",
            })
            continue
        candidate_controls = (
            run_dir / "georeference_candidates" / phase / f"{candidate_index:03d}"
        )
        yield {
            "status": "Validating global-frame candidate",
            "stage": progress_stage,
            "running": True,
            "run_dir": str(run_dir),
            "log": (
                f"Testing robust camera/GPS alignment for component {candidate_path} "
                f"({candidate.registered_control_count} controls)."
            ),
        }
        try:
            yield from _export_model_text(
                colmap,
                candidate.model,
                candidate_controls,
                run_dir,
                stop_event=stop_event,
                progress_stage=progress_stage,
                stage="Exporting candidate camera controls",
            )
            solved, projected, candidate_issues = _solve_global_frame(
                candidate_controls,
                images_dir,
                set(candidate.registered_names),
                gdal_bin=str(COLMAP_ENV / "bin"),
                env=gdal_env,
                source_fixes=source_geofixes,
            )
        except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
            raise
        except georeference.GeoreferenceError as exc:
            rejections.append({
                "model": candidate_path,
                "phase": phase,
                "code": exc.code,
                "message": str(exc),
                "context": exc.context,
            })
            continue
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            rejections.append({
                "model": candidate_path,
                "phase": phase,
                "code": "candidate_model_unreadable",
                "message": f"Could not export or inspect this reconstruction component: {exc}",
            })
            continue
        return _GlobalFrameSelection(
            candidate=candidate,
            centered_georeference=solved,
            projected_fixes=projected,
            model_controls=candidate_controls,
            extraction_issues=tuple(candidate_issues),
        ), rejections
    return None, rejections


def _registered_georef_control_context(
    source_image_names: Sequence[str],
    registered_names: set[str],
    source_geofixes: Sequence[Any],
    *,
    selected_model: Path,
) -> dict[str, Any]:
    from . import georeference

    source_control_names = sorted({str(fix.name) for fix in source_geofixes})
    registered_control_names = sorted(set(source_control_names) & registered_names)
    source_image_count = len(source_image_names)
    source_control_count = len(source_control_names)
    return {
        "failure_stage": "visual_registration",
        "source_image_count": source_image_count,
        "registered_image_count": len(registered_names),
        "source_3d_gps_control_count": source_control_count,
        "source_3d_gps_coverage_ratio": source_control_count / max(1, source_image_count),
        "registered_3d_gps_control_count": len(registered_control_names),
        "minimum_registered_3d_gps_controls": georeference.MIN_CONTROL_COUNT,
        "selected_model": str(selected_model),
        "source_image_names": list(source_image_names),
        "registered_image_names": sorted(registered_names),
        "source_3d_gps_control_names": source_control_names,
        "registered_3d_gps_control_names": registered_control_names,
        "unregistered_3d_gps_control_names": sorted(set(source_control_names) - registered_names),
    }


def _require_registered_georef_controls(context: Mapping[str, Any]) -> None:
    from . import georeference

    registered = int(context.get("registered_3d_gps_control_count") or 0)
    minimum = int(context.get("minimum_registered_3d_gps_controls") or georeference.MIN_CONTROL_COUNT)
    if registered < minimum:
        source_controls = int(context.get("source_3d_gps_control_count") or 0)
        raise georeference.GeoreferenceError(
            "insufficient_registered_georef_controls",
            (
                f"GPS metadata is complete on {source_controls} source photos, but COLMAP could "
                f"visually register only {registered} of those photos. At least {minimum} visually "
                "registered GPS-tagged photos are required for a trustworthy UTM frame. "
                "This is an image-matching/registration failure, not missing source GPS."
            ),
            dict(context),
        )


def _checkpoint_failure(error: CheckpointValidationError) -> PipelineStageFailure:
    message = str(error)
    return PipelineStageFailure({
        "schema": "dronestrata.pipeline-failure/v1",
        "status": "action_required",
        "category": "checkpoint",
        "code": error.code,
        "stage": "prepare_dataset",
        "summary": "Saved surface could not be resumed",
        "message": message,
        "retryable": True,
        "overrideable": False,
        "evidence": {"validation_code": error.code},
        "actions": [{"code": "fresh_rebuild", "label": "Rebuild from photos"}],
    })


def _source_run_needs_saved_depth_recovery(source_run_dir: Path) -> bool:
    recovery = _read_json_mapping(source_run_dir / "QA" / "dense_surface_recovery.json") or {}
    binding = recovery.get("global_surface_binding")
    checkpoint = _read_json_mapping(_checkpoint_path(source_run_dir)) or {}
    if (
        isinstance(binding, Mapping)
        and binding.get("status") == "passed"
        and str(binding.get("new_checkpoint_id") or "")
        and str(binding.get("new_checkpoint_id")) == str(checkpoint.get("checkpoint_id") or "")
        and str(recovery.get("status") or "") in {
            "passed_complete_product_qa",
            "surface_recovered_product_candidate",
        }
    ):
        return False
    candidates = [source_run_dir / "ortho_debug" / "stage_result.json"]
    attempts_root = source_run_dir / "QA" / "dense_surface_attempts"
    if attempts_root.is_dir():
        candidates.extend(sorted(attempts_root.glob("*/ortho_debug/stage_result.json")))
    for path in candidates:
        stage_result = _read_json_mapping(path)
        if (
            stage_result
            and stage_result.get("schema") == "dronestrata.stage-result/v1"
            and stage_result.get("component") == "orthorectify"
            and stage_result.get("code") == "ortho.dsm_support"
        ):
            return True
    return False


def _verify_saved_depth_recovery_workspace(
    source_run_dir: Path,
    *,
    destination_run_dir: Path,
    dataset_digest: str,
    source_checkpoint_id: str,
    registered_images: int,
    stop_event: threading.Event,
) -> Iterator[dict[str, Any]]:
    """Content-bind a failed run's PatchMatch workspace before read-only reuse."""

    from .dense_support import audit_depth_products

    dense = source_run_dir / "dense"
    audit = audit_depth_products(
        dense / "stereo" / "depth_maps",
        registered_images=registered_images,
    )
    if not audit["fusion_only_recovery_eligible"]:
        return None
    depth_paths = sorted((dense / "stereo" / "depth_maps").glob("*.photometric.bin"))
    normal_paths = sorted((dense / "stereo" / "normal_maps").glob("*.photometric.bin"))
    depth_views = {path.name.removesuffix(".photometric.bin") for path in depth_paths}
    normal_views = {path.name.removesuffix(".photometric.bin") for path in normal_paths}
    if depth_views != normal_views or len(depth_views) < int(audit["required_photometric_view_count_for_recovery"]):
        return None
    required_files = [
        dense / "stereo" / "fusion.cfg",
        dense / "stereo" / "patch-match.cfg",
        *depth_paths,
        *normal_paths,
        *sorted(path for path in (dense / "sparse").rglob("*") if path.is_file()),
        *sorted(path for path in (dense / "images").rglob("*") if path.is_file()),
    ]
    if not required_files or any(not path.is_file() or path.is_symlink() for path in required_files):
        return None
    yield {
        "status": "Verifying saved depth evidence",
        "stage": "prepare_dataset",
        "running": True,
        "run_dir": str(destination_run_dir),
        "completed_units": 0,
        "total_units": len(required_files),
        "unit": "depth artifacts",
        "current_item": "PatchMatch workspace manifest",
        "subphase": "saved_depth_verify",
        "log": (
            "The prior surface failed spatial preflight, but its photometric depth maps may support "
            "a fusion-only repair. Hashing them before read-only reuse; no camera or depth stage will rerun."
        ),
    }
    artifacts: list[dict[str, Any]] = []
    for index, path in enumerate(required_files, 1):
        if stop_event.is_set():
            raise EngineCancelled(
                "COLMAP resume cancelled while verifying saved depth evidence.",
                progress_stage="prepare_dataset",
            )
        before = path.stat()
        digest = _checkpoint_file_digest(path, stop_event)
        after = path.stat()
        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
        ):
            raise CheckpointValidationError(
                "saved_depth_source_changed",
                f"Saved depth artifact changed during verification: {path.name}",
            )
        artifacts.append({
            "path": path.relative_to(source_run_dir).as_posix(),
            "size_bytes": before.st_size,
            "mtime_ns": before.st_mtime_ns,
            "ctime_ns": before.st_ctime_ns,
            "sha256": digest,
        })
        if index == len(required_files) or index % 8 == 0:
            yield {
                "status": "Verifying saved depth evidence",
                "stage": "prepare_dataset",
                "running": True,
                "run_dir": str(destination_run_dir),
                "completed_units": index,
                "total_units": len(required_files),
                "unit": "depth artifacts",
                "current_item": path.name,
                "subphase": "saved_depth_verify",
                "log": f"Verified {index}/{len(required_files)} immutable PatchMatch artifacts.",
            }
    manifest = {
        "schema": "dronestrata.saved-depth-recovery-source/v1",
        "status": "passed",
        "source_run": str(source_run_dir),
        "dataset_digest": dataset_digest,
        "source_checkpoint_id": source_checkpoint_id,
        "workspace": str(dense),
        "reuse_mode": "read_only_fusion_source",
        "registered_image_count": registered_images,
        "depth_product_audit": audit,
        "artifacts": artifacts,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _write_json_atomic(
        destination_run_dir / "QA" / "saved_depth_recovery_source.json",
        manifest,
    )
    return dense


def _run_post_dense_resume(
    source_run_dir: Path,
    *,
    photos: Path,
    run_dir: Path,
    images_dir: Path,
    source_manifest: Mapping[str, Any],
    source_manifest_path: Path,
    upstream_config: Mapping[str, Any],
    ortho_resolution_m: float,
    dsm_fill_distance_m: float | None,
    require_utm: bool,
    qa_overrides: Mapping[str, object] | None,
    stop_event: threading.Event,
) -> Iterator[dict[str, Any]]:
    """Verify and reuse one committed dense surface in a new, isolated run."""

    try:
        identity = post_dense_checkpoint_identity(source_run_dir)
        cache = _checkpoint_cache_summary(identity["document"])
    except CheckpointValidationError as exc:
        raise _checkpoint_failure(exc) from exc
    yield {
        "status": "Saved surface cache found",
        "stage": "prepare_dataset",
        "running": True,
        "run_dir": str(run_dir),
        "cache_hit": True,
        "cache": cache,
        "checkpoint_id": cache["checkpoint_id"],
        "checkpoint_bytes": cache["artifact_bytes"],
        "checkpoint_artifacts": cache["artifact_count"],
        "retained_stages": list(cache["retained_stages"]),
        "pending_stages": list(cache["pending_stages"]),
        "completed_units": 0,
        "total_units": cache["artifact_count"],
        "unit": "saved artifacts",
        "current_item": "Checkpoint manifest",
        "subphase": "checkpoint_cache_hit",
        "log": (
            f"Cache hit: checkpoint {cache['checkpoint_id']} contains {cache['artifact_count']} verified artifacts "
            f"({cache['artifact_bytes']} bytes). Alignment, georeferencing, and dense stereo reconstruction are "
            "retained. DroneStrata will verify and copy the checkpoint, save an independent resume point, then rerun "
            "dense-cloud crop/outlier filtering, DSM rasterization, orthomosaic generation, and product QA. Full "
            "reconstruction will not run."
        ),
    }
    try:
        validation = yield from _checkpoint_operation_updates(
            lambda report: validate_post_dense_checkpoint(
                source_run_dir,
                expected_dataset_digest=str(source_manifest["dataset_fingerprint"]),
                expected_upstream_config=upstream_config,
                verify_files=True,
                stop_event=stop_event,
                progress_callback=report,
            ),
            status="Verifying saved surface cache",
            operation_name="checkpoint_verify",
            stage="prepare_dataset",
            run_dir=run_dir,
            cache=cache,
        )
        if stop_event.is_set():
            raise EngineCancelled("COLMAP resume cancelled while verifying the saved dense surface.")
        cache = {
            **cache,
            "pending_stages": list(_POST_DENSE_CHECKPOINT_STAGES[1:] + _POST_DENSE_RASTER_STAGES),
        }
        yield from _checkpoint_operation_updates(
            lambda report: _materialize_post_dense_checkpoint(
                run_dir,
                validation,
                stop_event=stop_event,
                progress_callback=report,
            ),
            status="Restoring saved surface cache",
            operation_name="checkpoint_materialize",
            stage="prepare_dataset",
            run_dir=run_dir,
            cache=cache,
        )
    except CheckpointValidationError as exc:
        raise _checkpoint_failure(exc) from exc

    qa_dir = run_dir / "QA"
    georef_manifest = qa_dir / "georeference.json"
    try:
        georef_evidence = json.loads(georef_manifest.read_text(encoding="utf-8"))
        registration_qa = json.loads((qa_dir / "registration.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _checkpoint_failure(CheckpointValidationError(
            "checkpoint_evidence_invalid",
            "The restored global-frame evidence cannot be decoded. Rebuild from photos.",
        )) from exc
    if not require_utm or not georef_evidence.get("accepted"):
        raise _checkpoint_failure(CheckpointValidationError(
            "checkpoint_georeference_invalid",
            "Saved-surface resume requires the accepted UTM frame used by the original reconstruction.",
        ))

    saved_depth_workspace: Path | None = None
    if _source_run_needs_saved_depth_recovery(source_run_dir):
        try:
            saved_depth_workspace = yield from _verify_saved_depth_recovery_workspace(
                source_run_dir,
                destination_run_dir=run_dir,
                dataset_digest=str(source_manifest["dataset_fingerprint"]),
                source_checkpoint_id=str(cache["checkpoint_id"]),
                registered_images=_model_image_count(run_dir / "geo"),
                stop_event=stop_event,
            )
        except CheckpointValidationError as exc:
            raise _checkpoint_failure(exc) from exc
        if saved_depth_workspace is not None:
            yield {
                "status": "Saved depth recovery ready",
                "stage": "prepare_dataset",
                "running": True,
                "run_dir": str(run_dir),
                "cache_hit": True,
                "completed_units": 1,
                "total_units": 1,
                "unit": "recovery source",
                "current_item": "Verified photometric depth workspace",
                "subphase": "saved_depth_ready",
                "log": (
                    "The prior DSM can be retried normally. If it repeats the spatial-support failure, "
                    "DroneStrata will automatically reuse the verified depth maps for conservative fusion only."
                ),
            }

    # Commit an independent checkpoint for this new attempt before any downstream
    # candidate can be quarantined or published.
    cache = {
        **cache,
        "pending_stages": list(_POST_DENSE_CHECKPOINT_STAGES[2:] + _POST_DENSE_RASTER_STAGES),
    }
    recommitted_checkpoint: dict[str, Any] | None = None
    checkpoint_warning: str | None = None
    try:
        recommitted_checkpoint = yield from _checkpoint_operation_updates(
            lambda report: _create_post_dense_checkpoint(
                run_dir,
                dataset_digest=str(source_manifest["dataset_fingerprint"]),
                upstream_config=upstream_config,
                stop_event=stop_event,
                progress_callback=report,
            ),
            status="Saving resumed surface checkpoint",
            operation_name="checkpoint_recommit",
            stage="prepare_dataset",
            run_dir=run_dir,
            cache=cache,
        )
    except (CheckpointValidationError, OSError) as exc:
        checkpoint_warning = str(exc)
        _write_json_atomic(qa_dir / "checkpoint_warning.json", {
            "schema": "dronestrata.checkpoint-warning/v1",
            "status": "unavailable",
            "message": str(exc),
        })

    checkpoint_id = str(cache["checkpoint_id"])
    resume_cache = {
        **cache,
        "pending_stages": list(_POST_DENSE_RASTER_STAGES),
        "restored": True,
        "recommitted_checkpoint_id": (
            recommitted_checkpoint.get("checkpoint_id")
            if isinstance(recommitted_checkpoint, Mapping)
            else None
        ),
        "recommit_status": "ready" if recommitted_checkpoint is not None else "unavailable",
    }
    active_checkpoint_id = str(resume_cache["recommitted_checkpoint_id"] or checkpoint_id)
    terminal_checkpoint_status = "ready" if recommitted_checkpoint is not None else "restored_without_recommit"
    yield {
        "status": "Saved surface cache ready" if checkpoint_warning is None else "Saved surface restored",
        "stage": "prepare_dataset",
        "running": True,
        "run_dir": str(run_dir),
        "cache_hit": True,
        "cache": resume_cache,
        "checkpoint_id": checkpoint_id,
        "checkpoint_bytes": cache["artifact_bytes"],
        "checkpoint_artifacts": cache["artifact_count"],
        "checkpoint": {
            "checkpoint_id": active_checkpoint_id,
            "source_checkpoint_id": checkpoint_id,
            "operation": "checkpoint_recommit",
            "status": terminal_checkpoint_status,
            "artifact_count": cache["artifact_count"],
            "artifact_bytes": cache["artifact_bytes"],
        },
        "retained_stages": list(cache["retained_stages"]),
        "pending_stages": list(resume_cache["pending_stages"]),
        "completed_units": cache["artifact_count"],
        "total_units": cache["artifact_count"],
        "unit": "saved artifacts",
        "current_item": "Saved surface prepared",
        "subphase": "checkpoint_ready",
        "restart_support": restart_support(run_dir),
        "log": (
            f"Cache hit {checkpoint_id} verified and restored; alignment, georeferencing, and dense stereo "
            "reconstruction were not rerun. "
            + (
                f"A new checkpoint could not be saved ({checkpoint_warning}); dense-cloud filtering, DSM "
                "rasterization, orthomosaic generation, and product QA will continue without rebuilding."
                if checkpoint_warning is not None
                else "The restored surface was recommitted for another safe resume; dense-cloud filtering, DSM "
                "rasterization, orthomosaic generation, and product QA are next."
            )
        ),
    }

    staging = run_dir / ".staging"
    fused = run_dir / "dense" / "fused.ply"
    prepared_model_txt = run_dir / "model_txt"
    dense_crop_contract = json.loads((qa_dir / "dense_crop.json").read_text(encoding="utf-8"))
    extra_artifacts = {
        "SparseModel": staging / "SparseModel",
        "DenseCloud.laz": staging / "DenseCloud.laz",
        "DenseCloud.validation.json": staging / "DenseCloud.validation.json",
    }
    ortho_candidate = staging / "Orthomosaic.tif"
    dsm_candidate = staging / "dsm.tif"
    baseline = resolve_baseline(photos, dataset_digest=str(source_manifest["dataset_fingerprint"]))
    yield from _rasterize(
        fused,
        ortho_candidate,
        run_dir,
        ortho_resolution_m,
        baseline=baseline,
        stop_event=stop_event,
        source_manifest=source_manifest_path,
        georef_manifest=georef_manifest,
        dsm_out=dsm_candidate,
        qa_overrides=qa_overrides,
        prepared_model_txt=prepared_model_txt,
        prepared_crop_contract=dense_crop_contract,
        dsm_fill_distance_m=dsm_fill_distance_m,
        post_dense_resume=True,
        surface_recovery_workspace=saved_depth_workspace,
    )

    from . import georeference

    try:
        georef_evidence = _validate_global_raster_footprint(
            georef_manifest,
            run_dir / "ortho_debug" / "stats.json",
        )
    except georeference.GeoreferenceError as exc:
        _write_failed_georeference(georef_manifest, exc, [])
        registration_qa["georeference"] = json.loads(georef_manifest.read_text(encoding="utf-8"))
        _write_json_atomic(qa_dir / "registration.json", registration_qa)
        raise
    registration_qa["georeference"] = georef_evidence
    _write_json_atomic(qa_dir / "registration.json", registration_qa)
    sparse_evidence = extra_artifacts["SparseModel"]
    shutil.copy2(georef_manifest, sparse_evidence / "georeference.json")
    preflight_path = qa_dir / "georeference_preflight.json"
    if preflight_path.is_file():
        shutil.copy2(preflight_path, sparse_evidence / "georeference_preflight.json")

    from .product_contract import ProductValidationCancelled, fingerprint_dataset

    try:
        final_dataset = fingerprint_dataset(images_dir, recursive=False, stop_event=stop_event)
    except ProductValidationCancelled as exc:
        raise EngineCancelled(str(exc), progress_stage="inspect_outputs") from exc
    if final_dataset["digest"] != source_manifest["dataset_fingerprint"]:
        raise RuntimeError("Source photos changed while the saved surface was being resumed; no candidate was published.")
    if upstream_config.get("acquisition_manifest_sha256"):
        yield from _build_multiscale_run_evidence(run_dir, stop_event=stop_event)
    _stage_publication_debug_artifacts(run_dir, staging, extra_artifacts)
    yield {
        "status": "Validating product integrity",
        "stage": "inspect_outputs",
        "running": True,
        "run_dir": str(run_dir),
        "restart_support": restart_support(run_dir),
        "log": "Decoding and hashing every orthomosaic and DSM block before atomic publication.",
    }
    try:
        product, published_ortho, published_dsm = _validate_and_publish(
            ortho_candidate,
            dsm_candidate,
            run_dir,
            engine="colmap",
            dataset=source_manifest["dataset"],
            require_utm=require_utm,
            qa_overrides=qa_overrides,
            qa={"registration": registration_qa},
            baseline=baseline,
            stop_event=stop_event,
            extra_artifacts=extra_artifacts,
        )
    except ProductValidationCancelled as exc:
        raise EngineCancelled(str(exc), progress_stage="inspect_outputs") from exc
    accepted = product.get("state") == "accepted"
    failures = (product.get("qa") or {}).get("failures") or []
    yield {
        "status": "complete" if accepted else product.get("state", "rejected"),
        "stage": "inspect_outputs",
        "product_status": product.get("state"),
        "running": False,
        "ok": accepted,
        "run_dir": str(run_dir),
        "ortho_path": str(published_ortho) if accepted else None,
        "dsm_path": str(published_dsm) if accepted else None,
        "sparse_model_path": str(run_dir / "products" / "SparseModel") if accepted else None,
        "dense_cloud_path": str(run_dir / "products" / "DenseCloud.laz") if accepted else None,
        "product": product,
        "restart_support": restart_support(run_dir),
        "qa_failures": [failure for failure in failures if not failure.get("overridden")],
        "overrideable_failures": [failure for failure in failures if failure.get("overrideable")],
        "log": f"Validated resumed GPU map product: {published_ortho}" if accepted else "Resumed candidate did not satisfy the product contract.",
    }


def run_colmap(
    photos_dir: str | Path,
    output_root: str | Path,
    *,
    ortho_resolution_m: float = 0.1,
    dsm_fill_distance_m: float | None = None,
    dense_quality: str = "balanced",
    stop_event: threading.Event | None = None,
    qa_overrides: Mapping[str, object] | None = None,
    min_registration_ratio: float = 0.8,
    min_aoi_extent_ratio: float = 0.8,
    require_utm: bool = True,
    matching_strategy: str = "auto",
    tiepoint_profile: str = "standard",
    recovery_matching: str = "boosted",
    sequential_overlap: int | None = None,
    spatial_max_distance_m: float | None = None,
    spatial_max_num_neighbors: int | None = None,
    acquisition_manifest: Mapping[str, Any] | None = None,
    resume_run_dir: str | Path | None = None,
    accuracy_plan_id: str | None = None,
) -> Iterator[dict]:
    """Full GPU reconstruction to a georeferenced orthophoto. Yields progress updates."""
    upstream_config = post_dense_checkpoint_config(
        dense_quality=dense_quality,
        require_utm=require_utm,
        matching_strategy=matching_strategy,
        tiepoint_profile=tiepoint_profile,
        recovery_matching=recovery_matching,
        sequential_overlap=sequential_overlap,
        spatial_max_distance_m=spatial_max_distance_m,
        spatial_max_num_neighbors=spatial_max_num_neighbors,
        min_registration_ratio=min_registration_ratio,
        min_aoi_extent_ratio=min_aoi_extent_ratio,
        ortho_resolution_m=ortho_resolution_m,
        acquisition_manifest_sha256=(
            str((acquisition_manifest.get("integrity") or {}).get("sha256"))
            if isinstance(acquisition_manifest, Mapping)
            and isinstance(acquisition_manifest.get("integrity"), Mapping)
            else None
        ),
    )
    if resume_run_dir is not None and not restart_support(resume_run_dir).get("supported"):
        failure = _checkpoint_failure(CheckpointValidationError(
            "checkpoint_missing",
            "This run predates verified saved-surface checkpoints. Rebuild from the source photos.",
        )).failure
        yield {
            "status": "action_required",
            "stage": "prepare_dataset",
            "running": False,
            "ok": False,
            "restart_support": restart_support(resume_run_dir),
            "failure": failure,
            "log": str(failure["message"]),
        }
        return
    if resume_run_dir is not None:
        resume_preflight = colmap_resume_preflight()
        if not resume_preflight.get("ok"):
            yield {
                **resume_preflight,
                "status": "dependency_repair_required",
                "stage": "prepare_dataset",
                "running": False,
                "log": str(resume_preflight["error"]),
            }
            return
    elif not colmap_available():
        yield {"status": "failed", "stage": "prepare_dataset", "running": False, "ok": False,
               "log": "COLMAP GPU engine is not installed (.dronestrata_tools/env_colmap missing)."}
        return
    photos = Path(photos_dir).expanduser().resolve(strict=False)
    if not photos.is_dir():
        yield {"status": "failed", "stage": "prepare_dataset", "running": False, "ok": False, "log": f"Photo folder not found: {photos}"}
        return

    if resume_run_dir is None:
        recovery_preflight = colmap_recovery_preflight(recovery_matching)
        if not recovery_preflight.get("ok"):
            yield {
                **recovery_preflight,
                "status": "dependency_repair_required",
                "stage": "prepare_dataset",
                "running": False,
                "log": str(recovery_preflight["error"]),
            }
            return

    run_dir = Path(output_root).expanduser().resolve(strict=False)
    if run_dir.is_dir() and any(run_dir.iterdir()):
        yield {
            "status": "failed",
            "stage": "prepare_dataset",
            "running": False,
            "ok": False,
            "run_dir": str(run_dir),
            "restart_support": restart_support(run_dir),
            "log": "COLMAP output directory is not empty; retry must use a new run directory so stale evidence cannot be reused.",
        }
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    if accuracy_plan_id or (resume_run_dir and (Path(resume_run_dir) / ".accuracy/binding.json").is_file()):
        from .delivery_accuracy import prepare_run
        prepare_run(run_dir, accuracy_plan_id, photos, "colmap", "exif", parent=resume_run_dir)
    event = stop_event or threading.Event()
    run_key = str(run_dir)
    with _ACTIVE_LOCK:
        _ACTIVE_EVENTS[run_key] = event
    if event.is_set():
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(run_key, None)
        yield {"status": "stopped", "stage": "prepare_dataset", "running": False, "ok": False, "run_dir": str(run_dir),
               "restart_support": restart_support(run_dir), "log": "COLMAP build cancelled before launch."}
        return
    images_dir = run_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    source_images = sorted(item for item in photos.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTS)
    if len(source_images) < 2:
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(run_key, None)
        yield {"status": "failed", "stage": "prepare_dataset", "running": False, "ok": False, "run_dir": str(run_dir),
               "log": "COLMAP needs at least two readable source images."}
        return
    for item in source_images:
        if event.is_set():
            with _ACTIVE_LOCK:
                _ACTIVE_EVENTS.pop(run_key, None)
            yield {"status": "stopped", "stage": "prepare_dataset", "running": False, "ok": False, "run_dir": str(run_dir),
                   "restart_support": restart_support(run_dir), "log": "COLMAP build cancelled while staging photos."}
            return
        dst = images_dir / item.name
        if not dst.exists() or (dst.is_symlink() and not dst.resolve(strict=False).is_file()):
            dst.unlink(missing_ok=True)
            try:
                dst.symlink_to(item.resolve())
            except OSError:
                shutil.copy2(item, dst)
    if resume_run_dir is not None:
        yield {
            "status": "Verifying source photos",
            "stage": "prepare_dataset",
            "running": True,
            "run_dir": str(run_dir),
            "log": "Hashing source-photo contents in the cancelable build worker before trusting saved reconstruction data.",
        }
    try:
        source_manifest = _source_manifest(source_images, photos, stop_event=event)
    except EngineCancelled as exc:
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(run_key, None)
        yield {
            "status": "stopped",
            "stage": "prepare_dataset",
            "running": False,
            "ok": False,
            "run_dir": str(run_dir),
            "restart_support": restart_support(run_dir),
            "log": str(exc),
        }
        return
    except Exception as exc:  # noqa: BLE001
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(run_key, None)
        failure = _unexpected_pipeline_failure(exc, run_dir=run_dir)
        yield {
            "status": str(failure.get("status") or "failed"),
            "stage": str(failure.get("stage") or "prepare_dataset"),
            "running": False,
            "ok": False,
            "run_dir": str(run_dir),
            "restart_support": restart_support(run_dir),
            "failure": failure,
            "log": str(failure["summary"]),
        }
        return
    manifest_path = run_dir / "source_manifest.json"
    manifest_tmp = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex}.tmp")
    manifest_tmp.write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
    manifest_tmp.chmod(0o600)
    os.replace(manifest_tmp, manifest_path)

    db = run_dir / "db.db"
    sparse = run_dir / "sparse"
    sparse.mkdir(exist_ok=True)
    colmap = str(COLMAP_ENV / "bin" / "colmap")
    qa_dir = run_dir / "QA"
    qa_dir.mkdir(exist_ok=True)
    source_geofixes: Sequence[Any] | None = None
    validated_gps_by_name: dict[str, tuple[float, float]] | None = None
    preflight_issues: list[dict[str, Any]] = []
    georeference_preflight: dict[str, Any] | None = None
    camera_group_lists: list[Path | None] = [None]
    hierarchy_runtime: dict[str, Any] | None = None
    cuda_routing_token: contextvars.Token[dict[str, Any] | None] | None = None

    try:
        code_provenance = _capture_code_provenance(stop_event=event)
        _write_json_atomic(qa_dir / CODE_PROVENANCE_RELATIVE_PATH.name, code_provenance)
        if resume_run_dir is None:
            if str(matching_strategy or "auto").lower() == "hierarchy":
                if not isinstance(acquisition_manifest, Mapping):
                    raise ValueError("Hierarchy reconstruction requires an acquisition manifest")
                hierarchy_runtime = _prepare_acquisition_hierarchy(
                    acquisition_manifest,
                    source_images,
                    qa_dir,
                )
                yield {
                    "status": "Acquisition graph bound",
                    "stage": "prepare_dataset",
                    "running": True,
                    "run_dir": str(run_dir),
                    "acquisition_manifest_sha256": hierarchy_runtime["binding"]["manifest_sha256"],
                    "log": (
                        f"Bound {len(source_images)} captured observations to "
                        f"{hierarchy_runtime['pair_count']} planned match pairs and "
                        f"{hierarchy_runtime['scaffold_count']} scaffold images."
                    ),
                }
            elif acquisition_manifest is not None:
                raise ValueError(
                    "An acquisition manifest was supplied but hierarchy matching was not selected; "
                    "refusing to ignore its reconstruction contract."
                )
            cuda_routing = _resolve_cuda_routing()
            cuda_routing_token = _CUDA_ROUTING_CONTEXT.set(cuda_routing)
            _write_json_atomic(qa_dir / "cuda_routing.json", cuda_routing)
            selected_label = cuda_routing.get("selected_device_selector")
            if cuda_routing.get("operator_override"):
                route_description = (
                    f"operator CUDA visibility {cuda_routing.get('visible_devices')!r}"
                    if selected_label is not None
                    else "the operator's disabled CUDA visibility"
                )
            else:
                route_description = f"physical GPU {selected_label}"
            yield {
                "status": "GPU route selected",
                "stage": "prepare_dataset",
                "running": True,
                "run_dir": str(run_dir),
                "gpu_routing": cuda_routing,
                "log": (
                    f"Using {route_description}; all COLMAP CUDA stages address logical GPU 0. "
                    "The run-scoped environment is recorded in QA/cuda_routing.json."
                ),
            }
        if resume_run_dir is not None:
            source_run = Path(resume_run_dir).expanduser().resolve(strict=False)
            if source_run == run_dir:
                raise _checkpoint_failure(CheckpointValidationError(
                    "checkpoint_resume_in_place_forbidden",
                    "A saved surface must resume into a new run so the original evidence remains unchanged.",
                ))
            from .recovery_orchestrator import begin_recovery_attempt, finish_recovery_attempt

            source_identity = post_dense_checkpoint_identity(source_run)
            source_checkpoint = source_identity["document"]
            recovery_attempt = begin_recovery_attempt(
                run_dir,
                source_run_dir=source_run,
                dataset_digest=str(source_manifest["dataset_fingerprint"]),
                source_checkpoint_id=str(source_checkpoint["checkpoint_id"]),
                action="resume_post_dense_with_conditional_saved_depth_fusion",
                parameters={
                    "ortho_resolution_m": float(ortho_resolution_m),
                    "dsm_fill_distance_m": (
                        float(dsm_fill_distance_m) if dsm_fill_distance_m is not None else None
                    ),
                    "require_utm": bool(require_utm),
                    "qa_overrides": dict(qa_overrides or {}),
                },
                dependency_identities={
                    "checkpoint_content_sha256": source_identity["checkpoint_content_sha256"],
                    "upstream_config_sha256": source_checkpoint.get("upstream_config_sha256"),
                    "recovery_implementation_sha256": post_dense_recovery_implementation_digest(),
                },
                expected_improvement={
                    "goal": "Increase direct surface support using only verified saved depths, then rerun unchanged product gates.",
                    "minimum_condition": "A product is publishable only if the deterministic product contract accepts it.",
                },
            )
            terminal_update: dict[str, Any] = {}
            try:
                for update in _run_post_dense_resume(
                    source_run,
                    photos=photos,
                    run_dir=run_dir,
                    images_dir=images_dir,
                    source_manifest=source_manifest,
                    source_manifest_path=manifest_path,
                    upstream_config=upstream_config,
                    ortho_resolution_m=ortho_resolution_m,
                    dsm_fill_distance_m=dsm_fill_distance_m,
                    require_utm=require_utm,
                    qa_overrides=qa_overrides,
                    stop_event=event,
                ):
                    if not update.get("running", True):
                        terminal_update = dict(update)
                    yield update
            except EngineCancelled as exc:
                finish_recovery_attempt(
                    recovery_attempt,
                    status="cancelled",
                    outcome={"stage": exc.progress_stage},
                    error=str(exc),
                )
                raise
            except Exception as exc:
                finish_recovery_attempt(
                    recovery_attempt,
                    status="failed",
                    outcome={"exception_type": type(exc).__name__},
                    error=str(exc),
                )
                raise
            else:
                finish_recovery_attempt(
                    recovery_attempt,
                    status="succeeded" if terminal_update.get("ok") is True else "rejected",
                    outcome={
                        "stage": terminal_update.get("stage"),
                        "product_status": terminal_update.get("product_status"),
                        "failure_code": (
                            (terminal_update.get("failure") or {}).get("code")
                            if isinstance(terminal_update.get("failure"), Mapping) else None
                        ),
                        "orthomosaic_published": bool(terminal_update.get("ortho_path")),
                    },
                )
            return
        if require_utm:
            from . import georeference

            preflight_path = qa_dir / "georeference_preflight.json"
            try:
                source_geofixes, _preflight_crs, preflight_issues = _global_georeference_preflight(
                    source_images,
                    preflight_path,
                )
                validated_gps_by_name = {
                    str(fix.name): (float(fix.latitude), float(fix.longitude))
                    for fix in source_geofixes
                }
                georeference_preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
            except georeference.GeoreferenceError as exc:
                try:
                    georeference_preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    georeference_preflight = {"ok": False, "status": "failed", "failure": exc.to_json()}
                preflight_issues = list(georeference_preflight.get("extraction_issues") or [])
                failed_manifest = qa_dir / "georeference.json"
                _write_failed_georeference(failed_manifest, exc, preflight_issues)
                failed_georeference = json.loads(failed_manifest.read_text(encoding="utf-8"))
                _write_json_atomic(
                    qa_dir / "registration.json",
                    {
                        "schema_version": 1,
                        "dataset_fingerprint": source_manifest["dataset_fingerprint"],
                        "source_images": len(source_images),
                        "georeference_preflight": georeference_preflight,
                        "georeference": failed_georeference,
                        "validation_failures": [{
                            "code": exc.code,
                            "message": str(exc),
                            "overrideable": False,
                            "context": exc.context,
                        }],
                    },
                )
                raise
            yield {
                "status": "GPS preflight passed",
                "stage": "prepare_dataset",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    f"Validated {len(source_geofixes)} complete 3D camera fixes in "
                    f"EPSG:{_preflight_crs.epsg} before starting reconstruction."
                ),
            }

        camera_groups = _camera_calibration_groups(images_dir, [item.name for item in source_images])
        camera_group_lists = _write_camera_group_lists(qa_dir, camera_groups)
        _write_json_atomic(qa_dir / "camera_calibration_groups.json", {
            "schema": "dronestrata.camera-calibration-groups/v1",
            "status": "grouped",
            "grouping_basis": ["EXIF camera make/model", "pixel dimensions", "EXIF focal length"],
            "calibration_semantics": (
                f"one shared {_EXTRACTION_CAMERA_MODEL} intrinsic model per group"
            ),
            "group_count": len(camera_groups),
            "groups": camera_groups,
        })
        if len(camera_groups) > 1:
            yield {
                "status": "Camera groups prepared",
                "stage": "prepare_dataset",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    f"Detected {len(camera_groups)} camera/dimension/focal groups. "
                    "Each group receives an independent shared calibration."
                ),
            }

        # 1. GPU feature extraction. A normal single-camera flight retains the
        # established command exactly; mixed inputs use one list-scoped pass per
        # calibration group into the same feature database.
        for group_index, image_list_path in enumerate(camera_group_lists, 1):
            yield from _stream(_feature_extractor_command(
                colmap,
                db,
                images_dir,
                tiepoint_profile=tiepoint_profile,
                image_list_path=image_list_path,
            ),
                (
                    f"COLMAP feature extraction for calibration group {group_index}/{len(camera_group_lists)}"
                    if len(camera_group_lists) > 1 else "COLMAP feature extraction (GPU)"
                ), run_dir,
                progress_stage="match_photos", stop_event=event)

        # Feature extraction imports EXIF/XMP position priors into the COLMAP
        # database.  Resolve their availability before the hierarchy scaffold
        # so both the coarse seed and final all-level adjustment can use the
        # same accuracy-derived weighting policy.
        pose_prior_count = _database_pose_prior_count(db)
        enough_pose_priors = _enough_pose_priors(pose_prior_count)

        # 2. GPS-aware matching for geotagged aerial blocks. A sequential pass is
        # added to keep along-track connectivity; operators can explicitly select
        # exhaustive matching for unusual/non-geotagged datasets.
        gps_count = _matching_gps_count(
            source_images,
            validated_gps_by_name=validated_gps_by_name,
        )
        strategy = matching_strategy.lower()
        if strategy == "auto":
            strategy = "spatial" if gps_count / len(source_images) >= 0.65 else "sequential"
        if strategy not in {"spatial", "sequential", "exhaustive", "hierarchy"}:
            raise ValueError(f"Unknown COLMAP matching strategy: {matching_strategy}")
        if strategy == "hierarchy":
            if hierarchy_runtime is None:
                raise RuntimeError("Validated acquisition hierarchy was not prepared")
            yield from _stream(
                _hierarchy_matches_command(
                    colmap,
                    db,
                    hierarchy_runtime["pairs_path"],
                    tiepoint_profile=tiepoint_profile,
                ),
                "COLMAP bounded acquisition-graph matching (GPU)",
                run_dir,
                progress_stage="match_photos",
                stop_event=event,
            )
        else:
            matcher = f"{strategy}_matcher"
            yield from _stream(_matcher_command(
                colmap,
                matcher,
                db,
                tiepoint_profile=tiepoint_profile,
                sequential_overlap=sequential_overlap if strategy == "sequential" else None,
                spatial_max_distance_m=spatial_max_distance_m if strategy == "spatial" else None,
                spatial_max_num_neighbors=spatial_max_num_neighbors if strategy == "spatial" else None,
                relaxed_forest_matching=strategy != "exhaustive",
            ),
                f"COLMAP {strategy} matching (GPU)", run_dir,
                progress_stage="match_photos", stop_event=event)
            if strategy == "spatial":
                yield from _stream(_matcher_command(
                    colmap,
                    "sequential_matcher",
                    db,
                    tiepoint_profile=tiepoint_profile,
                    sequential_overlap=sequential_overlap,
                ),
                    "COLMAP along-track matching (GPU)", run_dir,
                    progress_stage="match_photos", stop_event=event)

        # 3. Incremental SfM with thresholds relaxed for low-texture aerial data.
        hierarchy_stage_counts: dict[str, int] | None = None
        if strategy == "hierarchy":
            hierarchy_root = run_dir / "hierarchy"
            scaffold_root = hierarchy_root / "scaffold"
            registered_model = hierarchy_root / "registered"
            triangulated_model = hierarchy_root / "triangulated"
            final_model = sparse / "0"
            for directory in (scaffold_root, registered_model, triangulated_model, final_model):
                directory.mkdir(parents=True, exist_ok=False)
            hierarchy_prior_policy = _prior_position_policy(source_geofixes)
            yield from _stream(
                _hierarchy_scaffold_mapper_command(
                    colmap,
                    db,
                    images_dir,
                    scaffold_root,
                    hierarchy_runtime["scaffold_path"],
                    prior_position_std_xy_m=(
                        float(hierarchy_prior_policy["prior_position_std_xy_m"])
                        if enough_pose_priors else None
                    ),
                    prior_position_std_z_m=(
                        float(hierarchy_prior_policy["prior_position_std_z_m"])
                        if enough_pose_priors else None
                    ),
                    robust_prior_loss=bool(hierarchy_prior_policy["robust_prior_loss"]),
                    refine_principal_point=bool(hierarchy_prior_policy["refine_principal_point"]),
                    fix_focal_length=bool(hierarchy_prior_policy["fix_focal_length"]),
                ),
                "COLMAP overview scaffold mapper",
                run_dir,
                progress_stage="solve_cameras",
                stop_event=event,
            )
            scaffold_model = _hierarchy_scaffold_model(scaffold_root)
            scaffold_registered = _model_image_count(scaffold_model)
            yield from _stream(
                _hierarchy_image_registrator_command(
                    colmap,
                    db,
                    scaffold_model,
                    registered_model,
                ),
                "COLMAP parent-child image registration",
                run_dir,
                progress_stage="solve_cameras",
                stop_event=event,
            )
            child_registered = _model_image_count(registered_model)
            yield from _stream(
                _hierarchy_triangulator_command(
                    colmap,
                    db,
                    images_dir,
                    registered_model,
                    triangulated_model,
                ),
                "COLMAP all-level measured-ray triangulation",
                run_dir,
                progress_stage="solve_cameras",
                stop_event=event,
            )
            if enough_pose_priors:
                authoritative_command = _hierarchy_pose_prior_bundle_command(
                    colmap,
                    db,
                    images_dir,
                    triangulated_model,
                    final_model,
                    prior_position_std_xy_m=float(hierarchy_prior_policy["prior_position_std_xy_m"]),
                    prior_position_std_z_m=float(hierarchy_prior_policy["prior_position_std_z_m"]),
                    robust_prior_loss=bool(hierarchy_prior_policy["robust_prior_loss"]),
                    refine_principal_point=bool(hierarchy_prior_policy["refine_principal_point"]),
                    fix_focal_length=bool(hierarchy_prior_policy["fix_focal_length"]),
                )
                authoritative_method = "pose_prior_mapper_all_levels"
                authoritative_runtime_cap: int | None = _HIERARCHY_BUNDLE_MAX_RUNTIME_SECONDS
            else:
                authoritative_command = _hierarchy_bundle_adjuster_command(
                    colmap,
                    triangulated_model,
                    final_model,
                )
                authoritative_method = "visual_bundle_adjuster_all_levels"
                authoritative_runtime_cap = None
            authoritative_started = time.monotonic()
            yield from _stream(
                authoritative_command,
                "COLMAP authoritative uncertainty-aware all-level bundle adjustment",
                run_dir,
                progress_stage="solve_cameras",
                stop_event=event,
            )
            authoritative_runtime = _hierarchy_bundle_runtime_record(
                elapsed_seconds=time.monotonic() - authoritative_started,
                cap_seconds=authoritative_runtime_cap,
            )
            hierarchy_stage_counts = {
                "source_images": len(source_images),
                "scaffold_registered_images": scaffold_registered,
                "after_child_registration_images": child_registered,
                "after_authoritative_bundle_images": _model_image_count(final_model),
            }
            _write_json_atomic(qa_dir / "acquisition_orchestration.json", {
                "schema": ACQUISITION_ORCHESTRATION_SCHEMA,
                "status": ACQUISITION_ORCHESTRATION_COMPLETE,
                "authoritative": True,
                "manifest_sha256": hierarchy_runtime["binding"]["manifest_sha256"],
                "binding_sha256": hierarchy_runtime["binding"]["integrity"]["sha256"],
                "matching": {
                    "method": "bounded_manifest_pairs",
                    "pair_count": hierarchy_runtime["pair_count"],
                    "synthetic_pair_proposals_count_as_observations": False,
                },
                "scaffold_pose_priors": {
                    "enabled": enough_pose_priors,
                    "finite_prior_count": pose_prior_count,
                    "policy": hierarchy_prior_policy,
                },
                "stages": hierarchy_stage_counts,
                "authoritative_model": str(final_model.relative_to(run_dir)),
                "authority": "one final adjustment over all registered measured levels",
                "authoritative_adjustment_method": authoritative_method,
                "authoritative_adjustment_runtime": authoritative_runtime,
                "uncertainty_weighting": (
                    hierarchy_prior_policy if enough_pose_priors else {
                        "status": "unavailable",
                        "reason": "fewer than the minimum finite imported GPS priors",
                    }
                ),
                "coarse_geometry_policy": "registration prior or qualified fallback; never silent fine-geometry replacement",
            })
            if authoritative_runtime["possible_truncation"]:
                yield {
                    "status": "Authoritative bundle reached its runtime cap",
                    "stage": "solve_cameras",
                    "running": True,
                    "run_dir": str(run_dir),
                    "authoritative_adjustment_runtime": authoritative_runtime,
                    "log": (
                        f"The all-level bundle ran {authoritative_runtime['elapsed_seconds']:.0f} s against a "
                        f"{authoritative_runtime['cap_seconds']} s cap and may have stopped before convergence; "
                        "the orchestration record carries this fact for QA."
                    ),
                }
        else:
            yield from _stream(_env_run(colmap, "mapper",
                "--database_path", str(db), "--image_path", str(images_dir), "--output_path", str(sparse),
                "--Mapper.init_min_num_inliers", "15", "--Mapper.abs_pose_min_num_inliers", "10",
                "--Mapper.min_num_matches", "10"),
                "COLMAP SfM mapper", run_dir,
                progress_stage="solve_cameras", stop_event=event)

        source_image_names = [path.name for path in source_images]
        source_control_names = {
            str(fix.name) for fix in (source_geofixes or ())
        }
        initial_candidates = _reconstruction_candidates(
            sparse,
            images_dir,
            source_image_names,
            source_control_names,
            min_registration_ratio=min_registration_ratio,
            min_aoi_extent_ratio=min_aoi_extent_ratio,
            require_utm=require_utm,
            validated_gps_by_name=validated_gps_by_name,
        )
        if not initial_candidates:
            raise RuntimeError("COLMAP produced no reconstruction.")
        initial_candidate = initial_candidates[0]
        all_candidates = list(initial_candidates)
        model = initial_candidate.model
        registered_names = set(initial_candidate.registered_names)
        registered = initial_candidate.registered_images
        registration_ratio = initial_candidate.registration_ratio
        extent_ratio = initial_candidate.aoi_extent_ratio
        initial_registration_passed = initial_candidate.passes_registration_gate
        initial_aoi_passed = initial_candidate.passes_aoi_gate
        reconstruction_attempts: list[dict[str, Any]] = [{
            "name": "hierarchy_authoritative_bundle" if strategy == "hierarchy" else "initial",
            "matching": strategy,
            "tiepoint_profile": tiepoint_profile,
            "recovery_matching": recovery_matching,
            "sequential_overlap": sequential_overlap,
            "spatial_max_distance_m": spatial_max_distance_m,
            "spatial_max_num_neighbors": spatial_max_num_neighbors,
            "registered_images": registered,
            "registration_ratio": registration_ratio,
            "aoi_extent_ratio": extent_ratio,
            "passes_registration_gate": initial_registration_passed,
            "passes_aoi_gate": initial_aoi_passed,
            "passes_reconstruction_gates": _candidate_passes_reconstruction_gates(
                initial_candidate
            ),
            "model": str(model.relative_to(run_dir)),
            "selected": True,
            "components": [_candidate_qa(candidate, run_dir) for candidate in initial_candidates],
            **({"hierarchy_stages": hierarchy_stage_counts} if hierarchy_stage_counts is not None else {}),
        }]
        aliked_evidence: dict[str, Any] | None = None
        aliked_evidence_path = qa_dir / "aliked_recovery.json"
        selected_score = _candidate_selection_key(initial_candidate)
        needs_recovery = _reconstruction_needs_recovery(
            registration_ratio,
            extent_ratio,
            min_registration_ratio=min_registration_ratio,
            min_aoi_extent_ratio=min_aoi_extent_ratio,
            require_aoi_evidence=require_utm,
        )
        recovery_matcher = _ordinary_recovery_matcher(
            recovery_matching,
            source_image_count=len(source_images),
            initial_strategy=strategy,
        )
        if needs_recovery and recovery_matcher is not None:
            retry_sparse = run_dir / "sparse_recovery"
            retry_sparse.mkdir(exist_ok=True)
            yield {
                "status": "Registration recovery",
                "stage": "solve_cameras",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    f"Initial model registered {registered}/{len(source_images)} photos; "
                    f"trying one bounded {recovery_matcher} recovery pass."
                ),
            }
            try:
                if recovery_matcher == "exhaustive":
                    yield from _stream(
                        _matcher_command(
                            colmap,
                            "exhaustive_matcher",
                            db,
                            tiepoint_profile=tiepoint_profile,
                            exhaustive_block_size=20,
                            relaxed_forest_matching=False,
                        ),
                        "COLMAP recovery matching (exhaustive)",
                        run_dir,
                        progress_stage="solve_cameras",
                        stop_event=event,
                    )
                else:
                    yield from _stream(
                        _matcher_command(
                            colmap,
                            "sequential_matcher",
                            db,
                            tiepoint_profile=tiepoint_profile,
                            sequential_overlap=30,
                        ),
                        "COLMAP recovery matching (wide sequential)",
                        run_dir,
                        progress_stage="solve_cameras",
                        stop_event=event,
                    )
                yield from _stream(
                    _env_run(
                        colmap, "mapper", "--database_path", str(db), "--image_path", str(images_dir),
                        "--output_path", str(retry_sparse), "--Mapper.init_min_num_inliers", "15",
                        "--Mapper.abs_pose_min_num_inliers", "10", "--Mapper.min_num_matches", "10",
                    ),
                    "COLMAP recovery mapper",
                    run_dir,
                    progress_stage="solve_cameras",
                    stop_event=event,
                )
                retry_candidates = _reconstruction_candidates(
                    retry_sparse,
                    images_dir,
                    source_image_names,
                    source_control_names,
                    min_registration_ratio=min_registration_ratio,
                    min_aoi_extent_ratio=min_aoi_extent_ratio,
                    require_utm=require_utm,
                    validated_gps_by_name=validated_gps_by_name,
                )
                if not retry_candidates:
                    raise RuntimeError("Recovery mapper produced no model")
                all_candidates.extend(retry_candidates)
                retry_candidate = retry_candidates[0]
                retry_model = retry_candidate.model
                retry_names = set(retry_candidate.registered_names)
                retry_registered = retry_candidate.registered_images
                retry_extent = retry_candidate.aoi_extent_ratio
                retry_registration_ratio = retry_candidate.registration_ratio
                retry_registration_passed = retry_candidate.passes_registration_gate
                retry_aoi_passed = retry_candidate.passes_aoi_gate
                retry_record = {
                    "name": "recovery",
                    "matching": recovery_matcher,
                    "registered_images": retry_registered,
                    "registration_ratio": retry_registration_ratio,
                    "aoi_extent_ratio": retry_extent,
                    "passes_registration_gate": retry_registration_passed,
                    "passes_aoi_gate": retry_aoi_passed,
                    "passes_reconstruction_gates": _candidate_passes_reconstruction_gates(
                        retry_candidate
                    ),
                    "model": str(retry_model.relative_to(run_dir)),
                    "selected": False,
                    "components": [_candidate_qa(candidate, run_dir) for candidate in retry_candidates],
                }
                retry_score = _candidate_selection_key(retry_candidate)
                if retry_score > selected_score:
                    for attempt in reconstruction_attempts:
                        attempt["selected"] = False
                    retry_record["selected"] = True
                    model = retry_model
                    registered_names = retry_names
                    registered = retry_registered
                    registration_ratio = retry_registration_ratio
                    extent_ratio = retry_extent
                    selected_score = retry_score
                reconstruction_attempts.append(retry_record)
            except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
                raise
            except RuntimeError as exc:
                reconstruction_attempts.append({
                    "name": "recovery",
                    "matching": recovery_matcher,
                    "selected": False,
                    "error": str(exc),
                })
                yield {"status": "Registration recovery incomplete", "stage": "solve_cameras", "running": True, "run_dir": str(run_dir),
                       "log": f"Recovery pass did not improve the model: {exc}"}

        from . import georeference as georeference_module

        all_candidates.sort(key=_candidate_selection_key, reverse=True)
        georef_component_rejections: list[dict[str, Any]] = []
        georef_selection_error: BaseException | None = None
        pre_solved_centered_georef = None
        pre_solved_projected_fixes: Sequence[Any] | None = None
        pre_solved_model_controls: Path | None = None
        pre_solved_extraction_issues: list[dict[str, Any]] = []
        georef_gdal_env: dict[str, str] | None = None
        existing_global_selection: _GlobalFrameSelection | None = None
        if require_utm:
            assert source_geofixes is not None
            georef_gdal_env = _base_env()
            georef_gdal_env["LD_LIBRARY_PATH"] = (
                str(COLMAP_ENV / "lib")
                + os.pathsep
                + georef_gdal_env.get("LD_LIBRARY_PATH", "")
            )
            existing_global_selection, existing_rejections = yield from _validate_global_frame_candidates(
                all_candidates,
                phase="sift",
                colmap=colmap,
                images_dir=images_dir,
                run_dir=run_dir,
                source_geofixes=source_geofixes,
                gdal_env=georef_gdal_env,
                stop_event=event,
            )
            georef_component_rejections.extend(existing_rejections)
            if existing_global_selection is not None:
                selected = existing_global_selection.candidate
                model = selected.model
                registered_names = set(selected.registered_names)
                registered = selected.registered_images
                registration_ratio = selected.registration_ratio
                extent_ratio = selected.aoi_extent_ratio
                selected_score = _candidate_selection_key(selected)
                pre_solved_centered_georef = existing_global_selection.centered_georeference
                pre_solved_projected_fixes = existing_global_selection.projected_fixes
                pre_solved_model_controls = existing_global_selection.model_controls
                pre_solved_extraction_issues = list(existing_global_selection.extraction_issues)

        # Keep the best visual SIFT component as the seed for the conventional
        # continuation path. GPS-attitude candidates are evaluated separately
        # and must not become a circular fallback if their global fit is later
        # rejected.
        sift_pose_seed_candidate = all_candidates[0]
        needs_gps_attitude_recovery = (
            require_utm
            and _global_selection_needs_aliked(existing_global_selection)
            and _recovery_enabled(recovery_matching)
            and enough_pose_priors
        )
        if needs_gps_attitude_recovery:
            assert source_geofixes is not None
            assert validated_gps_by_name is not None
            assert georef_gdal_env is not None
            yield {
                "status": "GPS and camera-attitude recovery",
                "stage": "solve_cameras",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    "Visual registration did not establish a trustworthy global frame. "
                    "Checking validated GPS and nadir camera attitude for a full-flight SIFT seed."
                ),
            }
            try:
                gps_candidates, gps_attempts, gps_evidence = yield from _run_gps_attitude_recovery(
                    colmap,
                    db,
                    images_dir,
                    run_dir,
                    qa_dir,
                    source_image_names=source_image_names,
                    source_control_names=source_control_names,
                    source_geofixes=source_geofixes,
                    expected_pose_prior_count=pose_prior_count,
                    min_registration_ratio=min_registration_ratio,
                    min_aoi_extent_ratio=min_aoi_extent_ratio,
                    validated_gps_by_name=validated_gps_by_name,
                    gdal_env=georef_gdal_env,
                    stop_event=event,
                )
                all_candidates.extend(gps_candidates)
                reconstruction_attempts.extend(gps_attempts)
                gps_selection, gps_rejections = yield from _validate_global_frame_candidates(
                    gps_candidates,
                    phase="gps_attitude",
                    colmap=colmap,
                    images_dir=images_dir,
                    run_dir=run_dir,
                    source_geofixes=source_geofixes,
                    gdal_env=georef_gdal_env,
                    stop_event=event,
                )
                georef_component_rejections.extend(gps_rejections)
                selected_gps_attitude = _learned_selection_improves(
                    existing_global_selection,
                    gps_selection,
                )
                if selected_gps_attitude:
                    assert gps_selection is not None
                    existing_global_selection = gps_selection
                    selected = gps_selection.candidate
                    model = selected.model
                    registered_names = set(selected.registered_names)
                    registered = selected.registered_images
                    registration_ratio = selected.registration_ratio
                    extent_ratio = selected.aoi_extent_ratio
                    selected_score = _candidate_selection_key(selected)
                    pre_solved_centered_georef = gps_selection.centered_georeference
                    pre_solved_projected_fixes = gps_selection.projected_fixes
                    pre_solved_model_controls = gps_selection.model_controls
                    pre_solved_extraction_issues = list(gps_selection.extraction_issues)
                    for attempt in gps_attempts:
                        attempt["selected"] = True
                gps_evidence["global_frame_selected"] = bool(selected_gps_attitude)
                gps_evidence["global_frame_rejections"] = gps_rejections
                _write_json_atomic(qa_dir / "gps_attitude_recovery.json", gps_evidence)
            except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
                raise
            except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                reconstruction_attempts.append({
                    "name": "gps_attitude_recovery",
                    "matching": "SIFT_GPS_NADIR_SEED",
                    "selected": False,
                    "error": str(exc),
                })
                yield {
                    "status": "GPS-attitude recovery unavailable",
                    "stage": "solve_cameras",
                    "running": True,
                    "run_dir": str(run_dir),
                    "log": (
                        "The guarded GPS-attitude seed was not eligible or did not clear sparse quality: "
                        f"{exc}"
                    ),
                }

        needs_pose_prior_recovery = (
            _global_selection_needs_aliked(existing_global_selection)
            if require_utm
            else _reconstruction_needs_recovery(
                registration_ratio,
                extent_ratio,
                min_registration_ratio=min_registration_ratio,
                min_aoi_extent_ratio=min_aoi_extent_ratio,
                require_aoi_evidence=False,
            )
        )
        if needs_pose_prior_recovery and _recovery_enabled(recovery_matching) and enough_pose_priors:
            pose_prior_db = run_dir / "db_pose_prior_recovery.db"
            pose_prior_sparse = run_dir / "sparse_pose_prior_recovery"
            pose_prior_evidence_path = qa_dir / "pose_prior_recovery.json"
            pose_prior_sparse.mkdir(exist_ok=True)
            pose_prior_input = (
                sift_pose_seed_candidate.model
                if sift_pose_seed_candidate.registered_control_count >= 3
                else None
            )
            pose_prior_output = pose_prior_sparse
            if pose_prior_input is not None:
                pose_prior_output = pose_prior_sparse / "0"
                pose_prior_output.mkdir()
            yield {
                "status": "GPS-guided registration recovery",
                "stage": "solve_cameras",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    f"Registration still misses its coverage gates; trying one isolated pose-prior "
                    f"continuation with {pose_prior_count} imported GPS priors."
                ),
            }
            pose_prior_evidence: dict[str, Any] = {}
            try:
                pose_prior_evidence = _copy_pose_prior_recovery_database(
                    db,
                    pose_prior_db,
                    pose_prior_evidence_path,
                    pose_prior_count=pose_prior_count,
                )
                prior_policy = _prior_position_policy(source_geofixes)
                pose_prior_command = _pose_prior_mapper_command(
                    colmap,
                    pose_prior_db,
                    images_dir,
                    pose_prior_output,
                    input_path=pose_prior_input,
                    prior_position_std_xy_m=float(prior_policy["prior_position_std_xy_m"]),
                    prior_position_std_z_m=float(prior_policy["prior_position_std_z_m"]),
                    robust_prior_loss=bool(prior_policy["robust_prior_loss"]),
                    refine_principal_point=bool(prior_policy["refine_principal_point"]),
                    fix_focal_length=bool(prior_policy["fix_focal_length"]),
                )
                pose_prior_evidence["prior_policy"] = prior_policy
                if pose_prior_input is not None:
                    pose_prior_command.extend((
                        "--Mapper.multiple_models",
                        "0",
                        "--Mapper.num_threads",
                        "1",
                        "--Mapper.max_runtime_seconds",
                        "1800",
                        "--Mapper.fix_existing_frames",
                        "0",
                    ))
                pose_prior_evidence["command"] = pose_prior_command
                pose_prior_evidence["input_model"] = (
                    str(pose_prior_input.relative_to(run_dir))
                    if pose_prior_input is not None
                    else None
                )
                _write_json_atomic(pose_prior_evidence_path, pose_prior_evidence)
                yield from _stream(
                    pose_prior_command,
                    "COLMAP GPS-guided pose-prior mapper",
                    run_dir,
                    progress_stage="solve_cameras",
                    stop_event=event,
                )
                pose_prior_candidates = _reconstruction_candidates(
                    pose_prior_sparse,
                    images_dir,
                    source_image_names,
                    source_control_names,
                    min_registration_ratio=min_registration_ratio,
                    min_aoi_extent_ratio=min_aoi_extent_ratio,
                    require_utm=require_utm,
                    validated_gps_by_name=validated_gps_by_name,
                )
                if not pose_prior_candidates:
                    raise RuntimeError("Pose-prior mapper produced no model")
                all_candidates.extend(pose_prior_candidates)
                pose_prior_candidate = pose_prior_candidates[0]
                pose_prior_model = pose_prior_candidate.model
                pose_prior_names = set(pose_prior_candidate.registered_names)
                pose_prior_registered = pose_prior_candidate.registered_images
                pose_prior_registration_ratio = pose_prior_candidate.registration_ratio
                pose_prior_extent = pose_prior_candidate.aoi_extent_ratio
                pose_prior_registration_passed = pose_prior_candidate.passes_registration_gate
                pose_prior_aoi_passed = pose_prior_candidate.passes_aoi_gate
                pose_prior_record = {
                    "name": "pose_prior_recovery",
                    "matching": "pose_prior_mapper",
                    "database": str(pose_prior_db.relative_to(run_dir)),
                    "input_model": (
                        str(pose_prior_input.relative_to(run_dir))
                        if pose_prior_input is not None
                        else None
                    ),
                    "pose_prior_count": pose_prior_count,
                    "prior_position_std_m": {"x": 5.0, "y": 5.0, "z": 10.0},
                    "robust_prior_loss": True,
                    "registered_images": pose_prior_registered,
                    "registration_ratio": pose_prior_registration_ratio,
                    "aoi_extent_ratio": pose_prior_extent,
                    "passes_registration_gate": pose_prior_registration_passed,
                    "passes_aoi_gate": pose_prior_aoi_passed,
                    "passes_reconstruction_gates": _candidate_passes_reconstruction_gates(
                        pose_prior_candidate
                    ),
                    "model": str(pose_prior_model.relative_to(run_dir)),
                    "selected": False,
                    "components": [
                        _candidate_qa(candidate, run_dir) for candidate in pose_prior_candidates
                    ],
                }
                pose_prior_score = _candidate_selection_key(pose_prior_candidate)
                if require_utm:
                    assert source_geofixes is not None
                    assert georef_gdal_env is not None
                    pose_global_selection, pose_rejections = yield from _validate_global_frame_candidates(
                        pose_prior_candidates,
                        phase="pose_prior",
                        colmap=colmap,
                        images_dir=images_dir,
                        run_dir=run_dir,
                        source_geofixes=source_geofixes,
                        gdal_env=georef_gdal_env,
                        stop_event=event,
                    )
                    georef_component_rejections.extend(pose_rejections)
                    if _learned_selection_improves(
                        existing_global_selection,
                        pose_global_selection,
                    ):
                        assert pose_global_selection is not None
                        existing_global_selection = pose_global_selection
                        selected = pose_global_selection.candidate
                        model = selected.model
                        registered_names = set(selected.registered_names)
                        registered = selected.registered_images
                        registration_ratio = selected.registration_ratio
                        extent_ratio = selected.aoi_extent_ratio
                        selected_score = _candidate_selection_key(selected)
                        pre_solved_centered_georef = pose_global_selection.centered_georeference
                        pre_solved_projected_fixes = pose_global_selection.projected_fixes
                        pre_solved_model_controls = pose_global_selection.model_controls
                        pre_solved_extraction_issues = list(pose_global_selection.extraction_issues)
                        pose_prior_record["selected"] = True
                elif pose_prior_score > selected_score:
                    for attempt in reconstruction_attempts:
                        attempt["selected"] = False
                    pose_prior_record["selected"] = True
                    model = pose_prior_model
                    registered_names = pose_prior_names
                    registered = pose_prior_registered
                    registration_ratio = pose_prior_registration_ratio
                    extent_ratio = pose_prior_extent
                    selected_score = pose_prior_score
                reconstruction_attempts.append(pose_prior_record)
                pose_prior_evidence.update({
                    "status": "complete",
                    "model": str(pose_prior_model.relative_to(run_dir)),
                    "registered_images": pose_prior_registered,
                    "registration_ratio": pose_prior_registration_ratio,
                    "aoi_extent_ratio": pose_prior_extent,
                    "selected": pose_prior_record["selected"],
                    "post_mapper_database": _recovery_database_audit(pose_prior_db),
                })
                _write_json_atomic(pose_prior_evidence_path, pose_prior_evidence)
            except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
                raise
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                reconstruction_attempts.append({
                    "name": "pose_prior_recovery",
                    "matching": "pose_prior_mapper",
                    "database": str(pose_prior_db.relative_to(run_dir)),
                    "pose_prior_count": pose_prior_count,
                    "selected": False,
                    "error": str(exc),
                })
                pose_prior_evidence.update({"status": "failed", "error": str(exc)})
                if pose_prior_db.is_file():
                    try:
                        pose_prior_evidence["post_mapper_database"] = _recovery_database_audit(pose_prior_db)
                    except (OSError, RuntimeError, sqlite3.Error) as audit_error:
                        pose_prior_evidence["post_mapper_database_error"] = str(audit_error)
                _write_json_atomic(pose_prior_evidence_path, pose_prior_evidence)
                yield {
                    "status": "GPS-guided recovery incomplete",
                    "stage": "solve_cameras",
                    "running": True,
                    "run_dir": str(run_dir),
                    "log": f"The isolated pose-prior recovery did not improve the model: {exc}",
                }
        elif needs_pose_prior_recovery and _recovery_enabled(recovery_matching):
            reconstruction_attempts.append({
                "name": "pose_prior_recovery",
                "matching": "pose_prior_mapper",
                "pose_prior_count": pose_prior_count,
                "minimum_pose_prior_count": georeference_module.MIN_CONTROL_COUNT,
                "selected": False,
                "skipped": (
                    "COLMAP imported too few usable pose priors for bounded GPS-guided recovery"
                ),
            })

        # The learned fallback is eligible only after the SIFT/recovery and
        # pose-prior candidates have passed through the same global selector.
        all_candidates.sort(key=_candidate_selection_key, reverse=True)

        needs_aliked_recovery = (
            _global_selection_needs_aliked(existing_global_selection)
            if require_utm
            else _reconstruction_needs_recovery(
                registration_ratio,
                extent_ratio,
                min_registration_ratio=min_registration_ratio,
                min_aoi_extent_ratio=min_aoi_extent_ratio,
                require_aoi_evidence=False,
            )
        )
        learned_candidates: list[_ReconstructionCandidate] = []
        if needs_aliked_recovery and _recovery_enabled(recovery_matching) and enough_pose_priors:
            yield {
                "status": "Learned visual registration recovery",
                "stage": "refine_alignment",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    "SIFT and GPS-guided components did not establish an accepted global frame; "
                    "trying one isolated, resource-bounded ALIKED recovery."
                ),
            }
            try:
                learned_candidates, learned_attempts, aliked_evidence = yield from _run_aliked_recovery(
                    colmap,
                    db,
                    images_dir,
                    run_dir,
                    qa_dir,
                    source_image_names=source_image_names,
                    source_control_names=source_control_names,
                    expected_pose_prior_count=(
                        len(source_control_names) if require_utm else pose_prior_count
                    ),
                    min_registration_ratio=min_registration_ratio,
                    min_aoi_extent_ratio=min_aoi_extent_ratio,
                    require_utm=require_utm,
                    sequential_overlap=sequential_overlap,
                    spatial_max_distance_m=spatial_max_distance_m,
                    spatial_max_num_neighbors=spatial_max_num_neighbors,
                    camera_group_lists=camera_group_lists,
                    stop_event=event,
                    validated_gps_by_name=validated_gps_by_name,
                )
                all_candidates.extend(learned_candidates)
                reconstruction_attempts.extend(learned_attempts)
                learned_candidates.sort(key=_candidate_selection_key, reverse=True)
                if require_utm:
                    assert source_geofixes is not None
                    assert georef_gdal_env is not None
                    learned_selection, learned_rejections = yield from _validate_global_frame_candidates(
                        learned_candidates,
                        phase="aliked",
                        colmap=colmap,
                        images_dir=images_dir,
                        run_dir=run_dir,
                        source_geofixes=source_geofixes,
                        gdal_env=georef_gdal_env,
                        stop_event=event,
                    )
                    georef_component_rejections.extend(learned_rejections)
                    if _learned_selection_improves(
                        existing_global_selection,
                        learned_selection,
                    ):
                        assert learned_selection is not None
                        selected = learned_selection.candidate
                        model = selected.model
                        registered_names = set(selected.registered_names)
                        registered = selected.registered_images
                        registration_ratio = selected.registration_ratio
                        extent_ratio = selected.aoi_extent_ratio
                        selected_score = _candidate_selection_key(selected)
                        pre_solved_centered_georef = learned_selection.centered_georeference
                        pre_solved_projected_fixes = learned_selection.projected_fixes
                        pre_solved_model_controls = learned_selection.model_controls
                        pre_solved_extraction_issues = list(learned_selection.extraction_issues)
                else:
                    learned_best = learned_candidates[0]
                    if _candidate_selection_key(learned_best) > selected_score:
                        model = learned_best.model
                        registered_names = set(learned_best.registered_names)
                        registered = learned_best.registered_images
                        registration_ratio = learned_best.registration_ratio
                        extent_ratio = learned_best.aoi_extent_ratio
                        selected_score = _candidate_selection_key(learned_best)
            except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
                raise
            except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                reconstruction_attempts.append({
                    "name": "aliked_recovery",
                    "matching": "ALIKED_BRUTEFORCE",
                    "database": "db_aliked_recovery.db",
                    "selected": False,
                    "error": str(exc),
                })
                yield {
                    "status": "Learned recovery incomplete",
                    "stage": "refine_alignment",
                    "running": True,
                    "run_dir": str(run_dir),
                    "log": f"The isolated ALIKED recovery did not improve the model: {exc}",
                }
        elif needs_aliked_recovery and _recovery_enabled(recovery_matching):
            reconstruction_attempts.append({
                "name": "aliked_recovery",
                "matching": "ALIKED_BRUTEFORCE",
                "pose_prior_count": pose_prior_count,
                "minimum_pose_prior_count": georeference_module.MIN_CONTROL_COUNT,
                "selected": False,
                "skipped": "Too few finite GPS priors for bounded learned recovery",
            })

        if (
            hierarchy_runtime is not None
            and require_utm
            and existing_global_selection is not None
            and _recovery_enabled(recovery_matching)
            and enough_pose_priors
        ):
            # The hierarchical authoritative bundle already applied this exact
            # GPS-prior policy over all levels (pose_prior_mapper_all_levels),
            # so a second refinement pass could only displace the recorded
            # all-level bundle: the orchestration record would be superseded
            # and the run would stop before dense work with no operator
            # escape other than rerunning with recovery Off. Skip it and
            # record why, so the attempt list still explains the decision.
            reconstruction_attempts.append({
                "name": "prior_refinement",
                "matching": "pose_prior_refinement",
                "pose_prior_count": pose_prior_count,
                "selected": False,
                "skipped": (
                    "The hierarchical authoritative bundle already applied the GPS-prior "
                    "policy over all levels; a separate refinement pass would displace "
                    "the recorded all-level bundle instead of improving it"
                ),
            })
        elif (
            require_utm
            and existing_global_selection is not None
            and _recovery_enabled(recovery_matching)
            and enough_pose_priors
        ):
            # Prior-constrained refinement of the accepted selection. Bundle
            # adjustment without position observations leaves the block's
            # low-frequency modes (tilt, doming, focal drift) unconstrained;
            # a Sim(3) fit afterwards cannot bend them out. One bounded
            # continuation with accuracy-derived priors closes those modes.
            # The refined model replaces the selection only when the same
            # global-frame validation strictly improves.
            refinement_policy = _prior_position_policy(source_geofixes)
            refinement_db = run_dir / "db_prior_refinement.db"
            refinement_sparse = run_dir / "sparse_prior_refinement"
            refinement_evidence_path = qa_dir / "prior_refinement.json"
            refinement_evidence: dict[str, Any] = {
                "schema": "dronestrata.prior-refinement/v1",
                "policy": refinement_policy,
                "input_model": str(
                    existing_global_selection.candidate.model.relative_to(run_dir)
                ),
                "adopted": False,
            }
            yield {
                "status": "GPS-prior alignment refinement",
                "stage": "refine_alignment",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    "Refining the accepted reconstruction with "
                    f"{pose_prior_count} validated GPS priors "
                    f"(sigma {refinement_policy['prior_position_std_xy_m']:g}/"
                    f"{refinement_policy['prior_position_std_z_m']:g} m, "
                    + (
                        "quadratic survey-grade loss"
                        if not refinement_policy["robust_prior_loss"]
                        else "robust consumer-grade loss"
                    )
                    + ")."
                ),
            }
            try:
                refinement_sparse.mkdir(exist_ok=True)
                refinement_output = refinement_sparse / "0"
                refinement_output.mkdir(exist_ok=True)
                copy_evidence = _copy_pose_prior_recovery_database(
                    db,
                    refinement_db,
                    refinement_evidence_path,
                    pose_prior_count=pose_prior_count,
                )
                refinement_evidence["database"] = copy_evidence
                # Focal anchoring must restart mapping from the database
                # camera: a continuation freezes the focal at the INPUT
                # model's self-calibrated value, which is exactly the drift
                # being corrected (measured: continue-mode kept 4005.7 px
                # against an extraction value of 3647.7 px).
                anchored_restart = bool(refinement_policy["fix_focal_length"])
                refinement_input = (
                    None
                    if anchored_restart
                    else existing_global_selection.candidate.model
                )
                refinement_evidence["mode"] = (
                    "from_scratch_anchored" if anchored_restart else "continuation"
                )
                refinement_command = _pose_prior_mapper_command(
                    colmap,
                    refinement_db,
                    images_dir,
                    refinement_output if refinement_input is not None else refinement_sparse,
                    input_path=refinement_input,
                    prior_position_std_xy_m=float(
                        refinement_policy["prior_position_std_xy_m"]
                    ),
                    prior_position_std_z_m=float(
                        refinement_policy["prior_position_std_z_m"]
                    ),
                    robust_prior_loss=bool(refinement_policy["robust_prior_loss"]),
                    refine_principal_point=bool(
                        refinement_policy["refine_principal_point"]
                    ),
                    fix_focal_length=bool(refinement_policy["fix_focal_length"]),
                )
                refinement_command.extend((
                    "--Mapper.multiple_models",
                    "0",
                    "--Mapper.max_runtime_seconds",
                    "1800",
                ))
                if refinement_input is not None:
                    refinement_command.extend((
                        "--Mapper.num_threads",
                        "1",
                        "--Mapper.fix_existing_frames",
                        "0",
                    ))
                refinement_evidence["command"] = refinement_command
                _write_json_atomic(refinement_evidence_path, refinement_evidence)
                yield from _stream(
                    refinement_command,
                    "COLMAP GPS-prior alignment refinement",
                    run_dir,
                    progress_stage="refine_alignment",
                    stop_event=event,
                )
                refinement_candidates = _reconstruction_candidates(
                    refinement_sparse,
                    images_dir,
                    source_image_names,
                    source_control_names,
                    min_registration_ratio=min_registration_ratio,
                    min_aoi_extent_ratio=min_aoi_extent_ratio,
                    require_utm=require_utm,
                    validated_gps_by_name=validated_gps_by_name,
                )
                assert source_geofixes is not None
                assert georef_gdal_env is not None
                refinement_selection, refinement_rejections = yield from _validate_global_frame_candidates(
                    refinement_candidates,
                    phase="prior_refinement",
                    colmap=colmap,
                    images_dir=images_dir,
                    run_dir=run_dir,
                    source_geofixes=source_geofixes,
                    gdal_env=georef_gdal_env,
                    stop_event=event,
                )
                georef_component_rejections.extend(refinement_rejections)
                all_candidates.extend(refinement_candidates)
                refinement_record: dict[str, Any] = {
                    "name": "prior_refinement",
                    "matching": "pose_prior_refinement",
                    "policy": refinement_policy,
                    "selected": False,
                }
                if refinement_candidates:
                    refinement_record["registered_images"] = (
                        refinement_candidates[0].registered_images
                    )
                if _refinement_improves(
                    existing_global_selection,
                    refinement_selection,
                ):
                    assert refinement_selection is not None
                    existing_global_selection = refinement_selection
                    selected = refinement_selection.candidate
                    model = selected.model
                    registered_names = set(selected.registered_names)
                    registered = selected.registered_images
                    registration_ratio = selected.registration_ratio
                    extent_ratio = selected.aoi_extent_ratio
                    selected_score = _candidate_selection_key(selected)
                    pre_solved_centered_georef = (
                        refinement_selection.centered_georeference
                    )
                    pre_solved_projected_fixes = refinement_selection.projected_fixes
                    pre_solved_model_controls = refinement_selection.model_controls
                    pre_solved_extraction_issues = list(
                        refinement_selection.extraction_issues
                    )
                    refinement_record["selected"] = True
                    refinement_evidence["adopted"] = True
                reconstruction_attempts.append(refinement_record)
                _write_json_atomic(refinement_evidence_path, refinement_evidence)
            except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
                raise
            except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
                refinement_evidence["error"] = str(exc)
                _write_json_atomic(refinement_evidence_path, refinement_evidence)
                reconstruction_attempts.append({
                    "name": "prior_refinement",
                    "matching": "pose_prior_refinement",
                    "selected": False,
                    "error": str(exc),
                })
                yield {
                    "status": "Alignment refinement incomplete",
                    "stage": "refine_alignment",
                    "running": True,
                    "run_dir": str(run_dir),
                    "log": (
                        "The GPS-prior refinement pass did not improve the "
                        f"model and was set aside: {exc}"
                    ),
                }

        all_candidates.sort(key=_candidate_selection_key, reverse=True)
        if require_utm and pre_solved_centered_georef is None:
            from . import georeference

            best_candidate = all_candidates[0]
            best_context = _registered_georef_control_context(
                source_image_names,
                set(best_candidate.registered_names),
                source_geofixes,
                selected_model=best_candidate.model.relative_to(run_dir),
            )
            if best_candidate.registered_control_count < georeference.MIN_CONTROL_COUNT:
                try:
                    _require_registered_georef_controls(best_context)
                except georeference.GeoreferenceError as exc:
                    georef_selection_error = exc
            if georef_selection_error is None:
                georef_selection_error = georeference.GeoreferenceError(
                    "no_valid_reconstruction_component",
                    "No visual reconstruction component produced a trustworthy 3D GPS alignment.",
                    {"candidate_rejections": georef_component_rejections},
                )

        selected_model_path = str(model.relative_to(run_dir))
        _mark_selected_reconstruction_attempts(reconstruction_attempts, selected_model_path)
        superseded_orchestration: dict[str, Any] | None = None
        if hierarchy_runtime is not None:
            # Every recovery/refinement route above may have displaced the
            # all-level bundle; the orchestration record must stop vouching
            # for a model that is not the one carried forward.
            superseded_orchestration = _reconcile_acquisition_orchestration_record(
                qa_dir / "acquisition_orchestration.json",
                selected_model=selected_model_path,
                attempts=reconstruction_attempts,
            )
            if superseded_orchestration is not None:
                yield {
                    "status": "Acquisition orchestration superseded",
                    "stage": "solve_cameras",
                    "running": True,
                    "run_dir": str(run_dir),
                    "acquisition_orchestration": superseded_orchestration["superseded"],
                    "log": (
                        "A recovery attempt replaced the authoritative all-level bundle "
                        f"({superseded_orchestration['superseded']['reason']}); the product could not carry "
                        "the hierarchical acquisition claim for that model, so the run stops before dense work."
                    ),
                }
        if aliked_evidence_path.is_file():
            if aliked_evidence is None:
                try:
                    aliked_evidence = json.loads(aliked_evidence_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    aliked_evidence = None
            if aliked_evidence is not None:
                aliked_selected = False
                for mapper_attempt in aliked_evidence.get("mapper_attempts") or []:
                    for component in mapper_attempt.get("components") or []:
                        component["selected"] = component.get("model") == selected_model_path
                        aliked_selected = aliked_selected or bool(component["selected"])
                aliked_evidence["selected"] = aliked_selected
                aliked_evidence["selected_component"] = (
                    selected_model_path if aliked_selected else None
                )
                _write_json_atomic(aliked_evidence_path, aliked_evidence)

        registration_qa = {
            "schema_version": 1,
            "dataset_fingerprint": source_manifest["dataset_fingerprint"],
            "source_images": len(source_images),
            "registered_images": registered,
            "registration_ratio": registration_ratio,
            "min_registration_ratio": min_registration_ratio,
            "aoi_extent_ratio": extent_ratio,
            "min_aoi_extent_ratio": min_aoi_extent_ratio,
            "tiepoint_profile": tiepoint_profile,
            "recovery_matching": recovery_matching,
            "sequential_overlap": sequential_overlap,
            "spatial_max_distance_m": spatial_max_distance_m,
            "spatial_max_num_neighbors": spatial_max_num_neighbors,
            "pose_prior_count": pose_prior_count,
            "selected_component": str(model.relative_to(run_dir)),
            "attempts": reconstruction_attempts,
            "components": [
                {
                    **component,
                    "attempt": attempt.get("name"),
                    "matching": attempt.get("matching"),
                }
                for attempt in reconstruction_attempts
                for component in (attempt.get("components") or [])
            ],
            "georeference_component_rejections": georef_component_rejections,
        }
        selected_sparse_geometry = _sparse_geometry_evidence(model, registered)
        sparse_geometry_override = _override_enabled(
            qa_overrides,
            "sparse_geometry_insufficient",
        )
        registration_qa["sparse_geometry"] = selected_sparse_geometry
        registration_qa["focal_drift"] = _camera_focal_drift(model, db)
        sparse_geometry_failure: dict[str, Any] | None = None
        if selected_sparse_geometry.get("recovery_recommended"):
            sparse_geometry_failure = _sparse_geometry_failure(
                selected_sparse_geometry,
                selected_model=selected_model_path,
                learned_recovery_status=(
                    str(aliked_evidence.get("status"))
                    if isinstance(aliked_evidence, Mapping) and aliked_evidence.get("status")
                    else None
                ),
                overridden=sparse_geometry_override,
            )
            registration_qa.setdefault("validation_failures", []).append(
                sparse_geometry_failure
            )
        if georeference_preflight is not None:
            registration_qa["georeference_preflight"] = georeference_preflight
        if require_utm:
            from . import georeference

            assert source_geofixes is not None
            control_context = _registered_georef_control_context(
                source_image_names,
                registered_names,
                source_geofixes,
                selected_model=model.relative_to(run_dir),
            )
            registration_qa["georef_control_context"] = control_context
            control_error = georef_selection_error
            try:
                if control_error is not None:
                    raise control_error
                _require_registered_georef_controls(control_context)
            except georeference.GeoreferenceError as exc:
                failed_manifest = qa_dir / "georeference.json"
                _write_failed_georeference(failed_manifest, exc, preflight_issues)
                failed_georeference = json.loads(failed_manifest.read_text(encoding="utf-8"))
                registration_qa["georeference"] = failed_georeference
                registration_qa.setdefault("validation_failures", []).append({
                    "code": exc.code,
                    "message": str(exc),
                    "overrideable": False,
                    "context": exc.context,
                })
                _write_json_atomic(qa_dir / "registration.json", registration_qa)
                raise
        if superseded_orchestration is not None:
            # Publication would refuse this model anyway (the orchestration
            # record no longer vouches for it); stop before hours of dense
            # work and leave the attempt evidence on disk for diagnosis.
            superseded_failure = _acquisition_orchestration_superseded_failure(
                superseded_orchestration,
                selected_model=selected_model_path,
            )
            registration_qa.setdefault("validation_failures", []).append({
                "code": superseded_failure.failure["code"],
                "message": superseded_failure.failure["message"],
                "overrideable": False,
                "context": superseded_failure.failure["evidence"],
            })
            _write_json_atomic(qa_dir / "registration.json", registration_qa)
            raise superseded_failure
        _write_json_atomic(qa_dir / "registration.json", registration_qa)
        if sparse_geometry_failure is not None and not sparse_geometry_override:
            raise PipelineStageFailure(sparse_geometry_failure)
        if sparse_geometry_failure is not None:
            yield {
                "status": "Sparse geometry exception acknowledged",
                "stage": "refine_alignment",
                "running": True,
                "run_dir": str(run_dir),
                "qa_warning": sparse_geometry_failure,
                "log": (
                    "The operator explicitly chose to continue after the weak camera-network preflight. "
                    "Dense and final product integrity gates remain unchanged."
                ),
            }
        if registration_ratio < min_registration_ratio:
            yield {
                "status": "Registration QA warning",
                "stage": "solve_cameras",
                "running": True,
                "run_dir": str(run_dir),
                "qa_warning": {
                    "code": "partial_registration",
                    "message": f"COLMAP registered {registered}/{len(source_images)} photos ({registration_ratio:.1%})",
                    "overrideable": True,
                    "overridden": _override_enabled(qa_overrides, "partial_registration"),
                    "context": registration_qa,
                },
                "log": "Continuing to build a quarantinable candidate so the operator can inspect and explicitly override this QA suggestion.",
            }
        if extent_ratio is not None and extent_ratio < min_aoi_extent_ratio:
            yield {
                "status": "AOI QA warning",
                "stage": "solve_cameras",
                "running": True,
                "run_dir": str(run_dir),
                "qa_warning": {
                    "code": "aoi_coverage",
                    "message": f"Selected component spans {extent_ratio:.1%} of source GPS extent",
                    "overrideable": True,
                    "overridden": _override_enabled(qa_overrides, "aoi_coverage"),
                    "context": registration_qa,
                },
                "log": "Continuing to build a quarantinable candidate so the operator can inspect and explicitly override this QA suggestion.",
            }

        # 4. Establish one robust global frame before dense processing. The model
        # is transformed to centered UTM axes, keeping numerical magnitudes small;
        # a second transform exports the same sparse reconstruction globally.
        staging = run_dir / ".staging"
        staging.mkdir(exist_ok=True)
        georef_manifest: Path | None = None
        centered_georef = None
        extra_artifacts: dict[str, Path] = {}
        working_model = model
        georef_evidence: dict[str, Any] = {
            "ok": False,
            "accepted": False,
            "status": "explicitly_unreferenced",
        }
        if require_utm:
            from . import georeference

            assert pre_solved_centered_georef is not None
            assert pre_solved_projected_fixes is not None
            assert pre_solved_model_controls is not None
            assert georef_gdal_env is not None
            model_controls = pre_solved_model_controls
            gdal_env = georef_gdal_env
            georef_manifest = qa_dir / "georeference.json"
            extraction_issues: list[dict[str, Any]] = list(preflight_issues)
            try:
                centered_georef = pre_solved_centered_georef
                projected_fixes = pre_solved_projected_fixes
                extraction_issues.extend(pre_solved_extraction_issues)
                georeference.write_georeference_report(
                    centered_georef,
                    georef_manifest,
                    dataset_digest=source_manifest["dataset_fingerprint"],
                    gdal_bin=COLMAP_ENV / "bin",
                )
                georef_evidence = json.loads(georef_manifest.read_text(encoding="utf-8"))
                if not georef_evidence.get("ok") or not georef_evidence.get("accepted"):
                    raise georeference.GeoreferenceError(
                        "unaccepted_solution",
                        "Georeferencing did not produce an accepted global-frame manifest",
                        {"manifest": georef_evidence},
                    )

                working_transform = qa_dir / "transform_working.txt"
                global_transform = qa_dir / "transform_global.txt"
                georeference.write_colmap_transform(centered_georef.working_transform, working_transform)
                georeference.write_colmap_transform(centered_georef.global_transform, global_transform)

                working_model = run_dir / "geo"
                yield from _transform_sparse_model(
                    colmap,
                    model,
                    working_model,
                    working_transform,
                    run_dir,
                    stop_event=event,
                    progress_stage="georeference",
                    stage="Applying centered UTM frame to sparse reconstruction",
                )
                global_sparse = staging / "SparseModel"
                yield from _transform_sparse_model(
                    colmap,
                    model,
                    global_sparse,
                    global_transform,
                    run_dir,
                    stop_event=event,
                    progress_stage="georeference",
                    stage="Exporting globally referenced sparse reconstruction",
                )
                working_validation_txt = run_dir / "georeference_working_model_txt"
                global_validation_txt = run_dir / "georeference_global_model_txt"
                yield from _export_model_text(
                    colmap,
                    working_model,
                    working_validation_txt,
                    run_dir,
                    stop_event=event,
                    progress_stage="georeference",
                    stage="Verifying centered sparse camera coordinates",
                )
                yield from _export_model_text(
                    colmap,
                    global_sparse,
                    global_validation_txt,
                    run_dir,
                    stop_event=event,
                    progress_stage="georeference",
                    stage="Verifying global sparse camera coordinates",
                )
                sparse_frame_evidence = _validate_sparse_frames(
                    model_controls,
                    working_validation_txt,
                    global_validation_txt,
                    centered_georef,
                )
                _write_json_atomic(qa_dir / "sparse_frame.json", sparse_frame_evidence)
                georef_evidence.setdefault("validation", {})["sparse_models"] = sparse_frame_evidence
                _write_json_atomic(georef_manifest, georef_evidence)
                shutil.copy2(georef_manifest, global_sparse / "georeference.json")
                shutil.copy2(qa_dir / "sparse_frame.json", global_sparse / "frame_validation.json")
                (global_sparse / "crs.wkt").write_text(
                    centered_georef.crs.wkt,
                    encoding="utf-8",
                )
                extra_artifacts["SparseModel"] = global_sparse
            except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
                raise
            except Exception as exc:
                _write_failed_georeference(georef_manifest, exc, extraction_issues)
                georef_evidence = json.loads(georef_manifest.read_text(encoding="utf-8"))
                registration_qa["georeference"] = georef_evidence
                (qa_dir / "registration.json").write_text(json.dumps(registration_qa, indent=2), encoding="utf-8")
                if isinstance(exc, georeference.GeoreferenceError):
                    raise
                raise

            registration_qa["georeference"] = georef_evidence
            registration_qa["georeference"]["extraction_issues"] = extraction_issues
            (qa_dir / "registration.json").write_text(json.dumps(registration_qa, indent=2), encoding="utf-8")
            yield {
                "status": "Global frame accepted",
                "stage": "georeference",
                "running": True,
                "run_dir": str(run_dir),
                "log": (
                    f"Applied robust 3D camera/GPS alignment in EPSG:{centered_georef.crs.epsg}; "
                    "dense reconstruction will run in centered UTM coordinates."
                ),
            }
        else:
            registration_qa["georeference"] = georef_evidence
            (qa_dir / "registration.json").write_text(json.dumps(registration_qa, indent=2), encoding="utf-8")

        # 5-7. Dense stereo on GPU + fusion.  [validated separately]
        dense = run_dir / "dense"
        dense.mkdir(exist_ok=True)
        max_size, geom = _DENSE_TIERS.get(dense_quality, _DENSE_TIERS["balanced"])
        expected_footprint_area_m2: float | None = None
        if centered_georef is not None:
            try:
                gx0, gy0, gx1, gy1 = (
                    float(value) for value in georef_evidence["projected_gps_footprint"]
                )
                footprint_area = abs((gx1 - gx0) * (gy1 - gy0))
                if math.isfinite(footprint_area) and footprint_area > 0:
                    expected_footprint_area_m2 = footprint_area
            except (KeyError, TypeError, ValueError):
                expected_footprint_area_m2 = None
        crop_model_txt = run_dir / "dense_crop_model_txt"
        yield from _export_model_text(
            colmap,
            working_model,
            crop_model_txt,
            run_dir,
            stop_event=event,
            progress_stage="build_surface",
            stage="Preparing dense survey bounds",
        )
        dense_crop_contract = _dense_crop_contract(crop_model_txt, georef_manifest)
        _write_json_atomic(qa_dir / "dense_crop.json", dense_crop_contract)
        crop_bounds_xyz = tuple(
            tuple(float(value) for value in dense_crop_contract["bounds_local"][axis])
            for axis in ("x", "y", "z")
        )
        fused = yield from _dense(colmap, images_dir, working_model,
                                  dense, run_dir, model_txt=crop_model_txt,
                                  max_image_size=max_size, geom_consistency=geom,
                                  expected_footprint_area_m2=expected_footprint_area_m2,
                                  crop_bounds_xyz=crop_bounds_xyz,
                                  primary_profile_name=_dense_fusion_profile_for_request(
                                      dense_quality,
                                      ortho_resolution_m,
                                  ),
                                  stop_event=event)

        surface_model = run_dir / "geo"
        if not (surface_model / "images.bin").is_file():
            surface_model = dense / "sparse"
        prepared_model_txt = run_dir / "model_txt"
        yield from _export_model_text(
            colmap,
            surface_model,
            prepared_model_txt,
            run_dir,
            stop_event=event,
            progress_stage="build_surface",
            stage="Exporting camera model",
        )
        if centered_georef is not None:
            global_cloud = staging / "DenseCloud.laz"
            pdal = str(COLMAP_ENV / "bin" / "pdal")
            srs = centered_georef.crs.wkt or f"EPSG:{centered_georef.crs.epsg}"
            yield from _export_global_dense(
                pdal,
                fused,
                global_cloud,
                run_dir,
                anchor_utm_m=centered_georef.anchor_utm_m,
                srs=srs,
                crop_bounds=str(dense_crop_contract["pdal_bounds"]),
                stop_event=event,
                progress_stage="build_surface",
            )
            dense_evidence = _validate_global_dense(
                pdal,
                global_cloud,
                epsg=centered_georef.crs.epsg,
                gps_footprint=georef_evidence["projected_gps_footprint"],
                expected_accuracy_m=float(georef_evidence["expected_horizontal_accuracy_m"]),
                allowed_scene_extent=[
                    crop_bounds_xyz[0][0] + centered_georef.anchor_utm_m[0],
                    crop_bounds_xyz[1][0] + centered_georef.anchor_utm_m[1],
                    crop_bounds_xyz[0][1] + centered_georef.anchor_utm_m[0],
                    crop_bounds_xyz[1][1] + centered_georef.anchor_utm_m[1],
                ],
                minimum_point_count=max(
                    _DENSE_FUSION_MIN_POINTS,
                    _model_image_count(working_model) * _DENSE_FUSION_MIN_POINTS_PER_IMAGE,
                    int(math.ceil(
                        expected_footprint_area_m2 * _DENSE_FUSION_MIN_POINTS_PER_SQUARE_METRE
                    )) if expected_footprint_area_m2 is not None else 0,
                ),
            )
            dense_evidence_path = staging / "DenseCloud.validation.json"
            _write_json_atomic(dense_evidence_path, dense_evidence)
            _write_json_atomic(qa_dir / "dense_cloud.json", dense_evidence)
            georef_evidence.setdefault("validation", {})["dense_cloud"] = dense_evidence
            _write_json_atomic(georef_manifest, georef_evidence)
            extra_artifacts["DenseCloud.laz"] = global_cloud
            extra_artifacts["DenseCloud.validation.json"] = dense_evidence_path

        # Commit only after dense fusion and every global-frame artifact passed.
        # A checkpoint failure never changes the first build's map output path;
        # it only removes the future resume shortcut.
        yield {
            "status": "Saving reusable surface",
            "stage": "build_surface",
            "running": True,
            "run_dir": str(run_dir),
            "log": "Hashing the accepted dense surface and global-frame evidence before raster generation starts.",
        }
        try:
            checkpoint = _create_post_dense_checkpoint(
                run_dir,
                dataset_digest=str(source_manifest["dataset_fingerprint"]),
                upstream_config=upstream_config,
                stop_event=event,
            )
        except (CheckpointValidationError, OSError) as exc:
            _write_json_atomic(qa_dir / "checkpoint_warning.json", {
                "schema": "dronestrata.checkpoint-warning/v1",
                "status": "unavailable",
                "message": str(exc),
            })
            yield {
                "status": "Dense surface ready",
                "stage": "build_surface",
                "running": True,
                "run_dir": str(run_dir),
                "restart_support": restart_support(run_dir),
                "log": "Dense reconstruction passed, but a reusable checkpoint could not be committed; this build will continue normally.",
            }
        else:
            yield {
                "status": "Dense surface checkpoint saved",
                "stage": "build_surface",
                "running": True,
                "run_dir": str(run_dir),
                "restart_support": restart_support(run_dir),
                "log": (
                    f"Saved verified checkpoint {checkpoint['checkpoint_id']}; a downstream failure can resume "
                    "without repeating alignment or dense stereo."
                ),
            }

        # 8. Rasterize colored cloud -> orthophoto + DSM.  [validated separately]
        ortho_candidate = staging / "Orthomosaic.tif"
        dsm_candidate = staging / "dsm.tif"
        baseline = resolve_baseline(photos, dataset_digest=source_manifest["dataset_fingerprint"])
        yield from _rasterize(
            fused,
            ortho_candidate,
            run_dir,
            ortho_resolution_m,
            baseline=baseline,
            stop_event=event,
            source_manifest=manifest_path,
            georef_manifest=georef_manifest,
            dsm_out=dsm_candidate,
            qa_overrides=qa_overrides,
            prepared_model_txt=prepared_model_txt,
            prepared_crop_contract=dense_crop_contract,
            dsm_fill_distance_m=dsm_fill_distance_m,
        )
        if centered_georef is not None and georef_manifest is not None:
            from . import georeference

            try:
                georef_evidence = _validate_global_raster_footprint(
                    georef_manifest,
                    run_dir / "ortho_debug" / "stats.json",
                )
            except georeference.GeoreferenceError as exc:
                _write_failed_georeference(georef_manifest, exc, preflight_issues)
                georef_evidence = json.loads(georef_manifest.read_text(encoding="utf-8"))
                registration_qa["georeference"] = georef_evidence
                _write_json_atomic(qa_dir / "registration.json", registration_qa)
                sparse_evidence = extra_artifacts.get("SparseModel")
                if sparse_evidence is not None and sparse_evidence.is_dir():
                    shutil.copy2(georef_manifest, sparse_evidence / "georeference.json")
                raise

            registration_qa["georeference"] = georef_evidence
            _write_json_atomic(qa_dir / "registration.json", registration_qa)
            sparse_evidence = extra_artifacts["SparseModel"]
            shutil.copy2(georef_manifest, sparse_evidence / "georeference.json")
            preflight_path = qa_dir / "georeference_preflight.json"
            if preflight_path.is_file():
                shutil.copy2(preflight_path, sparse_evidence / "georeference_preflight.json")

        if hierarchy_runtime is not None:
            yield from _build_multiscale_run_evidence(run_dir, stop_event=event)

        from .product_contract import fingerprint_dataset

        try:
            final_dataset = fingerprint_dataset(images_dir, recursive=False, stop_event=event)
        except ProductValidationCancelled as exc:
            raise EngineCancelled(str(exc), progress_stage="inspect_outputs") from exc
        if final_dataset["digest"] != source_manifest["dataset_fingerprint"]:
            raise RuntimeError("Source photos changed while COLMAP was running; the candidate cannot be bound to its input manifest.")

        _stage_publication_debug_artifacts(run_dir, staging, extra_artifacts)

        yield {
            "status": "Validating product integrity",
            "stage": "inspect_outputs",
            "running": True,
            "run_dir": str(run_dir),
            "log": "Decoding and hashing every orthomosaic and DSM block before atomic publication.",
        }
        try:
            product, published_ortho, published_dsm = _validate_and_publish(
                ortho_candidate,
                dsm_candidate,
                run_dir,
                engine="colmap",
                dataset=source_manifest["dataset"],
                require_utm=require_utm,
                qa_overrides=qa_overrides,
                qa={"registration": registration_qa},
                baseline=baseline,
                stop_event=event,
                extra_artifacts=extra_artifacts,
            )
        except Exception as exc:
            from .product_contract import ProductValidationCancelled

            if isinstance(exc, ProductValidationCancelled):
                raise EngineCancelled(str(exc), progress_stage="inspect_outputs") from exc
            raise
        accepted = product.get("state") == "accepted"
        failures = (product.get("qa") or {}).get("failures") or []
        yield {
            "status": "complete" if accepted else product.get("state", "rejected"),
            "stage": "inspect_outputs",
            "product_status": product.get("state"),
            "running": False,
            "ok": accepted,
            "run_dir": str(run_dir),
            "ortho_path": str(published_ortho) if accepted else None,
            "dsm_path": str(published_dsm) if accepted else None,
            "sparse_model_path": str(run_dir / "products" / "SparseModel") if accepted and centered_georef is not None else None,
            "dense_cloud_path": str(run_dir / "products" / "DenseCloud.laz") if accepted and centered_georef is not None else None,
            "product": product,
            "restart_support": restart_support(run_dir),
            "qa_failures": [failure for failure in failures if not failure.get("overridden")],
            "overrideable_failures": [failure for failure in failures if failure.get("overrideable")],
            "log": f"Validated GPU map product: {published_ortho}" if accepted else "Candidate map did not satisfy the product contract.",
        }
    except MemorySafetyStop:
        _quarantine_staging(run_dir, "memory_safety_stop")
        raise
    except EngineCancelled as exc:
        _quarantine_staging(run_dir, "cancelled")
        yield {"status": "stopped", "stage": exc.progress_stage, "running": False, "ok": False, "run_dir": str(run_dir),
               "restart_support": restart_support(run_dir), "log": str(exc)}
    except PipelineStageFailure as exc:
        failure = dict(exc.failure)
        reason = str(failure.get("code") or "stage_failure")
        quarantine_path = _quarantine_staging(run_dir, reason)
        failure = _attach_regression_candidate_preservation(failure, quarantine_path)
        failures = _qa_failures_from_run(run_dir)
        if failure.get("overrideable") and not any(
            str(item.get("code") or "") == str(failure.get("code") or "")
            for item in failures
        ):
            failures.append({
                "code": str(failure.get("code") or "stage_failure"),
                "message": str(failure.get("message") or failure.get("summary") or exc),
                "summary": str(failure.get("summary") or failure.get("message") or exc),
                "overrideable": True,
                "overridden": False,
                "context": dict(failure.get("evidence") or {}),
            })
        if failure.get("category") == "regression" and not any(
            item.get("code") == "baseline_regression" for item in failures
        ):
            failures.append({
                "code": "baseline_regression",
                "message": str(failure.get("summary") or "Candidate regressed the locked baseline"),
                "overrideable": bool(failure.get("overrideable")),
                "overridden": False,
                "context": {
                    "comparison_failures": list((failure.get("evidence") or {}).get("comparison_failures") or []),
                },
            })
        yield {
            "status": str(failure.get("status") or "failed"),
            "stage": str(failure.get("stage") or "prepare_dataset"),
            "running": False,
            "ok": False,
            "run_dir": str(run_dir),
            "restart_support": restart_support(run_dir),
            "failure": failure,
            "qa_failures": failures,
            "overrideable_failures": [item for item in failures if item.get("overrideable")],
            "log": str(failure.get("summary") or exc),
        }
    except Exception as exc:  # noqa: BLE001
        _quarantine_staging(run_dir, "failed")
        failures = _qa_failures_from_run(run_dir)
        failure = _unexpected_pipeline_failure(exc, run_dir=run_dir)
        yield {"status": str(failure.get("status") or "failed"),
               "stage": str(failure.get("stage") or "prepare_dataset"),
               "running": False, "ok": False, "run_dir": str(run_dir),
               "restart_support": restart_support(run_dir),
               "failure": failure,
               "qa_failures": failures,
               "overrideable_failures": [failure for failure in failures if failure.get("overrideable")],
               "log": str(failure["summary"])}
    finally:
        if cuda_routing_token is not None:
            _CUDA_ROUTING_CONTEXT.reset(cuda_routing_token)
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(run_key, None)


def _largest_model(sparse: Path) -> Path | None:
    models = [d for d in sparse.iterdir() if d.is_dir() and (d / "images.bin").exists()]
    if not models:
        return None
    return max(models, key=lambda d: (_model_image_count(d), (d / "images.bin").stat().st_size))


def _convex_polygon_area(polygon: np.ndarray) -> float:
    if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
        return 0.0
    return 0.5 * abs(float(
        np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
        - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))
    ))


def _convex_polygon_intersection(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman intersection for the convex camera footprints."""

    output = [np.asarray(point, dtype=np.float64) for point in subject]
    signed_area = 0.5 * float(
        np.dot(clip[:, 0], np.roll(clip[:, 1], -1))
        - np.dot(clip[:, 1], np.roll(clip[:, 0], -1))
    )
    orientation = 1.0 if signed_area >= 0.0 else -1.0

    def inside(point: np.ndarray, edge_start: np.ndarray, edge_end: np.ndarray) -> bool:
        cross = (
            (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1])
            - (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0])
        )
        return orientation * cross >= -1e-9

    def intersection(
        first: np.ndarray,
        second: np.ndarray,
        edge_start: np.ndarray,
        edge_end: np.ndarray,
    ) -> np.ndarray:
        segment = second - first
        edge = edge_end - edge_start
        denominator = segment[0] * edge[1] - segment[1] * edge[0]
        if abs(float(denominator)) <= 1e-12:
            return second
        delta = edge_start - first
        fraction = (delta[0] * edge[1] - delta[1] * edge[0]) / denominator
        return first + fraction * segment

    for index in range(len(clip)):
        edge_start = np.asarray(clip[index], dtype=np.float64)
        edge_end = np.asarray(clip[(index + 1) % len(clip)], dtype=np.float64)
        input_points = output
        output = []
        if not input_points:
            break
        previous = input_points[-1]
        for current in input_points:
            current_inside = inside(current, edge_start, edge_end)
            previous_inside = inside(previous, edge_start, edge_end)
            if current_inside:
                if not previous_inside:
                    output.append(intersection(previous, current, edge_start, edge_end))
                output.append(current)
            elif previous_inside:
                output.append(intersection(previous, current, edge_start, edge_end))
            previous = current
    return np.asarray(output, dtype=np.float64) if output else np.empty((0, 2), dtype=np.float64)


def _dense_depth_bounds(
    images: Sequence[Mapping[str, Any]],
    crop_bounds_xyz: Sequence[Sequence[float]],
    accepted_points_xyz: np.ndarray | None = None,
    cameras: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[float, float, dict[str, Any]]:
    bounds = tuple(tuple(float(value) for value in axis) for axis in crop_bounds_xyz)
    if len(bounds) != 3 or any(len(axis) != 2 or axis[1] <= axis[0] for axis in bounds):
        raise ValueError("Dense MVS crop bounds must contain three increasing axis ranges")
    corners = np.asarray([
        [x, y, z]
        for x in bounds[0]
        for y in bounds[1]
        for z in bounds[2]
    ], dtype=np.float64)
    point_sample: np.ndarray | None = None
    if accepted_points_xyz is not None:
        points = np.asarray(accepted_points_xyz, dtype=np.float64)
        if points.ndim == 2 and points.shape[1] == 3 and len(points) >= 100:
            stride = max(1, int(math.ceil(len(points) / 20_000)))
            point_sample = points[::stride]
    positive_depths: list[float] = []
    for image in images:
        rotation = np.asarray(image["R"], dtype=np.float64)
        translation = np.asarray(image["t"], dtype=np.float64)
        if point_sample is not None and cameras is not None and int(image["camera_id"]) in cameras:
            camera = cameras[int(image["camera_id"])]
            camera_points = point_sample @ rotation.T + translation
            depths = camera_points[:, 2]
            positive = depths > 0.1
            with np.errstate(divide="ignore", invalid="ignore"):
                normal_x = camera_points[:, 0] / depths
                normal_y = camera_points[:, 1] / depths
                k1 = float(camera.get("k1") or 0.0)
                k2 = float(camera.get("k2") or 0.0)
                radial2 = normal_x * normal_x + normal_y * normal_y
                distortion = 1.0 + k1 * radial2 + k2 * radial2 * radial2
                source_x = float(camera["fx"]) * normal_x * distortion + float(camera["cx"])
                source_y = float(camera["fy"]) * normal_y * distortion + float(camera["cy"])
            margin_x = 0.10 * float(camera["w"])
            margin_y = 0.10 * float(camera["h"])
            visible = (
                positive
                & (source_x >= -margin_x)
                & (source_x <= float(camera["w"]) + margin_x)
                & (source_y >= -margin_y)
                & (source_y <= float(camera["h"]) + margin_y)
            )
            depths = depths[visible]
        else:
            depths = (
                point_sample @ rotation[2, :] + translation[2]
                if point_sample is not None else
                corners @ rotation[2, :] + translation[2]
            )
        positive_depths.extend(float(value) for value in depths if math.isfinite(value) and value > 0.1)
    if len(positive_depths) < max(8, len(images) * 2):
        raise ValueError("Accepted survey bounds do not project in front of enough registered cameras")
    low = float(np.percentile(positive_depths, 0.5))
    high = float(np.percentile(positive_depths, 99.5))
    span = max(1.0, high - low)
    depth_min = max(0.1, low - max(10.0, 0.25 * span))
    depth_max = high + max(30.0, 0.40 * span)
    if not math.isfinite(depth_min) or not math.isfinite(depth_max) or depth_max <= depth_min:
        raise ValueError("Could not derive a finite PatchMatch depth interval")
    return depth_min, depth_max, {
        "method": (
            "visible_accepted_sparse_surface_projected_into_registered_cameras"
            if point_sample is not None and cameras is not None else
            "accepted_sparse_surface_projected_into_registered_cameras"
            if point_sample is not None else
            "accepted_dense_crop_projected_into_registered_cameras"
        ),
        "accepted_sparse_point_sample_count": len(point_sample) if point_sample is not None else 0,
        "positive_corner_depth_count": len(positive_depths),
        "projected_depth_percentile_0_5_m": low,
        "projected_depth_percentile_99_5_m": high,
        "safety_margin_near_m": low - depth_min,
        "safety_margin_far_m": depth_max - high,
    }


def _geometry_source_selection(
    images: Sequence[Mapping[str, Any]],
    cameras: Mapping[int, Mapping[str, Any]],
    *,
    surface_z_m: float,
    maximum_sources: int = 8,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    from .orthorectify import footprint_on_plane

    prepared: list[dict[str, Any]] = []
    unusable: list[str] = []
    for image in images:
        camera = cameras.get(int(image["camera_id"]))
        footprint = footprint_on_plane(dict(image), dict(camera), surface_z_m) if camera else None
        if footprint is None or not np.isfinite(footprint).all():
            unusable.append(str(image["name"]))
            continue
        area = _convex_polygon_area(footprint)
        if area <= 1e-6:
            unusable.append(str(image["name"]))
            continue
        viewing_axis = np.asarray(image["R"], dtype=np.float64).T @ np.asarray([0.0, 0.0, 1.0])
        norm = float(np.linalg.norm(viewing_axis))
        prepared.append({
            "image": image,
            "name": str(image["name"]),
            "footprint": footprint,
            "area": area,
            "axis": viewing_axis / max(norm, 1e-12),
        })
    selections: dict[str, list[str]] = {}
    overlap_counts: list[int] = []
    for reference in prepared:
        center = np.asarray(reference["image"]["center"], dtype=np.float64)
        height = max(1.0, abs(float(center[2]) - surface_z_m))
        candidates: list[tuple[float, float, str]] = []
        fallbacks: list[tuple[float, str]] = []
        for source in prepared:
            if source is reference:
                continue
            source_center = np.asarray(source["image"]["center"], dtype=np.float64)
            baseline = float(np.linalg.norm(source_center[:2] - center[:2]))
            axis_similarity = float(np.dot(reference["axis"], source["axis"]))
            if axis_similarity < 0.75:
                continue
            intersection = _convex_polygon_intersection(reference["footprint"], source["footprint"])
            overlap = _convex_polygon_area(intersection) / max(
                1e-9,
                min(float(reference["area"]), float(source["area"])),
            )
            baseline_ratio = baseline / height
            if overlap >= 0.08 and 0.015 <= baseline_ratio <= 1.75:
                baseline_quality = min(1.0, baseline_ratio / 0.08)
                score = overlap * baseline_quality * max(0.0, axis_similarity)
                candidates.append((score, baseline, str(source["name"])))
            # A nearby camera with no projected common ground cannot provide a
            # stereo hypothesis. Keep the relaxed fallback for weak sparse
            # tracks, but never let proximity alone manufacture source support.
            if overlap >= 0.01 and baseline <= 2.0 * height:
                fallbacks.append((baseline, str(source["name"])))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        selected = [name for _score, _baseline, name in candidates[:maximum_sources]]
        if len(selected) < min(4, maximum_sources):
            for _distance, name in sorted(fallbacks, key=lambda item: (item[0], item[1])):
                if name not in selected:
                    selected.append(name)
                if len(selected) >= min(4, maximum_sources):
                    break
        selections[str(reference["name"])] = selected[:maximum_sources]
        overlap_counts.append(len(selected[:maximum_sources]))
    return selections, {
        "method": "projected_footprint_overlap_baseline_and_view_direction",
        "fallback_minimum_overlap_fraction": 0.01,
        "surface_plane_z_m": surface_z_m,
        "registered_image_count": len(images),
        "usable_footprint_count": len(prepared),
        "unusable_footprint_count": len(unusable),
        "unusable_footprints": unusable,
        "minimum_source_count": min(overlap_counts) if overlap_counts else 0,
        "median_source_count": float(np.median(overlap_counts)) if overlap_counts else 0.0,
        "maximum_source_count": max(overlap_counts) if overlap_counts else 0,
        "images_below_two_sources": sum(count < 2 for count in overlap_counts),
        "images_below_two_source_names": [name for name, sources in selections.items() if len(sources) < 2],
        "images_below_four_sources": sum(count < 4 for count in overlap_counts),
        "maximum_sources_per_image": maximum_sources,
    }


def _prepare_dense_mvs_preflight(
    *,
    model: Path,
    model_txt: Path,
    dense: Path,
    crop_bounds_xyz: Sequence[Sequence[float]],
    run_dir: Path,
) -> dict[str, Any]:
    """Bind PatchMatch sources and depth search to accepted survey geometry."""

    from .orthorectify import parse_cameras_txt, parse_images_txt

    images = parse_images_txt(model_txt / "images.txt")
    cameras = parse_cameras_txt(model_txt / "cameras.txt")
    if not images or not cameras:
        raise RuntimeError("Dense MVS preflight could not read registered camera geometry")
    sparse_quality = _sparse_model_statistics(model)
    observations_per_image = float(sparse_quality["observation_count"]) / max(1, len(images))
    sparse_geometry = _sparse_geometry_evidence(model, len(images))
    weak_covisibility = bool(sparse_geometry.get("recovery_recommended"))
    points: list[tuple[float, float, float]] = []
    x_bounds, y_bounds, z_bounds = (
        tuple(float(value) for value in axis) for axis in crop_bounds_xyz
    )
    for line in (model_txt / "points3D.txt").read_text(encoding="utf-8", errors="strict").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            x, y, z = (float(value) for value in fields[1:4])
        except ValueError:
            continue
        if x_bounds[0] <= x <= x_bounds[1] and y_bounds[0] <= y <= y_bounds[1] and z_bounds[0] <= z <= z_bounds[1]:
            points.append((x, y, z))
    if len(points) < 100:
        raise RuntimeError("Dense MVS preflight has too few accepted sparse elevations")
    accepted_points = np.asarray(points, dtype=np.float64)
    surface_z = float(np.median(accepted_points[:, 2]))
    depth_min, depth_max, depth_evidence = _dense_depth_bounds(
        images,
        crop_bounds_xyz,
        accepted_points,
        cameras,
    )
    selections, source_evidence = _geometry_source_selection(
        images,
        cameras,
        surface_z_m=surface_z,
    )
    if source_evidence["unusable_footprint_count"] or source_evidence["images_below_two_sources"]:
        findings = []
        actions = []
        if source_evidence["unusable_footprint_count"]:
            findings.append(
                f"Could not project a usable footprint onto the estimated surface plane for "
                f"{source_evidence['unusable_footprint_count']} of {len(images)} registered photos."
            )
            actions.append({"code": "review_camera_poses", "label": "Inspect the listed camera poses and georeference residuals"})
        if source_evidence["images_below_two_sources"]:
            findings.append(
                f"{source_evidence['images_below_two_sources']} photos with a usable footprint "
                "have fewer than two eligible stereo partners."
            )
            actions.append({"code": "recapture_overlap", "label": "Review coverage and add overlap where needed"})
        raise PipelineStageFailure({
            "schema": "dronestrata.pipeline-failure/v1",
            "status": "rejected",
            "category": "quality_preflight",
            "code": "dense_mvs_source_geometry_insufficient",
            "stage": "build_surface",
            "summary": "Dense reconstruction could not verify the source-view geometry.",
            "message": " ".join(findings),
            "retryable": False,
            "overrideable": False,
            "evidence": source_evidence,
            "actions": actions,
        })

    config_path = dense / "stereo" / "patch-match.cfg"
    if not config_path.is_file():
        raise FileNotFoundError(f"COLMAP did not create its PatchMatch configuration: {config_path}")
    automatic_config_sha256 = _checkpoint_file_digest(config_path)
    config_mode = "colmap_automatic_covisibility"
    if weak_covisibility:
        if any("," in name or "\n" in name or "\r" in name for name in selections):
            raise RuntimeError("Explicit dense source selection cannot encode image names containing commas or newlines")
        backup = config_path.with_name("patch-match.automatic.cfg")
        if backup.exists():
            raise FileExistsError(f"Dense MVS automatic configuration backup already exists: {backup}")
        shutil.copy2(config_path, backup)
        lines: list[str] = []
        for image in images:
            name = str(image["name"])
            lines.extend([name, ", ".join(selections[name])])
        _write_text_atomic(config_path, "\n".join(lines) + "\n")
        config_mode = "geometry_repaired_for_weak_sparse_covisibility"
    selected_config_sha256 = _checkpoint_file_digest(config_path)
    evidence = {
        "schema": "dronestrata.dense-mvs-preflight/v1",
        "status": "passed",
        "sparse_quality": {
            **sparse_quality,
            "registered_images": len(images),
            "observations_per_image": observations_per_image,
            "weak_covisibility": weak_covisibility,
            "geometry_contract": sparse_geometry,
        },
        "source_selection": {
            **source_evidence,
            "mode": config_mode,
            "automatic_config_sha256": automatic_config_sha256,
            "selected_config_sha256": selected_config_sha256,
            "config_path": str(config_path),
        },
        "depth_search": {
            **depth_evidence,
            "minimum_m": depth_min,
            "maximum_m": depth_max,
            "bounded_to_publishable_surface_volume": True,
        },
        "random_seed": {
            "option": "default_random_seed",
            "value": _COLMAP_RANDOM_SEED,
            "explicit": True,
        },
        "crop_bounds_xyz": [list(axis) for axis in crop_bounds_xyz],
    }
    _write_json_atomic(run_dir / "QA" / "dense_mvs_preflight.json", evidence)
    return evidence


def _dense(
    colmap,
    images_dir,
    model,
    dense,
    run_dir,
    *,
    model_txt: Path | None = None,
    max_image_size=1500,
    geom_consistency=True,
    expected_footprint_area_m2=None,
    crop_bounds_xyz: Sequence[Sequence[float]] | None = None,
    primary_profile_name: str | None = None,
    stop_event=None,
):
    """Undistort, run patch match, and return only an audited dense cloud."""
    yield from _stream(_env_run(colmap, "image_undistorter",
        "--image_path", str(images_dir), "--input_path", str(model), "--output_path", str(dense),
        "--output_type", "COLMAP", "--max_image_size", str(max_image_size)),
        "COLMAP undistort", run_dir,
        progress_stage="build_surface", stop_event=stop_event)
    patch_match_command = _env_run(colmap, "patch_match_stereo",
        "--workspace_path", str(dense), "--workspace_format", "COLMAP",
        "--default_random_seed", str(_COLMAP_RANDOM_SEED),
        "--PatchMatchStereo.gpu_index", "0",
        "--PatchMatchStereo.geom_consistency", "1" if geom_consistency else "0",
        "--PatchMatchStereo.max_image_size", str(max_image_size),
        "--PatchMatchStereo.cache_size", "8")
    if model_txt is not None and crop_bounds_xyz is not None:
        mvs_preflight = _prepare_dense_mvs_preflight(
            model=Path(model),
            model_txt=Path(model_txt),
            dense=Path(dense),
            crop_bounds_xyz=crop_bounds_xyz,
            run_dir=Path(run_dir),
        )
        source_selection = mvs_preflight["source_selection"]
        depth_search = mvs_preflight["depth_search"]
        patch_match_command.extend([
            "--PatchMatchStereo.depth_min", f"{float(depth_search['minimum_m']):.12g}",
            "--PatchMatchStereo.depth_max", f"{float(depth_search['maximum_m']):.12g}",
        ])
        yield {
            "status": "Dense stereo geometry verified",
            "stage": "build_surface",
            "running": True,
            "run_dir": str(run_dir),
            "log": (
                f"PatchMatch source mode: {source_selection['mode']}; median "
                f"{float(source_selection['median_source_count']):.0f} source views per photo; "
                f"depth search {float(depth_search['minimum_m']):.1f}-"
                f"{float(depth_search['maximum_m']):.1f} m inside the accepted survey volume."
            ),
        }
    yield from _stream(patch_match_command,
        "COLMAP dense stereo (GPU)", run_dir,
        progress_stage="build_surface", stop_event=stop_event)

    registered_images = _model_image_count(Path(model))
    primary_input_type = "geometric" if geom_consistency else "photometric"
    if primary_profile_name is not None and not geom_consistency:
        raise ValueError("A geometric primary fusion profile requires geometric-consistency depths")
    if primary_profile_name is not None and primary_profile_name not in _DENSE_FUSION_PROFILES:
        raise ValueError(f"Unknown dense-fusion profile: {primary_profile_name}")
    primary_strategy = primary_profile_name or (
        "geometric_consistency" if geom_consistency else "standard_photometric"
    )
    primary = dense / f"fused.{primary_strategy}.candidate.ply"
    recovery = dense / "fused.canopy_photometric.candidate.ply"
    selected = dense / "fused.ply"
    evidence_path = Path(run_dir) / "QA" / "dense_fusion.json"
    evidence: dict[str, Any] = {
        "schema": "dronestrata.dense-fusion/v1",
        "status": "running",
        "accepted": False,
        "registered_image_count": registered_images,
        "expected_footprint_area_m2": expected_footprint_area_m2,
        "crop_bounds_xyz": (
            [list(axis) for axis in crop_bounds_xyz]
            if crop_bounds_xyz is not None
            else None
        ),
        "automatic_recovery": {
            "attempted": False,
            "profile": "canopy_tolerant_photometric",
            "reuses_existing_photometric_depth_maps": True,
        },
        "attempts": [],
        "selected_strategy": None,
        "selected_output": None,
    }

    def prepare_output(path: Path) -> None:
        path.unlink(missing_ok=True)
        Path(f"{path}.vis").unlink(missing_ok=True)

    def promote(path: Path) -> None:
        if selected.exists():
            raise FileExistsError(f"Refusing to replace dense fusion selection: {selected}")
        os.replace(path, selected)
        visibility = Path(f"{path}.vis")
        if visibility.exists():
            os.replace(visibility, Path(f"{selected}.vis"))

    primary_attempt: dict[str, Any] = {
        "strategy": primary_strategy,
        "input_type": primary_input_type,
        "canopy_tolerant": False,
        "profile_name": primary_profile_name,
        "profile": (
            dict(_DENSE_FUSION_PROFILES[primary_profile_name])
            if primary_profile_name is not None
            else None
        ),
        "output": str(primary.relative_to(run_dir)),
        "status": "running",
    }
    evidence["attempts"].append(primary_attempt)
    _write_json_atomic(evidence_path, evidence)
    prepare_output(primary)
    try:
        yield from _stream(
            _stereo_fusion_command(
                colmap,
                dense,
                primary,
                input_type=primary_input_type,
                canopy_tolerant=False,
                profile_name=primary_profile_name,
            ),
            "COLMAP fusion",
            run_dir,
            progress_stage="build_surface",
            stop_event=stop_event,
        )
    except (EngineCancelled, MemorySafetyStop):
        primary_attempt["status"] = "stopped"
        evidence["status"] = "stopped"
        _write_json_atomic(evidence_path, evidence)
        raise
    except ExternalProcessFailure as exc:
        primary_attempt.update({
            "status": "command_failed",
            "error": str(exc),
            "process_failure": {
                "stage": exc.stage,
                "exit_code": exc.exit_code,
                "command": list(exc.command),
                "output_tail": list(exc.output_tail),
                "process_log_path": str(exc.process_log) if exc.process_log else None,
            },
        })
    except RuntimeError as exc:
        primary_attempt.update({"status": "command_failed", "error": str(exc)})
    else:
        primary_audit = _audit_dense_fusion_candidate(
            primary,
            registered_images=registered_images,
            expected_footprint_area_m2=expected_footprint_area_m2,
            crop_bounds_xyz=crop_bounds_xyz,
        )
        primary_attempt.update({"status": primary_audit["status"], "audit": primary_audit})
    _write_json_atomic(evidence_path, evidence)

    primary_audit = primary_attempt.get("audit") or {}
    if primary_audit.get("accepted"):
        promote(primary)
        evidence.update({
            "status": "passed",
            "accepted": True,
            "selected_strategy": primary_strategy,
            "selected_output": str(selected.relative_to(run_dir)),
            "selected_point_count": primary_audit.get("point_count"),
            "comparison": {"recovery_required": False},
        })
        _write_json_atomic(evidence_path, evidence)
        return selected

    trigger_codes = list(primary_audit.get("reason_codes") or [])
    if primary_attempt["status"] == "command_failed":
        trigger_codes = ["primary_fusion_command_failed"]
    evidence["automatic_recovery"].update({
        "attempted": True,
        "trigger_codes": trigger_codes,
        "trigger_point_count": primary_audit.get("point_count"),
    })
    evidence["status"] = "recovering"
    _write_json_atomic(evidence_path, evidence)
    yield {
        "status": "Recovering dense forest surface",
        "stage": "build_surface",
        "running": True,
        "run_dir": str(run_dir),
        "log": (
            "The first fusion was too sparse for a trustworthy DSM; retrying the existing "
            "photometric depth maps with a bounded canopy-tolerant consensus profile."
        ),
    }

    recovery_attempt: dict[str, Any] = {
        "strategy": "canopy_tolerant_photometric",
        "input_type": "photometric",
        "canopy_tolerant": True,
        "profile": {
            "min_num_pixels": 2,
            "max_reproj_error_px": 4.0,
            "max_depth_error": 0.05,
            "max_normal_error_deg": 30.0,
        },
        "output": str(recovery.relative_to(run_dir)),
        "status": "running",
    }
    evidence["attempts"].append(recovery_attempt)
    _write_json_atomic(evidence_path, evidence)
    prepare_output(recovery)
    try:
        yield from _stream(
            _stereo_fusion_command(
                colmap,
                dense,
                recovery,
                input_type="photometric",
                canopy_tolerant=True,
            ),
            "COLMAP canopy-tolerant fusion recovery",
            run_dir,
            progress_stage="build_surface",
            stop_event=stop_event,
        )
    except (EngineCancelled, MemorySafetyStop):
        recovery_attempt["status"] = "stopped"
        evidence["status"] = "stopped"
        _write_json_atomic(evidence_path, evidence)
        raise
    except ExternalProcessFailure as exc:
        recovery_attempt.update({
            "status": "command_failed",
            "error": str(exc),
            "process_failure": {
                "stage": exc.stage,
                "exit_code": exc.exit_code,
                "command": list(exc.command),
                "output_tail": list(exc.output_tail),
                "process_log_path": str(exc.process_log) if exc.process_log else None,
            },
        })
    except RuntimeError as exc:
        recovery_attempt.update({"status": "command_failed", "error": str(exc)})
    else:
        recovery_audit = _audit_dense_fusion_candidate(
            recovery,
            registered_images=registered_images,
            expected_footprint_area_m2=expected_footprint_area_m2,
            crop_bounds_xyz=crop_bounds_xyz,
        )
        recovery_attempt.update({"status": recovery_audit["status"], "audit": recovery_audit})

    recovery_audit = recovery_attempt.get("audit") or {}
    primary_points = primary_audit.get("point_count")
    recovery_points = recovery_audit.get("point_count")
    evidence["comparison"] = {
        "primary_point_count": primary_points,
        "recovery_point_count": recovery_points,
        "recovery_point_count_multiplier": (
            recovery_points / primary_points
            if isinstance(primary_points, int) and primary_points > 0
            and isinstance(recovery_points, int)
            else None
        ),
        "recovery_required": True,
    }
    if recovery_audit.get("accepted"):
        promote(recovery)
        evidence.update({
            "status": "passed",
            "accepted": True,
            "selected_strategy": "canopy_tolerant_photometric",
            "selected_output": str(selected.relative_to(run_dir)),
            "selected_point_count": recovery_points,
        })
        _write_json_atomic(evidence_path, evidence)
        yield {
            "status": "Dense forest surface recovered",
            "stage": "build_surface",
            "running": True,
            "run_dir": str(run_dir),
            "log": (
                f"Canopy-tolerant fusion passed structural QA with {recovery_points:,} points; "
                "the sparse first candidate remains available in run evidence."
            ),
        }
        return selected

    failure = {
        "code": "dense_fusion_structurally_inadequate",
        "message": (
            "Both the requested dense-fusion strategy and the bounded canopy recovery "
            "were too sparse to support a trustworthy DSM."
        ),
        "overrideable": False,
        "primary_point_count": primary_points,
        "recovery_point_count": recovery_points,
    }
    evidence.update({"status": "rejected", "accepted": False, "failure": failure})
    _write_json_atomic(evidence_path, evidence)
    summary = (
        "Dense reconstruction rejected [dense_fusion_structurally_inadequate]: "
        f"primary={primary_points if primary_points is not None else 'unavailable'} points, "
        f"canopy recovery={recovery_points if recovery_points is not None else 'unavailable'} points. "
        "No sparse cloud was accepted for DSM generation."
    )
    raise PipelineStageFailure({
        "schema": "dronestrata.pipeline-failure/v1",
        "status": "rejected",
        "category": "quality_preflight",
        "code": "dense_fusion_structurally_inadequate",
        "stage": "build_surface",
        "summary": summary,
        "message": summary,
        "retryable": True,
        "overrideable": False,
        "evidence": {
            "primary_point_count": primary_points,
            "recovery_point_count": recovery_points,
            "dense_fusion_report": str(evidence_path),
            "process_failures": [
                attempt["process_failure"]
                for attempt in evidence["attempts"]
                if attempt.get("process_failure")
            ],
        },
        "actions": [
            {"code": "adjust_dense_settings", "label": "Review dense settings"},
            {"code": "retry", "label": "Retry build"},
        ],
    })


def _dense_crop_contract(
    model_txt: Path,
    georef_manifest: Path | None,
) -> dict[str, Any]:
    """Derive conservative local XYZ limits from GPS and robust sparse support."""
    points: list[tuple[float, float, float]] = []
    try:
        lines = (model_txt / "points3D.txt").read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"Could not read sparse controls for dense-cloud cropping: {exc}") from exc
    for line in lines:
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            coordinate = tuple(float(value) for value in fields[1:4])
        except ValueError:
            continue
        if all(math.isfinite(value) for value in coordinate):
            points.append(coordinate)
    if len(points) < 100:
        raise RuntimeError("Sparse model has too few finite 3D points to bound dense-cloud outliers")
    xyz = np.asarray(points, dtype=np.float64)
    sparse_x_low, sparse_x_high = np.percentile(xyz[:, 0], [0.5, 99.5])
    sparse_y_low, sparse_y_high = np.percentile(xyz[:, 1], [0.5, 99.5])
    sparse_horizontal_span = max(
        float(sparse_x_high - sparse_x_low),
        float(sparse_y_high - sparse_y_low),
    )
    sparse_horizontal_padding_m = max(10.0, 0.02 * sparse_horizontal_span)
    sparse_support_bounds = {
        "x": [
            float(sparse_x_low - sparse_horizontal_padding_m),
            float(sparse_x_high + sparse_horizontal_padding_m),
        ],
        "y": [
            float(sparse_y_low - sparse_horizontal_padding_m),
            float(sparse_y_high + sparse_horizontal_padding_m),
        ],
    }
    source = "robust_sparse_support"
    horizontal_padding_m: float
    if georef_manifest is not None:
        try:
            manifest = json.loads(Path(georef_manifest).read_text(encoding="utf-8"))
            if (
                manifest.get("schema") != "dronestrata.georeference/v1"
                or manifest.get("status") != "accepted"
                or manifest.get("ok") is not True
            ):
                raise ValueError("manifest is not an accepted dronestrata.georeference/v1 result")
            anchor = manifest["anchor"]
            footprint = [float(value) for value in manifest["projected_gps_footprint"]]
            anchor_x = float(anchor["x"])
            anchor_y = float(anchor["y"])
            accuracy = float(manifest.get("expected_horizontal_accuracy_m") or 0.0)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Georeference manifest cannot bound the dense cloud: {exc}") from exc
        if len(footprint) != 4 or not all(math.isfinite(value) for value in footprint):
            raise RuntimeError("Georeference footprint contains invalid coordinates")
        local_x = (footprint[0] - anchor_x, footprint[2] - anchor_x)
        local_y = (footprint[1] - anchor_y, footprint[3] - anchor_y)
        footprint_span = max(local_x[1] - local_x[0], local_y[1] - local_y[0])
        horizontal_padding_m = max(30.0, 4.0 * max(0.0, accuracy), 0.05 * footprint_span)
        gps_x_min, gps_x_max = local_x[0] - horizontal_padding_m, local_x[1] + horizontal_padding_m
        gps_y_min, gps_y_max = local_y[0] - horizontal_padding_m, local_y[1] + horizontal_padding_m
        x_min = min(gps_x_min, sparse_support_bounds["x"][0])
        x_max = max(gps_x_max, sparse_support_bounds["x"][1])
        y_min = min(gps_y_min, sparse_support_bounds["y"][0])
        y_max = max(gps_y_max, sparse_support_bounds["y"][1])
        source = "gps_footprint_union_robust_sparse_support"
    else:
        horizontal_padding_m = max(30.0, 0.08 * sparse_horizontal_span)
        x_min, x_max = sparse_x_low - horizontal_padding_m, sparse_x_high + horizontal_padding_m
        y_min, y_max = sparse_y_low - horizontal_padding_m, sparse_y_high + horizontal_padding_m
    inside_xy = (
        (xyz[:, 0] >= x_min) & (xyz[:, 0] <= x_max)
        & (xyz[:, 1] >= y_min) & (xyz[:, 1] <= y_max)
    )
    sparse_z = xyz[inside_xy, 2]
    if sparse_z.size < 100:
        raise RuntimeError("GPS footprint and sparse reconstruction do not share enough 3D support")
    z_center = float(np.median(sparse_z))
    z_mad = float(np.median(np.abs(sparse_z - z_center)))
    vertical_half_span = max(30.0, 8.0 * max(z_mad, 1e-3))
    z_min, z_max = z_center - vertical_half_span, z_center + vertical_half_span
    values = (x_min, x_max, y_min, y_max, z_min, z_max)
    if not all(math.isfinite(value) for value in values) or x_max <= x_min or y_max <= y_min or z_max <= z_min:
        raise RuntimeError("Dense-cloud crop limits are invalid")
    return {
        "schema": "dronestrata.dense-crop/v1",
        "status": "passed",
        "source": source,
        "bounds_local": {
            "x": [x_min, x_max],
            "y": [y_min, y_max],
            "z": [z_min, z_max],
        },
        "pdal_bounds": f"([{x_min:.12g},{x_max:.12g}],[{y_min:.12g},{y_max:.12g}],[{z_min:.12g},{z_max:.12g}])",
        "horizontal_padding_m": horizontal_padding_m,
        "sparse_horizontal_padding_m": sparse_horizontal_padding_m,
        "sparse_robust_bounds_local": sparse_support_bounds,
        "vertical_center_m": z_center,
        "vertical_mad_m": z_mad,
        "vertical_half_span_m": vertical_half_span,
        "sparse_point_count": int(xyz.shape[0]),
        "sparse_points_inside_xy": int(sparse_z.size),
    }


def _rasterize(
    fused,
    ortho,
    run_dir,
    resolution_m,
    baseline=None,
    *,
    stop_event=None,
    source_manifest: Path | None = None,
    georef_manifest: Path | None = None,
    dsm_out: Path | None = None,
    qa_overrides: Mapping[str, object] | None = None,
    prepared_model_txt: Path | None = None,
    prepared_crop_contract: Mapping[str, Any] | None = None,
    dsm_fill_distance_m: float | None = None,
    post_dense_resume: bool = False,
    surface_recovery_attempted: bool = False,
    surface_recovery_workspace: Path | None = None,
    blend: str = "wta-consensus",
):
    """TRUE orthorectification: DSM surface + per-image projection + blended mosaic.

    The dense point cloud is used ONLY to build the DSM surface. The orthophoto
    itself is made by projecting every output ground cell into each source image
    and blending the sampled RGB (see orthorectify.py) — never by rasterizing
    points, which produced a sparse 'patch cloud' with nodata holes instead of a
    continuous mosaic. orthorectify.py also enforces validation gates (coverage,
    fragmentation) and fails the build rather than shipping a patchy product.
    """
    if dsm_fill_distance_m is not None:
        dsm_fill_distance_m = float(dsm_fill_distance_m)
        if not math.isfinite(dsm_fill_distance_m) or not 0.1 <= dsm_fill_distance_m <= 50.0:
            raise ValueError("Explicit DSM fill distance must be finite and between 0.1 and 50 metres")
    pdal = str(COLMAP_ENV / "bin" / "pdal")
    colmap = str(COLMAP_ENV / "bin" / "colmap")
    dense = fused.parent
    clean = dense / "clean.las"
    pipeline = run_dir / "clean.json"

    # Texture comes from the ORIGINAL full-resolution photos with the distorted
    # (SIMPLE_RADIAL) geo-aligned model — not the downscaled undistorted copies
    # made for dense stereo, which cost 3-4x texture resolution. Fall back to the
    # undistorted model only if the geo model is missing.
    geo_model = run_dir / "geo"
    if (geo_model / "images.bin").exists():
        model_src, images_src = geo_model, run_dir / "images"
    else:
        model_src, images_src = dense / "sparse", dense / "images"
    model_txt = Path(prepared_model_txt) if prepared_model_txt is not None else run_dir / "model_txt"
    if prepared_model_txt is None:
        yield from _export_model_text(
            colmap,
            model_src,
            model_txt,
            run_dir,
            stop_event=stop_event,
            progress_stage="build_surface",
            stage="Exporting camera model",
        )
    elif not (model_txt / "cameras.txt").is_file() or not (model_txt / "images.txt").is_file():
        raise RuntimeError("Prepared camera model is incomplete")
    crop_contract = (
        dict(prepared_crop_contract)
        if prepared_crop_contract is not None
        else _dense_crop_contract(model_txt, georef_manifest)
    )
    if not str(crop_contract.get("pdal_bounds") or "").strip():
        raise RuntimeError("Dense-cloud crop contract has no PDAL bounds")
    _write_json_atomic(run_dir / "QA" / "dense_crop.json", crop_contract)
    pipeline_steps: list[dict[str, Any]] = [
        {"type": "readers.ply", "filename": str(fused)},
        {"type": "filters.crop", "bounds": crop_contract["pdal_bounds"]},
        {"type": "filters.outlier", "method": "statistical", "mean_k": 12, "multiplier": 2.0},
        {"type": "filters.range", "limits": "Classification![7:7]"},
        {"type": "writers.las", "filename": str(clean), "extra_dims": "all"},
    ]
    _write_text_atomic(pipeline, json.dumps({"pipeline": pipeline_steps}, indent=2) + "\n")
    yield {
        "status": "Bounding dense surface",
        "stage": "build_surface",
        "running": True,
        "run_dir": str(run_dir),
        **({
            "completed_units": 0,
            "total_units": 4,
            "unit": "surface steps",
            "current_item": "Cleaning point cloud",
            "subphase": "resume_surface_filtering",
        } if post_dense_resume else {}),
        "log": (
            "Removing far-field depth outliers outside the GPS survey footprint and "
            "robust sparse elevation envelope before DSM creation."
        ),
    }
    yield from _stream(
        _env_run(pdal, "pipeline", str(pipeline)),
        "Cleaning point cloud",
        run_dir,
        progress_stage="build_surface",
        stop_event=stop_event,
    )
    yield {
        "status": "Validating usable dense surface",
        "stage": "build_surface",
        "running": True,
        "run_dir": str(run_dir),
        **({
            "completed_units": 1,
            "total_units": 4,
            "unit": "surface steps",
            "current_item": "Validating filtered dense surface",
            "subphase": "resume_surface_validation",
        } if post_dense_resume else {}),
        "log": "Checking the exact cropped and outlier-filtered point count before DSM creation.",
    }
    _validate_filtered_dense_surface(pdal, clean, run_dir)

    # Surface for orthorectification (canopy-top max-Z; holes are filled to a
    # continuous surface inside orthorectify.py). Native detail uses only
    # measured cells here: on the July 2026 LiDAR audit, the old two-cell PDAL
    # fallback had 6.60 m bias-removed p90 error versus 1.49 m for direct
    # fused-point cells. The accepted 6.6 cm workflow retains its historical
    # window; downstream evidence rasters distinguish the two origins.
    dsm_cell_m = _dsm_cell_size_m(resolution_m)
    dsm_window_size = _dsm_neighborhood_window_size(resolution_m)
    dsm_raw = run_dir / "dsm_raw.tif"
    if post_dense_resume:
        yield {
            "status": "Building DSM surface",
            "stage": "build_surface",
            "running": True,
            "run_dir": str(run_dir),
            "completed_units": 2,
            "total_units": 4,
            "unit": "surface steps",
            "current_item": "Building DSM surface",
            "subphase": "resume_surface_dsm",
            "log": "Rasterizing the filtered canopy surface into the DSM used for orthorectification.",
        }
    yield from _stream(_env_run(pdal, "translate", str(clean), str(dsm_raw),
        "--writers.gdal.dimension=Z", "--writers.gdal.output_type=max",
        f"--writers.gdal.resolution={dsm_cell_m:g}",
        f"--writers.gdal.window_size={dsm_window_size}"),
        "Building DSM surface", run_dir,
        progress_stage="build_surface", stop_event=stop_event)

    # Per-cell evidence for calibrated uncertainty.  The zero-window count
    # raster separates cells containing fused points from values introduced by
    # the max-Z writer's two-cell neighborhood fallback; orthorectification
    # uses that distinction in support provenance and confidence.
    for statistic, artifact in (("stdev", "dsm_raw_stdev.tif"), ("count", "dsm_raw_count.tif")):
        try:
            yield from _stream(_env_run(pdal, "translate", str(clean), str(run_dir / artifact),
                "--writers.gdal.dimension=Z", f"--writers.gdal.output_type={statistic}",
                f"--writers.gdal.resolution={dsm_cell_m:g}", "--writers.gdal.window_size=0"),
                "Recording surface-evidence statistics", run_dir,
                progress_stage="build_surface", stop_event=stop_event)
        except ExternalProcessFailure as exc:
            yield {
                "status": "Surface-evidence statistics unavailable",
                "stage": "build_surface",
                "running": True,
                "run_dir": str(run_dir),
                "log": f"Optional {statistic} evidence raster was not produced: {exc}",
            }

    # Tie-point / reprojection diagnostics for the debug bundle.
    if post_dense_resume:
        yield {
            "status": "Checking surface diagnostics",
            "stage": "build_surface",
            "running": True,
            "run_dir": str(run_dir),
            "completed_units": 3,
            "total_units": 4,
            "unit": "surface steps",
            "current_item": "Checking surface diagnostics",
            "subphase": "resume_surface_diagnostics",
            "log": "The filtered DSM is ready; recording camera-model diagnostics before rendering.",
        }
    try:
        yield from _stream(_env_run(colmap, "model_analyzer", "--path", str(model_src)),
                           "Model QA (reprojection stats)", run_dir,
                           progress_stage="build_surface", stop_event=stop_event)
    except (EngineCancelled, MemorySafetyStop, DatabaseIsolationError):
        raise
    except (RuntimeError, OSError):
        pass  # diagnostics only — never block the build
    if post_dense_resume:
        yield {
            "status": "DSM ready for orthorectification",
            "stage": "build_surface",
            "running": True,
            "run_dir": str(run_dir),
            "completed_units": 4,
            "total_units": 4,
            "unit": "surface steps",
            "current_item": "DSM ready",
            "subphase": "resume_surface_ready",
            "log": "Dense-cloud filtering, validation, DSM rasterization, and diagnostics are complete.",
        }

    script = Path(__file__).resolve().parent / "orthorectify.py"
    dsm_out = dsm_out or (run_dir / "dsm.tif")
    # When a locked baseline exists, gate the exact hotspot windows it recorded
    # (its worst displacement vectors) so a rebuild cannot pass on global
    # averages while regressing known artifact sites.
    crops = ""
    baseline_is_contract = False
    if baseline is not None and Path(baseline).is_file():
        try:
            import json as _json

            baseline_doc = _json.loads(Path(baseline).read_text())
            baseline_is_contract = baseline_doc.get("schema") == "dronestrata.product-contract/v1"
            bstats = (baseline_doc.get("qa") or {}).get("metrics") if baseline_is_contract else baseline_doc
            bstats = bstats or {}
            bw, bh = bstats.get("canvas_px") or [0, 0]
            vecs = sorted(bstats.get("displacement_vectors") or [], key=lambda v: -v.get("mag_m", 0))[:6]
            if bw and bh:
                crops = ";".join(f"{v['x_px'] / bw:.4f},{v['y_px'] / bh:.4f}" for v in vecs)
        except Exception:
            crops = ""
    ortho_command = _env_run(
        "python", "-u", str(script),
        "--model-dir", str(model_txt), "--images-dir", str(images_src),
        "--dsm", str(dsm_raw), "--out-ortho", str(ortho), "--out-dsm", str(dsm_out),
        "--resolution", str(resolution_m), "--blend", str(blend),
        "--publish-footprint", _publication_footprint_policy(resolution_m),
        "--consensus-risk-adapt",
        *(["--source-manifest", str(source_manifest)] if source_manifest else []),
        *(["--georef-manifest", str(georef_manifest)] if georef_manifest else []),
        *(["--qa-overrides", json.dumps(dict(qa_overrides or {}), separators=(",", ":"))] if qa_overrides else []),
        *(["--check-crops", crops] if crops else []),
        *(
            ["--dsm-fill-distance-m", f"{dsm_fill_distance_m:g}"]
            if dsm_fill_distance_m is not None else []
        ),
        "--debug-dir", str(run_dir / "ortho_debug"),
    )
    try:
        yield from _stream(
            ortho_command,
            "Orthorectifying (seamline mosaic)",
            run_dir,
            progress_stage="build_orthomosaic",
            stop_event=stop_event,
        )
    except ExternalProcessFailure as exc:
        failure = _orthorectify_failure_from_sidecar(
            run_dir / "ortho_debug" / "stage_result.json",
            exc,
        )
        if (
            failure is not None
            and str(failure.get("code") or "") == "ortho.dsm_support"
            and not surface_recovery_attempted
        ):
            recovered = yield from _surface_support_recovery(
                Path(fused),
                run_dir=Path(run_dir),
                recovery_workspace=surface_recovery_workspace,
                registered_images=_model_image_count(Path(model_src)),
                crop_bounds_xyz=(
                    tuple(tuple(float(value) for value in crop_contract["bounds_local"][axis]) for axis in ("x", "y", "z"))
                    if isinstance(crop_contract.get("bounds_local"), Mapping)
                    else None
                ),
                stop_event=stop_event,
            )
            if recovered is not None:
                yield {
                    "status": "Validating recovered surface",
                    "stage": "build_surface",
                    "running": True,
                    "run_dir": str(run_dir),
                    "completed_units": 1,
                    "total_units": 4,
                    "unit": "recovery steps",
                    "current_item": "Filtering recovered surface",
                    "subphase": "surface_recovery_validation",
                    "log": (
                        "Saved camera geometry and depth maps were reused. DroneStrata is now "
                        "rechecking spatial support before any expensive mosaic render."
                    ),
                }
                yield from _rasterize(
                    recovered,
                    ortho,
                    run_dir,
                    resolution_m,
                    baseline,
                    stop_event=stop_event,
                    source_manifest=source_manifest,
                    georef_manifest=georef_manifest,
                    dsm_out=dsm_out,
                    qa_overrides=qa_overrides,
                    prepared_model_txt=model_txt,
                    prepared_crop_contract=crop_contract,
                    dsm_fill_distance_m=dsm_fill_distance_m,
                    post_dense_resume=post_dense_resume,
                    surface_recovery_attempted=True,
                    surface_recovery_workspace=surface_recovery_workspace,
                )
                yield from _refresh_global_surface_after_recovery(
                    recovered,
                    run_dir=Path(run_dir),
                    georef_manifest=Path(georef_manifest) if georef_manifest is not None else None,
                    source_manifest=Path(source_manifest) if source_manifest is not None else None,
                    crop_contract=crop_contract,
                    registered_images=_model_image_count(Path(model_src)),
                    stop_event=stop_event,
                )
                _record_surface_recovery_product_qa(Path(run_dir))
                return
        if failure is not None:
            failure = _enrich_surface_support_failure(Path(run_dir), failure)
            _write_json_atomic(run_dir / "ortho_debug" / "pipeline_failure.json", failure)
            raise PipelineStageFailure(failure) from exc
        raise

    if dsm_fill_distance_m is None:
        yield from _bounded_orthorectify_coverage_retry(
            ortho_command=ortho_command,
            ortho=Path(ortho),
            dsm=Path(dsm_out),
            run_dir=Path(run_dir),
            stop_event=stop_event,
        )

    # Regression gate: when a locked baseline exists for this photoset (or the
    # DRONESTRATA_ORTHO_BASELINE override is set), reject any output whose coverage,
    # sharpness, radiometry, seam visibility or misregistration regressed.
    if baseline is not None and Path(baseline).is_file() and not baseline_is_contract:
        import sys as _sys

        baseline_path = Path(baseline)
        candidate_stats_path = run_dir / "ortho_debug" / "stats.json"
        regression_command = [
            _sys.executable,
            "-m",
            "dronestrata.ortho_regression",
            "--baseline",
            str(baseline_path),
            "--candidate",
            str(candidate_stats_path),
        ]
        try:
            yield from _stream(
                regression_command,
                "Regression gate vs locked baseline",
                run_dir,
                progress_stage="build_orthomosaic",
                stop_event=stop_event,
            )
        except ExternalProcessFailure as exc:
            failure = _orthorectify_regression_failure(
                exc,
                baseline_path=baseline_path,
                candidate_stats_path=candidate_stats_path,
                candidate_ortho=Path(ortho),
                candidate_dsm=Path(dsm_out),
                run_dir=run_dir,
            )
            if failure is not None:
                raise PipelineStageFailure(failure) from exc
            raise
    yield {
        "status": "Orthophoto rasterized",
        "stage": "build_orthomosaic",
        "running": True,
        "run_dir": str(run_dir),
        "log": f"Wrote {ortho}",
    }
