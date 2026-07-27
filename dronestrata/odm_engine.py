# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenDroneMap fallback map-build engine.

The bundled MicMac stack is dronestrata's primary engine, but it cannot reconstruct
every survey (weak/repetitive vegetation networks in particular). When ODM is
available on the host — a native `odm`/`opendm` entrypoint, or the
`opendronemap/odm` image under Docker/Podman — this module drives it to produce a
georeferenced orthomosaic from a GPS-tagged image folder.

ODM is never bundled (it needs a container runtime or a heavy native build with
root); it is only used if `dependency_doctor.detect_odm()` finds it. Everything is
streamed so the caller can surface progress the same way as the MicMac engine.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from .dependency_doctor import detect_odm
from .paths import MANAGED_TOOLS_ROOT
from .process_guard import (
    CONTAINER_MANAGED_LABEL,
    CONTAINER_RUN_LABEL,
    MEMORY_GUARD_EXIT_CODE,
    ManagedContainerCleanup,
    ProcessMemorySafetyStop,
    cleanup_managed_container,
    external_process_memory_guard_kwargs,
    guarded_popen,
    terminate_guarded_process,
)
from .product_contract import ProductValidationCancelled

# ODM writes the georeferenced mosaic here, relative to the project directory.
ODM_ORTHO_RELPATH = Path("odm_orthophoto") / "odm_orthophoto.tif"
ODM_DSM_RELPATH = Path("odm_dem") / "dsm.tif"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
RESTART_SUPPORT = {
    "supported": False,
    "mode": "retry_new_run",
    "reason": "ODM rerun stages are not enabled until input and option checkpoints are content-addressed; retry preserves the prior run.",
}
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_EVENTS: dict[str, threading.Event] = {}
_ODM_PROGRESS_ORDER = (
    "prepare_dataset",
    "match_photos",
    "solve_cameras",
    "georeference",
    "build_surface",
    "build_orthomosaic",
    "inspect_outputs",
)
_ODM_PROGRESS_INDEX = {stage: index for index, stage in enumerate(_ODM_PROGRESS_ORDER)}


def _odm_progress_stage(line: str, current_stage: str) -> str:
    """Translate ODM's unstructured phase log into a monotonic workflow stage."""

    if current_stage not in _ODM_PROGRESS_INDEX:
        raise ValueError(f"Unknown canonical ODM progress stage: {current_stage!r}")
    text = line.casefold().replace("-", "_")
    candidate = current_stage
    if any(token in text for token in (
        "odm_orthophoto",
        "orthophoto stage",
        "orthophoto generation",
        "odm_orthophoto.tif",
    )):
        candidate = "build_orthomosaic"
    elif any(token in text for token in (
        "odm_dem",
        "dem stage",
        "odm_filterpoints",
        "odm_meshing",
        "mvs_texturing",
        "openmvs",
        "dense point cloud",
    )):
        candidate = "build_surface"
    elif any(token in text for token in (
        "odm_georeferencing",
        "georeferencing stage",
        "georeferenced model",
    )):
        candidate = "georeference"
    elif any(token in text for token in (
        "reconstruct.py",
        "reconstruction stage",
        "bundle adjustment",
        "reconstructing",
    )):
        candidate = "solve_cameras"
    elif any(token in text for token in (
        "opensfm",
        "detect_features",
        "match_features",
        "create_tracks",
        "feature matching",
    )):
        candidate = "match_photos"
    if _ODM_PROGRESS_INDEX[candidate] < _ODM_PROGRESS_INDEX[current_stage]:
        return current_stage
    return candidate


class EngineCancelled(RuntimeError):
    pass


def odm_available() -> bool:
    return detect_odm() is not None


def restart_support() -> dict[str, object]:
    return dict(RESTART_SUPPORT)


def cancel_active_run(output_root: str | Path | None = None) -> bool:
    key = str(Path(output_root).expanduser().resolve(strict=False)) if output_root else None
    with _ACTIVE_LOCK:
        events = [event for path, event in _ACTIVE_EVENTS.items() if key is None or path == key]
    for event in events:
        event.set()
    return bool(events)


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


def _stop_odm_container(project: Path, runtime: Mapping[str, Any] | None) -> None:
    if not runtime or runtime.get("kind") != "container":
        return
    executable = str(runtime.get("runtime") or "")
    if not executable:
        return
    try:
        cleanup_managed_container(
            ManagedContainerCleanup(
                runtime=executable,
                cidfile=project / ".odm-container.cid",
                run_id=project.name,
            )
        )
    except (OSError, ValueError):
        pass


def _safe_run_id(value: str | None) -> str:
    if value:
        clean = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
        if clean:
            return clean[:80]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"odm_{stamp}_{uuid.uuid4().hex[:8]}"


def _override_enabled(overrides: Mapping[str, object] | None, code: str) -> bool:
    value = (overrides or {}).get(code)
    if value is None:
        value = (overrides or {}).get("*")
    return value is True or (isinstance(value, str) and value.lower() in {"1", "true", "yes"})


def _gdal_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for bundled in (
        MANAGED_TOOLS_ROOT / "env" / "bin" / name,
        MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / name,
        MANAGED_TOOLS_ROOT / "env_micmac_build" / "bin" / name,
    ):
        if bundled.is_file():
            return str(bundled)
    return None


def _qa_python() -> str | None:
    for candidate in (
        MANAGED_TOOLS_ROOT / "env" / "bin" / "python",
        MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / "python",
        MANAGED_TOOLS_ROOT / "env_micmac_build" / "bin" / "python",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _odm_registration_evidence(project: Path, fallback: int) -> tuple[int, str, bool]:
    for path in (
        project / "odm_report" / "shots.geojson",
        project / "odm_georeferencing" / "odm_georeferenced_model.geojson",
    ):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        features = document.get("features")
        if isinstance(features, list) and features:
            return len(features), path.relative_to(project).as_posix(), True
    for path in (
        project / "opensfm" / "reconstruction.json",
        project / "opensfm" / "reconstruction.topocentric.json",
    ):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        reconstructions = document if isinstance(document, list) else [document]
        shot_names: set[str] = set()
        for reconstruction in reconstructions:
            if isinstance(reconstruction, Mapping) and isinstance(reconstruction.get("shots"), Mapping):
                shot_names.update(str(name) for name in reconstruction["shots"])
        if shot_names:
            return len(shot_names), path.relative_to(project).as_posix(), True
    return fallback, "input-count fallback (ODM registration report unavailable)", False


def _odm_images_contributing(project: Path, fallback: int) -> int:
    """Backward-compatible count helper used by existing callers/tests."""

    return _odm_registration_evidence(project, fallback)[0]


def _run_raster_qa(
    ortho: Path,
    project: Path,
    *,
    images_contributing: int,
    stop_event: threading.Event,
) -> Path:
    python = _qa_python()
    if python is None:
        raise RuntimeError("Managed GDAL/NumPy Python is unavailable for ODM product QA")
    from . import raster_qa

    output = project / "QA" / "ortho_stats.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    _run_quiet_checked(
        [
            python,
            str(Path(raster_qa.__file__).resolve()),
            "--ortho", str(ortho),
            "--images-contributing", str(images_contributing),
            "--overlap-root", str(project),
            "--max-size", "1536",
            "--out", str(output),
        ],
        stop_event,
    )
    return output


def _run_quiet_checked(
    cmd: list[str],
    stop_event: threading.Event,
    *,
    stage: str = "ODM post-processing",
) -> None:
    popen_kwargs: dict[str, Any] = {} if os.name != "nt" else {
        "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    }
    proc = guarded_popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        **external_process_memory_guard_kwargs(),
        **popen_kwargs,
    )
    tail: deque[str] = deque(maxlen=30)

    def drain() -> None:
        if proc.stdout is None:
            return
        for line in iter(proc.stdout.readline, ""):
            if line.strip():
                tail.append(line.rstrip())

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    while proc.poll() is None:
        if stop_event.wait(0.25):
            _terminate_process_group(proc)
            reader.join(timeout=2)
            raise EngineCancelled(f"Cancelled: {' '.join(cmd[:2])}")
    reader.join(timeout=2)
    if proc.returncode:
        detail = "\n".join(tail)
        if proc.returncode == MEMORY_GUARD_EXIT_CODE:
            raise ProcessMemorySafetyStop.from_output(stage, tuple(tail))
        raise RuntimeError(
            f"Post-processing command exited {proc.returncode}: {' '.join(cmd[:2])}"
            + (f"\n{detail}" if detail else "")
        )


def _normalise_product_rasters(ortho: Path, dsm: Path, stop_event: threading.Event) -> None:
    gdalwarp = _gdal_tool("gdalwarp")
    if gdalwarp:
        output = ortho.with_name(f".{ortho.stem}.rgba-{uuid.uuid4().hex}.tif")
        try:
            _run_quiet_checked(
                [gdalwarp, "-overwrite", "-dstalpha", "-co", "COMPRESS=LZW", "-co", "TILED=YES", str(ortho), str(output)],
                stop_event,
                stage="Normalizing the ODM orthomosaic alpha band",
            )
            os.replace(output, ortho)
        finally:
            output.unlink(missing_ok=True)
    if gdalwarp:
        output = dsm.with_name(f".{dsm.stem}.nodata-{uuid.uuid4().hex}.tif")
        try:
            _run_quiet_checked(
                [gdalwarp, "-overwrite", "-dstnodata", "-9999", "-co", "COMPRESS=LZW", "-co", "TILED=YES", str(dsm), str(output)],
                stop_event,
                stage="Normalizing the ODM DSM NoData metadata",
            )
            os.replace(output, dsm)
        finally:
            output.unlink(missing_ok=True)


def _validate_and_publish(
    ortho: Path,
    dsm: Path,
    project: Path,
    *,
    dataset: Mapping[str, Any],
    qa_overrides: Mapping[str, object] | None,
    require_utm: bool,
    images_contributing: int,
    source_images: int | None = None,
    registration_observed: bool = True,
    registration_method: str | None = None,
    baseline: Path | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    from .product_contract import (
        build_product_contract,
        commit_product_directory,
        gate_against_baseline,
        override_qa_failures,
        quarantine_artifacts,
        write_product_contract,
    )

    metrics: dict[str, Any] = {"images_contributing": images_contributing}
    report_candidates = [
        project / "QA" / "ortho_stats.json",
        project / "odm_report" / "report.json",
        project / "odm_report" / "stats.json",
    ]
    for report_path in report_candidates:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for key in (
            "coverage_within_footprint_union", "coverage_of_canvas", "largest_fragment_fraction",
            "sharpness_laplacian_var", "seam_visibility_ratio", "local_displacement_p90_m",
            "overlap_color_diff_mean", "color_mean_rgb", "color_std_rgb",
        ):
            if key in report:
                metrics[key] = report[key]
        if isinstance(report.get("validation_failures"), list):
            metrics["validation_failures"] = report["validation_failures"]
        if isinstance(report.get("metric_evidence"), Mapping):
            metrics["metric_evidence"] = report["metric_evidence"]
    evidence = dict(metrics.get("metric_evidence") or {})
    evidence["images_contributing"] = {
        "status": "measured" if registration_observed else "estimated",
        "method": registration_method or "ODM reconstruction report",
    }
    metrics["metric_evidence"] = evidence
    qa_failures = [
        dict(failure) for failure in metrics.get("validation_failures") or [] if isinstance(failure, Mapping)
    ]
    if source_images and registration_observed and images_contributing / source_images < 0.8:
        qa_failures.append({
            "code": "partial_registration",
            "message": f"ODM registered {images_contributing}/{source_images} source photos",
            "overrideable": True,
            "context": {"registered_images": images_contributing, "source_images": source_images},
        })
    overrides = {
        str(code): ({"reason": "Explicit operator override", "actor": "user"} if value is True else value)
        for code, value in (qa_overrides or {}).items()
        if value
    }
    contract = build_product_contract(
        engine="odm",
        dataset=dataset,
        ortho=ortho,
        dsm=dsm,
        qa_metrics=metrics,
        qa_failures=qa_failures,
        overrides=overrides,
        run_id=project.name,
        require_utm=require_utm,
        require_dsm_nodata=True,
        stop_event=stop_event,
    )
    if contract["state"] == "accepted":
        contract = gate_against_baseline(contract, baseline, overrides=overrides)
    if _override_enabled(qa_overrides, "*"):
        contract = override_qa_failures(
            contract,
            "*",
            reason="Explicit operator override of unavailable ODM quality metrics",
        )
    contract_path = project / "QA" / "product_contract.json"
    contract_path.parent.mkdir(exist_ok=True)
    if contract["state"] == "accepted":
        products = project / "products"
        temporary = project / f".products-{uuid.uuid4().hex}"
        temporary.mkdir()
        temporary_ortho = temporary / "Orthomosaic.tif"
        temporary_dsm = temporary / "DSM.tif"
        os.replace(ortho, temporary_ortho)
        os.replace(dsm, temporary_dsm)
        published_ortho = products / "Orthomosaic.tif"
        published_dsm = products / "DSM.tif"
        contract["artifacts"]["ortho"]["path"] = str(published_ortho)
        contract["artifacts"]["dsm"]["path"] = str(published_dsm)
        commit_product_directory(temporary, products, contract, contract_path, stop_event=stop_event)
        shutil.rmtree(project / ".staging", ignore_errors=True)
        return contract, published_ortho, published_dsm
    write_product_contract(contract, contract_path)
    quarantine = quarantine_artifacts(
        project / ".staging",
        project / "quarantine",
        reason=f"product-{contract['state']}",
        contract=contract,
    )
    contract["artifacts"]["ortho"]["path"] = str(quarantine / ortho.name)
    contract["artifacts"]["dsm"]["path"] = str(quarantine / dsm.name)
    write_product_contract(contract, contract_path)
    return contract, None, None


def build_odm_command(
    photos_dir: Path,
    project_dir: Path,
    *,
    ortho_resolution_cm: float | None = None,
    container_memory_limit_bytes: int | None = None,
) -> list[str]:
    """Compose the ODM invocation for the detected runtime.

    ODM expects images under <project>/images/. For the container runtime the
    project's PARENT is bind-mounted as /datasets and the project is addressed by
    name, which is how the opendronemap/odm image is designed to be driven.
    """
    found = detect_odm()
    if not found:
        raise RuntimeError("OpenDroneMap is not available on this host.")
    opts: list[str] = ["--orthophoto-png", "false"]
    if ortho_resolution_cm and ortho_resolution_cm > 0:
        # ODM's --orthophoto-resolution is cm/pixel.
        opts += ["--orthophoto-resolution", f"{ortho_resolution_cm:g}"]
    if found["kind"] == "native":
        return [*found["command"], "--project-path", str(project_dir.parent), project_dir.name, *opts]
    # container runtime: bind-mount the datasets root and address the project by name
    datasets_root = project_dir.parent
    resource_options: list[str] = []
    if container_memory_limit_bytes is not None and container_memory_limit_bytes > 0:
        # The heavy ODM process belongs to the runtime daemon, not the attached
        # Docker/Podman CLI process group, so enforce the same ceiling in-container.
        resource_options = [
            "--memory",
            str(int(container_memory_limit_bytes)),
            "--memory-swap",
            str(int(container_memory_limit_bytes)),
        ]
    return [
        *found["command"],
        *resource_options,
        "--label",
        f"{CONTAINER_MANAGED_LABEL}=true",
        "--label",
        f"{CONTAINER_RUN_LABEL}={project_dir.name}",
        "--cidfile",
        str(project_dir / ".odm-container.cid"),
        "-v",
        f"{datasets_root}:/datasets",
        found["image"],
        "--project-path",
        "/datasets",
        project_dir.name,
        *opts,
    ]


def run_odm(
    photos_dir: str | Path,
    output_root: str | Path,
    *,
    ortho_resolution_cm: float | None = None,
    stop_event: threading.Event | None = None,
    qa_overrides: Mapping[str, object] | None = None,
    require_utm: bool = True,
    run_id: str | None = None,
    resume_run_dir: str | Path | None = None,
) -> Iterator[dict]:
    """Run ODM end-to-end. Yields {'status'/'log'/'ortho_path'/...} updates.

    The final update carries ok=True and ortho_path when the orthomosaic exists.
    """
    if resume_run_dir is not None:
        yield {"status": "failed", "stage": "prepare_dataset", "running": False, "ok": False, "restart_support": restart_support(),
               "log": "This ODM integration cannot safely resume an unverified partial run. Retry creates a new run and preserves prior evidence."}
        return
    photos = Path(photos_dir).expanduser().resolve(strict=False)
    if not photos.is_dir():
        yield {"status": "failed", "stage": "prepare_dataset", "running": False, "log": f"Photo folder not found: {photos}", "ok": False}
        return
    found = detect_odm()
    if not found:
        yield {
            "status": "failed",
            "stage": "prepare_dataset",
            "running": False,
            "ok": False,
            "log": "OpenDroneMap is not installed. Install a container runtime and 'docker pull opendronemap/odm', "
            "or run WebODM, then retry with the ODM engine.",
        }
        return

    root = Path(output_root).expanduser().resolve(strict=False)
    root.mkdir(parents=True, exist_ok=True)
    project = root / _safe_run_id(run_id)
    try:
        (project / "images").mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        yield {"status": "failed", "stage": "prepare_dataset", "running": False, "ok": False,
               "log": f"ODM run directory already exists and will not be reused: {project}"}
        return
    event = stop_event or threading.Event()
    if event.is_set():
        yield {"status": "stopped", "stage": "prepare_dataset", "running": False, "ok": False, "run_dir": str(project),
               "restart_support": restart_support(), "log": "ODM build cancelled before launch."}
        return
    project_key = str(project)
    with _ACTIVE_LOCK:
        _ACTIVE_EVENTS[project_key] = event
    # ODM reads images from <project>/images. Hard-link/copy them inside the
    # mounted dataset tree so container runs never receive broken host symlinks.
    linked = 0
    source_images = sorted(item for item in photos.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTS)
    for item in source_images:
        if event.is_set():
            with _ACTIVE_LOCK:
                _ACTIVE_EVENTS.pop(project_key, None)
            yield {"status": "stopped", "stage": "prepare_dataset", "running": False, "ok": False, "run_dir": str(project),
                   "restart_support": restart_support(), "log": "ODM build cancelled while staging photos."}
            return
        dst = project / "images" / item.name
        try:
            os.link(item, dst)
        except OSError:
            shutil.copy2(item, dst)
        linked += 1
    if linked < 2:
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(project_key, None)
        yield {"status": "failed", "stage": "prepare_dataset", "running": False, "ok": False, "log": "ODM needs at least two images."}
        return

    try:
        from .product_contract import fingerprint_dataset

        dataset = fingerprint_dataset(source_images, root=photos)
    except Exception as exc:
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(project_key, None)
        yield {"status": "failed", "stage": "prepare_dataset", "running": False, "ok": False, "run_dir": str(project),
               "log": f"Could not fingerprint the ODM input dataset: {exc}"}
        return
    manifest_path = project / "source_manifest.json"
    manifest_tmp = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex}.tmp")
    manifest_tmp.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    manifest_tmp.chmod(0o600)
    os.replace(manifest_tmp, manifest_path)

    memory_guard_kwargs = external_process_memory_guard_kwargs()
    cmd = build_odm_command(
        photos,
        project,
        ortho_resolution_cm=ortho_resolution_cm,
        container_memory_limit_bytes=(
            memory_guard_kwargs.get("guard_max_group_rss_bytes")
            if found.get("kind") == "container"
            else None
        ),
    )
    current_stage = "prepare_dataset"
    yield {"status": "ODM starting", "stage": current_stage, "running": True, "run_dir": str(project), "log": " ".join(cmd)}
    try:
        popen_kwargs: dict[str, Any] = {} if os.name != "nt" else {
            "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        }
        container_cleanup = None
        if found.get("kind") == "container":
            container_cleanup = ManagedContainerCleanup(
                runtime=str(found.get("runtime") or ""),
                cidfile=project / ".odm-container.cid",
                run_id=project.name,
            )
        proc = guarded_popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            container_cleanup=container_cleanup,
            **memory_guard_kwargs,
            **popen_kwargs,
        )
    except Exception as exc:  # noqa: BLE001
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(project_key, None)
        yield {"status": "failed", "stage": current_stage, "running": False, "ok": False, "log": f"Could not launch ODM: {exc}"}
        return
    assert proc.stdout is not None
    output: queue.Queue[str | None] = queue.Queue(maxsize=2000)
    output_tail: deque[str] = deque(maxlen=30)

    def drain() -> None:
        try:
            for line in iter(proc.stdout.readline, ""):
                stripped = line.rstrip()
                output_tail.append(stripped)
                output.put(stripped)
        finally:
            output.put(None)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    saw_eof = False
    try:
        while not saw_eof or proc.poll() is None:
            if event.is_set():
                _stop_odm_container(project, found)
                _terminate_process_group(proc)
                raise EngineCancelled("ODM build cancelled by operator")
            try:
                line = output.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                saw_eof = True
            elif line:
                current_stage = _odm_progress_stage(line, current_stage)
                yield {"status": "ODM running", "stage": current_stage, "running": True, "run_dir": str(project), "log": line}
        proc.wait()
        reader.join(timeout=2)
    except EngineCancelled as exc:
        yield {"status": "stopped", "stage": current_stage, "running": False, "ok": False, "run_dir": str(project), "log": str(exc)}
        return
    finally:
        if proc.poll() is not None:
            (project / ".odm-container.cid").unlink(missing_ok=True)
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS.pop(project_key, None)
    if proc.returncode == MEMORY_GUARD_EXIT_CODE:
        stopped = ProcessMemorySafetyStop.from_output("OpenDroneMap reconstruction", tuple(output_tail))
        yield {
            "status": "action_required",
            "stage": current_stage,
            "running": False,
            "ok": False,
            "run_dir": str(project),
            "restart_support": restart_support(),
            "failure": stopped.failure_payload(engine="odm"),
            "log": str(stopped),
        }
        return
    ortho = project / ODM_ORTHO_RELPATH
    dsm = project / ODM_DSM_RELPATH
    if proc.returncode == 0 and ortho.is_file() and dsm.is_file():
        current_stage = "build_orthomosaic"
        from .product_contract import fingerprint_dataset

        final_dataset = fingerprint_dataset(project / "images", recursive=False)
        if final_dataset["digest"] != dataset["digest"]:
            staging = project / ".staging"
            staging.mkdir(exist_ok=True)
            shutil.move(str(ortho), str(staging / "Orthomosaic.tif"))
            shutil.move(str(dsm), str(staging / "dsm.tif"))
            from .product_contract import quarantine_artifacts

            quarantine_artifacts(staging, project / "quarantine", reason="dataset-changed-during-run")
            yield {
                "status": "failed",
                "stage": current_stage,
                "running": False,
                "ok": False,
                "run_dir": str(project),
                "restart_support": restart_support(),
                "log": "Source photos changed while ODM was running; outputs were retained only as untrusted engine evidence.",
            }
            return
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS[project_key] = event
        try:
            _normalise_product_rasters(ortho, dsm, event)
        except EngineCancelled as exc:
            with _ACTIVE_LOCK:
                _ACTIVE_EVENTS.pop(project_key, None)
            yield {"status": "stopped", "stage": current_stage, "running": False, "ok": False, "run_dir": str(project),
                   "restart_support": restart_support(), "log": str(exc)}
            return
        except ProcessMemorySafetyStop as exc:
            yield {
                "status": "action_required",
                "stage": current_stage,
                "running": False,
                "ok": False,
                "run_dir": str(project),
                "restart_support": restart_support(),
                "failure": exc.failure_payload(engine="odm"),
                "log": str(exc),
            }
            return
        except RuntimeError as exc:
            yield {"status": "Normalizing output warning", "stage": current_stage, "running": True, "run_dir": str(project),
                   "log": str(exc) + "; the product contract will report any resulting incompatibility."}
        finally:
            with _ACTIVE_LOCK:
                _ACTIVE_EVENTS.pop(project_key, None)
        contributing, registration_method, registration_observed = _odm_registration_evidence(project, linked)
        current_stage = "inspect_outputs"
        yield {
            "status": "ODM product QA",
            "stage": current_stage,
            "running": True,
            "run_dir": str(project),
            "log": f"Measuring raster integrity, coverage, sharpness, seams, and overlap evidence ({contributing}/{linked} registered photos).",
        }
        with _ACTIVE_LOCK:
            _ACTIVE_EVENTS[project_key] = event
        try:
            _run_raster_qa(
                ortho,
                project,
                images_contributing=contributing,
                stop_event=event,
            )
        except EngineCancelled as exc:
            yield {"status": "stopped", "stage": current_stage, "running": False, "ok": False, "run_dir": str(project),
                   "restart_support": restart_support(), "log": str(exc)}
            return
        except ProcessMemorySafetyStop as exc:
            yield {
                "status": "action_required",
                "stage": current_stage,
                "running": False,
                "ok": False,
                "run_dir": str(project),
                "restart_support": restart_support(),
                "failure": exc.failure_payload(engine="odm"),
                "log": str(exc),
            }
            return
        except RuntimeError as exc:
            # Continue to the shared contract.  Missing core evidence rejects and
            # quarantines the candidate instead of losing the engine output.
            yield {"status": "ODM QA warning", "stage": current_stage, "running": True, "run_dir": str(project),
                   "log": f"Shared raster QA could not complete: {exc}"}
        finally:
            with _ACTIVE_LOCK:
                _ACTIVE_EVENTS.pop(project_key, None)
        staging = project / ".staging"
        staging.mkdir()
        ortho_candidate = staging / "Orthomosaic.tif"
        dsm_candidate = staging / "dsm.tif"
        shutil.move(str(ortho), str(ortho_candidate))
        shutil.move(str(dsm), str(dsm_candidate))
        yield {
            "status": "Validating product integrity",
            "stage": current_stage,
            "running": True,
            "run_dir": str(project),
            "log": "Decoding and hashing every orthomosaic and DSM block before atomic publication.",
        }
        try:
            from .colmap_engine import resolve_baseline

            baseline = resolve_baseline(photos, dataset_digest=dataset["digest"])
            product, published_ortho, published_dsm = _validate_and_publish(
                ortho_candidate,
                dsm_candidate,
                project,
                dataset=dataset,
                qa_overrides=qa_overrides,
                require_utm=require_utm,
                images_contributing=contributing,
                source_images=linked,
                registration_observed=registration_observed,
                registration_method=registration_method,
                baseline=baseline,
                stop_event=event,
            )
        except ProductValidationCancelled as exc:
            if staging.is_dir():
                try:
                    from .product_contract import quarantine_artifacts

                    quarantine_artifacts(staging, project / "quarantine", reason="cancelled-during-product-validation")
                except Exception:
                    pass
            yield {
                "status": "stopped",
                "stage": current_stage,
                "running": False,
                "ok": False,
                "run_dir": str(project),
                "restart_support": restart_support(),
                "log": str(exc),
            }
            return
        except Exception as exc:  # noqa: BLE001
            if staging.is_dir():
                try:
                    from .product_contract import quarantine_artifacts

                    quarantine_artifacts(staging, project / "quarantine", reason="product-validation-error")
                except Exception:
                    fallback = project / "quarantine" / f"validation-error-{uuid.uuid4().hex[:8]}"
                    fallback.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(staging), str(fallback))
            yield {
                "status": "failed",
                "stage": current_stage,
                "running": False,
                "ok": False,
                "run_dir": str(project),
                "restart_support": restart_support(),
                "log": f"ODM product validation failed: {exc}",
            }
            return
        accepted = product["state"] == "accepted"
        failures = (product.get("qa") or {}).get("failures") or []
        yield {
            "status": "complete" if accepted else product["state"],
            "stage": current_stage,
            "product_status": product["state"],
            "running": False,
            "ok": accepted,
            "run_dir": str(project),
            "ortho_path": str(published_ortho) if accepted else None,
            "dsm_path": str(published_dsm) if accepted else None,
            "product": product,
            "restart_support": restart_support(),
            "qa_failures": [failure for failure in failures if not failure.get("overridden")],
            "overrideable_failures": [failure for failure in failures if failure.get("overrideable")],
            "log": f"Validated ODM map product: {published_ortho}" if accepted else "ODM output did not satisfy the product contract.",
        }
    else:
        yield {
            "status": "failed",
            "stage": current_stage,
            "running": False,
            "ok": False,
            "run_dir": str(project),
            "restart_support": restart_support(),
            "log": f"ODM exited {proc.returncode} without a complete orthomosaic + DSM pair.",
        }
