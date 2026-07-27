# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learned-sparse front-end: GLUEMAP registration for sparse/low-overlap sets.

Wraps the managed GLUEMAP environment (feedforward backbones inside classical
global SfM) as a recovery-grade sparse solver. Output is a standard COLMAP
model consumed by the unchanged dense/fusion/ortho/QA chain. Every use is
recorded as ``sparse_origin = learned`` and tier-caps the product (S2): the
learned path earns registration where classical matching cannot, it never
earns survey-grade trust.

Licensing: the default backbone is ``facebook/map-anything-apache``
(Apache-2.0 code and weights, the commercially clear configuration).
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..paths import MANAGED_TOOLS_ROOT


LEARNED_SPARSE_SCHEMA = "dronestrata.learned-sparse/v1"
DEFAULT_BACKBONE = "facebook/map-anything-apache"
GLUEMAP_ROOT = MANAGED_TOOLS_ROOT / "gluemap"
GLUEMAP_ENV = MANAGED_TOOLS_ROOT / "env_gluemap"
CUDA_COLMAP = MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / "colmap"
MICROMAMBA = MANAGED_TOOLS_ROOT / "micromamba"

_GIB = 1024**3
_MINIMUM_GUARDED_MEMORY_BYTES = 4 * _GIB
_MINIMUM_WSL_RESERVE_BYTES = 2 * _GIB
_MAXIMUM_WSL_RESERVE_BYTES = 8 * _GIB
_MAXIMUM_GUARDED_SWAP_BYTES = 4 * _GIB
_RESOURCE_ENVIRONMENT_KEYS = (
    "HOME",
    "PATH",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD",
    "MALLOC_ARENA_MAX",
    "MALLOC_TRIM_THRESHOLD_",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "CUDA_MODULE_LOADING",
    "PYTORCH_CUDA_ALLOC_CONF",
    "TOKENIZERS_PARALLELISM",
    "DRONESTRATA_GLUEMAP_CGROUP",
    "DRONESTRATA_GLUEMAP_PHASED_STAR",
    "DRONESTRATA_GLUEMAP_THREADS",
    "DRONESTRATA_GLUEMAP_SIFT_THREADS",
    "DRONESTRATA_GLUEMAP_MAX_NEIGHBORS",
    "DRONESTRATA_MAPANYTHING_MEMORY_EFFICIENT",
    "DRONESTRATA_COLMAP_CUDA_BIN",
)

_REQUIRED_CHECKPOINTS = (
    "dino_salad.ckpt",
    "vggsfm_v2_0_0_track_predictor.bin",
    "checkpoint-dg+visym.pth",
)


def learned_sparse_resource_budget(
    total_memory_bytes: int | None = None,
    available_memory_bytes: int | None = None,
) -> dict[str, Any]:
    """Use all safely available RAM while reserving enough to keep WSL alive.

    The cgroup is a circuit breaker, not a workstation-size performance cap.
    It scales up with larger VMs and accounts for memory already in use before
    the learned-sparse service starts.
    """

    explicit_total = total_memory_bytes is not None
    if total_memory_bytes is None:
        try:
            total_memory_bytes = int(os.sysconf("SC_PHYS_PAGES")) * int(
                os.sysconf("SC_PAGE_SIZE")
            )
        except (OSError, TypeError, ValueError):
            total_memory_bytes = 0
    total = max(0, int(total_memory_bytes))
    if available_memory_bytes is None:
        # Explicit totals are used by tests, planners and remote inventory
        # calls where a live /proc snapshot would be unrelated to that host.
        available_memory_bytes = total
        if not explicit_total:
            try:
                for line in Path("/proc/meminfo").read_text(
                    encoding="utf-8"
                ).splitlines():
                    if line.startswith("MemAvailable:"):
                        available_memory_bytes = int(line.split()[1]) * 1024
                        break
            except (OSError, IndexError, ValueError):
                available_memory_bytes = total
    available = min(total, max(0, int(available_memory_bytes)))
    reserve = min(
        _MAXIMUM_WSL_RESERVE_BYTES,
        max(_MINIMUM_WSL_RESERVE_BYTES, total // 8),
    )
    memory_max = min(
        max(0, total - reserve),
        max(0, available - reserve),
    )
    # The hard cgroup boundary already contains an OOM. Keeping MemoryHigh at
    # that same boundary avoids kernel reclaim throttling valid workloads.
    memory_high = memory_max
    # Swap absorbs brief model-transition peaks, but must not become a second
    # RAM image. The incident's 10.5 GiB swap allowance was exhausted by an
    # invalid 24-way SIFT fan-out and only prolonged severe paging. A bounded
    # burst allowance keeps valid 2.7 GiB model-load peaks recoverable.
    swap_max = (
        min(
            _MAXIMUM_GUARDED_SWAP_BYTES,
            max(_GIB, memory_max // 3),
        )
        if memory_max
        else 0
    )
    return {
        "schema": "dronestrata.learned-sparse-resource-budget/v2",
        "total_memory_bytes": total,
        "available_memory_bytes_at_launch": available,
        "reserved_for_wsl_and_pipeline_bytes": reserve,
        "memory_high_bytes": memory_high,
        "memory_max_bytes": memory_max,
        "memory_swap_max_bytes": swap_max,
        "cpu_quota": "unlimited",
        "gpu_quota": "unlimited",
        "supported": memory_max >= _MINIMUM_GUARDED_MEMORY_BYTES,
    }


def _detected_gpu_memory_bytes() -> int:
    """Largest visible NVIDIA GPU memory, without importing CUDA frameworks."""

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return 0
    try:
        completed = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        values = [
            int(line.strip()) * 1024**2
            for line in completed.stdout.splitlines()
            if line.strip().isdigit()
        ]
        return max(values, default=0)
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def _cuda_colmap_available() -> bool:
    if os.environ.get("DRONESTRATA_DISABLE_CUDA_COLMAP", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return False
    return CUDA_COLMAP.is_file() and os.access(CUDA_COLMAP, os.X_OK)


def learned_sparse_execution_profile(
    *,
    model: str = "map_anything",
    budget: dict[str, Any] | None = None,
    cpu_count: int | None = None,
    gpu_memory_bytes: int | None = None,
    cuda_colmap_available: bool | None = None,
) -> dict[str, Any]:
    """Select throughput settings from usable RAM, CPU cores and GPU VRAM."""

    budget = budget or learned_sparse_resource_budget()
    cores = max(1, int(cpu_count or os.cpu_count() or 1))
    gpu_memory = max(
        0,
        int(
            _detected_gpu_memory_bytes()
            if gpu_memory_bytes is None
            else gpu_memory_bytes
        ),
    )
    gpu_gib = gpu_memory / _GIB
    cuda_sift = gpu_memory > 0 and (
        _cuda_colmap_available()
        if cuda_colmap_available is None
        else bool(cuda_colmap_available)
    )
    if model in {"pi3", "pi3x"}:
        if gpu_gib >= 48:
            inference_batch = 8
        elif gpu_gib >= 24:
            inference_batch = 4
        elif gpu_gib >= 12:
            inference_batch = 2
        else:
            # 8 GB laptop cards cannot hold a second Pi3 activation set once
            # the desktop compositor's own VRAM is accounted for: batch 2 there
            # fails with "CUDA driver error: out of memory" mid-inference.
            inference_batch = 1
    elif model == "map_anything":
        if gpu_gib >= 24:
            inference_batch = 4
        elif gpu_gib >= 12:
            inference_batch = 2
        else:
            inference_batch = 1
    else:
        inference_batch = 2 if gpu_gib >= 20 else 1
    if gpu_gib >= 24:
        retrieval_batch = 32
    elif gpu_gib >= 14:
        retrieval_batch = 16
    elif gpu_gib >= 7:
        retrieval_batch = 8
    else:
        retrieval_batch = 4
    # Star size — how many images traverse the backbone in ONE forward pass —
    # is the dominant VRAM term, not batch size. GLUEMAP's default of 25 is
    # sized for the 24 GB cards the paper certifies; an 8 GB laptop card dies
    # with "CUDA driver error: out of memory" inside the DPT prediction head.
    if gpu_gib >= 24:
        max_neighbors = 25
    elif gpu_gib >= 16:
        max_neighbors = 16
    elif gpu_gib >= 10:
        max_neighbors = 10
    else:
        max_neighbors = 6
    memory_max = max(0, int(budget.get("memory_max_bytes", 0)))
    # DataLoader workers are separate processes that each hold their own
    # decoded-image buffers — measured at ~6.5 GB apiece on 20 aerial frames,
    # which OOM-killed a run sized purely by core count. Workers must therefore
    # be bounded by the memory budget, not by CPU parallelism: reserve the first
    # 8 GiB for the model and main process, then allow one worker per further
    # 8 GiB. Zero is a valid, safe answer (loading happens in-process).
    memory_bound_workers = max(0, memory_max // (8 * _GIB) - 1)
    loader_workers = min(8, cores // 4, memory_bound_workers)
    # pycolmap creates one complete CPU SIFT extractor per thread. On the
    # 20-photo incident, 24 extractors consumed the 10.5 GiB RAM boundary and
    # another 10.5 GiB of swap in 11 seconds. Keep all cores available to
    # normal compute, but size this one replication-heavy phase to its measured
    # working set. Larger-memory hosts still scale to every core.
    sift_threads = (
        cores
        if cuda_sift
        else min(cores, max(1, memory_max // (5 * _GIB // 2)))
    )
    return {
        "schema": "dronestrata.learned-sparse-execution-profile/v1",
        "model": model,
        "cpu_cores": cores,
        "gpu_memory_bytes": gpu_memory,
        "inference_batch_size": inference_batch,
        "max_neighbors": max_neighbors,
        "retrieval_batch_size": retrieval_batch,
        "data_loader_workers": loader_workers,
        "compute_threads": cores,
        "sift_threads": sift_threads,
        "cuda_sift": cuda_sift,
        "phased_star_inference": gpu_gib < 12,
        # This is MapAnything's equivalent dense-head path split into adaptive
        # minibatches. It avoids the measured 8 GiB DPT-head CUDA OOM without
        # moving inference off the GPU or reducing the input resolution.
        "memory_efficient_inference": model == "map_anything" and gpu_gib < 12,
        "cpu_quota": "unlimited",
        "gpu_quota": "unlimited",
    }


def _resource_guard_programs() -> tuple[str | None, str | None]:
    return shutil.which("systemd-run"), shutil.which("systemctl")


def _unguarded_override_enabled() -> bool:
    return os.environ.get("DRONESTRATA_ALLOW_UNGUARDED_GLUEMAP", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _parallel_learned_sparse_override_enabled() -> bool:
    return os.environ.get(
        "DRONESTRATA_ALLOW_PARALLEL_GLUEMAP", ""
    ).strip().lower() in {"1", "true", "yes"}


def _write_resource_admission(path: Path, record: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


@contextmanager
def _learned_sparse_resource_lease(
    output_dir: Path,
    *,
    wait_timeout_s: int,
) -> Iterator[dict[str, Any]]:
    """Admit one full-speed learned reconstruction on the shared GPU.

    Per-process memory caps cannot protect WSL when two jobs exceed its
    capacity together. This crash-safe lease serializes the single-GPU phase;
    it does not impose CPU, GPU, frequency, or process-count quotas. The caller
    measures the usable memory budget only after acquiring the lease.
    """

    state_path = output_dir / "gluemap-resource-admission.json"
    if _parallel_learned_sparse_override_enabled():
        record = {
            "schema": "dronestrata.learned-sparse-resource-admission/v1",
            "status": "bypassed_by_user",
            "acquired": True,
            "waited_s": 0.0,
            "cpu_quota": "unlimited",
            "gpu_quota": "unlimited",
        }
        _write_resource_admission(state_path, record)
        yield record
        return

    runtime_dir = Path(
        os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/dronestrata-{os.getuid()}"
    )
    runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = runtime_dir / "dronestrata-gluemap-gpu.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    started = time.monotonic()
    deadline = started + max(0, int(wait_timeout_s))
    acquired = False
    record: dict[str, Any] = {
        "schema": "dronestrata.learned-sparse-resource-admission/v1",
        "status": "waiting",
        "acquired": False,
        "lock_path": str(lock_path),
        "waited_s": 0.0,
        "cpu_quota": "unlimited",
        "gpu_quota": "unlimited",
    }
    _write_resource_admission(state_path, record)
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                now = time.monotonic()
                if now >= deadline:
                    break
                record["waited_s"] = round(now - started, 3)
                _write_resource_admission(state_path, record)
                time.sleep(min(0.25, max(0.0, deadline - now)))

        record["waited_s"] = round(time.monotonic() - started, 3)
        record["acquired"] = acquired
        record["status"] = "acquired" if acquired else "resource_busy"
        _write_resource_admission(state_path, record)
        yield record
    finally:
        if acquired:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def build_guarded_gluemap_command(
    command: list[str],
    *,
    unit_name: str,
    environment: dict[str, str],
    budget: dict[str, Any],
    systemd_run: str,
    runtime_max_s: int | None = None,
) -> list[str]:
    """Build a transient service command with a hard memory safety boundary."""

    env_program = shutil.which("env") or "/usr/bin/env"
    selected_environment = [
        f"{key}={environment[key]}"
        for key in _RESOURCE_ENVIRONMENT_KEYS
        if key in environment
    ]
    properties = [
        "Type=exec",
        "MemoryAccounting=yes",
        f"MemoryHigh={int(budget['memory_high_bytes'])}",
        f"MemoryMax={int(budget['memory_max_bytes'])}",
        f"MemorySwapMax={int(budget['memory_swap_max_bytes'])}",
        "KillMode=control-group",
        "OOMPolicy=kill",
        "TimeoutStopSec=15s",
    ]
    if runtime_max_s is not None:
        properties.append(f"RuntimeMaxSec={max(1, int(runtime_max_s))}s")
    guarded = [
        systemd_run,
        "--user",
        "--wait",
        "--collect",
        "--pipe",
        "--quiet",
        f"--unit={unit_name}",
    ]
    for item in properties:
        guarded.extend(("--property", item))
    return guarded + [env_program, "-i", *selected_environment, *command]


def _stop_guarded_unit(systemctl: str | None, unit_name: str) -> None:
    if not systemctl:
        return
    subprocess.run(
        [systemctl, "--user", "stop", unit_name],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _reclaim_stale_guard_memory() -> dict[str, Any]:
    """Reclaim swap cache reparented from a collected transient service."""

    cgroup = Path(
        "/sys/fs/cgroup/user.slice"
    ) / f"user-{os.getuid()}.slice" / f"user@{os.getuid()}.service" / "app.slice"
    stat_path = cgroup / "memory.stat"
    reclaim_path = cgroup / "memory.reclaim"
    record: dict[str, Any] = {
        "schema": "dronestrata.learned-sparse-memory-reclaim/v1",
        "status": "unavailable",
    }
    try:
        stats = {
            key: int(value)
            for key, value in (
                line.split(maxsplit=1)
                for line in stat_path.read_text(encoding="utf-8").splitlines()
            )
        }
    except (OSError, ValueError):
        return record

    swapcached = stats.get("swapcached", 0)
    anon = stats.get("anon", 0)
    record.update(
        swapcached_bytes_before=swapcached,
        anonymous_bytes_before=anon,
    )
    if swapcached < 512 * 1024**2:
        record["status"] = "not_needed"
        return record
    if anon > 256 * 1024**2:
        # Do not page out unrelated live user services merely to improve the
        # next DroneStrata launch. Only reclaim the observed orphan-cache shape.
        record["status"] = "skipped_active_slice"
        return record

    try:
        with reclaim_path.open("w", encoding="utf-8") as handle:
            handle.write(str(swapcached))
        record["status"] = "reclaimed"
    except BlockingIOError:
        # memory.reclaim returns EAGAIN when it reclaimed some, but not all, of
        # the requested bytes. That partial reclaim is still the intended result.
        record["status"] = "partially_reclaimed"
    except OSError as exc:
        record.update(status="failed", reason=str(exc))
        return record

    try:
        after = {
            key: int(value)
            for key, value in (
                line.split(maxsplit=1)
                for line in stat_path.read_text(encoding="utf-8").splitlines()
            )
        }
        record["swapcached_bytes_after"] = after.get("swapcached", 0)
    except (OSError, ValueError):
        pass
    return record


def _run_guarded_gluemap(
    command: list[str],
    *,
    environment: dict[str, str],
    timeout_s: int,
    resource_budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    budget = resource_budget or learned_sparse_resource_budget()
    systemd_run, systemctl = _resource_guard_programs()
    unsafe_override = _unguarded_override_enabled()
    if not budget["supported"] and not unsafe_override:
        return {
            "status": "guard_unavailable",
            "reason": "At least 4 GiB must remain available inside the isolated learned-sparse service.",
            "budget": budget,
        }
    if (systemd_run is None or systemctl is None) and not unsafe_override:
        return {
            "status": "guard_unavailable",
            "reason": (
                "systemd-run and systemctl are required to isolate and clean up "
                "learned-sparse memory safely."
            ),
            "budget": budget,
        }

    unit_name = f"dronestrata-gluemap-{uuid.uuid4().hex[:12]}.service"
    guarded = command
    guard_mode = "explicit_unsafe_override"
    if systemd_run is not None and systemctl is not None:
        environment["DRONESTRATA_GLUEMAP_CGROUP"] = "1"
        guarded = build_guarded_gluemap_command(
            command,
            unit_name=unit_name,
            environment=environment,
            budget=budget,
            systemd_run=systemd_run,
            runtime_max_s=timeout_s + 30,
        )
        guard_mode = "systemd_transient_service"
    try:
        completed = subprocess.run(
            guarded,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=environment,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        _stop_guarded_unit(systemctl, unit_name)
        return {
            "status": "timed_out",
            "returncode": None,
            "stdout": exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
            "stderr": exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
            "guard_mode": guard_mode,
            "unit_name": unit_name,
            "budget": budget,
            "post_run_reclaim": _reclaim_stale_guard_memory(),
        }
    except BaseException:
        _stop_guarded_unit(systemctl, unit_name)
        raise
    return {
        "status": "completed",
        "returncode": completed.returncode,
        "stdout": completed.stdout or "",
        "stderr": completed.stderr or "",
        "guard_mode": guard_mode,
        "unit_name": unit_name,
        "budget": budget,
        "post_run_reclaim": _reclaim_stale_guard_memory(),
    }


def learned_sparse_available() -> dict[str, Any]:
    """Report whether the managed GLUEMAP installation is usable."""

    missing = [
        name for name in _REQUIRED_CHECKPOINTS
        if not (GLUEMAP_ROOT / "checkpoints" / name).is_file()
    ]
    reasons = []
    if not (GLUEMAP_ENV / "bin" / "python").exists():
        reasons.append("env_gluemap missing")
    if not (GLUEMAP_ROOT / "configs" / "base.yaml").is_file():
        reasons.append("gluemap checkout missing")
    if missing:
        reasons.append(f"checkpoints missing: {', '.join(missing)}")
    budget = learned_sparse_resource_budget()
    systemd_run, systemctl = _resource_guard_programs()
    if not budget["supported"]:
        reasons.append("insufficient isolated memory budget")
    if (systemd_run is None or systemctl is None) and not _unguarded_override_enabled():
        reasons.append("systemd learned-sparse resource guard unavailable")
    return {"available": not reasons, "reasons": reasons, "resource_budget": budget}


def default_backbone_for(model: str) -> str:
    """Checkpoint or repo id GLUEMAP expects for a given feedforward model."""

    if model == "map_anything":
        return DEFAULT_BACKBONE
    return str(GLUEMAP_ROOT / "checkpoints" / f"{model}.safetensors")


def generate_config(
    images_dir: Path,
    output_dir: Path,
    *,
    backbone: str | None = None,
    model: str = "map_anything",
    batch_size: int = 1,
    retrieval_batch_size: int | None = None,
    num_workers: int = 0,
    intrinsics_model_dir: Path | None = None,
    skip_doppelgangers: bool = False,
    max_neighbors: int | None = None,
) -> str:
    """Render the GLUEMAP demo config for one registration attempt.

    ``intrinsics_model_dir`` points at a COLMAP model whose intrinsics are
    trusted (for DroneStrata: the EXIF-derived camera of the same photo set).
    Conditioning on known intrinsics is what keeps RGB-only feedforward
    backbones from inventing their own projection geometry.
    """

    base = GLUEMAP_ROOT / "configs" / "base.yaml"
    checkpoints = GLUEMAP_ROOT / "checkpoints"
    lines = [
        f"_base_: {base}",
        f"chosen_model: {model}",
        f"path_feedforward: {backbone or default_backbone_for(model)}",
        f"path_retrieval: {checkpoints / 'dino_salad.ckpt'}",
        f"path_tracker: {checkpoints / 'vggsfm_v2_0_0_track_predictor.bin'}",
        f"path_dg: {checkpoints / 'checkpoint-dg+visym.pth'}",
        f"images_path: {images_dir}",
        f"write_path: {output_dir / 'gluemap'}",
        f"temp_path: {output_dir / 'tmp'}",
        f"batch_size: {int(batch_size)}",
        f"retrieval_batch_size: {int(retrieval_batch_size or batch_size)}",
        f"num_workers: {max(0, int(num_workers))}",
        # Doppelgangers++ loads a ~1.9 GB MASt3R disambiguator on top of the
        # backbone; on memory-constrained hosts that is the difference between
        # completing and being OOM-killed. It disambiguates repeated man-made
        # structure, which nadir survey blocks rarely contain — but skipping it
        # is recorded so any product built this way states the reduced check.
        f"skip_doppelgangers: {'true' if skip_doppelgangers else 'false'}",
    ]
    if max_neighbors is not None:
        lines.append(f"max_neighbors: {max(2, int(max_neighbors))}")
    if intrinsics_model_dir is not None:
        lines.extend([
            f"gt_intrinsics_path: {intrinsics_model_dir}",
            "use_gt_intrinsics: true",
        ])
    else:
        lines.append("gt_intrinsics_path: null")
    lines.append("")
    return "\n".join(lines)


def discover_model_dir(output_dir: Path) -> Path | None:
    """Newest COLMAP model directory produced under a GLUEMAP write path."""

    candidates = sorted(
        {path.parent for path in (output_dir / "gluemap").rglob("images.bin")}
        | {path.parent for path in (output_dir / "gluemap").rglob("images.txt")},
        key=lambda item: (item.stat().st_mtime, str(item)),
    )
    return candidates[-1] if candidates else None


def _run_learned_sparse_admitted(
    images_dir: str | Path,
    output_dir: str | Path,
    *,
    backbone: str | None = None,
    model: str = "map_anything",
    batch_size: int | None = None,
    retrieval_batch_size: int | None = None,
    num_workers: int | None = None,
    cpu_threads: int | None = None,
    intrinsics_model_dir: str | Path | None = None,
    skip_doppelgangers: bool = False,
    max_neighbors: int | None = None,
    timeout_s: int = 5400,
) -> dict[str, Any]:
    """Run GLUEMAP registration; returns the model path and registration stats."""

    availability = learned_sparse_available()
    if not availability["available"]:
        return {
            "schema": LEARNED_SPARSE_SCHEMA,
            "status": "unavailable",
            "reasons": availability["reasons"],
        }
    images_dir = Path(images_dir).expanduser().resolve(strict=True)
    output_dir = Path(output_dir).expanduser().resolve(strict=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_intrinsics_model_dir: Path | None = None
    if intrinsics_model_dir is not None:
        try:
            resolved_intrinsics_model_dir = (
                Path(intrinsics_model_dir).expanduser().resolve(strict=True)
            )
        except (FileNotFoundError, OSError) as exc:
            return {
                "schema": LEARNED_SPARSE_SCHEMA,
                "status": "failed_safely",
                "failure_code": "invalid_intrinsics_model",
                "reason": str(exc),
            }
        required_model_stems = ("cameras", "images")
        missing_model_files = [
            stem
            for stem in required_model_stems
            if not any(
                (resolved_intrinsics_model_dir / f"{stem}.{suffix}").is_file()
                for suffix in ("bin", "txt")
            )
        ]
        if missing_model_files:
            return {
                "schema": LEARNED_SPARSE_SCHEMA,
                "status": "failed_safely",
                "failure_code": "invalid_intrinsics_model",
                "reason": (
                    "Intrinsics model is missing COLMAP files: "
                    + ", ".join(missing_model_files)
                ),
            }
    budget = learned_sparse_resource_budget()
    execution_profile = learned_sparse_execution_profile(
        model=model,
        budget=budget,
        cpu_count=cpu_threads,
    )
    effective_batch_size = int(
        batch_size or execution_profile["inference_batch_size"]
    )
    effective_retrieval_batch_size = int(
        retrieval_batch_size or execution_profile["retrieval_batch_size"]
    )
    effective_num_workers = int(
        execution_profile["data_loader_workers"]
        if num_workers is None
        else num_workers
    )
    config_path = output_dir / f"gluemap-{uuid.uuid4().hex[:8]}.yaml"
    config_path.write_text(
        generate_config(
            images_dir,
            output_dir,
            backbone=backbone,
            model=model,
            batch_size=effective_batch_size,
            retrieval_batch_size=effective_retrieval_batch_size,
            num_workers=effective_num_workers,
            skip_doppelgangers=skip_doppelgangers,
            max_neighbors=max_neighbors or execution_profile["max_neighbors"],
            intrinsics_model_dir=resolved_intrinsics_model_dir,
        ),
        encoding="utf-8",
    )
    photo_count = sum(
        1 for item in images_dir.iterdir()
        if item.suffix.casefold() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = str(GLUEMAP_ENV / "lib")
    environment["LD_PRELOAD"] = " ".join(
        str(GLUEMAP_ENV / "lib" / name)
        for name in ("libatomic.so.1", "libiomp5.so")
    )
    # Checkpoints come from pinned official releases recorded by the doctor;
    # torch>=2.6 safe loading rejects their legacy pickles otherwise.
    environment["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    environment["DRONESTRATA_GLUEMAP_MAX_NEIGHBORS"] = str(
        max_neighbors or execution_profile["max_neighbors"]
    )
    environment["MALLOC_ARENA_MAX"] = "2"
    environment["MALLOC_TRIM_THRESHOLD_"] = "131072"
    thread_count = max(1, int(cpu_threads or execution_profile["compute_threads"]))
    environment["DRONESTRATA_GLUEMAP_THREADS"] = str(thread_count)
    environment["OMP_NUM_THREADS"] = str(thread_count)
    environment["MKL_NUM_THREADS"] = str(thread_count)
    environment["OPENBLAS_NUM_THREADS"] = str(thread_count)
    environment["NUMEXPR_NUM_THREADS"] = str(thread_count)
    environment["CUDA_MODULE_LOADING"] = "LAZY"
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment["DRONESTRATA_GLUEMAP_PHASED_STAR"] = (
        "1" if execution_profile["phased_star_inference"] else "0"
    )
    environment["DRONESTRATA_MAPANYTHING_MEMORY_EFFICIENT"] = (
        "1" if execution_profile["memory_efficient_inference"] else "0"
    )
    if execution_profile["cuda_sift"]:
        environment["DRONESTRATA_COLMAP_CUDA_BIN"] = str(CUDA_COLMAP)
    requested_sift_threads = os.environ.get("DRONESTRATA_GLUEMAP_SIFT_THREADS")
    sift_thread_count = max(
        1,
        int(requested_sift_threads or execution_profile["sift_threads"]),
    )
    environment["DRONESTRATA_GLUEMAP_SIFT_THREADS"] = str(sift_thread_count)
    started = time.monotonic()
    gluemap_entrypoint = Path(__file__).with_name("gluemap_entrypoint.py")
    execution = _run_guarded_gluemap(
        [
            str(MICROMAMBA),
            "run",
            "-p",
            str(GLUEMAP_ENV),
            "python",
            str(gluemap_entrypoint),
            "--config",
            str(config_path),
        ],
        environment=environment,
        timeout_s=timeout_s,
        resource_budget=budget,
    )
    guard_record = {
        key: value for key, value in execution.items()
        if key not in {"stdout", "stderr"}
    }
    guard_record["execution_profile"] = {
        **execution_profile,
        "inference_batch_size": effective_batch_size,
        "retrieval_batch_size": effective_retrieval_batch_size,
        "data_loader_workers": effective_num_workers,
        "compute_threads": thread_count,
        "sift_threads": sift_thread_count,
    }
    (output_dir / "gluemap-resource-guard.json").write_text(
        json.dumps(guard_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "gluemap.log").write_text(
        str(execution.get("stdout") or "") + "\n" + str(execution.get("stderr") or ""),
        encoding="utf-8",
    )
    if execution["status"] != "completed":
        return {
            "schema": LEARNED_SPARSE_SCHEMA,
            "status": "failed_safely",
            "failure_code": execution["status"],
            "reason": execution.get("reason"),
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "resource_guard": guard_record,
            "log": str(output_dir / "gluemap.log"),
        }
    model_dir = discover_model_dir(output_dir)
    returncode = int(execution.get("returncode") or 0)
    if returncode != 0 or model_dir is None:
        return {
            "schema": LEARNED_SPARSE_SCHEMA,
            "status": "failed_safely",
            "failure_code": "guarded_process_failed",
            "exit_code": returncode,
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "resource_guard": guard_record,
            "log": str(output_dir / "gluemap.log"),
        }
    stats = model_registration_stats(model_dir)
    return {
        "schema": LEARNED_SPARSE_SCHEMA,
        "status": "completed",
        "backbone": backbone or default_backbone_for(model),
        "model": model,
        "intrinsics_conditioned": resolved_intrinsics_model_dir is not None,
        "execution_profile": guard_record["execution_profile"],
        "model_dir": str(model_dir),
        "photo_count": photo_count,
        "registered_count": stats.get("registered"),
        "registered_fraction": (
            stats.get("registered", 0) / photo_count if photo_count else 0.0
        ),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "resource_guard": guard_record,
        "log": str(output_dir / "gluemap.log"),
    }


def run_learned_sparse(
    images_dir: str | Path,
    output_dir: str | Path,
    *,
    backbone: str | None = None,
    model: str = "map_anything",
    batch_size: int | None = None,
    retrieval_batch_size: int | None = None,
    num_workers: int | None = None,
    cpu_threads: int | None = None,
    intrinsics_model_dir: str | Path | None = None,
    skip_doppelgangers: bool = False,
    max_neighbors: int | None = None,
    timeout_s: int = 5400,
) -> dict[str, Any]:
    """Run one admitted learned-sparse job at full available throughput."""

    resolved_output = Path(output_dir).expanduser().resolve(strict=False)
    resolved_output.mkdir(parents=True, exist_ok=True)
    queue_timeout_s = min(
        max(0, int(timeout_s)),
        max(
            0,
            int(os.environ.get("DRONESTRATA_GLUEMAP_QUEUE_TIMEOUT_S", "900")),
        ),
    )
    with _learned_sparse_resource_lease(
        resolved_output,
        wait_timeout_s=queue_timeout_s,
    ) as admission:
        if not admission["acquired"]:
            return {
                "schema": LEARNED_SPARSE_SCHEMA,
                "status": "resource_busy",
                "reasons": [
                    "Another learned reconstruction is using the GPU; this "
                    "run was left queued without consuming reconstruction memory."
                ],
                "resource_admission": admission,
            }
        result = _run_learned_sparse_admitted(
            images_dir,
            resolved_output,
            backbone=backbone,
            model=model,
            batch_size=batch_size,
            retrieval_batch_size=retrieval_batch_size,
            num_workers=num_workers,
            cpu_threads=cpu_threads,
            intrinsics_model_dir=intrinsics_model_dir,
            skip_doppelgangers=skip_doppelgangers,
            max_neighbors=max_neighbors,
            timeout_s=timeout_s,
        )
        result["resource_admission"] = admission
        return result


def model_registration_stats(model_dir: Path) -> dict[str, Any]:
    """Registered-image count of a COLMAP model, read inside the GLUEMAP env."""

    script = (
        "import pycolmap, json, sys; "
        "r = pycolmap.Reconstruction(sys.argv[1]); "
        "print(json.dumps({'registered': len(r.images), 'points': len(r.points3D)}))"
    )
    library_dir = GLUEMAP_ENV / "lib"
    preloads = [
        str(path)
        for path in (
            library_dir / "libatomic.so.1",
            library_dir / "libiomp5.so",
        )
        if path.is_file()
    ]
    environment = {
        **os.environ,
        "LD_LIBRARY_PATH": str(library_dir),
    }
    if preloads:
        environment["LD_PRELOAD"] = " ".join(preloads)
    completed = subprocess.run(
        [str(MICROMAMBA), "run", "-p", str(GLUEMAP_ENV), "python", "-c", script, str(model_dir)],
        capture_output=True,
        text=True,
        timeout=300,
        env=environment,
        check=False,
    )
    if completed.returncode != 0:
        return {"error": (completed.stderr or "").strip()[-300:]}
    return json.loads(completed.stdout.strip().splitlines()[-1])
