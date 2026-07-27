# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hardware discovery so dronestrata uses every resource the host offers.

dronestrata should never leave capable hardware idle unless the operator opts out.
This module detects CPU parallelism, RAM, and NVIDIA GPU(s), and — crucially —
whether the *active map-build engine* can actually use the GPU (the bundled
MicMac binary is not compiled with CUDA, so its `UseGpu` flag is a no-op). The
build config and UI read this to (a) fan matching/dense work across all cores,
(b) auto-enable GPU when it is genuinely usable, and (c) explain plainly when a
present GPU cannot be used and how to unlock it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .paths import LEGACY_ORTHO_ROOT, MANAGED_MICMAC_ROOT, MANAGED_TOOLS_ROOT

# nvidia-smi occasionally fails/times out transiently (especially under load in
# WSL2). Hardware is static for a session, so we (a) remember the last GPUs seen
# and never downgrade to "no GPU" on a transient miss, and (b) cache the full
# profile briefly so status polls don't re-probe on every request.
_GPU_STICKY: list[dict[str, Any]] = []
_HW_CACHE: tuple[float, dict[str, Any]] | None = None
_HW_LOCK = threading.Lock()
_HW_TTL_S = 20.0
_COLMAP_PROBE_CACHE: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
_COLMAP_PROBE_TTL_S = 300.0
MIN_RECOMMENDED_COLMAP_VRAM_MB = 4096.0


def _nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    # WSL ships nvidia-smi under /usr/lib/wsl/lib.
    for candidate in ("/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi"):
        p = Path(candidate)
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    return None


def detect_gpus() -> list[dict[str, Any]]:
    """Enumerate NVIDIA GPUs with live VRAM/utilization via nvidia-smi.

    Sticky: a transient nvidia-smi failure never drops a GPU we have already
    seen (that would wrongly flip the engine to CPU-only mid-session).
    """
    global _GPU_STICKY
    gpus = _probe_gpus()
    if gpus:
        _GPU_STICKY = gpus
        return gpus
    return list(_GPU_STICKY)


def _probe_gpus() -> list[dict[str, Any]]:
    nvsmi = _nvidia_smi()
    if not nvsmi:
        return []
    query = "index,name,memory.total,memory.used,utilization.gpu,driver_version,compute_cap"
    proc = None
    for _ in range(2):  # one retry — nvidia-smi can transiently fail in WSL2
        try:
            proc = subprocess.run(
                [nvsmi, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                check=False, capture_output=True, text=True, timeout=8,
            )
            if proc.returncode == 0 and (proc.stdout or "").strip():
                break
        except Exception:
            proc = None
        time.sleep(0.3)
    if proc is None or proc.returncode != 0:
        return []
    gpus: list[dict[str, Any]] = []
    for line in (proc.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue

        def _num(value: str) -> float | None:
            try:
                return float(value)
            except ValueError:
                return None

        gpus.append({
            "index": parts[0],
            "name": parts[1],
            "memory_total_mb": _num(parts[2]),
            "memory_used_mb": _num(parts[3]),
            "utilization_pct": _num(parts[4]),
            "driver_version": parts[5],
            "compute_capability": parts[6] if len(parts) > 6 else None,
        })
    return gpus


def _cuda_runtime_present() -> bool:
    for candidate in (
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/wsl/lib/libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    ):
        if Path(candidate).exists():
            return True
    return shutil.which("nvidia-smi") is not None


def _mm3d_cuda_linked(mm3d_path: str | None) -> bool:
    """True only if the mm3d binary is actually built against CUDA.

    The bundled binary is not, so its `UseGpu` help flag is a no-op. We check for
    a real libcuda/libcudart dependency (ldd) or CUDA runtime symbols, not the
    presence of the flag in help text.
    """
    if not mm3d_path or not Path(mm3d_path).exists():
        return False
    try:
        ldd = subprocess.run(["ldd", mm3d_path], check=False, capture_output=True, text=True, timeout=10)
        if any(tok in (ldd.stdout or "").lower() for tok in ("libcuda", "libcudart")):
            return True
    except Exception:
        pass
    try:
        nm = subprocess.run(["nm", "-D", mm3d_path], check=False, capture_output=True, text=True, timeout=15)
        if "cudamalloc" in (nm.stdout or "").lower():
            return True
    except Exception:
        pass
    return False


def _read_int(path: str | Path) -> int | None:
    try:
        raw = Path(path).read_text(encoding="utf-8").strip()
        return None if raw == "max" else int(raw)
    except (OSError, ValueError):
        return None


def _cgroup_memory_bytes() -> tuple[int | None, int | None]:
    """Return (limit, current) for cgroup v2/v1 when actually constrained."""

    for limit_path, current_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        limit = _read_int(limit_path)
        current = _read_int(current_path)
        # v1 reports an enormous sentinel instead of "max".
        if limit is not None and 0 < limit < 1 << 60:
            return limit, current
    return None, None


def _host_memory_kb(field: str) -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(field + ":"):
                return float(line.split()[1])
    except Exception:
        return None
    return None


def _total_memory_gb() -> float | None:
    host_kb = _host_memory_kb("MemTotal")
    cgroup_limit, _current = _cgroup_memory_bytes()
    candidates = [host_kb * 1024] if host_kb is not None else []
    if cgroup_limit is not None:
        candidates.append(float(cgroup_limit))
    return round(min(candidates) / 1024**3, 1) if candidates else None


def _available_memory_gb() -> float | None:
    host_kb = _host_memory_kb("MemAvailable")
    cgroup_limit, cgroup_current = _cgroup_memory_bytes()
    candidates = [host_kb * 1024] if host_kb is not None else []
    if cgroup_limit is not None and cgroup_current is not None:
        candidates.append(float(max(0, cgroup_limit - cgroup_current)))
    return round(min(candidates) / 1024**3, 1) if candidates else None


def _logical_cpu_count() -> int:
    counts = [int(getattr(os, "process_cpu_count", os.cpu_count)() or 1)]
    try:
        counts.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()
        if len(raw) == 2 and raw[0] != "max":
            quota, period = int(raw[0]), int(raw[1])
            if quota > 0 and period > 0:
                counts.append(max(1, (quota + period - 1) // period))
    except (OSError, ValueError):
        quota = _read_int("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        period = _read_int("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if quota is not None and period and quota > 0:
            counts.append(max(1, (quota + period - 1) // period))
    return max(1, min(counts))


def _recommended_cpu_threads(
    logical_cores: int,
    *,
    total_memory_gb: float | None,
    available_memory_gb: float | None,
) -> dict[str, Any]:
    """Size CPU reconstruction workers while preserving OS/RAM headroom."""

    cpu_limit = max(1, logical_cores - 1)
    if available_memory_gb is None:
        # Unknown RAM is common on macOS and in restricted containers.  Avoid
        # turning a large logical CPU count into an unsafe memory commitment.
        memory_limit = min(cpu_limit, 8)
        reserve_gb = None
    else:
        reserve_gb = max(2.0, (total_memory_gb or available_memory_gb) * 0.15)
        worker_memory_gb = 1.5
        usable_gb = max(worker_memory_gb, available_memory_gb - reserve_gb)
        memory_limit = max(1, int(usable_gb // worker_memory_gb))
    recommended = max(1, min(cpu_limit, memory_limit))
    return {
        "threads": recommended,
        "cpu_limit": cpu_limit,
        "memory_limit": memory_limit,
        "reserved_memory_gb": round(reserve_gb, 1) if reserve_gb is not None else None,
        "per_worker_memory_gb": 1.5,
        "override_max_threads": logical_cores,
    }


def _select_gpu(gpus: list[dict[str, Any]]) -> dict[str, Any] | None:
    def score(gpu: dict[str, Any]) -> tuple[float, float, float]:
        total = float(gpu.get("memory_total_mb") or 0.0)
        used = float(gpu.get("memory_used_mb") or 0.0)
        utilization = float(gpu.get("utilization_pct") or 0.0)
        return (max(0.0, total - used), total, -utilization)

    return max(gpus, key=score) if gpus else None


def _resolve_mm3d() -> str | None:
    managed = MANAGED_MICMAC_ROOT / "bin" / "mm3d"
    if managed.exists() and os.access(managed, os.X_OK):
        return str(managed)
    found = shutil.which("mm3d")
    if found:
        return found
    bundled = LEGACY_ORTHO_ROOT / "micmac" / "bin" / "mm3d"
    return str(bundled) if bundled.exists() else None


def _resolve_colmap() -> str | None:
    managed = MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / "colmap"
    if managed.exists() and os.access(managed, os.X_OK):
        return str(managed)
    return shutil.which("colmap")


def reset_hardware_cache() -> None:
    global _HW_CACHE
    with _HW_LOCK:
        _HW_CACHE = None
        _COLMAP_PROBE_CACHE.clear()


def probe_colmap_cuda(colmap_path: str | None = None, *, gpu_index: int = 0) -> dict[str, Any]:
    """Prove that COLMAP starts and can run SIFT on the selected CUDA device."""

    executable = colmap_path or _resolve_colmap()
    if not executable or not Path(executable).exists() or not os.access(executable, os.X_OK):
        return {
            "available": False,
            "compiled_with_cuda": False,
            "cuda_runtime_ok": False,
            "usable": False,
            "executable": executable,
            "version": None,
            "detail": "No executable COLMAP binary was found.",
        }
    cache_key = (str(Path(executable).resolve()), int(gpu_index))
    cached = _COLMAP_PROBE_CACHE.get(cache_key)
    now = time.monotonic()
    if cached and now - cached[0] < _COLMAP_PROBE_TTL_S:
        return dict(cached[1])

    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    prefix = Path(executable).resolve().parent.parent if Path(executable).parent.name == "bin" else None
    launch_prefix: list[str] = []
    launch_mode = "direct"
    if prefix is not None:
        env["PATH"] = str(prefix / "bin") + os.pathsep + env.get("PATH", "")
        env["LD_LIBRARY_PATH"] = str(prefix / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    try:
        version_probe = subprocess.run(
            [executable, "help"], capture_output=True, text=True, timeout=30, check=False, env=env
        )
    except Exception as exc:
        result = {
            "available": False,
            "compiled_with_cuda": False,
            "cuda_runtime_ok": False,
            "usable": False,
            "executable": executable,
            "version": None,
            "detail": f"COLMAP could not start: {exc}",
        }
        _COLMAP_PROBE_CACHE[cache_key] = (now, result)
        return dict(result)
    if version_probe.returncode != 0 and prefix is not None:
        micromamba = prefix.parent / "micromamba"
        if micromamba.exists() and os.access(micromamba, os.X_OK):
            launch_prefix = [str(micromamba), "run", "-p", str(prefix)]
            launch_mode = "micromamba-run"
            version_probe = subprocess.run(
                [*launch_prefix, "colmap", "help"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
                env=env,
            )
    version_text = ((version_probe.stdout or "") + "\n" + (version_probe.stderr or "")).strip()
    first_line = next((line.strip() for line in version_text.splitlines() if "COLMAP" in line), None)
    compiled = "with cuda" in version_text.lower()
    if version_probe.returncode != 0 or not compiled:
        result = {
            "available": version_probe.returncode == 0,
            "compiled_with_cuda": compiled,
            "cuda_runtime_ok": False,
            "usable": False,
            "executable": executable,
            "launch_mode": launch_mode,
            "environment_prefix": str(prefix) if prefix is not None else None,
            "version": first_line,
            "detail": "COLMAP starts but was not compiled with CUDA." if version_probe.returncode == 0 else "COLMAP failed its startup probe.",
        }
        _COLMAP_PROBE_CACHE[cache_key] = (now, result)
        return dict(result)

    try:
        with tempfile.TemporaryDirectory(prefix="dronestrata-colmap-cuda-") as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            pixels = bytes(
                255 if ((x // 8) + (y // 8)) % 2 else 0
                for y in range(64)
                for x in range(64)
            )
            (images / "probe.pgm").write_bytes(b"P5\n64 64\n255\n" + pixels)
            command = [
                *launch_prefix,
                "colmap" if launch_prefix else executable,
                "feature_extractor",
                "--database_path",
                str(root / "probe.db"),
                "--image_path",
                str(images),
                "--ImageReader.single_camera",
                "1",
                "--FeatureExtraction.use_gpu",
                "1",
                "--FeatureExtraction.gpu_index",
                str(gpu_index),
                "--FeatureExtraction.max_image_size",
                "64",
                "--SiftExtraction.max_num_features",
                "32",
            ]
            runtime = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False, env=env)
            runtime_text = ((runtime.stdout or "") + "\n" + (runtime.stderr or "")).strip()
            runtime_ok = runtime.returncode == 0 and "Creating SIFT GPU feature extractor" in runtime_text
            tail = "\n".join(runtime_text.splitlines()[-4:])
    except Exception as exc:
        runtime_ok = False
        tail = str(exc)
    result = {
        "available": True,
        "compiled_with_cuda": True,
        "cuda_runtime_ok": runtime_ok,
        "usable": runtime_ok,
        "executable": executable,
        "launch_mode": launch_mode,
        "environment_prefix": str(prefix) if prefix is not None else None,
        "version": first_line,
        "detail": "COLMAP completed a CUDA SIFT capability probe." if runtime_ok else f"COLMAP CUDA probe failed: {tail}",
    }
    _COLMAP_PROBE_CACHE[cache_key] = (now, result)
    return dict(result)


def detect_hardware(mm3d_path: str | None = None) -> dict[str, Any]:
    """Full hardware profile plus how the map-build engine should use it (cached)."""
    global _HW_CACHE
    now = time.monotonic()
    with _HW_LOCK:
        if _HW_CACHE and now - _HW_CACHE[0] < _HW_TTL_S:
            return _HW_CACHE[1]
    result = _detect_hardware_uncached(mm3d_path)
    with _HW_LOCK:
        _HW_CACHE = (now, result)
    return result


def _detect_hardware_uncached(mm3d_path: str | None = None) -> dict[str, Any]:
    if mm3d_path is None:
        mm3d_path = _resolve_mm3d()
    logical = _logical_cpu_count()
    total_memory = _total_memory_gb()
    available_memory = _available_memory_gb()
    gpus = detect_gpus()
    selected_gpu = _select_gpu(gpus)
    cuda_runtime = _cuda_runtime_present()
    micmac_cuda = _mm3d_cuda_linked(mm3d_path)

    # COLMAP (CUDA) is the GPU-accelerated map-build engine: it uses the GPU
    # even though the bundled MicMac cannot, and reconstructs far more accurately
    # on weak vegetation networks.
    try:
        selected_gpu_index = int((selected_gpu or {}).get("index") or 0)
    except (TypeError, ValueError):
        selected_gpu_index = 0
    colmap_probe = probe_colmap_cuda(gpu_index=selected_gpu_index) if gpus and cuda_runtime else {
        "available": bool(_resolve_colmap()),
        "compiled_with_cuda": False,
        "cuda_runtime_ok": False,
        "usable": False,
        "detail": "CUDA probe was not run because no usable NVIDIA runtime was detected.",
    }
    colmap_ready = bool(colmap_probe.get("usable"))
    selected_vram_mb = (selected_gpu or {}).get("memory_total_mb")
    vram_suitable = selected_vram_mb is None or float(selected_vram_mb) >= MIN_RECOMMENDED_COLMAP_VRAM_MB
    gpu_colmap_usable = bool(gpus and cuda_runtime and colmap_ready and vram_suitable)
    cpu_recommendation = _recommended_cpu_threads(
        logical,
        total_memory_gb=total_memory,
        available_memory_gb=available_memory,
    )
    recommended_threads = int(cpu_recommendation["threads"])

    gpu_usable = bool(gpus and cuda_runtime and (micmac_cuda or gpu_colmap_usable))
    if gpu_colmap_usable:
        gpu_reason = f"GPU acceleration available via COLMAP (CUDA) on {selected_gpu['name']}; used by default for map builds."
    elif gpus and colmap_ready and not vram_suitable:
        gpu_reason = (
            f"COLMAP CUDA works on {selected_gpu['name']}, but its {float(selected_vram_mb or 0) / 1024:.1f} GiB VRAM "
            f"is below the {MIN_RECOMMENDED_COLMAP_VRAM_MB / 1024:.0f} GiB dense-reconstruction recommendation. "
            "MicMac is suggested; the operator can still choose COLMAP."
        )
    elif gpus and micmac_cuda:
        gpu_reason = "GPU acceleration is available (CUDA-linked MicMac) and enabled by default."
    elif gpus and not micmac_cuda and not colmap_ready:
        gpu_reason = (
            f"{selected_gpu['name']} detected but neither the bundled MicMac (not CUDA-compiled) nor a GPU engine is "
            "installed, so map builds use all CPU cores. Install the COLMAP GPU engine to use the GPU."
        )
    elif gpus and not cuda_runtime:
        gpu_reason = f"{selected_gpu['name']} detected but no CUDA runtime (libcuda) is visible to this process."
    else:
        gpu_reason = "No NVIDIA GPU detected; using all CPU cores."

    return {
        "cpu": {
            "logical_cores": logical,
            "recommended_threads": int(cpu_recommendation["threads"]),
            "thread_budget": cpu_recommendation,
        },
        "memory": {"total_gb": total_memory, "available_gb": available_memory},
        "gpus": gpus,
        "cuda_runtime": cuda_runtime,
        "engine_gpu": {
            "engine": "colmap" if gpu_colmap_usable else "micmac",
            "micmac_cuda_linked": micmac_cuda,
            "colmap_available": colmap_ready,
            "colmap_probe": colmap_probe,
            "selected_gpu": selected_gpu,
            "selected_gpu_index": selected_gpu_index if selected_gpu is not None else None,
            "minimum_recommended_vram_mb": MIN_RECOMMENDED_COLMAP_VRAM_MB,
            "vram_suitable": vram_suitable if selected_gpu is not None else False,
            "usable": gpu_usable,
            "reason": gpu_reason,
        },
        # What the build config should adopt by default.
        "recommended": {
            "max_threads": recommended_threads,
            "cpu_safe_max_threads": int(cpu_recommendation["threads"]),
            "operator_override_max_threads": logical,
            "gpu_route_uncapped": False,
            "gpu_cpu_threads_capped": True,
            "gpu_index": selected_gpu_index if gpu_colmap_usable else None,
            "use_gpu": gpu_usable,
            "engine": "colmap" if gpu_colmap_usable else "micmac",
            "gpu_present_unused": bool(gpus) and not gpu_usable,
        },
    }


def _colmap_available() -> bool:
    return bool(probe_colmap_cuda().get("usable"))
