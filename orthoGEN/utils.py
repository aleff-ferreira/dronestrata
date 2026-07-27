# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from dronestrata.process_guard import (
    MEMORY_GUARD_EXIT_CODE,
    ProcessMemorySafetyStop,
    external_process_memory_guard_kwargs,
    guarded_popen,
    guarded_run,
    terminate_guarded_process,
)


class StopRequested(Exception):
    """Raised when a user-triggered stop should halt the pipeline."""


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def ensure_dir(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def mm3d_probe_dir() -> str:
    """Return a writable directory for running `mm3d` probe commands.

    `mm3d` writes `mm3d-LogFile.txt` in the current working directory. The repo
    root may contain a non-writable log file (e.g. owned by root), so probes
    must run in a dedicated writable folder to avoid false failures.
    """

    from dronestrata.paths import OP_LOG_DIR

    probe = OP_LOG_DIR / "probes" / "micmac"
    ensure_dir(probe.as_posix())
    return probe.as_posix()


def resolve_mm3d_path() -> Optional[str]:
    """Locate mm3d, trying PATH first then the bundled micmac/bin."""
    from dronestrata.paths import MANAGED_MICMAC_ROOT

    candidates = []
    found = shutil.which("mm3d")
    if found:
        candidates.append(found)
    candidates.append(MANAGED_MICMAC_ROOT / "bin" / "mm3d")
    # Read-only source-checkout fallback for developers; installers provision the
    # managed root above and never need a package-relative binary tree.
    candidates.append(Path(__file__).resolve().parent / "micmac" / "bin" / "mm3d")
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.exists() and p.is_file() and os.access(p, os.X_OK):
            return p.as_posix()
    return None


def normalize_path(path: Optional[str]) -> Optional[str]:
    """Normalize user-provided paths for the current OS."""
    if not path:
        return path
    cleaned = path.strip().strip('"').strip("'").replace("\\", os.sep)
    return Path(cleaned).expanduser().resolve(strict=False).as_posix()


def materialize_uploads(files, dest_root: str) -> Optional[str]:
    """Copy uploaded files into a dedicated folder and return its path."""
    if not files:
        return None
    dest_root = normalize_path(dest_root) or dest_root
    dest = Path(ensure_dir(dest_root)) / f"upload_{timestamp()}"
    ensure_dir(dest.as_posix())

    items = files if isinstance(files, list) else [files]
    copied = 0
    for item in items:
        if not item:
            continue
        src = getattr(item, "name", None) or getattr(item, "tmp_path", None) or str(item)
        if not src:
            continue
        src_path = Path(src)
        if not src_path.exists():
            continue
        try:
            shutil.copy2(src_path, dest / src_path.name)
            copied += 1
        except Exception:
            continue
    return dest.as_posix() if copied else None


def _natural_key(name: str) -> List:
    parts = []
    buf = ""
    for ch in name:
        if ch.isdigit():
            if buf and not buf[-1].isdigit():
                parts.append(buf)
                buf = ""
            buf += ch
        else:
            if buf and buf[-1].isdigit():
                parts.append(int(buf))
                buf = ""
            buf += ch
    if buf:
        parts.append(int(buf) if buf.isdigit() else buf)
    return parts


def list_images(folder: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".JPG", ".JPEG", ".PNG", ".TIF", ".TIFF"}
    images: List[str] = []
    path = Path(folder)
    if not path.exists():
        raise FileNotFoundError(f"Image folder not found: {path}")
    for entry in sorted(path.iterdir(), key=lambda e: _natural_key(e.name)):
        if entry.suffix in exts and entry.is_file():
            images.append(entry.name)
    return images


def copy_or_symlink_images(src_dir: str, dst_dir: str) -> None:
    ensure_dir(dst_dir)
    for name in list_images(src_dir):
        src = Path(src_dir) / name
        dst = Path(dst_dir) / name
        if dst.exists():
            continue
        try:
            dst.symlink_to(src.resolve())
        except (OSError, NotImplementedError):
            shutil.copy2(src, dst)


def write_json(path: str, data: Dict) -> None:
    destination = Path(path)
    ensure_dir(destination.parent.as_posix())
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def check_mm3d_available() -> bool:
    return resolve_mm3d_path() is not None


def detect_mm3d_version(log_cb: Optional[Callable[[str], None]] = None) -> str:
    mm3d_path = resolve_mm3d_path()
    if not mm3d_path:
        return "mm3d not found in PATH or micmac/bin"
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    probe_cwd = mm3d_probe_dir()
    try:
        proc = guarded_run(
            [mm3d_path, "--version"],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            cwd=probe_cwd,
            timeout=15,
        )
        output = proc.stdout.strip() or proc.stderr.strip()
        if proc.returncode == 0 and output:
            if log_cb:
                log_cb(output)
            return output
        if "Qt not installed" in output:
            if log_cb:
                log_cb("mm3d --version not available (Qt-disabled build).")
            return "version unavailable (Qt-disabled build)"
        # Fallback: grab the banner line from -help
        proc_help = guarded_run(
            [mm3d_path, "-help"], check=False, capture_output=True, text=True, env=env, cwd=probe_cwd, timeout=15
        )
        banner = (proc_help.stdout.strip() or proc_help.stderr.strip()).splitlines()
        if banner:
            return banner[0]
        return output or "unknown"
    except Exception as exc:  # pragma: no cover
        if log_cb:
            log_cb(f"Could not read mm3d version: {exc}")
        return "unknown"


def mm3d_ready(log_cb: Optional[Callable[[str], None]] = None) -> bool:
    """Lightweight check that mm3d is runnable (binary + optional Qt)."""
    mm3d_path = resolve_mm3d_path()
    if not mm3d_path:
        if log_cb:
            log_cb("mm3d not found in PATH or micmac/bin.")
        return False
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    probe_cwd = mm3d_probe_dir()
    probes = [[mm3d_path, "-help"], [mm3d_path, "Tapioca", "-help"]]
    try:
        for cmd in probes:
            proc = guarded_run(
                cmd, check=False, capture_output=True, text=True, env=env, cwd=probe_cwd, timeout=20
            )
            output = proc.stdout.strip() or proc.stderr.strip()
            if log_cb and output:
                log_cb(output.splitlines()[0])
            if proc.returncode == 0:
                return True
            if "Qt not installed" in output:
                return True  # Compiled without Qt; CLI tools still usable.
    except Exception as exc:  # pragma: no cover
        if log_cb:
            log_cb(f"mm3d check failed: {exc}")
        return False
    return False


def _mm3d_cuda_linked(mm3d_path: str) -> bool:
    """True only if the binary is actually built against CUDA.

    The `UseGpu` flag appears in Malt/C3DC help regardless of whether the binary
    was compiled with CUDA, so the flag alone is a false positive. GPU code only
    runs if the binary really depends on libcuda/libcudart (or exports CUDA
    runtime symbols)."""
    try:
        ldd = guarded_run(["ldd", mm3d_path], check=False, capture_output=True, text=True, timeout=10)
        if any(tok in (ldd.stdout or "").lower() for tok in ("libcuda", "libcudart")):
            return True
    except Exception:
        pass
    try:
        nm = guarded_run(["nm", "-D", mm3d_path], check=False, capture_output=True, text=True, timeout=15)
        if "cudamalloc" in (nm.stdout or "").lower():
            return True
    except Exception:
        pass
    return False


def detect_use_gpu_support() -> Tuple[bool, str]:
    mm3d_path = resolve_mm3d_path()
    if not mm3d_path:
        return False, "mm3d not found"
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    probe_cwd = mm3d_probe_dir()
    has_flag = False
    for tool in (["Malt", "Ortho", "-help"], ["C3DC", "QuickMac", "-help"]):
        try:
            proc = guarded_run(
                [mm3d_path] + tool,
                check=False,
                capture_output=True,
                text=True,
                env=env,
                cwd=probe_cwd,
                timeout=20,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            if "UseGpu" in out:
                has_flag = True
        except Exception:
            continue
    if not has_flag:
        return False, "UseGpu flag not detected in Malt/C3DC help"
    # The flag exists; only report GPU support if the binary can truly use CUDA.
    if not _mm3d_cuda_linked(mm3d_path):
        return False, "mm3d exposes UseGpu but is not compiled with CUDA (no libcuda linkage); GPU cannot be used"
    return True, "UseGpu available (mm3d is CUDA-linked)"


def available_gpus() -> List[str]:
    """Return list of GPU ids detected via nvidia-smi -L."""
    gpus: List[str] = []
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        # WSL often ships nvidia-smi under /usr/lib/wsl/lib/
        candidate = Path("/usr/lib/wsl/lib/nvidia-smi")
        if candidate.exists() and os.access(candidate, os.X_OK):
            nvsmi = candidate.as_posix()
    if not nvsmi:
        # Fallback 1: respect an existing CUDA_VISIBLE_DEVICES setting.
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if cvd and cvd not in ("-1", "none", "None"):
            ids = [tok.strip() for tok in cvd.split(",") if tok.strip()]
            if ids:
                return ids

        # Fallback 2: infer count from NVIDIA procfs if present.
        proc_gpus = Path("/proc/driver/nvidia/gpus")
        try:
            if proc_gpus.exists() and proc_gpus.is_dir():
                dirs = [d for d in proc_gpus.iterdir() if d.is_dir()]
                if dirs:
                    return [str(i) for i in range(len(dirs))]
        except Exception:
            pass

        # Fallback 3: if CUDA is supported by the MicMac build but we can't
        # enumerate devices (missing nvidia-smi), assume a single GPU "0".
        # This enables users to opt into UseGpu and rely on auto-fallback if
        # CUDA isn't actually usable at runtime.
        has_usegpu, _ = detect_use_gpu_support()
        return ["0"] if has_usegpu else []
    try:
        proc = guarded_run([nvsmi, "-L"], check=False, capture_output=True, text=True, timeout=3)
        for line in (proc.stdout or "").splitlines():
            if line.startswith("GPU "):
                parts = line.split()
                if len(parts) > 1:
                    gpu_id = parts[1].strip(":")
                    gpus.append(gpu_id)
    except Exception:
        return []
    return gpus


def terminate_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if terminate_guarded_process(proc, timeout=8):
        return
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def stream_process(
    cmd: List[str],
    workdir: str,
    log_cb: Callable[[str], None],
    stop_event: Optional[threading.Event] = None,
    env: Optional[Dict[str, str]] = None,
) -> int:
    """Run a command, streaming stdout/stderr to log_cb."""
    if stop_event and stop_event.is_set():
        raise StopRequested()

    popen_kwargs = (
        {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        if os.name == "nt"
        else {}
    )
    proc = guarded_popen(
        cmd,
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env or os.environ.copy(),
        bufsize=1,
        **external_process_memory_guard_kwargs(),
        **popen_kwargs,
    )

    assert proc.stdout is not None
    output_tail: List[str] = []
    for line in iter(proc.stdout.readline, ""):
        if stop_event and stop_event.is_set():
            log_cb("Stop requested; terminating current command...")
            terminate_process_tree(proc)
            raise StopRequested()
        stripped = line.rstrip()
        output_tail.append(stripped)
        del output_tail[:-30]
        log_cb(stripped)
    proc.wait()
    if proc.returncode == MEMORY_GUARD_EXIT_CODE:
        raise ProcessMemorySafetyStop.from_output(Path(cmd[0]).name, output_tail)
    return int(proc.returncode or 0)


def build_pattern(images: Iterable[str]) -> str:
    # MicMac accepts a regex; grouping with | keeps things explicit.
    escaped = [Path(img).name.replace("(", "\\(").replace(")", "\\)").replace("+", "\\+") for img in images]
    if not escaped:
        return ""
    if len(escaped) == 1:
        return escaped[0]
    return "(" + "|".join(escaped) + ")"


def cleanup_intermediates(run_dir: str, log_cb: Callable[[str], None]) -> None:
    candidates = ["Pastis", "Tmp-MM-Dir"]
    for entry in Path(run_dir).iterdir():
        if entry.is_dir() and entry.name.startswith("Homol"):
            candidates.append(entry.name)
    for name in candidates:
        target = Path(run_dir) / name
        if target.exists():
            try:
                shutil.rmtree(target)
                log_cb(f"Removed {target}")
            except Exception as exc:  # pragma: no cover
                log_cb(f"Could not remove {target}: {exc}")
