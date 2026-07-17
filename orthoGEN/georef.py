# SPDX-License-Identifier: AGPL-3.0-or-later
import os
import queue
import shutil
import subprocess
import threading
from typing import Dict, Generator, Optional

try:  # Installed package
    from .utils import (
        MEMORY_GUARD_EXIT_CODE,
        ProcessMemorySafetyStop,
        StopRequested,
        external_process_memory_guard_kwargs,
        guarded_popen,
        terminate_process_tree,
    )
except ImportError:  # Legacy direct import
    from utils import (  # type: ignore
        MEMORY_GUARD_EXIT_CODE,
        ProcessMemorySafetyStop,
        StopRequested,
        external_process_memory_guard_kwargs,
        guarded_popen,
        terminate_process_tree,
    )


def _run_cmd(cmd, workdir, log_cb, stop_event) -> Generator[Dict, None, None]:
    proc: Optional[subprocess.Popen] = None
    try:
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
            bufsize=1,
            **external_process_memory_guard_kwargs(),
            **popen_kwargs,
        )
        assert proc.stdout is not None
        output: queue.Queue[Optional[str]] = queue.Queue(maxsize=2000)
        output_tail: list[str] = []

        def drain() -> None:
            try:
                for line in iter(proc.stdout.readline, ""):
                    output.put(line.rstrip())
            finally:
                output.put(None)

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        saw_eof = False
        while not saw_eof or proc.poll() is None:
            if stop_event and stop_event.is_set():
                log_cb("[georef] Stop requested; terminating georef command.")
                terminate_process_tree(proc)
                raise StopRequested()
            try:
                line = output.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                saw_eof = True
            elif line:
                output_tail.append(line)
                del output_tail[:-30]
                log_cb(line)
                yield {"log": line}
        proc.wait()
        reader.join(timeout=2)
        if proc.returncode == MEMORY_GUARD_EXIT_CODE:
            raise ProcessMemorySafetyStop.from_output("MicMac georeferencing", output_tail)
        if proc.returncode:
            raise RuntimeError(f"Command failed with exit {proc.returncode}")
    except StopRequested:
        raise
    except Exception as exc:
        log_cb(f"[georef] Command error: {' '.join(cmd)} -> {exc}")
        yield {"log": str(exc)}
        raise
    yield {"log": " ".join(cmd)}


def georeference_orientation(
    mode: str,
    pattern: str,
    workdir: str,
    ori_in: str,
    log_cb,
    stop_event=None,
    gcp_def: Optional[str] = None,
    gcp_meas: Optional[str] = None,
    gcp_sigma_img: float = 0.01,
    gcp_sigma_obj: float = 0.5,
    gps_sigma: Optional[float] = None,
) -> Generator[Dict, None, None]:
    if mode == "gps":
        mode = "exif"
    if mode in (None, "none"):
        return
    if mode == "gcp":
        if not gcp_def or not gcp_meas:
            log_cb("[georef] Missing GCP definition or measurement files.")
            yield {"log": "GCP files missing; georeferencing was rejected."}
            raise ValueError("GCP georeferencing requires both the point definition and image measurements.")
        log_cb("[georef] Running GCPBascule + Campari")
        yield from _run_cmd(
            ["mm3d", "GCPBascule", pattern, ori_in, "GeoInit", gcp_def, gcp_meas],
            workdir,
            log_cb,
            stop_event,
        )
        yield from _run_cmd(
            [
                "mm3d",
                "Campari",
                pattern,
                "GeoInit",
                "GeoFinal",
                f"GCP=[{gcp_def},{gcp_sigma_img},{gcp_meas},{gcp_sigma_obj}]",
                "AllFree=true",
            ],
            workdir,
            log_cb,
            stop_event,
        )
        yield {"log": "Georeferencing via GCP completed (GeoFinal)."}
        return

    if mode == "exif":
        log_cb("[georef] GPS georeferencing via XifGps2Xml + CenterBascule.")
        try:
            # Informational text dump of the embedded GPS (handy for debugging).
            yield from _run_cmd(["mm3d", "XifGps2Txt", pattern], workdir, log_cb, stop_event)
        except Exception as exc:
            log_cb(f"[georef] XifGps2Txt note: {exc} (continuing).")
        try:
            # Build a real GPS ORIENTATION in a local tangent (RTL) metric frame.
            # CenterBascule requires an orientation DIRECTORY as its GPS argument; the
            # previous code passed the raw GpsInit.txt, which MicMac rejected with
            # "Ori name is not a valid existing directory". That also left the model
            # at an arbitrary relative scale, which made dense matching (Malt) build a
            # gigantic DSM grid and abort with std::bad_alloc.
            yield from _run_cmd(["mm3d", "XifGps2Xml", pattern, "RAWGNSS_N"], workdir, log_cb, stop_event)
            yield from _run_cmd(
                ["mm3d", "CenterBascule", pattern, ori_in, "RAWGNSS_N", "GeoInit"],
                workdir, log_cb, stop_event,
            )
            geo_ori = "GeoInit"
            # Optional GPS-weighted bundle refinement. If Campari cannot converge on
            # this network, GeoInit is already a valid metric georeferenced
            # orientation, so fall back to it instead of failing the whole build.
            try:
                sigma = gps_sigma if gps_sigma else 5
                yield from _run_cmd(
                    ["mm3d", "Campari", pattern, "GeoInit", "GeoFinal", f"EmGPS=[RAWGNSS_N,{sigma}]"],
                    workdir, log_cb, stop_event,
                )
                geo_ori = "GeoFinal"
            except Exception as exc:
                log_cb(f"[georef] Campari GPS refinement failed ({exc}); using georeferenced GeoInit.")
            # Downstream expects Ori-GeoFinal; guarantee it exists whichever step
            # produced the last valid georeferenced orientation.
            geofinal_dir = os.path.join(workdir, "Ori-GeoFinal")
            if geo_ori != "GeoFinal" or not os.path.isdir(geofinal_dir):
                src = os.path.join(workdir, f"Ori-{geo_ori}")
                if os.path.isdir(src):
                    if os.path.isdir(geofinal_dir):
                        shutil.rmtree(geofinal_dir, ignore_errors=True)
                    shutil.copytree(src, geofinal_dir)
            yield {"log": f"Georeferencing via EXIF completed ({geo_ori})."}
            return
        except Exception as exc:
            log_cb(f"[georef] GPS georef failed: {exc}")
            yield {"log": "GPS georef failed; the orthomosaic cannot be tagged with GPS coordinates."}
            raise

    log_cb(f"[georef] Unknown georef mode: {mode}")
    yield {"log": f"Unknown georef mode: {mode}; georeferencing was rejected."}
    raise ValueError(f"Unknown georeferencing mode: {mode}")
