# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a scene job end to end and say only what was measured.

``solve_capture`` always runs: it shows where the cameras were and which photos
connected. ``build_scene`` runs only when the solve says the space is walkable
and a trainer is installed; it fits the splats in a separate interpreter,
relays its progress and checks every file it publishes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

from . import FRAME, SCHEMA
from .bundle import export_bundle
from .capture import Capture, CaptureError, intake, pack_thumbnails
from .posegraph import Progress, SceneError, Solve, describe, preview_points, solve
from .tour import build_tour

# View-dependent colour stops at the second band at every level. On the office reference set the
# third band added nothing on withheld photos (26.90 against 26.84 dB) while the browser pack, which
# carries two bands, then differed from the fitted scene (32 dB agreement instead of 53 dB).
QUALITY = {
    "draft": {"long_edge": 1024, "steps": 7000, "cap": 300_000, "sh_degree": 2, "completion_steps": 600,
              "tour_width": 1280},
    "standard": {"long_edge": 1600, "steps": 30000, "cap": 1_000_000, "sh_degree": 2, "completion_steps": 2000},
    "fine": {"long_edge": 2400, "steps": 40000, "cap": 2_000_000, "sh_degree": 2, "completion_steps": 3000},
}
TRAINER_TIMEOUT = 4 * 3600
# Files a finished scene may publish, and nothing else.
SCENE_FILES = ("splats.bin", "shading1.bin", "shading2.bin", "shading3.bin", "scene.ply", "tour.mp4", "poster.jpg")

Event = Callable[[dict], None]


def trainer_command() -> tuple[list[str], dict[str, str]] | None:
    """The separate interpreter that holds PyTorch and gsplat, or None when it is not installed."""
    python = os.environ.get("DRONESTRATA_SCENE_PYTHON", "")
    if not python or not Path(python).is_file():
        return None
    env = {key: value for key, value in os.environ.items()
           if key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "1",
                "MAX_JOBS": "3", "TORCH_CUDA_ARCH_LIST": os.environ.get("DRONESTRATA_SCENE_CUDA_ARCH", "8.9")})
    extensions = os.environ.get("DRONESTRATA_SCENE_EXTENSIONS")
    if extensions:
        env["TORCH_EXTENSIONS_DIR"] = extensions
    cuda = os.environ.get("DRONESTRATA_SCENE_CUDA_HOME")
    if cuda:
        env["CUDA_HOME"] = cuda
        env["PATH"] = f"{cuda}/bin:{Path(python).parent}:{env.get('PATH', '/usr/bin:/bin')}"
    return [python, "-I", "-B", str(Path(__file__).with_name("trainer.py"))], env


def solve_capture(photos_dir: Path, manifest: list[dict], work: Path, progress: Progress | None = None, *,
                  long_edge: int = 3200, gpu: bool = True,
                  on_view: Callable[[str, Path], object] | None = None) -> tuple[Solve, dict]:
    """Normalize the photos and solve the cameras. Writes the three preview files and returns their record.

    ``on_view(kind, path)`` is called the moment each preview exists: ``thumbs``
    before any solving, then ``cameras`` and ``points``.
    """
    report: Progress = progress or (lambda stage, done, total: None)
    show = on_view or (lambda kind, path: None)
    report("scene_intake", 0, len(manifest))
    capture = intake(photos_dir, manifest, work, long_edge=long_edge,
                     on_progress=lambda done, total: report("scene_intake", done, total))
    preview = work / "preview"
    preview.mkdir(exist_ok=True)
    thumbs = pack_thumbnails(work, capture, preview / "thumbs.bin")
    show("thumbs", preview / "thumbs.bin")
    result = solve(capture, work, report, gpu=gpu)
    description = describe(result)
    description["tour"] = build_tour(description["photos"])
    for photo in description["photos"]:
        photo.pop("name", None)          # the page already has the names the member chose to upload
    payload = json.dumps(description, separators=(",", ":")).encode()
    (preview / "cameras.json").write_bytes(payload)
    points = preview_points(result, preview / "points.bin")
    show("points", preview / "points.bin")
    show("cameras", preview / "cameras.json")
    return result, {"cameras": {"bytes": len(payload)}, "thumbs": thumbs, "points": points,
                    "verdict": result.verdict, "statistics": result.statistics, "seconds": result.seconds}


def build_scene(result: Solve, work: Path, *, quality: str = "standard", progress: Progress | None = None,
                on_event: Event | None = None, overrides: dict | None = None) -> dict:
    """Fit, measure and package the walkable scene. Returns the scene manifest."""
    report: Progress = progress or (lambda stage, done, total: None)
    notify: Event = on_event or (lambda event: None)
    if not result.verdict.get("walkable"):
        raise SceneError("not_walkable", result.verdict.get("code", ""))
    launch = trainer_command()
    if launch is None:
        raise SceneError("trainer_missing")
    settings = dict(QUALITY[quality])
    settings.update(overrides or {})
    long_edge = settings.pop("long_edge")
    started = time.monotonic()
    bundle = export_bundle(result, long_edge=long_edge, progress=report)
    description = describe(result)
    tour = build_tour(description["photos"])
    (work / "tour.json").write_text(json.dumps(tour, separators=(",", ":")) + "\n", encoding="utf-8")
    out = work / "scene"
    out.mkdir(exist_ok=True)
    settings.update({"tour": str(work / "tour.json") if tour["frames"] else None,
                     "ffmpeg": shutil.which("ffmpeg")})
    (work / "trainer.json").write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")

    command, env = launch
    stage = "scene_fit"
    report(stage, 0, settings["steps"])
    with (work / "trainer.log").open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen([*command, str(work), str(out), str(work / "trainer.json")], cwd=work, env=env,
                                   stdout=subprocess.PIPE, stderr=log, text=True, errors="replace")
        done_event = None
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                if time.monotonic() - started > TRAINER_TIMEOUT:
                    raise SceneError("trainer_timeout")
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                kind = event.get("event")
                if kind == "step":
                    stage = "scene_complete" if event.get("phase") == "complete" else "scene_fit"
                    report(stage, event["step"], event["total"])
                elif kind == "stage":
                    stage = event["stage"]
                    report(stage, None, None)
                elif kind == "loading":
                    report("scene_load", event["done"], event["total"])
                elif kind == "tour":
                    report("scene_tour", event["done"], event["total"])
                elif kind == "done":
                    done_event = event
                notify(event)
            code = process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            raise SceneError("trainer_timeout") from None
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if code != 0 or done_event is None:
        raise SceneError("trainer_failed", f"exit {code}")

    pack = json.loads((out / "pack.json").read_text(encoding="utf-8"))
    quality_record = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    files = {}
    for name in SCENE_FILES:
        path = out / name
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        recorded = pack["files"].get(name)
        if recorded and (recorded["sha256"] != digest or recorded["bytes"] != path.stat().st_size):
            raise SceneError("trainer_failed", f"{name} changed after it was written")
        files[name] = {"bytes": path.stat().st_size, "sha256": digest}
    if "splats.bin" not in files:
        raise SceneError("trainer_failed", "no scene pack")
    evidence = sorted(p.name for p in (out / "evidence").glob("held-*.jpg"))
    manifest = {
        "schema": SCHEMA, "frame": FRAME, "up": [0, 1, 0], "quality_level": quality,
        "count": pack["count"], "shading_degree": pack["shading_degree"], "shading_range": pack["shading_range"],
        "scale_range": pack["scale_range"], "colour_range": pack["colour_range"],
        "web_pack_agreement_db": pack["web_pack_agreement_db"], "files": files,
        "photos": {"joined": result.verdict["joined"], "total": result.verdict["photos"],
                   "training": sum(1 for f in bundle["frames"] if f["role"] == "train"),
                   "held": len(bundle["held"])},
        "quality": {key: quality_record.get(key) for key in ("protocol", "held", "fitted_sample", "completion",
                                                             "geometry", "steps", "gaussians", "fit_seconds",
                                                             "seconds", "peak_memory_mb")},
        "held_photos": quality_record.get("held_photos", []), "evidence": evidence,
        "tour": {"seconds": tour.get("seconds"), "radius": tour["radius"], "movie": pack.get("tour_movie")},
        "seconds": round(time.monotonic() - started, 1),
    }
    (out / "scene.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


__all__ = ["QUALITY", "Capture", "CaptureError", "SceneError", "build_scene", "solve_capture", "trainer_command"]
