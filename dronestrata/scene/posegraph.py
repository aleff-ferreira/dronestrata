# SPDX-License-Identifier: AGPL-3.0-or-later
"""Solve camera poses in a local frame and report which photos really connected.

The solver is the managed COLMAP build used by map jobs, driven here without
GPS, UTM or a survey. Its output is described, never embellished: a photo is
``joined`` only when incremental mapping registered it in the main group, a
separate group stays separate, and a suggested bridge names two real photos
with the number of verified matches between them (possibly zero).
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import FRAME
from .capture import ORIENTATION_UP, Capture, Photo, focal_prior_px
from .colmap_io import (camera_centre, focal_length, qvec_to_rotation, read_cameras, read_images,
                        read_match_graph, read_points, registered_count)

MIN_GROUP = 3            # COLMAP's smallest useful model
MIN_SPACE = 5            # fewer joined photos cannot describe a space
MIN_WALK = 8             # fewer joined photos are shown as cameras and points only
MIN_PARALLAX = 0.03      # camera spread relative to the median viewing distance
PREVIEW_POINTS = 40_000
FEATURES = 8192
FALLBACK_FOCAL_35MM = 26.0   # photos without lens data: the main camera of a phone or a small drone

Progress = Callable[[str, int | None, int | None], None]


class SceneError(RuntimeError):
    """A stage could not run to completion. ``code`` is safe to show to a member."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code = code


@dataclass
class Solve:
    capture: Capture
    work_dir: Path
    main_model: Path | None
    groups: list[list[int]]                 # slots, main group first
    unplaced: list[int]
    bridges: list[dict]
    similarity: dict | None                 # COLMAP frame -> scene frame
    statistics: dict
    verdict: dict
    seconds: dict = field(default_factory=dict)


def colmap_executable() -> Path:
    from dronestrata.paths import MANAGED_TOOLS_ROOT
    override = os.environ.get("DRONESTRATA_COLMAP")
    path = Path(override) if override else MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / "colmap"
    if not path.is_file():
        raise SceneError("solver_missing", str(path))
    return path


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.setdefault("OMP_NUM_THREADS", "8")
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _run(arguments: list[str], log: Path, *, cwd: Path, timeout: float,
         on_line: Callable[[str], None] | None = None) -> None:
    """Run one solver command inside the caller's process group and keep its log."""
    command = [str(colmap_executable()), *arguments, "--log_target", "stderr", "--log_color", "0"]
    started = time.monotonic()
    with log.open("w", encoding="utf-8", errors="replace") as sink:
        process = subprocess.Popen(command, cwd=cwd, env=_environment(), stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace")
        try:
            assert process.stdout is not None
            for line in process.stdout:
                sink.write(line)
                if on_line:
                    on_line(line)
                if time.monotonic() - started > timeout:
                    process.kill()
                    raise SceneError("solver_timeout", arguments[0])
            code = process.wait(timeout=max(1.0, timeout - (time.monotonic() - started)))
        except subprocess.TimeoutExpired:
            process.kill()
            raise SceneError("solver_timeout", arguments[0]) from None
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if code != 0:
        raise SceneError("solver_failed", f"{arguments[0]} exited with {code}")


def _counter(pattern: str, report: Callable[[int, int | None], None]) -> Callable[[str], None]:
    compiled = re.compile(pattern)

    def read(line: str) -> None:
        match = compiled.search(line)
        if match:
            values = [int(v) for v in match.groups() if v is not None]
            report(values[0], values[1] if len(values) > 1 else None)
    return read


def _features(capture: Capture, work: Path, progress: Progress, *, gpu: bool, threads: int) -> None:
    lists = work / "lists"
    lists.mkdir(exist_ok=True)
    done_before = 0
    total = len(capture.photos)
    for group in capture.groups:
        members = sorted((p for p in capture.photos if p.group == group["id"]), key=lambda p: p.slot)
        (lists / f"g{group['id']}.txt").write_text("".join(p.work + "\n" for p in members), encoding="utf-8")
        # One focal length, and two radial terms from twenty photos on. Separate focal lengths for
        # the two axes and tangential terms gave the solver room for calibrations no lens has.
        # Measured together with the two settings marked below: docs/explore-a-space.md.
        model = "RADIAL" if len(members) >= 20 else "SIMPLE_RADIAL"
        arguments = ["feature_extractor", "--database_path", "features.db", "--image_path", "images",
                     "--image_list_path", f"lists/g{group['id']}.txt",
                     "--ImageReader.single_camera", "1", "--ImageReader.camera_model", model,
                     "--FeatureExtraction.use_gpu", "1" if gpu else "0",
                     "--FeatureExtraction.num_threads", str(threads),
                     "--SiftExtraction.max_num_features", str(FEATURES)]
        priors = [f for f in (focal_prior_px(p) for p in members) if f]
        if priors and len(priors) == len(members):
            focal = float(np.median(priors))
            cx, cy = members[0].work_width / 2.0, members[0].work_height / 2.0
            params = [focal, cx, cy, 0, 0] if model == "RADIAL" else [focal, cx, cy, 0]
            arguments += ["--ImageReader.camera_params", ",".join(f"{v:.6f}" for v in params)]
            group["focal_prior_px"] = round(focal, 2)
        else:
            # No lens data. The solver would start from a long lens (1.2 times the long edge), far
            # from a phone or a small drone, and its first two photos cannot correct that. This is
            # a starting value only: it is refined like any other and is not marked as known.
            width, height = members[0].work_width, members[0].work_height
            start = FALLBACK_FOCAL_35MM / 43.2666 * float(np.hypot(width, height))
            arguments += ["--ImageReader.default_focal_length_factor", f"{start / max(width, height):.6f}"]
            group["focal_start_px"] = round(start, 2)
        group["camera_model"] = model
        base = done_before
        _run(arguments, work / f"features-g{group['id']}.log", cwd=work, timeout=1800,
             on_line=_counter(r"Processed file \[(\d+)/(\d+)\]",
                              lambda done, _total, base=base: progress("scene_features", base + done, total)))
        done_before += len(members)


def _match(work: Path, progress: Progress, *, gpu: bool, threads: int) -> None:
    def blocks(line: str) -> None:
        match = re.search(r"\[(\d+)/(\d+), (\d+)/(\d+)\]", line)
        if match:
            row, rows, column, columns = (int(v) for v in match.groups())
            progress("scene_matching", (row - 1) * columns + column, rows * columns)
    _run(["exhaustive_matcher", "--database_path", "features.db",
          "--FeatureMatching.use_gpu", "1" if gpu else "0",
          "--FeatureMatching.num_threads", str(threads)],
         work / "matching.log", cwd=work, timeout=3 * 3600, on_line=blocks)


def _map(work: Path, total: int, progress: Progress, *, threads: int) -> None:
    (work / "sparse").mkdir(exist_ok=True)
    best = 0

    def registered(line: str) -> None:
        nonlocal best
        match = re.search(r"num_reg_frames=(\d+)|Registering image #\d+ \((\d+)\)", line)
        if match:
            count = int(match.group(1) or match.group(2))
            # Later models restart at two. Report the largest group seen so far.
            if count > best:
                best = count
                progress("scene_solve", best, total)
    # A model may share any number of photos with earlier models. With the solver's limit of twenty,
    # a few small false starts were enough to stop the model that would have joined the whole space.
    _run(["mapper", "--database_path", "features.db", "--image_path", "images", "--output_path", "sparse",
          "--Mapper.multiple_models", "1", "--Mapper.min_model_size", str(MIN_GROUP),
          "--Mapper.max_model_overlap", str(max(20, total)),
          "--Mapper.random_seed", "0", "--Mapper.num_threads", str(threads),
          "--Mapper.ba_refine_principal_point", "0"],
         work / "mapper.log", cwd=work, timeout=4 * 3600, on_line=registered)


def _up_vector(images: dict, photos_by_work: dict[str, Photo]) -> tuple[np.ndarray, str]:
    """World up from camera roll. Handheld photos and gimbals keep the horizon level."""
    rights, ups = [], []
    for image in images.values():
        photo = photos_by_work.get(image["name"])
        hint = ORIENTATION_UP.get(photo.orientation if photo else 1, (0.0, -1.0))
        to_world = qvec_to_rotation(image["qvec"]).T
        up_camera = np.array([hint[0], hint[1], 0.0])
        right_camera = np.array([-hint[1], hint[0], 0.0])
        ups.append(to_world @ up_camera)
        rights.append(to_world @ right_camera)
    mean_up = np.mean(ups, axis=0)
    mean_up /= max(np.linalg.norm(mean_up), 1e-12)
    values, vectors = np.linalg.eigh(np.asarray(rights).T @ np.asarray(rights) / len(rights))
    # The level direction is the one every camera's right axis avoids. Trust it
    # only when the cameras looked in clearly different directions.
    if len(rights) >= 4 and values[0] < 0.25 * values[1]:
        up = vectors[:, 0]
        if up @ mean_up < 0:
            up = -up
        if up @ mean_up > 0.5:
            return up / np.linalg.norm(up), "level_horizon"
    return mean_up, "mean_camera_up"


def _similarity(images: dict, photos_by_work: dict[str, Photo]) -> dict:
    """Rotation, centre and scale taking the solver frame to a Y-up scene frame.

    ``x_scene = scale * rotation @ (x_solver - centre)``. Scale normalizes the
    camera spread for stable optimization. It carries no metric meaning.
    """
    centres = np.array([camera_centre(image) for image in images.values()])
    up, method = _up_vector(images, photos_by_work)
    centre = centres.mean(axis=0)
    first = next(iter(sorted(images.values(), key=lambda im: im["name"])))
    right = qvec_to_rotation(first["qvec"]).T[:, 0]
    x_axis = right - (right @ up) * up
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(up, [0.0, 0.0, 1.0])
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, up)
    rotation = np.stack((x_axis, up, z_axis))
    spread = float(np.median(np.linalg.norm(centres - centre, axis=1)))
    scale = 1.0 / spread if spread > 1e-9 else 1.0
    return {"rotation": rotation.tolist(), "centre": centre.tolist(), "scale": scale,
            "up_method": method, "frame": FRAME}


def apply_similarity(similarity: dict, points: np.ndarray) -> np.ndarray:
    rotation = np.asarray(similarity["rotation"], float)
    return similarity["scale"] * (np.asarray(points, float) - similarity["centre"]) @ rotation.T


def scene_camera_to_world(similarity: dict, image: dict) -> np.ndarray:
    """3x4 camera-to-world in the scene frame for a solver image entry."""
    rotation = np.asarray(similarity["rotation"], float)
    to_world = qvec_to_rotation(image["qvec"]).T
    centre = apply_similarity(similarity, camera_centre(image)[None])[0]
    return np.column_stack((rotation @ to_world, centre))


def _statistics(images: dict, points: dict) -> dict:
    centres = np.array([camera_centre(image) for image in images.values()])
    index = {int(pid): i for i, pid in enumerate(points["ids"])}
    depths, observed = [], []
    for image in images.values():
        ids = image["point_ids"]
        rows = np.fromiter((index.get(int(i), -1) for i in ids[ids >= 0]), dtype=np.int64, count=int((ids >= 0).sum()))
        rows = rows[rows >= 0]
        observed.append(int(len(rows)))
        if len(rows):
            camera = qvec_to_rotation(image["qvec"]) @ points["xyz"][rows].T + image["tvec"][:, None]
            depths.append(float(np.median(camera[2])))
    spread = float(np.linalg.norm(centres.max(axis=0) - centres.min(axis=0))) if len(centres) > 1 else 0.0
    depth = float(np.median(depths)) if depths else 0.0
    return {"points": int(len(points["ids"])),
            "reprojection_px": round(float(points["error"].mean()), 4) if len(points["ids"]) else None,
            "track_length": round(float(points["track_length"].mean()), 3) if len(points["ids"]) else None,
            "observed_points_median": int(np.median(observed)) if observed else 0,
            "weak_photos": int(sum(1 for n in observed if n < 60)),
            "camera_spread": round(spread, 6), "viewing_distance": round(depth, 6),
            "parallax": round(spread / depth, 5) if depth > 0 else 0.0}


def _bridges(capture: Capture, groups: list[list[int]], unplaced: list[int], database: Path) -> list[dict]:
    """For every photo set outside the main group, the two photos that come closest to connecting."""
    if not groups:
        return []
    by_work = capture.by_work()
    names, edges = read_match_graph(database)
    slot_of = {image_id: by_work[name].slot for image_id, name in names.items() if name in by_work}
    order = {p.slot: p.order for p in capture.photos}
    main = set(groups[0])
    links: dict[tuple[int, int], int] = {}
    for (first, second), inliers in edges.items():
        a, b = slot_of.get(first), slot_of.get(second)
        if a is None or b is None:
            continue
        links[(a, b)] = links[(b, a)] = inliers
    result = []
    outside = [("group", index, members) for index, members in enumerate(groups[1:], start=1)]
    outside += [("photo", None, [slot]) for slot in unplaced]
    for kind, index, members in outside:
        best = max(((links.get((a, b), 0), a, b) for a in main for b in members), default=(0, None, None))
        if best[0] > 0:
            matches, inside, away = best
        else:
            matches = 0
            inside, away = min(((a, b) for a in main for b in members),
                               key=lambda pair: (abs(order[pair[0]] - order[pair[1]]), pair))
        result.append({"kind": kind, "group": index, "photos": sorted(members), "from": int(inside),
                       "to": int(away), "matches": int(matches)})
    result.sort(key=lambda b: (-len(b["photos"]), b["to"]))
    return result


def judge(total: int, groups: list[list[int]], unplaced: list[int], parallax: float) -> dict:
    """What a solve supports, from counts alone. ``walkable`` gates the fitted scene.

    * ``unconnected``: no three photos agree on a shape.
    * ``no_parallax``: the camera turned on the spot, so depth is not measurable.
    * ``fragment``: a small part connected and most of the capture did not.
    * ``split``: a usable space, with more than a tenth of the photos outside it.
    * ``small``: everything connected but there are too few photos to walk through.
    * ``connected``: one space.
    """
    joined = len(groups[0]) if groups else 0
    if joined < MIN_GROUP:
        code = "unconnected"
    elif parallax < MIN_PARALLAX:
        code = "no_parallax"
    elif joined < MIN_SPACE and joined < total:
        code = "fragment"
    elif joined < 0.3 * total:
        code = "fragment"
    elif total - joined > max(2, round(0.1 * total)):
        code = "split" if joined >= MIN_WALK else "fragment"
    elif joined < MIN_WALK:
        code = "small"
    else:
        code = "connected"
    return {"code": code, "joined": joined, "photos": total,
            "separate": sum(len(g) for g in groups[1:]), "unplaced": len(unplaced),
            "walkable": code in ("connected", "split")}


def solve(capture: Capture, work_dir: Path, progress: Progress | None = None, *,
          gpu: bool = True, threads: int = 8) -> Solve:
    """Extract, match and map in a local frame. Never raises for a weak capture: it reports one."""
    work = Path(work_dir)
    report: Progress = progress or (lambda stage, done, total: None)
    total = len(capture.photos)
    seconds: dict[str, float] = {}
    if total < MIN_GROUP:
        verdict = {"code": "too_few", "joined": 0, "photos": total, "separate": 0, "unplaced": total,
                   "walkable": False}
        return Solve(capture, work, None, [], [p.slot for p in capture.photos], [], None, {}, verdict, seconds)
    database = work / "features.db"
    if database.exists():
        database.unlink()
    for stage, action in (("scene_features", lambda: _features(capture, work, report, gpu=gpu, threads=threads)),
                          ("scene_matching", lambda: _match(work, report, gpu=gpu, threads=threads)),
                          ("scene_solve", lambda: _map(work, total, report, threads=threads))):
        started = time.monotonic()
        report(stage, 0 if stage != "scene_matching" else None, total if stage != "scene_matching" else None)
        action()
        seconds[stage] = round(time.monotonic() - started, 2)
    return conclude(capture, work, seconds)


def conclude(capture: Capture, work_dir: Path, seconds: dict | None = None) -> Solve:
    """Read the solver's models in a work folder and say what they support. Runs no solver."""
    work = Path(work_dir)
    seconds = dict(seconds or {})
    total = len(capture.photos)
    database = work / "features.db"
    by_work = capture.by_work()
    models = sorted((p for p in (work / "sparse").iterdir() if registered_count(p) >= 2),
                    key=lambda p: (-registered_count(p), p.name))
    groups: list[list[int]] = []
    taken: set[int] = set()
    main_model = None
    for model in models:
        names = [image["name"] for image in read_images(model / "images.bin", with_points=False).values()]
        slots = sorted({by_work[n].slot for n in names if n in by_work} - taken)
        if not groups:
            main_model = model
        elif len(slots) < 2:
            continue
        groups.append(slots)
        taken.update(slots)
    unplaced = sorted(p.slot for p in capture.photos if p.slot not in taken)
    joined = len(groups[0]) if groups else 0
    statistics: dict = {}
    similarity = None
    if main_model is not None:
        images = read_images(main_model / "images.bin")
        points = read_points(main_model / "points3D.bin")
        cameras = read_cameras(main_model / "cameras.bin")
        statistics = _statistics(images, points)
        statistics["cameras"] = [{"id": cid, "model": c["model"], "width": c["width"], "height": c["height"],
                                  "focal_px": round(focal_length(c), 3)} for cid, c in sorted(cameras.items())]
        similarity = _similarity(images, by_work)
    bridges = _bridges(capture, groups, unplaced, database) if groups else []

    verdict = judge(total, groups, unplaced, statistics.get("parallax", 0.0))
    result = Solve(capture, work, main_model, groups, unplaced, bridges, similarity, statistics, verdict, seconds)
    (work / "solve.json").write_text(json.dumps(describe(result), indent=1) + "\n", encoding="utf-8")
    state = {"main_model": str(main_model.relative_to(work)) if main_model is not None else None,
             "groups": groups, "unplaced": unplaced, "bridges": bridges, "similarity": similarity,
             "statistics": statistics, "verdict": verdict, "seconds": seconds}
    (work / "solve-state.json").write_text(json.dumps(state) + "\n", encoding="utf-8")
    return result


def load_solve(work_dir: Path) -> Solve:
    """Reopen a finished solve from its work folder."""
    work = Path(work_dir)
    capture = Capture.from_json(json.loads((work / "capture.json").read_text(encoding="utf-8")))
    state = json.loads((work / "solve-state.json").read_text(encoding="utf-8"))
    main_model = work / state["main_model"] if state["main_model"] else None
    return Solve(capture, work, main_model, state["groups"], state["unplaced"], state["bridges"],
                 state["similarity"], state["statistics"], state["verdict"], state["seconds"])


def describe(result: Solve) -> dict:
    """The owner-visible description of a solve: every photo, its state and its measured pose."""
    state: dict[int, tuple[str, int | None]] = {}
    for index, members in enumerate(result.groups):
        for slot in members:
            state[slot] = ("joined" if index == 0 else "separate", index)
    poses: dict[int, dict] = {}
    if result.main_model is not None and result.similarity is not None:
        by_work = result.capture.by_work()
        cameras = read_cameras(result.main_model / "cameras.bin")
        for image in read_images(result.main_model / "images.bin", with_points=False).values():
            photo = by_work.get(image["name"])
            if photo is None or state.get(photo.slot, ("", None))[0] != "joined":
                continue
            camera = cameras[image["camera_id"]]
            matrix = scene_camera_to_world(result.similarity, image)
            poses[photo.slot] = {"c2w": [round(float(v), 6) for v in matrix.reshape(-1)],
                                 "focal": round(focal_length(camera), 3),
                                 "width": camera["width"], "height": camera["height"]}
    photos = []
    for photo in sorted(result.capture.photos, key=lambda p: p.slot):
        kind, group = state.get(photo.slot, ("unplaced", None))
        entry = {"slot": photo.slot, "name": photo.name, "order": photo.order, "state": kind, "group": group,
                 "orientation": photo.orientation, "flags": photo.flags, "lens": photo.group}
        entry.update(poses.get(photo.slot, {}))
        photos.append(entry)
    return {"schema": "dronestrata.scene-preview/v1", "frame": FRAME, "up": [0, 1, 0],
            "order_source": result.capture.order_source, "lenses": result.capture.groups,
            "photos": photos, "bridges": result.bridges, "statistics": result.statistics,
            "verdict": result.verdict, "seconds": result.seconds,
            "up_method": (result.similarity or {}).get("up_method")}


def preview_points(result: Solve, target: Path, limit: int = PREVIEW_POINTS) -> dict:
    """Write the best-supported sparse points in the scene frame: float32 xyz then uint8 rgb per point."""
    if result.main_model is None or result.similarity is None:
        return {"count": 0, "bytes": 0}
    points = read_points(result.main_model / "points3D.bin")
    keep = np.lexsort((points["error"], -points["track_length"]))[:limit]
    xyz = apply_similarity(result.similarity, points["xyz"][keep]).astype("<f4")
    rgb = points["rgb"][keep]
    payload = struct.pack("<4sI", b"DSPT", len(keep)) + xyz.tobytes() + rgb.tobytes()
    temporary = target.with_name(target.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(target)
    return {"count": int(len(keep)), "bytes": len(payload)}
