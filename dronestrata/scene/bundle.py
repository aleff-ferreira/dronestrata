# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write the training bundle: undistorted photos, scene-frame cameras and solver points.

The bundle is the only thing the splat trainer reads. It is plain JSON, one
NumPy archive and JPEGs, so the trainer needs no solver code and no pickle.
Poses are already in the scene frame (Y up, camera spread normalized), which
keeps view-dependent colour valid without rotating it afterwards.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import FRAME
from .colmap_io import (camera_centre, pinhole_intrinsics, qvec_to_rotation, read_cameras, read_images,
                        read_points)
from .posegraph import Progress, Solve, SceneError, _counter, _run, apply_similarity, scene_camera_to_world

HOLD_EVERY = 8           # one photo in eight is withheld for the independent comparison
MIN_FOR_HOLD = 24        # smaller captures cannot spare photos
MAX_OBSERVATIONS = 4000  # solver points kept per photo as depth anchors
CHECK_SHARE = 0.1        # solver points withheld from fitting for the independent depth comparison
MIN_FOR_CHECK = 500      # smaller solves cannot spare points
CHECK_SEED = 0


def check_points(count: int, share: float = CHECK_SHARE, seed: int = CHECK_SEED) -> np.ndarray:
    """Solver points withheld from fitting for the independent depth comparison, as a boolean mask.

    A point stands for its whole track: the trainer starts no Gaussian from a withheld point and
    uses none of its observations as a depth anchor. The choice is uniform over the points and
    repeatable, so two fits of one solve are compared on exactly the same points.
    """
    mask = np.zeros(int(count), bool)
    if count < MIN_FOR_CHECK or share <= 0:
        return mask
    chosen = np.random.default_rng(seed).permutation(int(count))[:int(round(count * min(share, 0.5)))]
    mask[chosen] = True
    return mask


def held_slots(result: Solve, every: int = HOLD_EVERY) -> list[int]:
    """Photos withheld from fitting, spread evenly along the capture order.

    The first and last joined photos always train so the ends of a walk keep
    their only view. Returns an empty list when the capture is too small.
    """
    order = {p.slot: p.order for p in result.capture.photos}
    joined = sorted(result.groups[0], key=lambda slot: order[slot]) if result.groups else []
    if len(joined) < MIN_FOR_HOLD or every < 2:
        return []
    return [slot for index, slot in enumerate(joined)
            if index % every == every // 2 and 0 < index < len(joined) - 1]


def export_bundle(result: Solve, *, long_edge: int, progress: Progress | None = None,
                  every: int = HOLD_EVERY, check_share: float = CHECK_SHARE) -> dict:
    """Undistort the joined photos and describe them for the trainer. Returns the manifest."""
    if result.main_model is None or result.similarity is None:
        raise SceneError("solver_failed", "no model to export")
    work = result.work_dir
    report: Progress = progress or (lambda stage, done, total: None)
    target = work / "undistorted"
    if target.exists():
        raise SceneError("solver_failed", "undistorted folder already present")
    joined = len(result.groups[0])
    report("scene_prepare", 0, joined)
    _run(["image_undistorter", "--image_path", "images",
          "--input_path", str(result.main_model.relative_to(work)), "--output_path", "undistorted",
          "--output_type", "COLMAP", "--max_image_size", str(int(long_edge))],
         work / "undistort.log", cwd=work, timeout=3600,
         on_line=_counter(r"Undistorting image \[(\d+)/(\d+)\]",
                          lambda done, total: report("scene_prepare", done, total)))

    cameras = read_cameras(target / "sparse" / "cameras.bin")
    images = read_images(target / "sparse" / "images.bin")
    points = read_points(target / "sparse" / "points3D.bin")
    similarity = result.similarity
    scale = float(similarity["scale"])
    by_work = result.capture.by_work()
    held = set(held_slots(result, every))
    index = {int(pid): row for row, pid in enumerate(points["ids"])}

    frames, uvz, tracks, offsets = [], [], [], [0]
    for image in sorted(images.values(), key=lambda im: by_work[im["name"]].order):
        photo = by_work[image["name"]]
        camera = cameras[image["camera_id"]]
        fx, fy, cx, cy = pinhole_intrinsics(camera)
        matrix = scene_camera_to_world(similarity, image)
        ids = image["point_ids"]
        seen = ids >= 0
        rows = np.fromiter((index.get(int(i), -1) for i in ids[seen]), np.int64, int(seen.sum()))
        valid = rows >= 0
        rows = rows[valid]
        pixels = image["xys"][seen][valid]
        depth = (qvec_to_rotation(image["qvec"]) @ points["xyz"][rows].T + image["tvec"][:, None])[2] * scale
        inside = ((depth > 1e-6) & (pixels[:, 0] >= 0) & (pixels[:, 0] < camera["width"])
                  & (pixels[:, 1] >= 0) & (pixels[:, 1] < camera["height"]))
        anchors = np.column_stack((pixels[inside], depth[inside])).astype(np.float32)
        anchor_rows = rows[inside]
        if len(anchors) > MAX_OBSERVATIONS:
            # Keep the best-supported tracks. The order is deterministic.
            keep = np.argsort(-points["track_length"][rows[inside]], kind="stable")[:MAX_OBSERVATIONS]
            anchors, anchor_rows = anchors[np.sort(keep)], anchor_rows[np.sort(keep)]
        uvz.append(anchors)
        tracks.append(anchor_rows)
        offsets.append(offsets[-1] + len(anchors))
        frames.append({"slot": photo.slot, "order": photo.order, "file": "undistorted/images/" + image["name"],
                       "role": "held" if photo.slot in held else "train",
                       "width": camera["width"], "height": camera["height"],
                       "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                       "c2w": [float(v) for v in matrix.reshape(-1)],
                       "orientation": photo.orientation, "brightness": round(photo.brightness, 4),
                       "sharpness": photo.sharpness, "anchors": int(len(anchors))})

    xyz = apply_similarity(similarity, points["xyz"]).astype(np.float32)
    centres = np.array([apply_similarity(similarity, camera_centre(image)[None])[0] for image in images.values()])
    bundle = work / "bundle"
    bundle.mkdir(exist_ok=True)
    # ``anchor_point`` names the solver point behind every anchor, so a withheld point takes its
    # whole track with it. ``check`` marks the points the trainer must not learn from.
    check = check_points(len(xyz), check_share)
    np.savez(bundle / "points.npz", xyz=xyz, rgb=points["rgb"], error=points["error"].astype(np.float32),
             track_length=points["track_length"].astype(np.int32),
             anchors=np.concatenate(uvz) if uvz else np.zeros((0, 3), np.float32),
             anchor_offsets=np.asarray(offsets, np.int64),
             anchor_point=(np.concatenate(tracks) if tracks else np.zeros(0, np.int64)).astype(np.int32),
             check=check)
    radius = float(np.linalg.norm(centres - centres.mean(axis=0), axis=1).max()) if len(centres) else 1.0
    manifest = {"schema": "dronestrata.scene-bundle/v1", "frame": FRAME, "up": [0, 1, 0],
                "frames": frames, "points": int(len(xyz)), "camera_radius": radius,
                "held": sorted(held), "hold_every": every if held else 0,
                "check_points": int(check.sum()), "check_share": check_share if check.any() else 0,
                "long_edge": int(long_edge)}
    (bundle / "frames.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8")
    return manifest
