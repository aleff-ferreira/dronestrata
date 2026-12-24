# SPDX-License-Identifier: AGPL-3.0-or-later
"""A calm camera path through the space, built only from where the photos were taken.

The tour follows the photographer's own route with the hand shake removed and
the horizon held level. It also defines where a visitor may move: a tube around
that route, because a view from a place no photo ever stood has nothing
measured behind it.
"""
from __future__ import annotations

import math

import numpy as np

FPS = 30
SECONDS_PER_PHOTO = 0.32
MIN_SECONDS, MAX_SECONDS = 9.0, 80.0
JUMP = 5.0                # a step this many times the median starts a new shot
MIN_SHOT = 4
SHARP = 3                 # sharp photos in a row that a shot opens and closes on


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along the first axis with the weights renormalized at the ends."""
    count = len(values)
    if count < 3 or sigma <= 0:
        return values.copy()
    index = np.arange(count)
    weights = np.exp(-0.5 * ((index[:, None] - index[None, :]) / sigma) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ values


def _spline(points: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Catmull-Rom through ``points`` evaluated at fractional indices ``positions``."""
    last = len(points) - 1
    base = np.clip(np.floor(positions).astype(int), 0, max(0, last - 1))
    t = (positions - base)[:, None]
    p0 = points[np.clip(base - 1, 0, last)]
    p1 = points[base]
    p2 = points[np.clip(base + 1, 0, last)]
    p3 = points[np.clip(base + 2, 0, last)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t)


def _frame(position: np.ndarray, forward: np.ndarray, down_hint: np.ndarray) -> np.ndarray:
    """3x4 camera-to-world with x right, y down, z forward, level whenever the view allows it."""
    up = np.array([0.0, 1.0, 0.0])
    forward = forward / max(np.linalg.norm(forward), 1e-12)
    level = np.cross(forward, up)
    steep = abs(float(forward @ up))
    hinted = np.cross(down_hint, forward)
    if np.linalg.norm(hinted) < 1e-6:
        hinted = level
    if np.linalg.norm(level) < 1e-6:
        right = hinted
    else:
        level /= np.linalg.norm(level)
        hinted = hinted / np.linalg.norm(hinted)
        if hinted @ level < 0 and steep < 0.5:
            hinted = level
        # Looking far up or down there is no horizon to hold. Blend toward the photographer's roll.
        blend = min(1.0, max(0.0, (steep - 0.75) / 0.2))
        right = (1 - blend) * level + blend * hinted
    right /= max(np.linalg.norm(right), 1e-12)
    down = np.cross(forward, right)
    return np.column_stack((right, down, forward, position))


def _blurred(soft: list[bool]) -> int:
    """How many photos at the start of a shot come before the first sharp ones, at most a quarter of the shot."""
    for skipped in range(max(0, len(soft) - MIN_SHOT) // 4 + 1):
        if not any(soft[skipped:skipped + SHARP]):
            return skipped
    return 0


def build_tour(photos: list[dict], *, fps: int = FPS) -> dict:
    """Tour frames and the walkable tube from the ``joined`` photo entries of a solve description."""
    joined = sorted((p for p in photos if p.get("state") == "joined" and "c2w" in p), key=lambda p: p["order"])
    if len(joined) < MIN_SHOT:
        return {"schema": "dronestrata.scene-tour/v1", "fps": fps, "frames": [], "path": [], "radius": 0.0, "shots": []}
    matrices = np.array([np.asarray(p["c2w"], float).reshape(3, 4) for p in joined])
    centres, downs, forwards = matrices[:, :, 3], matrices[:, :, 1], matrices[:, :, 2]
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    typical = float(np.median(steps[steps > 0])) if (steps > 0).any() else 1.0
    cuts = [0] + [i + 1 for i, d in enumerate(steps) if d > JUMP * typical] + [len(joined)]
    shots = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= MIN_SHOT]
    if not shots:
        shots = [(0, len(joined))]
    # A walk is lost where the camera moved too fast, so a space often begins and ends on blurred photos. They
    # belong to the space, and nothing near them looks better than they do: the tour opens and closes on sharp ones.
    soft = ["soft" in p.get("flags", ()) for p in joined]
    shots = [(a + _blurred(soft[a:b]), b - _blurred(soft[a:b][::-1])) for a, b in shots]
    used = sum(b - a for a, b in shots)
    seconds = min(MAX_SECONDS, max(MIN_SECONDS, used * SECONDS_PER_PHOTO))

    # A 16:9 frame no wider than one photo, so the edges never leave what a photo saw.
    half_width = float(np.median([0.5 * p["width"] / p["focal"] for p in joined]))
    half_height = float(np.median([0.5 * p["height"] / p["focal"] for p in joined]))
    fov_y = math.degrees(2 * math.atan(min(half_height, half_width * 9 / 16)))
    fov_y = min(65.0, max(28.0, fov_y))

    frames, path, shot_records = [], [], []
    for a, b in shots:
        sigma = 1.5 if b - a < 20 else 2.5
        key_centres = _smooth(centres[a:b], sigma)
        key_forwards = _smooth(forwards[a:b], sigma)
        key_downs = _smooth(downs[a:b], sigma * 2)
        lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(key_centres, axis=0), axis=1))))
        count = max(2, int(round(seconds * fps * (b - a) / used)))
        # Ease in and out of every shot, constant speed between.
        u = np.linspace(0.0, 1.0, count)
        ramp = min(0.2, 1.5 * fps / count)
        eased = np.where(u < ramp, 0.5 * u * u / ramp,
                         np.where(u > 1 - ramp, 1 - ramp + (u - (1 - ramp)) - 0.5 * (u - (1 - ramp)) ** 2 / ramp,
                                  u - 0.5 * ramp))
        eased /= eased[-1] if eased[-1] > 0 else 1.0
        along = eased * lengths[-1]
        positions = np.interp(along, lengths, np.arange(b - a)) if lengths[-1] > 0 else np.linspace(0, b - a - 1, count)
        where = _spline(key_centres, positions)
        look = _spline(key_forwards, positions)
        roll = _spline(key_downs, positions)
        start = len(frames)
        for position, forward, down in zip(where, look, roll):
            frames.append({"c2w": [round(float(v), 6) for v in _frame(position, forward, down).reshape(-1)],
                           "fov_y": round(fov_y, 3)})
        shot_records.append({"first": start, "frames": count, "photos": [joined[a]["slot"], joined[b - 1]["slot"]]})
        path.append([[round(float(v), 5) for v in c] for c in key_centres])
    inner = np.concatenate([np.linalg.norm(np.diff(centres[a:b], axis=0), axis=1) for a, b in shots])
    radius = 0.75 * float(np.median(inner[inner > 0])) if (inner > 0).any() else 0.0
    return {"schema": "dronestrata.scene-tour/v1", "fps": fps, "frames": frames, "path": path,
            "radius": round(radius, 5), "shots": shot_records, "fov_y": round(fov_y, 3),
            "seconds": round(len(frames) / fps, 2)}
