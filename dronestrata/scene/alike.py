# SPDX-License-Identifier: AGPL-3.0-or-later
"""The same place, or one that only looks alike?

Two photos that a solve puts side by side should see the same things. If they really show one place, most of
the details that one of them sees and the other should see too are seen by both. If the solver was taken in by
a second door like the first, only what the two doors have in common matches: the frame and the handle, but
not the notice beside it, the stain on the floor or the grain of the wall.

The two cases lie far apart. In stretches of two walks with a reference path, solved with every match, photos
of one place shared 0.42 to 0.72 of those details (nine in ten; half of them more than 0.57), and photos of
places that look alike 0.00 to 0.11 (half of them less than 0.02). None of 12,700 look-alike pairs shared a
quarter of the details and 40 surface points as well. docs/explore-a-space.md has the measurements.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .colmap_io import camera_centre, focal_length, qvec_to_rotation

SAME = 0.25         # share of the common details from which on two photos show the same place
NEAR = 0.35         # side by side: no further apart than this part of the distance to the nearer things they show
TURNED = 25.0       # and no further turned from one another, in degrees
FEW = 30            # photos that see fewer surface points say nothing
SETTLED = 0.03      # look-alikes among the photos side by side that say nothing yet: a passer-by, a lamp, a blurred photo
LINKS = 3           # pairs of photos that must show the same place to join two pieces of a solve
SHARED = 40         # and the surface points those pairs must have in common


def side_by_side(images: list[dict], points: dict, cameras: dict) -> np.ndarray:
    """Every two photos that a solve puts side by side: ``(row, row, share of the details in common, points in common)``.

    A row is a position in ``images``. The share is of the surface points one photo sees that fall inside the
    other as solved, taken from whichever side sees less that the other lacks.
    """
    by_id = np.argsort(points["ids"])
    ids, xyz = np.asarray(points["ids"])[by_id], np.asarray(points["xyz"], float)[by_id]
    turn = np.array([qvec_to_rotation(image["qvec"]) for image in images]).reshape(-1, 3, 3)
    shift = np.array([image["tvec"] for image in images], float).reshape(-1, 3)
    centre = np.array([camera_centre(image) for image in images], float).reshape(-1, 3)
    seen, near = [], np.full(len(images), np.nan)
    for i, image in enumerate(images):
        own = np.unique(image["point_ids"][image["point_ids"] >= 0])
        at = np.searchsorted(ids, own)
        rows = at[(at < len(ids)) & (ids[np.minimum(at, len(ids) - 1)] == own)] if len(ids) else np.zeros(0, int)
        seen.append(rows)
        if len(rows) >= FEW:
            near[i] = np.percentile(xyz[rows] @ turn[i][2] + shift[i, 2], 25)
    axis = turn[:, 2]
    turned = np.degrees(np.arccos(np.clip(axis @ axis.T, -1.0, 1.0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        apart = np.linalg.norm(centre[:, None] - centre[None], axis=2) / np.minimum(near[:, None], near[None])
        beside = np.triu((turned < TURNED) & (apart >= 0) & (apart < NEAR), 1)
    lens = [(focal_length(camera), camera["width"], camera["height"]) for camera in (cameras[image["camera_id"]] for image in images)]
    found = []
    for i, j in np.argwhere(beside):
        common, shares = None, []
        for one, other in ((i, j), (j, i)):
            view = xyz[seen[one]] @ turn[other].T + shift[other]
            view = view[view[:, 2] > 0.05 * near[other]]
            focal, width, height = lens[other]
            # A little inside the edge, where a detail is still found whole.
            inside = int(((np.abs(view[:, 0]) * focal < 0.47 * width * view[:, 2])
                          & (np.abs(view[:, 1]) * focal < 0.47 * height * view[:, 2])).sum())
            if inside < 20:
                break
            if common is None:
                common = len(np.intersect1d(seen[one], seen[other], assume_unique=True))
            shares.append(common / inside)
        if len(shares) == 2:
            found.append((i, j, max(shares), common))
    return np.array(found, float).reshape(-1, 4)


def contradicted(beside: np.ndarray, one: list[int], other: list[int]) -> bool:
    """Whether more photos of the two pieces that stand side by side look alike than show the same place."""
    if not len(beside):
        return False
    first, second = beside[:, 0].astype(int), beside[:, 1].astype(int)
    across = (np.isin(first, one) & np.isin(second, other)) | (np.isin(first, other) & np.isin(second, one))
    unlike = int((beside[across, 2] < SAME).sum())
    return unlike >= LINKS and unlike > int(across.sum()) - unlike


def in_place(piece: list[int], beside: np.ndarray) -> list[int]:
    """The piece without the photos that share little with most of the photos beside them: those stand elsewhere.

    Should more than a few look-alikes remain even so, the photos with most of them go too, until few are left.
    """
    kept = set(piece)
    if not len(beside):
        return sorted(kept)
    first, second, same = beside[:, 0].astype(int), beside[:, 1].astype(int), beside[:, 2] >= SAME
    among = np.isin(first, piece) & np.isin(second, piece)
    first, second, same = first[among], second[among], same[among]
    size = max(piece) + 1
    while not same.all():
        unlike = np.bincount(first[~same], minlength=size) + np.bincount(second[~same], minlength=size)
        like = np.bincount(first[same], minlength=size) + np.bincount(second[same], minlength=size)
        doubt = (unlike >= LINKS) & (unlike > like)
        if not doubt.any():
            if int((~same).sum()) <= max(LINKS - 1, SETTLED * len(same)):
                break
            doubt = unlike > 0
        worst = int(np.where(doubt, unlike - like, -np.inf).argmax())
        kept.discard(worst)
        left = (first != worst) & (second != worst)
        first, second, same = first[left], second[left], same[left]
    return sorted(kept)


def _common(shared: list[np.ndarray]) -> int:
    """How many points tie two pieces together, given what each two photos of the same place have in common."""
    return len(np.unique(np.concatenate(shared))) if len(shared) >= LINKS else 0


def rejoin(pieces: list[list[int]], beside: np.ndarray, seen_by: list[np.ndarray],
           holds: Callable[[list[int], list[int]], bool] | None = None) -> list[list[int]]:
    """Put pieces of one solve together again where photos of both show the same place.

    A cut says that the way between two photos is not proven. Photos of both sides that stand side by side
    and share their details prove it, whenever they were taken. Two pieces only come together if the whole
    ``holds``; the ones with most in common go first, so that a small piece can lead from one to the next.
    """
    members = {number: sorted(piece) for number, piece in enumerate(pieces)}
    piece_of = {row: number for number, piece in members.items() for row in piece}
    links: dict[tuple[int, int], list[np.ndarray]] = {}
    for i, j, share, _ in beside:
        a, b = piece_of.get(int(i)), piece_of.get(int(j))
        if share >= SAME and a is not None and b is not None and a != b:
            links.setdefault((min(a, b), max(a, b)), []).append(np.intersect1d(seen_by[int(i)], seen_by[int(j)], assume_unique=True))
    common = {pair: _common(shared) for pair, shared in links.items()}
    while common:
        a, b = pair = max(common, key=lambda pair: (common[pair], pair))
        if common[pair] < SHARED:
            break
        if holds is not None and not holds(members[a], members[b]):
            common[pair] = 0                                               # not as they are: asked again once one of them has grown
            continue
        members[a] = sorted(members[a] + members.pop(b))
        del links[pair], common[pair]
        for old in [other for other in links if b in other]:
            c = old[0] if old[1] == b else old[1]
            links.setdefault((min(a, c), max(a, c)), []).extend(links.pop(old))
            del common[old]
        common.update({other: _common(shared) for other, shared in links.items() if a in other})
    return [members[number] for number in sorted(members)]
