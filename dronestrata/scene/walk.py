# SPDX-License-Identifier: AGPL-3.0-or-later
"""Look-alike places are not the same place.

The two ends of a corridor, two floors of a stair, one door and the next: photos of them match, and a
solver that is shown every match folds the walk onto itself, with a small error and a wrong shape.
For photos taken in order the walk itself is evidence, and this module makes the solver respect it:

1. solve from photos taken shortly after one another only;
2. cut that solve wherever the camera would have had to leap although the pictures show no such leap,
   wherever next to no surface points tie one side to the other, for there the mapper only guesses, and
   wherever too few of them hand the size of one side over to the other (sizes.py). A stretch in the
   middle must hold as well: where a walk passes a place twice, the two passes hold each other and say
   nothing about what lies between them;
3. believe a match between distant moments only where the first solve already puts the two matched
   surfaces about where each other are, allowing for the error a walk of that length gathers;
4. solve again from the near matches and the believed ones, cut again, and judge again on that better
   solve, a few times at most. The most whole of these is kept; the first solve, which saw no return,
   stands only if they tore the walk badly.

The photos hold a second kind of evidence, which needs no order: photos of one place share most of their
details, photos of places that look alike hardly any (alike.py). So a place is first solved with every
match. If nothing in it looks alike, that is the answer, in whatever order the photos were taken: round a
desk, or a few from each corner of a room. Otherwise the walk decides; and where the walk leaves more in
pieces than the photos do, the look-alikes are taken out and the rest is solved again until none is left.
Pieces come together again only through photos of one place, and a photo that shares little with those
beside it is left out. Photos that arrive in any order tell the order of the walk themselves (sequence.py).

Parts that nothing trustworthy connects stay apart. That is the honest answer for a member, who can
film the missing passage again; a space bent by metres is not. Measured on nine one-minute stretches of
two real phone walks against another tracker on the same rig: docs/explore-a-space.md.
"""
from __future__ import annotations

import shutil
import sqlite3
import struct
from pathlib import Path
from typing import Callable

import numpy as np

from . import alike
from .colmap_io import camera_centre, focal_length, qvec_to_rotation, read_cameras, read_images, read_points, registered_count
from .sizes import Sizes

REACH = 5               # photos before and after that count as "shortly after one another"
LEAST_MATCHES = 15      # what the solver itself asks of a pair
LEAP = 3.0              # a step this many times the usual pace on both sides of it is no walk
SEEN_LEAP = 2.0         # unless the view itself moved this many times as far as usual: then someone did walk on
BESIDE = 8              # steps looked at on each side of one to know the usual pace
HOLD = 10               # surface points that must tie the two sides of a step together
LONG = 40               # and across such a leap
AMID = 20               # points that a stretch in the middle of a walk must have in common with the rest of it
DRIFT = 0.12            # error a first solve may gather, as a part of the way walked
NEAR_ENOUGH = 0.5       # and as a part of the distance to what the photos show
IN_ORDER = 0.6          # share of neighbouring photos that must match for the order to mean a walk
SMALLEST = 3            # photos of the smallest part worth keeping
ROUNDS = 3              # times the distant matches are judged again on a better solve
STAND = 2 / 3           # the first solve, which saw no return, stands only if the later ones hold less than this part of it
MORE = 2                # further rounds while matches that were believed turn out to be look-alikes
WHOLE = 0.9             # a solve with every match that holds this part of the photos together needs no second opinion
FREE = 6                # times a place is solved again without the look-alikes found so far
_MAX_ID = 2147483647
_NO_POINT = 0xFFFFFFFFFFFFFFFF


def read_pairs(database: Path) -> dict[int, tuple[int, int, int]]:
    """``{pair_id: (image_id, image_id, verified matches)}`` of a solver database."""
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall()
    return {int(pid): (int(pid) // _MAX_ID, int(pid) % _MAX_ID, int(count)) for pid, count in rows}


def image_order(database: Path, order: dict[str, int]) -> dict[int, int]:
    """``{image_id: place in the capture}`` for the photos of a solver database."""
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        return {int(i): order[name] for i, name in db.execute("SELECT image_id, name FROM images") if name in order}


def in_order(pairs: dict, place: dict[int, int]) -> float:
    """How much of the capture is a walk: the share of neighbouring photos that match each other."""
    if len(place) < 2:
        return 0.0
    linked = {min(place[a], place[b]) for a, b, count in pairs.values()
              if a in place and b in place and abs(place[a] - place[b]) == 1 and count >= LEAST_MATCHES}
    return len(linked) / (len(place) - 1)


def keep_pairs(source: Path, target: Path, wanted: Callable[[int, int], bool]) -> int:
    """Copy a solver database without the pairs that are not wanted. Returns how many remain."""
    for side in ("", "-wal", "-shm"):
        Path(str(target) + side).unlink(missing_ok=True)
    origin = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    db = sqlite3.connect(target)
    try:
        origin.backup(db)
        drop = [(pid,) for pid, (a, b, _) in read_pairs(source).items() if not wanted(a, b)]
        for table in ("two_view_geometries", "matches"):
            db.executemany(f"DELETE FROM {table} WHERE pair_id=?", drop)
        db.commit()
        return int(db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0])
    finally:
        db.close()
        origin.close()


def paces(steps: np.ndarray) -> np.ndarray:
    """Each step of a walk against the usual one on both sides of it (the longer of the two). Unknown steps (nan) say nothing."""
    out = np.zeros(len(steps))
    for i, step in enumerate(steps):
        beside = [part[np.isfinite(part)] for part in (steps[max(0, i - BESIDE):i], steps[i + 1:i + 1 + BESIDE])]
        usual = [float(np.median(part)) for part in beside if len(part) >= 3]
        if usual and np.isfinite(step):
            out[i] = step / max(max(usual), 1e-12)
    return out


def view_shift(before: np.ndarray, after: np.ndarray) -> float:
    """How far a view moved: the median angle between matched directions once the best rotation is taken out.

    Turning on the spot leaves nothing. Walking leaves parallax, and the further the walk, the more of it.
    """
    weight = np.ones(len(before))
    for _ in range(12):                                                    # towards the rotation most matches agree on
        u, _, vt = np.linalg.svd((after * weight[:, None]).T @ before)
        rotation = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
        left = np.linalg.norm(after - before @ rotation.T, axis=1)
        weight = 1.0 / np.maximum(left, 1e-3)
    return float(np.median(left))


class Views:
    """What the matched photos themselves say about the way between them, whatever a solve makes of it."""

    def __init__(self, database: Path, order: dict[str, int]):
        self.database = database
        self.image = {spot: image_id for image_id, spot in image_order(database, order).items()}

    def between(self, cameras: dict[int, dict]) -> Callable[[int, int], float]:
        """``moved(place, place)`` through these lenses, nan where the two photos hardly match.

        Every photo is read through its own lens: one capture may mix wide and long ones, and photos of several sizes.
        """
        usual = float(np.median([focal_length(camera) / max(camera["width"], camera["height"]) for camera in cameras.values()]))
        with sqlite3.connect(f"file:{self.database}?mode=ro", uri=True) as db:
            lens = {int(i): (w / 2.0, h / 2.0, focal_length(cameras[own]) if own in cameras else usual * max(w, h)) for i, own, w, h in
                    db.execute("SELECT image_id, camera_id, width, height FROM images JOIN cameras USING (camera_id)")}
        rays: dict[int, np.ndarray] = {}
        known: dict[tuple[int, int], float] = {}

        def directions(db, image_id):
            if image_id not in rays:
                rows, columns, data = db.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (image_id,)).fetchone()
                at = (np.frombuffer(data, np.float32).reshape(rows, columns)[:, :2] - lens[image_id][:2]) / lens[image_id][2]
                ray = np.column_stack((at, np.ones(rows)))
                rays[image_id] = ray / np.linalg.norm(ray, axis=1)[:, None]
            return rays[image_id]

        def moved(one: int, other: int) -> float:
            if (one, other) not in known:
                a, b = sorted((self.image[one], self.image[other]))
                with sqlite3.connect(f"file:{self.database}?mode=ro", uri=True) as db:
                    found = db.execute("SELECT rows, data FROM two_view_geometries WHERE pair_id=?", (a * _MAX_ID + b,)).fetchone()
                    if found and found[0] >= LEAST_MATCHES:
                        pairs = np.frombuffer(found[1], np.uint32).reshape(-1, 2)
                        known[one, other] = view_shift(directions(db, a)[pairs[:, 0]], directions(db, b)[pairs[:, 1]])
                    else:
                        known[one, other] = float("nan")
            return known[one, other]
        return moved


def ties(seen_by: list[np.ndarray], least: int = 2) -> np.ndarray:
    """How many surface points hold the two sides of every step of a walk together.

    ``seen_by`` lists the points each photo sees, in the order of the walk. A point counts for a step
    when at least ``least`` photos on either side see it. With two, both sides know its distance, and
    the size of the one carries over to the other.
    """
    count = len(seen_by)
    if count < 2:
        return np.zeros(0, int)
    where = np.concatenate([np.full(len(points), i) for i, points in enumerate(seen_by)])
    which = np.concatenate(seen_by)
    order = np.lexsort((where, which))
    where, which = where[order], which[order]
    starts = np.flatnonzero(np.concatenate(([True], which[1:] != which[:-1])))
    ends = np.concatenate((starts[1:], [len(which)]))
    enough = ends - starts >= 2 * least
    change = np.zeros(count + 1, int)
    np.add.at(change, where[starts[enough] + least - 1], 1)            # from the second photo that sees it
    np.add.at(change, where[ends[enough] - least], -1)                 # up to the last but one
    return np.cumsum(change)[:count - 1]


def ties_of_stretches(seen_by: list[np.ndarray]) -> np.ndarray:
    """For every stretch of a walk, ``[first, last]``: how many surface points both its photos and others see.

    Where a walk passes the same places again, its beginning and its end are tied to one another, and the
    count at each step says nothing about a stretch between them that hardly anything holds.
    """
    count = len(seen_by)
    held = np.zeros((count, count), int)
    where = np.concatenate([np.full(len(points), i) for i, points in enumerate(seen_by)])
    which = np.concatenate(seen_by)
    order = np.lexsort((where, which))
    where, which = where[order], which[order]
    again = which[1:] == which[:-1]
    # A point is seen from a stretch once for every photo in it, less every two of them that follow one another...
    np.add.at(held, (where, where), 1)
    np.add.at(held, (where[:-1][again], where[1:][again]), -1)
    # ...and does not count when no photo outside the stretch sees it.
    np.add.at(held, (where[np.r_[True, ~again]], where[np.r_[~again, True]]), -1)
    return np.cumsum(np.cumsum(held[::-1], axis=0)[::-1], axis=1)


def cut(places: list[int], centres: np.ndarray, seen_by: list[np.ndarray] | None = None, leap: float = LEAP,
        hold: int = HOLD, moved: Callable[[int, int], float] | None = None) -> tuple[list[list[int]], list[int]]:
    """Split a solved walk where the camera leaps, or where next to nothing ties the two sides together.

    ``places`` are the photos' places in the capture, rising; ``seen_by`` the points each of them sees.
    Without shared points the mapper still puts both sides somewhere, at a pace that looks natural.

    Someone who takes a few photos on the spot and then walks on does leap, in the photos too: with
    ``moved``, how far the view moved between two places, such a step is kept if enough points span it.
    A solver that tears or folds a walk makes leaps that no photo shows, often with hundreds of points
    across them, so the points alone cannot tell the two apart.

    Returns the parts as positions in ``places``, and the positions of stray photos: single ones that
    leap away and back, which are left out rather than taken for a break. Pace is distance per photo,
    so photos missing from the solve do not look like haste.
    """
    kept = list(range(len(places)))
    stray: list[int] = []

    def ratios(order):
        at = [places[i] for i in order]
        gaps = np.maximum(np.diff(at), 1)
        pace = paces(np.linalg.norm(np.diff(centres[order], axis=0), axis=1) / gaps)
        if moved is not None and seen_by is not None and (pace > leap).any():
            shown = paces(np.array([moved(a, b) for a, b in zip(at, at[1:])]) / gaps) >= SEEN_LEAP
            pace[shown & (ties([seen_by[i] for i in order]) >= LONG)] = 1.0
        return pace

    # A stray photo gives two leaps in a row that vanish without it.
    for _ in range(max(4, len(kept) // 10)):
        if len(kept) < 8:
            break
        r = ratios(kept)
        both = [i for i in range(1, len(r)) if r[i] > leap and r[i - 1] > leap]
        ends = [0] if r[0] > leap else [len(kept) - 1] if r[-1] > leap else []
        at = max(both, key=lambda i: r[i] + r[i - 1]) if both else ends[0] if ends else None
        if at is None:
            break
        stray.append(kept.pop(at))
    if len(kept) < 8:
        return [kept], stray
    parts, start = [], 0
    for i, ratio in enumerate(ratios(kept)):
        if ratio > leap:
            parts.append(kept[start:i + 1])
            start = i + 1
    parts.append(kept[start:])
    if seen_by is not None:
        parts = [piece for part in parts for piece in _untie(part, seen_by, hold)]
    return parts, stray


def _untie(part: list[int], seen_by: list[np.ndarray], hold: int) -> list[list[int]]:
    """Cut a part at its weakest step while that step does not hold, then look at both sides afresh.

    Beside a break the neighbouring steps look weak as well, for want of a second photo. Taking the
    weakest first keeps single photos from crumbling off. Once every step holds, a stretch in the middle
    that hardly anything ties to the rest is taken out: what surrounds it may hold by itself.
    """
    whole, todo = [], [part]
    while todo:
        piece = todo.pop()
        own = [seen_by[i] for i in piece]
        held, shared = ties(own), ties(own, 1)
        # The first and the last step have a single photo on one side and prove nothing either way.
        weak = [i for i in range(1, len(held) - 1) if held[i] < hold]
        if weak:
            at = min(weak, key=lambda i: (shared[i], held[i]))
            todo += [piece[at + 1:], piece[:at + 1]]
            continue
        loose = _loose(own)
        if loose:
            first, last = loose
            todo += [piece[:first] + piece[last + 1:], piece[first:last + 1]]
            continue
        whole.append(piece)
    return sorted(whole)


def _loose(seen_by: list[np.ndarray]) -> tuple[int, int] | None:
    """The stretch of a walk, neither at its start nor at its end, that the fewest points tie to the rest, if too few do."""
    count = len(seen_by)
    if count < 3 * SMALLEST:
        return None
    first, last = np.triu_indices(count, SMALLEST - 1)
    inner = (first > 0) & (last < count - 1) & (last - first + 1 <= count - SMALLEST)
    first, last = first[inner], last[inner]
    held = ties_of_stretches(seen_by)[first, last]
    # Of stretches that hold equally little the longest: its edges are where it comes loose.
    at = int(np.lexsort((first - last, held))[0])
    return (int(first[at]), int(last[at])) if held[at] < AMID else None


def believable(database: Path, parts: list[tuple[dict, dict]], place: dict[int, int], reach: int = REACH) -> tuple[set[tuple[int, int]], int]:
    """The matches between distant moments that the walk supports, and how many there were.

    ``parts`` are the images and points of each model of the first solve. Photos of different models
    cannot be checked against one another, so nothing between models is believed here.
    """
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        names = dict(db.execute("SELECT image_id, name FROM images"))
        ids = {name: image_id for image_id, name in names.items()}
        part_of: dict[int, int] = {}
        prepared = []
        for number, (images, points) in enumerate(parts):
            row = {int(pid): i for i, pid in enumerate(points["ids"])}
            seen, centre, depth = {}, {}, {}
            for image in images.values():
                own = ids.get(image["name"])
                if own is None or own not in place:
                    continue
                at = np.fromiter((row.get(int(p), -1) for p in image["point_ids"]), np.int64, len(image["point_ids"]))
                seen[own], centre[own], part_of[own] = at, camera_centre(image), number
                rows = at[at >= 0]
                depth[own] = float(np.median((qvec_to_rotation(image["qvec"]) @ points["xyz"][rows].T + image["tvec"][:, None])[2])) if len(rows) else 0.0
            walk = sorted(seen, key=place.get)
            steps = [float(np.linalg.norm(centre[b] - centre[a])) for a, b in zip(walk, walk[1:])]
            along = dict(zip(walk, np.concatenate(([0.0], np.cumsum(steps)))))
            prepared.append((seen, centre, depth, along, points["xyz"]))
        believed, asked = set(), 0
        for pid, (a, b, count) in read_pairs(database).items():
            if count < LEAST_MATCHES or a not in place or b not in place or abs(place[a] - place[b]) <= reach:
                continue
            asked += 1
            if part_of.get(a) is None or part_of.get(a) != part_of.get(b):
                continue
            seen, centre, depth, along, xyz = prepared[part_of[a]]
            data = np.frombuffer(db.execute("SELECT data FROM two_view_geometries WHERE pair_id=?", (pid,)).fetchone()[0], np.uint32).reshape(-1, 2)
            if data[:, 0].max(initial=0) >= len(seen[a]) or data[:, 1].max(initial=0) >= len(seen[b]):
                continue
            first, second = seen[a][data[:, 0]], seen[b][data[:, 1]]
            both = (first >= 0) & (second >= 0)
            distance = 0.5 * (depth[a] + depth[b])
            if int(both.sum()) >= 4:
                # What matched, as each side of the walk placed it.
                apart = float(np.median(np.linalg.norm(xyz[first[both]] - xyz[second[both]], axis=1)))
            else:
                apart = max(0.0, float(np.linalg.norm(centre[a] - centre[b])) - distance)
            if apart <= DRIFT * abs(along[a] - along[b]) + NEAR_ENOUGH * distance:
                believed.add((a, b))
    return believed, asked


def write_part(source: Path, target: Path, names: set[str]) -> int:
    """Write the part of a solved model that holds the named photos. Returns its number of points."""
    images = {key: image for key, image in read_images(source / "images.bin").items() if image["name"] in names}
    points = read_points(source / "points3D.bin")
    row = {int(pid): i for i, pid in enumerate(points["ids"])}
    tracks: dict[int, list[tuple[int, int]]] = {}
    for image_id, image in images.items():
        for index, pid in enumerate(image["point_ids"]):
            if pid >= 0:
                tracks.setdefault(int(pid), []).append((image_id, index))
    kept = {pid: track for pid, track in tracks.items() if len(track) >= 2}
    target.mkdir(parents=True)
    # These three files alone: the solver then makes a rig of one camera for each photo by itself. A rig
    # file without its matching frames is refused.
    shutil.copyfile(source / "cameras.bin", target / "cameras.bin")
    with (target / "images.bin").open("wb") as out:
        out.write(struct.pack("<Q", len(images)))
        for image_id, image in images.items():
            out.write(struct.pack("<I7dI", image_id, *image["qvec"], *image["tvec"], image["camera_id"]))
            out.write(image["name"].encode() + b"\0" + struct.pack("<Q", len(image["point_ids"])))
            block = np.empty(len(image["point_ids"]), dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<u8")])
            block["x"], block["y"] = image["xys"][:, 0], image["xys"][:, 1]
            block["id"] = [int(pid) if int(pid) in kept else _NO_POINT for pid in image["point_ids"]]
            out.write(block.tobytes())
    with (target / "points3D.bin").open("wb") as out:
        out.write(struct.pack("<Q", len(kept)))
        for pid, track in kept.items():
            i = row[pid]
            out.write(struct.pack("<Q3d3BdQ", pid, *points["xyz"][i], *(int(v) for v in points["rgb"][i]), float(points["error"][i]), len(track)))
            out.write(b"".join(struct.pack("<II", *entry) for entry in track))
    return len(kept)


def _component(database: Path, left: set[int]) -> set[int]:
    """The largest set of still unsolved photos that matches hold together."""
    around: dict[int, set[int]] = {i: set() for i in left}
    for a, b, count in read_pairs(database).values():
        if count >= LEAST_MATCHES and a in left and b in left:
            around[a].add(b)
            around[b].add(a)
    best: set[int] = set()
    seen: set[int] = set()
    for start in left:
        if start in seen:
            continue
        group, todo = {start}, [start]
        while todo:
            for other in around[todo.pop()] - group:
                group.add(other)
                todo.append(other)
        seen |= group
        if len(group) > len(best):
            best = group
    return best


def _solve_all(run, work: Path, database: Path, out: Path, names: dict[int, str], threads: int, rounds: int) -> list[Path]:
    """Solve a database part by part: the mapper answers for its largest part, so ask again for the rest."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    left, models = set(names), []
    for turn in range(rounds):
        group = _component(database, left)
        if len(group) < max(SMALLEST, 8 if turn else SMALLEST):
            break
        listing = work / f"{out.name}-{turn}.txt"
        listing.write_text("".join(names[i] + "\n" for i in sorted(group)), encoding="utf-8")
        target = out / f"run{turn}"
        target.mkdir()
        try:
            run(["global_mapper", "--database_path", str(database.relative_to(work)), "--image_path", "images",
                 "--output_path", str(target.relative_to(work)), "--GlobalMapper.image_list_path", str(listing.relative_to(work)),
                 "--GlobalMapper.num_threads", str(threads), "--GlobalMapper.random_seed", "0",
                 "--GlobalMapper.gp_use_gpu", "0", "--GlobalMapper.ba_ceres_use_gpu", "0"], work / f"{out.name}-{turn}.log")
        except Exception:                                                  # a part with too little to hold it: go on to the next
            left -= group
            continue
        found = sorted((m for m in target.iterdir() if m.is_dir() and registered_count(m) >= SMALLEST), key=lambda m: -registered_count(m))
        solved: set[int] = set()
        by_name = {name: i for i, name in names.items()}
        for model in found:
            models.append(model)
            solved |= {by_name[image["name"]] for image in read_images(model / "images.bin", with_points=False).values() if image["name"] in by_name}
        left -= solved if solved else group
    return models


def pieces(images: list[dict], places: list[int], points: dict, cameras: dict, views: Views,
           join: bool = True) -> tuple[list[list[int]], set[tuple[int, int]], int]:
    """What of one solved model stands: its photos, by row, in the pieces that are proven to belong together.

    ``images`` in the order of their ``places`` in the capture. With ``join``, pieces that photos of one
    place hold together are not cut apart after all. Also returns the pairs of distant places that the model
    put side by side although they only look alike, and how many distant places it put side by side at all.
    """
    seen_by = [np.unique(image["point_ids"][image["point_ids"] >= 0]) for image in images]
    centres = np.array([camera_centre(image) for image in images])
    sizes = Sizes(seen_by, centres, points)

    def firm(rows: list[int]) -> list[list[int]]:
        """Take photos apart until both the points that tie them and the size hold across every step, and at every photo."""
        whole, todo = [], [rows]
        while todo:                                                        # what one cut leaves may hang on by a photo or two
            piece = todo.pop()
            held = sizes.held(piece)
            loose = set(piece) - set(held)
            if loose:
                whole += [[row] for row in sorted(loose)]
                todo += [held] if held else []
                continue
            smaller = [part for tied in _untie(piece, seen_by, HOLD) for part in sizes.split(tied)]
            if len(smaller) == 1:
                whole.append(piece)
            else:
                todo += smaller
        return sorted(whole)

    parts, stray = cut(places, centres, seen_by, moved=views.between(cameras))
    parts = [piece for part in parts for piece in firm(part)]
    beside = alike.side_by_side(images, points, cameras)
    far = [(places[int(i)], places[int(j)], share) for i, j, share, _ in beside if places[int(j)] - places[int(i)] > REACH]
    if join:
        def holds(one: list[int], other: list[int]) -> bool:
            return (sizes.agree(one, other) and not alike.contradicted(beside, one, other)
                    and len(firm(sorted(one + other))) == 1)

        # A photo that leaps away and back may only have been taken out of order.
        parts = alike.rejoin(parts + [[row] for row in stray], beside, seen_by, holds)
        parts = [piece for part in parts for piece in firm(alike.in_place(part, beside))]
    return parts, {(a, b) for a, b, share in far if share < alike.SAME}, len(far)


def _parts(models: list[Path], out: Path, order: dict[str, int], views: Views,
           join: bool = True) -> tuple[list[Path], set[tuple[int, int]], int]:
    """Write what stands of every model (see ``pieces``) as models of their own, largest first."""
    shutil.rmtree(out, ignore_errors=True)
    found, unlike, compared = [], set(), 0
    for model in models:
        images = sorted((image for image in read_images(model / "images.bin").values() if image["name"] in order),
                        key=lambda image: order[image["name"]])
        if len(images) < SMALLEST:
            continue
        parts, looked_alike, distant = pieces(images, [order[image["name"]] for image in images],
                                              read_points(model / "points3D.bin"), read_cameras(model / "cameras.bin"), views, join)
        unlike |= looked_alike
        compared += distant
        found += [(model, {images[row]["name"] for row in part}) for part in parts if len(part) >= SMALLEST]
    found.sort(key=lambda piece: -len(piece[1]))
    written = []
    for number, (model, names) in enumerate(found):
        write_part(model, out / str(number), names)
        written.append(out / str(number))
    return written, unlike, compared


def _read_whole(models: list[Path]) -> list[tuple[dict, dict]]:
    return [(read_images(model / "images.bin"), read_points(model / "points3D.bin")) for model in models]


def _wholeness(parts: list[Path]) -> int:
    """How much of a capture hangs together: large parts count for more than many small ones."""
    return sum(registered_count(model) ** 2 for model in parts)


def _keep(wholeness: list[int]) -> int:
    """Which solve to keep, given how whole each of them is, the one from near matches alone first.

    A solve that saw the walk return to a place is better informed than one that did not, so the most
    whole of those is kept even when the first holds more photos together: without a return to correct it,
    the first can bend and stay whole. Only when believing the returns tore the walk badly were they
    believed wrongly, and then the first solve stands.
    """
    if len(wholeness) < 2:
        return 0
    later = max(range(1, len(wholeness)), key=lambda i: (wholeness[i], i))
    return later if wholeness[later] >= STAND * wholeness[0] else 0


def _clear(work: Path, *names: str) -> None:
    """Remove what a solve left behind in the work folder: databases with their side files, and folders."""
    for name in names:
        for side in ("", "-wal", "-shm"):
            if not (work / name).is_dir():
                Path(str(work / name) + side).unlink(missing_ok=True)
        shutil.rmtree(work / name, ignore_errors=True)


def _publish(work: Path, parts: list[Path]) -> list[int]:
    """Make these parts the answer, ``sparse/0..n``. Returns their sizes."""
    shutil.rmtree(work / "sparse", ignore_errors=True)
    (work / "sparse").mkdir()
    for number, model in enumerate(parts):
        shutil.copytree(model, work / "sparse" / str(number))
    return [registered_count(model) for model in parts]


def solve_walk(work: Path, order: dict[str, int], run, *, threads: int, tell=lambda joined: None) -> dict:
    """Solve an ordered capture whose features and matches are in ``features.db``. Writes ``sparse/0..n``.

    ``run(arguments, log)`` runs one solver command in the work folder.
    """
    work = Path(work)
    database = work / "features.db"
    place = image_order(database, order)
    views = Views(database, order)
    names = _names(database, place)

    def near(a, b):
        return a in place and b in place and abs(place[a] - place[b]) <= REACH

    keep_pairs(database, work / "near.db", near)
    solved = _solve_all(run, work, work / "near.db", work / "round0", names, threads, rounds=6)
    rounds = [_parts(solved, work / "parts0", order, views, join=False)[0]]
    placed = registered_count(rounds[0][0]) if rounds[0] else 0
    if placed:
        tell(placed)
    record: dict = {"rounds": [[registered_count(m) for m in rounds[0]]], "kept": 0}
    before: set[tuple[int, int]] = set()
    misled: list[int] = [0]                                                # look-alikes that each solve was made to believe
    alikes: set[tuple[int, int]] = set()
    turn = 0
    while turn < ROUNDS + (MORE if misled[-1] >= alike.LINKS else 0):
        turn += 1
        # Judged on the solve before it was cut: across a weak passage the two sides are still roughly in
        # place, and a true return there is what mends it. A better solve then judges better.
        believed, asked = believable(database, _read_whole(solved), place)
        believed = {(a, b) for a, b in believed if tuple(sorted((place[a], place[b]))) not in alikes}
        record.update(distant_matches=asked, believed=len(believed))
        if not believed or believed == before:
            break
        before = believed
        # The near matches across a cut stay: with the believed ones beside them a weak passage can still hold.
        keep_pairs(database, work / "believed.db", lambda a, b: near(a, b) or (a, b) in believed or (b, a) in believed)
        solved = _solve_all(run, work, work / "believed.db", work / f"round{turn}", names, threads, rounds=6)
        parts, unlike, _ = _parts(solved, work / f"parts{turn}", order, views)
        misled.append(sum(tuple(sorted((place[a], place[b]))) in unlike for a, b in believed))
        alikes |= unlike
        record["rounds"].append([registered_count(m) for m in parts])
        rounds.append(parts)
        if parts and registered_count(parts[0]) > placed:
            placed = registered_count(parts[0])
            tell(placed)
        if len(parts) <= len(solved) and turn > 1 and misled[-1] < alike.LINKS:
            break                                                          # nothing had to be cut any more
    if len(rounds) > 1:
        # Of the solves with believed matches, one that was made to believe look-alikes is no answer while
        # there is one that was not. Where all of them were, the most whole one is kept, in the parts that stood.
        true = [i for i in range(1, len(rounds)) if misled[i] < alike.LINKS]
        if true:
            rounds = [parts if i == 0 or i in true else [] for i, parts in enumerate(rounds)]
        record["misled"] = misled[1:]
    record["kept"] = _keep([_wholeness(parts) for parts in rounds])
    record["parts"] = _publish(work, rounds[record["kept"]])
    _clear(work, "near.db", "believed.db", *(f"{kind}{n}" for kind in ("round", "parts") for n in range(turn + 1)))
    return record


def _names(database: Path, place: dict[int, int]) -> dict[int, str]:
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        return {int(i): name for i, name in db.execute("SELECT image_id, name FROM images") if int(i) in place}


class Freely:
    """A place solved with every match, whatever the order of its photos, less those that prove to be look-alikes."""

    def __init__(self, work: Path, order: dict[str, int], run, threads: int):
        self.work, self.order, self.run, self.threads = Path(work), order, run, threads
        self.database = self.work / "features.db"
        self.place = image_order(self.database, order)
        self.names, self.views = _names(self.database, self.place), Views(self.database, order)
        self.alikes: set[tuple[int, int]] = set()
        self.parts: list[Path] = []
        self.rounds: list[dict] = []

    def again(self) -> bool:
        """Solve once more without the look-alikes known so far. True when none worth mentioning turned up."""
        turn = len(self.rounds)
        keep_pairs(self.database, self.work / "free.db",
                   lambda a, b: a in self.place and b in self.place and tuple(sorted((self.place[a], self.place[b]))) not in self.alikes)
        solved = _solve_all(self.run, self.work, self.work / "free.db", self.work / f"free{turn}", self.names, self.threads, rounds=6)
        self.parts, unlike, compared = _parts(solved, self.work / f"pieces{turn}", self.order, self.views)
        new = unlike - self.alikes
        self.alikes |= unlike
        self.rounds.append({"parts": [registered_count(m) for m in self.parts], "compared": compared, "look_alike": len(new)})
        return len(new) <= max(alike.LINKS - 1, alike.SETTLED * compared)

    def clear(self) -> None:
        _clear(self.work, "free.db", *(f"{kind}{n}" for kind in ("free", "pieces") for n in range(len(self.rounds))))


def solve(work: Path, order: dict[str, int], run, *, threads: int, ordered: bool, tell=lambda joined: None) -> dict:
    """Solve a capture so that look-alike places stay apart. Writes ``sparse/0..n`` and says how it went.

    ``ordered``: the photos were taken on a walk, one after the other, so the walk can bear witness as well.
    """
    work = Path(work)
    free = Freely(work, order, run, threads)
    settled = free.again()
    largest = registered_count(free.parts[0]) if free.parts else 0
    if largest:
        tell(largest)
    record: dict = {}
    if not (settled and largest >= WHOLE * len(order)):
        walked = 0
        if ordered:
            record = solve_walk(work, order, run, threads=threads, tell=lambda joined: tell(max(joined, largest)))
            walked = sum(size ** 2 for size in record["parts"])
        while not settled and len(free.rounds) < FREE and (_wholeness(free.parts) > walked):
            settled = free.again()
        if ordered and not (settled and _wholeness(free.parts) > walked):
            free.clear()
            return {**record, "by": "walk", "every_match": free.rounds}
    record.update(by="every match", every_match=free.rounds, settled=settled, parts=_publish(work, free.parts))
    free.clear()
    return record
