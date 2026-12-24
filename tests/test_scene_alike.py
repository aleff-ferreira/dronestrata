# SPDX-License-Identifier: AGPL-3.0-or-later
"""Telling a place from one that only looks like it, by the details two photos share."""
import sqlite3
import struct

import numpy as np
import pytest

from dronestrata.scene import alike, walk

LENS = {1: {"model": "SIMPLE_RADIAL", "width": 640, "height": 480, "params": [500.0, 320.0, 240.0, 0.0]}}
FACING = np.array([1.0, 0, 0, 0])


def wall(length=6.0, x=0.0):
    """Points on a wall 2.5 m away, a little uneven."""
    across = np.arange(x - 2, x + length + 2, 0.08)
    return np.array([(a, up, 2.5 + 0.6 * ((7 * i) % 5) / 5) for i, a in enumerate(across) for up in (-0.6, -0.3, 0, 0.3, 0.6)])


def photo(number, centre, sees):
    return {"name": f"g0/{number:04d}.jpg", "camera_id": 1, "qvec": FACING, "tvec": -np.asarray(centre, float),
            "xys": np.zeros((len(sees), 2)), "point_ids": np.asarray(sees, np.int64)}


def two_doors(in_common):
    """Twelve photos in front of one door and twelve in front of another, which a solver laid over it.

    A tenth of the details, say, is the same at both doors and was matched; the rest differs.
    """
    points, other = wall(3.0), wall(3.0)
    count = len(points)
    same = np.random.default_rng(3).random(count) < in_common
    second = np.where(same, np.arange(count), np.arange(count) + count)
    images = []
    for group, ids in enumerate((np.arange(count), second)):
        for k in range(12):
            centre = np.array([0.1 * k, 0.02 * group, 0.0])
            images.append(photo(len(images), centre, ids[np.abs(points[:, 0] - centre[0]) < 1.4] + 1))
    return images, {"ids": np.arange(2 * count) + 1, "xyz": np.concatenate((points, other))}


@pytest.mark.parametrize("in_common, alike_only", [(0.0, True), (0.12, True), (0.8, False), (1.0, False)])
def test_photos_of_one_place_share_their_details_and_look_alikes_do_not(in_common, alike_only):
    images, points = two_doors(in_common)
    found = alike.side_by_side(images, points, LENS)
    group = (found[:, :2] // 12).astype(int)
    within, between = found[group[:, 0] == group[:, 1]], found[group[:, 0] != group[:, 1]]
    assert len(within) > 60 and len(between) > 60
    assert within[:, 2].min() > 0.6
    assert (between[:, 2] < alike.SAME).all() if alike_only else (between[:, 2] > alike.SAME).all()


def test_only_photos_side_by_side_are_compared():
    points = wall(6.0)
    sees = lambda x: np.flatnonzero(np.abs(points[:, 0] - x) < 1.4) + 1
    images = [photo(0, (0, 0, 0), sees(0)), photo(1, (0.3, 0, 0), sees(0.3)), photo(2, (3.0, 0, 0), sees(3.0)),
              photo(3, (0.1, 0, 0), sees(0.1)[:alike.FEW - 1])]                       # the last one saw too little to say anything
    around = photo(4, (0.2, 0, 0), sees(0.2))
    around["qvec"] = np.array([np.cos(np.radians(20)), 0, np.sin(np.radians(20)), 0])  # turned away by forty degrees
    found = alike.side_by_side(images + [around], {"ids": np.arange(len(points)) + 1, "xyz": points}, LENS)
    assert [(int(a), int(b)) for a, b in found[:, :2]] == [(0, 1)]
    assert alike.side_by_side([], {"ids": np.zeros(0), "xyz": np.zeros((0, 3))}, LENS).shape == (0, 4)


def test_pieces_come_together_again_only_by_photos_of_the_same_place():
    seen_by = [np.arange(i * 10, i * 10 + 60) for i in range(6)]
    pieces = [[0, 1, 2], [3, 4, 5]]
    link = lambda i, j, share: (i, j, share, 40)
    strong = np.array([link(0, 3, 0.5), link(1, 3, 0.6), link(1, 4, 0.5)], float)
    assert alike.rejoin(pieces, strong, seen_by) == [[0, 1, 2, 3, 4, 5]]
    assert alike.rejoin(pieces, strong[:2], seen_by) == pieces                         # too few pairs
    weak = strong.copy()
    weak[:, 2] = 0.12
    assert alike.rejoin(pieces, weak, seen_by) == pieces                               # they only look alike
    thin = [points[:12] for points in seen_by]
    assert alike.rejoin(pieces, strong, thin) == pieces                                # too few points to carry the size over
    # By way of a third piece: the first and the last see nothing of each other.
    chain = np.array([link(i, j, 0.5) for i, j in ((0, 2), (0, 3), (1, 2), (3, 4), (3, 5), (2, 4))], float)
    assert alike.rejoin([[0, 1], [2, 3], [4, 5]], chain, seen_by) == [[0, 1, 2, 3, 4, 5]]


def test_two_pieces_only_come_together_if_the_whole_holds():
    seen_by = [np.arange(i * 10, i * 10 + 60) for i in range(9)]
    link = lambda i, j: (i, j, 0.5, 40)
    beside = np.array([link(i, j) for i, j in ((0, 3), (1, 3), (1, 4), (3, 6), (4, 6), (4, 7), (0, 6), (1, 6), (1, 7))], float)
    pieces = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    assert alike.rejoin(pieces, beside, seen_by, lambda a, b: False) == pieces
    # The first and the last do not hold by themselves, but they do once the middle one has joined either.
    asked = []

    def holds(a, b):
        asked.append((a, b))
        return {0, 1, 2} | {6, 7, 8} != set(a) | set(b)
    assert alike.rejoin(pieces, beside, seen_by, holds) == [list(range(9))]
    assert all(a == sorted(a) and b == sorted(b) for a, b in asked)


MAX_ID = 2147483647


def pairs(*rows):
    """Photos side by side: ``(photo, photo, share of the details in common)``."""
    return np.array([(a, b, share, 90) for a, b, share in rows], float).reshape(-1, 4)


def test_a_photo_that_shares_little_with_those_beside_it_stands_elsewhere():
    walk_on = [(i, i + k, 0.6) for i in range(20) for k in (1, 2) if i + k < 20]
    assert alike.in_place(list(range(20)), pairs(*walk_on)) == list(range(20))
    lost = [(5, 20, 0.02), (6, 20, 0.0), (7, 20, 0.05), (8, 20, 0.4)]       # photo 20 looks like one beside it, not like three
    assert alike.in_place(list(range(21)), pairs(*walk_on, *lost)) == list(range(20))
    blurred = [(5, 20, 0.02), (6, 20, 0.5), (7, 20, 0.5), (8, 20, 0.4)]     # one passer-by is no reason
    assert alike.in_place(list(range(21)), pairs(*walk_on, *blurred)) == list(range(21))
    assert alike.in_place([3, 4, 9], np.zeros((0, 4))) == [3, 4, 9]


def test_a_second_room_laid_over_the_first_does_not_stand():
    """Each photo has more true neighbours than look-alikes beside it, and still there are far too many of those."""
    rooms = [(a + i, a + i + k, 0.6) for a in (0, 30) for i in range(30) for k in (1, 2, 3) if i + k < 30]
    over = [(i, 30 + i + k, 0.03) for i in range(20) for k in (0, 1) if i + k < 20]
    kept = alike.in_place(list(range(60)), pairs(*rooms, *over))
    left = {(a, b) for a, b, _ in over if a in kept and b in kept}
    assert len(left) <= 6 and len(kept) >= 40


def test_look_alikes_across_two_pieces_speak_against_joining_them():
    one, other = list(range(10)), list(range(10, 20))
    same, unlike = [(i, 10 + i, 0.5) for i in range(4)], [(i, 11 + i, 0.03) for i in range(8)]
    assert not alike.contradicted(pairs(*same), one, other)
    assert alike.contradicted(pairs(*same, *unlike), one, other)
    assert not alike.contradicted(pairs(*same, *unlike[:2]), one, other)
    assert not alike.contradicted(pairs(*unlike), one, [40, 41])            # none of it between these two


def rooms_with_the_same_door(folder, shared=0.15, rooms=2, each=30, order=None):
    """Photos along a wall in each of two rooms. Some details are the same in both, so photos of them match.

    The solver answers like the real one: whatever matches hold together becomes one space, and the second
    room lands on the first. Without matches between them each room is solved by itself.
    """
    base = wall(3.0)
    count = len(base)
    same = np.random.default_rng(1).random(count) < shared
    centres = np.column_stack((np.linspace(0, 3.0, each), np.zeros(each), np.zeros(each)))
    sees, real = [], []
    for room in range(rooms):
        ids = np.where(same & (room > 0), np.arange(count), np.arange(count) + room * count)
        for c in centres:
            sees.append(ids[np.abs(base[:, 0] - c[0]) < 1.4])
            real.append(c + [0, 0.01 * room, 0])
    order = list(range(len(sees))) if order is None else list(order)
    names = [f"g0/{i:04d}.jpg" for i in range(len(sees))]
    xyz = np.concatenate([base] * rooms)
    db = sqlite3.connect(folder / "features.db")
    db.execute("CREATE TABLE cameras (camera_id INTEGER, width INTEGER, height INTEGER)")
    db.execute("INSERT INTO cameras VALUES (1, 640, 480)")
    db.execute("CREATE TABLE images (image_id INTEGER, name TEXT, camera_id INTEGER)")
    db.executemany("INSERT INTO images VALUES (?,?,1)", [(i + 1, name) for i, name in enumerate(names)])
    db.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    for i, (c, own) in enumerate(zip(real, sees)):
        at = xyz[own] - c
        at = np.column_stack((500 * at[:, 0] / at[:, 2] + 320, 500 * at[:, 1] / at[:, 2] + 240)).astype(np.float32)
        db.execute("INSERT INTO keypoints VALUES (?,?,2,?)", (i + 1, len(at), at.tobytes()))
    for table in ("two_view_geometries", "matches"):
        db.execute(f"CREATE TABLE {table} (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
    for a in range(len(sees)):
        for b in range(a + 1, len(sees)):
            both, first, second = np.intersect1d(sees[a], sees[b], return_indices=True)
            if len(both) >= walk.LEAST_MATCHES:
                rows = np.column_stack((first, second)).astype(np.uint32).tobytes()
                for table in ("two_view_geometries", "matches"):
                    db.execute(f"INSERT INTO {table} VALUES (?,?,2,?)", ((a + 1) * MAX_ID + b + 1, len(both), rows))
    db.commit()
    db.close()

    def run(arguments, _log):
        asked = dict(zip(arguments[1::2], arguments[2::2]))
        members = sorted(names.index(name) for name in (folder / asked["--GlobalMapper.image_list_path"]).read_text().split())
        matched = {frozenset(pair[:2]) for pair in walk.read_pairs(folder / asked["--database_path"]).values()}
        across = any(frozenset((a + 1, b + 1)) in matched for a in members for b in members if a // each != b // each)
        out = folder / asked["--output_path"] / "0"
        out.mkdir()
        # A detail of both rooms is one surface point only while matches between the rooms say so.
        track_of = {}
        for i in members:
            for k, point in enumerate(sees[i]):
                apart = 0 if across else (i // each) * 100_000
                track_of.setdefault(int(point) + apart, []).append((i + 1, k))
        track_of = {point: track for point, track in track_of.items() if len(track) >= 2}
        (out / "cameras.bin").write_bytes(struct.pack("<QIiQQ4d", 1, 1, 2, 640, 480, 500.0, 320.0, 240.0, 0.0))
        with (out / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(members)))
            for i in members:
                f.write(struct.pack("<I7dI", i + 1, 1, 0, 0, 0, *(-real[i]), 1) + names[i].encode() + b"\0" + struct.pack("<Q", len(sees[i])))
                apart = 0 if across else (i // each) * 100_000
                f.write(b"".join(struct.pack("<ddQ", 1.0, 1.0, int(p) + apart + 1 if int(p) + apart in track_of else 0xFFFFFFFFFFFFFFFF) for p in sees[i]))
        with (out / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(track_of)))
            for point, track in track_of.items():
                f.write(struct.pack("<Q3d3BdQ", point + 1, *xyz[point % 100_000], 1, 2, 3, 0.4, len(track)) + b"".join(struct.pack("<II", *entry) for entry in track))
    return {names[i]: spot for spot, i in enumerate(order)}, run


@pytest.mark.parametrize("ordered", [True, False])
def test_two_rooms_with_the_same_door_stay_two_spaces(tmp_path, ordered):
    order, run = rooms_with_the_same_door(tmp_path)
    record = walk.solve(tmp_path, order, run, threads=1, ordered=ordered)
    assert record["parts"] == [30, 30]
    assert record["every_match"][0]["look_alike"] > 100                    # the first solve did lay one room over the other
    assert {p.name for p in tmp_path.iterdir() if p.is_dir()} == {"sparse"} and not (tmp_path / "free.db").exists()


def test_a_room_photographed_in_any_order_is_one_space(tmp_path):
    order, run = rooms_with_the_same_door(tmp_path, rooms=1, each=60, order=np.random.default_rng(4).permutation(60))
    told = []
    record = walk.solve(tmp_path, order, run, threads=1, ordered=True, tell=told.append)
    assert record["parts"] == [60] and record["by"] == "every match" and len(record["every_match"]) == 1
    assert told == [60]                                                     # settled at once: no walk was solved


def test_a_solve_led_by_look_alikes_is_not_kept_while_another_one_stands(tmp_path, monkeypatch):
    """The walk may believe a look-alike that lies near enough. What it was told then turns out in the solve."""
    order, run = rooms_with_the_same_door(tmp_path)
    real = walk.believable

    def credulous(database, parts, place, reach=walk.REACH):
        far = {(a, b) for a, b, _ in walk.read_pairs(database).values() if abs(place[a] - place[b]) > reach}
        return far, len(far)
    monkeypatch.setattr(walk, "believable", credulous)
    record = walk.solve_walk(tmp_path, order, run, threads=1)
    assert record["misled"][0] > 100 and record["misled"][-1] == 0
    assert record["parts"] == [30, 30]
    assert real is not walk.believable
