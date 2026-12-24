# SPDX-License-Identifier: AGPL-3.0-or-later
"""Look-alike places are not the same place: the walk decides which distant matches the solver may use.

A made-up corridor stands in for a capture. No solver runs here.
"""
import json
import sqlite3

import numpy as np
import pytest

from dronestrata.scene import pipeline, posegraph, walk
from dronestrata.scene.capture import Capture, Photo
from dronestrata.scene.colmap_io import read_images, read_points

MAX_ID = 2147483647


def steady(count, step=0.25, seed=1):
    """A walk along x at a human pace: steps vary, the way sways a little."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(np.concatenate(([0], step * rng.uniform(0.7, 1.3, count - 1))))
    return np.column_stack((x, 0.03 * np.sin(np.arange(count) / 3), 0.02 * rng.normal(size=count)))


def test_a_walk_with_a_pause_and_missing_photos_stays_whole():
    centres = steady(120)
    centres[60:80] = centres[60] + 0.004 * np.random.default_rng(2).normal(size=(20, 3))     # standing still
    centres[80:] += centres[60] - centres[80] + [0.2, 0, 0]
    parts, stray = walk.cut(list(range(120)), centres)
    assert [len(p) for p in parts] == [120] and not stray
    kept = [i for i in range(120) if not 30 <= i < 42]                    # twelve photos the solver could not place
    parts, stray = walk.cut(kept, centres[kept])
    assert [len(p) for p in parts] == [len(kept)] and not stray


def test_a_leap_ends_a_part_and_a_stray_photo_is_left_out():
    centres = steady(100)
    centres[55:] += [6.0, 1.0, 0]                                          # the camera cannot have done this in a quarter second
    parts, stray = walk.cut(list(range(100)), centres)
    assert [(p[0], p[-1]) for p in parts] == [(0, 54), (55, 99)] and not stray
    lone = steady(100)
    lone[40] += [0, 9.0, 0]
    parts, stray = walk.cut(list(range(100)), lone)
    assert stray == [40] and [len(p) for p in parts] == [99]
    last = steady(100)
    last[99] += [12.0, 0, 0]
    parts, stray = walk.cut(list(range(100)), last)
    assert stray == [99] and [len(p) for p in parts] == [99]


def test_ties_count_points_that_both_sides_measure():
    seen = [np.array(v) for v in ([1, 2, 3], [1, 2, 3, 4], [1, 2, 4, 5], [1, 2, 4, 5], [4, 5], [5])]
    assert walk.ties(seen).tolist() == [0, 2, 1, 1, 0]                     # 1 and 2 hold step 1; 4 holds step 2; 5 holds step 3
    assert walk.ties(seen[:1]).tolist() == []


def test_a_walk_is_cut_where_nothing_ties_the_two_sides_together():
    """The canopy flight: at the turn between two lines the mapper kept a natural pace and was 400 m wrong."""
    centres = steady(90)
    seen = [np.arange(5 * i, 5 * i + 60) for i in range(90)]               # every photo shares points with a dozen others
    parts, stray = walk.cut(list(range(90)), centres, seen)
    assert [len(p) for p in parts] == [90] and not stray
    for i in range(48, 90):
        seen[i] = seen[i] + 10_000                                         # the second line sees points of its own only
    parts, _ = walk.cut(list(range(90)), centres, seen)
    assert [(p[0], p[-1]) for p in parts] == [(0, 47), (48, 89)]
    for i in range(44, 48):
        seen[i] = np.concatenate((seen[i], np.arange(900, 940)))           # unless forty points are seen from both
    for i in range(48, 52):
        seen[i] = np.concatenate((seen[i], np.arange(900, 940)))
    parts, _ = walk.cut(list(range(90)), centres, seen)
    assert [len(p) for p in parts] == [90]


def test_ties_of_a_stretch_count_points_seen_from_inside_and_outside_it():
    seen = [np.array(v) for v in ([1, 2, 3], [1, 2, 4], [2, 5, 6], [5, 6, 1], [6, 7])]
    held = walk.ties_of_stretches(seen)
    for first in range(5):
        for last in range(first, 5):
            inside = set(np.concatenate(seen[first:last + 1]).tolist())
            outside = set(np.concatenate([np.zeros(0, int)] + seen[:first] + seen[last + 1:]).tolist())
            assert held[first, last] == len(inside & outside)


@pytest.mark.parametrize("in_common, parts", [(walk.AMID - 1, 2), (walk.AMID + 1, 1)])
def test_a_stretch_between_two_passes_of_one_place_must_be_tied_itself(in_common, parts):
    """The canopy flight: two lines side by side held each other, and six photos between them were 60 m off."""
    centres = steady(90)
    pass_by = lambda i: np.arange(5 * i, 5 * i + 60)
    seen = [pass_by(i) for i in range(40)] + [pass_by(i) + 10_000 for i in range(10)] + [pass_by(39 - i) for i in range(40)]
    seen[40] = np.concatenate((seen[40], np.arange(150, 150 + in_common)))
    assert walk.ties(seen)[1:-1].min() >= walk.HOLD                        # every step looks well tied
    found, stray = walk.cut(list(range(90)), centres, seen)
    assert not stray and len(found) == parts
    if parts == 2:
        assert found == [list(range(40)) + list(range(50, 90)), list(range(40, 50))]


def test_turning_on_the_spot_is_no_way_walked():
    rng = np.random.default_rng(4)
    points = rng.uniform((-3, -2, 2), (3, 2, 8), (300, 3))

    def rays(centre, turn=0.0):
        seen = (points - centre) @ np.array([[np.cos(turn), 0, np.sin(turn)], [0, 1, 0], [-np.sin(turn), 0, np.cos(turn)]])
        return seen / np.linalg.norm(seen, axis=1)[:, None]
    here = rays(np.zeros(3))
    assert walk.view_shift(here, rays(np.zeros(3), 0.6)) < 1e-6
    near, far = (walk.view_shift(here, rays(np.array([way, 0, 0]), 0.6)) for way in (0.1, 0.6))
    assert near > 0.003 and 4 < far / near < 8                              # six times the way, about six times the shift
    spoiled = rays(np.array([0.6, 0, 0]), 0.6)
    spoiled[:60] = rays(np.zeros(3))[60:120]                               # a fifth of the matches are wrong
    assert walk.view_shift(here, spoiled) == pytest.approx(far, rel=0.35)
    paces = walk.paces(np.array([1.0, 1, np.nan, 1, 6, 1, 1, np.nan, 1]))
    assert paces[4] == 6 and paces[2] == 0                                 # an unknown step says nothing, and hides nothing


def clusters(spots=12, each=3, near=0.2, far=1.2):
    """Photos taken in clusters: a few on every spot, then on to the next."""
    x = [spot * (near * (each - 1) + far) + near * k for spot in range(spots) for k in range(each)]
    return np.column_stack((x, np.zeros((len(x), 2))))


def test_photos_taken_in_clusters_stay_together_when_they_show_the_step():
    centres, places = clusters(), list(range(36))
    way = lambda a, b: float(np.linalg.norm(centres[b] - centres[a]))      # what the photos show: here the truth
    tied = [np.arange(1000)] * 36
    assert len(walk.cut(places, centres, tied)[0]) == 12                   # from the solve alone every step on looks like a leap
    parts, stray = walk.cut(places, centres, tied, moved=way)
    assert [len(p) for p in parts] == [36] and not stray
    # Too few points across one of the steps to carry the size of one side over to the other.
    thin = [np.arange(1000) + (5000 if i >= 18 else 0) for i in range(36)]
    for i in range(12, 24):
        thin[i] = np.concatenate((thin[i], np.arange(9000, 9000 + walk.LONG - 1)))
    assert [len(p) for p in walk.cut(places, centres, thin, moved=way)[0]] == [18, 18]
    # A solver that tears the walk leaps where the photos show an ordinary step, however many points span it.
    torn = steady(100)
    calm = torn.copy()
    torn[55:] += [6.0, 1.0, 0]
    torn[20] += [0, 9.0, 0]
    parts, stray = walk.cut(list(range(100)), torn, [np.arange(1000)] * 100, moved=lambda a, b: float(np.linalg.norm(calm[b] - calm[a])))
    assert [(p[0], p[-1]) for p in parts] == [(0, 54), (55, 99)] and stray == [20]


def pretend_solver(tmp_path, centres, torn=None, turns=None):
    """A wall 2.5 m from the walk, photographed from ``centres``, and a solver that answers with those places, or with ``torn``.

    With ``turns``, the way each photo looks, there is a wall on either side and one at each end.
    """
    import struct
    long = np.arange(-2, centres[:, 0].max() + 2, 0.08)
    wall = np.array([(x, y, 2.5 + 0.6 * ((7 * i) % 5) / 5) for i, x in enumerate(long) for y in (-0.6, -0.3, 0, 0.3, 0.6)])
    if turns is None:
        looks = [np.eye(3)] * len(centres)
        sees = [np.flatnonzero(np.abs(wall[:, 0] - c[0]) < 1.6) for c in centres]
    else:
        end = np.array([(0.6 * ((7 * i) % 5) / 5, y, z) for i, z in enumerate(np.arange(-2.5, 2.5, 0.08)) for y in (-0.6, -0.3, 0, 0.3, 0.6)])
        wall = np.concatenate((wall, wall * [1, 1, -1], end + [long[-1] + 1, 0, 0], end * [-1, 1, 1] + [long[0] - 1, 0, 0]))
        looks = [np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]]) for t in turns]
        ahead = [(wall - c) @ look.T for c, look in zip(centres, looks)]
        sees = [np.flatnonzero((at[:, 2] > 0.5) & (at[:, 2] < 7) & (np.abs(at[:, 0]) < 0.62 * at[:, 2]) & (np.abs(at[:, 1]) < 0.46 * at[:, 2])) for at in ahead]
    names = [f"g0/{i:04d}.jpg" for i in range(len(centres))]
    db = sqlite3.connect(tmp_path / "features.db")
    db.execute("CREATE TABLE cameras (camera_id INTEGER, width INTEGER, height INTEGER)")
    db.execute("INSERT INTO cameras VALUES (1, 640, 480)")
    db.execute("CREATE TABLE images (image_id INTEGER, name TEXT, camera_id INTEGER)")
    db.executemany("INSERT INTO images VALUES (?,?,1)", [(i + 1, name) for i, name in enumerate(names)])
    db.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    for i, c in enumerate(centres):
        at = (wall[sees[i]] - c) @ looks[i].T
        at = np.column_stack((500 * at[:, 0] / at[:, 2] + 320, 500 * at[:, 1] / at[:, 2] + 240)).astype(np.float32)
        db.execute("INSERT INTO keypoints VALUES (?,?,2,?)", (i + 1, len(at), at.tobytes()))
    for table in ("two_view_geometries", "matches"):
        db.execute(f"CREATE TABLE {table} (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
    for a in range(len(centres)):
        for b in range(a + 1, len(centres)):
            both, first, second = np.intersect1d(sees[a], sees[b], return_indices=True)
            if len(both) >= walk.LEAST_MATCHES:
                rows = np.column_stack((first, second)).astype(np.uint32).tobytes()
                for table in ("two_view_geometries", "matches"):
                    db.execute(f"INSERT INTO {table} VALUES (?,?,2,?)", ((a + 1) * MAX_ID + b + 1, len(both), rows))
    db.commit()
    db.close()
    placed = centres if torn is None else torn

    def run(arguments, _log):
        asked = dict(zip(arguments[1::2], arguments[2::2]))
        members = sorted(names.index(name) for name in (tmp_path / asked["--GlobalMapper.image_list_path"]).read_text().split())
        out = tmp_path / asked["--output_path"] / "0"
        out.mkdir()
        tracks = {}
        for i in members:
            for k, point in enumerate(sees[i]):
                tracks.setdefault(int(point), []).append((i + 1, k))
        tracks = {point: track for point, track in tracks.items() if len(track) >= 2}
        (out / "cameras.bin").write_bytes(struct.pack("<QIiQQ4d", 1, 1, 2, 640, 480, 500.0, 320.0, 240.0, 0.0))
        with (out / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(members)))
            for i in members:
                turn = 0.0 if turns is None else turns[i]
                pose = (np.cos(turn / 2), 0, -np.sin(turn / 2), 0, *(-looks[i] @ placed[i]))
                f.write(struct.pack("<I7dI", i + 1, *pose, 1) + names[i].encode() + b"\0" + struct.pack("<Q", len(sees[i])))
                f.write(b"".join(struct.pack("<ddQ", 1.0, 1.0, int(p) + 1 if int(p) in tracks else 0xFFFFFFFFFFFFFFFF) for p in sees[i]))
        with (out / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(tracks)))
            for point, track in tracks.items():
                f.write(struct.pack("<Q3d3BdQ", point + 1, *wall[point], 1, 2, 3, 0.4, len(track)) + b"".join(struct.pack("<II", *entry) for entry in track))
    return {name: i for i, name in enumerate(names)}, run


@pytest.mark.parametrize("each, near, far", [(3, 0.2, 1.2), (4, 0.15, 1.0), (5, 0.15, 1.0), (1, 0.3, 0.3)])
def test_a_set_taken_in_clusters_becomes_one_space(each, near, far, tmp_path):
    order, run = pretend_solver(tmp_path, clusters(48 // each, each, near, far) + [0, 0, 0])
    record = walk.solve_walk(tmp_path, order, run, threads=1)
    assert record["parts"] == [48 // each * each]


def looking_round(spots=5, around=42, between=7, way=2.0):
    """A film of someone who stops, looks all the way round for ten seconds, walks two metres and stops again."""
    x, turns = [], []
    for spot in range(spots):
        x += [spot * way + 0.02 * np.sin(k) for k in range(around)]
        turns += list(np.pi / 2 + np.linspace(0, 2 * np.pi, around, endpoint=False))
        if spot + 1 < spots:
            x += [spot * way + way * (k + 1) / (between + 1) for k in range(between)]
            turns += [np.pi / 2] * between
    return np.column_stack((x, np.zeros((len(x), 2)))), np.array(turns)


def test_a_film_that_looks_round_and_then_walks_on_becomes_one_space(tmp_path):
    centres, turns = looking_round()
    assert len(centres) == 238
    order, run = pretend_solver(tmp_path, centres, turns=turns)
    assert walk.solve_walk(tmp_path, order, run, threads=1)["parts"] == [238]


def test_a_torn_solve_is_still_cut_where_the_photos_show_no_leap(tmp_path):
    centres = steady(60)
    torn = centres.copy()
    torn[30:] += [5.0, 0, 0]
    order, run = pretend_solver(tmp_path, centres, torn)
    assert walk.solve_walk(tmp_path, order, run, threads=1)["parts"] == [30, 30]


def corridor(tmp_path):
    """Down a 24 m corridor and back: photos 0..95 out, 96..191 back. Returns the solve and a database of matches."""
    out = np.column_stack((np.linspace(0, 24, 96), np.zeros(96), np.zeros(96)))
    centres = np.concatenate((out, out[::-1] + [0, 0, 0.2]))
    # Every photo sees twelve points on the wall two metres to its side.
    wall = np.column_stack((np.arange(0, 24.01, 0.1), np.zeros(241), np.full(241, 2.0)))
    drift = np.linspace(0, 0.9, len(centres))                              # what a first solve gets wrong over 48 m
    points = {"ids": np.arange(2 * 241) + 1, "xyz": np.concatenate((wall, wall + [0.9, 0, 0])), "rgb": np.zeros((482, 3), np.uint8),
              "error": np.ones(482), "track_length": np.full(482, 6)}
    images, seen = {}, {}
    for i, centre in enumerate(centres):
        first = int(np.clip(round(centre[0] / 0.1) - 6, 0, 229))
        seen[i] = np.arange(first, first + 12)
        own = seen[i] + (0 if i < 96 else 241) + 1                         # the way back has points of its own until a loop joins them
        images[i + 1] = {"name": f"g0/{i:04d}.jpg", "camera_id": 1, "qvec": np.array([1.0, 0, 0, 0]), "tvec": -(centre + [drift[i], 0, 0]),
                         "xys": np.zeros((12, 2)), "point_ids": own.astype(np.int64)}
    database = tmp_path / "features.db"
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    db.executemany("INSERT INTO images VALUES (?,?)", [(i + 1, f"g0/{i:04d}.jpg") for i in range(len(centres))])
    for table in ("two_view_geometries", "matches"):
        db.execute(f"CREATE TABLE {table} (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")

    def match(a, b, rows=20):
        both = np.array([(k, k) for k in range(12)] * 2, np.uint32)[:rows]
        for table in ("two_view_geometries", "matches"):
            db.execute(f"INSERT INTO {table} VALUES (?,?,?,?)", ((a + 1) * MAX_ID + b + 1, rows, 2, both.tobytes()))
    for i in range(191):
        match(i, i + 1)
    returns = [(20, 171), (50, 141), (80, 111)]                            # the same place, on the way back
    alike = [(5, 60), (12, 88), (3, 101)]                                  # another door that looks the same
    for a, b in returns + alike:
        match(a, b)
    match(30, 90, rows=9)                                                  # too few matches to mean anything
    db.commit()
    db.close()
    return database, images, points, returns, alike


def test_a_return_to_the_same_place_is_believed_and_a_look_alike_is_not(tmp_path):
    database, images, points, returns, alike = corridor(tmp_path)
    place = walk.image_order(database, {f"g0/{i:04d}.jpg": i for i in range(192)})
    assert walk.in_order(walk.read_pairs(database), place) == 1.0
    believed, asked = walk.believable(database, [(images, points)], place)
    assert asked == len(returns) + len(alike)
    assert believed == {(a + 1, b + 1) for a, b in returns}


def test_nothing_is_believed_between_parts_that_no_walk_connects(tmp_path):
    database, images, points, *_ = corridor(tmp_path)
    place = walk.image_order(database, {f"g0/{i:04d}.jpg": i for i in range(192)})
    halves = [({k: v for k, v in images.items() if k <= 96}, points), ({k: v for k, v in images.items() if k > 96}, points)]
    believed, asked = walk.believable(database, halves, place)
    assert believed == set() and asked == 6


def test_only_wanted_matches_remain_and_the_original_is_untouched(tmp_path):
    database, *_ = corridor(tmp_path)
    before = database.read_bytes()
    left = walk.keep_pairs(database, tmp_path / "near.db", lambda a, b: abs(a - b) <= walk.REACH)
    assert left == 191 and len(walk.read_pairs(tmp_path / "near.db")) == 191
    assert sqlite3.connect(tmp_path / "near.db").execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 191
    assert database.read_bytes() == before


def test_photos_in_no_order_are_not_taken_for_a_walk(tmp_path):
    database, *_ = corridor(tmp_path)
    shuffled = np.random.default_rng(3).permutation(192)
    place = walk.image_order(database, {f"g0/{i:04d}.jpg": int(k) for i, k in enumerate(shuffled)})
    assert walk.in_order(walk.read_pairs(database), place) < 0.1 < walk.IN_ORDER


def test_a_part_is_written_as_a_model_of_its_own(tmp_path):
    from dronestrata.scene.colmap_io import registered_count
    database, images, points, *_ = corridor(tmp_path)
    whole = tmp_path / "whole"
    whole.mkdir()
    (whole / "cameras.bin").write_bytes(b"\0" * 8)
    # Write the made-up solve once with the function under test, from a hand-made full model.
    import struct
    with (whole / "images.bin").open("wb") as out:
        out.write(struct.pack("<Q", len(images)))
        for key, image in images.items():
            out.write(struct.pack("<I7dI", key, *image["qvec"], *image["tvec"], 1) + image["name"].encode() + b"\0" + struct.pack("<Q", 12))
            out.write(b"".join(struct.pack("<ddQ", 0.0, 0.0, int(p)) for p in image["point_ids"]))
    with (whole / "points3D.bin").open("wb") as out:
        out.write(struct.pack("<Q", 482))
        for i in range(482):
            out.write(struct.pack("<Q3d3BdQ", int(points["ids"][i]), *points["xyz"][i], 1, 2, 3, 0.5, 0))
    (whole / "rigs.bin").write_bytes(b"a rig file without its frames is refused by the solver")
    names = {f"g0/{i:04d}.jpg" for i in range(40, 80)}
    count = walk.write_part(whole, tmp_path / "part", names)
    assert sorted(f.name for f in (tmp_path / "part").iterdir()) == ["cameras.bin", "images.bin", "points3D.bin"]
    again, left = read_images(tmp_path / "part" / "images.bin"), read_points(tmp_path / "part" / "points3D.bin")
    assert registered_count(tmp_path / "part") == 40 and {im["name"] for im in again.values()} == names
    assert len(left["ids"]) == count and (left["track_length"] >= 2).all()
    known = set(left["ids"].tolist())
    assert all(int(p) in known for im in again.values() for p in im["point_ids"] if p >= 0)


@pytest.mark.parametrize("rounds, kept", [
    ([[80, 61, 33, 27, 5, 3], [66, 43, 37, 34, 33, 3], [66, 43, 38, 34, 33, 3]], 2),   # the bent stair: the first held more, and was 3 % wrong
    ([[100], [50, 50]], 0),                                                            # a wrong belief tore a whole walk in two
    ([[87, 60, 40], [162, 70], [162, 70]], 2),                                         # a return mended it: of two alike, the later
    ([[54, 44], [98], [77, 20]], 1),                                                   # one solve came apart by chance
    ([[150]], 0),                                                                      # nothing to believe
    ([[], [40]], 1),
])
def test_a_solve_that_saw_the_walk_return_is_kept_unless_it_tore_the_walk(rounds, kept, tmp_path, monkeypatch):
    monkeypatch.setattr(walk, "registered_count", lambda model: model)
    assert walk._keep([walk._wholeness(parts) for parts in rounds]) == kept


def capture_of(count):
    photos = [Photo(slot=i, name=f"{i:04d}.jpg", sha256="", bytes=1, width=640, height=480, work=f"g0/{i:04d}.jpg",
                    work_width=640, work_height=480, order=i) for i in range(count)]
    return Capture(photos, [{"id": 0, "photos": count}], "file_name", 1600)


@pytest.mark.parametrize("lens, stands", [(500.0, True), (20.0, False), (None, False)])
def test_a_solve_no_real_camera_could_have_made_gives_way_to_the_ordinary_one(lens, stands, tmp_path, monkeypatch):
    """Without anything sound to keep, the ordinary solve starts on a clean folder, with every match."""
    centres = steady(60)
    _, run = pretend_solver(tmp_path, centres)

    def solver(arguments, log, **_):                                       # without surfaces, or through a lens nobody has
        if lens is None:
            return                                                          # nothing came out at all
        run(arguments, log)
        asked = dict(zip(arguments[1::2], arguments[2::2]))
        cameras = tmp_path / asked["--output_path"] / "0" / "cameras.bin"
        data = bytearray(cameras.read_bytes())
        data[-32:-24] = np.array([lens]).tobytes()
        cameras.write_bytes(data)
    monkeypatch.setattr(posegraph, "_run", solver)
    record = posegraph._map_apart(capture_of(60), tmp_path, lambda *_: None, threads=1)
    assert (record is not None) == stands and (tmp_path / "sparse").exists() == stands
    if stands:
        assert record["parts"] == [60] and record["in_order"] == 1.0


def solve_through(tmp_path, monkeypatch, lenses, count=60, clock=None):
    """A sound solve whose photos were taken through these lenses: (every how many-th photo, size of its longer side, focal length)."""
    import struct
    _, run = pretend_solver(tmp_path, steady(count))

    def solver(arguments, log, on_line=None, **_):
        run(arguments, log)
        out = tmp_path / dict(zip(arguments[1::2], arguments[2::2]))["--output_path"] / "0"
        (out / "cameras.bin").write_bytes(struct.pack("<Q", len(lenses)) + b"".join(
            struct.pack("<IiQQ4d", n + 1, 2, size, size * 3 // 4, focal, size / 2, size * 3 / 8, 0.0) for n, (_, size, focal) in enumerate(lenses)))
        data = bytearray((out / "images.bin").read_bytes())
        for name, photo in ((image["name"], image) for image in read_images(out / "images.bin").values()):
            place = int(name[3:7])
            at = data.index(name.encode() + b"\0") - 4
            data[at:at + 4] = struct.pack("<I", next(n + 1 for n, (every, *_) in reversed(list(enumerate(lenses))) if place % every == 0))
        (out / "images.bin").write_bytes(data)
        for _ in range(3):
            if clock is not None:
                clock[0] += 40.0
            on_line("still at work")

    monkeypatch.setattr(posegraph, "_run", solver)
    heard = []
    return posegraph._map_apart(capture_of(count), tmp_path, lambda *news: heard.append(news), threads=1), heard


@pytest.mark.parametrize("lenses, stands", [
    ([(1, 640, 500.0), (20, 4000, 3100.0)], True),                         # one large photo beside many small ones
    ([(1, 4000, 3100.0), (2, 640, 500.0)], True),
    ([(1, 640, 500.0), (20, 640, 4200.0)], True),                          # a few through a very long lens
    ([(1, 640, 500.0), (4, 640, 4200.0)], False)])                         # a quarter of them: that is no real set of photos
def test_each_lens_is_judged_by_the_size_of_its_own_photos(lenses, stands, tmp_path, monkeypatch):
    record, _ = solve_through(tmp_path, monkeypatch, lenses)
    assert (record is not None) == stands


def test_the_way_between_two_photos_is_read_through_the_lens_of_each(tmp_path):
    """Turning on the spot is no way walked, also when the next photo has another size and a lens twice as long."""
    wall = np.array([(x, y, 2.5 + 0.6 * ((7 * i) % 5) / 5) for i, x in enumerate(np.arange(-1, 1.6, 0.08)) for y in (-0.3, -0.1, 0.1, 0.3)])
    lenses = {1: (640, 480, 500.0), 2: (1600, 1200, 2500.0)}
    taken = [(1, 0.0, 0.0), (2, 0.0, 0.2), (2, 0.4, 0.2)]                  # lens, how far along, how far turned
    db = sqlite3.connect(tmp_path / "features.db")
    db.execute("CREATE TABLE cameras (camera_id INTEGER, width INTEGER, height INTEGER)")
    db.executemany("INSERT INTO cameras VALUES (?,?,?)", [(n, w, h) for n, (w, h, _) in lenses.items()])
    db.execute("CREATE TABLE images (image_id INTEGER, name TEXT, camera_id INTEGER)")
    db.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    db.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
    for i, (lens, x, turn) in enumerate(taken):
        width, height, focal = lenses[lens]
        at = (wall - [x, 0, 0]) @ np.array([[np.cos(turn), 0, -np.sin(turn)], [0, 1, 0], [np.sin(turn), 0, np.cos(turn)]]).T
        at = np.column_stack((focal * at[:, 0] / at[:, 2] + width / 2, focal * at[:, 1] / at[:, 2] + height / 2)).astype(np.float32)
        db.execute("INSERT INTO images VALUES (?,?,?)", (i + 1, f"{i}.jpg", lens))
        db.execute("INSERT INTO keypoints VALUES (?,?,2,?)", (i + 1, len(at), at.tobytes()))
    same = np.repeat(np.arange(len(wall), dtype=np.uint32), 2).tobytes()
    db.executemany("INSERT INTO two_view_geometries VALUES (?,?,2,?)", [(a * MAX_ID + b, len(wall), same) for a, b in ((1, 2), (1, 3), (2, 3))])
    db.commit()
    db.close()
    views = walk.Views(tmp_path / "features.db", {f"{i}.jpg": i for i in range(3)})
    cameras = {n: {"model": "SIMPLE_RADIAL", "width": w, "height": h, "params": [f, w / 2, h / 2, 0.0]} for n, (w, h, f) in lenses.items()}
    moved = views.between(cameras)
    assert moved(0, 1) < 1e-4
    assert moved(0, 2) > 0.005 and abs(moved(0, 2) - moved(1, 2)) < 0.1 * moved(0, 2)
    # A photo whose lens the solve does not know is read through a usual one of its size: here that turns into a way walked.
    assert views.between({1: cameras[1]})(0, 1) > 0.02


def test_photos_that_could_stand_anywhere_are_no_part_of_a_space():
    """The bent corridor: every third photo, through a lens twice as long, formed a chain of its own up to 15 m away."""
    count = 72
    centres = steady(count, step=0.12)
    wall = np.array([(x, y, 2.5 + 0.6 * ((7 * i) % 5) / 5) for i, x in enumerate(np.arange(-2, centres[-1, 0] + 2, 0.08)) for y in (-0.6, -0.3, 0, 0.3, 0.6)])
    end = np.column_stack((np.random.default_rng(4).uniform(-30, 30, (80, 2)), np.full(80, 400.0)))
    points = {"ids": np.arange(len(wall) + len(end)) + 1, "xyz": np.concatenate((wall, end))}
    far = np.arange(len(end)) + len(wall) + 1
    lens = {n: {"model": "SIMPLE_RADIAL", "width": 640, "height": 480, "params": [focal, 320.0, 240.0, 0.0]} for n, focal in ((1, 500.0), (2, 1000.0))}
    images = []
    for i, centre in enumerate(centres):
        long = i % 3 == 0
        near = np.flatnonzero(np.abs(wall[:, 0] - centre[0]) < 1.4) + 1
        sees = far if long else np.concatenate((near, far))
        images.append({"name": f"g0/{i:04d}.jpg", "camera_id": 2 if long else 1, "qvec": np.array([1.0, 0, 0, 0]), "tvec": -centre,
                       "xys": np.zeros((len(sees), 2)), "point_ids": sees.astype(np.int64)})

    class Views:
        between = staticmethod(lambda cameras: lambda one, other: float("nan"))
    parts, _, _ = walk.pieces(images, list(range(count)), points, lens, Views)
    assert [part for part in parts if len(part) >= walk.SMALLEST] == [[i for i in range(count) if i % 3]]


def test_a_solver_at_work_is_heard_of_while_it_finds_nothing_larger(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(posegraph.time, "monotonic", lambda: clock[0])
    record, heard = solve_through(tmp_path, monkeypatch, [(1, 640, 500.0)], clock=clock)
    assert record["parts"] == [60]
    assert heard[:3] == [("scene_solve", 0, 60)] * 3 and heard[-1] == ("scene_solve", 60, 60)


def test_too_few_photos_to_know_a_walk_go_straight_to_the_ordinary_solve(tmp_path, monkeypatch):
    monkeypatch.setattr(posegraph, "_run", lambda *_a, **_k: pytest.fail("the solver ran"))
    assert posegraph._map_apart(capture_of(posegraph.MIN_WALK_PHOTOS - 1), tmp_path, lambda *_: None, threads=1) is None


def test_the_page_is_told_which_photos_match(tmp_path):
    """Every photo's best partners beside it, and its best from elsewhere: there the walk came back."""
    out = steady(40)
    pretend_solver(tmp_path, np.concatenate((out, out[::-1] + [0, 0, 0.05])))
    capture = capture_of(80)
    for photo in capture.photos:
        photo.slot = 79 - photo.order                                      # the page knows photos by their slot, not by their place
    path = pipeline.matched_photos(capture, tmp_path, tmp_path / "links.json")
    record = json.loads(path.read_text())
    links = {(79 - a, 79 - b): count for a, b, count in record["links"]}
    assert record["schema"] == "dronestrata.scene-links/v1" and set(record) == {"schema", "links"}
    assert all(count >= walk.LEAST_MATCHES for count in links.values()) and len(links) <= 80 * 6
    ends = [{a, b} for a, b in links]
    for place in range(80):
        partners = {other for pair in ends if place in pair for other in pair - {place}}
        assert any(abs(other - place) <= walk.REACH for other in partners)
        if abs(place - 39.5) > walk.REACH:                                 # away from the turn, its counterpart on the way back
            assert min(abs(other - (79 - place)) for other in partners) <= 1


def test_the_lines_between_photos_never_decide_a_job(tmp_path, monkeypatch, caplog):
    shown, solved = [], object()
    monkeypatch.setattr(pipeline, "intake", lambda *_, **__: capture_of(3))
    monkeypatch.setattr(pipeline, "pack_thumbnails", lambda *_: 3)
    monkeypatch.setattr(pipeline, "preview", lambda result: (_ for _ in ()).throw(RuntimeError("after the solve")))

    def solve(capture, work, report, gpu, on_matched):
        on_matched()                                                       # there is no database: nothing can be drawn
        shown.append(solved)
        return solved
    monkeypatch.setattr(pipeline, "solve", solve)
    with pytest.raises(RuntimeError, match="after the solve"):
        pipeline.solve_capture(tmp_path, [], tmp_path, on_view=lambda kind, path: shown.append(kind))
    assert shown == ["thumbs", solved] and "lines between matching photos" in caplog.text
