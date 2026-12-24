# SPDX-License-Identifier: AGPL-3.0-or-later
"""Photos that arrive in another order than they were taken tell their own order."""
import json
import sqlite3

import numpy as np
import pytest

from dronestrata.scene import posegraph, sequence, walk
from dronestrata.scene.capture import Capture, Photo

ARRANGE = {"reach": walk.REACH, "least": walk.LEAST_MATCHES}


def matches(position, blurred=(), alike=()):
    """Verified matches between photos taken at these places along a walk: the nearer, the more.

    ``alike`` are pairs of photos of two places that look the same, which match as well, though less.
    """
    pairs = {}
    for a in range(len(position)):
        for b in range(a + 1, len(position)):
            apart = abs(position[a] - position[b])
            count = int(600 * np.exp(-apart / 2.5)) if apart < 9 else 0
            if a in blurred or b in blurred:
                count //= 12
            if (a, b) in alike or (b, a) in alike:
                count = max(count, 70)
            if count:
                pairs[len(pairs)] = (a, b, count)
    return pairs


def given(order):
    """``{photo: place}`` for photos listed in the order they arrived."""
    return {int(photo): spot for spot, photo in enumerate(order)}


def true_neighbours(arranged, position):
    row = sorted(arranged, key=arranged.get)
    return float(np.mean([abs(position[a] - position[b]) <= 2 for a, b in zip(row, row[1:])]))


def test_a_walk_in_its_own_order_stands_blurred_photos_a_return_and_look_alikes_included():
    out = np.arange(60.0)
    back = np.concatenate((out, out[::-1] + 0.4))                          # there and back again: every place is passed twice
    assert sequence.arrange(matches(out), given(range(60)), **ARRANGE) is None
    assert sequence.arrange(matches(out, blurred=(9, 10, 11, 12, 30, 31, 47)), given(range(60)), **ARRANGE) is None
    assert sequence.arrange(matches(out, alike={(3, 40), (4, 41), (5, 42), (6, 43)}), given(range(60)), **ARRANGE) is None
    assert sequence.arrange(matches(back), given(range(120)), **ARRANGE) is None


@pytest.mark.parametrize("run", [1, 5, 12])
def test_shuffled_photos_are_put_back_in_the_order_of_the_walk(run):
    runs = np.array_split(np.arange(120), 120 // run)
    order = np.concatenate([runs[k] for k in np.random.default_rng(run).permutation(len(runs))])
    position = np.arange(120.0)
    before = np.mean(np.abs(np.diff(order)) <= 2)
    arranged = sequence.arrange(matches(position, alike={(3, 90), (4, 91), (5, 92)}), given(order), **ARRANGE)
    assert sorted(arranged) == list(range(120)) and len(set(arranged.values())) == 120
    assert before < 0.95 < 0.97 < true_neighbours(arranged, position)


@pytest.mark.parametrize("count", [24, 27, 30])
def test_photos_taken_once_round_something_keep_their_order(count):
    """The first photos match the last ones, which looks like a wrong order while there are few of them."""
    once_round = {}
    for a in range(count):
        for b in range(a + 1, count):
            apart = min(b - a, count - (b - a))
            if apart < 6:
                once_round[len(once_round)] = (a, b, int(600 * np.exp(-apart / 2.5)))
    assert sequence.arrange(once_round, given(range(count)), **ARRANGE) is None
    shuffled = np.random.default_rng(count).permutation(count)
    told = sequence.arrange(once_round, given(shuffled), **ARRANGE)
    row = sorted(told, key=told.get)
    assert np.mean([min(abs(a - b), count - abs(a - b)) == 1 for a, b in zip(row, row[1:])]) > 0.9


def test_photos_that_nothing_ties_are_no_neighbours():
    """Two rooms, no match between them: however they arrived, no photo of one is near a photo of the other."""
    position = np.concatenate((np.arange(40.0), np.arange(40.0) + 1000))
    order = np.random.default_rng(8).permutation(80)
    arranged = sequence.arrange(matches(position), given(order), **ARRANGE)
    first, second = ([arranged[i] for i in range(80) if (i < 40) == room] for room in (True, False))
    assert min(abs(a - b) for a in first for b in second) > walk.REACH


def capture_in(folder, order):
    """A capture whose photos arrived in this order, with the matches of a walk in its solver database."""
    count = len(order)
    db = sqlite3.connect(folder / "features.db")
    db.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    db.executemany("INSERT INTO images VALUES (?,?)", [(i + 1, f"g0/{i:04d}.jpg") for i in range(count)])
    db.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
    db.executemany("INSERT INTO two_view_geometries VALUES (?,?)",
                   [((a + 1) * 2147483647 + b + 1, rows) for a, b, rows in matches(np.arange(float(count))).values()])
    db.commit()
    db.close()
    place = given(order)
    photos = [Photo(slot=i, name=f"{place[i]:04d}.jpg", sha256="", bytes=1, width=640, height=480, work=f"g0/{i:04d}.jpg",
                    work_width=640, work_height=480, order=place[i]) for i in range(count)]
    return Capture(photos, [{"id": 0, "photos": count}], "file_name", 1600)


def test_the_told_order_is_the_one_everything_after_the_solve_follows(tmp_path):
    capture = capture_in(tmp_path, np.random.default_rng(2).permutation(60))
    order, share = posegraph._along_the_walk(capture, tmp_path)
    assert share > 0.9 and capture.order_source == posegraph.BY_MATCHES
    row = [photo.slot for photo in capture.ordered()]
    assert [photo.order for photo in capture.ordered()] == list(range(60))
    assert np.mean(np.abs(np.diff(row)) == 1) > 0.95                       # the strip and the tour go along the walk
    assert row == sorted(range(60), key=lambda i: order[f"g0/{i:04d}.jpg"])
    saved = Capture.from_json(json.loads((tmp_path / "capture.json").read_text()))
    assert [photo.slot for photo in saved.ordered()] == row and saved.order_source == posegraph.BY_MATCHES


def test_photos_in_the_order_they_were_taken_are_left_as_they_are(tmp_path):
    capture = capture_in(tmp_path, np.arange(60))
    order, share = posegraph._along_the_walk(capture, tmp_path)
    assert share == 1.0 and capture.order_source == "file_name" and not (tmp_path / "capture.json").exists()
    assert order == {f"g0/{i:04d}.jpg": i for i in range(60)}
