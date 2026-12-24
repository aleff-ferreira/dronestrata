# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conventions of the GPS-free scene path: frames, files and verdicts. No solver, no GPU."""
import hashlib
import json
import sqlite3
import struct

import numpy as np
import pytest
from PIL import Image

from dronestrata.scene import capture as scene_capture
from dronestrata.scene import colmap_io, pack, posegraph, tour
from dronestrata.scene.bundle import held_slots
from dronestrata.scene.posegraph import Solve, judge


def look_at(centre, target, up):
    """World-to-camera rotation and translation for a camera with x right, y down, z forward."""
    forward = np.asarray(target, float) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward))
    return rotation, -rotation @ centre


def ring(count=12, up=(0.0, 0.0, 1.0), radius=3.0):
    up = np.asarray(up, float) / np.linalg.norm(up)
    a = np.cross(up, [1.0, 0.3, 0.2])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    images = {}
    for index in range(count):
        angle = 2 * np.pi * index / count
        centre = radius * (np.cos(angle) * a + np.sin(angle) * b) + 0.2 * np.sin(3 * angle) * up
        rotation, translation = look_at(centre, 0.4 * up, up)
        images[index + 1] = {"name": f"g0/{index:04d}.jpg", "camera_id": 1,
                             "qvec": colmap_io.rotation_to_qvec(rotation), "tvec": translation}
    return images, up


def photos_for(images, orientation=1):
    return {image["name"]: scene_capture.Photo(slot=i, name=f"{i}.jpg", sha256="", bytes=1, width=640, height=480,
                                              orientation=orientation, work=image["name"], order=i)
            for i, image in enumerate(images.values())}


def test_quaternion_round_trip_and_centre():
    rng = np.random.default_rng(7)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        rotation = colmap_io.qvec_to_rotation(q)
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(rotation), 1.0)
        assert np.allclose(colmap_io.rotation_to_qvec(rotation), q, atol=1e-9)
    rotation, translation = look_at(np.array([1.0, 2.0, 3.0]), np.zeros(3), np.array([0.0, 0.0, 1.0]))
    image = {"qvec": colmap_io.rotation_to_qvec(rotation), "tvec": translation}
    assert np.allclose(colmap_io.camera_centre(image), [1.0, 2.0, 3.0])
    assert np.allclose(colmap_io.camera_to_world(image)[:, 3], [1.0, 2.0, 3.0])


def test_scene_frame_is_y_up_right_handed_and_keeps_projections():
    images, up = ring(up=(0.3, -0.2, 0.9))
    similarity = posegraph._similarity(images, photos_for(images))
    rotation = np.asarray(similarity["rotation"])
    assert similarity["up_method"] == "level_horizon"
    assert np.isclose(np.linalg.det(rotation), 1.0)
    assert np.allclose(rotation @ up, [0.0, 1.0, 0.0], atol=1e-6)
    centres = posegraph.apply_similarity(similarity, np.array([colmap_io.camera_centre(i) for i in images.values()]))
    assert np.isclose(np.median(np.linalg.norm(centres - centres.mean(axis=0), axis=1)), 1.0)
    # A point seen by a camera lands on the same normalized image coordinates in both frames.
    point = np.array([0.2, -0.1, 0.5])
    for image in images.values():
        in_camera = colmap_io.qvec_to_rotation(image["qvec"]) @ point + image["tvec"]
        to_world = posegraph.scene_camera_to_world(similarity, image)
        moved = posegraph.apply_similarity(similarity, point[None])[0]
        again = to_world[:, :3].T @ (moved - to_world[:, 3])
        assert np.allclose(again / again[2], in_camera / in_camera[2], atol=1e-9)
        assert np.isclose(again[2], in_camera[2] * similarity["scale"])


def test_portrait_orientation_hint_finds_up():
    # The same ring, but every camera is rolled a quarter turn and says so in its EXIF orientation.
    images, up = ring(up=(0.0, 0.0, 1.0))
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for image in images.values():
        rotation = quarter @ colmap_io.qvec_to_rotation(image["qvec"])
        centre = colmap_io.camera_centre(image)
        image["qvec"], image["tvec"] = colmap_io.rotation_to_qvec(rotation), -rotation @ centre
    matches = [o for o in (6, 8)
               if np.allclose(np.asarray(posegraph._similarity(images, photos_for(images, o))["rotation"]) @ up,
                              [0.0, 1.0, 0.0], atol=1e-6)]
    assert len(matches) == 1


def write_model(folder, images, points):
    folder.mkdir(parents=True)
    cameras = struct.pack("<Q", 1) + struct.pack("<IiQQ", 1, 1, 640, 480) + struct.pack("<4d", 500, 500, 320, 240)
    (folder / "cameras.bin").write_bytes(cameras)
    blob = struct.pack("<Q", len(images))
    for image_id, image in images.items():
        blob += struct.pack("<I4d3dI", image_id, *image["qvec"], *image["tvec"], 1)
        blob += image["name"].encode() + b"\0"
        blob += struct.pack("<Q", 2) + struct.pack("<ddQ", 10.5, 20.5, 5) + struct.pack("<ddQ", 1.0, 2.0, 2 ** 64 - 1)
    (folder / "images.bin").write_bytes(blob)
    blob = struct.pack("<Q", len(points))
    for point_id, xyz in points.items():
        blob += struct.pack("<Q3d3BdQ", point_id, *xyz, 10, 20, 30, 0.5, 2) + struct.pack("<IIII", 1, 0, 2, 0)
    (folder / "points3D.bin").write_bytes(blob)


def test_binary_model_readers(tmp_path):
    images, _ = ring(4)
    write_model(tmp_path / "m", images, {5: (1.0, 2.0, 3.0), 9: (0.0, 0.0, 1.0)})
    cameras = colmap_io.read_cameras(tmp_path / "m" / "cameras.bin")
    assert cameras[1]["model"] == "PINHOLE" and colmap_io.pinhole_intrinsics(cameras[1]) == (500, 500, 320, 240)
    read = colmap_io.read_images(tmp_path / "m" / "images.bin")
    assert [i["name"] for i in read.values()] == [i["name"] for i in images.values()]
    assert read[1]["point_ids"].tolist() == [5, -1] and read[1]["xys"][0].tolist() == [10.5, 20.5]
    assert np.allclose(read[3]["qvec"], images[3]["qvec"])
    points = colmap_io.read_points(tmp_path / "m" / "points3D.bin")
    assert points["ids"].tolist() == [5, 9] and points["track_length"].tolist() == [2, 2]
    assert colmap_io.registered_count(tmp_path / "m") == 4 and colmap_io.registered_count(tmp_path / "none") == 0
    (tmp_path / "m" / "cameras.bin").write_bytes(struct.pack("<Q", 1) + struct.pack("<IiQQ", 1, 99, 1, 1))
    with pytest.raises(colmap_io.ModelError):
        colmap_io.read_cameras(tmp_path / "m" / "cameras.bin")


def test_verdicts_never_overstate():
    def code(total, sizes, parallax=1.0):
        slots, groups = iter(range(total)), []
        for size in sizes:
            groups.append([next(slots) for _ in range(size)])
        return judge(total, groups, list(slots), parallax)
    assert code(40, [40])["code"] == "connected" and code(40, [40])["walkable"]
    assert code(40, [38])["code"] == "connected"            # two stragglers do not split a space
    assert code(40, [30, 10]) == {"code": "split", "joined": 30, "photos": 40, "separate": 10, "unplaced": 0,
                                  "walkable": True}
    assert code(40, [8])["code"] == "fragment" and not code(40, [8])["walkable"]
    # A long film may give several rooms: forty photos are a space whatever share of the film they are.
    assert code(240, [40, 39])["code"] == "split" and code(240, [40, 39])["walkable"]
    assert code(240, [39, 38])["code"] == "fragment" and not code(240, [39, 38])["walkable"]
    assert code(6, [6])["code"] == "small" and not code(6, [6])["walkable"]
    assert code(40, [2])["code"] == "unconnected"
    assert code(40, [])["code"] == "unconnected"
    assert code(40, [40], parallax=0.01)["code"] == "no_parallax"
    assert not code(40, [40], parallax=0.01)["walkable"]


def test_a_group_that_did_not_connect_can_be_a_space_of_its_own(tmp_path):
    images, _ = ring(120)
    keys = list(images)
    capture = scene_capture.Capture(list(photos_for(images).values()), [{"id": 0}], "file_name", 3200)
    (tmp_path / "capture.json").write_text(json.dumps(capture.to_json()))
    points = {5: (0.1, 0.2, 0.3), 9: (0.0, 0.4, 0.1), 11: (0.3, 0.0, 0.2), 12: (-0.2, 0.1, 0.4)}
    for number, chosen in enumerate((keys[:52], keys[52:96], keys[96:111])):
        write_model(tmp_path / "sparse" / str(number), {key: images[key] for key in chosen}, points)
    with sqlite3.connect(tmp_path / "features.db") as db:
        db.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
        db.executemany("INSERT INTO images VALUES (?,?)", [(key, image["name"]) for key, image in images.items()])
        db.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER)")
    whole = posegraph.conclude(capture, tmp_path, walked={"parts": [52, 44, 15]})
    assert [len(group) for group in whole.groups] == [52, 44, 15] and whole.verdict["code"] == "split"
    assert posegraph.load_solve(tmp_path).models == whole.models == [tmp_path / "sparse" / str(n) for n in range(3)]
    # The second group has photos enough for a space; the third does not, and neither is ever moved into the first.
    second, = posegraph.further_parts(whole, 4)
    assert second.work_dir == tmp_path / "parts" / "2" and second.groups[0] == whole.groups[1] and second.unplaced == whole.unplaced
    assert second.verdict["walkable"] and second.verdict["joined"] == 44 and second.verdict["photos"] == 120
    states = {photo["slot"]: photo for photo in posegraph.describe(second)["photos"]}
    assert {slot for slot, photo in states.items() if photo["state"] == "joined"} == set(range(52, 96))
    assert all(("c2w" in photo) == (photo["state"] == "joined") for photo in states.values())
    assert states[0]["state"] == "separate" and states[119]["state"] == "unplaced"
    assert posegraph.further_parts(whole, 1) == []


def test_held_photos_are_spread_and_never_the_ends():
    photos = [scene_capture.Photo(slot=s, name=f"{s}.jpg", sha256="", bytes=1, width=1, height=1, order=99 - s)
              for s in range(100)]
    result = Solve(scene_capture.Capture(photos, [], "file_name", 3200), None, None, [list(range(80))], [], [],
                   None, {}, {})
    held = held_slots(result)
    assert len(held) == 10 and 0 not in held and 79 not in held
    ordered = sorted(range(80), key=lambda s: 99 - s)
    positions = sorted(ordered.index(s) for s in held)
    assert set(np.diff(positions)) == {8}
    result.groups = [list(range(20))]
    assert held_slots(result) == []


def jpeg(path, colour, size=(400, 300), orientation=None, model="Unit"):
    image = Image.fromarray(np.full((size[1], size[0], 3), colour, np.uint8))
    rng = np.random.default_rng(sum(colour))
    noise = rng.integers(0, 60, (size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(np.clip(np.asarray(image).astype(int) + noise, 0, 255).astype(np.uint8))
    exif = Image.Exif()
    exif[272] = model
    if orientation:
        exif[274] = orientation
    image.save(path, "JPEG", quality=90, exif=exif)
    return {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_intake_normalizes_without_rotating(tmp_path):
    source = tmp_path / "in"
    source.mkdir()
    rows = [jpeg(source / "b2.jpg", (90, 90, 90)), jpeg(source / "b10.jpg", (120, 60, 30), orientation=6),
            jpeg(source / "a1.jpg", (30, 60, 120), size=(300, 400), model="Other")]
    manifest = [{"slot": i, **row} for i, row in enumerate(rows)]
    capture = scene_capture.intake(source, manifest, tmp_path / "work", long_edge=200)
    by_name = {p.name: p for p in capture.photos}
    assert capture.order_source == "file_name"
    assert [p.name for p in capture.ordered()] == ["a1.jpg", "b2.jpg", "b10.jpg"]
    assert (by_name["b10.jpg"].work_width, by_name["b10.jpg"].work_height) == (200, 150)
    assert by_name["b10.jpg"].orientation == 6 and by_name["b2.jpg"].orientation == 1
    assert len(capture.groups) == 2 and "other_lens" in by_name["a1.jpg"].flags
    with Image.open(tmp_path / "work" / "images" / by_name["b10.jpg"].work) as working:
        assert working.size == (200, 150) and not working.getexif()
    record = scene_capture.pack_thumbnails(tmp_path / "work", capture, tmp_path / "thumbs.bin")
    data = (tmp_path / "thumbs.bin").read_bytes()
    length, = struct.unpack(">I", data[:4])
    index = json.loads(data[4:4 + length])
    assert record["count"] == 3 and [i["orientation"] for i in index["items"]] == [1, 6, 1]
    first = index["items"][0]
    assert data[4 + length + first["offset"]:][:2] == b"\xff\xd8"
    again = scene_capture.Capture.from_json(json.loads((tmp_path / "work" / "capture.json").read_text()))
    assert [p.sha256 for p in again.photos] == [row["sha256"] for row in rows]
    manifest[0]["sha256"] = "0" * 64
    with pytest.raises(scene_capture.CaptureError) as caught:
        scene_capture.intake(source, manifest, tmp_path / "work2", long_edge=200)
    assert caught.value.code == "upload_changed"
    (source / "b2.jpg").write_bytes(b"not a photo")
    with pytest.raises(scene_capture.CaptureError) as caught:
        scene_capture.intake(source, [{"slot": 0, "name": "b2.jpg", "sha256": None}], tmp_path / "work3")
    assert caught.value.code == "invalid_jpeg"


def test_intake_admits_camera_jpegs_with_an_embedded_preview(tmp_path):
    """The DJI Mini and most phones write such files; Pillow reports them as MPO."""
    source = tmp_path / "in"
    source.mkdir()
    rows = []
    for index in range(3):
        target = source / f"DJI_{index:04d}.JPG"
        Image.new("RGB", (400, 300), (60 + 40 * index, 110, 70)).save(
            target, "MPO", save_all=True, append_images=[Image.new("RGB", (40, 30), (60, 110, 70))])
        rows.append({"slot": index, "name": target.name, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    with Image.open(source / "DJI_0000.JPG") as probe:
        assert probe.format == "MPO"
    capture = scene_capture.intake(source, rows, tmp_path / "work", long_edge=200)
    assert len(capture.photos) == 3 and capture.photos[0].work_width == 200
    with Image.open(tmp_path / "work" / "images" / capture.photos[0].work) as working:
        assert working.format == "JPEG" and working.size == (200, 150)


def test_pack_round_trip_within_stated_precision(tmp_path):
    rng = np.random.default_rng(3)
    count = 4000
    means = rng.normal(size=(count, 3)).astype(np.float32)
    scales = rng.uniform(-8.0, 0.5, size=(count, 3))
    quats = rng.normal(size=(count, 4))
    opacity = rng.uniform(0.02, 1.0, count)
    sh0 = rng.normal(scale=1.0, size=(count, 3))
    shn = rng.normal(scale=0.1, size=(count, 15, 3))
    order = rng.permutation(count)
    manifest = pack.write_pack(tmp_path, means=means, log_scales=scales, quats=quats, opacities=opacity, sh0=sh0,
                               shN=shn, support=np.arange(count) % 300, order=order, max_degree=2)
    assert manifest["shading_degree"] == 2 and set(manifest["files"]) == {"splats.bin", "shading1.bin", "shading2.bin"}
    back = pack.read_pack(tmp_path, manifest)
    assert np.array_equal(back["means"], means[order])
    step = (manifest["scale_range"][1] - manifest["scale_range"][0]) / 1023
    inside = (scales[order] > manifest["scale_range"][0]) & (scales[order] < manifest["scale_range"][1])
    assert np.abs(back["log_scales"] - scales[order])[inside].max() <= 0.51 * step
    unit = quats[order] / np.linalg.norm(quats[order], axis=1, keepdims=True)
    assert np.degrees(2 * np.arccos(np.clip(np.abs((back["quats"] * unit).sum(axis=1)), 0, 1))).max() < 0.4
    assert np.abs(back["opacities"] - opacity[order]).max() <= 0.5 / 255 + 1e-6
    assert back["support"].tolist() == np.clip((np.arange(count) % 300)[order], 0, 255).tolist()
    assert back["shN"].shape == (count, 8, 3)
    for name, entry in manifest["files"].items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == entry["sha256"]
    (tmp_path / "splats.bin").write_bytes((tmp_path / "splats.bin").read_bytes()[:-3])
    with pytest.raises(ValueError):
        pack.read_pack(tmp_path, manifest)


def test_tour_is_level_right_handed_and_stays_on_the_route():
    images, up = ring(24, up=(0.0, 1.0, 0.0))
    photos = []
    for index, image in enumerate(images.values()):
        photos.append({"slot": index, "order": index, "state": "joined", "focal": 500.0, "width": 640, "height": 480,
                       "c2w": colmap_io.camera_to_world(image).reshape(-1).tolist()})
    photos.append({"slot": 99, "order": 99, "state": "unplaced"})
    result = tour.build_tour(photos)
    assert 9.0 <= result["seconds"] <= 80.0 and len(result["frames"]) == round(result["seconds"] * result["fps"])
    centres = np.array([np.asarray(p["c2w"]).reshape(3, 4)[:, 3] for p in photos[:-1]])
    for frame in result["frames"][::7]:
        matrix = np.asarray(frame["c2w"]).reshape(3, 4)
        rotation = matrix[:, :3]
        assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        assert np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
        assert abs(rotation[1, 0]) < 1e-5          # the right axis has no vertical part: level horizon
        assert rotation[1, 1] < 0                   # image down points to world down
        assert np.linalg.norm(centres - matrix[:, 3], axis=1).min() < 1.0
    assert result["radius"] > 0 and len(result["shots"]) == 1
    assert tour.build_tour(photos[:3])["frames"] == []
    # A jump far larger than the usual step starts a new shot instead of flying through a wall.
    for photo in photos[12:24]:
        photo["c2w"][3] += 400.0
    assert len(tour.build_tour(photos)["shots"]) == 2


def test_the_tour_opens_and_closes_on_sharp_photos():
    def walked(soft, count=40):
        level = [1.0, 0, 0, 0, 0, -1.0, 0, 1.5, 0, 0, -1.0, 0]                 # looks ahead, along -z
        photos = [{"slot": i, "order": i, "state": "joined", "focal": 500.0, "width": 640, "height": 480,
                   "flags": ["soft"] if i in soft else [], "c2w": [*level[:11], -0.3 * i]} for i in range(count)]
        made = tour.build_tour(photos)
        assert len(made["frames"]) == round(made["seconds"] * made["fps"])
        return made
    # The first three in a row that are sharp open it, the last three close it. A blurred one in between stays.
    made = walked({0, 2, 3, 20, 38})
    assert made["shots"][0]["photos"] == [4, 37]
    assert made["frames"][0]["c2w"][11] <= -0.3 * 4 and made["frames"][-1]["c2w"][11] >= -0.3 * 37
    assert walked(set())["shots"][0]["photos"] == [0, 39]
    assert walked(set(range(40)))["shots"][0]["photos"] == [0, 39]             # nothing sharp to open on
    assert walked(set(range(15)))["shots"][0]["photos"] == [0, 39]             # not a rough end but a blurred walk
    assert walked({0, 5}, count=6)["shots"][0]["photos"] == [0, 5]             # too few to leave any out
