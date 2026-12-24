# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a member can see of a map job: their photos, the surface support, the mosaic preview."""
import hashlib
import io
import json
import os
import struct
import time
import types

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from dronestrata.member_portal import map_views
from dronestrata.member_portal.store import Problem, Store


def raster(path, data, pixel=None):
    """An 8-bit single-band TIFF, with a GeoTIFF pixel size when one is given."""
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    if pixel:
        tags[33550] = (float(pixel), float(pixel), 0.0)
        tags.tagtype[33550] = 12
    Image.fromarray(np.asarray(data, np.uint8), "L").save(path, "TIFF", tiffinfo=tags)


def photograph(colour=(90, 120, 60), size=(640, 480), located=True):
    exif = Image.Exif()
    exif[0x0112] = 6
    if located:
        exif[0x8825] = {1: "S", 2: (8.0, 45.0, 12.5), 3: "W", 4: (63.0, 54.0, 3.25)}
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, "JPEG", quality=90, exif=exif)
    return buffer.getvalue()


def test_support_picture_reports_the_engines_classes_unchanged(tmp_path):
    classes = np.zeros((40, 60), np.uint8)
    classes[:, :30] = 1                      # direct
    classes[:10, 30:] = 2                    # neighbourhood estimate
    classes[10:20, 30:] = 3                  # bounded fill
    inside = np.ones((40, 60), np.uint8)
    inside[30:, 30:] = 0                     # the registered photos do not cover this corner
    raster(tmp_path / "dsm_support_origin.tif", classes, 0.5)
    raster(tmp_path / "dsm_expected_footprint.tif", inside, 0.5)

    record = map_views.support_picture(tmp_path, tmp_path / "support.png")

    assert record["cells"] == {"missing": 300, "direct": 1200, "estimate": 300, "fill": 300}
    assert record["area_m2"] == {"missing": 75.0, "direct": 300.0, "estimate": 75.0, "fill": 75.0}
    assert record["share"]["direct"] == pytest.approx(1200 / 2100, abs=1e-4)
    assert record["pixel_m"] == 0.5 and record["picture"] == {"width": 60, "height": 40, "reduced_by": 1}
    with Image.open(tmp_path / "support.png") as picture:
        pixels = np.asarray(picture.convert("RGBA"))
    assert np.array_equal(pixels[..., 0], classes)
    assert np.array_equal(pixels[..., 3] > 0, inside > 0)
    assert not pixels[..., 1:3].any()        # nothing but the class and the outline is in the picture


def test_support_counts_stay_exact_when_the_picture_is_reduced(tmp_path):
    classes = np.ones((6, 4100), np.uint8)
    classes[:, 2000:2600] = 0
    classes[:, 2600:2603] = 3                # thinner than one reduced cell
    raster(tmp_path / "dsm_support_origin.tif", classes, 2.0)

    record = map_views.support_picture(tmp_path, tmp_path / "support.png")

    assert record["picture"]["reduced_by"] == 3 and record["picture"]["width"] == 4100 // 3
    assert record["cells"] == {"missing": 3600, "direct": 20982, "estimate": 0, "fill": 18}
    assert record["area_m2"]["fill"] == 72.0
    with Image.open(tmp_path / "support.png") as picture:
        reduced = np.asarray(picture.convert("RGBA"))[..., 0]
    assert set(np.unique(reduced)) <= {0, 1, 3}
    assert (reduced == 0).sum() == pytest.approx(3600 / 9, abs=4)


def test_a_run_without_a_surface_has_no_support_picture(tmp_path):
    assert map_views.support_picture(tmp_path, tmp_path / "support.png") is None
    Image.fromarray(np.zeros((8, 8), np.uint16)).save(tmp_path / "dsm_support_origin.tif", "TIFF")
    assert map_views.support_picture(tmp_path, tmp_path / "support.png") is None
    raster(tmp_path / "dsm_support_origin.tif", np.zeros((8, 8)), 0.5)
    raster(tmp_path / "dsm_expected_footprint.tif", np.zeros((8, 8)), 0.5)
    assert map_views.support_picture(tmp_path, tmp_path / "support.png") is None
    assert not (tmp_path / "support.png").exists()


def test_gap_measurements_are_numbers_from_the_engine_or_absent(tmp_path):
    assert map_views.surface_gaps(tmp_path) is None
    (tmp_path / "stage_result.json").write_text(json.dumps({"evidence": {"surface_integrity": {
        "largest_internal_hole_area_m2": 1954.56, "internal_hole_count_at_least_one_square_metre": 178,
        "largest_boundary_connected_gap_area_m2": "56760", "status": "/home/someone/private"}}}))
    assert map_views.surface_gaps(tmp_path) == {"largest_m2": 1954.6, "count": 178}
    (tmp_path / "stage_result.json").write_text("{not json")
    (tmp_path / "stats.json").write_text(json.dumps({"dsm_support_measurement": {"bounded_surface_integrity": {
        "largest_internal_hole_area_m2": 28.99}}}))
    assert map_views.surface_gaps(tmp_path) == {"largest_m2": 29.0}


def test_photo_wall_carries_pictures_without_their_metadata(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    names = ["a.jpg", "broken.jpg", "c.jpg"]
    (photos / "a.jpg").write_bytes(photograph((200, 40, 40)))
    (photos / "broken.jpg").write_bytes(b"\xff\xd8\xff not a photograph")
    (photos / "c.jpg").write_bytes(photograph((40, 40, 200), size=(480, 640)))

    record = map_views.photo_wall(photos, names, tmp_path / "thumbs.bin")

    payload = (tmp_path / "thumbs.bin").read_bytes()
    (length,) = struct.unpack(">I", payload[:4])
    index = json.loads(payload[4:4 + length])
    assert index["schema"] == "dronestrata.thumbs/v1" and record["count"] == 2
    assert [item["slot"] for item in index["items"]] == [0, 2]            # slots stay the upload's own
    assert all(item["orientation"] == 6 for item in index["items"])
    body = payload[4 + length:]
    for item in index["items"]:
        blob = body[item["offset"]:item["offset"] + item["size"]]
        with Image.open(io.BytesIO(blob)) as thumb:
            assert thumb.format == "JPEG" and max(thumb.size) <= map_views.THUMB_EDGE
            assert not thumb.getexif() and b"Exif" not in blob            # no position, no device, no date


def test_the_card_cover_is_one_upright_photo_without_its_metadata(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    names = ["a.jpg", "b.jpg", "broken.jpg", "d.jpg", "e.jpg"]
    for name, colour in zip(names, [(200, 40, 40), (40, 200, 40), None, (40, 40, 200), (200, 200, 40)]):
        (photos / name).write_bytes(photograph(colour) if colour else b"\xff\xd8\xff not a photograph")
    # The photo in the middle cannot be read, so its neighbour stands in. Only one photo is copied.
    record = map_views.cover_picture(photos, names, tmp_path / "cover.jpg")
    blob = (tmp_path / "cover.jpg").read_bytes()
    assert record["slot"] in (1, 3) and record["bytes"] == len(blob)
    with Image.open(io.BytesIO(blob)) as cover:
        assert cover.format == "JPEG" and cover.size == map_views.COVER
        assert not cover.getexif() and b"Exif" not in blob and b"GPS" not in blob        # no position, no device, no date
        red, green, blue = cover.convert("RGB").getpixel((320, 180))
    assert (green > 150 and red < 90) or (blue > 150 and red < 90)                     # the neighbour's own colour
    # A photo stored on its side is turned upright before it is trimmed to the card's shape.
    tall = Image.new("RGB", (640, 480), (20, 20, 20))
    tall.paste((240, 240, 240), (0, 0, 320, 480))                                      # the stored left half is the upright top
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    tall.save(buffer, "JPEG", exif=exif)
    (photos / "side.jpg").write_bytes(buffer.getvalue())
    map_views.cover_picture(photos, ["side.jpg"], tmp_path / "cover.jpg")
    with Image.open(tmp_path / "cover.jpg") as cover:
        upright = cover.convert("L")
        assert upright.size == map_views.COVER
        assert upright.getpixel((320, 20)) < 60 < 200 < upright.getpixel((320, 340)) or upright.getpixel((320, 20)) > 200 > 60 > upright.getpixel((320, 340))
        assert abs(upright.getpixel((20, 180)) - upright.getpixel((620, 180))) < 40    # the split runs across, not down
    assert map_views.cover_picture(photos, ["broken.jpg"], tmp_path / "none.jpg") is None and not (tmp_path / "none.jpg").exists()


class Inspection(types.SimpleNamespace):
    pass


def submit_map(store, owner, count=3):
    files, blobs = [], []
    for index in range(count):
        data = photograph((60 + 40 * index, 120, 60))
        blobs.append(data)
        files.append({"name": f"DJI_{index:04d}.JPG", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    job = store.create(owner, {"mode": "map", "files": files})["id"]
    for slot, data in enumerate(blobs):
        store.chunk(owner, job, slot, 0, data)
    store.submit(owner, job)
    with store.db(True) as db:
        db.execute("UPDATE jobs SET state='running' WHERE id=?", (job,))
    return job


def engine(monkeypatch, outcome):
    """Stand in for the reconstruction: write what the engine leaves on disk, then report ``outcome``."""
    import dronestrata.colmap_engine as colmap_engine
    import dronestrata.photo_map_engine as photo_map_engine

    monkeypatch.setattr(photo_map_engine, "inspect_photo_set", lambda photos: Inspection(
        image_count=3, readable_image_count=3, gps_count=3, mean_megapixels=0.3, total_size_bytes=1,
        preflight_blockers=[], warnings=[]))
    monkeypatch.setattr(photo_map_engine, "resolve_colmap_ortho_resolution_m", lambda config, inspection: 0.05)

    def run_colmap(photos, run, **options):
        debug = run / "ortho_debug"
        debug.mkdir(parents=True)
        classes = np.ones((20, 30), np.uint8)
        classes[5:15, 10:20] = 0
        classes[:5, :] = 2
        raster(debug / "dsm_support_origin.tif", classes, 0.4)
        raster(debug / "dsm_expected_footprint.tif", np.ones((20, 30)), 0.4)
        (debug / "stage_result.json").write_text(json.dumps({"evidence": {"surface_integrity": {
            "largest_internal_hole_area_m2": 16.0, "internal_hole_count_at_least_one_square_metre": 1}}}))
        yield {"stage": "solve_cameras"}
        yield {"stage": "build_surface"}
        yield outcome(run)

    monkeypatch.setattr(colmap_engine, "run_colmap", run_colmap)


def test_a_map_that_needs_review_shows_where_its_surface_is_missing(tmp_path, monkeypatch):
    from dronestrata.member_portal.worker import execute

    engine(monkeypatch, lambda run: {"ok": False, "stage": "build_orthomosaic", "status": "rejected",
                                     "failure": {"code": "ortho.dsm_support", "category": "quality_preflight"}})
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    _, other_token = store.account({"name": "visitor", "password": "a different long password"}, "local", True)
    other = store.member(other_token)["id"]
    job = submit_map(store, owner)

    execute(store, job)

    result = next(j for j in store.listing(owner)["jobs"] if j["id"] == job)
    assert (result["state"], result["stage"]) == ("review", "map_review")
    assert result["summary"]["files"] == ["report"]                       # a rejected map publishes no map
    assert "ortho.dsm_support" in result["summary"]["checks"]
    surface = result["summary"]["map"]
    assert surface["unit"] == "m2" and surface["support"] == {"missing": 16.0, "direct": 56.0, "estimate": 24.0, "fill": 0.0}
    assert surface["share"]["missing"] == pytest.approx(100 / 600, abs=1e-4)
    assert surface["gaps"] == {"largest_m2": 16.0, "count": 1}
    views = result["progress"]["views"]
    assert set(views) == {"thumbs", "cover", "support"}                   # no mosaic was built, so none is shown
    with Image.open(store.view(owner, job, "support", views["support"])) as picture:
        assert picture.format == "PNG" and picture.size == (30, 20)
    with pytest.raises(Problem):
        store.view(other, job, "support", views["support"])               # only the owner opens it
    assert not list((store.jobs / job).glob(".view-*"))                   # no half-made picture is left behind


def test_an_accepted_map_shows_its_mosaic_with_the_support_beneath(tmp_path, monkeypatch):
    from dronestrata.member_portal.worker import execute

    def accepted(run):
        products = run / "products"
        products.mkdir()
        for name in ("Orthomosaic.tif", "DSM.tif"):
            (products / name).write_bytes(b"II*\x00 stand-in product")
        preview = np.zeros((20, 30, 4), np.uint8)
        preview[2:18, 3:27] = (120, 160, 90, 255)
        Image.fromarray(preview, "RGBA").save(run / "ortho_debug" / "ortho_preview.png")
        return {"ok": True, "stage": "inspect_outputs", "product": {"state": "accepted"},
                "ortho_path": str(products / "Orthomosaic.tif"), "dsm_path": str(products / "DSM.tif")}

    engine(monkeypatch, accepted)
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    job = submit_map(store, owner)

    execute(store, job)

    result = next(j for j in store.listing(owner)["jobs"] if j["id"] == job)
    assert (result["state"], result["stage"]) == ("done", "map_ready")
    assert result["summary"]["files"] == ["report", "ortho", "dsm"]
    views = result["progress"]["views"]
    assert set(views) == {"thumbs", "cover", "support", "ortho"}
    with Image.open(store.view(owner, job, "ortho", views["ortho"])) as picture:
        assert picture.format == "JPEG" and picture.size == (30, 20)
        assert picture.convert("RGB").getpixel((0, 0))[1] < 40            # outside the mosaic: the stage colour, not white
    assert result["summary"]["map"]["share"]["direct"] > 0.5


def test_an_accepted_map_is_kept_before_the_ways_to_look_at_it_are_made(tmp_path, monkeypatch):
    """Tiles and relief take a while. A job that ends there has delivered its map; one that was refused has not."""
    from dronestrata.member_portal import worker

    def accepted(run):
        products = run / "products"
        products.mkdir()
        for name in ("Orthomosaic.tif", "DSM.tif"):
            (products / name).write_bytes(b"II*\x00 stand-in product")
        return {"ok": True, "stage": "inspect_outputs", "product": {"state": "accepted"},
                "ortho_path": str(products / "Orthomosaic.tif"), "dsm_path": str(products / "DSM.tif")}

    engine(monkeypatch, accepted)
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    job = submit_map(store, owner)
    seen = {}

    def tiles(ortho, target):
        seen["row"] = store.listing(owner)["jobs"][0]
        seen["report"] = json.loads((store.jobs / job / "inspection.json").read_text())["processing"]
        with pytest.raises(Problem):
            store.artifact(owner, job, "ortho")                          # nothing is handed out while the job runs
        store.cut_short(job, "interrupted")
        seen["end"] = store.listing(owner)["jobs"][0]
        assert store.artifact(owner, job, "ortho").read_bytes() == b"II*\x00 stand-in product"

    monkeypatch.setattr(map_views, "detail_pack", tiles)
    worker.execute(store, job)
    assert seen["row"]["state"] == "running" and seen["row"]["summary"]["ready"] == "map_ready"
    assert (seen["report"]["state"], seen["report"]["stage"]) == ("done", "map_ready")
    assert (seen["end"]["state"], seen["end"]["stage"]) == ("done", "map_ready") and "ready" not in seen["end"]["summary"]
    assert seen["end"]["summary"]["files"] == ["report", "ortho", "dsm"]
    last = store.listing(owner)["jobs"][0]
    assert (last["state"], last["stage"]) == ("done", "map_ready") and "ready" not in last["summary"]


def test_a_picture_that_cannot_be_made_never_changes_the_outcome(tmp_path, monkeypatch):
    from dronestrata.member_portal import worker

    engine(monkeypatch, lambda run: {"ok": False, "stage": "build_orthomosaic", "status": "rejected",
                                     "failure": {"code": "ortho.dsm_support", "category": "quality_preflight"}})

    def broken(*arguments):
        raise RuntimeError("no picture today")

    for name in ("support_picture", "photo_wall", "cover_picture"):
        monkeypatch.setattr(map_views, name, broken)
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    job = submit_map(store, owner)

    worker.execute(store, job)

    result = next(j for j in store.listing(owner)["jobs"] if j["id"] == job)
    assert (result["state"], result["stage"]) == ("review", "map_review")
    assert "map" not in result["summary"] and result["progress"].get("views", {}) == {}


# ---- what the photos covered, and a map taking shape -------------------------------------------

def geo_raster(path, data, pixel, corner):
    """An 8-bit TIFF that says where its top-left corner is, as the engine's rasters do."""
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (float(pixel), float(pixel), 0.0)
    tags.tagtype[33550] = 12
    tags[33922] = (0.0, 0.0, 0.0, float(corner[0]), float(corner[1]), 0.0)
    tags.tagtype[33922] = 12
    Image.fromarray(np.asarray(data, np.uint8), "L").save(path, "TIFF", tiffinfo=tags)


def looking_down(centre):
    """A camera at `centre` looking straight down, with the top of its picture to the north."""
    from dronestrata.scene.colmap_io import rotation_to_qvec

    rotation = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])      # world -> camera
    return rotation_to_qvec(rotation), -rotation @ np.asarray(centre, float)


def flight_model(folder, centres, points=(), model=1, size=(400, 300), params=(300.0, 300.0, 200.0, 150.0), names=None):
    """A registered model as the engine writes it: one camera, one image per centre, some matched points."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cameras.bin").write_bytes(struct.pack("<Q", 1) + struct.pack("<IiQQ", 1, model, *size) + struct.pack(f"<{len(params)}d", *params))
    blob = struct.pack("<Q", len(centres))
    for index, centre in enumerate(centres):
        qvec, tvec = looking_down(centre)
        blob += struct.pack("<I4d3dI", index + 1, *qvec, *tvec, 1) + (names[index] if names else f"photo{index:02d}.jpg").encode() + b"\0" + struct.pack("<Q", 0)
    (folder / "images.bin").write_bytes(blob)
    blob = struct.pack("<Q", len(points))
    for index, (xyz, rgb) in enumerate(points):
        blob += struct.pack("<Q3d3BdQ", index + 1, *xyz, *rgb, 0.5, 3) + struct.pack("<II", 1, 0) * 3
    (folder / "points3D.bin").write_bytes(blob)


def flown_run(tmp_path, classes, centres, points=(), pixel=1.0, anchor=(500000.0, 9000000.0), z=(-5.0, 5.0)):
    """A run folder with what Ground reads. The raster's middle sits on the anchor."""
    run = tmp_path / "run"
    (run / "ortho_debug").mkdir(parents=True)
    (run / "QA").mkdir()
    rows, columns = np.asarray(classes).shape
    corner = (anchor[0] - columns * pixel / 2, anchor[1] + rows * pixel / 2)
    geo_raster(run / "ortho_debug" / "dsm_support_origin.tif", classes, pixel, corner)
    (run / "QA" / "georeference.json").write_text(json.dumps({"anchor": {"x": anchor[0], "y": anchor[1], "z": 100.0}}))
    (run / "QA" / "dense_crop.json").write_text(json.dumps({"bounds_local": {"z": list(z)}, "vertical_center_m": 0.0}))
    flight_model(run / "geo", centres, points)
    return run


def test_a_place_counts_the_photos_that_had_it_in_frame(tmp_path):
    # Three photos from 30 m up. Each sees 40 m east-west and 30 m north-south of flat ground.
    classes = np.ones((60, 120), np.uint8)
    classes[20:40, 80:118] = 0                                   # a hole in the east, partly beyond every photo
    centres = [(-15.0, 0.0, 30.0), (0.0, 0.0, 30.0), (15.0, 0.0, 30.0)]
    run = flown_run(tmp_path, classes, centres, z=(0.0, 0.0))
    names = [f"photo{index:02d}.jpg" for index in range(3)]
    ground = map_views.Ground(run, names)
    assert ground.ok and ground.step == 1 and ground.heights == "the engine's bounds"
    count = lambda east, north: int(ground.low[int(30 - north), int(60 + east)])
    assert count(0.5, 0.5) == 3                                  # the middle: all three footprints overlap
    assert count(-30.5, 0.5) == 1 and count(30.5, 0.5) == 1      # only the outer photo
    assert count(-15.5, 0.5) == 2                                # two neighbours
    assert count(0.5, 20.5) == 0 and count(50.5, 0.5) == 0       # north of every frame, east of every frame
    assert np.array_equal(ground.low, ground.high)               # flat bounds: one answer at every height
    # Photo positions and outlines are fractions of the map picture, north up.
    assert [photo["slot"] for photo in ground.photos] == [0, 1, 2]
    assert ground.photos[1]["at"] == [0.5, 0.5] and ground.photos[0]["at"] == [0.375, 0.5]
    xs, ys = zip(*ground.photos[1]["outline"])
    assert min(xs) == pytest.approx(40 / 120, abs=0.002) and max(xs) == pytest.approx(80 / 120, abs=0.002)
    assert min(ys) == pytest.approx(15 / 60, abs=0.002) and max(ys) == pytest.approx(45 / 60, abs=0.002)

    record = map_views.ground_record(ground, tmp_path / "ground.json")
    saved = json.loads((tmp_path / "ground.json").read_text())
    assert saved["schema"] == "dronestrata.map-ground/v1" and saved["automatic_flight_order"] is False
    assert saved["registered"] == 3 and saved["north"] == "up" and len(saved["photos"]) == 3
    assert saved["middle"] == [0.5, 0.5] and saved["span_m"] == [120.0, 60.0]       # the flight's middle photo, on the picture
    reasons = saved["reasons"]
    # The hole is 20 m by 38 m. Its first 15 m are inside the eastern photo's frame (east 20..35 m),
    # the rest is beyond every photo. One photo is fewer than two, so all of it reads "few".
    assert reasons["unit"] == "m2" and reasons["few"] == pytest.approx(760.0) and reasons["seen"] == 0 and reasons["between"] == 0
    assert reasons["few"] + reasons["between"] + reasons["seen"] == pytest.approx(float((classes == 0).sum()))
    assert record["reasons"] == reasons and saved["places"] and saved["places"][0]["reason"] == "few"
    place = saved["places"][0]
    assert place["area_m2"] == pytest.approx(760.0) and 80 / 120 <= place["at"][0] <= 118 / 120
    assert place["box"][0] == pytest.approx(80 / 120, abs=0.01) and place["box"][2] == pytest.approx(118 / 120, abs=0.01)

    picture = map_views.coverage_picture(ground, tmp_path / "coverage.png")
    with Image.open(tmp_path / "coverage.png") as image:
        pixels = np.asarray(image.convert("RGB"))
    assert picture and pixels.shape[:2] == (60, 120)
    assert tuple(pixels[30, 60]) == (3, 3, 3) and tuple(pixels[30, 30]) == (1, 1, 1) and tuple(pixels[5, 60]) == (0, 0, 0)


def test_a_photo_that_does_not_look_down_is_placed_but_not_counted(tmp_path):
    from dronestrata.scene.colmap_io import rotation_to_qvec

    classes = np.ones((60, 120), np.uint8)
    centres = [(-15.0, 0.0, 30.0), (0.0, 0.0, 30.0), (15.0, 0.0, 30.0)]
    run = flown_run(tmp_path, classes, centres, z=(0.0, 0.0))
    # A fourth photo taken from the same height, looking at the horizon to the north: its frame never meets the ground whole.
    level = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])                       # world -> camera
    blob = (run / "geo" / "images.bin").read_bytes()
    extra = struct.pack("<I4d3dI", 4, *rotation_to_qvec(level), *(-level @ np.array([0.0, -5.0, 30.0])), 1) + b"photo03.jpg\0" + struct.pack("<Q", 0)
    (run / "geo" / "images.bin").write_bytes(struct.pack("<Q", 4) + blob[8:] + extra)
    ground = map_views.Ground(run, [f"photo{index:02d}.jpg" for index in range(4)])
    assert ground.ok and ground.registered == 4 and [photo["slot"] for photo in ground.photos] == [0, 1, 2]
    record = map_views.ground_record(ground, tmp_path / "ground.json")
    saved = json.loads((tmp_path / "ground.json").read_text())
    assert (record["registered"], record["counted"]) == (4, 3) and (saved["registered"], saved["counted_photos"]) == (4, 3)


def test_matched_points_still_being_written_read_as_not_yet(tmp_path):
    points = [((float(x), 0.0, 0.0), (90, 120, 60)) for x in range(5)]
    flight_model(tmp_path / "geo", [(0.0, 0.0, 30.0)], points)
    assert len(map_views.matched_points(tmp_path, [0.0, 0.0, 0.0])[0]) == 5
    whole = (tmp_path / "geo" / "points3D.bin").read_bytes()
    for cut in (7, len(whole) // 2, len(whole) - 8):
        (tmp_path / "geo" / "points3D.bin").write_bytes(whole[:-cut])
        assert map_views.matched_points(tmp_path, [0.0, 0.0, 0.0]) is None
    (tmp_path / "geo" / "points3D.bin").unlink()
    assert map_views.matched_points(tmp_path, [0.0, 0.0, 0.0]) is None


def test_a_hole_under_three_photos_is_not_blamed_on_too_few(tmp_path):
    classes = np.ones((60, 120), np.uint8)
    classes[28:32, 58:62] = 0                                    # 16 m2 in the middle, inside all three frames
    classes[28:32, 40:44] = 0                                    # 16 m2 where two photos overlap
    run = flown_run(tmp_path, classes, [(-15.0, 0.0, 30.0), (0.0, 0.0, 30.0), (15.0, 0.0, 30.0)], z=(0.0, 0.0))
    ground = map_views.Ground(run, [f"photo{index:02d}.jpg" for index in range(3)])
    record = map_views.ground_record(ground, tmp_path / "ground.json")
    assert record["reasons"] == {"unit": "m2", "few": 0.0, "between": 16.0, "seen": 16.0}
    places = json.loads((tmp_path / "ground.json").read_text())["places"]
    assert record["places"] == 2 and {place["reason"] for place in places} == {"between", "seen"}
    assert all(place["photos"][0] >= 2 for place in places)


def test_photo_counts_follow_the_height_of_the_place(tmp_path):
    # With the surface anywhere between 0 and 20 m, a place near a frame's edge may or may not be in it.
    classes = np.ones((60, 120), np.uint8)
    run = flown_run(tmp_path, classes, [(0.0, 0.0, 30.0)], z=(0.0, 20.0))
    ground = map_views.Ground(run, ["photo00.jpg"])
    assert ground.ok
    cell = lambda east: (30, int(60 + east))
    assert ground.low[cell(5.5)] == 1 and ground.high[cell(5.5)] == 1           # in frame at every height
    assert ground.low[cell(15.5)] == 0 and ground.high[cell(15.5)] == 1         # in frame only if the place is low
    assert ground.low[cell(25.5)] == 0 and ground.high[cell(25.5)] == 0         # never in frame


def test_local_heights_come_from_matched_points(tmp_path):
    # Plenty of matched points on a plane 10 m up: the counts use that height, not the engine's wide bounds.
    classes = np.ones((60, 120), np.uint8)
    spread = np.random.default_rng(3)
    points = [((float(x), float(y), 10.0), (90, 120, 60)) for x, y in zip(spread.uniform(-58, 58, 400), spread.uniform(-28, 28, 400))]
    run = flown_run(tmp_path, classes, [(0.0, 0.0, 30.0)], points, z=(-30.0, 30.0))
    ground = map_views.Ground(run, ["photo00.jpg"])
    assert ground.ok and ground.heights == "matched points nearby"
    # From 30 m with the surface near 10 m the frame reaches about 13 m east (20 m range, 2 m margin either way).
    cell = lambda east: (30, int(60 + east))
    assert ground.low[cell(10.5)] == 1 and ground.high[cell(16.5)] == 0
    wide = flown_run(tmp_path / "wide", classes, [(0.0, 0.0, 30.0)], (), z=(-30.0, 30.0))
    loose = map_views.Ground(wide, ["photo00.jpg"])
    assert loose.high[cell(16.5)] == 1                           # without matched points the wide bounds decide


def test_ground_needs_a_placed_raster_and_known_photos(tmp_path):
    classes = np.ones((20, 20), np.uint8)
    run = flown_run(tmp_path, classes, [(0.0, 0.0, 30.0)], z=(0.0, 0.0))
    assert not map_views.Ground(run, ["someone-else.jpg"]).ok                    # no photo of this job is in the model
    raster(run / "ortho_debug" / "dsm_support_origin.tif", classes, pixel=1.0)   # no corner: cannot be placed
    assert not map_views.Ground(run, ["photo00.jpg"]).ok
    assert map_views.ground_record(map_views.Ground(run, ["photo00.jpg"]), tmp_path / "g.json") is None
    assert map_views.coverage_picture(map_views.Ground(run, ["photo00.jpg"]), tmp_path / "c.png") is None
    assert not (tmp_path / "g.json").exists() and not (tmp_path / "c.png").exists()


def test_a_lens_that_bends_keeps_far_points_out_of_frame():
    from dronestrata.scene.colmap_io import qvec_to_rotation

    qvec, tvec = looking_down((0.0, 0.0, 30.0))
    rotation = qvec_to_rotation(qvec)
    points = np.array([[0.0, 0.0, 0.0], [19.0, 0.0, 0.0], [21.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 40.0], [400.0, 0.0, 0.0]])
    plain = {"model": "PINHOLE", "width": 400, "height": 300, "params": [300.0, 300.0, 200.0, 150.0]}
    assert map_views._in_frame(plain, rotation, tvec, points).tolist() == [True, True, False, True, False, False, False]
    # Barrel distortion pulls the picture's edge inwards, so slightly more ground fits in the frame.
    barrel = {"model": "SIMPLE_RADIAL", "width": 400, "height": 300, "params": [300.0, 200.0, 150.0, -0.1]}
    seen = map_views._in_frame(barrel, rotation, tvec, points).tolist()
    assert seen[:2] == [True, True] and seen[2] is True and seen[5:] == [False, False]
    unknown = {"model": "FULL_OPENCV", "width": 400, "height": 300, "params": [300.0] * 12}
    assert not map_views._in_frame(unknown, rotation, tvec, points).any()


def test_flight_preview_places_the_photos_north_up(tmp_path):
    run = tmp_path / "run"
    centres = [(0.0, 0.0, 50.0), (0.0, 40.0, 50.0), (30.0, 40.0, 50.0)]
    flight_model(run / "geo", centres, [((5.0, 5.0, 0.0), (10, 20, 30)), ((6.0, 4.0, 1.0), (40, 50, 60))])
    names = ["photo00.jpg", "photo01.jpg", "photo02.jpg", "never-placed.jpg"]
    result = map_views.flight_preview(run, names, tmp_path / "cameras.json")
    record = json.loads((tmp_path / "cameras.json").read_text())
    assert result["placed"] == 3 and result["total"] == 4 and result["middle"] == [0.0, 40.0, 50.0]
    assert record["schema"] == "dronestrata.scene-preview/v1" and record["plan"] is True and record["up"] == [0, 1, 0]
    assert [photo["state"] for photo in record["photos"]] == ["joined", "joined", "joined", "unplaced"]
    assert "c2w" not in record["photos"][3]
    pose = lambda slot: np.array(record["photos"][slot]["c2w"]).reshape(3, 4)
    # East stays +x, up is +y, and north is -z: seen from the south, north is at the top.
    assert pose(1)[:, 3].tolist() == [0.0, 0.0, 0.0] and pose(0)[:, 3].tolist() == [0.0, 0.0, 40.0] and pose(2)[:, 3].tolist() == [30.0, 0.0, 0.0]
    assert np.allclose(pose(0)[:, 2], [0.0, -1.0, 0.0])          # every camera looks down
    assert np.allclose(pose(0)[:, :3] @ pose(0)[:, :3].T, np.eye(3), atol=1e-6) and np.linalg.det(pose(0)[:, :3]) == pytest.approx(1.0)
    assert record["photos"][0]["focal"] == 300.0 and record["photos"][0]["width"] == 400

    points = map_views.flight_points(run, result["middle"], tmp_path / "points.bin")
    blob = (tmp_path / "points.bin").read_bytes()
    assert points == {"count": 2, "bytes": len(blob)} and blob[:4] == b"DSPT" and struct.unpack("<I", blob[4:8])[0] == 2
    xyz = np.frombuffer(blob, "<f4", 6, 8).reshape(2, 3)
    assert {tuple(row) for row in xyz.tolist()} == {(5.0, -50.0, 35.0), (6.0, -49.0, 36.0)}
    assert sorted(np.frombuffer(blob, np.uint8, 6, 8 + 24).reshape(2, 3).tolist()) == [[10, 20, 30], [40, 50, 60]]
    assert map_views.flight_preview(tmp_path / "nothing", names, tmp_path / "none.json") is None


def depth_file(path, depth):
    depth = np.asarray(depth, "<f4")
    path.write_bytes(f"{depth.shape[1]}&{depth.shape[0]}&1&".encode() + depth.tobytes())


def test_depth_measured_so_far_is_gathered_as_it_is_finished(tmp_path, monkeypatch):
    run = tmp_path / "run"
    names = ["a.jpg", "b.jpg"]
    centres = [(0.0, 0.0, 30.0), (20.0, 0.0, 30.0)]
    flight_model(run / "geo", centres, [((1.0, 2.0, 0.0), (200, 10, 10))], names=names)
    flight_model(run / "dense" / "sparse", centres, names=names)
    maps = run / "dense" / "stereo" / "depth_maps"
    maps.mkdir(parents=True)
    (run / "dense" / "images").mkdir()
    for name, colour in zip(names, [(10, 200, 30), (30, 40, 220)]):
        Image.new("RGB", (400, 300), colour).save(run / "dense" / "images" / name, "JPEG", quality=95)
    middle = [0.0, 0.0, 30.0]
    matched = map_views.matched_points(run, middle)
    assert matched[0].tolist() == [[1.0, 2.0, -30.0]]
    live = map_views.Emerging(run, middle, expected=2, matched=matched)
    assert live.progress() == (0, 0, 2) and live.gather() == 0 and live.write(tmp_path / "p.bin") is None

    depth = np.full((300, 400), 30.0, np.float32)
    depth[:, :200] = 0.0                                          # the western half failed the check
    depth_file(maps / "a.jpg.photometric.bin", depth)
    depth_file(maps / "a.jpg.geometric.bin", depth)
    assert live.progress() == (1, 1, 2)
    assert live.gather() == 0                                     # too fresh: the engine may still be writing it
    assert live.gather(settle_seconds=0.0) == 1 and live.gather(settle_seconds=0.0) == 0
    first = live.write(tmp_path / "p.bin")
    blob = (tmp_path / "p.bin").read_bytes()
    count = struct.unpack("<I", blob[4:8])[0]
    assert first["count"] == count and 1 < count <= 1 + live.budget
    xyz = np.frombuffer(blob, "<f4", count * 3, 8).reshape(count, 3)
    rgb = np.frombuffer(blob, np.uint8, count * 3, 8 + count * 12).reshape(count, 3)
    assert xyz[0].tolist() == [1.0, -30.0, -2.0] and rgb[0].tolist() == [200, 10, 10]      # the matched point stays first
    # Every depth sample lies on the ground under the first photo (30 m below the flight), east half only.
    assert np.allclose(xyz[1:, 1], -30.0, atol=1e-4) and xyz[1:, 0].min() >= 0.0 and xyz[1:, 0].max() <= 20.0
    assert np.abs(xyz[1:, 2]).max() <= 15.0
    assert np.abs(rgb[1:].astype(int) - [10, 200, 30]).max() <= 12                          # coloured from that photo

    depth_file(maps / "b.jpg.geometric.bin", np.full((300, 400), 30.0, np.float32))
    (maps / "broken.jpg.geometric.bin").write_bytes(b"400&300&1&short")
    assert live.gather(settle_seconds=0.0) == 1
    second = live.write(tmp_path / "p.bin")
    again = (tmp_path / "p.bin").read_bytes()
    assert second["count"] > count and second["count"] <= map_views.LIVE_POINTS
    # What was shown before is unchanged at the start of the larger set: a viewer can keep it.
    assert again[8:8 + count * 12] == blob[8:8 + count * 12]
    later = np.frombuffer(again, "<f4", second["count"] * 3, 8).reshape(-1, 3)[count:]
    assert later[:, 0].min() >= 0.0 and later[:, 0].max() <= 40.0 and np.allclose(later[:, 1], -30.0, atol=1e-4)


def test_a_depth_picture_must_match_its_own_header(tmp_path):
    good = tmp_path / "ok.bin"
    depth_file(good, np.arange(12, dtype=np.float32).reshape(3, 4))
    assert map_views._depth_picture(good).tolist() == np.arange(12, dtype=np.float32).reshape(3, 4).tolist()
    for name, payload in [("cut.bin", b"4&3&1&" + b"\0" * 40), ("colour.bin", b"4&3&3&" + b"\0" * 48), ("text.bin", b"four&3&1&" + b"\0" * 48),
                          ("none.bin", b"no header here"), ("huge.bin", b"99999&99999&1&")]:
        (tmp_path / name).write_bytes(payload)
        assert map_views._depth_picture(tmp_path / name) is None


def test_regions_join_cells_that_touch_corners_included():
    mask = np.zeros((6, 8), bool)
    mask[0:2, 0:3] = True
    mask[2, 3] = True                                             # touches the first block only at a corner
    mask[4:6, 5:8] = True
    regions = map_views._regions(mask)
    assert sorted(len(region) for region in regions) == [6, 7]
    assert sum(len(region) for region in regions) == int(mask.sum())
    assert map_views._regions(np.zeros((3, 3), bool)) == []


@pytest.mark.parametrize("partial", [False, True], ids=["points ready", "points still being written"])
def test_a_map_in_progress_shows_its_flight_and_the_depth_measured_so_far(tmp_path, monkeypatch, partial):
    import dronestrata.colmap_engine as colmap_engine
    import dronestrata.photo_map_engine as photo_map_engine
    from dronestrata.member_portal import worker

    names = [f"DJI_{index:04d}.JPG" for index in range(3)]
    centres = [(-15.0, 0.0, 30.0), (0.0, 0.0, 30.0), (15.0, 0.0, 30.0)]
    monkeypatch.setattr(photo_map_engine, "inspect_photo_set", lambda photos: Inspection(
        image_count=3, readable_image_count=3, gps_count=3, mean_megapixels=0.3, total_size_bytes=1, preflight_blockers=[], warnings=[]))
    monkeypatch.setattr(photo_map_engine, "resolve_colmap_ortho_resolution_m", lambda config, inspection: 0.05)

    class Clock:                                                  # every look at the clock is six seconds later
        now = 0.0

        def monotonic(self):
            self.now += 6.0
            return self.now

        def __getattr__(self, name):
            return getattr(time, name)

    monkeypatch.setattr(worker, "time", Clock())
    notes, during, surveys = [], {}, []
    real_ground = map_views.Ground
    monkeypatch.setattr(map_views, "Ground", lambda *args: surveys.append(1) or real_ground(*args))
    real_note = Store.note

    def note(self, job, stage=None, done=None, total=None, views=None):
        if stage is not None:
            notes.append((stage, done, total))
        return real_note(self, job, stage, done, total, views)

    monkeypatch.setattr(Store, "note", note)
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    _, other_token = store.account({"name": "visitor", "password": "a different long password"}, "local", True)
    other = store.member(other_token)["id"]
    job = submit_map(store, owner)
    listed = lambda: next(j for j in store.listing(owner)["jobs"] if j["id"] == job)

    def finished(path, depth):
        depth_file(path, depth)
        os.utime(path, (time.time() - 60, time.time() - 60))      # written a while ago: the engine is done with it

    def run_colmap(photos, run, **options):
        yield {"stage": "solve_cameras"}
        during["before"] = set(listed()["progress"].get("views", {}))
        flight_model(run / "geo", centres, [((float(x), 0.0, 0.0), (90, 120, 60)) for x in range(-20, 21, 4)], names=names)
        if partial:                                               # the engine has not finished writing its points
            whole = (run / "geo" / "points3D.bin").read_bytes()
            (run / "geo" / "points3D.bin").write_bytes(whole[:-7])
        yield {"stage": "georeference"}
        during["placed"] = dict(listed()["progress"]["views"])
        flight_model(run / "dense" / "sparse", centres, names=names)
        maps = run / "dense" / "stereo" / "depth_maps"
        maps.mkdir(parents=True)
        (run / "dense" / "images").mkdir()
        for name in names:
            Image.new("RGB", (400, 300), (60, 140, 70)).save(run / "dense" / "images" / name, "JPEG")
            finished(maps / f"{name}.photometric.bin", np.full((300, 400), 30.0, np.float32))
        for name in names[:2]:
            finished(maps / f"{name}.geometric.bin", np.full((300, 400), 30.0, np.float32))
        yield {"stage": "build_surface"}
        during["checking"] = listed()
        finished(maps / f"{names[2]}.geometric.bin", np.full((300, 400), 30.0, np.float32))
        yield {"stage": "build_surface"}
        during["joining"] = listed()
        (run / "ortho_debug").mkdir()
        (run / "QA").mkdir()
        classes = np.ones((60, 120), np.uint8)
        classes[28:32, 58:62] = 0
        geo_raster(run / "ortho_debug" / "dsm_support_origin.tif", classes, 1.0, (500000.0 - 60, 9000000.0 + 30))
        (run / "QA" / "georeference.json").write_text(json.dumps({"anchor": {"x": 500000.0, "y": 9000000.0, "z": 100.0}}))
        (run / "QA" / "dense_crop.json").write_text(json.dumps({"bounds_local": {"z": [0.0, 0.0]}, "vertical_center_m": 0.0}))
        yield {"ok": False, "stage": "build_orthomosaic", "status": "rejected", "failure": {"code": "ortho.dsm_support", "category": "quality_preflight"}}

    monkeypatch.setattr(colmap_engine, "run_colmap", run_colmap)
    worker.execute(store, job)

    # Nothing of the place is shown before the photos are placed; then the flight and its matched points.
    # Points the engine is still writing are simply not shown yet: the flight and the depth still are.
    assert during["before"] == {"thumbs", "cover"}
    assert during["placed"] == {"thumbs": 1, "cover": 1, "cameras": 1, **({} if partial else {"points": 1})}
    # Depth is counted photo by photo, under a stage name of its own, and the points grow only at the end here.
    assert (during["checking"]["stage"], during["checking"]["progress"]["done"], during["checking"]["progress"]["total"]) == ("surface_check", 2, 3)
    assert during["checking"]["progress"]["views"].get("points") == (None if partial else 1)
    assert during["joining"]["stage"] == "surface_join" and during["joining"]["progress"]["total"] is None
    assert during["joining"]["progress"]["views"]["points"] == (1 if partial else 2)
    assert notes == [("solve_cameras", None, None), ("georeference", None, None), ("build_surface", None, None),
                     ("surface_check", 2, 3), ("surface_join", None, None), ("build_orthomosaic", None, None)]

    result = listed()
    assert (result["state"], result["stage"]) == ("review", "map_review")
    views = result["progress"]["views"]
    assert set(views) == {"thumbs", "cover", "support", "cameras", "points", "coverage", "ground"}
    assert result["summary"]["map"]["photos"] == {"registered": 3, "total": 3, "counted": 3}
    assert surveys == [1]                                         # the ground is worked out once for both of its views
    assert result["summary"]["map"]["reasons"] == {"unit": "m2", "few": 0.0, "between": 0.0, "seen": 16.0}
    flight = json.loads(store.view(owner, job, "cameras", views["cameras"]).read_bytes())
    assert flight["plan"] is True and flight["placed"] == 3 and len(flight["photos"]) == 3
    blob = store.view(owner, job, "points", views["points"]).read_bytes()
    count = struct.unpack("<I", blob[4:8])[0]
    first = store.view(owner, job, "points", 1).read_bytes()
    if partial:
        assert count > 0 and views["points"] == 1                # the depth alone
    else:
        assert struct.unpack("<I", first[4:8])[0] == 11 and count > 11 and blob[8:8 + 11 * 12] == first[8:8 + 11 * 12]
    # Nothing a member is shown carries a file name, a path or a coordinate of the place.
    for kind in ("cameras", "ground"):
        text = store.view(owner, job, kind, views[kind]).read_text()
        assert "DJI_" not in text and str(tmp_path) not in text and "500000" not in text and "9000000" not in text
    for kind in ("cameras", "points", "coverage", "ground"):
        with pytest.raises(Problem):
            store.view(other, job, kind, views[kind])               # only the owner opens them
    assert not list((store.jobs / job).glob(".view-*"))


def test_a_live_view_that_cannot_be_made_never_changes_the_outcome(tmp_path, monkeypatch):
    from dronestrata.member_portal.worker import execute

    def broken(*args, **kwargs):
        raise RuntimeError("no picture today")

    for name in ("flight_preview", "matched_points", "coverage_picture", "ground_record"):
        monkeypatch.setattr(map_views, name, broken)

    def with_a_model(run):
        flight_model(run / "geo", [(0.0, 0.0, 30.0), (10.0, 0.0, 30.0)], names=["DJI_0000.JPG", "DJI_0001.JPG"])
        return {"ok": False, "stage": "build_orthomosaic", "status": "rejected", "failure": {"code": "ortho.dsm_support", "category": "quality_preflight"}}

    engine(monkeypatch, with_a_model)
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    job = submit_map(store, owner)
    execute(store, job)
    result = next(j for j in store.listing(owner)["jobs"] if j["id"] == job)
    assert (result["state"], result["stage"]) == ("review", "map_review")
    assert set(result["progress"]["views"]) == {"thumbs", "cover", "support"} and "reasons" not in result["summary"]["map"]


def placed_raster(path, array, size, east, north, nodata=None):
    """A small GeoTIFF as the engine writes them: one pixel size, the upper-left corner, a no-data value."""
    from PIL import TiffImagePlugin
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550], tags[33922] = (size, size, 0.0), (0.0, 0.0, 0.0, east, north, 0.0)
    if nodata is not None:
        tags[42113] = str(nodata)
    Image.fromarray(array).save(path, tiffinfo=tags)
    return path


def read_relief(path):
    raw = path.read_bytes()
    assert raw[:4] == b"DSRL"
    length = struct.unpack("<I", raw[4:8])[0]
    assert length % 4 == 0
    header = json.loads(raw[8:8 + length])
    grid = np.frombuffer(raw, "<u2", offset=8 + length).reshape(header["height"], header["width"])
    return header, np.where(grid > 0, (grid.astype(float) - 1) * header["step"], np.nan)


def test_heights_reach_the_page_on_the_mosaics_own_frame(tmp_path):
    dsm = np.full((40, 60), -9999, np.float32)
    rows, columns = np.mgrid[0:40, 0:60]
    dsm[5:35, 10:55] = (200 + 0.5 * columns + 0.25 * rows)[5:35, 10:55]
    placed_raster(tmp_path / "DSM.tif", dsm, 0.4, 441000.0, 9111000.0, -9999)
    placed_raster(tmp_path / "Orthomosaic.tif", np.full((160, 240, 4), 255, np.uint8), 0.1, 441000.0, 9111000.0)
    record = map_views.relief_record(tmp_path / "Orthomosaic.tif", tmp_path / "DSM.tif", tmp_path / "relief")
    header, heights = read_relief(tmp_path / "relief")
    assert (header["width"], header["height"]) == (60, 40) and header["metres"] == [24.0, 16.0] and header["cell"] == 0.4
    lowest = float(dsm[dsm > 0].min())
    known = dsm > 0
    assert np.array_equal(np.isfinite(heights), known)                          # nothing filled in, nothing lost
    assert np.allclose(heights[known], dsm[known] - lowest, atol=2e-3)
    assert record["span"] == header["span"] == round(float(dsm[known].max()) - lowest, 3)
    assert "441000" not in json.dumps(header) and not {"east", "north", "epsg"} & set(header)   # no position leaves with it


def test_a_smaller_height_grid_averages_and_leaves_half_empty_cells_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(map_views, "RELIEF_EDGE", 16)
    dsm = np.arange(64 * 32, dtype=np.float32).reshape(32, 64) / 100
    dsm[:4, :4] = -9999                                                        # one whole cell of 4 x 4
    dsm[4:8, 4:7] = -9999                                                      # three quarters of another
    dsm[8:12, 8:10] = -9999                                                    # half of a third: kept, from what is there
    placed_raster(tmp_path / "DSM.tif", dsm, 0.5, 100.0, 900.0, -9999)
    placed_raster(tmp_path / "Orthomosaic.tif", np.zeros((64, 128, 3), np.uint8), 0.25, 100.0, 900.0)
    header = map_views.relief_record(tmp_path / "Orthomosaic.tif", tmp_path / "DSM.tif", tmp_path / "relief")
    _, heights = read_relief(tmp_path / "relief")
    assert (header["width"], header["height"], header["cell"], header["reach"]) == (16, 8, 2.0, [1.0, 1.0])
    assert np.isnan(heights[0, 0]) and np.isnan(heights[1, 1]) and np.isfinite(heights[2, 2])
    # The lowest cell is the one right of the empty corner; every other is measured from it.
    lowest = float(dsm[0:4, 4:8].mean())
    assert heights[0, 1] == 0 and abs(heights[5, 9] - (float(dsm[20:24, 36:40].mean()) - lowest)) < 0.02
    assert abs(heights[2, 2] - (float(dsm[8:12, 10:12].mean()) - lowest)) < 0.02           # only from its measured half


def test_products_that_do_not_share_a_frame_give_no_relief(tmp_path):
    dsm = np.ones((20, 20), np.float32)
    ortho = placed_raster(tmp_path / "Orthomosaic.tif", np.full((80, 80, 4), 255, np.uint8), 0.1, 500.0, 700.0)
    assert map_views.relief_record(ortho, placed_raster(tmp_path / "a.tif", dsm, 0.4, 500.13, 700.0), tmp_path / "r") is None    # a third of a cell aside
    assert not (tmp_path / "r").exists()
    assert map_views.relief_record(ortho, placed_raster(tmp_path / "far.tif", dsm, 0.4, 9000.0, 700.0), tmp_path / "r") is None
    Image.fromarray(dsm).save(tmp_path / "nowhere.tif")
    assert map_views.relief_record(ortho, tmp_path / "nowhere.tif", tmp_path / "r") is None
    assert map_views.relief_record(ortho, tmp_path / "missing.tif", tmp_path / "r") is None
    # A height model that covers only part of the mosaic leaves the rest without heights.
    part = placed_raster(tmp_path / "part.tif", np.arange(100, dtype=np.float32).reshape(10, 10), 0.4, 502.0, 698.0)
    header = map_views.relief_record(ortho, part, tmp_path / "relief")
    _, heights = read_relief(tmp_path / "relief")
    assert (header["width"], header["height"]) == (20, 20) and np.isfinite(heights).sum() == 100
    assert np.isfinite(heights[5:15, 5:15]).all() and heights[5, 5] == 0


def test_heights_without_a_picture_stay_in_the_geotiff(tmp_path):
    dsm = np.arange(400, dtype=np.float32).reshape(20, 20)
    mosaic = np.full((80, 80, 4), 255, np.uint8)
    mosaic[:, 40:, 3] = 0                                              # the picture ends halfway
    record = map_views.relief_record(placed_raster(tmp_path / "o.tif", mosaic, 0.1, 5.0, 9.0),
                                     placed_raster(tmp_path / "d.tif", dsm, 0.4, 5.0, 9.0), tmp_path / "relief")
    _, heights = read_relief(tmp_path / "relief")
    assert np.isfinite(heights[:, :10]).all() and not np.isfinite(heights[:, 10:]).any() and record["known"] == 0.5


def read_detail(path):
    raw = path.read_bytes()
    assert raw[:4] == b"DSTL"
    length = struct.unpack("<I", raw[4:8])[0]
    header = json.loads(raw[8:8 + length])
    count = sum(level["columns"] * level["rows"] for level in header["levels"])
    sizes = np.frombuffer(raw, "<u4", count=count, offset=8 + length)
    starts = [int(v) for v in 8 + length + 4 * count + np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))]
    assert starts[-1] == len(raw)
    return header, sizes, lambda i: Image.open(io.BytesIO(raw[starts[i]:starts[i + 1]]))


def test_the_mosaic_is_cut_into_tiles_at_its_own_resolution(tmp_path, monkeypatch):
    monkeypatch.setattr(map_views, "PREVIEW_EDGE", 700)
    rows, columns = np.mgrid[0:900, 0:1300]
    mosaic = np.dstack((columns // 6, rows // 4, np.full_like(rows, 90), np.full_like(rows, 255))).astype(np.uint8)
    mosaic[:512, :512, 3] = 0                                          # one tile of the full resolution is empty
    record = map_views.detail_pack(placed_raster(tmp_path / "o.tif", mosaic, 0.05, 1.0, 1.0), tmp_path / "detail")
    header, sizes, tile = read_detail(tmp_path / "detail")
    assert [(v["width"], v["height"], v["columns"], v["rows"], v["first"]) for v in header["levels"]] == [(1300, 900, 3, 2, 0), (650, 450, 2, 1, 6)]
    assert sizes[0] == 0 and (sizes[1:] > 0).all() and record["tiles"] == 7
    right = np.asarray(tile(5)).astype(int)                            # the lower right corner of the full resolution
    assert right.shape == (900 - 512, 1300 - 1024, 3)
    assert abs(right[..., 0] - mosaic[512:, 1024:, 0]).mean() < 4 and abs(right[..., 1] - mosaic[512:, 1024:, 1]).mean() < 4
    whole = np.asarray(tile(6)).astype(int)
    assert whole.shape == (450, 512, 3) and abs(whole[300:, :, 0] - mosaic[600:900:2, 0:1024:2, 0]).mean() < 4
    assert abs(whole[100, 100] - np.array([8, 19, 14])).max() < 6      # the empty part shows the stage behind it
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob("*.tiles"))
