# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures a member can open for a map or inspection job.

Three small private views, each derived from files the job already has:

* the photos received, as a wall of thumbnails (same container as the scene path);
* where the map's surface is measured, estimated, filled or missing, taken
  unchanged from the engine's own support-origin raster;
* the finished mosaic's preview, when a mosaic was built.

Two more describe the photos behind each part of the map: how many registered photos
had each place in frame, and where each photo was taken and what ground it covered.
From those, every place without a surface gets a measured reason: too few photos
reached it, or enough photos saw it and still no surface could be measured.

While a map is being worked out, the same photo positions and the depth measured so
far are published in the scene path's formats, so the member's page can show the
place taking shape.

Nothing here decides whether a map is published. The engine's gates do that;
these views only let a member see what the gates saw.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image

THUMB_EDGE = 320
COVER = (640, 360)           # the picture on a project's card until a result has one of its own
# EXIF orientation -> the turn that sets the picture upright.
_UPRIGHT = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
            5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90}
PREVIEW_EDGE = 2048
# The engine's support-origin codes (orthorectify.py, DSM_SUPPORT_ORIGIN) under member-facing names.
SUPPORT = {"missing": 0, "direct": 1, "estimate": 2, "fill": 3}
_WEAKEST_FIRST = ("missing", "fill", "estimate", "direct")
MAX_RASTER_PIXELS = 400_000_000
COVERAGE_EDGE = 512          # the photo-count grid is at most this many cells on its longer side
# Why a place has no surface, by the number of registered photos that had it in frame. A surface
# needs two photos; the engine asks for agreement between more. The count is taken at the lowest,
# middle and highest height the surface may have there, and a reason is only given when all three agree.
FEW_BELOW, SEEN_FROM = 2, 3
# The heights come from the matched points near the place: the lowest and highest within about
# HEIGHT_REACH_M, widened by HEIGHT_MARGIN_M. Without matched points the engine's own bounds are used.
HEIGHT_BIN_M, HEIGHT_REACH_M, HEIGHT_MARGIN_M = 8.0, 12.0, 2.0
HEIGHT_MIN_TRACK, HEIGHT_MAX_ERROR = 3, 2.0
REASONS = ("few", "between", "seen")
PLACES = 6
OUTLINE_STEPS = 3            # points along each edge of a photo's outline on the ground
LIVE_POINTS = 200_000        # points shown while a map is being worked out
MATCHED_POINTS = 60_000      # of which matched points, shown as soon as the photos are placed


def photo_wall(photos_dir: Path, names: list[str], target: Path) -> dict:
    """One private file with a small copy of every photo: 4-byte header length, JSON index, JPEGs.

    Thumbnails keep the encoded-raster orientation and carry no metadata; the
    index gives each photo's EXIF orientation so a viewer can turn it upright.
    """
    index, blobs, offset = [], [], 0
    for slot, name in enumerate(names):
        try:
            with Image.open(Path(photos_dir) / name) as image:
                orientation = image.getexif().get(0x0112, 1)
                image.draft("RGB", (THUMB_EDGE, THUMB_EDGE))       # decode at a fraction of full size
                picture = image.convert("RGB")
            picture.thumbnail((THUMB_EDGE, THUMB_EDGE), Image.Resampling.BILINEAR)
            buffer = io.BytesIO()
            picture.save(buffer, "JPEG", quality=72)
        except (OSError, ValueError):
            continue                                                # an unreadable photo has no thumbnail
        data = buffer.getvalue()
        index.append({"slot": slot, "offset": offset, "size": len(data),
                      "orientation": orientation if orientation in range(1, 9) else 1})
        blobs.append(data)
        offset += len(data)
    header = json.dumps({"schema": "dronestrata.thumbs/v1", "items": index}, separators=(",", ":")).encode()
    payload = struct.pack(">I", len(header)) + header + b"".join(blobs)
    _replace(target, payload)
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "count": len(index)}


def cover_picture(photos_dir: Path, names: list[str], target: Path) -> dict | None:
    """One of the member's own photos, small and upright, for the project's card.

    It is the photo from the middle of the set (or the nearest readable one), trimmed to the card's
    shape. Only pixels are copied: no metadata, no file name. The page labels it as a photo, so it
    is never taken for a result.
    """
    middle = (len(names) - 1) / 2
    for slot in sorted(range(len(names)), key=lambda index: abs(index - middle))[:8]:
        try:
            with Image.open(Path(photos_dir) / names[slot]) as image:
                orientation = image.getexif().get(0x0112, 1)
                image.draft("RGB", (COVER[0] * 2, COVER[1] * 2))
                picture = image.convert("RGB")
        except (OSError, ValueError):
            continue
        if orientation in _UPRIGHT:
            picture = picture.transpose(_UPRIGHT[orientation])
        # Fill the card's shape from the middle of the photo.
        scale = max(COVER[0] / picture.width, COVER[1] / picture.height)
        size = (max(COVER[0], round(picture.width * scale)), max(COVER[1], round(picture.height * scale)))
        picture = picture.resize(size, Image.Resampling.LANCZOS)
        left, top = (size[0] - COVER[0]) // 2, (size[1] - COVER[1]) // 2
        buffer = io.BytesIO()
        picture.crop((left, top, left + COVER[0], top + COVER[1])).save(buffer, "JPEG", quality=80, optimize=True)
        _replace(target, buffer.getvalue())
        return {"slot": slot, "bytes": buffer.tell()}
    return None


def support_picture(debug_dir: Path, target: Path) -> dict | None:
    """Write the support classes as a PNG and return their areas.

    Red holds the class (0 missing, 1 direct, 2 estimate, 3 fill); alpha is 255
    inside the area the registered photos cover and 0 outside it. Areas are
    counted on the engine's full-resolution raster, never on the reduced picture.
    Returns ``None`` when the run did not get as far as a surface.
    """
    origin = _mask(Path(debug_dir) / "dsm_support_origin.tif")
    if origin is None:
        return None
    classes, pixel = origin
    expected = _mask(Path(debug_dir) / "dsm_expected_footprint.tif")
    inside = expected[0] > 0 if expected is not None and expected[0].shape == classes.shape else np.ones(classes.shape, bool)
    classes = np.where(classes <= 3, classes, 0)
    covered = inside | (classes > 0)
    if not covered.any():
        return None
    counts = {name: int(((classes == code) & covered).sum()) for name, code in SUPPORT.items()}
    total = sum(counts.values())
    record = {"schema": "dronestrata.map-support/v1", "cells": counts,
              "share": {name: round(count / total, 4) for name, count in counts.items()}}
    if pixel:
        record["pixel_m"] = round(pixel, 4)
        record["area_m2"] = {name: round(count * pixel * pixel, 1) for name, count in counts.items()}

    factor = max(1, -(-max(classes.shape) // PREVIEW_EDGE))
    if factor > 1:
        classes, covered = _reduce(classes, covered, factor)
    rgba = np.zeros(classes.shape + (4,), np.uint8)
    rgba[..., 0] = classes
    rgba[..., 3] = np.where(covered, 255, 0)
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, "PNG", optimize=True)
    _replace(target, buffer.getvalue())
    record["picture"] = {"width": int(classes.shape[1]), "height": int(classes.shape[0]), "reduced_by": factor}
    return record


def surface_gaps(debug_dir: Path) -> dict | None:
    """The engine's own measurements of the holes in the surface, as plain numbers.

    ``largest_m2`` and ``count`` describe holes enclosed by the map; ``edge_m2`` is the
    largest missing area that reaches the map's edge. ``None`` when the run kept none.
    """
    integrity = None
    for name, path in (("stage_result.json", ("evidence", "surface_integrity")),
                       ("stats.json", ("dsm_support_measurement", "bounded_surface_integrity"))):
        try:
            found = json.loads((Path(debug_dir) / name).read_text())
            for key in path:
                found = found[key]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(found, dict):
            integrity = found
            break
    if integrity is None:
        return None
    facts = {}
    for name, field in (("largest_m2", "largest_internal_hole_area_m2"),
                        ("count", "internal_hole_count_at_least_one_square_metre"),
                        ("edge_m2", "largest_boundary_connected_gap_area_m2")):
        value = integrity.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value < 1e12:
            facts[name] = int(value) if name == "count" else round(float(value), 1)
    return facts or None


def ortho_picture(debug_dir: Path, target: Path) -> dict | None:
    """A JPEG of the engine's own mosaic preview, flattened on the stage colour. ``None`` without a mosaic."""
    source = Path(debug_dir) / "ortho_preview.png"
    if not source.is_file():
        return None
    try:
        with Image.open(source) as image:
            if image.width * image.height > MAX_RASTER_PIXELS:
                return None
            picture = image.convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    picture.thumbnail((PREVIEW_EDGE, PREVIEW_EDGE), Image.Resampling.LANCZOS)
    flat = Image.new("RGB", picture.size, (8, 19, 14))
    flat.paste(picture, mask=picture.getchannel("A"))
    buffer = io.BytesIO()
    flat.save(buffer, "JPEG", quality=86)
    _replace(target, buffer.getvalue())
    return {"width": flat.width, "height": flat.height}


RELIEF_EDGE = 1024           # the height grid sent to the page has at most this many cells on its longer side
_RELIEF_MAGIC = b"DSRL"


def _placed_raster(path: Path, modes: tuple[str, ...]):
    """A raster's open image, its pixel size and the easting and northing of its upper-left corner, or ``None``."""
    image = Image.open(path)
    tags = image.tag_v2 if hasattr(image, "tag_v2") else {}
    scale, tie = tags.get(33550), tags.get(33922)
    if (image.mode not in modes or image.width * image.height > MAX_RASTER_PIXELS or not scale or not tie or len(tie) < 6
            or tie[0] or tie[1] or not 0 < scale[0] < 1000 or abs(scale[0] - scale[1]) > 1e-6 * scale[0]):
        image.close()
        return None
    return image, float(scale[0]), float(tie[3]), float(tie[4])


def relief_record(ortho: Path, dsm: Path, target: Path) -> dict | None:
    """The delivered height model on the delivered mosaic's frame, small enough to turn by hand in a browser.

    Only ever made from the two accepted products. The page gets what the DSM says, averaged over each
    cell: nothing is filled in, smoothed or exaggerated here, and a cell less than half measured stays empty.
    Heights without a picture of the place (the DSM can reach past the mosaic) are left to the GeoTIFF.

    Layout: ``DSRL``, the length of a JSON header, the header (padded to four bytes), then rows of
    little-endian 16-bit heights from the north edge. 0 is "no height"; v is ``low + (v - 1) * step`` metres.
    """
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, MAX_RASTER_PIXELS
    try:
        frame = _placed_raster(Path(ortho), ("RGB", "RGBA"))
        if frame is None:
            return None
        image, size, east, north = frame
        across, down = image.width * size, image.height * size
        alpha = None
        with image:
            if image.mode == "RGBA":
                image.load()
                alpha = image.getchannel("A")
        heights = _placed_raster(Path(dsm), ("F",))
        if heights is None:
            return None
        image, cell, west, top = heights
        with image:
            nodata = image.tag_v2.get(42113)
            grid = np.asarray(image, np.float32)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    known = np.isfinite(grid)
    if nodata is not None:
        try:
            known &= grid != np.float32(float(str(nodata).strip("\x00 ")))
        except ValueError:
            return None
    # The mosaic's frame in height cells: where the two products differ in extent, the mosaic decides.
    columns, rows = max(1, round(across / cell)), max(1, round(down / cell))
    left, above = round((east - west) / cell), round((top - north) / cell)
    # Both come from one build and share their corner. A shift of more than a quarter of a cell means they do not.
    if abs((east - west) / cell - left) > 0.25 or abs((top - north) / cell - above) > 0.25 or columns * rows > MAX_RASTER_PIXELS:
        return None
    framed, valid = np.zeros((rows, columns), np.float32), np.zeros((rows, columns), bool)
    y0, y1 = max(0, -above), min(rows, grid.shape[0] - above)
    x0, x1 = max(0, -left), min(columns, grid.shape[1] - left)
    if y0 >= y1 or x0 >= x1:
        return None
    framed[y0:y1, x0:x1] = grid[y0 + above:y1 + above, x0 + left:x1 + left]
    valid[y0:y1, x0:x1] = known[y0 + above:y1 + above, x0 + left:x1 + left]
    if alpha is not None:
        valid &= np.asarray(alpha.resize((columns, rows), Image.Resampling.BOX)) > 127
    framed[~valid] = 0
    factor = max(1, -(-max(rows, columns) // RELIEF_EDGE))
    if factor > 1:
        high, wide = -(-rows // factor), -(-columns // factor)
        pad = ((0, high * factor - rows), (0, wide * factor - columns))
        shape = (high, factor, wide, factor)
        count = np.pad(valid, pad).reshape(shape).sum(axis=(1, 3))
        total = np.pad(framed, pad).reshape(shape).sum(axis=(1, 3), dtype=np.float64)
        framed = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        valid = 2 * count >= factor * factor
    if int(valid.sum()) < 16:
        return None
    low, high_value = float(framed[valid].min()), float(framed[valid].max())
    step = max((high_value - low) / 65534.0, 1e-4)
    coded = np.zeros(framed.shape, "<u2")
    coded[valid] = np.clip(np.rint((framed[valid] - low) / step) + 1, 1, 65535).astype("<u2")
    record = {"schema": "dronestrata.map-relief/v1", "width": int(coded.shape[1]), "height": int(coded.shape[0]),
              "metres": [round(across, 3), round(down, 3)], "cell": round(cell * factor, 5),
              # How far the last cells reach past the mosaic's edge, as a part of the grid.
              "reach": [round(columns / (coded.shape[1] * factor), 6), round(rows / (coded.shape[0] * factor), 6)],
              "span": round(high_value - low, 3), "step": step, "known": round(float(valid.mean()), 4)}
    header = json.dumps(record, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    _replace(target, _RELIEF_MAGIC + struct.pack("<I", len(header)) + header + coded.tobytes())
    return record


DETAIL_TILE = 512
_DETAIL_MAGIC = b"DSTL"


def detail_pack(ortho: Path, target: Path) -> dict | None:
    """The delivered mosaic at its own resolution, as tiles the page fetches only where someone looks closely.

    Layout: ``DSTL``, the length of a JSON header, the header (padded to four bytes), one little-endian
    32-bit size per tile (0 where the mosaic is empty), then the tiles as JPEG in the same order: level
    by level from full resolution down, each half the one before, row by row from the north-west corner.
    """
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, MAX_RASTER_PIXELS
    try:
        with Image.open(ortho) as image:
            if image.mode not in ("RGB", "RGBA") or image.width * image.height > MAX_RASTER_PIXELS:
                return None
            image.load()
            alpha = image.getchannel("A") if image.mode == "RGBA" else Image.new("L", image.size, 255)
            flat = Image.new("RGB", image.size, (8, 19, 14))
            flat.paste(image, mask=alpha)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    levels, sizes = [], []
    body = target.with_name(target.name + ".tiles")
    with body.open("wb") as out:
        while True:
            columns, rows = -(-flat.width // DETAIL_TILE), -(-flat.height // DETAIL_TILE)
            levels.append({"width": flat.width, "height": flat.height, "columns": columns, "rows": rows, "first": len(sizes)})
            for y in range(0, flat.height, DETAIL_TILE):
                for x in range(0, flat.width, DETAIL_TILE):
                    box = (x, y, min(x + DETAIL_TILE, flat.width), min(y + DETAIL_TILE, flat.height))
                    if alpha.crop(box).getbbox() is None:
                        sizes.append(0)
                        continue
                    buffer = io.BytesIO()
                    flat.crop(box).save(buffer, "JPEG", quality=84, subsampling="4:2:0", optimize=True)
                    out.write(buffer.getbuffer())
                    sizes.append(buffer.tell())
            if max(flat.size) <= PREVIEW_EDGE:
                break
            flat, alpha = flat.reduce(2), alpha.reduce(2)
    record = {"schema": "dronestrata.map-detail/v1", "tile": DETAIL_TILE, "levels": levels}
    header = json.dumps(record, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    temporary = target.with_name(target.name + ".part")
    with temporary.open("wb") as out, body.open("rb") as tiles:
        out.write(_DETAIL_MAGIC + struct.pack("<I", len(header)) + header + np.asarray(sizes, "<u4").tobytes())
        shutil.copyfileobj(tiles, out, 4 * 1024 ** 2)
    body.unlink()
    temporary.replace(target)
    return {**record, "bytes": target.stat().st_size, "tiles": sum(1 for size in sizes if size)}


class Ground:
    """What the registered photos covered, worked out once for the views that show it."""

    def __init__(self, run: Path, names: list[str]):
        from dronestrata.scene.colmap_io import qvec_to_rotation, read_cameras, read_images

        run = Path(run)
        self.ok = False
        origin = _mask(run / "ortho_debug" / "dsm_support_origin.tif", placed=True)
        if origin is None:
            return
        classes, pixel, corner = origin
        if not pixel or corner is None:
            return
        try:
            anchor = json.loads((run / "QA" / "georeference.json").read_text())["anchor"]
            crop = json.loads((run / "QA" / "dense_crop.json").read_text())
            low, high = (float(v) for v in crop["bounds_local"]["z"])
            middle = float(crop.get("vertical_center_m", (low + high) / 2))
            anchor = (float(anchor["x"]), float(anchor["y"]))
            cameras = read_cameras(run / "geo" / "cameras.bin")
            images = read_images(run / "geo" / "images.bin", with_points=False)
        except (OSError, ValueError, KeyError, TypeError):
            return
        if not all(map(math.isfinite, (low, middle, high, *anchor))) or not low <= middle <= high:
            return
        expected = _mask(run / "ortho_debug" / "dsm_expected_footprint.tif")
        inside = expected[0] > 0 if expected is not None and expected[0].shape == classes.shape else np.ones(classes.shape, bool)
        classes = np.where(classes <= 3, classes, 0)
        self.missing = (classes == 0) & inside
        self.pixel, self.shape = pixel, classes.shape
        rows, columns = classes.shape
        self.step = step = max(1, -(-max(rows, columns) // COVERAGE_EDGE))
        self.grid = grid = (-(-rows // step), -(-columns // step))
        # Cell centres in the model's own frame: metres east and north of the run's anchor.
        east = corner[0] + (np.arange(grid[1]) + 0.5) * step * pixel - anchor[0]
        north = corner[1] - (np.arange(grid[0]) + 0.5) * step * pixel - anchor[1]
        self.span = (columns * pixel, rows * pixel)
        slot_of = {name: slot for slot, name in enumerate(names)}
        levels = _local_heights(run / "geo" / "points3D.bin", east, north, (low, middle, high))
        self.heights = "matched points nearby" if levels is not None else "the engine's bounds"
        if levels is None:
            levels = np.stack([np.full(grid, value) for value in (low, middle, high)])
        counts = np.zeros((3, *grid), np.uint16)
        self.photos = []
        to_picture = lambda xy: [round(float((xy[0] + anchor[0] - corner[0]) / self.span[0]), 4),
                                 round(float((corner[1] - xy[1] - anchor[1]) / self.span[1]), 4)]
        centres = []
        for image in sorted(images.values(), key=lambda item: item["name"]):
            camera = cameras.get(image["camera_id"])
            if camera is None or image["name"] not in slot_of:
                continue
            rotation = qvec_to_rotation(image["qvec"])
            translation = np.asarray(image["tvec"], float)
            centre = -rotation.T @ translation
            centres.append(centre)
            # The photo's outline on the lowest level it may meet bounds the cells worth projecting.
            widest, outline = _outline(camera, rotation, centre, low), _outline(camera, rotation, centre, middle)
            if widest is None or outline is None:
                continue                                             # this photo does not look down at the ground
            c0, c1 = np.searchsorted(east, [widest[:, 0].min(), widest[:, 0].max()])
            r0, r1 = np.searchsorted(-north, [-widest[:, 1].max(), -widest[:, 1].min()])
            c0, c1, r0, r1 = max(c0 - 1, 0), min(c1 + 1, grid[1]), max(r0 - 1, 0), min(r1 + 1, grid[0])
            if c0 >= c1 or r0 >= r1:
                continue
            x, y = np.meshgrid(east[c0:c1], north[r0:r1])
            for layer in range(3):
                points = np.column_stack((x.ravel(), y.ravel(), levels[layer, r0:r1, c0:c1].ravel()))
                counts[layer, r0:r1, c0:c1] += _in_frame(camera, rotation, translation, points).reshape(x.shape)
            self.photos.append({"slot": slot_of[image["name"]], "at": to_picture(centre),
                                "outline": [to_picture(point) for point in outline]})
        if not self.photos:
            return
        # Where the middle of the flight falls on the map picture: the point a view of the
        # photo positions is drawn around, so that view and this picture can be laid over each other.
        self.middle = to_picture(np.median(np.array(centres), axis=0))
        self.registered = len(centres)            # placed by the engine, whether or not they look down at this ground
        self.photos.sort(key=lambda photo: photo["slot"])
        self.counts = np.minimum(counts, 250).astype(np.uint8)
        self.low, self.high = self.counts.min(axis=0), self.counts.max(axis=0)
        self.ok = True

    def reasons(self) -> np.ndarray:
        """0 few, 1 between, 2 seen, for every cell of the photo-count grid."""
        return np.where(self.high < FEW_BELOW, 0, np.where(self.low >= SEEN_FROM, 2, 1)).astype(np.uint8)


def coverage_picture(ground: Ground, target: Path) -> dict | None:
    """The photo counts as a PNG: red the fewest, green the middle and blue the most photos per place.

    The three channels are the counts at the lowest, middle and highest height the surface
    may have there. A photo counts when the place is inside its frame; what stands between
    the camera and the place is not considered.
    """
    if not ground.ok:
        return None
    picture = np.dstack((ground.low, ground.counts[1], ground.high))
    buffer = io.BytesIO()
    Image.fromarray(picture, "RGB").save(buffer, "PNG", optimize=True)
    _replace(target, buffer.getvalue())
    return {"width": int(ground.grid[1]), "height": int(ground.grid[0])}


def ground_record(ground: Ground, target: Path) -> dict | None:
    """Where each photo was taken, the ground it covered, and the largest places without a surface.

    Positions are fractions of the map picture's width and height: no coordinates, file
    names or paths. A place carries the reason it has no surface and the range of photos
    that had it in frame. It is something to look at, never an instruction to fly.
    """
    if not ground.ok:
        return None
    step, pixel = ground.step, ground.pixel
    rows, columns = ground.shape
    # Areas are counted on the engine's own cells; each takes the reason of the count cell it lies in.
    reason = ground.reasons()
    full = np.repeat(np.repeat(reason, step, axis=0), step, axis=1)[:rows, :columns]
    cells = {name: int(((full == code) & ground.missing).sum()) for code, name in enumerate(REASONS)}
    # Places: neighbouring count cells that are mostly without a surface and share one reason.
    padded = np.zeros((ground.grid[0] * step, ground.grid[1] * step), bool)
    padded[:rows, :columns] = ground.missing
    per_cell = padded.reshape(ground.grid[0], step, ground.grid[1], step).sum(axis=(1, 3))
    hollow = per_cell * 2 >= step * step
    places = []
    for code, name in enumerate(REASONS):
        for members in _regions(hollow & (reason == code)):
            r, c = members[:, 0], members[:, 1]
            # The mark sits on the member cell nearest the middle, so it is always inside the place.
            nearest = members[np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)]
            places.append({"reason": name, "cells": int(per_cell[r, c].sum()),
                           "at": [round((nearest[1] + 0.5) * step / columns, 4), round((nearest[0] + 0.5) * step / rows, 4)],
                           "box": [round(c.min() * step / columns, 4), round(r.min() * step / rows, 4),
                                   round(min(1.0, (c.max() + 1) * step / columns), 4), round(min(1.0, (r.max() + 1) * step / rows), 4)],
                           "photos": [int(ground.low[r, c].min()), int(ground.high[r, c].max())]})
    places.sort(key=lambda place: -place["cells"])
    places = places[:PLACES]
    for place in places:
        place["area_m2"] = round(place.pop("cells") * pixel * pixel, 1)
    record = {"schema": "dronestrata.map-ground/v1", "registered": ground.registered, "counted_photos": len(ground.photos),
              "span_m": [round(ground.span[0], 2), round(ground.span[1], 2)], "north": "up", "middle": ground.middle,
              "counted": "photos with the place in frame, at the lowest, middle and highest surface height there",
              "heights": ground.heights,
              "reasons": {"unit": "m2", **{name: round(count * pixel * pixel, 1) for name, count in cells.items()}},
              "thresholds": {"few_below": FEW_BELOW, "seen_from": SEEN_FROM},
              "places": places, "photos": ground.photos, "automatic_flight_order": False}
    _replace(target, json.dumps(record, separators=(",", ":")).encode())
    return {"registered": record["registered"], "counted": record["counted_photos"], "reasons": record["reasons"],
            "places": len(places)}


def flight_preview(run: Path, names: list[str], target: Path) -> dict | None:
    """The registered photo positions of a map in progress, in the scene path's preview format.

    The frame is metres east, up and south of the middle of the flight, so a viewer that
    looks from the south sees north at the top, as on the finished map.
    """
    from dronestrata.scene.colmap_io import focal_length, qvec_to_rotation, read_cameras, read_images

    try:
        cameras = read_cameras(Path(run) / "geo" / "cameras.bin")
        images = read_images(Path(run) / "geo" / "images.bin", with_points=False)
    except (OSError, ValueError):
        return None
    slot_of = {name: slot for slot, name in enumerate(names)}
    placed = {}
    for image in images.values():
        camera = cameras.get(image["camera_id"])
        if camera is None or image["name"] not in slot_of:
            continue
        rotation = qvec_to_rotation(image["qvec"])
        placed[slot_of[image["name"]]] = (rotation, -rotation.T @ np.asarray(image["tvec"], float), camera)
    if len(placed) < 2:
        return None
    middle = np.median(np.array([centre for _, centre, _ in placed.values()]), axis=0)
    photos = []
    for slot in range(len(names)):
        entry = {"slot": slot, "order": slot, "state": "joined" if slot in placed else "unplaced", "group": 0 if slot in placed else None}
        if slot in placed:
            rotation, centre, camera = placed[slot]
            matrix = np.column_stack((_TO_VIEW @ rotation.T, _TO_VIEW @ (centre - middle)))
            entry.update({"c2w": [round(float(v), 4) for v in matrix.reshape(-1)], "focal": round(focal_length(camera), 3),
                          "width": camera["width"], "height": camera["height"]})
        photos.append(entry)
    record = {"schema": "dronestrata.scene-preview/v1", "frame": "east-up-south metres", "up": [0, 1, 0], "plan": True,
              "photos": photos, "placed": len(placed), "total": len(names)}
    _replace(target, json.dumps(record, separators=(",", ":")).encode())
    return {"placed": len(placed), "total": len(names), "middle": middle.tolist()}


def matched_points(run: Path, middle: list[float], limit: int = MATCHED_POINTS):
    """The best-supported matched points of a map in progress, about the middle of the flight."""
    from dronestrata.scene.colmap_io import read_points

    try:
        points = read_points(Path(run) / "geo" / "points3D.bin")
    except (OSError, ValueError, struct.error):
        return None
    if not len(points["xyz"]):
        return None
    keep = np.lexsort((points["error"], -points["track_length"]))[:limit]
    xyz, rgb = points["xyz"][keep], points["rgb"][keep]
    # A few stray points far above or below would shrink the place to a dot.
    span = np.percentile(xyz, [1, 99], axis=0)
    margin = (span[1] - span[0]) * 0.25 + 1.0
    calm = np.all((xyz >= span[0] - margin) & (xyz <= span[1] + margin), axis=1)
    return (xyz[calm] - np.asarray(middle, float)).astype("<f4"), np.ascontiguousarray(rgb[calm], np.uint8)


def flight_points(run: Path, middle: list[float], target: Path, limit: int = MATCHED_POINTS) -> dict | None:
    """Write the matched points: a count, then float32 xyz and uint8 rgb per point."""
    matched = matched_points(run, middle, limit)
    return write_points(target, *matched) if matched else None


class Emerging:
    """Depth measured so far, gathered photo by photo while the surface is being built.

    Reads the engine's own checked depth pictures as they are finished. Every sample is a
    measured depth at a pixel of one photo, placed in the same frame as the photo positions.
    Nothing is filled in or smoothed; the cleaned surface comes later and replaces this.

    The points only ever grow: the matched points come first, then each photo's samples in the
    order the photos were finished, so a viewer can keep what it shows and fade in what is new.
    """

    def __init__(self, run: Path, middle: list[float], expected: int, matched=None):
        self.run, self.middle = Path(run), np.asarray(middle, float)
        self.expected = max(1, expected)
        self.seen: set[str] = set()
        self.xyz: list[np.ndarray] = [matched[0]] if matched else []
        self.rgb: list[np.ndarray] = [matched[1]] if matched else []
        self.first = len(self.xyz)
        self.budget = max(200, (LIVE_POINTS - (len(matched[0]) if matched else 0)) // self.expected)
        self.model = None

    def progress(self) -> tuple[int, int, int]:
        """(first-pass depth pictures, checked depth pictures, photos) on disk now."""
        folder = self.run / "dense" / "stereo" / "depth_maps"
        try:
            names = [entry.name for entry in folder.iterdir()]
        except OSError:
            return 0, 0, self.expected
        return (sum(name.endswith(".photometric.bin") for name in names),
                sum(name.endswith(".geometric.bin") for name in names), self.expected)

    def gather(self, settle_seconds: float = 3.0) -> int:
        """Take in checked depth pictures finished since the last call. Returns how many were added."""
        from dronestrata.scene.colmap_io import qvec_to_rotation, read_cameras, read_images

        dense = self.run / "dense"
        folder = dense / "stereo" / "depth_maps"
        try:
            ready = sorted(p for p in folder.glob("*.geometric.bin") if p.name not in self.seen)
        except OSError:
            return 0
        if not ready:
            return 0
        if self.model is None:
            try:
                cameras = read_cameras(dense / "sparse" / "cameras.bin")
                images = read_images(dense / "sparse" / "images.bin", with_points=False)
            except (OSError, ValueError):
                return 0
            self.model = {image["name"]: (cameras.get(image["camera_id"]), qvec_to_rotation(image["qvec"]),
                                          np.asarray(image["tvec"], float)) for image in images.values()}
        # Checked depth pictures have holes, so each photo is sampled more densely than its share
        # and then thinned to that share. The whole never exceeds LIVE_POINTS.
        per_photo = 4 * self.budget
        added = 0
        now = time.time()
        for path in ready:
            try:
                if now - path.stat().st_mtime < settle_seconds:
                    continue                                        # the engine may still be writing it
                name = path.name[:-len(".geometric.bin")]
                camera, rotation, translation = self.model[name]
                depth = _depth_picture(path)
                if depth is None or camera is None or camera["model"] not in ("PINHOLE", "SIMPLE_PINHOLE"):
                    self.seen.add(path.name)
                    continue
                height, width = depth.shape
                stride = max(1, int(math.sqrt(height * width / per_photo)))
                v, u = np.mgrid[stride // 2:height:stride, stride // 2:width:stride]
                z = depth[v, u]
                good = np.isfinite(z) & (z > 0)
                if not good.any():
                    self.seen.add(path.name)
                    continue
                if int(good.sum()) > self.budget:
                    chosen = np.flatnonzero(good.ravel())
                    good = np.zeros(good.size, bool)
                    good[chosen[np.linspace(0, len(chosen) - 1, self.budget).astype(np.int64)]] = True
                    good = good.reshape(z.shape)
                params = camera["params"]
                fx, fy, cx, cy = (params[0], params[0], params[1], params[2]) if camera["model"] == "SIMPLE_PINHOLE" else params[:4]
                # The depth picture may be smaller than the camera record says; scale the lens with it.
                sx, sy = camera["width"] / width, camera["height"] / height
                rays = np.column_stack((((u[good] + 0.5) * sx - cx) / fx, ((v[good] + 0.5) * sy - cy) / fy, np.ones(int(good.sum()))))
                world = (rays * z[good][:, None] - translation) @ rotation
                colour = np.full((len(world), 3), 150, np.uint8)
                try:
                    with Image.open(dense / "images" / name) as picture:
                        picture.draft("RGB", (width // 2, height // 2))
                        small = np.asarray(picture.convert("RGB"))
                    colour = small[np.minimum((v[good] * small.shape[0]) // height, small.shape[0] - 1),
                                   np.minimum((u[good] * small.shape[1]) // width, small.shape[1] - 1)]
                except (OSError, ValueError):
                    pass
                self.xyz.append((world - self.middle).astype("<f4"))
                self.rgb.append(np.ascontiguousarray(colour, np.uint8))
                self.seen.add(path.name)
                added += 1
            except (OSError, ValueError, KeyError):
                continue
        return added

    def write(self, target: Path) -> dict | None:
        if len(self.xyz) <= self.first:
            return None
        return write_points(target, np.concatenate(self.xyz), np.concatenate(self.rgb))


# The model's frame is metres east, north and up. The viewer's is right-handed with Y up.
_TO_VIEW = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def write_points(target: Path, xyz: np.ndarray, rgb: np.ndarray) -> dict | None:
    """Points for the member's viewer: a tag and a count, then float32 xyz and uint8 rgb per point."""
    if not len(xyz):
        return None
    payload = struct.pack("<4sI", b"DSPT", len(xyz)) + (np.asarray(xyz, float) @ _TO_VIEW.T).astype("<f4").tobytes() \
        + np.ascontiguousarray(rgb, np.uint8).tobytes()
    _replace(target, payload)
    return {"count": int(len(xyz)), "bytes": len(payload)}


def _depth_picture(path: Path) -> np.ndarray | None:
    """One of the engine's depth pictures: a short text header, then 32-bit depths row by row."""
    with path.open("rb") as stream:
        head = stream.read(64)
        parts = head.split(b"&", 3)
        if len(parts) < 4:
            return None
        try:
            width, height, channels = (int(part) for part in parts[:3])
        except ValueError:
            return None
        start = len(head) - len(parts[3])
        if channels != 1 or not 0 < width <= 20000 or not 0 < height <= 20000 or path.stat().st_size != start + width * height * 4:
            return None
        stream.seek(start)
        return np.fromfile(stream, "<f4", width * height).reshape(height, width)


def _lens(camera: dict):
    """(fx, fy, cx, cy, extra) for the lens models the mapping engine writes, or None for others."""
    model, params = camera["model"], camera["params"]
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        return params[0], params[0], params[1], params[2], list(params[3:])
    if model in ("PINHOLE", "OPENCV"):
        return params[0], params[1], params[2], params[3], list(params[4:])
    return None


def _bend(camera: dict, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the lens model's distortion to ideal image-plane positions."""
    model, extra = camera["model"], _lens(camera)[4]
    r2 = x * x + y * y
    if model == "SIMPLE_RADIAL":
        radial = 1 + extra[0] * r2
        return x * radial, y * radial
    if model == "RADIAL":
        radial = 1 + extra[0] * r2 + extra[1] * r2 * r2
        return x * radial, y * radial
    if model == "OPENCV":
        k1, k2, p1, p2 = extra[:4]
        radial = 1 + k1 * r2 + k2 * r2 * r2
        return (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)
    return x, y


def _in_frame(camera: dict, rotation: np.ndarray, translation: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each point, in the model's frame, falls inside this photo's frame."""
    lens = _lens(camera)
    if lens is None:
        return np.zeros(len(points), bool)
    fx, fy, cx, cy, _ = lens
    width, height = camera["width"], camera["height"]
    local = points @ rotation.T + translation
    ahead = local[:, 2] > 1e-6
    depth = np.where(ahead, local[:, 2], 1.0)
    x, y = local[:, 0] / depth, local[:, 1] / depth
    # Far outside the frame a distortion polynomial can fold back in; only nearby directions are bent.
    near = ahead & (np.abs(x) < 1.3 * max(cx, width - cx) / fx) & (np.abs(y) < 1.3 * max(cy, height - cy) / fy)
    bx, by = _bend(camera, np.where(near, x, 0.0), np.where(near, y, 0.0))
    u, v = fx * bx + cx, fy * by + cy
    return near & (u >= 0) & (u < width) & (v >= 0) & (v < height)


def _outline(camera: dict, rotation: np.ndarray, centre: np.ndarray, height: float) -> np.ndarray | None:
    """Where the edge of a photo's frame meets the level ``height``: east and north, in order around the frame.

    ``None`` when any part of the frame's edge does not look down at that level.
    """
    lens = _lens(camera)
    if lens is None:
        return None
    fx, fy, cx, cy, _ = lens
    width, height_px = camera["width"], camera["height"]
    corners = np.array([[0.0, 0.0], [width, 0.0], [width, height_px], [0.0, height_px]])
    edge = np.vstack([a + (b - a) * np.linspace(0, 1, OUTLINE_STEPS, endpoint=False)[:, None]
                      for a, b in zip(corners, np.roll(corners, -1, axis=0))])
    tx, ty = (edge[:, 0] - cx) / fx, (edge[:, 1] - cy) / fy
    x, y = tx.copy(), ty.copy()
    for _ in range(12):                                             # undo the distortion by fixed-point steps
        bx, by = _bend(camera, x, y)
        x, y = x + (tx - bx), y + (ty - by)
    rays = np.column_stack((x, y, np.ones(len(x)))) @ rotation       # camera-to-world is the transpose
    reach = (height - centre[2]) / np.where(np.abs(rays[:, 2]) > 1e-9, rays[:, 2], 1e-9)
    if not np.all(reach > 0) or not np.all(np.isfinite(reach)):
        return None
    return (centre + rays * reach[:, None])[:, :2]


def _local_heights(points_file: Path, east: np.ndarray, north: np.ndarray, bounds: tuple[float, float, float]):
    """Lowest, middle and highest surface height near every count cell, from the matched points.

    Returns an array shaped (3, rows, columns), or ``None`` when the run has too few
    trustworthy points. Bins of HEIGHT_BIN_M hold the lowest and highest point; each bin then
    takes in its neighbours within HEIGHT_REACH_M, and bins without points take the nearest
    bins that have them. Heights stay inside the engine's own vertical bounds.
    """
    from dronestrata.scene.colmap_io import read_points

    try:
        points = read_points(points_file)
    except (OSError, ValueError):
        return None
    low, _, high = bounds
    xyz = points["xyz"]
    keep = (points["track_length"] >= HEIGHT_MIN_TRACK) & (points["error"] <= HEIGHT_MAX_ERROR) \
        & (xyz[:, 2] >= low) & (xyz[:, 2] <= high)
    xyz = xyz[keep]
    if len(xyz) < 200:
        return None
    cell = abs(float(east[1] - east[0])) if len(east) > 1 else HEIGHT_BIN_M
    x0, y1 = east[0] - cell / 2, north[0] + cell / 2
    columns = max(1, math.ceil(len(east) * cell / HEIGHT_BIN_M))
    rows = max(1, math.ceil(len(north) * cell / HEIGHT_BIN_M))
    c = np.floor((xyz[:, 0] - x0) / HEIGHT_BIN_M).astype(int)
    r = np.floor((y1 - xyz[:, 1]) / HEIGHT_BIN_M).astype(int)
    inside = (c >= 0) & (c < columns) & (r >= 0) & (r < rows)
    if inside.sum() < 200:
        return None
    r, c, z = r[inside], c[inside], xyz[inside, 2]
    lowest = np.full((rows, columns), np.inf)
    highest = np.full((rows, columns), -np.inf)
    np.minimum.at(lowest, (r, c), z)
    np.maximum.at(highest, (r, c), z)

    def spread(field, pick, empty, only_empty):
        padded = np.pad(field, 1, constant_values=empty)
        around = pick(np.stack([padded[dr:dr + rows, dc:dc + columns] for dr in range(3) for dc in range(3)]), axis=0)
        return np.where(field == empty, around, field) if only_empty else around

    for _ in range(max(1, round(HEIGHT_REACH_M / HEIGHT_BIN_M))):      # take in the neighbours within reach
        lowest, highest = spread(lowest, np.min, np.inf, False), spread(highest, np.max, -np.inf, False)
    for _ in range(rows + columns):                                    # then carry the nearest heights into empty bins
        if np.isfinite(lowest).all():
            break
        lowest, highest = spread(lowest, np.min, np.inf, True), spread(highest, np.max, -np.inf, True)
    lowest = np.clip(lowest - HEIGHT_MARGIN_M, low, high)
    highest = np.clip(highest + HEIGHT_MARGIN_M, low, high)
    rows_of = np.minimum((np.arange(len(north)) * cell / HEIGHT_BIN_M).astype(int), rows - 1)
    columns_of = np.minimum((np.arange(len(east)) * cell / HEIGHT_BIN_M).astype(int), columns - 1)
    lowest, highest = lowest[np.ix_(rows_of, columns_of)], highest[np.ix_(rows_of, columns_of)]
    return np.stack((lowest, (lowest + highest) / 2, highest))


def _regions(mask: np.ndarray) -> list[np.ndarray]:
    """Groups of touching cells (edges and corners), each as an array of (row, column)."""
    remaining = mask.copy()
    rows, columns = mask.shape
    groups = []
    for start in zip(*np.nonzero(mask)):
        if not remaining[start]:
            continue
        remaining[start] = False
        stack, members = [start], []
        while stack:
            r, c = stack.pop()
            members.append((r, c))
            for nr in range(max(r - 1, 0), min(r + 2, rows)):
                for nc in range(max(c - 1, 0), min(c + 2, columns)):
                    if remaining[nr, nc]:
                        remaining[nr, nc] = False
                        stack.append((nr, nc))
        groups.append(np.array(members))
    return groups


def _mask(path: Path, placed: bool = False):
    """An 8-bit single-band raster and its pixel size in metres, read without a geospatial library.

    With ``placed`` the result also carries the easting and northing of the raster's upper-left corner
    (``None`` when the file does not say where it is).
    """
    if not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            if image.mode not in ("L", "P", "1") or image.width * image.height > MAX_RASTER_PIXELS:
                return None
            tags = image.tag_v2 if hasattr(image, "tag_v2") else {}
            scale, tie = tags.get(33550), tags.get(33922)                              # ModelPixelScale, ModelTiepoint
            data = np.asarray(image.convert("L"))
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    pixel = None
    if scale and len(scale) >= 2 and 0 < scale[0] < 1000 and abs(scale[0] - scale[1]) < 1e-6 * scale[0]:
        pixel = float(scale[0])
    if not placed:
        return data, pixel
    corner = None
    if tie and len(tie) >= 6 and tie[0] == 0 and tie[1] == 0 and all(math.isfinite(float(v)) for v in tie[3:5]):
        corner = (float(tie[3]), float(tie[4]))
    return data, pixel, corner


def _reduce(classes: np.ndarray, covered: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Shrink a class raster by whole blocks. A block takes its commonest class; ties go to the weaker one."""
    rows, columns = (classes.shape[0] // factor) * factor, (classes.shape[1] // factor) * factor
    classes, covered = classes[:rows, :columns], covered[:rows, :columns]
    shape = (rows // factor, factor, columns // factor, factor)
    votes = np.stack([((classes == SUPPORT[name]) & covered).reshape(shape).sum(axis=(1, 3)) for name in _WEAKEST_FIRST])
    codes = np.array([SUPPORT[name] for name in _WEAKEST_FIRST], np.uint8)
    return codes[votes.argmax(axis=0)], covered.reshape(shape).any(axis=(1, 3))


def _replace(target: Path, payload: bytes) -> None:
    temporary = target.with_name(target.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(target)
