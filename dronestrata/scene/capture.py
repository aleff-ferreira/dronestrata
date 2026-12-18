# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turn a member's original JPEGs into one normalized, documented capture.

Every later stage reads the working rasters written here, never the originals.
A working raster is the encoded image with no display rotation applied, scaled
by one recorded factor and saved without metadata, so the solver and the
trainer cannot disagree about orientation. The EXIF orientation is kept as a
number and used only as a hint for which way is up.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

WORK_LONG_EDGE = 3200
THUMB_LONG_EDGE = 320
MAX_PIXELS = 60_000_000
# Display "up" expressed in encoded-raster camera axes (x right, y down) per EXIF orientation.
ORIENTATION_UP = {1: (0.0, -1.0), 2: (0.0, -1.0), 3: (0.0, 1.0), 4: (0.0, 1.0),
                  5: (-1.0, 0.0), 6: (-1.0, 0.0), 7: (1.0, 0.0), 8: (1.0, 0.0)}


@dataclass
class Photo:
    slot: int
    name: str
    sha256: str
    bytes: int
    width: int
    height: int
    orientation: int = 1
    make: str = ""
    model: str = ""
    focal_mm: float | None = None
    focal_35mm: float | None = None
    zoom: float | None = None
    taken: str | None = None
    located: bool = False
    work: str = ""
    work_width: int = 0
    work_height: int = 0
    scale: float = 1.0
    sharpness: float = 0.0
    brightness: float = 0.0
    clipped_high: float = 0.0
    clipped_low: float = 0.0
    group: int = 0
    order: int = 0
    flags: list[str] = field(default_factory=list)


@dataclass
class Capture:
    photos: list[Photo]
    groups: list[dict]
    order_source: str
    work_long_edge: int

    def ordered(self) -> list[Photo]:
        return sorted(self.photos, key=lambda p: p.order)

    def by_work(self) -> dict[str, Photo]:
        return {p.work: p for p in self.photos}

    def to_json(self) -> dict:
        return {"schema": "dronestrata.scene-capture/v1", "order_source": self.order_source,
                "work_long_edge": self.work_long_edge, "groups": self.groups,
                "photos": [asdict(p) for p in self.photos]}

    @classmethod
    def from_json(cls, document: dict) -> "Capture":
        return cls([Photo(**p) for p in document["photos"]], document["groups"],
                   document["order_source"], document["work_long_edge"])


class CaptureError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code = code


def _number(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return out if np.isfinite(out) and out > 0 else None


def _natural(name: str) -> list:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", name)]


def _metadata(image: Image.Image) -> dict:
    out = {"orientation": 1, "make": "", "model": "", "focal_mm": None, "focal_35mm": None,
           "zoom": None, "taken": None, "located": False}
    try:
        exif = image.getexif()
    except Exception:
        return out
    if not exif:
        return out
    orientation = exif.get(274, 1)
    out["orientation"] = orientation if orientation in ORIENTATION_UP else 1
    out["make"] = str(exif.get(271) or "").strip("\0 ").strip()[:64]
    out["model"] = str(exif.get(272) or "").strip("\0 ").strip()[:64]
    try:
        detail = exif.get_ifd(0x8769)
    except Exception:
        detail = {}
    out["focal_mm"] = _number(detail.get(37386))
    out["focal_35mm"] = _number(detail.get(41989))
    zoom = _number(detail.get(41988))
    out["zoom"] = zoom if zoom and zoom > 1.05 else None
    stamp = detail.get(36867) or exif.get(306)
    if isinstance(stamp, str) and re.fullmatch(r"\d{4}:\d\d:\d\d \d\d:\d\d:\d\d", stamp.strip("\0 ")):
        fraction = str(detail.get(37521) or "").strip("\0 ")
        out["taken"] = stamp.strip("\0 ") + ("." + fraction if fraction.isdigit() else "")
    try:
        gps = exif.get_ifd(0x8825)
        out["located"] = bool(gps.get(2) and gps.get(4))
    except Exception:
        pass
    return out


def _measure(gray: np.ndarray) -> tuple[float, float, float, float]:
    """Sharpness (variance of a 4-neighbour Laplacian), mean level and clipped fractions."""
    g = gray.astype(np.float32) / 255.0
    lap = (-4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return (float(lap.var()), float(g.mean()),
            float((gray >= 251).mean()), float((gray <= 4).mean()))


def focal_prior_px(photo: Photo) -> float | None:
    """Focal length in working pixels from the 35 mm equivalent, when the camera wrote one.

    Phones and DJI drones report the equivalent on the frame diagonal (43.27 mm).
    This is a starting value for bundle adjustment, never a calibration.
    """
    if not photo.focal_35mm or photo.zoom:
        return None
    diagonal = float(np.hypot(photo.work_width, photo.work_height))
    focal = photo.focal_35mm / 43.2666 * diagonal
    return focal if 0.25 * diagonal < focal < 6.0 * diagonal else None


def intake(photos_dir: Path, manifest: list[dict], work_dir: Path, *,
           long_edge: int = WORK_LONG_EDGE,
           on_progress: Callable[[int, int], None] | None = None) -> Capture:
    """Verify, measure and normalize every photo. ``manifest`` rows carry slot, name and sha256.

    Raises :class:`CaptureError` with ``upload_changed`` or ``invalid_jpeg`` for the
    same conditions the map path rejects, so both intents share one admission rule.
    """
    photos_dir, work_dir = Path(photos_dir), Path(work_dir)
    (work_dir / "thumbs").mkdir(parents=True, exist_ok=True)
    rows = sorted(manifest, key=lambda r: r["slot"])

    # First pass reads headers only, so every photo knows its lens group before any pixel is decoded.
    photos: list[Photo] = []
    keys: dict[tuple, int] = {}
    groups: list[dict] = []
    for row in rows:
        source = photos_dir / row["name"]
        try:
            with Image.open(source) as image:
                # "MPO" is a camera JPEG that also carries a preview picture; the first picture is the photo.
                if image.format not in ("JPEG", "MPO") or image.width * image.height > MAX_PIXELS:
                    raise ValueError("JPEG size")
                meta = _metadata(image)
                width, height = image.size
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise CaptureError("invalid_jpeg", row["name"]) from exc
        scale = min(1.0, long_edge / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        photo = Photo(slot=int(row["slot"]), name=row["name"], sha256=str(row.get("sha256") or ""),
                      bytes=source.stat().st_size, width=width, height=height,
                      work_width=size[0], work_height=size[1], scale=size[0] / width, **meta)
        focal = round(photo.focal_35mm) if photo.focal_35mm else (round(photo.focal_mm, 1) if photo.focal_mm else None)
        key = (photo.make.casefold(), photo.model.casefold(), width, height, focal,
               round(photo.zoom, 1) if photo.zoom else None)
        if key not in keys:
            keys[key] = len(groups)
            groups.append({"id": len(groups), "camera": " ".join(x for x in (photo.make, photo.model) if x) or "unknown",
                           "width": width, "height": height, "focal_35mm": photo.focal_35mm,
                           "focal_mm": photo.focal_mm, "zoom": photo.zoom, "photos": 0})
        photo.group = keys[key]
        groups[photo.group]["photos"] += 1
        photo.work = f"g{photo.group}/{photo.slot:04d}.jpg"
        photos.append(photo)

    # Second pass verifies the bytes, decodes once and writes the working raster and thumbnail.
    tiny: dict[int, np.ndarray] = {}
    for index, photo in enumerate(photos):
        source = photos_dir / photo.name
        with source.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if photo.sha256 and checksum != photo.sha256:
            raise CaptureError("upload_changed", photo.name)
        photo.sha256 = checksum
        try:
            with Image.open(source) as image:
                image.load()
                rgb = image.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise CaptureError("invalid_jpeg", photo.name) from exc
        if rgb.size != (photo.width, photo.height):
            raise CaptureError("invalid_jpeg", photo.name)
        size = (photo.work_width, photo.work_height)
        working = rgb if size == rgb.size else rgb.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)
        folder = work_dir / "images" / f"g{photo.group}"
        folder.mkdir(parents=True, exist_ok=True)
        working.save(folder / f"{photo.slot:04d}.jpg", "JPEG", quality=95, subsampling=0)
        thumb = working.copy()
        thumb.thumbnail((THUMB_LONG_EDGE, THUMB_LONG_EDGE), Image.Resampling.BILINEAR, reducing_gap=2.0)
        thumb.save(work_dir / "thumbs" / f"{photo.slot:04d}.jpg", "JPEG", quality=78, optimize=True)
        probe = working.convert("L")
        probe.thumbnail((640, 640), Image.Resampling.BILINEAR, reducing_gap=2.0)
        photo.sharpness, photo.brightness, photo.clipped_high, photo.clipped_low = _measure(np.asarray(probe))
        tiny[photo.slot] = np.asarray(probe.resize((32, 32), Image.Resampling.BOX), np.float32) / 255.0
        del rgb, working, thumb, probe
        if on_progress:
            on_progress(index + 1, len(photos))

    stamps = [p.taken for p in photos]
    if all(stamps) and len(set(stamps)) >= max(2, int(0.8 * len(stamps))):
        order_source = "capture_time"
        ranked = sorted(photos, key=lambda p: (p.taken, _natural(p.name)))
    else:
        order_source = "file_name"
        ranked = sorted(photos, key=lambda p: (_natural(p.name), p.slot))
    for position, photo in enumerate(ranked):
        photo.order = position

    reference = float(np.median([p.sharpness for p in photos])) if photos else 0.0
    for previous, photo in zip([None] + ranked[:-1], ranked):
        if reference > 0 and photo.sharpness < 0.3 * reference:
            photo.flags.append("soft")
        if photo.brightness < 0.1:
            photo.flags.append("dark")
        if photo.clipped_high > 0.3:
            photo.flags.append("bright")
        if previous is not None and float(np.abs(tiny[photo.slot] - tiny[previous.slot]).mean()) < 0.008:
            photo.flags.append("repeat")
    if len(groups) > 1:
        largest = max(groups, key=lambda g: g["photos"])["id"]
        for photo in photos:
            if photo.group != largest:
                photo.flags.append("other_lens")
    capture = Capture(photos, groups, order_source, long_edge)
    (work_dir / "capture.json").write_text(json.dumps(capture.to_json(), indent=1) + "\n", encoding="utf-8")
    return capture


def pack_thumbnails(work_dir: Path, capture: Capture, target: Path) -> dict:
    """One private file with every thumbnail: 4-byte header length, JSON index, JPEG bytes.

    Thumbnails keep the encoded-raster orientation. The index carries each
    photo's EXIF orientation so a viewer can turn it upright in two dimensions.
    """
    index, blobs, offset = [], [], 0
    for photo in sorted(capture.photos, key=lambda p: p.slot):
        data = (Path(work_dir) / "thumbs" / f"{photo.slot:04d}.jpg").read_bytes()
        index.append({"slot": photo.slot, "offset": offset, "size": len(data), "orientation": photo.orientation})
        blobs.append(data)
        offset += len(data)
    header = json.dumps({"schema": "dronestrata.thumbs/v1", "items": index}, separators=(",", ":")).encode()
    payload = struct.pack(">I", len(header)) + header + b"".join(blobs)
    temporary = target.with_name(target.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(target)
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "count": len(index)}
