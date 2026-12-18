# SPDX-License-Identifier: AGPL-3.0-or-later
"""The private web pack for a splat scene: fixed records, most useful splat first.

A browser can draw any prefix of ``splats.bin``, so a scene appears coarse and
sharpens as bytes arrive, and a small device simply stops early. Shading files
carry view-dependent colour one band at a time and are optional.

``splats.bin``: 16-byte header (``DSSP``, version, count, record size), a
uint32 length and that many bytes of JSON giving ``scale_range`` and
``colour_range``, zero padding to a multiple of four, then ``count`` records of
seven little-endian 32-bit words::

    0-2  x, y, z                  float32, scene frame (Y up)
    3    log-scale                3 x 10 bits, linear between scale_range
    4    rotation                 2-bit index of the largest component, then
                                  the other three (w, x, y, z order) at 10 bits
    5    base colour              11, 11, 10 bits, linear between colour_range
    6    opacity u8, support u8   support = photos that saw the splat, capped
         reserved u16

``shading{1,2,3}.bin``: int8 coefficients, ``count`` x (3, 5 or 7) x RGB, scaled
by the band's entry in ``shading_range``.

No relative imports and no Python 3.11 syntax: the trainer loads this file directly.
"""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"DSSP"
VERSION = 1
RECORD = 28
HEADER = struct.Struct("<4sIII")
SH_C0 = 0.28209479177387814
BAND_SIZES = (3, 5, 7)
COLOUR_RANGE = (-1.0, 2.0)
ROOT_HALF = 0.7071067811865476


def _write(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def encode_rotation(quats):
    """(N, 4) w, x, y, z -> uint32 smallest-three."""
    q = np.asarray(quats, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-20)
    largest = np.argmax(np.abs(q), axis=1)
    rows = np.arange(len(q))
    q = q * np.where(q[rows, largest] < 0, -1.0, 1.0)[:, None]
    others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[largest]
    three = np.take_along_axis(q, others, axis=1)
    levels = np.clip(np.rint((three * ROOT_HALF + 0.5) * 1023.0), 0, 1023).astype(np.uint32)
    return (largest.astype(np.uint32) << 30) | (levels[:, 0] << 20) | (levels[:, 1] << 10) | levels[:, 2]


def decode_rotation(words):
    words = np.asarray(words, np.uint32)
    largest = (words >> 30).astype(np.int64)
    three = np.stack(((words >> 20) & 1023, (words >> 10) & 1023, words & 1023), axis=1).astype(np.float64)
    three = (three / 1023.0 - 0.5) / ROOT_HALF
    last = np.sqrt(np.clip(1.0 - (three ** 2).sum(axis=1), 0.0, 1.0))
    others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[largest]
    q = np.zeros((len(words), 4))
    np.put_along_axis(q, others, three, axis=1)
    q[np.arange(len(words)), largest] = last
    return q


def _pack3(values, low, high, bits):
    """Quantize three columns linearly into one uint32 with the given bit widths."""
    out = np.zeros(len(values), np.uint32)
    shift = sum(bits)
    for column, width in enumerate(bits):
        shift -= width
        top = float((1 << width) - 1)
        level = np.clip(np.rint((values[:, column] - low) / (high - low) * top), 0, top).astype(np.uint32)
        out |= level << shift
    return out


def _unpack3(words, low, high, bits):
    words = np.asarray(words, np.uint32)
    out = np.empty((len(words), 3))
    shift = sum(bits)
    for column, width in enumerate(bits):
        shift -= width
        top = (1 << width) - 1
        out[:, column] = ((words >> shift) & top) / float(top) * (high - low) + low
    return out


def _encode(means, log_scales, quats, opacities, sh0, support=None):
    """Header, quantization note and records for splats already in their final order."""
    count = len(means)
    log_scales = np.asarray(log_scales, np.float64).reshape(count, 3)
    high = float(np.percentile(log_scales, 99.99)) if count else 0.0
    low = max(float(np.percentile(log_scales, 0.01)) if count else -1.0, high - 16.0)
    if high - low < 1e-6:
        high = low + 1e-6
    words = np.zeros((count, 7), np.uint32)
    words[:, 0:3] = np.ascontiguousarray(means, np.float32).view(np.uint32).reshape(count, 3)
    words[:, 3] = _pack3(log_scales, low, high, (10, 10, 10))
    words[:, 4] = encode_rotation(quats)
    words[:, 5] = _pack3(0.5 + SH_C0 * np.asarray(sh0, np.float64).reshape(count, 3),
                         COLOUR_RANGE[0], COLOUR_RANGE[1], (11, 11, 10))
    alpha = np.clip(np.rint(np.asarray(opacities, np.float64) * 255.0), 0, 255).astype(np.uint32)
    seen = np.zeros(count, np.uint32) if support is None else np.clip(np.asarray(support), 0, 255).astype(np.uint32)
    words[:, 6] = alpha | (seen << 8)
    note = json.dumps({"scale_range": [low, high], "colour_range": list(COLOUR_RANGE)},
                      separators=(",", ":")).encode()
    payload = HEADER.pack(MAGIC, VERSION, count, RECORD) + struct.pack("<I", len(note)) + note
    payload += b"\0" * (-len(payload) % 4) + words.astype("<u4").tobytes()
    return payload, [low, high]


def _decode(data):
    magic, version, count, record = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or record != RECORD:
        raise ValueError("not a scene pack this reader understands")
    length, = struct.unpack_from("<I", data, HEADER.size)
    start = HEADER.size + 4 + length
    note = json.loads(data[HEADER.size + 4:start].decode())
    start += -start % 4
    if len(data) != start + count * RECORD:
        raise ValueError("scene pack is truncated")
    return count, note, np.frombuffer(data, "<u4", count * 7, start).reshape(count, 7)


def write_pack(folder, *, means, log_scales, quats, opacities, sh0, shN=None, support=None,
               order=None, max_degree=3):
    """Write ``splats.bin`` and shading files. Arrays follow gsplat's layout.

    ``opacities`` are probabilities in [0, 1], ``sh0`` is (N, 3) and ``shN`` is
    (N, K, 3) with K = 3, 8 or 15. ``order`` lists splat indices, most useful first.
    Returns the manifest section describing the files.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    count = len(means)
    order = np.arange(count) if order is None else np.asarray(order)
    payload, scale_range = _encode(np.asarray(means)[order], np.asarray(log_scales)[order],
                                   np.asarray(quats)[order], np.asarray(opacities)[order],
                                   np.asarray(sh0).reshape(count, 3)[order],
                                   None if support is None else np.asarray(support)[order])
    files = {"splats.bin": _write(folder / "splats.bin", payload)}
    ranges = []
    available = 0 if shN is None else {0: 0, 3: 1, 8: 2, 15: 3}[shN.shape[1]]
    start = 0
    for band in range(min(available, max_degree)):
        size = BAND_SIZES[band]
        block = np.asarray(shN[:, start:start + size, :], np.float64)[order]
        start += size
        limit = max(float(np.percentile(np.abs(block), 99.5)) if block.size else 1.0, 1e-6)
        ranges.append(limit)
        levels = np.clip(np.rint(block / limit * 127.0), -127, 127).astype(np.int8)
        name = "shading%d.bin" % (band + 1)
        files[name] = _write(folder / name, levels.tobytes())
    return {"schema": "dronestrata.scene-pack/v1", "count": int(count), "record_bytes": RECORD,
            "scale_range": scale_range, "colour_range": list(COLOUR_RANGE),
            "shading_range": ranges, "shading_degree": len(ranges), "files": files}


def read_pack(folder, manifest=None, degree=None):
    """Decode a pack back to gsplat-shaped arrays, exactly as a viewer would see it."""
    folder = Path(folder)
    count, note, words = _decode((folder / "splats.bin").read_bytes())
    if manifest is not None and count != manifest["count"]:
        raise ValueError("scene pack does not match its manifest")
    low, high = note["scale_range"]
    colour = _unpack3(words[:, 5], note["colour_range"][0], note["colour_range"][1], (11, 11, 10))
    out = {"means": words[:, 0:3].copy().view(np.float32).reshape(count, 3),
           "log_scales": _unpack3(words[:, 3], low, high, (10, 10, 10)).astype(np.float32),
           "quats": decode_rotation(words[:, 4]).astype(np.float32),
           "opacities": ((words[:, 6] & 255) / 255.0).astype(np.float32),
           "support": ((words[:, 6] >> 8) & 255).astype(np.uint8),
           "sh0": ((colour - 0.5) / SH_C0).astype(np.float32)}
    available = manifest["shading_degree"] if manifest is not None else 0
    use = available if degree is None else min(degree, available)
    blocks = []
    for band in range(use):
        raw = np.frombuffer((folder / ("shading%d.bin" % (band + 1))).read_bytes(), np.int8)
        if raw.size != count * BAND_SIZES[band] * 3:
            raise ValueError("shading file has the wrong size")
        blocks.append(raw.reshape(count, BAND_SIZES[band], 3).astype(np.float32) / 127.0 * manifest["shading_range"][band])
    out["shN"] = np.concatenate(blocks, axis=1) if blocks else np.zeros((count, 0, 3), np.float32)
    return out


def write_live(path, *, means, log_scales, quats, opacities, sh0):
    """A small pack for the in-progress view: the same single-file layout as ``splats.bin``."""
    payload, _ = _encode(means, log_scales, quats, opacities, sh0)
    return _write(path, payload)
