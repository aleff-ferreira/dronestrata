# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parser for COLMAP fused point visibility (fused.ply + fused.ply.vis)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np


_PLY_PROPERTY_BYTES = {
    "char": 1, "int8": 1, "uchar": 1, "uint8": 1,
    "short": 2, "int16": 2, "ushort": 2, "uint16": 2,
    "int": 4, "int32": 4, "uint": 4, "uint32": 4,
    "float": 4, "float32": 4, "double": 8, "float64": 8,
}


def read_fused_points(ply_path: Path) -> dict[str, np.ndarray]:
    """Read xyz (+normals when present) from a binary little-endian fused PLY."""

    with ply_path.open("rb") as handle:
        header_lines: list[str] = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("Unterminated PLY header")
            text = line.decode("ascii", errors="replace").strip()
            header_lines.append(text)
            if text == "end_header":
                break
        offset = handle.tell()
    if "format binary_little_endian 1.0" not in header_lines:
        raise ValueError("Only binary little-endian PLY is supported")
    vertex_count = None
    properties: list[tuple[str, str]] = []
    in_vertex = False
    for text in header_lines:
        fields = text.split()
        if fields[:2] == ["element", "vertex"]:
            vertex_count = int(fields[2])
            in_vertex = True
        elif fields[0] == "element":
            in_vertex = False
        elif in_vertex and fields[0] == "property":
            properties.append((fields[1], fields[2]))
    if vertex_count is None or not properties:
        raise ValueError("PLY has no vertex element")
    names = [name for _, name in properties]
    dtype = np.dtype([(name, "<" + {"float": "f4", "float32": "f4", "double": "f8",
                                    "uchar": "u1", "uint8": "u1"}.get(kind, "f4"))
                      for kind, name in properties])
    stride = sum(_PLY_PROPERTY_BYTES[kind] for kind, _ in properties)
    if dtype.itemsize != stride:
        raise ValueError("Unsupported PLY property mix")
    records = np.memmap(ply_path, dtype=dtype, mode="r", offset=offset, shape=(vertex_count,))
    result: dict[str, np.ndarray] = {
        "xyz": np.column_stack([records["x"], records["y"], records["z"]]).astype(np.float64),
    }
    if all(name in names for name in ("nx", "ny", "nz")):
        result["normals"] = np.column_stack(
            [records["nx"], records["ny"], records["nz"]]
        ).astype(np.float64)
    return result


def read_fused_visibility(vis_path: Path, *, expected_points: int | None = None) -> dict[str, Any]:
    """Parse fused.ply.vis: per-point visible source-image indices.

    Layout: uint64 point count, then per point a uint32 view count followed by
    that many uint32 image indices. Returns flat arrays suitable for grouped
    numpy operations: ``counts`` [N], ``point_index`` [M], ``image_index`` [M].
    """

    raw = np.fromfile(vis_path, dtype=np.uint8)
    if raw.size < 8:
        raise ValueError("Truncated .vis payload")
    (point_count,) = struct.unpack("<Q", raw[:8].tobytes())
    if expected_points is not None and point_count != expected_points:
        raise ValueError(
            f".vis point count {point_count} does not match the fused PLY ({expected_points})"
        )
    values = raw[8:].view("<u4")
    counts = np.empty(point_count, dtype=np.int64)
    offsets = np.empty(point_count, dtype=np.int64)
    cursor = 0
    for index in range(point_count):
        if cursor >= values.size:
            raise ValueError("Truncated .vis records")
        count = int(values[cursor])
        counts[index] = count
        offsets[index] = cursor + 1
        cursor += 1 + count
    if cursor != values.size:
        raise ValueError("Trailing bytes after the final .vis record")
    image_index = np.concatenate([
        values[start : start + count]
        for start, count in zip(offsets, counts)
    ]) if point_count else np.empty(0, dtype="<u4")
    point_index = np.repeat(np.arange(point_count, dtype=np.int64), counts)
    return {
        "point_count": int(point_count),
        "counts": counts,
        "point_index": point_index,
        "image_index": image_index.astype(np.int64),
    }
