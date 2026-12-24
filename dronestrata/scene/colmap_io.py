# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read COLMAP binary models and match databases without the native bindings.

Conventions, stated once and tested in ``tests/test_scene_geometry.py``:

* ``qvec`` is (w, x, y, z) and with ``tvec`` maps world to camera,
  ``x_cam = R @ x_world + t``. The camera centre is ``-R.T @ t``.
* Camera axes are x right, y down, z forward on the encoded raster.
* Pixel centres sit at half integers: the top-left pixel covers [0, 1) and its
  centre is (0.5, 0.5).

Kept free of Python 3.11+ syntax because the splat trainer imports it.
"""
import sqlite3
import struct
from pathlib import Path

import numpy as np

# model_id -> (name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}
MAX_IMAGES = 100_000
MAX_POINTS = 50_000_000
PAIR_BASE = 2147483647


class ModelError(ValueError):
    """The file is not a COLMAP model this reader understands."""


def qvec_to_rotation(q):
    """World-to-camera rotation matrix for a (w, x, y, z) quaternion."""
    w, x, y, z = (float(v) for v in q)
    n = w*w + x*x + y*y + z*z
    if not np.isfinite(n) or n < 1e-12:
        raise ModelError("degenerate quaternion")
    s = 2.0 / n
    return np.array([
        [1 - s*(y*y + z*z), s*(x*y - z*w), s*(x*z + y*w)],
        [s*(x*y + z*w), 1 - s*(x*x + z*z), s*(y*z - x*w)],
        [s*(x*z - y*w), s*(y*z + x*w), 1 - s*(x*x + y*y)],
    ])


def rotation_to_qvec(rotation):
    """Inverse of :func:`qvec_to_rotation`, returned with a non-negative w."""
    m = np.asarray(rotation, float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        q = [0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q, float)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def read_cameras(path):
    """Return ``{camera_id: {"model", "width", "height", "params"}}``."""
    data = Path(path).read_bytes()
    count, = struct.unpack_from("<Q", data, 0)
    if count > MAX_IMAGES:
        raise ModelError("implausible camera count")
    cameras, offset = {}, 8
    for _ in range(count):
        camera_id, model_id, width, height = struct.unpack_from("<IiQQ", data, offset)
        offset += 24
        if model_id not in CAMERA_MODELS:
            raise ModelError("unknown camera model %d" % model_id)
        name, size = CAMERA_MODELS[model_id]
        params = struct.unpack_from("<%dd" % size, data, offset)
        offset += 8 * size
        cameras[camera_id] = {"model": name, "width": int(width), "height": int(height),
                              "params": [float(p) for p in params]}
    if offset != len(data):
        raise ModelError("trailing bytes in cameras.bin")
    return cameras


def read_images(path, with_points=True):
    """Return ``{image_id: {"name", "camera_id", "qvec", "tvec", "xys", "point_ids"}}``.

    ``xys`` is (N, 2) float64 and ``point_ids`` is (N,) int64 with -1 for an
    observation that never joined a 3D track.
    """
    data = Path(path).read_bytes()
    count, = struct.unpack_from("<Q", data, 0)
    if count > MAX_IMAGES:
        raise ModelError("implausible image count")
    record = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<u8")])
    images, offset = {}, 8
    for _ in range(count):
        image_id, = struct.unpack_from("<I", data, offset)
        qvec = struct.unpack_from("<4d", data, offset + 4)
        tvec = struct.unpack_from("<3d", data, offset + 36)
        camera_id, = struct.unpack_from("<I", data, offset + 60)
        offset += 64
        end = data.index(b"\0", offset)
        name = data[offset:end].decode("utf-8")
        offset = end + 1
        observations, = struct.unpack_from("<Q", data, offset)
        offset += 8
        if observations > 10_000_000 or offset + 24 * observations > len(data):
            raise ModelError("implausible observation count")
        entry = {"name": name, "camera_id": int(camera_id),
                 "qvec": np.array(qvec, float), "tvec": np.array(tvec, float)}
        if with_points:
            block = np.frombuffer(data, dtype=record, count=observations, offset=offset)
            entry["xys"] = np.column_stack((block["x"], block["y"]))
            ids = block["id"].astype(np.int64)
            ids[block["id"] == np.uint64(0xFFFFFFFFFFFFFFFF)] = -1
            entry["point_ids"] = ids
        offset += 24 * observations
        images[image_id] = entry
    if offset != len(data):
        raise ModelError("trailing bytes in images.bin")
    return images


def read_points(path):
    """Return ``{"ids", "xyz", "rgb", "error", "track_length"}`` as arrays."""
    data = Path(path).read_bytes()
    count, = struct.unpack_from("<Q", data, 0)
    if count > MAX_POINTS:
        raise ModelError("implausible point count")
    ids = np.empty(count, np.int64)
    xyz = np.empty((count, 3), np.float64)
    rgb = np.empty((count, 3), np.uint8)
    error = np.empty(count, np.float64)
    length = np.empty(count, np.int64)
    head = struct.Struct("<Q3d3Bd Q".replace(" ", ""))
    offset = 8
    for i in range(count):
        pid, x, y, z, r, g, b, err, track = head.unpack_from(data, offset)
        offset += head.size + 8 * track
        ids[i], xyz[i], rgb[i], error[i], length[i] = pid, (x, y, z), (r, g, b), err, track
    if offset != len(data):
        raise ModelError("trailing bytes in points3D.bin")
    return {"ids": ids, "xyz": xyz, "rgb": rgb, "error": error, "track_length": length}


def registered_count(model_dir):
    """Number of registered images in a model directory, 0 when absent."""
    path = Path(model_dir) / "images.bin"
    if not path.is_file() or path.stat().st_size < 8:
        return 0
    with path.open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
    return int(count) if count <= MAX_IMAGES else 0


def camera_centre(image):
    return -qvec_to_rotation(image["qvec"]).T @ image["tvec"]


def camera_to_world(image):
    """3x4 camera-to-world matrix for an image entry."""
    rotation = qvec_to_rotation(image["qvec"])
    return np.column_stack((rotation.T, -rotation.T @ image["tvec"]))


def pinhole_intrinsics(camera):
    """(fx, fy, cx, cy) for the undistorted models used after undistortion."""
    params = camera["params"]
    if camera["model"] == "PINHOLE":
        return tuple(params[:4])
    if camera["model"] == "SIMPLE_PINHOLE":
        return params[0], params[0], params[1], params[2]
    raise ModelError("camera model %s still carries distortion" % camera["model"])


def focal_length(camera):
    """Mean focal length in pixels for any supported model."""
    params = camera["params"]
    if camera["model"] in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
        return 0.5 * (params[0] + params[1])
    return params[0]


def read_match_graph(database):
    """Verified two-view geometry from a COLMAP database.

    Returns ``(names, edges)`` where ``names`` maps database image id to file
    name and ``edges`` maps ``(id_a, id_b)`` with ``id_a < id_b`` to the number
    of geometrically verified inlier matches. Pairs that failed verification
    are absent.
    """
    connection = sqlite3.connect("file:%s?mode=ro" % Path(database).as_posix(), uri=True)
    try:
        names = {int(i): str(n) for i, n in connection.execute("SELECT image_id, name FROM images")}
        edges = {}
        for pair_id, rows in connection.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0"):
            first, second = divmod(int(pair_id), PAIR_BASE)
            if first in names and second in names:
                edges[(first, second)] = int(rows)
    finally:
        connection.close()
    return names, edges
