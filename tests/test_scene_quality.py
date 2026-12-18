# SPDX-License-Identifier: AGPL-3.0-or-later
"""The independent depth comparison of a scene fit: which solver points are set aside, how
agreement is counted, and where the numbers are reported. No solver, no GPU."""
import hashlib
import importlib.util
import json
import struct
import sys
import textwrap
from pathlib import Path
from unittest import mock

import numpy as np

from dronestrata.member_portal import scene_job
from dronestrata.scene import bundle, colmap_io, pipeline
from dronestrata.scene import capture as scene_capture
from dronestrata.scene.posegraph import Solve, judge

GEOMETRY = {"protocol": "note", "points": {"withheld": 60, "solver": 600},
            "held": {"observations": 40, "points": 30, "covered": 1.0, "median_error": 0.012, "within_5pct": 0.9,
                     "nearer_10pct": 0.05, "farther_10pct": 0.0},
            "train": {"observations": 300, "points": 60, "covered": 1.0, "median_error": 0.01, "within_5pct": 0.93,
                      "nearer_10pct": 0.03, "farther_10pct": 0.01},
            "delivered": {"observations": 340, "points": 60, "covered": 0.99, "median_error": 0.01,
                          "within_5pct": 0.94, "nearer_10pct": 0.02, "farther_10pct": 0.01}}


def test_points_set_aside_are_a_repeatable_tenth_and_small_solves_keep_everything():
    mask = bundle.check_points(2233)
    assert mask.dtype == bool and mask.shape == (2233,) and mask.sum() == 223
    assert np.array_equal(mask, bundle.check_points(2233))
    assert not np.array_equal(mask, bundle.check_points(2233, seed=1))
    assert not bundle.check_points(bundle.MIN_FOR_CHECK - 1).any()
    assert not bundle.check_points(5000, share=0.0).any()
    assert bundle.check_points(1000, share=0.9).sum() == 500          # never more than half


def look_at(centre, target, up=(0.0, 0.0, 1.0)):
    forward = np.asarray(target, float) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(forward, right), forward))
    return rotation, -rotation @ centre


def write_undistorted_model(folder, cameras=12, count=600, focal=500.0, size=(640, 480)):
    """A ring of pinhole cameras around a cloud of points, each point observed exactly where it projects."""
    rng = np.random.default_rng(5)
    points = rng.uniform(-0.6, 0.6, size=(count, 3))
    folder.mkdir(parents=True)
    (folder / "cameras.bin").write_bytes(struct.pack("<Q", 1) + struct.pack("<IiQQ", 1, 1, *size)
                                         + struct.pack("<4d", focal, focal, size[0] / 2, size[1] / 2))
    images = struct.pack("<Q", cameras)
    tracks = [[] for _ in range(count)]
    for index in range(cameras):
        angle = 2 * np.pi * index / cameras
        centre = np.array([3.0 * np.cos(angle), 3.0 * np.sin(angle), 0.3 * np.sin(2 * angle)])
        rotation, translation = look_at(centre, np.zeros(3))
        in_camera = points @ rotation.T + translation
        pixels = focal * in_camera[:, :2] / in_camera[:, 2:3] + (size[0] / 2, size[1] / 2)
        seen = np.flatnonzero((index + np.arange(count)) % 3 != 0)       # every point misses a third of the cameras
        images += struct.pack("<I4d3dI", index + 1, *colmap_io.rotation_to_qvec(rotation), *translation, 1)
        images += f"g0/{index:04d}.jpg".encode() + b"\0" + struct.pack("<Q", len(seen))
        for place, row in enumerate(seen):
            images += struct.pack("<ddQ", *pixels[row], row + 1)
            tracks[row].append((index + 1, place))
    (folder / "images.bin").write_bytes(images)
    cloud = struct.pack("<Q", count)
    for row, track in enumerate(tracks):
        cloud += struct.pack("<Q3d3BdQ", row + 1, *points[row], 10, 20, 30, 0.5, len(track))
        cloud += b"".join(struct.pack("<II", image, place) for image, place in track)
    (folder / "points3D.bin").write_bytes(cloud)


def test_bundle_names_the_point_behind_every_anchor_and_sets_whole_tracks_aside(tmp_path, monkeypatch):
    work = tmp_path / "work"
    (work / "sparse" / "0").mkdir(parents=True)
    monkeypatch.setattr(bundle, "_run", lambda arguments, log, **_: write_undistorted_model(work / "undistorted" / "sparse"))
    photos = [scene_capture.Photo(slot=i, name=f"{i}.jpg", sha256="", bytes=1, width=640, height=480,
                                  work=f"g0/{i:04d}.jpg", order=i) for i in range(12)]
    similarity = {"rotation": [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], "centre": [0.1, -0.2, 0.3],
                  "scale": 0.5}
    result = Solve(scene_capture.Capture(photos, [], "file_name", 3200), work, work / "sparse" / "0",
                   [list(range(12))], [], [], similarity, {}, {})
    manifest = bundle.export_bundle(result, long_edge=1600)
    arrays = np.load(work / "bundle" / "points.npz")
    check, rows, offsets = arrays["check"], arrays["anchor_point"], arrays["anchor_offsets"]
    assert manifest["check_points"] == check.sum() == 60 and manifest["check_share"] == bundle.CHECK_SHARE
    assert len(rows) == len(arrays["anchors"]) == offsets[-1] and np.array_equal(check, bundle.check_points(600))
    for index, frame in enumerate(manifest["frames"]):
        block = arrays["anchors"][offsets[index]:offsets[index + 1]]
        named = arrays["xyz"][rows[offsets[index]:offsets[index + 1]]].astype(float)
        to_world = np.asarray(frame["c2w"]).reshape(3, 4)
        in_camera = (named - to_world[:, 3]) @ to_world[:, :3]
        assert np.allclose(in_camera[:, 2], block[:, 2], rtol=1e-5)            # the anchor's depth is that point's
        assert np.allclose(frame["fx"] * in_camera[:, 0] / in_camera[:, 2] + frame["cx"], block[:, 0], atol=1e-2)
        assert np.allclose(frame["fy"] * in_camera[:, 1] / in_camera[:, 2] + frame["cy"], block[:, 1], atol=1e-2)
    # Setting a point aside removes every one of its observations: what is left never names it.
    fitted = rows[~check[rows]]
    assert not check[fitted].any() and check[rows].sum() == 60 * 8
    assert set(np.unique(rows[check[rows]])) == set(np.flatnonzero(check))


def load_trainer(monkeypatch):
    """The trainer file as a module. Its GPU libraries are stood in for when this interpreter lacks them:
    only the plain NumPy helpers are exercised here."""
    absent = {root for root in ("torch", "gsplat") if importlib.util.find_spec(root) is None}
    for name in ("torch", "torch.nn", "torch.nn.functional", "gsplat"):
        if name.split(".")[0] in absent:
            monkeypatch.setitem(sys.modules, name, mock.MagicMock())
    monkeypatch.setattr(sys, "path", list(sys.path))
    had_pack = "pack" in sys.modules
    spec = importlib.util.spec_from_file_location("scene_trainer_under_test",
                                                  Path(pipeline.__file__).with_name("trainer.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not had_pack:
        sys.modules.pop("pack", None)
    return module


def test_depth_agreement_counts_nearer_farther_and_uncovered(monkeypatch):
    trainer = load_trainer(monkeypatch)
    measured = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 4.0])
    rendered = np.array([1.0, 1.04, 0.85, 1.2, 1.0, 4.1])
    alpha = np.array([1.0, 0.9, 0.8, 1.0, 0.2, 0.5])
    found = trainer.depth_agreement(rendered, alpha, measured, points=[7, 7, 8, 9, 9, 3])
    # The fifth pixel is mostly empty: it is counted, never within tolerance, neither nearer nor farther.
    assert found == {"observations": 6, "covered": 0.8333, "median_error": 0.04, "within_5pct": 0.5,
                     "nearer_10pct": 0.1667, "farther_10pct": 0.1667, "points": 4}
    nearer = trainer.depth_agreement([0.5, 0.5], [1.0, 1.0], [1.0, 1.0])
    assert nearer["nearer_10pct"] == 1.0 and nearer["farther_10pct"] == 0.0 and "points" not in nearer
    empty = trainer.depth_agreement([0.0, 3.0], [0.0, 0.1], [1.0, 3.0])
    assert empty["covered"] == 0.0 and empty["median_error"] is None and empty["within_5pct"] == 0.0
    assert trainer.depth_agreement([], [], []) is None
    assert trainer.DEPTH_TOLERANCE == 0.05 and trainer.DEPTH_CLEARLY == 0.10
    assert trainer.DEFAULTS["geometry_check"] is True and "error = rendered / measured - 1" in trainer.GEOMETRY_PROTOCOL


def test_job_summary_takes_a_compact_form_of_the_depth_comparison():
    compact = scene_job.geometry_summary(GEOMETRY)
    assert list(compact) == ["held", "train", "delivered"]
    assert compact["held"] == {"observations": 40, "median_error": 0.012, "within_5pct": 0.9, "nearer_10pct": 0.05}
    assert scene_job.geometry_summary(None) is None and scene_job.geometry_summary({"protocol": "note"}) is None
    assert list(scene_job.geometry_summary({**GEOMETRY, "delivered": None})) == ["held", "train"]


def test_scene_manifest_carries_the_depth_comparison(tmp_path, monkeypatch):
    """``build_scene`` with a stand-in trainer process: what the trainer records reaches ``scene.json``."""
    work = tmp_path / "work"
    work.mkdir()
    script = tmp_path / "stand_in_trainer.py"
    script.write_text(textwrap.dedent("""
        import hashlib, json, sys
        from pathlib import Path
        out, payload = Path(sys.argv[2]), b"pack"
        (out / "evidence").mkdir()
        (out / "splats.bin").write_bytes(payload)
        (out / "pack.json").write_text(json.dumps({
            "count": 1, "shading_degree": 0, "shading_range": [], "scale_range": [0, 1], "colour_range": [-1, 2],
            "web_pack_agreement_db": {"mean": 50.0, "worst": 50.0},
            "files": {"splats.bin": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}}))
        (out / "quality.json").write_text(json.dumps({"held": None, "gaussians": 1, "geometry": json.loads(sys.argv[4])}))
        print(json.dumps({"event": "done"}))
        """))
    monkeypatch.setattr(pipeline, "trainer_command", lambda: ([sys.executable, str(script)], {}))
    monkeypatch.setattr(pipeline, "export_bundle",
                        lambda result, long_edge, progress: {"frames": [{"role": "train"}] * 7 + [{"role": "held"}],
                                                             "held": [4]})
    real = pipeline.subprocess.Popen
    monkeypatch.setattr(pipeline.subprocess, "Popen",
                        lambda command, **options: real([*command, json.dumps(GEOMETRY)], **options))
    photos = [scene_capture.Photo(slot=i, name=f"{i}.jpg", sha256="", bytes=1, width=4, height=3, order=i)
              for i in range(8)]
    solved = Solve(scene_capture.Capture(photos, [{"id": 0}], "file_name", 3200), work, None, [list(range(8))], [], [],
                   None, {}, judge(8, [list(range(8))], [], 1.0))
    manifest = pipeline.build_scene(solved, work, quality="draft")
    assert manifest["quality"]["geometry"] == GEOMETRY and manifest["photos"]["held"] == 1
    stored = json.loads((work / "scene" / "scene.json").read_text())
    assert stored["quality"]["geometry"]["held"]["nearer_10pct"] == 0.05
    assert stored["files"]["splats.bin"]["sha256"] == hashlib.sha256(b"pack").hexdigest()


def test_the_download_is_written_with_the_values_as_fitted(tmp_path, monkeypatch):
    """Readers of Gaussian-splat PLY files apply `exp` to the sizes and a sigmoid to the opacity themselves."""
    trainer = load_trainer(monkeypatch)
    given = {}

    def writer(means, scales, quats, opacities, sh0, shN, format, save_to):
        given.update(means=means, scales=scales, quats=quats, opacities=opacities, sh0=sh0, shN=shN, format=format)
        Path(save_to).write_bytes(b"ply")

    monkeypatch.setattr(trainer, "export_splats", writer)
    final = {name: object() for name in ("means", "scales", "quats", "opacities", "sh0", "shN")}
    trainer.write_master(final, tmp_path / "scene.ply")
    assert given.pop("format") == "ply"
    assert all(given[name] is final[name] for name in final)             # nothing activated on the way
    assert [path.name for path in tmp_path.iterdir()] == ["scene.ply"]   # no part file left behind


def test_the_download_reads_back_as_log_sizes_and_opacity_logits(tmp_path):
    """With the fitting interpreter itself, when it is installed: the file a member downloads, read as any
    3D Gaussian splat reader does. On the processor, a few splats."""
    import os
    import subprocess

    import pytest

    command = pipeline.trainer_command()
    if command is None:
        pytest.skip("the fitting interpreter is not installed here")
    (python, *flags, trainer_file), env = command
    script = textwrap.dedent("""
        import importlib.util, json, sys
        import numpy as np, torch
        spec = importlib.util.spec_from_file_location("trainer", sys.argv[1])
        trainer = importlib.util.module_from_spec(spec); spec.loader.exec_module(trainer)
        count = 5
        final = {"means": torch.arange(count * 3, dtype=torch.float32).reshape(count, 3),
                 "scales": torch.log(torch.tensor([[0.01, 0.02, 0.03]] * count)),
                 "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * count),
                 "opacities": torch.logit(torch.tensor([0.02, 0.25, 0.5, 0.75, 0.98])),
                 "sh0": torch.zeros(count, 1, 3), "shN": torch.zeros(count, 15, 3)}
        from pathlib import Path
        target = Path(sys.argv[2]); trainer.write_master(final, target)
        raw = target.read_bytes(); head, body = raw.split(b"end_header" + bytes([10]), 1)
        names = [line.split()[-1].decode() for line in head.splitlines() if line.startswith(b"property float ")]
        rows = np.frombuffer(body, dtype="<f4").reshape(count, len(names))
        column = lambda name: rows[:, names.index(name)].astype(float).tolist()
        print(json.dumps({"opacity": column("opacity"), "scale_0": column("scale_0"), "scale_2": column("scale_2"),
                          "names": len(names)}))
    """)
    found = subprocess.run([python, *flags, "-c", script, trainer_file, str(tmp_path / "scene.ply")],
                           env={**env, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True, timeout=300)
    assert found.returncode == 0, found.stderr[-2000:]
    record = json.loads(found.stdout.strip().splitlines()[-1])
    sigmoid = lambda values: [1 / (1 + np.exp(-value)) for value in values]
    assert np.allclose(sigmoid(record["opacity"]), [0.02, 0.25, 0.5, 0.75, 0.98], atol=1e-5)
    assert np.allclose(np.exp(record["scale_0"]), 0.01, rtol=1e-5) and np.allclose(np.exp(record["scale_2"]), 0.03, rtol=1e-5)
    assert min(record["opacity"]) < 0 < max(record["opacity"]) and max(record["scale_0"]) < 0
