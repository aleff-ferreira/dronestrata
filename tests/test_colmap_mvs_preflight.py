# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from dronestrata import colmap_engine


def _write_sparse_fixture(root: Path, *, point_count: int, track_length: int) -> tuple[Path, Path]:
    model = root / "model"
    model_txt = root / "model_txt"
    model.mkdir(parents=True)
    model_txt.mkdir(parents=True)
    binary = bytearray(struct.pack("<Q", point_count))
    point_lines = []
    for index in range(point_count):
        x = float((index % 31) - 15) * 2.0
        y = float(((index // 31) % 31) - 15) * 2.0
        z = float((index % 7) - 3) * 0.2
        binary.extend(struct.pack(
            "<QdddBBBdQ",
            index + 1,
            x,
            y,
            z,
            20,
            80,
            30,
            0.5,
            track_length,
        ))
        for observation in range(track_length):
            binary.extend(struct.pack("<II", observation + 1, index))
        point_lines.append(f"{index + 1} {x} {y} {z} 20 80 30 0.5")
    (model / "points3D.bin").write_bytes(binary)
    (model_txt / "points3D.txt").write_text("\n".join(point_lines) + "\n", encoding="utf-8")
    (model_txt / "cameras.txt").write_text(
        "1 PINHOLE 4000 3000 1000 1000 2000 1500\n",
        encoding="utf-8",
    )
    image_lines = []
    image_id = 1
    for row in range(3):
        for col in range(3):
            center_x = float((col - 1) * 20)
            center_y = float((row - 1) * 20)
            # R=diag(1,-1,-1), C=(x,y,100), t=-R*C.
            image_lines.extend([
                f"{image_id} 0 1 0 0 {-center_x} {center_y} 100 1 IMG_{image_id:04d}.JPG",
                "",
            ])
            image_id += 1
    (model_txt / "images.txt").write_text("\n".join(image_lines), encoding="utf-8")
    return model, model_txt


def test_weak_sparse_covisibility_gets_explicit_geometry_sources_and_bounded_depth(tmp_path: Path) -> None:
    model, model_txt = _write_sparse_fixture(tmp_path, point_count=500, track_length=2)
    dense = tmp_path / "dense"
    (dense / "stereo").mkdir(parents=True)
    automatic = "".join(f"IMG_{index:04d}.JPG\n__auto__, 20\n" for index in range(1, 10))
    (dense / "stereo" / "patch-match.cfg").write_text(automatic, encoding="utf-8")

    evidence = colmap_engine._prepare_dense_mvs_preflight(
        model=model,
        model_txt=model_txt,
        dense=dense,
        crop_bounds_xyz=((-80.0, 80.0), (-80.0, 80.0), (-10.0, 10.0)),
        run_dir=tmp_path,
    )

    selected = (dense / "stereo" / "patch-match.cfg").read_text(encoding="utf-8")
    assert evidence["sparse_quality"]["weak_covisibility"] is True
    assert evidence["source_selection"]["mode"] == "geometry_repaired_for_weak_sparse_covisibility"
    assert evidence["source_selection"]["minimum_source_count"] >= 4
    assert "__auto__" not in selected
    assert evidence["depth_search"]["minimum_m"] > 50.0
    assert evidence["depth_search"]["maximum_m"] < 160.0
    assert evidence["random_seed"] == {
        "option": "default_random_seed",
        "value": 0,
        "explicit": True,
    }
    assert (dense / "stereo" / "patch-match.automatic.cfg").read_text(encoding="utf-8") == automatic
    persisted = json.loads((tmp_path / "QA" / "dense_mvs_preflight.json").read_text(encoding="utf-8"))
    assert persisted["source_selection"]["selected_config_sha256"] == evidence["source_selection"]["selected_config_sha256"]


def test_strong_sparse_covisibility_preserves_colmap_source_selection(tmp_path: Path) -> None:
    model, model_txt = _write_sparse_fixture(tmp_path, point_count=1500, track_length=3)
    dense = tmp_path / "dense"
    (dense / "stereo").mkdir(parents=True)
    config = "".join(f"IMG_{index:04d}.JPG\n__auto__, 20\n" for index in range(1, 10))
    config_path = dense / "stereo" / "patch-match.cfg"
    config_path.write_text(config, encoding="utf-8")

    evidence = colmap_engine._prepare_dense_mvs_preflight(
        model=model,
        model_txt=model_txt,
        dense=dense,
        crop_bounds_xyz=((-80.0, 80.0), (-80.0, 80.0), (-10.0, 10.0)),
        run_dir=tmp_path,
    )

    assert evidence["sparse_quality"]["weak_covisibility"] is False
    assert evidence["source_selection"]["mode"] == "colmap_automatic_covisibility"
    assert config_path.read_text(encoding="utf-8") == config
    assert not (dense / "stereo" / "patch-match.automatic.cfg").exists()


def test_geometry_source_fallback_does_not_count_nearby_nonoverlapping_views() -> None:
    rotation = np.diag([1.0, -1.0, -1.0])
    images = []
    for index, center_x in enumerate((0.0, 150.0, 300.0, 450.0), 1):
        center = np.asarray([center_x, 0.0, 100.0])
        images.append({
            "name": f"IMG_{index:04d}.JPG",
            "camera_id": 1,
            "R": rotation,
            "t": -(rotation @ center),
            "center": center,
        })
    cameras = {
        1: {
            "w": 4000,
            "h": 3000,
            "fx": 4000.0,
            "fy": 4000.0,
            "cx": 2000.0,
            "cy": 1500.0,
            "k1": 0.0,
            "k2": 0.0,
        }
    }

    selections, evidence = colmap_engine._geometry_source_selection(
        images,
        cameras,
        surface_z_m=0.0,
    )

    assert all(not sources for sources in selections.values())
    assert evidence["images_below_two_sources"] == len(images)
    assert evidence["fallback_minimum_overlap_fraction"] == 0.01
