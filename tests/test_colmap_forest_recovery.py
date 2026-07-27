# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hashlib
import inspect
import json
import os
import signal
import sqlite3
import struct
import sys
import time
from pathlib import Path

import pytest

from dronestrata import colmap_engine, dependency_doctor, georeference
from dronestrata.photo_map_engine import MapBuildManager, config_from_payload


def _command_tail(command: list[str]) -> list[str]:
    return command[4:]


def test_forest_profile_is_affine_and_capped_without_dsp_or_standard_command_changes(
    tmp_path: Path,
) -> None:
    database = tmp_path / "db.db"
    images = tmp_path / "images"
    standard = colmap_engine._feature_extractor_command(
        "colmap",
        database,
        images,
        tiepoint_profile="standard",
    )
    forest = colmap_engine._feature_extractor_command(
        "colmap",
        database,
        images,
        tiepoint_profile="forest_low_texture",
    )

    assert _command_tail(standard) == [
        "colmap",
        "feature_extractor",
        "--database_path",
        str(database),
        "--image_path",
        str(images),
        "--ImageReader.camera_model",
        # RADIAL (k1,k2): SIMPLE_RADIAL's single term cannot represent raw
        # wide-angle optics and self-calibration then bends the block
        # (Fazenda Boa Fé RTK benchmark, 2026-07-26).
        "RADIAL",
        "--ImageReader.single_camera",
        "1",
        "--FeatureExtraction.use_gpu",
        "1",
        "--FeatureExtraction.gpu_index",
        "0",
        "--SiftExtraction.max_num_features",
        "16384",
    ]
    assert "--SiftExtraction.estimate_affine_shape" not in standard
    assert "--SiftExtraction.domain_size_pooling" not in standard
    assert "--SiftExtraction.peak_threshold" not in standard
    assert "--FeatureExtraction.num_threads" not in standard
    assert forest[:-6] == standard
    assert forest[-6:] == [
        "--FeatureExtraction.num_threads",
        "1",
        "--SiftExtraction.estimate_affine_shape",
        "1",
        "--SiftExtraction.peak_threshold",
        "0.004",
    ]
    assert "--SiftExtraction.domain_size_pooling" not in forest


def test_forest_matcher_relaxes_only_bounded_candidate_sets(tmp_path: Path) -> None:
    database = tmp_path / "db.db"
    standard = colmap_engine._matcher_command(
        "colmap",
        "spatial_matcher",
        database,
        tiepoint_profile="standard",
    )
    forest = colmap_engine._matcher_command(
        "colmap",
        "spatial_matcher",
        database,
        tiepoint_profile="forest_low_texture",
    )
    exhaustive = colmap_engine._matcher_command(
        "colmap",
        "exhaustive_matcher",
        database,
        tiepoint_profile="forest_low_texture",
        relaxed_forest_matching=False,
    )

    assert _command_tail(standard) == [
        "colmap",
        "spatial_matcher",
        "--database_path",
        str(database),
        "--FeatureMatching.use_gpu",
        "1",
        "--FeatureMatching.gpu_index",
        "0",
        "--FeatureMatching.guided_matching",
        "1",
    ]
    assert forest[: len(standard)] == standard
    assert forest[-10:] == [
        "--SiftMatching.max_ratio",
        "0.85",
        "--SiftMatching.max_distance",
        "0.8",
        "--TwoViewGeometry.min_num_inliers",
        "12",
        "--TwoViewGeometry.min_inlier_ratio",
        "0.15",
        "--TwoViewGeometry.max_num_trials",
        "30000",
    ]
    assert "--SiftMatching.max_ratio" not in exhaustive
    assert "--TwoViewGeometry.min_inlier_ratio" not in exhaustive

    bounded_exhaustive = colmap_engine._matcher_command(
        "colmap",
        "exhaustive_matcher",
        database,
        tiepoint_profile="forest_low_texture",
        exhaustive_block_size=20,
        relaxed_forest_matching=False,
    )
    assert bounded_exhaustive[bounded_exhaustive.index("--ExhaustiveMatching.block_size") + 1] == "20"


def test_forest_matcher_threads_recommended_graph_bounds(tmp_path: Path) -> None:
    database = tmp_path / "db.db"
    spatial = colmap_engine._matcher_command(
        "colmap",
        "spatial_matcher",
        database,
        tiepoint_profile="forest_low_texture",
        spatial_max_distance_m=220.0,
        spatial_max_num_neighbors=36,
    )
    sequential = colmap_engine._matcher_command(
        "colmap",
        "sequential_matcher",
        database,
        tiepoint_profile="forest_low_texture",
        sequential_overlap=16,
    )

    assert spatial[spatial.index("--SpatialMatching.max_distance") + 1] == "220"
    assert spatial[spatial.index("--SpatialMatching.max_num_neighbors") + 1] == "36"
    assert sequential[sequential.index("--SequentialMatching.overlap") + 1] == "16"


def test_xmp_gimbal_yaw_is_normalized_and_only_nadir_attitude_is_eligible(
    tmp_path: Path,
) -> None:
    eligible = tmp_path / "eligible.jpg"
    eligible.write_bytes(
        b'<rdf:Description drone-dji:GimbalYawDegree="+370.0" '
        b'drone-dji:FlightYawDegree="-75.0" '
        b'drone-dji:GimbalPitchDegree="-89.0" '
        b'drone-dji:GimbalRollDegree="2.0" />'
    )

    attitude = colmap_engine._xmp_camera_attitude(eligible)

    assert attitude is not None
    assert attitude.yaw_deg == pytest.approx(10.0)
    assert attitude.pitch_deg == pytest.approx(-89.0)
    assert attitude.roll_deg == pytest.approx(2.0)
    assert attitude.nadir_deviation_deg == pytest.approx(1.0)
    assert attitude.yaw_source == "dji_xmp_gimbal_yaw"

    non_nadir = tmp_path / "non-nadir.jpg"
    non_nadir.write_bytes(
        b'<rdf:Description drone-dji:GimbalYawDegree="10" '
        b'drone-dji:GimbalPitchDegree="-74.9" '
        b'drone-dji:GimbalRollDegree="0" />'
    )
    excessive_roll = tmp_path / "excessive-roll.jpg"
    excessive_roll.write_bytes(
        b'<rdf:Description drone-dji:GimbalYawDegree="10" '
        b'drone-dji:GimbalPitchDegree="-90" '
        b'drone-dji:GimbalRollDegree="15.1" />'
    )

    assert colmap_engine._xmp_camera_attitude(non_nadir) is None
    assert colmap_engine._xmp_camera_attitude(excessive_roll) is None


def _write_gps_seed_layout_database(database: Path) -> None:
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY);
            CREATE TABLE rigs (
                rig_id INTEGER PRIMARY KEY,
                ref_sensor_id INTEGER NOT NULL,
                ref_sensor_type INTEGER NOT NULL
            );
            CREATE TABLE images (
                image_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                camera_id INTEGER NOT NULL
            );
            CREATE TABLE frames (frame_id INTEGER PRIMARY KEY, rig_id INTEGER NOT NULL);
            CREATE TABLE frame_data (
                data_id INTEGER NOT NULL,
                frame_id INTEGER NOT NULL,
                sensor_id INTEGER NOT NULL,
                sensor_type INTEGER NOT NULL
            );
            INSERT INTO cameras VALUES (7);
            INSERT INTO rigs VALUES (11, 7, 0);
            INSERT INTO images VALUES (42, 'A.JPG', 7), (17, 'B.JPG', 7);
            INSERT INTO frames VALUES (905, 11), (901, 11);
            INSERT INTO frame_data VALUES (42, 905, 7, 0), (17, 901, 7, 0);
            """
        )


def test_gps_seed_database_layout_preserves_ids_and_rejects_mismatches(tmp_path: Path) -> None:
    database = tmp_path / "seed.db"
    _write_gps_seed_layout_database(database)

    layout, rig = colmap_engine._gps_seed_database_layout(
        database,
        ["A.JPG", "B.JPG"],
    )

    assert rig == (11, 7, 0)
    assert layout == [
        {"image_id": 17, "name": "B.JPG", "camera_id": 7, "frame_id": 901, "rig_id": 11},
        {"image_id": 42, "name": "A.JPG", "camera_id": 7, "frame_id": 905, "rig_id": 11},
    ]

    with pytest.raises(RuntimeError, match="differs from the staged source set"):
        colmap_engine._gps_seed_database_layout(database, ["A.JPG", "OTHER.JPG"])

    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE images SET camera_id = 8 WHERE image_id = 42")
    with pytest.raises(RuntimeError, match="inconsistent camera/frame association"):
        colmap_engine._gps_seed_database_layout(database, ["A.JPG", "B.JPG"])


def test_gps_seed_uses_plausible_feature_database_calibration(tmp_path: Path) -> None:
    database = tmp_path / "seed.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE cameras (
                camera_id INTEGER PRIMARY KEY,
                model INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                params BLOB NOT NULL,
                prior_focal_length INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?)",
            (7, 2, 4096, 3072, struct.pack("<4d", 2839.8428, 2048.0, 1536.0, 0.0), 1),
        )

    camera_text, evidence = colmap_engine._gps_seed_camera_calibration(database, 7)

    camera_record = [line for line in camera_text.splitlines() if not line.startswith("#")][0]
    fields = camera_record.split()
    assert fields[:4] == ["7", "SIMPLE_RADIAL", "4096", "3072"]
    assert [float(value) for value in fields[4:]] == pytest.approx(
        [2839.8428, 2048.0, 1536.0, 0.0]
    )
    assert evidence["source"] == "feature_database"
    assert evidence["focal_length_px"] == pytest.approx(2839.8428)
    assert evidence["validation"] == "passed"


@pytest.mark.parametrize(
    ("model", "params", "message"),
    [
        (1, struct.pack("<4d", 2800.0, 2800.0, 2048.0, 1536.0), "SIMPLE_RADIAL"),
        (2, struct.pack("<4d", 22_160.0, 2048.0, 1536.0, 1.38), "implausible"),
    ],
)
def test_gps_seed_rejects_unexpected_or_implausible_camera_calibration(
    tmp_path: Path,
    model: int,
    params: bytes,
    message: str,
) -> None:
    database = tmp_path / "seed.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE cameras (
                camera_id INTEGER PRIMARY KEY,
                model INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                params BLOB NOT NULL,
                prior_focal_length INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?)",
            (7, model, 4096, 3072, params, 1),
        )

    with pytest.raises(RuntimeError, match=message):
        colmap_engine._gps_seed_camera_calibration(database, 7)


def _write_gps_seed_keypoint_database(
    database: Path,
    rows: list[tuple[int, int, int, object]],
) -> None:
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE keypoints (
                image_id INTEGER PRIMARY KEY,
                rows INTEGER NOT NULL,
                cols INTEGER NOT NULL,
                data BLOB
            )
            """
        )
        connection.executemany("INSERT INTO keypoints VALUES (?, ?, ?, ?)", rows)


def test_gps_seed_images_emit_colmap_points2d_for_the_matching_image_ids(
    tmp_path: Path,
) -> None:
    database = tmp_path / "seed.db"
    destination = tmp_path / "images.txt"
    _write_gps_seed_keypoint_database(
        database,
        [
            (42, 2, 4, struct.pack("<8f", 10.25, 20.5, 1.0, 2.0, -3.125, 4.0, 3.0, 4.0)),
            (17, 1, 2, struct.pack("<2f", 100.75, 200.125)),
        ],
    )
    image_42 = "42 1 0 0 0 1 2 3 7 A.JPG"
    image_17 = "17 1 0 0 0 4 5 6 7 B.JPG"

    keypoint_count = colmap_engine._write_gps_seed_images(
        database,
        destination,
        [(42, image_42), (17, image_17)],
    )

    assert keypoint_count == 3
    lines = destination.read_text(encoding="utf-8").splitlines()
    assert lines[:4] == [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        "# Number of images: 2, mean observations per image: 0",
    ]
    assert lines[4:] == [
        image_17,
        "100.75 200.125 -1",
        image_42,
        "10.25 20.5 -1 -3.125 4 -1",
    ]
    assert destination.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    ("keypoint_rows", "keypoint_cols", "payload", "message"),
    [
        (0, 2, b"", "layout is invalid"),
        (1, 3, struct.pack("<3f", 1.0, 2.0, 3.0), "layout is invalid"),
        (2, 2, struct.pack("<2f", 1.0, 2.0), "layout is invalid"),
        (1, 2, struct.pack("<2f", float("nan"), 2.0), "non-finite coordinates"),
    ],
)
def test_gps_seed_images_fail_atomically_on_malformed_keypoints(
    tmp_path: Path,
    keypoint_rows: int,
    keypoint_cols: int,
    payload: bytes,
    message: str,
) -> None:
    database = tmp_path / "seed.db"
    destination = tmp_path / "images.txt"
    _write_gps_seed_keypoint_database(
        database,
        [(17, keypoint_rows, keypoint_cols, payload)],
    )

    with pytest.raises(RuntimeError, match=message):
        colmap_engine._write_gps_seed_images(
            database,
            destination,
            [(17, "17 1 0 0 0 4 5 6 7 B.JPG")],
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(".images.txt.*.tmp"))


def test_gps_seed_triangulator_command_is_resource_and_geometry_bounded(tmp_path: Path) -> None:
    database = tmp_path / "seed.db"
    images = tmp_path / "images"
    seed = tmp_path / "seed"
    output = tmp_path / "triangulated"

    command = colmap_engine._gps_seed_triangulator_command(
        "colmap",
        database,
        images,
        seed,
        output,
    )

    assert "point_triangulator" in command
    assert command[command.index("--database_path") + 1] == str(database)
    assert command[command.index("--image_path") + 1] == str(images)
    assert command[command.index("--input_path") + 1] == str(seed)
    assert command[command.index("--output_path") + 1] == str(output)
    assert command[command.index("--clear_points") + 1] == "1"
    assert command[command.index("--Mapper.num_threads") + 1] == "1"
    assert command[command.index("--Mapper.tri_create_max_angle_error") + 1] == "10"
    assert command[command.index("--Mapper.tri_continue_max_angle_error") + 1] == "10"
    assert command[command.index("--Mapper.tri_merge_max_reproj_error") + 1] == "8"
    assert command[command.index("--Mapper.tri_complete_max_reproj_error") + 1] == "8"
    assert command[command.index("--Mapper.filter_max_reproj_error") + 1] == "8"
    assert command[command.index("--Mapper.tri_min_angle") + 1] == "0.25"
    assert command[command.index("--Mapper.filter_min_tri_angle") + 1] == "0.5"
    assert command[command.index("--Mapper.tri_ignore_two_view_tracks") + 1] == "0"


def test_gps_seed_refiner_uses_input_model_and_tight_nonrobust_priors(tmp_path: Path) -> None:
    database = tmp_path / "seed.db"
    images = tmp_path / "images"
    triangulated = tmp_path / "triangulated"
    output = tmp_path / "refined"

    command = colmap_engine._gps_seed_refiner_command(
        "colmap",
        database,
        images,
        triangulated,
        output,
    )

    assert "pose_prior_mapper" in command
    assert command[command.index("--input_path") + 1] == str(triangulated)
    assert command[command.index("--output_path") + 1] == str(output)
    assert command[command.index("--prior_position_std_x") + 1] == "2.5"
    assert command[command.index("--prior_position_std_y") + 1] == "2.5"
    assert command[command.index("--prior_position_std_z") + 1] == "5"
    assert command[command.index("--use_robust_loss_on_prior_position") + 1] == "0"
    assert command[command.index("--Mapper.fix_existing_frames") + 1] == "0"
    assert command[command.index("--Mapper.multiple_models") + 1] == "0"
    assert command[command.index("--Mapper.num_threads") + 1] == "1"
    assert command[command.index("--Mapper.max_runtime_seconds") + 1] == "1800"


def _write_points3d_binary(
    model: Path,
    *,
    point_count: int,
    track_length: int,
    reprojection_error_px: float,
) -> None:
    model.mkdir(parents=True)
    payload = bytearray(struct.pack("<Q", point_count))
    for point_index in range(point_count):
        payload.extend(struct.pack(
            "<QdddBBBdQ",
            point_index + 1,
            float(point_index),
            0.0,
            1.0,
            20,
            40,
            60,
            reprojection_error_px,
            track_length,
        ))
        for observation_index in range(track_length):
            payload.extend(struct.pack("<II", observation_index + 1, point_index))
    (model / "points3D.bin").write_bytes(payload)


def test_gps_seed_sparse_quality_accepts_dense_low_error_points3d(tmp_path: Path) -> None:
    model = tmp_path / "accepted"
    _write_points3d_binary(
        model,
        point_count=500,
        track_length=2,
        reprojection_error_px=1.25,
    )

    evidence = colmap_engine._require_gps_seed_sparse_quality(
        model,
        registered_images=10,
        preliminary=False,
    )

    assert evidence["status"] == "passed"
    assert evidence["point_count"] == 500
    assert evidence["observation_count"] == 1000
    assert evidence["mean_track_length"] == pytest.approx(2.0)
    assert evidence["observations_per_image"] == pytest.approx(100.0)
    assert evidence["mean_reprojection_error_px"] == pytest.approx(1.25)


@pytest.mark.parametrize(
    ("point_count", "track_length", "error"),
    [(499, 2, 1.0), (500, 1, 1.0), (500, 2, 2.51)],
)
def test_gps_seed_sparse_quality_rejects_weak_points3d(
    tmp_path: Path,
    point_count: int,
    track_length: int,
    error: float,
) -> None:
    model = tmp_path / "rejected"
    _write_points3d_binary(
        model,
        point_count=point_count,
        track_length=track_length,
        reprojection_error_px=error,
    )

    with pytest.raises(RuntimeError, match="did not produce a dense enough, low-error sparse model"):
        colmap_engine._require_gps_seed_sparse_quality(
            model,
            registered_images=10,
            preliminary=False,
        )


def test_aliked_recovery_commands_are_isolated_bounded_and_never_guided(
    tmp_path: Path,
) -> None:
    database = tmp_path / "db_aliked_recovery.db"
    images = tmp_path / "images"
    extractor_model = tmp_path / "aliked-n16rot.onnx"
    matcher_model = tmp_path / "bruteforce-matcher.onnx"

    extractor = colmap_engine._aliked_feature_extractor_command(
        "colmap",
        database,
        images,
        model_path=extractor_model,
    )
    spatial = colmap_engine._aliked_matcher_command(
        "colmap",
        "spatial_matcher",
        database,
        model_path=matcher_model,
    )
    sequential = colmap_engine._aliked_matcher_command(
        "colmap",
        "sequential_matcher",
        database,
        model_path=matcher_model,
    )

    assert extractor[extractor.index("--database_path") + 1] == str(database)
    assert extractor[extractor.index("--FeatureExtraction.type") + 1] == "ALIKED_N16ROT"
    assert extractor[extractor.index("--FeatureExtraction.num_threads") + 1] == "1"
    assert extractor[extractor.index("--FeatureExtraction.gpu_index") + 1] == "0"
    assert extractor[extractor.index("--FeatureExtraction.max_image_size") + 1] == "1600"
    assert extractor[extractor.index("--AlikedExtraction.max_num_features") + 1] == "2048"
    assert extractor[extractor.index("--AlikedExtraction.n16rot_model_path") + 1] == str(
        extractor_model
    )
    assert not any(option.startswith("--Sift") for option in extractor)

    for command in (spatial, sequential):
        assert command[command.index("--database_path") + 1] == str(database)
        assert command[command.index("--FeatureMatching.type") + 1] == "ALIKED_BRUTEFORCE"
        assert command[command.index("--FeatureMatching.num_threads") + 1] == "1"
        assert command[command.index("--FeatureMatching.gpu_index") + 1] == "0"
        assert command[command.index("--FeatureMatching.guided_matching") + 1] == "0"
        assert command[command.index("--FeatureMatching.max_num_matches") + 1] == "2048"
        assert command[command.index("--AlikedMatching.brute_force_min_cossim") + 1] == "0.55"
        assert command[command.index("--AlikedMatching.brute_force_max_ratio") + 1] == "1"
        assert command[command.index("--AlikedMatching.brute_force_cross_check") + 1] == "1"
        assert command[command.index("--AlikedMatching.bruteforce_model_path") + 1] == str(
            matcher_model
        )
        assert "ALIKED_LIGHTGLUE" not in command
    assert spatial[spatial.index("--SpatialMatching.ignore_z") + 1] == "1"
    assert spatial[spatial.index("--SpatialMatching.max_distance") + 1] == "220"
    assert spatial[spatial.index("--SpatialMatching.max_num_neighbors") + 1] == "36"
    assert sequential[sequential.index("--SequentialMatching.overlap") + 1] == "16"
    with pytest.raises(ValueError, match="only permits bounded"):
        colmap_engine._aliked_matcher_command(
            "colmap",
            "exhaustive_matcher",
            database,
            model_path=matcher_model,
        )


def _write_aliked_database(
    database: Path,
    names: list[str],
    *,
    feature_rows: int = 32,
    descriptor_type: int = 1,
    descriptor_cols: int = 512,
    pose_values: list[tuple[float, float, float]] | None = None,
) -> None:
    pose_values = pose_values or [(-8.0, -63.5, 170.0 + index) for index in range(len(names))]
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE pose_priors (position BLOB);
            CREATE TABLE keypoints (
                image_id INTEGER PRIMARY KEY, rows INTEGER NOT NULL,
                cols INTEGER NOT NULL, data BLOB
            );
            CREATE TABLE descriptors (
                image_id INTEGER PRIMARY KEY, type INTEGER NOT NULL,
                rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB
            );
            CREATE TABLE matches (
                pair_id INTEGER PRIMARY KEY, rows INTEGER NOT NULL,
                cols INTEGER NOT NULL, data BLOB
            );
            CREATE TABLE two_view_geometries (
                pair_id INTEGER PRIMARY KEY, rows INTEGER NOT NULL,
                cols INTEGER NOT NULL, data BLOB
            );
            """
        )
        for image_id, name in enumerate(names, 1):
            connection.execute("INSERT INTO images VALUES (?, ?)", (image_id, name))
            connection.execute(
                "INSERT INTO keypoints VALUES (?, ?, 6, ?)",
                (image_id, feature_rows, bytes(feature_rows * 6 * 4)),
            )
            connection.execute(
                "INSERT INTO descriptors VALUES (?, ?, ?, ?, ?)",
                (
                    image_id,
                    descriptor_type,
                    feature_rows,
                    descriptor_cols,
                    bytes(feature_rows * descriptor_cols),
                ),
            )
        connection.executemany(
            "INSERT INTO pose_priors VALUES (?)",
            [(struct.pack("<3d", *values),) for values in pose_values],
        )
        pair_id = colmap_engine._COLMAP_MAX_IMAGE_ID + 2
        pair_data = bytes(feature_rows * 2 * 4)
        connection.execute(
            "INSERT INTO matches VALUES (?, ?, 2, ?)",
            (pair_id, feature_rows, pair_data),
        )
        connection.execute(
            "INSERT INTO two_view_geometries VALUES (?, ?, 2, ?)",
            (pair_id, feature_rows, pair_data),
        )


def test_aliked_database_audit_enforces_feature_and_gps_contract(tmp_path: Path) -> None:
    names = ["IMG_0001.JPG", "IMG_0002.JPG"]
    valid = tmp_path / "valid.db"
    _write_aliked_database(valid, names)

    audit = colmap_engine._aliked_database_audit(
        valid,
        expected_image_names=names,
        expected_pose_prior_count=2,
    )

    assert audit["sqlite_quick_check"] == "ok"
    assert audit["image_count"] == 2
    assert audit["finite_pose_prior_count"] == 2
    assert audit["feature_count"] == {
        "minimum": 32,
        "maximum": 32,
        "total": 64,
        "hard_cap_per_image": 2048,
    }
    assert audit["descriptor_contract"] == {
        "type": 1,
        "byte_columns": 512,
        "float32_dimensions": 128,
        "storage": "float32_reinterpreted_as_uint8",
    }
    assert audit["validated_pair_record_count"] == 2

    mixed = tmp_path / "mixed.db"
    _write_aliked_database(mixed, names, descriptor_type=0, descriptor_cols=128)
    with pytest.raises(RuntimeError, match="mixed with another feature type"):
        colmap_engine._aliked_database_audit(
            mixed,
            expected_image_names=names,
            expected_pose_prior_count=2,
        )

    oversized = tmp_path / "oversized.db"
    _write_aliked_database(oversized, names, feature_rows=2049)
    with pytest.raises(RuntimeError, match="feature cap"):
        colmap_engine._aliked_database_audit(
            oversized,
            expected_image_names=names,
            expected_pose_prior_count=2,
        )

    nonfinite = tmp_path / "nonfinite.db"
    _write_aliked_database(nonfinite, names, pose_values=[(-8.0, -63.5, 170.0), (float("nan"), 0, 0)])
    with pytest.raises(RuntimeError, match="missing or non-finite"):
        colmap_engine._aliked_database_audit(
            nonfinite,
            expected_image_names=names,
            expected_pose_prior_count=2,
        )

    corrupt = tmp_path / "corrupt.db"
    _write_aliked_database(corrupt, names)
    with sqlite3.connect(corrupt) as connection:
        connection.execute(
            "UPDATE descriptors SET data = ? WHERE image_id = 1",
            (struct.pack("<f", float("nan")) + bytes(32 * 512 - 4),),
        )
    with pytest.raises(RuntimeError, match="descriptors contain non-finite"):
        colmap_engine._aliked_database_audit(
            corrupt,
            expected_image_names=names,
            expected_pose_prior_count=2,
        )

    invalid_pair = tmp_path / "invalid-pair.db"
    _write_aliked_database(invalid_pair, names)
    with sqlite3.connect(invalid_pair) as connection:
        bad_index = struct.pack("<2I", 32, 0) + bytes((32 * 2 - 2) * 4)
        connection.execute("UPDATE matches SET data = ?", (bad_index,))
    with pytest.raises(RuntimeError, match="out-of-range feature index"):
        colmap_engine._aliked_database_audit(
            invalid_pair,
            expected_image_names=names,
            expected_pose_prior_count=2,
        )

    empty_geometry = tmp_path / "empty-geometry.db"
    _write_aliked_database(empty_geometry, names)
    with sqlite3.connect(empty_geometry) as connection:
        connection.execute(
            "UPDATE two_view_geometries SET rows = 0, data = NULL"
        )
    audit = colmap_engine._aliked_database_audit(
        empty_geometry,
        expected_image_names=names,
        expected_pose_prior_count=2,
    )
    assert audit["validated_pair_record_count"] == 2

    malformed_empty = tmp_path / "malformed-empty-geometry.db"
    _write_aliked_database(malformed_empty, names)
    with sqlite3.connect(malformed_empty) as connection:
        connection.execute(
            "UPDATE two_view_geometries SET rows = 0, data = ?",
            (b"not-empty",),
        )
    with pytest.raises(RuntimeError, match="blob length"):
        colmap_engine._aliked_database_audit(
            malformed_empty,
            expected_image_names=names,
            expected_pose_prior_count=2,
        )


def test_aliked_models_must_be_hash_verified_in_managed_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_root = tmp_path / "managed_models"
    model_root.mkdir()
    extractor = model_root / "extractor.onnx"
    matcher = model_root / "matcher.onnx"
    extractor.write_bytes(b"extractor")
    matcher.write_bytes(b"matcher")
    monkeypatch.setattr(colmap_engine, "_ALIKED_MODEL_ROOT", model_root)
    monkeypatch.setattr(colmap_engine, "_ALIKED_MODEL_SPECS", {
        "extractor": ("extractor.onnx", hashlib.sha256(b"extractor").hexdigest()),
        "matcher": ("matcher.onnx", hashlib.sha256(b"matcher").hexdigest()),
    })

    paths, evidence = colmap_engine._verified_aliked_model_paths()

    assert paths == {"extractor": extractor, "matcher": matcher}
    assert evidence["extractor"]["managed"] is True
    matcher.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="Dependency repair must install"):
        colmap_engine._verified_aliked_model_paths()


def test_aliked_mapper_profiles_are_low_parallax_and_single_threaded(tmp_path: Path) -> None:
    database = tmp_path / "learned.db"
    images = tmp_path / "images"
    global_command = colmap_engine._aliked_global_mapper_command(
        "colmap", database, images, tmp_path / "global"
    )
    prior_command = colmap_engine._aliked_pose_prior_mapper_command(
        "colmap", database, images, tmp_path / "prior"
    )

    assert global_command[global_command.index("--GlobalMapper.num_threads") + 1] == "1"
    assert global_command[global_command.index("--GlobalMapper.track_min_num_views_per_track") + 1] == "2"
    assert global_command[global_command.index("--GlobalMapper.tri_min_angle") + 1] == "0.25"
    assert prior_command[prior_command.index("--Mapper.num_threads") + 1] == "1"
    assert prior_command[prior_command.index("--Mapper.max_runtime_seconds") + 1] == "1800"
    assert prior_command[prior_command.index("--Mapper.init_min_tri_angle") + 1] == "4"
    assert prior_command[prior_command.index("--Mapper.tri_ignore_two_view_tracks") + 1] == "0"


def test_aliked_recovery_proves_primary_sift_database_is_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    images = run_dir / "images"
    qa = run_dir / "QA"
    images.mkdir(parents=True)
    qa.mkdir()
    names = [f"IMG_{index:04d}.JPG" for index in range(8)]
    primary = run_dir / "db.db"
    with sqlite3.connect(primary) as connection:
        for table in (
            "cameras",
            "images",
            "pose_priors",
            "keypoints",
            "descriptors",
            "matches",
            "two_view_geometries",
        ):
            connection.execute(f"CREATE TABLE {table} (value INTEGER)")
            connection.execute(f"INSERT INTO {table} VALUES (1)")
    before = colmap_engine._database_file_identity(primary)

    monkeypatch.setattr(
        colmap_engine,
        "_verified_aliked_model_paths",
        lambda: (
            {"extractor": tmp_path / "extractor.onnx", "matcher": tmp_path / "matcher.onnx"},
            {"extractor": {"sha256": "a" * 64}, "matcher": {"sha256": "b" * 64}},
        ),
    )
    monkeypatch.setattr(
        colmap_engine,
        "_aliked_database_audit",
        lambda *_args, **_kwargs: {
            "sqlite_quick_check": "ok",
            "image_count": len(names),
            "finite_pose_prior_count": len(names),
        },
    )

    def fake_stream(*_args, **_kwargs):
        if False:
            yield {}

    def fake_candidates(output_path, *_args, **_kwargs):
        model = output_path / "0"
        model.mkdir()
        return [
            colmap_engine._ReconstructionCandidate(
                model=model,
                registered_names=frozenset(names),
                registered_images=len(names),
                registered_control_count=len(names),
                registration_ratio=1.0,
                aoi_extent_ratio=1.0,
                passes_registration_gate=True,
                passes_aoi_gate=True,
                score=colmap_engine._reconstruction_score(
                    registered_images=len(names),
                    registration_ratio=1.0,
                    aoi_extent_ratio=1.0,
                    min_registration_ratio=0.8,
                    min_aoi_extent_ratio=0.8,
                    require_aoi_evidence=True,
                ),
            )
        ]

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_reconstruction_candidates", fake_candidates)
    generator = colmap_engine._run_aliked_recovery(
        "colmap",
        primary,
        images,
        run_dir,
        qa,
        source_image_names=names,
        source_control_names=set(names),
        expected_pose_prior_count=len(names),
        min_registration_ratio=0.8,
        min_aoi_extent_ratio=0.8,
        require_utm=True,
        sequential_overlap=None,
        spatial_max_distance_m=None,
        spatial_max_num_neighbors=None,
        stop_event=None,
    )
    while True:
        try:
            next(generator)
        except StopIteration as stopped:
            candidates, attempts, evidence = stopped.value
            break

    assert len(candidates) == 2
    assert len(attempts) == 2
    assert evidence["status"] == "complete"
    assert evidence["primary_database_unchanged"] is True
    assert evidence["primary_database_before"] == before
    assert evidence["primary_database_after"] == before
    persisted = json.loads((qa / "aliked_recovery.json").read_text(encoding="utf-8"))
    assert persisted["primary_database_unchanged"] is True
    assert colmap_engine._database_file_identity(primary) == before


def _global_selection(
    tmp_path: Path,
    *,
    registered: int,
    registration_ratio: float,
    aoi_extent_ratio: float,
    passes_registration_gate: bool,
    passes_aoi_gate: bool,
) -> colmap_engine._GlobalFrameSelection:
    candidate = colmap_engine._ReconstructionCandidate(
        model=tmp_path / f"model-{registered}",
        registered_names=frozenset(),
        registered_images=registered,
        registered_control_count=registered,
        registration_ratio=registration_ratio,
        aoi_extent_ratio=aoi_extent_ratio,
        passes_registration_gate=passes_registration_gate,
        passes_aoi_gate=passes_aoi_gate,
        score=colmap_engine._reconstruction_score(
            registered_images=registered,
            registration_ratio=registration_ratio,
            aoi_extent_ratio=aoi_extent_ratio,
            min_registration_ratio=0.8,
            min_aoi_extent_ratio=0.8,
            require_aoi_evidence=True,
        ),
    )
    return colmap_engine._GlobalFrameSelection(
        candidate=candidate,
        centered_georeference=object(),
        projected_fixes=(),
        model_controls=tmp_path / "controls",
        extraction_issues=(),
    )


def test_aliked_runs_after_global_coverage_or_sparse_geometry_needs_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    complete = _global_selection(
        tmp_path,
        registered=90,
        registration_ratio=0.9,
        aoi_extent_ratio=0.9,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    weak_but_global = _global_selection(
        tmp_path,
        registered=60,
        registration_ratio=0.6,
        aoi_extent_ratio=0.9,
        passes_registration_gate=False,
        passes_aoi_gate=True,
    )

    monkeypatch.setattr(
        colmap_engine,
        "_sparse_geometry_evidence",
        lambda *_args: {"status": "passed", "recovery_recommended": False},
    )
    assert colmap_engine._global_selection_needs_aliked(complete) is False
    assert colmap_engine._global_selection_needs_aliked(weak_but_global) is True
    assert colmap_engine._global_selection_needs_aliked(None) is True
    monkeypatch.setattr(
        colmap_engine,
        "_sparse_geometry_evidence",
        lambda *_args: {"status": "weak", "recovery_recommended": True},
    )
    assert colmap_engine._global_selection_needs_aliked(complete) is True
    source = inspect.getsource(colmap_engine.run_colmap)
    existing_validation = source.index("existing_global_selection, existing_rejections")
    learned_launch = source.index("yield from _run_aliked_recovery(")
    assert existing_validation < learned_launch


def test_sparse_geometry_contract_detects_registration_without_multiview_support(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        colmap_engine,
        "_sparse_model_statistics",
        lambda _model: {
            "point_count": 24_499,
            "observation_count": 49_206,
            "mean_track_length": 2.00849,
            "mean_reprojection_error_px": 0.941548,
        },
    )

    weak = colmap_engine._sparse_geometry_evidence(tmp_path, 197)

    assert weak["status"] == "weak"
    assert weak["recovery_recommended"] is True
    assert weak["observations_per_image"] == pytest.approx(249.77665)
    assert weak["reason_codes"] == [
        "short_multiview_tracks",
        "few_sparse_observations_per_image",
    ]


def test_unreadable_sparse_geometry_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        colmap_engine,
        "_sparse_model_statistics",
        lambda _model: (_ for _ in ()).throw(RuntimeError("truncated points3D.bin")),
    )

    evidence = colmap_engine._sparse_geometry_evidence(tmp_path, 90)

    assert evidence["status"] == "unknown"
    assert evidence["recovery_recommended"] is True
    assert evidence["reason_codes"] == ["sparse_geometry_unreadable"]


def test_sparse_geometry_contract_preserves_retained_successful_family(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        colmap_engine,
        "_sparse_model_statistics",
        lambda _model: {
            "point_count": 17_157,
            "observation_count": 49_155,
            "mean_track_length": 2.8647,
            "mean_reprojection_error_px": 1.243,
        },
    )

    evidence = colmap_engine._sparse_geometry_evidence(tmp_path, 102)

    assert evidence["status"] == "passed"
    assert evidence["recovery_recommended"] is False
    assert evidence["reason_codes"] == []


def test_component_contract_and_ranking_require_defensible_sparse_geometry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    nominally_complete = _global_selection(
        tmp_path,
        registered=198,
        registration_ratio=1.0,
        aoi_extent_ratio=1.0,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    ).candidate
    defensible = _global_selection(
        tmp_path,
        registered=194,
        registration_ratio=194 / 198,
        aoi_extent_ratio=0.99,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    ).candidate

    def geometry(model: Path, _registered: int) -> dict[str, object]:
        passed = model == defensible.model
        return {
            "status": "passed" if passed else "weak",
            "recovery_recommended": not passed,
        }

    monkeypatch.setattr(colmap_engine, "_sparse_geometry_evidence", geometry)

    ranked = sorted(
        [nominally_complete, defensible],
        key=colmap_engine._candidate_selection_key,
        reverse=True,
    )
    complete_qa = colmap_engine._candidate_qa(nominally_complete, tmp_path)
    defensible_qa = colmap_engine._candidate_qa(defensible, tmp_path)

    assert ranked == [defensible, nominally_complete]
    assert complete_qa["passes_registration_gate"] is True
    assert complete_qa["passes_reconstruction_gates"] is False
    assert defensible_qa["passes_reconstruction_gates"] is True


def test_sparse_geometry_preflight_failure_is_measured_and_overrideable() -> None:
    geometry = {
        "schema": "dronestrata.sparse-geometry/v1",
        "status": "weak",
        "recovery_recommended": True,
        "mean_track_length": 2.00849,
        "observations_per_image": 249.77665,
        "thresholds": {
            "minimum_mean_track_length": 2.5,
            "minimum_observations_per_image": 400.0,
        },
        "reason_codes": ["short_multiview_tracks", "few_sparse_observations_per_image"],
    }

    failure = colmap_engine._sparse_geometry_failure(
        geometry,
        selected_model="sparse_gps_attitude/0",
        learned_recovery_status="complete",
        overridden=False,
    )

    assert failure["code"] == "sparse_geometry_insufficient"
    assert failure["stage"] == "refine_alignment"
    assert failure["overrideable"] is True
    assert failure["overridden"] is False
    assert "2.008" in failure["summary"]
    assert "249.8" in failure["summary"]
    assert failure["evidence"]["sparse_geometry"] == geometry
    assert {action["code"] for action in failure["actions"]} == {
        "recapture_overlap",
        "rebuild_with_exception",
    }
    recapture = next(
        action for action in failure["actions"] if action["code"] == "recapture_overlap"
    )
    assert recapture["capture"]["forward_overlap_percent"] == 85
    assert recapture["capture"]["side_overlap_percent"] == 80
    assert recapture["capture"]["boundary_margin_m"] == 20


def test_sparse_geometry_gate_precedes_dense_reconstruction() -> None:
    source = inspect.getsource(colmap_engine.run_colmap)

    assert source.index("if sparse_geometry_failure is not None and not sparse_geometry_override") < source.index("yield from _dense(")


def test_sparse_geometry_exception_remains_in_final_product_qa() -> None:
    sparse_failure = {
        "code": "sparse_geometry_insufficient",
        "message": "Weak multi-view geometry",
        "overrideable": True,
        "overridden": True,
    }
    failures = colmap_engine._combined_validation_failures(
        {
            "validation_failures": [
                {"code": "internal_holes", "message": "Interior gaps", "overrideable": False},
                dict(sparse_failure),
            ]
        },
        {"validation_failures": [dict(sparse_failure)]},
    )

    assert [failure["code"] for failure in failures] == [
        "internal_holes",
        "sparse_geometry_insufficient",
    ]
    assert failures[1]["overridden"] is True


def test_learned_geometry_can_replace_weak_gps_fallback_only_with_comparable_coverage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    existing = _global_selection(
        tmp_path,
        registered=197,
        registration_ratio=197 / 198,
        aoi_extent_ratio=0.99,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    comparable = _global_selection(
        tmp_path,
        registered=196,
        registration_ratio=196 / 198,
        aoi_extent_ratio=0.985,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    reduced_coverage = _global_selection(
        tmp_path,
        registered=190,
        registration_ratio=190 / 198,
        aoi_extent_ratio=0.95,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )

    def geometry(model: Path, _registered: int) -> dict[str, object]:
        passed = model.name in {"model-196", "model-190"}
        return {
            "status": "passed" if passed else "weak",
            "recovery_recommended": not passed,
        }

    monkeypatch.setattr(colmap_engine, "_sparse_geometry_evidence", geometry)

    assert colmap_engine._learned_selection_improves(existing, comparable) is True
    assert colmap_engine._learned_selection_improves(existing, reduced_coverage) is False


def test_more_registered_images_cannot_replace_strong_geometry_with_weak_geometry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    existing = _global_selection(
        tmp_path,
        registered=90,
        registration_ratio=0.90,
        aoi_extent_ratio=0.90,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    learned = _global_selection(
        tmp_path,
        registered=95,
        registration_ratio=0.95,
        aoi_extent_ratio=0.95,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    monkeypatch.setattr(
        colmap_engine,
        "_sparse_geometry_evidence",
        lambda model, _registered: {
            "status": "passed" if model.name == "model-90" else "weak",
            "recovery_recommended": model.name != "model-90",
        },
    )

    assert colmap_engine._learned_selection_improves(existing, learned) is False


def test_one_more_registration_cannot_replace_weak_global_model_with_weak_learned_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    existing = _global_selection(
        tmp_path,
        registered=197,
        registration_ratio=197 / 198,
        aoi_extent_ratio=0.99,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    learned = _global_selection(
        tmp_path,
        registered=198,
        registration_ratio=1.0,
        aoi_extent_ratio=1.0,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    monkeypatch.setattr(
        colmap_engine,
        "_sparse_geometry_evidence",
        lambda *_args: {"status": "weak", "recovery_recommended": True},
    )

    assert learned.candidate.score > existing.candidate.score
    assert colmap_engine._learned_selection_improves(existing, learned) is False


def test_weak_global_sift_stays_fallback_unless_learned_score_improves(
    tmp_path: Path,
) -> None:
    existing = _global_selection(
        tmp_path,
        registered=70,
        registration_ratio=0.7,
        aoi_extent_ratio=0.9,
        passes_registration_gate=False,
        passes_aoi_gate=True,
    )
    weaker_learned = _global_selection(
        tmp_path,
        registered=65,
        registration_ratio=0.65,
        aoi_extent_ratio=0.9,
        passes_registration_gate=False,
        passes_aoi_gate=True,
    )
    stronger_learned = _global_selection(
        tmp_path,
        registered=85,
        registration_ratio=0.85,
        aoi_extent_ratio=0.9,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )

    assert colmap_engine._learned_selection_improves(existing, weaker_learned) is False
    assert colmap_engine._learned_selection_improves(existing, stronger_learned) is True
    assert colmap_engine._learned_selection_improves(None, weaker_learned) is True
    assert colmap_engine._learned_selection_improves(existing, None) is False


def test_globally_publishable_selection_cannot_be_replaced_by_larger_local_component(
    tmp_path: Path,
) -> None:
    globally_publishable = _global_selection(
        tmp_path,
        registered=82,
        registration_ratio=0.82,
        aoi_extent_ratio=0.84,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    larger_but_local = _global_selection(
        tmp_path,
        registered=99,
        registration_ratio=0.99,
        aoi_extent_ratio=0.25,
        passes_registration_gate=True,
        passes_aoi_gate=False,
    )

    assert larger_but_local.candidate.registered_images > globally_publishable.candidate.registered_images
    assert globally_publishable.candidate.score > larger_but_local.candidate.score
    assert colmap_engine._learned_selection_improves(
        globally_publishable,
        larger_but_local,
    ) is False
    assert colmap_engine._learned_selection_improves(
        larger_but_local,
        globally_publishable,
    ) is True


def test_global_frame_selection_skips_unreadable_component(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _global_selection(
        tmp_path,
        registered=90,
        registration_ratio=0.9,
        aoi_extent_ratio=0.9,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    ).candidate
    second_selection = _global_selection(
        tmp_path,
        registered=85,
        registration_ratio=0.85,
        aoi_extent_ratio=0.9,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    )
    second = second_selection.candidate

    def fake_export(_colmap, model, *_args, **_kwargs):
        if model == first.model:
            raise RuntimeError("corrupt component")
        if False:
            yield {}

    monkeypatch.setattr(colmap_engine, "_export_model_text", fake_export)
    monkeypatch.setattr(
        colmap_engine,
        "_solve_global_frame",
        lambda *_args, **_kwargs: (second_selection.centered_georeference, (), []),
    )
    generator = colmap_engine._validate_global_frame_candidates(
        [first, second],
        phase="test",
        colmap="colmap",
        images_dir=tmp_path / "images",
        run_dir=tmp_path,
        source_geofixes=(),
        gdal_env={},
        stop_event=None,
    )
    while True:
        try:
            next(generator)
        except StopIteration as stopped:
            selected, rejections = stopped.value
            break

    assert selected is not None
    assert selected.candidate == second
    assert rejections == [{
        "model": first.model.name,
        "phase": "test",
        "code": "candidate_model_unreadable",
        "message": "Could not export or inspect this reconstruction component: corrupt component",
    }]


def test_global_frame_selector_skips_higher_ranked_bad_sim3_for_smaller_valid_component(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    larger_bad = _global_selection(
        tmp_path,
        registered=98,
        registration_ratio=0.98,
        aoi_extent_ratio=0.92,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    ).candidate
    smaller_valid = _global_selection(
        tmp_path,
        registered=84,
        registration_ratio=0.84,
        aoi_extent_ratio=0.85,
        passes_registration_gate=True,
        passes_aoi_gate=True,
    ).candidate
    solve_order: list[str] = []

    def fake_export(*_args, **_kwargs):
        if False:
            yield {}

    def fake_solve(model_txt, *_args, **_kwargs):
        solve_order.append(model_txt.name)
        if model_txt.name == "000":
            raise georeference.GeoreferenceError(
                "sim3_residuals_excessive",
                "The larger component does not agree with global GPS controls.",
            )
        return object(), [], []

    monkeypatch.setattr(colmap_engine, "_export_model_text", fake_export)
    monkeypatch.setattr(colmap_engine, "_solve_global_frame", fake_solve)

    generator = colmap_engine._validate_global_frame_candidates(
        [larger_bad, smaller_valid],
        phase="learned",
        colmap="colmap",
        images_dir=tmp_path / "images",
        run_dir=tmp_path,
        source_geofixes=[],
        gdal_env={},
        stop_event=None,
    )
    while True:
        try:
            next(generator)
        except StopIteration as stopped:
            selected, rejections = stopped.value
            break

    assert larger_bad.score > smaller_valid.score
    assert solve_order == ["000", "001"]
    assert selected is not None
    assert selected.candidate == smaller_valid
    assert rejections == [{
        "model": larger_bad.model.name,
        "phase": "learned",
        "code": "sim3_residuals_excessive",
        "message": "The larger component does not agree with global GPS controls.",
        "context": {},
    }]


def test_selected_attempt_summary_tracks_nonfirst_component() -> None:
    attempts = [{
        "name": "initial",
        "model": "sparse/0",
        "registered_images": 90,
        "components": [
            {
                "model": "sparse/0",
                "registered_images": 90,
                "registration_ratio": 0.9,
                "aoi_extent_ratio": 0.4,
                "passes_registration_gate": True,
                "passes_aoi_gate": False,
                "passes_reconstruction_gates": False,
            },
            {
                "model": "sparse/1",
                "registered_images": 84,
                "registration_ratio": 0.84,
                "aoi_extent_ratio": 0.9,
                "passes_registration_gate": True,
                "passes_aoi_gate": True,
                "passes_reconstruction_gates": True,
            },
        ],
    }]

    colmap_engine._mark_selected_reconstruction_attempts(attempts, "sparse/1")

    assert attempts[0]["selected"] is True
    assert attempts[0]["selected_component"] == "sparse/1"
    assert attempts[0]["model"] == "sparse/1"
    assert attempts[0]["registered_images"] == 84
    assert attempts[0]["passes_reconstruction_gates"] is True
    assert [component["selected"] for component in attempts[0]["components"]] == [False, True]


def test_colmap_manager_threads_forest_recovery_config_into_engine() -> None:
    source = inspect.getsource(MapBuildManager._run_colmap)

    assert "tiepoint_profile=config.tiepoint_profile" in source
    assert "recovery_matching=config.recovery_matching" in source
    assert "sequential_overlap=config.seq_m" in source
    assert "spatial_max_distance_m=config.gps_radius_m" in source
    assert "spatial_max_num_neighbors=config.gps_max_degree" in source
    assert "sequential_overlap=config.seq_m" in source
    assert "spatial_max_distance_m=config.gps_radius_m" in source
    assert "spatial_max_num_neighbors=config.gps_max_degree" in source
    parameters = inspect.signature(colmap_engine.run_colmap).parameters
    assert parameters["tiepoint_profile"].default == "standard"
    assert parameters["recovery_matching"].default == "boosted"

    standard = config_from_payload({})
    explicit = config_from_payload({"seq_m": 14})
    assert standard.colmap_graph_bounds_explicit is False
    assert explicit.colmap_graph_bounds_explicit is True
    assert "use_graph_bounds" in source


def _missing_learned_recovery_readiness() -> dict[str, object]:
    return {
        "ok": False,
        "detail": "ALIKED recovery is not ready: aliked-n16rot.onnx is missing.",
        "install": {
            "kind": "conda",
            "action": "Repair the pinned COLMAP environment and verified recovery models.",
            "requires_approval": True,
        },
    }


def test_enabled_learned_recovery_preflight_exposes_one_click_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dependency_doctor,
        "colmap_learned_recovery_readiness",
        _missing_learned_recovery_readiness,
    )

    result = colmap_engine.colmap_recovery_preflight("boosted")

    assert result["ok"] is False
    assert result["error_code"] == "colmap_learned_recovery_unavailable"
    assert "choose Repair for COLMAP" in result["error"]
    assert "Recovery matching to Off" in result["error"]
    assert result["dependency_repair"] == {
        "name": "colmap",
        "label": "Repair COLMAP",
        "method": "POST",
        "path": "/api/dependencies/install",
        "payload": {"name": "colmap"},
        "requires_approval": True,
        "install": {
            "kind": "conda",
            "action": "Repair the pinned COLMAP environment and verified recovery models.",
            "requires_approval": True,
        },
    }


def test_enabled_learned_recovery_fails_before_sift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    output = tmp_path / "run"
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(
        dependency_doctor,
        "colmap_learned_recovery_readiness",
        _missing_learned_recovery_readiness,
    )

    def forbidden_stream(*_args, **_kwargs):
        raise AssertionError("SIFT must not start before learned-recovery readiness passes")

    monkeypatch.setattr(colmap_engine, "_stream", forbidden_stream)

    updates = list(colmap_engine.run_colmap(
        photos,
        output,
        require_utm=False,
        recovery_matching="boosted",
    ))

    assert len(updates) == 1
    assert updates[0]["status"] == "dependency_repair_required"
    assert updates[0]["running"] is False
    assert updates[0]["ok"] is False
    assert updates[0]["dependency_repair"]["payload"] == {"name": "colmap"}
    assert not output.exists(), "readiness must fail before the run or SIFT database is created"


@pytest.mark.parametrize("mode", ["off", "none", "disabled", ""])
def test_sift_only_override_bypasses_learned_readiness(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    output = tmp_path / "run"
    launched: list[list[str]] = []
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)

    def forbidden_readiness():
        raise AssertionError("an explicit SIFT-only build must not require ALIKED")

    def stop_after_sift_launch(command, stage, *_args, **_kwargs):
        launched.append(command)
        yield {"status": stage, "running": True}

    monkeypatch.setattr(
        dependency_doctor,
        "colmap_learned_recovery_readiness",
        forbidden_readiness,
    )
    monkeypatch.setattr(colmap_engine, "_stream", stop_after_sift_launch)

    updates = colmap_engine.run_colmap(
        photos,
        output,
        require_utm=False,
        recovery_matching=mode,
    )
    first = next(
        update
        for update in updates
        if update.get("status") == "COLMAP feature extraction (GPU)"
    )
    updates.close()

    assert first["status"] == "COLMAP feature extraction (GPU)"
    assert launched and "feature_extractor" in launched[0]


def test_map_manager_returns_repair_action_before_starting_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    config = config_from_payload({
        "engine": "colmap",
        "output_root": str(tmp_path / "runs"),
        "recovery_matching": "boosted",
    })
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(
        dependency_doctor,
        "colmap_learned_recovery_readiness",
        _missing_learned_recovery_readiness,
    )
    manager = MapBuildManager()

    result = manager.start(str(photos), config, defer_start=True)

    assert result["ok"] is False
    assert result["error_code"] == "colmap_learned_recovery_unavailable"
    assert result["dependency_repair"]["path"] == "/api/dependencies/install"
    assert manager.thread is None
    assert manager.state.running is False


def test_external_memory_guard_preserves_system_headroom() -> None:
    gib = 1024**3
    limits = colmap_engine._external_memory_guard_kwargs(total_memory_bytes=16 * gib)

    assert limits == {
        "guard_max_group_rss_bytes": int(16 * gib * 0.72),
        "guard_min_system_available_bytes": 2 * gib,
    }
    assert "_external_memory_guard_kwargs()" in inspect.getsource(colmap_engine._stream)


@pytest.mark.skipif(os.name != "posix", reason="guarded process teardown is POSIX-specific")
def test_closing_stream_terminates_the_guarded_child(tmp_path: Path) -> None:
    updates = colmap_engine._stream(
        [
            sys.executable,
            "-u",
            "-c",
            (
                "import os, time; "
                "print(f'child-pid={os.getpid()}', flush=True); "
                "time.sleep(30)"
            ),
        ],
        "Guarded stream close test",
        tmp_path,
        progress_stage="build_surface",
    )
    child_pid: int | None = None
    try:
        assert next(updates)["status"] == "Guarded stream close test"
        child_pid = int(next(updates)["log"].split("=", 1)[1])
        os.kill(child_pid, 0)

        updates.close()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        else:
            pytest.fail("closing _stream left its guarded child running")
    finally:
        updates.close()
        if child_pid is not None:
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize(
    ("failure_stage", "expected_calls"),
    [
        ("gps", ["gps"]),
        ("aliked", ["gps", "pose", "aliked"]),
    ],
)
def test_database_isolation_failure_is_not_swallowed_by_optional_recovery(
    failure_stage: str,
    expected_calls: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    source_names = [f"IMG_{index:04d}.JPG" for index in range(8)]
    for name in source_names:
        (photos / name).write_bytes(b"photo")
    run_dir = tmp_path / "run"
    calls: list[str] = []

    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(
        colmap_engine,
        "colmap_recovery_preflight",
        lambda _mode: {"ok": True},
    )

    def fake_preflight(paths, evidence_path):
        fixes = [
            georeference.GeoFix(
                name=path.name,
                latitude=-8.0 + index * 0.0001,
                longitude=-63.5 + index * 0.0001,
                altitude_m=170.0,
            )
            for index, path in enumerate(paths)
        ]
        colmap_engine._write_json_atomic(evidence_path, {
            "schema": "dronestrata.georeference-preflight/v1",
            "ok": True,
            "status": "passed",
            "source_image_count": len(paths),
            "complete_3d_fix_count": len(fixes),
            "minimum_3d_fix_count": 6,
            "extraction_issues": [],
            "candidate_crs": {"epsg": 32720, "zone": 20, "hemisphere": "south"},
        })
        return (
            fixes,
            georeference.ProjectedCRS(32720, 20, "south", 'PROJCRS["UTM 20S"]'),
            [],
        )

    def fake_stream(*_args, **_kwargs):
        if False:
            yield {}

    def fake_candidates(sparse, _images, names, controls, **_kwargs):
        model = sparse / "0"
        model.mkdir(parents=True, exist_ok=True)
        registered_names = frozenset(names)
        return [
            colmap_engine._ReconstructionCandidate(
                model=model,
                registered_names=registered_names,
                registered_images=len(registered_names),
                registered_control_count=len(registered_names & controls),
                registration_ratio=1.0,
                aoi_extent_ratio=1.0,
                passes_registration_gate=True,
                passes_aoi_gate=True,
                score=colmap_engine._reconstruction_score(
                    registered_images=len(registered_names),
                    registration_ratio=1.0,
                    aoi_extent_ratio=1.0,
                    min_registration_ratio=0.8,
                    min_aoi_extent_ratio=0.8,
                    require_aoi_evidence=True,
                ),
            )
        ]

    def no_global_selection(*_args, **_kwargs):
        if False:
            yield {}
        return None, []

    def fake_gps_recovery(*_args, **_kwargs):
        calls.append("gps")
        if False:
            yield {}
        if failure_stage == "gps":
            raise colmap_engine.DatabaseIsolationError("GPS recovery isolation failed")
        raise RuntimeError("GPS recovery was unavailable")

    def fake_pose_recovery(*_args, **_kwargs):
        calls.append("pose")
        raise RuntimeError("Pose recovery was unavailable")

    def fake_aliked_recovery(*_args, **_kwargs):
        calls.append("aliked")
        if False:
            yield {}
        raise colmap_engine.DatabaseIsolationError("ALIKED recovery isolation failed")

    monkeypatch.setattr(colmap_engine, "_global_georeference_preflight", fake_preflight)
    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_reconstruction_candidates", fake_candidates)
    monkeypatch.setattr(colmap_engine, "_database_pose_prior_count", lambda _database: 8)
    monkeypatch.setattr(
        colmap_engine,
        "_validate_global_frame_candidates",
        no_global_selection,
    )
    monkeypatch.setattr(colmap_engine, "_run_gps_attitude_recovery", fake_gps_recovery)
    monkeypatch.setattr(
        colmap_engine,
        "_copy_pose_prior_recovery_database",
        fake_pose_recovery,
    )
    monkeypatch.setattr(colmap_engine, "_run_aliked_recovery", fake_aliked_recovery)

    updates = list(colmap_engine.run_colmap(
        photos,
        run_dir,
        require_utm=True,
        recovery_matching="boosted",
    ))

    assert calls == expected_calls
    assert updates[-1]["status"] == "failed"
    assert updates[-1]["running"] is False
    assert "isolation failed" in updates[-1]["log"]


def test_map_manager_persists_memory_safety_stop_as_a_distinct_terminal_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)

    def stopped_run(_photos, output, **_kwargs):
        run_dir = Path(output)
        run_dir.mkdir(parents=True)
        yield {
            "status": "COLMAP feature extraction (GPU)",
            "running": True,
            "run_dir": str(run_dir),
        }
        raise colmap_engine.MemorySafetyStop(
            "COLMAP feature extraction (GPU)",
            reason_code="group_rss_limit",
            diagnostic="[group_rss_limit] bounded test stop",
        )

    monkeypatch.setattr(colmap_engine, "run_colmap", stopped_run)
    config = config_from_payload({
        "engine": "colmap",
        "output_root": str(tmp_path / "runs"),
        "recovery_matching": "off",
    })
    manager = MapBuildManager()

    started = manager.start(str(photos), config)
    assert started["ok"] is True
    assert manager.wait(timeout=3) is True

    snapshot = manager.snapshot()
    safety = snapshot["memory_safety"]
    assert snapshot["running"] is False
    assert snapshot["status"] == "memory_safety_stopped"
    assert snapshot["stage"] == "match_photos"
    assert safety["code"] == "memory_safety_stop"
    assert safety["reason_code"] == "group_rss_limit"
    assert safety["automatic_fallback"] is False
    assert safety["operator_choices"] == ["retry", "change_expert_settings", "select_cpu_engine"]
    assert "DroneStrata will not change those choices automatically" in snapshot["message"]
    assert snapshot["failure"]["schema"] == "dronestrata.pipeline-failure/v1"
    assert snapshot["failure"]["category"] == "resource"
    assert snapshot["failure"]["code"] == "memory_safety_stop"
    assert snapshot["failure"]["stage"] == "match_photos"
    assert snapshot["failure"]["evidence"]["reason_code"] == "group_rss_limit"
    marker = json.loads((Path(snapshot["run_dir"]) / "dronestrata_map_run.json").read_text(encoding="utf-8"))
    assert marker["memory_safety"] == safety
    assert marker["failure"] == snapshot["failure"]
    assert marker["status"] == "memory_safety_stopped"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux memory guard")
def test_external_memory_guard_fails_closed_when_total_memory_cannot_be_sized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(colmap_engine, "_system_memory_total_bytes", lambda: None)

    assert colmap_engine._external_memory_guard_kwargs() == {
        "guard_min_system_available_bytes": 512 * 1024**2,
    }


def test_system_memory_sizing_honors_finite_cgroup_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16777216 kB\n", encoding="ascii")
    membership = tmp_path / "cgroup"
    membership.write_text("0::/dronestrata.slice/session.scope\n", encoding="ascii")
    cgroup_root = tmp_path / "cgroups"
    parent_limit = cgroup_root / "dronestrata.slice" / "memory.max"
    parent_limit.parent.mkdir(parents=True)
    parent_limit.write_text(str(8 * 1024**3), encoding="ascii")
    leaf_limit = cgroup_root / "dronestrata.slice" / "session.scope" / "memory.max"
    leaf_limit.parent.mkdir()
    leaf_limit.write_text("max", encoding="ascii")
    cgroup_limit = colmap_engine._cgroup_memory_limit_bytes
    monkeypatch.setattr(
        colmap_engine,
        "_cgroup_memory_limit_bytes",
        lambda: cgroup_limit(
            membership=membership,
            cgroup_root=cgroup_root,
        ),
    )

    assert colmap_engine._system_memory_total_bytes(meminfo=meminfo) == 8 * 1024**3


def test_cgroup_v2_selects_smallest_finite_ancestor_limit(tmp_path: Path) -> None:
    membership = tmp_path / "cgroup"
    membership.write_text("0::/dronestrata.slice/session.scope\n", encoding="ascii")
    cgroup_root = tmp_path / "cgroups"
    leaf_limit = cgroup_root / "dronestrata.slice" / "session.scope" / "memory.max"
    leaf_limit.parent.mkdir(parents=True)
    leaf_limit.write_text(str(900 * 1024**2), encoding="ascii")
    parent_limit = cgroup_root / "dronestrata.slice" / "memory.max"
    parent_limit.write_text(str(700 * 1024**2), encoding="ascii")
    root_limit = cgroup_root / "memory.max"
    root_limit.write_text(str(1024**3), encoding="ascii")

    assert colmap_engine._cgroup_memory_limit_bytes(
        membership=membership,
        cgroup_root=cgroup_root,
    ) == 700 * 1024**2


def test_cgroup_v1_ignores_unlimited_leaf_and_selects_finite_ancestor_minimum(
    tmp_path: Path,
) -> None:
    membership = tmp_path / "cgroup"
    membership.write_text(
        "7:cpu,cpuacct:/dronestrata.slice/session.scope\n"
        "5:memory:/dronestrata.slice/session.scope\n",
        encoding="ascii",
    )
    memory_root = tmp_path / "cgroups" / "memory"
    leaf_limit = memory_root / "dronestrata.slice" / "session.scope" / "memory.limit_in_bytes"
    leaf_limit.parent.mkdir(parents=True)
    leaf_limit.write_text("9223372036854771712", encoding="ascii")
    parent_limit = memory_root / "dronestrata.slice" / "memory.limit_in_bytes"
    parent_limit.write_text(str(800 * 1024**2), encoding="ascii")
    root_limit = memory_root / "memory.limit_in_bytes"
    root_limit.write_text(str(640 * 1024**2), encoding="ascii")

    assert colmap_engine._cgroup_memory_limit_bytes(
        membership=membership,
        cgroup_root=tmp_path / "cgroups",
    ) == 640 * 1024**2


def test_external_memory_guard_ceiling_stays_below_small_effective_limit() -> None:
    effective_limit = 768 * 1024**2

    limits = colmap_engine._external_memory_guard_kwargs(
        total_memory_bytes=effective_limit,
    )

    assert limits["guard_max_group_rss_bytes"] == int(effective_limit * 0.72)
    assert limits["guard_max_group_rss_bytes"] < effective_limit


def test_pose_prior_command_uses_isolated_database_and_bounded_uncertainty(
    tmp_path: Path,
) -> None:
    database = tmp_path / "db_pose_prior_recovery.db"
    command = colmap_engine._pose_prior_mapper_command(
        "colmap",
        database,
        tmp_path / "images",
        tmp_path / "sparse_pose_prior_recovery",
    )

    assert "pose_prior_mapper" in command
    assert command[command.index("--database_path") + 1] == str(database)
    assert "--input_path" not in command
    assert command[command.index("--overwrite_priors_covariance") + 1] == "1"
    assert command[command.index("--prior_position_std_x") + 1] == "5"
    assert command[command.index("--prior_position_std_y") + 1] == "5"
    assert command[command.index("--prior_position_std_z") + 1] == "10"
    assert command[command.index("--use_robust_loss_on_prior_position") + 1] == "1"
    assert command[command.index("--prior_position_loss_scale") + 1] == "7.82"


def test_pose_prior_database_snapshot_includes_committed_wal_rows_and_records_counts(
    tmp_path: Path,
) -> None:
    source = tmp_path / "db.db"
    destination = tmp_path / "db_pose_prior_recovery.db"
    evidence_path = tmp_path / "QA" / "pose_prior_recovery.json"
    writer = sqlite3.connect(source)
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE pose_priors (position BLOB)")
        writer.execute("CREATE TABLE matches (value INTEGER)")
        writer.execute("CREATE TABLE two_view_geometries (value INTEGER)")
        writer.executemany(
            "INSERT INTO pose_priors VALUES (?)",
            [(struct.pack("<3d", -8.0, -63.5, 170.0 + index),) for index in range(6)],
        )
        writer.executemany("INSERT INTO matches VALUES (?)", [(index,) for index in range(4)])
        writer.executemany("INSERT INTO two_view_geometries VALUES (?)", [(index,) for index in range(3)])
        writer.commit()
        assert source.with_name(source.name + "-wal").is_file()
        assert colmap_engine._database_pose_prior_count(source) == 6

        evidence = colmap_engine._copy_pose_prior_recovery_database(
            source,
            destination,
            evidence_path,
            pose_prior_count=6,
        )
    finally:
        writer.close()

    assert evidence["sqlite_quick_check"] == "ok"
    assert evidence["source_logical_counts"] == {
        "pose_priors": 6,
        "matches": 4,
        "two_view_geometries": 3,
    }
    assert evidence["recovery_logical_counts"] == evidence["source_logical_counts"]
    assert len(evidence["recovery_main_file_sha256_before_mapper"]) == 64
    assert json.loads(evidence_path.read_text(encoding="utf-8")) == evidence
    with sqlite3.connect(destination) as recovery:
        assert recovery.execute("PRAGMA quick_check").fetchone() == ("ok",)
        assert recovery.execute("SELECT COUNT(*) FROM matches").fetchone() == (4,)


def test_pose_prior_count_rejects_missing_nonfinite_and_wrong_sized_positions(tmp_path: Path) -> None:
    database = tmp_path / "db.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE pose_priors (position BLOB)")
        connection.executemany(
            "INSERT INTO pose_priors VALUES (?)",
            [
                (struct.pack("<3d", 1.0, 2.0, 3.0),),
                (struct.pack("<3d", float("nan"), 2.0, 3.0),),
                (b"too-short",),
                (None,),
            ],
        )

    assert colmap_engine._database_pose_prior_count(database) == 1


def test_reconstruction_selection_prefers_candidates_that_clear_existing_gates() -> None:
    larger_but_incomplete = colmap_engine._reconstruction_score(
        registered_images=95,
        registration_ratio=0.95,
        aoi_extent_ratio=0.60,
        min_registration_ratio=0.80,
        min_aoi_extent_ratio=0.80,
    )
    smaller_complete_aoi = colmap_engine._reconstruction_score(
        registered_images=82,
        registration_ratio=0.82,
        aoi_extent_ratio=0.84,
        min_registration_ratio=0.80,
        min_aoi_extent_ratio=0.80,
    )

    assert smaller_complete_aoi > larger_but_incomplete
    assert colmap_engine._ordinary_recovery_matcher(
        "flightline_multiscale",
        source_image_count=200,
        initial_strategy="spatial",
    ) == "exhaustive"
    assert colmap_engine._ordinary_recovery_matcher(
        "off",
        source_image_count=200,
        initial_strategy="spatial",
    ) is None
    assert colmap_engine._enough_pose_priors(5) is False
    assert colmap_engine._enough_pose_priors(6) is True


def test_component_selection_prefers_aoi_complete_model_over_larger_local_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sparse = tmp_path / "sparse"
    images = tmp_path / "images"
    source_names = [f"IMG_{index:04d}.JPG" for index in range(10)]
    for name in ("0", "1"):
        model = sparse / name
        model.mkdir(parents=True)
        (model / "images.bin").write_bytes(b"model")
    names_by_model = {
        "0": source_names[:9],
        "1": source_names[:8],
    }
    monkeypatch.setattr(
        colmap_engine,
        "_model_image_names",
        lambda model: names_by_model[model.name],
    )
    monkeypatch.setattr(
        colmap_engine,
        "_gps_extent_ratio",
        lambda _images, _source, registered: 0.35 if len(registered) == 9 else 0.9,
    )

    candidates = colmap_engine._reconstruction_candidates(
        sparse,
        images,
        source_names,
        set(source_names),
        min_registration_ratio=0.8,
        min_aoi_extent_ratio=0.8,
        require_utm=True,
    )

    assert [candidate.model.name for candidate in candidates] == ["1", "0"]
    assert candidates[0].passes_registration_gate is True
    assert candidates[0].passes_aoi_gate is True
    assert candidates[0].registered_control_count == 8


def test_matching_gps_count_uses_preflight_fixes_and_preserves_2d_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = [tmp_path / f"IMG_{index:04d}.JPG" for index in range(4)]
    validated = {
        image.name: (-8.0 + index * 0.0001, -63.5 + index * 0.0001)
        for index, image in enumerate(images)
    }

    monkeypatch.setattr(
        colmap_engine,
        "_image_gps",
        lambda _path: pytest.fail("validated UTM matching must not reparse EXIF-only GPS"),
    )
    assert colmap_engine._matching_gps_count(
        images,
        validated_gps_by_name=validated,
    ) == len(images)

    monkeypatch.setattr(
        colmap_engine,
        "_image_gps",
        lambda path: (-8.0, -63.5) if path.name in {images[0].name, images[2].name} else None,
    )
    assert colmap_engine._matching_gps_count(images) == 2

    legacy_2d = {
        images[0].name: (-8.001, -63.501),
        images[1].name: (-8.001, -63.499),
        images[2].name: (-7.999, -63.501),
        images[3].name: (-7.999, -63.499),
    }
    monkeypatch.setattr(colmap_engine, "_image_gps", lambda path: legacy_2d.get(path.name))
    assert colmap_engine._gps_extent_ratio(
        tmp_path,
        [image.name for image in images],
        {image.name for image in images},
    ) == pytest.approx(1.0)


def test_required_utm_component_aoi_uses_preflight_gps_instead_of_exif_only_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sparse = tmp_path / "sparse"
    model = sparse / "0"
    model.mkdir(parents=True)
    (model / "images.bin").write_bytes(b"model")
    images = tmp_path / "images"
    source_names = [f"IMG_{index:04d}.JPG" for index in range(8)]
    validated = {
        name: coordinate
        for name, coordinate in zip(
            source_names,
            (
                (-8.001, -63.501),
                (-8.001, -63.499),
                (-7.999, -63.501),
                (-7.999, -63.499),
                (-8.0005, -63.5005),
                (-8.0005, -63.4995),
                (-7.9995, -63.5005),
                (-7.9995, -63.4995),
            ),
            strict=True,
        )
    }
    monkeypatch.setattr(colmap_engine, "_model_image_names", lambda _model: source_names)
    monkeypatch.setattr(
        colmap_engine,
        "_image_gps",
        lambda _path: pytest.fail("component AOI must reuse validated EXIF/XMP preflight fixes"),
    )

    candidates = colmap_engine._reconstruction_candidates(
        sparse,
        images,
        source_names,
        set(source_names),
        min_registration_ratio=0.8,
        min_aoi_extent_ratio=0.8,
        require_utm=True,
        validated_gps_by_name=validated,
    )

    assert len(candidates) == 1
    assert candidates[0].aoi_extent_ratio == pytest.approx(1.0)
    assert candidates[0].passes_aoi_gate is True


def test_required_utm_unknown_aoi_evidence_triggers_recovery_and_ranks_below_known() -> None:
    unknown = colmap_engine._reconstruction_score(
        registered_images=95,
        registration_ratio=0.95,
        aoi_extent_ratio=None,
        min_registration_ratio=0.8,
        min_aoi_extent_ratio=0.8,
        require_aoi_evidence=True,
    )
    known = colmap_engine._reconstruction_score(
        registered_images=82,
        registration_ratio=0.82,
        aoi_extent_ratio=0.82,
        min_registration_ratio=0.8,
        min_aoi_extent_ratio=0.8,
        require_aoi_evidence=True,
    )

    assert known > unknown
    assert colmap_engine._reconstruction_needs_recovery(
        0.95,
        None,
        min_registration_ratio=0.8,
        min_aoi_extent_ratio=0.8,
        require_aoi_evidence=True,
    ) is True


def _install_component_selection_run_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_every_solution: bool,
) -> tuple[list[str], list[str]]:
    solve_order: list[str] = []
    dense_calls: list[str] = []

    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(colmap_engine, "_image_gps", lambda _path: (-8.0, -63.5))
    monkeypatch.setattr(colmap_engine, "_database_pose_prior_count", lambda _database: 0)

    def fake_preflight(paths, evidence_path):
        fixes = [
            georeference.GeoFix(
                name=path.name,
                latitude=-8.0 + index * 0.0001,
                longitude=-63.5 + index * 0.0001,
                altitude_m=170.0,
            )
            for index, path in enumerate(paths)
        ]
        colmap_engine._write_json_atomic(evidence_path, {
            "schema": "dronestrata.georeference-preflight/v1",
            "ok": True,
            "status": "passed",
            "source_image_count": len(paths),
            "complete_3d_fix_count": len(fixes),
            "minimum_3d_fix_count": 6,
            "extraction_issues": [],
            "candidate_crs": {"epsg": 32720, "zone": 20, "hemisphere": "south"},
        })
        return fixes, georeference.ProjectedCRS(32720, 20, "south", "PROJCRS[\"UTM 20S\"]"), []

    def fake_stream(*_args, **_kwargs):
        if False:
            yield {}

    def fake_candidates(
        sparse,
        _images_dir,
        source_names,
        _source_control_names,
        **_kwargs,
    ):
        models = [sparse / "0", sparse / "1"]
        for model in models:
            model.mkdir(parents=True, exist_ok=True)
        name_sets = [frozenset(source_names[:7]), frozenset(source_names[2:8])]
        ratios = [0.7, 0.6]
        return [
            colmap_engine._ReconstructionCandidate(
                model=model,
                registered_names=names,
                registered_images=len(names),
                registered_control_count=len(names),
                registration_ratio=ratio,
                aoi_extent_ratio=0.9,
                passes_registration_gate=False,
                passes_aoi_gate=True,
                score=colmap_engine._reconstruction_score(
                    registered_images=len(names),
                    registration_ratio=ratio,
                    aoi_extent_ratio=0.9,
                    min_registration_ratio=0.8,
                    min_aoi_extent_ratio=0.8,
                    require_aoi_evidence=True,
                ),
            )
            for model, names, ratio in zip(models, name_sets, ratios, strict=True)
        ]

    def fake_export(_colmap, _model, destination, _run_dir, **_kwargs):
        destination.mkdir(parents=True, exist_ok=True)
        if False:
            yield {}

    def fake_solve(model_txt, *_args, **_kwargs):
        solve_order.append(model_txt.name)
        if fail_every_solution or model_txt.name == "000":
            raise georeference.GeoreferenceError(
                "sim3_residuals_excessive",
                f"Rejected candidate {model_txt.name}",
            )
        return object(), [], []

    def forbidden_dense(*_args, **_kwargs):
        dense_calls.append("called")
        raise AssertionError("dense reconstruction started before component selection completed")

    monkeypatch.setattr(colmap_engine, "_global_georeference_preflight", fake_preflight)
    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_reconstruction_candidates", fake_candidates)
    monkeypatch.setattr(colmap_engine, "_export_model_text", fake_export)
    monkeypatch.setattr(colmap_engine, "_solve_global_frame", fake_solve)
    monkeypatch.setattr(colmap_engine, "_dense", forbidden_dense)
    return solve_order, dense_calls


def test_global_frame_selection_tries_next_component_after_sim3_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(10):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    output = tmp_path / "run"
    solve_order, dense_calls = _install_component_selection_run_fakes(
        monkeypatch,
        fail_every_solution=False,
    )

    updates = colmap_engine.run_colmap(
        photos,
        output,
        recovery_matching="off",
        require_utm=True,
    )
    try:
        for update in updates:
            if update.get("status") == "Registration QA warning":
                break
    finally:
        updates.close()

    registration = json.loads((output / "QA" / "registration.json").read_text(encoding="utf-8"))
    assert solve_order == ["000", "001"]
    assert registration["selected_component"] == "sparse/1"
    assert registration["georeference_component_rejections"][0]["model"] == "sparse/0"
    assert registration["georeference_component_rejections"][0]["code"] == "sim3_residuals_excessive"
    assert dense_calls == []


def test_all_component_sim3_failures_stop_before_dense(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(10):
        (photos / f"IMG_{index:04d}.JPG").write_bytes(b"photo")
    output = tmp_path / "run"
    solve_order, dense_calls = _install_component_selection_run_fakes(
        monkeypatch,
        fail_every_solution=True,
    )

    updates = list(colmap_engine.run_colmap(
        photos,
        output,
        recovery_matching="off",
        require_utm=True,
    ))

    assert solve_order == ["000", "001"]
    assert updates[-1]["status"] == "action_required"
    assert updates[-1]["stage"] == "georeference"
    assert updates[-1]["failure"]["code"] == "no_valid_reconstruction_component"
    assert updates[-1]["failure"]["retryable"] is False
    assert "no_valid_reconstruction_component" in updates[-1]["log"]
    assert dense_calls == []


def test_registered_georef_control_failure_preserves_source_registration_context() -> None:
    source_names = [f"IMG_{index:04d}.JPG" for index in range(1, 9)]
    fixes = [
        georeference.GeoFix(
            name=name,
            latitude=-8.0,
            longitude=-63.5,
            altitude_m=170.0 + index,
        )
        for index, name in enumerate(source_names[:7], 1)
    ]
    registered_names = set(source_names[:5] + [source_names[7]])
    context = colmap_engine._registered_georef_control_context(
        source_names,
        registered_names,
        fixes,
        selected_model=Path("sparse_recovery/0"),
    )

    with pytest.raises(georeference.GeoreferenceError) as caught:
        colmap_engine._require_registered_georef_controls(context)

    assert caught.value.code == "insufficient_registered_georef_controls"
    assert caught.value.context == context
    assert "GPS metadata is complete on 7 source photos" in str(caught.value)
    assert "visually register only 5" in str(caught.value)
    assert "not missing source GPS" in str(caught.value)
    assert context["failure_stage"] == "visual_registration"
    assert context["source_image_count"] == 8
    assert context["registered_image_count"] == 6
    assert context["source_3d_gps_control_count"] == 7
    assert context["source_3d_gps_coverage_ratio"] == pytest.approx(7 / 8)
    assert context["registered_3d_gps_control_count"] == 5
    assert context["registered_3d_gps_control_names"] == source_names[:5]
    assert context["unregistered_3d_gps_control_names"] == source_names[5:7]
