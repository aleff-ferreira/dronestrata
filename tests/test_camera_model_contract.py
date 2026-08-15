# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-stage camera-model contract and pose-prior policy coverage.

The reconstruction engine and the orthorectification product stage parse the
same COLMAP camera rows; a model emitted by extraction that the product stage
cannot sample through would fail every build at the texture step. These tests
lock that seam and the accuracy-derived pose-prior policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest


def _engine():
    import dronestrata.colmap_engine as engine

    return engine


def _ortho():
    import dronestrata.orthorectify as ortho

    return ortho


def test_extraction_model_is_supported_by_orthorectify() -> None:
    engine = _engine()
    ortho = _ortho()
    assert engine._EXTRACTION_CAMERA_MODEL in ortho.SUPPORTED_CAMERA_MODELS


def test_feature_extractor_command_uses_radial_model(tmp_path: Path) -> None:
    engine = _engine()
    command = engine._feature_extractor_command(
        "colmap",
        tmp_path / "db.db",
        tmp_path / "images",
        tiepoint_profile="standard",
    )
    flag = command.index("--ImageReader.camera_model")
    assert command[flag + 1] == "RADIAL"


def test_parse_cameras_txt_reads_radial_with_offset_principal_point(tmp_path: Path) -> None:
    ortho = _ortho()
    cameras = tmp_path / "cameras.txt"
    cameras.write_text(
        "# comment\n"
        "1 RADIAL 5472 3648 3666.67 2717.65 1794.76 -0.2238 0.0537\n"
    )
    cams = ortho.parse_cameras_txt(cameras)
    cam = cams[1]
    assert cam["fx"] == cam["fy"] == pytest.approx(3666.67)
    assert (cam["cx"], cam["cy"]) == (pytest.approx(2717.65), pytest.approx(1794.76))
    assert (cam["k1"], cam["k2"]) == (pytest.approx(-0.2238), pytest.approx(0.0537))


def test_parse_cameras_txt_rejects_unsupported_model(tmp_path: Path) -> None:
    ortho = _ortho()
    cameras = tmp_path / "cameras.txt"
    cameras.write_text("1 OPENCV 100 100 50 50 50 50 0 0 0 0\n")
    with pytest.raises(ValueError, match="Unsupported camera model"):
        ortho.parse_cameras_txt(cameras)


@dataclass(frozen=True)
class _Fix:
    horizontal_accuracy_m: float
    vertical_accuracy_m: float


def test_prior_policy_consumer_defaults_preserve_legacy_behavior() -> None:
    engine = _engine()
    policy = engine._prior_position_policy([_Fix(5.0, 10.0)] * 20)
    assert policy["survey_grade"] is False
    assert policy["prior_position_std_xy_m"] == pytest.approx(5.0)
    assert policy["prior_position_std_z_m"] == pytest.approx(10.0)
    assert policy["robust_prior_loss"] is True
    assert policy["fix_focal_length"] is False


def test_prior_policy_rtk_class_uses_floored_quadratic_priors() -> None:
    engine = _engine()
    policy = engine._prior_position_policy([_Fix(0.011, 0.021)] * 105)
    assert policy["survey_grade"] is True
    assert policy["prior_position_std_xy_m"] == pytest.approx(engine._PRIOR_SIGMA_FLOOR_XY_M)
    assert policy["prior_position_std_z_m"] == pytest.approx(engine._PRIOR_SIGMA_FLOOR_Z_M)
    assert policy["robust_prior_loss"] is False
    assert policy["fix_focal_length"] is True
    assert policy["refine_principal_point"] is True


def test_prior_policy_without_accuracies_falls_back_to_consumer() -> None:
    engine = _engine()
    policy = engine._prior_position_policy(None)
    assert policy["basis"] == "no_validated_accuracy"
    assert policy["prior_position_std_xy_m"] == pytest.approx(5.0)
    assert policy["robust_prior_loss"] is True


def test_prior_policy_median_is_robust_to_outliers() -> None:
    engine = _engine()
    fixes = [_Fix(0.011, 0.021)] * 50 + [_Fix(50.0, 100.0)] * 3
    policy = engine._prior_position_policy(fixes)
    assert policy["survey_grade"] is True


def test_pose_prior_command_flags_for_survey_grade(tmp_path: Path) -> None:
    engine = _engine()
    command = engine._pose_prior_mapper_command(
        "colmap",
        tmp_path / "db.db",
        tmp_path / "images",
        tmp_path / "out",
        prior_position_std_xy_m=0.03,
        prior_position_std_z_m=0.05,
        robust_prior_loss=False,
        refine_principal_point=True,
        fix_focal_length=True,
    )
    text = " ".join(command)
    assert "--use_robust_loss_on_prior_position 0" in text
    assert "--Mapper.ba_refine_principal_point 1" in text
    assert "--Mapper.ba_refine_focal_length 0" in text
    assert "--prior_position_std_x 0.03" in text
    assert "--prior_position_std_z 0.05" in text


def test_pose_prior_command_defaults_do_not_touch_intrinsic_flags(tmp_path: Path) -> None:
    engine = _engine()
    command = engine._pose_prior_mapper_command(
        "colmap",
        tmp_path / "db.db",
        tmp_path / "images",
        tmp_path / "out",
    )
    text = " ".join(command)
    assert "ba_refine_principal_point" not in text
    assert "ba_refine_focal_length" not in text
    assert "--use_robust_loss_on_prior_position 1" in text


def test_camera_focal_drift_measures_refined_vs_initial(tmp_path: Path) -> None:
    import sqlite3
    import struct

    engine = _engine()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    # One RADIAL camera whose focal drifted far below the extraction value.
    payload = struct.pack("<Q", 1) + struct.pack(
        "<iiQQ5d", 1, 3, 5472, 3648, 1036.0, 2736.0, 1824.0, -0.007, 0.0
    )
    (model_dir / "cameras.bin").write_bytes(payload)
    database = tmp_path / "db.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER,"
            " width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)"
        )
        connection.execute(
            "INSERT INTO cameras VALUES (1, 3, 5472, 3648, ?, 1)",
            (struct.pack("<5d", 3647.7, 2736.0, 1824.0, 0.0, 0.0),),
        )
    evidence = engine._camera_focal_drift(model_dir, database)
    assert evidence["status"] == "measured"
    assert evidence["any_suspected"] is True
    camera = evidence["cameras"][0]
    assert camera["model"] == "RADIAL"
    assert camera["drift_fraction"] == pytest.approx(1.0 - 1036.0 / 3647.7, abs=1e-6)


def test_camera_focal_drift_is_advisory_on_missing_model(tmp_path: Path) -> None:
    engine = _engine()
    evidence = engine._camera_focal_drift(tmp_path / "missing", tmp_path / "missing.db")
    assert evidence["status"] == "unavailable"


def test_refinement_frame_improves_on_vertical_rmse_drop() -> None:
    engine = _engine()
    current = {"vertical_rmse_m": 10.0, "inlier_span_ratio": 0.76}
    better = {"vertical_rmse_m": 0.5, "inlier_span_ratio": 1.0}
    assert engine._refinement_frame_improves(current, better) is True


def test_refinement_frame_improves_on_span_gain_without_vertical_regression() -> None:
    engine = _engine()
    current = {"vertical_rmse_m": 4.0, "inlier_span_ratio": 0.76}
    wider = {"vertical_rmse_m": 4.1, "inlier_span_ratio": 0.85}
    assert engine._refinement_frame_improves(current, wider) is True


def test_refinement_frame_rejects_regressions_and_missing_evidence() -> None:
    engine = _engine()
    current = {"vertical_rmse_m": 4.0, "inlier_span_ratio": 0.9}
    worse = {"vertical_rmse_m": 5.0, "inlier_span_ratio": 0.9}
    assert engine._refinement_frame_improves(current, worse) is False
    assert engine._refinement_frame_improves(current, {}) is False
    assert engine._refinement_frame_improves(
        current, {"vertical_rmse_m": float("nan"), "inlier_span_ratio": 1.0}
    ) is False


def test_dsm_cell_size_scales_with_ortho_resolution() -> None:
    engine = _engine()
    assert engine._dsm_cell_size_m(0.08) == pytest.approx(0.32)
    assert engine._dsm_cell_size_m(0.10) == pytest.approx(0.40)
    assert engine._dsm_cell_size_m(0.15) == pytest.approx(0.50)  # legacy cap
    assert engine._dsm_cell_size_m(0.30) == pytest.approx(0.50)
    assert engine._dsm_cell_size_m(0.02) == pytest.approx(0.20)  # floor


def test_radiometric_block_adjustment_recovers_gains_and_offsets() -> None:
    import numpy as np

    ortho = _ortho()
    rng = np.random.default_rng(3)
    true_gain = np.array([[1.0, 1.0, 1.0], [1.2, 1.15, 1.1], [0.85, 0.9, 0.88]])
    true_offset = np.array([[0, 0, 0], [8, 6, 5], [-6, -4, -5]], float)
    cells = {}
    for cell in range(60):
        reference = rng.uniform(60, 200, 3)
        cells[(cell, 0)] = [
            (i, (reference - true_offset[i]) / true_gain[i]) for i in range(3)
        ]
    gains, offsets, evidence = ortho.solve_radiometric_block_adjustment(cells, 3)
    assert evidence["status"] == "solved"
    assert np.abs(gains - true_gain).max() < 0.02
    assert np.abs(offsets - true_offset).max() < 0.5


def test_radiometric_adjustment_degrades_to_identity_without_overlap() -> None:
    import numpy as np

    ortho = _ortho()
    gains, offsets, evidence = ortho.solve_radiometric_block_adjustment({}, 5)
    assert evidence["status"] == "insufficient_overlap"
    assert np.allclose(gains, 1.0) and np.allclose(offsets, 0.0)


def test_radiometric_bounds_clamp_runaway_corrections() -> None:
    import numpy as np

    ortho = _ortho()
    cells = {}
    rng = np.random.default_rng(9)
    for cell in range(40):
        reference = rng.uniform(80, 120, 3)
        cells[(cell, 0)] = [(0, reference), (1, reference / 3.0)]  # implies gain 3
    gains, _, evidence = ortho.solve_radiometric_block_adjustment(cells, 2)
    assert evidence["status"] == "solved"
    assert gains.max() <= 1.4  # honesty bound


def test_product_contract_carries_tier_without_touching_state(tmp_path: Path) -> None:
    from dronestrata.evidence.tiers import derive_product_tier

    qualified = derive_product_tier(
        sparse_origin="learned_sparse", monocular_fill_present=True
    )
    assert qualified["tier"] == "qualified_fill"
    assert qualified["survey_grade"] is False
    classical = derive_product_tier(sparse_origin="classical")
    assert classical["tier"] == "survey"
    # State derivation must not consult the tier: a rejected build with a
    # survey tier stays rejected; tier text only re-scopes the claim.
    import dronestrata.product_contract as pc
    assert "tier" not in " ".join(
        line for line in open(pc.__file__).read().splitlines()
        if "def _derive_state" in line or line.strip().startswith("state =")
    )


def test_ortho_resolution_defaults_to_native_gsd() -> None:
    from dronestrata.photo_map_engine import MapBuildConfig, resolve_colmap_ortho_resolution_m

    class _Inspection:
        gsd_assessment = {"estimated_cm_per_pixel": 3.4}

    resolved = resolve_colmap_ortho_resolution_m(MapBuildConfig(), _Inspection())
    assert resolved == pytest.approx(0.034)  # native, not 2x, no 8 cm floor

    class _NoEstimate:
        gsd_assessment = {}

    assert resolve_colmap_ortho_resolution_m(MapBuildConfig(), _NoEstimate()) == pytest.approx(0.15)
    explicit = MapBuildConfig(ortho_resolution_m=0.08)
    assert resolve_colmap_ortho_resolution_m(explicit, _Inspection()) == pytest.approx(0.08)


def test_map_detail_chooser_is_a_pre_render_user_step() -> None:
    index = Path("dronestrata/web/index.html").read_text()
    script = Path("dronestrata/web/app.js").read_text()
    # The chooser exists, sits before the Build Map action, defaults to Maximum.
    assert 'id="mapDetailChooser"' in index
    assert index.index('id="mapDetailChooser"') < index.index('id="buildMapButton"')
    assert 'value="maximum" checked' in index
    # The choice feeds the build config, and an explicit expert override wins.
    assert "state.mapDetailResolution" in script
    assert "detailConfig.ortho_resolution_m === undefined" in script


def test_pinhole_closure_fills_isolated_speckle_only() -> None:
    import numpy as np

    ortho = _ortho()
    h, w = 40, 50
    rng = np.random.default_rng(5)
    rgb = rng.uniform(60, 200, (h, w, 3)).astype(np.float32)
    ids = np.full((h, w), 7, dtype=np.int32)
    weights = np.full((h, w), 0.5, dtype=np.float32)
    valid = np.ones((h, w), dtype=bool)
    valid[10, 10] = False            # isolated pinhole -> filled
    valid[20:24, 20:26] = False      # real hole (24 px) -> untouched
    evidence = ortho.close_isolated_pinholes(
        rgb, ids, weights, valid, height=h, width=w, tile_rows=16
    )
    assert evidence["status"] == "filled"
    assert valid[10, 10] and weights[10, 10] > 0
    assert not valid[21, 22]  # interior of the real hole stays honest nodata
    assert evidence["filled_px"] >= 1


def test_pinhole_closure_declines_when_speckle_is_fragmentation() -> None:
    import numpy as np

    ortho = _ortho()
    h, w = 30, 30
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    ids = np.zeros((h, w), dtype=np.int32)
    weights = np.ones((h, w), dtype=np.float32)
    valid = np.ones((h, w), dtype=bool)
    valid[::3, ::3] = False  # ~11% scattered speckle: audit's job, not ours
    before = valid.copy()
    evidence = ortho.close_isolated_pinholes(
        rgb, ids, weights, valid, height=h, width=w, tile_rows=8
    )
    assert evidence["status"] == "declined_fraction_bound"
    assert np.array_equal(valid, before)


def test_zbuffer_rejected_candidates_are_evidence_not_publication() -> None:
    import numpy as np

    ortho = _ortho()
    h, w = 40, 40
    valid = np.zeros((h, w), bool)
    valid[:, :36] = True                 # a 4-column strict-visibility hole
    expected = np.ones((h, w), bool)
    occ_w = np.zeros((h, w), np.float32)
    occ_w[:, 36] = 0.4                   # hidden-ray candidates for one column
    before = valid.copy()
    evidence = ortho.audit_occlusion_candidates(
        valid,
        occ_w,
        expected,
        height=h,
        width=w,
        tile_rows=16,
    )
    assert evidence["status"] == "withheld_hidden_rays"
    assert evidence["candidate_px"] == 40
    assert evidence["filled_px"] == 0
    assert np.array_equal(valid, before)


def test_hidden_ray_audit_reports_large_deficit_without_filling() -> None:
    import numpy as np

    ortho = _ortho()
    h, w = 20, 20
    valid = np.zeros((h, w), bool)
    expected = np.ones((h, w), bool)
    occ_w = np.full((h, w), 0.3, np.float32)
    evidence = ortho.audit_occlusion_candidates(
        valid,
        occ_w,
        expected,
        height=h,
        width=w,
        tile_rows=8,
    )
    assert evidence["status"] == "withheld_hidden_rays"
    assert evidence["candidate_px"] == h * w
    assert evidence["candidate_fraction_of_expected"] == pytest.approx(1.0)
    assert evidence["filled_px"] == 0


def test_occlusion_candidate_audit_is_independent_of_processing_row_boundaries() -> None:
    import numpy as np

    ortho = _ortho()
    height, width = 23, 19
    expected = np.ones((height, width), dtype=bool)
    candidate = np.zeros((height, width), dtype=np.float32)
    candidate[5:10, 7:10] = 0.4  # crosses both 7-row and 8-row partitions
    candidate[16:18, 2:5] = 0.5

    def audit(tile_rows: int):
        valid = np.ones((height, width), dtype=bool)
        valid[candidate > 0] = False
        evidence = ortho.audit_occlusion_candidates(
            valid,
            candidate,
            expected,
            height=height,
            width=width,
            tile_rows=tile_rows,
        )
        return valid, evidence

    first_valid, first_evidence = audit(7)
    second_valid, second_evidence = audit(8)
    assert np.array_equal(first_valid, second_valid)
    assert first_evidence == second_evidence


def test_hidden_ray_rgb_cannot_enter_the_publication_renderer() -> None:
    ortho = _ortho()
    source = Path(ortho.__file__).read_text()

    assert "occ_rgb" not in source
    assert "apply_occlusion_relaxed_fill" not in source
    assert '"occlusion_relaxed_fill"] = {' in source
    assert '"status": "disabled"' in source
    assert "occlusion_candidate_best_id.tif" in source


def _vm_rss_mib() -> int:
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    return 0


def test_array_store_release_returns_resident_pages(tmp_path: Path) -> None:
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("RSS accounting is Linux-specific")
    import numpy as np

    ortho = _ortho()
    store = ortho._ArrayStore(tmp_path / "store", disk_backed=True)
    array = store.allocate("big", (2048, 2048, 12), np.float32)  # ~192 MiB
    before = _vm_rss_mib()
    array[...] = 1.0            # touch every page
    float(np.asarray(array).sum())
    touched = _vm_rss_mib()
    store.flush(release=True)
    released = _vm_rss_mib()
    store.close()
    assert touched - before > 120          # the sweep really was resident
    assert touched - released > 100        # release handed most of it back


def test_memory_trace_probe_records_monotonic_peaks() -> None:
    ortho = _ortho()
    trace: list = []
    ortho._memory_trace_probe(trace, "a")
    ortho._memory_trace_probe(trace, "b")
    assert [entry["phase"] for entry in trace] == ["a", "b"]
    assert all(entry["peak_rss_mib"] >= 1 for entry in trace)
    assert trace[1]["peak_rss_mib"] >= trace[0]["peak_rss_mib"]


def test_projection_surface_kernels_are_metric() -> None:
    ortho = _ortho()
    assert ortho.projection_surface_kernels(0.5) == (1, 2)     # historical 3x3 + 5x5
    assert ortho.projection_surface_kernels(0.264) == (2, 4)
    assert ortho.projection_surface_kernels(0.2) == (2, 5)
    assert ortho.projection_surface_kernels(0.0) == (1, 2)     # degenerate-safe


def test_nan_box_mean_matches_naive_reference() -> None:
    import numpy as np

    ortho = _ortho()
    rng = np.random.default_rng(2)
    z = rng.normal(90, 3, (24, 31)).astype(np.float32)
    z[rng.random(z.shape) < 0.15] = np.nan
    half = 3
    fast = ortho._nan_box_mean(z, half)
    h, w = z.shape
    for row, col in ((0, 0), (5, 7), (23, 30), (12, 15)):
        y0, y1 = max(0, row - half), min(h, row + half + 1)
        x0, x1 = max(0, col - half), min(w, col + half + 1)
        window = z[y0:y1, x0:x1]
        expected = np.nanmean(window) if np.isfinite(window).any() else np.nan
        assert fast[row, col] == pytest.approx(expected, rel=1e-5) or (
            np.isnan(fast[row, col]) and np.isnan(expected)
        )


def test_nan_median_filter_matches_naive_reference() -> None:
    import numpy as np

    ortho = _ortho()
    rng = np.random.default_rng(4)
    z = rng.normal(90, 3, (20, 25)).astype(np.float32)
    z[3, 4] = np.nan
    half = 2
    fast = ortho._nan_median_filter(z, half, chunk_rows=7)
    padded = np.pad(z, half, mode="edge")
    for row, col in ((0, 0), (3, 4), (10, 12), (19, 24)):
        window = padded[row:row + 2 * half + 1, col:col + 2 * half + 1]
        assert fast[row, col] == pytest.approx(float(np.nanmedian(window)), rel=1e-5)


def test_all_occluded_processing_window_retains_recovery_candidates() -> None:
    import numpy as np

    ortho = _ortho()
    projected = np.ones((6, 8), dtype=bool)
    source_x = np.tile(np.arange(8, dtype=np.float32), (6, 1))
    source_y = np.tile(np.arange(6, dtype=np.float32)[:, None], (1, 8))
    camera_depth = np.full((6, 8), 20.0, dtype=np.float32)
    z_buffer = np.full(6 * 8, 10.0, dtype=np.float32)

    strict, occluded = ortho.classify_projected_visibility(
        projected,
        source_x,
        source_y,
        camera_depth,
        z_buffer,
        visibility_bin=1,
        grid_width=8,
        grid_height=6,
        tolerance_m=1.0,
    )

    assert not strict.any()
    assert np.array_equal(occluded, projected)


def test_confidence_summary_cannot_exceed_its_declared_scale() -> None:
    import numpy as np

    ortho = _ortho()
    histogram = np.zeros(101, dtype=np.int64)
    histogram[20] = 2
    histogram[80] = 2

    summary = ortho.summarize_confidence_histogram(
        histogram,
        value_sum=200,
        value_count=4,
        low_confidence_count=2,
        measured_surface_count=2,
        pdal_neighborhood_count=1,
        bounded_fill_count=1,
    )

    assert summary["mean"] == 50.0
    assert summary["valid_pixel_count"] == 4
    assert summary["measured_dsm_fraction"] == 0.5
    assert summary["pdal_neighborhood_fallback_fraction"] == 0.25
    assert summary["bounded_fill_fraction"] == 0.25
    assert 0 <= summary["low_confidence_fraction"] <= 1
    with pytest.raises(ValueError, match="valid-pixel count disagree"):
        ortho.summarize_confidence_histogram(
            histogram,
            value_sum=200,
            value_count=1,
            low_confidence_count=1,
            measured_surface_count=1,
            bounded_fill_count=0,
        )


def test_winner_provenance_projects_in_local_frame_and_publishes_global_grid(
    tmp_path: Path,
) -> None:
    import numpy as np

    ortho = _ortho()
    local_grid = (0.0, 1.0, 0.0, 2.0, 0.0, -1.0)
    global_grid = (500000.0, 1.0, 0.0, 9300000.0, 0.0, -1.0)

    working_x, working_y, surface_x, surface_y = ortho._winner_projection_axes(
        width=2,
        row0=0,
        row1=2,
        working_ortho_geotransform=local_grid,
        surface_geotransform=local_grid,
    )

    assert np.array_equal(working_x, np.array([0.5, 1.5]))
    assert np.array_equal(working_y, np.array([1.5, 0.5]))
    # GDAL transforms describe pixel edges. The first two world-coordinate
    # centres therefore sample array indices 0 and 1, not 0.5 and 1.5.
    assert np.array_equal(surface_x, np.array([0.0, 1.0]))
    assert np.array_equal(surface_y, np.array([0.0, 1.0]))
    # The global transform belongs only on the output dataset; it must not
    # enter pose projection or source coordinates.
    assert working_x[0] != global_grid[0] + 0.5
    assert ortho._sparse_error_millipixels(None) is None
    assert ortho._sparse_error_millipixels(float("nan")) is None
    assert ortho._sparse_error_millipixels(1.1074) == 1107


def test_winner_warp_jacobian_detects_local_fold_without_crossing_seams() -> None:
    import numpy as np

    ortho = _ortho()
    encoded_u = np.tile(np.array([0, 8, 0], dtype=np.uint16), (3, 1))
    encoded_v = np.tile(
        np.array([0, 8, 16], dtype=np.uint16)[:, None], (1, 3)
    )
    winner = np.ones((3, 3), dtype=np.int16)
    valid = np.ones((3, 3), dtype=bool)

    determinant, stretch, measurable = ortho._winner_warp_jacobian(
        encoded_u,
        encoded_v,
        winner,
        valid,
        write_rows=2,
    )

    assert determinant[0, 0] == pytest.approx(1.0)
    assert determinant[0, 1] == pytest.approx(-1.0)
    assert stretch[0, 1] == pytest.approx(1.0)
    assert measurable.sum() == 4

    winner[:, 2] = 2
    determinant, _, measurable = ortho._winner_warp_jacobian(
        encoded_u,
        encoded_v,
        winner,
        valid,
        write_rows=2,
    )
    assert not measurable[:, 1].any()
    assert np.all(determinant[:, 1] == -9999.0)


def test_projection_surface_curvature_does_not_bridge_nodata() -> None:
    import numpy as np

    ortho = _ortho()
    surface = np.zeros((5, 5), dtype=np.float32)
    surface[2, 2] = 2.0
    curvature = ortho._projection_surface_curvature(surface, 1.0)
    assert curvature[2, 2] == pytest.approx(-8.0)
    surface[2, 1] = np.nan
    curvature = ortho._projection_surface_curvature(surface, 1.0)
    assert np.isnan(curvature[2, 2])


def test_distorted_relief_footprint_inverts_radial_camera_boundary() -> None:
    import numpy as np

    ortho = _ortho()
    camera = {
        "w": 101,
        "h": 101,
        "fx": 50.0,
        "fy": 50.0,
        "cx": 50.0,
        "cy": 50.0,
        "k1": -0.20,
        "k2": 0.04,
    }
    image = {
        "R": np.eye(3, dtype=np.float64),
        "center": np.zeros(3, dtype=np.float64),
    }

    near = ortho.distorted_footprint_on_plane(image, camera, 10.0)
    far = ortho.distorted_footprint_on_plane(image, camera, 20.0)

    assert near is not None and far is not None
    assert np.allclose(far, near * 2.0)
    for point, expected_pixel in zip(
        near,
        ((0.0, 0.0), (101.0, 0.0), (101.0, 101.0), (0.0, 101.0)),
    ):
        normalized_x, normalized_y = point / 10.0
        radius2 = normalized_x**2 + normalized_y**2
        factor = 1.0 + camera["k1"] * radius2 + camera["k2"] * radius2**2
        projected = (
            camera["fx"] * normalized_x * factor + camera["cx"],
            camera["fy"] * normalized_y * factor + camera["cy"],
        )
        assert projected == pytest.approx(expected_pixel, abs=1e-6)


def test_relief_bounds_sample_the_complete_distorted_image_boundary() -> None:
    import numpy as np

    ortho = _ortho()
    camera = {
        "w": 101,
        "h": 81,
        "fx": 55.0,
        "fy": 55.0,
        "cx": 49.0,
        "cy": 39.0,
        "k1": -0.24,
        "k2": 0.06,
    }
    image = {
        "R": np.eye(3, dtype=np.float64),
        "center": np.zeros(3, dtype=np.float64),
    }

    boundary = ortho.distorted_image_boundary_on_plane(
        image,
        camera,
        12.0,
        samples_per_edge=9,
    )

    assert boundary is not None
    assert boundary.shape == (36, 2)
    normalized = boundary / 12.0
    radius2 = np.square(normalized).sum(axis=1)
    factor = 1.0 + camera["k1"] * radius2 + camera["k2"] * radius2**2
    projected_u = camera["fx"] * normalized[:, 0] * factor + camera["cx"]
    projected_v = camera["fy"] * normalized[:, 1] * factor + camera["cy"]
    on_source_boundary = (
        np.isclose(projected_u, 0.0, atol=1e-6)
        | np.isclose(projected_u, camera["w"], atol=1e-6)
        | np.isclose(projected_v, 0.0, atol=1e-6)
        | np.isclose(projected_v, camera["h"], atol=1e-6)
    )
    assert on_source_boundary.all()


def test_rgba_export_keeps_valid_black_distinct_from_nodata() -> None:
    import numpy as np

    ortho = _ortho()
    rgb = np.array(
        [[[0, 0, 0], [250, 20, 10]], [[99, 88, 77], [300, -4, 32]]],
        dtype=np.float32,
    )
    valid = np.array([[True, False], [False, True]])

    encoded, alpha = ortho.encode_rgba_output_tile(rgb, valid)

    assert encoded[0, 0].tolist() == [0, 0, 0]
    assert alpha[0, 0] == 255
    assert encoded[0, 1].tolist() == [0, 0, 0]
    assert alpha[0, 1] == 0
    assert encoded[1, 0].tolist() == [0, 0, 0]
    assert alpha[1, 0] == 0
    assert encoded[1, 1].tolist() == [255, 0, 32]
    assert alpha[1, 1] == 255


def test_published_pixels_must_match_their_cited_radiometric_observations() -> None:
    import numpy as np

    ortho = _ortho()
    sampled = np.array([[10.0, 20.0, 30.0], [220.0, 120.0, 5.0]], dtype=np.float32)
    gain = np.array([1.2, 0.8, 1.0], dtype=np.float32)
    offset = np.array([2.0, -3.0, 0.0], dtype=np.float32)
    published = np.clip(sampled * gain + offset, 0, 255).astype(np.uint8)

    difference = ortho._published_observation_difference(
        published,
        sampled,
        gain=gain,
        offset=offset,
    )
    assert not difference.any()

    wrong_source_citation = published.copy()
    wrong_source_citation[0, 0] += 8
    difference = ortho._published_observation_difference(
        wrong_source_citation,
        sampled,
        gain=gain,
        offset=offset,
    )
    assert difference[0, 0] == 8


def test_seam_contrast_includes_vertical_and_processing_window_boundaries() -> None:
    import numpy as np

    ortho = _ortho()
    rows, columns = np.indices((8, 8), dtype=np.float32)
    gray = rows + columns
    gray[4:] += 50.0
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    winner = np.ones((8, 8), dtype=np.int16)
    winner[4:] = 2
    valid = np.ones((8, 8), dtype=bool)

    result = ortho.seam_contrast_metrics(
        rgb,
        winner,
        valid,
        tile_rows=4,
    )

    # The only source seam is vertical and lies exactly between two processing
    # windows. Dropping the cross-window comparison would report no seam.
    assert result["seam_boundary_comparison_count"] == 8
    assert result["seam_boundary_gradient"] == pytest.approx(51.0)
    assert result["interior_gradient"] == pytest.approx(1.0)
    assert result["seam_visibility_ratio"] == pytest.approx(51.0)


def test_mosaic_coherence_gates_are_wired() -> None:
    ortho = _ortho()
    source = Path(ortho.__file__).read_text()
    assert ortho.MAX_WINNER_BOUNDARY_CROSSINGS_PER_M == pytest.approx(2.5)
    assert ortho.MAX_WARP_FOLD_FRACTION == pytest.approx(0.05)
    for code in ("winner_regions_fragmented", "warp_field_incoherent"):
        assert f'"{code}"' in source or f"'{code}'" in source
    # The collectors that feed the gates exist in the render path.
    assert '"boundary_crossings_per_m"' in source
    assert '"fold_fraction"' in source


def test_publication_renderer_has_no_whole_block_suppression() -> None:
    ortho = _ortho()
    source = Path(ortho.__file__).read_text()

    assert "withhold_low_density_blocks" not in source
    assert 'default="observed"' in source
    assert '"coarse_block_suppression": "disabled"' in source


def test_observed_qa_domain_cannot_exclude_missing_projection_surface() -> None:
    import numpy as np

    ortho = _ortho()
    projected = np.zeros((5, 7), dtype=np.uint8)
    projected[:, :3] = 1
    flat_overlap = np.zeros_like(projected)
    flat_overlap[1:4, 1:6] = 2

    expected = ortho.observed_qa_expected_domain(projected, flat_overlap)

    assert expected[:, :3].all()
    # These cells have independent two-camera support but no DSM projection;
    # they must remain in the QA denominator as unsupported interior.
    assert expected[1:4, 3:6].all()
    assert not expected[:, 6].any()
